"""Expert-only Switch adaptations. See EXPERT_COMPARE.md for protocol differences."""
from copy import copy, deepcopy
import logging
import math

import torch
import torch.nn.functional as F

from models.switch_transformer import TopKMoE
from servers.base import ServerM
from servers.build import SERVER_REGISTRY

logger = logging.getLogger(__name__)


def reserve_examples(splits, size, seed):
    """Sample without replacement, remove from every partition, preserve order."""
    pool = sorted({int(i) for ids in splits.values() for i in ids})
    if not 0 <= size < len(pool):
        raise ValueError("reserve_size must be smaller than the training pool")
    order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed))
    indices = [pool[i] for i in order[:size].tolist()]
    held_out = set(indices)
    remaining = {c: [i for i in ids if i not in held_out] for c, ids in splits.items()}
    if not all(remaining.values()):
        raise ValueError("Empty client after reservation. Reduce server.reserve_size")
    return remaining, indices


def da_weights(proxies, neighbors, temperature):
    """E x (C*E), averaging the personalized Eq. 11 outputs by slot."""
    clients, experts, dim = proxies.shape
    unit = F.normalize(proxies.float().reshape(-1, dim), dim=1)
    scores = unit @ unit.T
    # Guarantee self inclusion, including for zero or duplicate router rows.
    scores.fill_diagonal_(1.)
    k = min(neighbors + 1, len(scores))
    threshold = scores.topk(k, dim=1).values[:, -1:]
    logits = scores.masked_fill(scores < threshold, -torch.inf) / temperature
    return logits.softmax(1).view(clients, experts, -1).mean(0)


def eda_weights(counts):
    """FedVLA Eq. 7-9. Each row is a client's dispatch histogram."""
    unit = F.normalize(counts.float(), dim=1)
    mass = (unit @ unit.T).sum(1)
    if not mass.sum():
        return torch.full_like(mass, 1 / len(mass))
    return mass / mass.sum()


def correlation_weights(routes, confidence):
    """IJCAI Eq. 3-5. B x E gate probabilities and B x C label probabilities."""
    return (routes.T @ confidence / len(routes)).softmax(dim=1)


@SERVER_REGISTRY.register()
class ExpertCompare(ServerM):
    def __init__(self, args):
        super().__init__(args)
        cfg = args.server
        self.method = cfg.method
        if self.method not in ('equal', 'fedmoe_da', 'fedvla', 'ddome', 'fed_moe'):
            raise ValueError('Unknown expert comparison method')
        if (not cfg.FedACG or cfg.momentum <= 0 or self.semantic_bias_enabled
                or self.expert_momentum_mode != 'fixed' or self.active_expert_aggregation
                or self.consensus or self.fixed_expert_momentum is not None):
            raise ValueError('Use the unmodified ExpertCompare momentum/aggregation settings')
        if not (isinstance(cfg.neighbors, int) and cfg.neighbors >= 0
                and math.isfinite(cfg.temperature) and cfg.temperature > 0
                and 0 < cfg.mix <= 1 and isinstance(cfg.reserve_size, int)
                and cfg.reserve_size >= int(self.method == 'fed_moe')):
            raise ValueError('Invalid neighbors, temperature, mix or reserve_size')
        self.active_expert_aggregation = self.method == 'ddome'
        self.needs_counts = self.method == 'fedvla'

    def set_momentum(self, model):
        super().set_momentum(model)
        self.layers = {name: module.num_experts for name, module in model.named_modules()
                       if isinstance(module, TopKMoE)}
        if not self.layers:
            raise ValueError("ExpertCompare requires Switch TopKMoE layers")
        logger.info("Switch expert adaptation=%s layers=%d reserve=%d",
                    self.method, len(self.layers), self.args.server.reserve_size)

    def prepare_split(self, splits, datasets):
        splits, ids = reserve_examples(splits, self.args.server.reserve_size, self.args.seed)
        if self.method == 'fed_moe':
            # Train examples with deterministic preprocessing. No test examples.
            train = copy(datasets['train'])
            train.transform = datasets['test'].transform
            images, labels = zip(*(train[i] for i in ids))
            self.probe = torch.stack(images), torch.tensor(labels, dtype=torch.long)
        return splits

    @torch.no_grad()
    def probe_weights(self, model, local_weights, device):
        # Work on a single scratch model, never mutate the broadcast or client models.
        net = deepcopy(model).to(device).eval()
        images, labels = (t.to(device) for t in self.probe)
        routes = {}

        def capture(name):
            def hook(module, inputs, logits):
                routes[name] = logits.float().softmax(-1).mean(1)
            return hook

        handles = [module.router.register_forward_hook(capture(name))
                   for name, module in net.named_modules() if name in self.layers]
        try:
            net(images)
        finally:
            for handle in handles:
                handle.remove()
        probs = []
        for i in range(len(next(iter(local_weights.values())))):
            net.load_state_dict({key: values[i] for key, values in local_weights.items()})
            pred = net(images)['logit'].float().softmax(-1)
            probs.append(pred.gather(1, labels[:, None]))
        confidence = torch.cat(probs, dim=1)
        return {name: correlation_weights(q, confidence).cpu() for name, q in routes.items()}

    @torch.no_grad()
    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr,
                  counts=None, probe_weights=None, **kwargs):
        if self.method in ('equal', 'ddome'):
            return super().aggregate(local_weights, local_deltas, client_ids,
                                     model_dict, current_lr, **kwargs)
        cfg = self.args.server
        clients = len(client_ids)
        if self.needs_counts and (counts is None or len(counts) != clients):
            raise ValueError('Expected one routing histogram per client')
        # Sources are in result-queue order, as are their counts and probe scores.
        overrides = {}
        for layer, experts in self.layers.items():
            prefix = layer + '.experts.'
            if self.method == 'fedmoe_da':
                proxies = torch.stack(local_weights[layer + '.router.weight'])
                weights = da_weights(proxies, cfg.neighbors, cfg.temperature)
            elif self.needs_counts:
                hist = torch.tensor([[row.get(prefix + str(e), 0) for e in range(experts)]
                                     for row in counts])
                weights = eda_weights(hist).expand(experts, -1)
            else:
                weights = probe_weights[layer]
            # Combine matching tensors only. DA permits cross-slot sources in this layer.
            for key in model_dict:
                if not key.startswith(prefix + '0.'):
                    continue
                suffix = key[len(prefix) + 1:]
                keys = [prefix + str(e) + suffix for e in range(experts)]
                if self.method == 'fedmoe_da':
                    source = torch.stack([local_weights[k][i] for i in range(clients)
                                          for k in keys]).flatten(1)
                    merged = weights.to(source) @ source
                    for k, value in zip(keys, merged):
                        overrides[k] = value.view_as(model_dict[k])
                else:
                    for k, row in zip(keys, weights):
                        source = torch.stack(local_weights[k])
                        value = (row.to(source) @ source.flatten(1)).view_as(model_dict[k])
                        if self.method == 'fed_moe':
                            value = torch.lerp(model_dict[k], value, cfg.mix)
                        overrides[k] = value
        # A cross-slot mix must also include the difference between initial slots.
        # Use the same innovation for the returned weights and future lookahead.
        for key, values in local_weights.items():
            if key in overrides:
                value = overrides[key]
                delta = value - model_dict[key]
            else:
                value = sum(values) / clients
                delta = sum(local_deltas[key]) / clients
            local_weights[key] = value
            self.global_delta[key] = delta
            self.global_momentum[key] = cfg.momentum * self.global_momentum[key] + delta
        return local_weights
