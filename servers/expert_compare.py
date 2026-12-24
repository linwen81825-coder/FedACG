"""Switch adaptations. See EXPERT_COMPARE.md for protocol differences."""
from copy import copy, deepcopy
import logging
import math

import torch
import torch.nn.functional as F

from models.switch_transformer import TopKMoE
from servers.base import Server
from models.expert_parameters import switch_expert_parameter_groups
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
    """One Eq. 11 row per (client, expert), in client-major order."""
    clients, experts, dim = proxies.shape
    unit = F.normalize(proxies.float().reshape(-1, dim), dim=1)
    scores = unit @ unit.T
    # Guarantee self inclusion, including for zero or duplicate router rows.
    scores.fill_diagonal_(1.)
    k = min(neighbors + 1, len(scores))
    threshold = scores.topk(k, dim=1).values[:, -1:]
    logits = scores.masked_fill(scores < threshold, -torch.inf) / temperature
    return logits.softmax(1)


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


def vla_private(key):
    return (not key.startswith('blocks.') or '.head.' in key)


@SERVER_REGISTRY.register()
class ExpertCompare(Server):
    """No server momentum, lookahead or local proximal term."""
    def __init__(self, args):
        super().__init__(args)
        cfg = args.server
        self.method = cfg.method
        if self.method not in ('fedmoe_da', 'fedvla', 'ddome', 'fed_moe'):
            raise ValueError('Use server=FedACG client=ACG for the original Equal control')
        if cfg.FedACG or cfg.momentum > 0 or args.client.get('prox_loss') or args.client.get('Dyn'):
            raise ValueError('Use client=SwitchCompare and disable server momentum/FedACG')
        if not (isinstance(cfg.neighbors, int) and cfg.neighbors >= 0
                and math.isfinite(cfg.temperature) and cfg.temperature > 0
                and 0 < cfg.mix <= 1 and isinstance(cfg.reserve_size, int)
                and cfg.reserve_size >= int(self.method == 'fed_moe')
                and math.isfinite(cfg.gate_lr) and cfg.gate_lr > 0
                and math.isfinite(cfg.entropy) and cfg.entropy >= 0):
            raise ValueError('Invalid expert comparison hyperparameters')
        if args.ablation.train != 'all':
            raise ValueError('Comparison methods require ablation.train=all')
        self.active_expert_aggregation = self.method == 'ddome'
        self.needs_counts = self.method == 'fedvla'
        self.personalized = self.method in ('fedmoe_da', 'fedvla')
        self.private = {}

    def initialize(self, model):
        self.layers = {name: m.num_experts for name, m in model.named_modules()
                       if isinstance(m, TopKMoE)}
        self.expert_groups = switch_expert_parameter_groups(model)
        self.by_key = {key: name for name, keys in self.expert_groups.items() for key in keys}
        logger.info('Switch comparison %s | layers=%d reserve=%d', self.method,
                    len(self.layers), self.args.server.reserve_size)

    def client_state(self, state, cid):
        # Unseen clients start with the original initialization for private keys.
        return {**state, **self.private.get(int(cid), {})}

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

    def _personalize_da(self, weights, ids):
        """Keep routers local. Mix experts within a layer, never across layers."""
        cfg = self.args.server
        for layer, n in self.layers.items():
            prefix = layer + '.experts.'
            proxies = torch.stack(weights[layer + '.router.weight'])
            matrix = da_weights(proxies, cfg.neighbors, cfg.temperature)
            for key in weights:
                if not key.startswith(prefix + '0.'):
                    continue
                suffix = key[len(prefix) + 1:]
                keys = [prefix + str(e) + suffix for e in range(n)]
                source = torch.stack([weights[k][i] for i in range(len(ids)) for k in keys])
                merged = (matrix.to(source) @ source.flatten(1)).view_as(source)
                for i, cid in enumerate(ids):
                    for e, k in enumerate(keys):
                        # A view would pin other clients' old expert tensors in memory.
                        self.private[cid][k] = merged[i*n + e].clone()

    def _vla_weights(self, counts):
        # A block can have both attention-output and FFN experts.
        blocks = {}
        for layer, n in self.layers.items():
            block = '.'.join(layer.split('.')[:2])
            blocks.setdefault(block, []).extend(layer + '.experts.' + str(e) for e in range(n))
        return {block: eda_weights(torch.tensor([[row.get(name, 0) for name in names]
                                                 for row in counts]))
                for block, names in blocks.items()}

    @torch.no_grad()
    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr,
                  counts=None, probe_weights=None, client_active_experts=None,
                  previous_model_dict=None):
        ids = list(map(int, client_ids))
        n = len(ids)
        if not n or len(set(ids)) != n or any(len(xs) != n for xs in local_weights.values()):
            raise ValueError('Expected one model per participating client')
        if self.needs_counts:
            if counts is None or len(counts) != n:
                raise ValueError('Expected one dispatch histogram per client')
            block_weights = self._vla_weights(counts)
        if self.active_expert_aggregation:
            if client_active_experts is None or len(client_active_experts) != n:
                raise ValueError('Expected one activity mask per client')
        if self.personalized:
            for i, cid in enumerate(ids):
                self.private[cid] = {
                    k: xs[i].clone() for k, xs in local_weights.items()
                    if (vla_private(k) if self.needs_counts else '.router.' in k)}
            if self.method == 'fedmoe_da':
                self._personalize_da(local_weights, ids)

        result = dict(model_dict)
        for key, values in local_weights.items():
            if self.personalized and key in self.private[ids[0]]:
                continue
            if self.needs_counts:
                row = block_weights['.'.join(key.split('.')[:2])]
                result[key] = sum(float(w) * x for w, x in zip(row, values))
            elif self.method == 'fed_moe' and '.router.' in key:
                continue  # updated only on the server after expert aggregation
            elif self.method == 'fed_moe' and key in self.by_key:
                layer, slot = self.by_key[key].rsplit('.experts.', 1)
                row = probe_weights[layer][int(slot)]
                target = sum(float(w) * x for w, x in zip(row, values))
                result[key] = torch.lerp(model_dict[key], target, self.args.server.mix)
            elif self.active_expert_aggregation and key in self.by_key:
                used = [x for x, mask in zip(values, client_active_experts)
                        if self.by_key[key] in mask]
                if used:
                    result[key] = sum(used) / len(used)
            else:
                result[key] = sum(values) / n
        return result

    def train_routers(self, model, device):
        """One SGD step on the reserved set, with all non-router tensors fixed."""
        net = deepcopy(model).to(device).eval()
        routers = {}
        for key, param in net.named_parameters():
            param.requires_grad_('.router.' in key)
            if param.requires_grad:
                routers[key] = param
        entropies = []

        def entropy_hook(module, inputs, logits):
            logp = logits.float().log_softmax(-1)
            entropies.append(-(logp.exp() * logp).sum(-1).mean())

        hooks = [m.router.register_forward_hook(entropy_hook) for m in net.modules()
                 if isinstance(m, TopKMoE)]
        try:
            images, labels = (t.to(device) for t in self.probe)
            loss = F.cross_entropy(net(images)['logit'], labels)
            loss = loss + self.args.server.entropy * torch.stack(entropies).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite server router loss')
            loss.backward()
            torch.optim.SGD(routers.values(), lr=self.args.server.gate_lr).step()
            model.load_state_dict(routers, strict=False)
        finally:
            for hook in hooks:
                hook.remove()

    @torch.no_grad()
    def evaluate_private(self, model, dataset, device, batch_size):
        """Score every test image once. Assignment is fixed and label blind."""
        net = deepcopy(model).to(device).eval()
        n = self.args.trainer.num_clients
        rng = torch.Generator().manual_seed(self.args.seed)
        order = torch.randperm(len(dataset), generator=rng).tolist()
        correct = 0
        for cid in range(n):
            indices = order[cid::n]
            if not indices:
                continue
            net.load_state_dict(self.client_state(model.state_dict(), cid))
            loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices),
                                                 batch_size=batch_size, generator=rng)
            for images, labels in loader:
                pred = net(images.to(device))['logit'].argmax(1)
                correct += (pred.cpu() == labels).sum().item()
        return {'acc': 100. * correct / len(dataset)}
