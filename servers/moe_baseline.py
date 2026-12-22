"""Switch classifier adaptations of three federated MoE methods."""
from contextlib import ExitStack
import math
import random

import numpy as np

import torch
from torch.nn import functional as F

from models.switch_transformer import TopKMoE
from servers.build import SERVER_REGISTRY


def eda_weights(counts):
    # FedVLA (7)-(9), including diagonal similarities.
    directions = F.normalize(counts.float(), dim=1)
    mass = (directions @ directions.T).sum(1)
    if not mass.sum():
        return torch.full_like(mass, 1 / len(mass))
    return mass / mass.sum()


def domain_weights(proxies, peers, temperature):
    # FedMoE-DA (8)-(10). Include self and retain ties at the threshold.
    directions = F.normalize(proxies.float(), dim=1)
    similarity = directions @ directions.T
    similarity.fill_diagonal_(1.)
    threshold = similarity.topk(min(peers + 1, len(proxies))).values[:, -1:]
    return (similarity / temperature).masked_fill(similarity < threshold, -torch.inf).softmax(1)


def mix(values, weights):
    out = torch.zeros_like(values[0])
    for value, weight in zip(values, weights):
        if weight:
            out.add_(value, alpha=weight)
    return out


@torch.no_grad()
def rank_experts(client, layers, subset):
    """Estimate per-client router preferences before local optimization."""
    scores = {}
    model = client.model.to(client.device)
    training = model.training

    def collect(name):
        def hook(module, inputs, logits):
            mass = logits.float().softmax(-1).flatten(0, -2).sum(0)
            scores[name] = scores.get(name, 0) + mass
        return hook

    with ExitStack() as stack:
        # The extra pass must not shift client sampling or batch augmentation.
        stack.callback(random.setstate, random.getstate())
        stack.callback(np.random.set_state, np.random.get_state())
        stack.enter_context(torch.random.fork_rng(devices=[]))
        stack.callback(model.train, training)
        model.eval()
        for name, layer in layers.items():
            stack.callback(layer.router.register_forward_hook(collect(name)).remove)
        for images, _ in client.loader:
            model(images.to(client.device))
    if not scores:
        raise ValueError('DDOME needs nonempty local data')
    return {name: score.topk(subset).indices for name, score in scores.items()}


def restrict_router(layer, selected):
    mask = torch.ones(layer.num_experts, device=selected.device, dtype=torch.bool)
    mask[selected] = False

    def restrict(module, inputs, logits):
        return logits.masked_fill(mask, -torch.inf)
    return layer.router.register_forward_hook(restrict)


@SERVER_REGISTRY.register()
class MoEBaseline:
    def __init__(self, args):
        self.cfg = args.server
        self.method = self.cfg.method
        if self.method not in ('fedmoe_da', 'fedvla', 'ddome'):
            raise ValueError('Unknown MoE baseline')
        if args.multiprocessing or args.ablation.train != 'all' or args.client.get('prox_loss'):
            raise ValueError('Use serial training, ablation.train=all and client=moe_baseline')
        if self.method == 'fedmoe_da':
            if args.load_model_path:
                raise ValueError('Global checkpoint lacks private FedMoE-DA models')
            if (not isinstance(self.cfg.peers, int) or self.cfg.peers < 0 or
                    not math.isfinite(self.cfg.temperature) or self.cfg.temperature <= 0):
                raise ValueError('Expected peers >= 0 and finite positive temperature')
        self.routes = {}
        self.private = {}

    def client_state(self, client, shared):
        layers = {n: m for n, m in client.model.named_modules() if isinstance(m, TopKMoE)}
        if not layers:
            raise ValueError('MoE baselines require SwitchTransformer')
        self.sizes = {n: m.num_experts for n, m in layers.items()}
        if self.method != 'fedmoe_da':
            return shared
        # Each persistent Client already owns its model, including initial
        # private parameters for clients that have not participated yet.
        local = client.model.state_dict()
        prefixes = tuple(n + '.' for n in layers)
        private = {k: v for k, v in local.items() if k.startswith(prefixes)}
        self.private[client.client_index] = private
        return {**shared, **private}

    def train_client(self, client, epoch):
        layers = {n: m for n, m in client.model.named_modules() if isinstance(m, TopKMoE)}
        counts = {n: torch.zeros(m.num_experts, dtype=torch.long) for n, m in layers.items()}
        pending = {}

        def count(name, index):
            def hook(module, inputs, output):
                pending[name, index] = inputs[0].shape[0]
            return hook

        def commit(*args):
            for (name, index), value in pending.items():
                counts[name][index] += value

        with ExitStack() as stack:
            if self.method == 'ddome':
                k = self.cfg.subset
                if not isinstance(k, int) or any(not m.top_k <= k <= m.num_experts for m in layers.values()):
                    raise ValueError('Expected token top_k <= subset <= num_experts')
                selected = rank_experts(client, layers, k)
                for name, layer in layers.items():
                    stack.callback(restrict_router(layer, selected[name]).remove)
            if self.method != 'fedmoe_da':
                # A skipped AMP step must not contribute routing counts.
                stack.callback(client.model.register_forward_pre_hook(lambda *_: pending.clear()).remove)
                for name, layer in layers.items():
                    for index, expert in enumerate(layer.experts):
                        stack.callback(expert.register_forward_hook(count(name, index)).remove)
            result = client.local_train(global_epoch=epoch,
                                        on_step=commit if self.method != 'fedmoe_da' else None)
        self.routes[client.client_index] = counts
        return result

    @torch.no_grad()
    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr):
        ids = list(client_ids)
        uniform = [1 / len(ids)] * len(ids)
        result = {}
        if self.method == 'fedmoe_da':
            for name, size in self.sizes.items():
                proxies = torch.cat(local_weights[name + '.router.weight'])
                weights = domain_weights(proxies, self.cfg.peers, self.cfg.temperature).tolist()
                prefix = name + '.experts.0.'
                for key in local_weights:
                    if not key.startswith(prefix):
                        continue
                    keys = [f'{name}.experts.{e}.' + key[len(prefix):] for e in range(size)]
                    sources = [local_weights[k][i] for i in range(len(ids)) for k in keys]
                    # Compute all outputs before overwriting any client buffers.
                    outputs = [mix(sources, row) for row in weights]
                    for e, k in enumerate(keys):
                        for cid, value in zip(ids, outputs[e::size]):
                            self.private[cid][k].copy_(value)
                        result[k] = mix(outputs[e::size], uniform)
            self.private.clear()
        else:
            for name, size in self.sizes.items():
                counts = torch.stack([self.routes[cid][name] for cid in ids])
                if self.method == 'fedvla':
                    weights = eda_weights(counts).tolist()
                    for key, values in local_weights.items():
                        if key.startswith(name + '.'):
                            result[key] = mix(values, weights)
                else:
                    for e in range(size):
                        used = counts[:, e].gt(0).float()
                        weights = (used / used.sum().clamp_min(1)).tolist()
                        for key, values in local_weights.items():
                            if key.startswith(f'{name}.experts.{e}.'):
                                result[key] = mix(values, weights) if any(weights) else model_dict[key]
        self.routes.clear()
        for key, values in local_weights.items():
            if key not in result:
                result[key] = mix(values, uniform)
        return result
