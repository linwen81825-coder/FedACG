"""Track training-time expert dispatch, not artificial weight-decay/prox deltas."""
from collections import Counter

from models.expert_parameters import named_switch_experts


class ExpertActivity:
    """Record layer-specific experts used in successful local optimizer steps.

    TopKMoE calls an expert module only when at least one token is dispatched
    to it. Hooks are installed on the local training model only and removed
    when training is complete. No additional routing or model forwards.
    """
    def __init__(self, model):
        self.batch = Counter()
        self.counts = Counter()
        self.active = set()
        self.handles = []
        for name, expert in named_switch_experts(model):
            if any(p.requires_grad for p in expert.parameters()):
                self.handles.append(expert.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def record(module, inputs, output):
            if module.training:
                self.batch[name] += inputs[0].shape[0]
        return record

    def begin_batch(self):
        self.batch.clear()

    def finish_step(self):
        self.active.update(self.batch)
        self.counts.update(self.batch)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return frozenset(self.active)
