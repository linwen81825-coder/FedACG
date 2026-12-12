"""Track layer-specific expert token exposure during successful local steps."""
from collections import defaultdict

from models.expert_parameters import named_switch_experts


class ExpertActivity:
    """Count actual routed tokens, committing counts only for successful steps.

    TopKMoE calls an expert module only when at least one token is dispatched
    to it. The hook input's leading dimension is the number of tokens routed
    to that expert in the current forward pass. Hooks are installed only on
    the local training model and removed when training is complete.
    """

    def __init__(self, model):
        self.batch = set()
        self.active = set()
        self.batch_token_counts = defaultdict(int)
        self.token_counts = defaultdict(int)
        self.handles = []
        for name, expert in named_switch_experts(model):
            if any(p.requires_grad for p in expert.parameters()):
                self.handles.append(expert.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def record(module, inputs, output):
            if module.training:
                self.batch.add(name)
                if inputs and hasattr(inputs[0], "shape") and len(inputs[0].shape) > 0:
                    self.batch_token_counts[name] += int(inputs[0].shape[0])
        return record

    def begin_batch(self):
        self.batch.clear()
        self.batch_token_counts.clear()

    def finish_step(self):
        """Commit this batch's routing exposure after a successful optimizer step."""
        self.active.update(self.batch)
        for name, count in self.batch_token_counts.items():
            self.token_counts[name] += count

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return frozenset(self.active)
