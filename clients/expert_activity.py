"""Track layer-specific expert token exposure during successful local steps."""
from collections import defaultdict

import torch
from models.expert_parameters import named_switch_experts
from models.switch_transformer import TopKMoE


class ExpertActivity:
    """Count actual routed tokens, committing counts only for successful steps.

    TopKMoE calls an expert module only when at least one token is dispatched
    to it. The hook input's leading dimension is the number of tokens routed
    to that expert in the current forward pass. Hooks are installed only on
    the local training model and removed when training is complete.
    """

    def __init__(self, model, detailed=False):
        self.batch = set()
        self.active = set()
        self.batch_token_counts = defaultdict(int)
        self.token_counts = defaultdict(int)
        self.handles = []
        self.routing_modules = []
        self.labels = None
        self.batch_details = {}
        self.details = {}
        if detailed:
            self.num_classes = model.num_classes
            for layer, module in model.named_modules():
                if isinstance(module, TopKMoE):
                    module._routing_diagnostic = self._routing_hook(layer, module.num_experts)
                    self.routing_modules.append(module)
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

    def _routing_hook(self, layer, n):
        @torch.no_grad()
        def observe(indices, gates):
            if self.labels is None:
                return
            # Image class is a proxy label for its patch tokens; CLS is exact.
            b, t, k = indices.shape
            c = self.num_classes
            labels = self.labels.long().reshape(b, 1, 1).expand(b, t, k)
            def hist(ids, ys):
                return torch.bincount((ids * c + ys).reshape(-1), minlength=n*c).reshape(n,c)
            count = hist(indices, labels).cpu().tolist()
            cls = hist(indices[:, :1], labels[:, :1]).cpu().tolist()
            weighted = torch.nn.functional.one_hot(indices, num_classes=n) * gates.float().unsqueeze(-1)
            gate = weighted.sum(dim=(0, 1, 2)).cpu().tolist()
            cls_gate = weighted[:, :1].sum(dim=(0, 1, 2)).cpu().tolist()
            for e in range(n):
                name = f"{layer}.experts.{e}" if layer else f"experts.{e}"
                self.batch_details[name] = dict(class_counts=count[e], cls_class_counts=cls[e],
                                                cls_count=sum(cls[e]), gate_mass=gate[e], cls_gate_mass=cls_gate[e])
        return observe

    def begin_batch(self, labels=None):
        self.batch.clear()
        self.batch_token_counts.clear()
        self.batch_details.clear()
        self.labels = labels

    def finish_step(self):
        """Commit this batch's routing exposure after a successful optimizer step."""
        self.active.update(self.batch)
        for name, count in self.batch_token_counts.items():
            self.token_counts[name] += count

        for name, row in self.batch_details.items():
            if name not in self.details:
                self.details[name] = row.copy()
            else:
                target = self.details[name]
                for key, value in row.items():
                    if isinstance(value, list):
                        target[key] = [a+b for a,b in zip(target[key], value)]
                    else:
                        target[key] += value

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for module in self.routing_modules:
            del module._routing_diagnostic
        self.routing_modules.clear()
        self.labels = None
        return frozenset(self.active)
