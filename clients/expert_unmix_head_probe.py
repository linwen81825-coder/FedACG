"""Optional sampled negative class CE gradients for final expert heads only."""
import torch
import torch.nn.functional as F

from models.expert_parameters import named_switch_experts

PROBE_KEY = "__unmix_head_probe__"


class ExpertUnmixHeadProbe:
    def __init__(self, model, max_classes=3):
        self.params = []
        self.groups = {}
        self.max_classes = max_classes
        for name, expert in named_switch_experts(model):
            if not hasattr(expert, "head"):
                continue
            start = len(self.params)
            self.params.extend(p for _, p in sorted(expert.head.named_parameters())
                               if p.requires_grad)
            if len(self.params) > start:
                self.groups[name] = slice(start, len(self.params))

    def measure(self, logits, labels, scaler):
        """Read gradients on the same training graph; never populate .grad."""
        if not self.params or not logits.requires_grad:
            return {}
        classes, counts = labels.detach().unique(return_counts=True)
        chosen = sorted(zip(counts.cpu().tolist(), classes.cpu().tolist()),
                        key=lambda row: (-row[0], row[1]))[:self.max_classes]
        output = {name: {} for name in self.groups}
        for _, cls in chosen:
            mask = labels == cls
            loss = F.cross_entropy(logits[mask].float(), labels[mask])
            gradients = torch.autograd.grad(scaler.scale(loss), self.params,
                                            allow_unused=True, retain_graph=True)
            scale = scaler.get_scale()
            for name, group in self.groups.items():
                parts = [torch.zeros_like(p).reshape(-1).float() if g is None
                         else -g.detach().reshape(-1).float() / scale
                         for p, g in zip(self.params[group], gradients[group])]
                vector = torch.cat(parts)
                if torch.isfinite(vector).all() and torch.linalg.vector_norm(vector) > 0:
                    output[name][int(cls)] = vector.cpu().numpy()
        return output
