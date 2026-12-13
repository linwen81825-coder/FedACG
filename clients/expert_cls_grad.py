"""Lightweight, observational task-gradient probe for the final Switch MoE."""
from contextlib import contextmanager
import logging
import math

import torch

logger = logging.getLogger(__name__)


class ExpertClassificationGradProbe:
    """Sample existing training forwards; never write parameter .grad fields."""

    def __init__(self, model, max_batches):
        if max_batches < 1:
            raise ValueError("expert_cls_grad_batches must be positive")
        if not getattr(model, "expert_classifier", False):
            raise ValueError("expert_cls_grad requires model.expert_classifier=True")
        self.moe = model.blocks[-1].moe
        self.pooling = self.moe.expert_classifier_pooling
        self.max_batches = max_batches
        self.attempts = 0
        self.samples = []
        self.routing = None
        self.params = []
        self.groups = []
        for expert in self.moe.experts:
            parts = []
            for module in (expert.ffn, expert.head):
                start = len(self.params)
                self.params.extend(p for p in module.parameters() if p.requires_grad)
                parts.append(slice(start, len(self.params)))
            self.groups.append(parts)
        if not self.params:
            raise ValueError("expert_cls_grad requires trainable final-layer experts")

    @property
    def should_sample(self):
        return self.attempts < self.max_batches

    @contextmanager
    def capture_routing(self):
        """Observe just the sampled forward, chaining any existing observer."""
        self.attempts += 1
        self.routing = None
        original = getattr(self.moe, "_routing_diagnostic", None)
        had_observer = hasattr(self.moe, "_routing_diagnostic")

        def observe(indices, gates):
            if original is not None:
                original(indices, gates)
            n = self.moe.num_experts
            ids = indices.detach().cpu()
            weights = gates.detach().float().cpu()
            def counts_and_mass(i, w):
                return (torch.bincount(i.reshape(-1), minlength=n).tolist(),
                        torch.bincount(i.reshape(-1), weights=w.reshape(-1),
                                       minlength=n).tolist())
            count, mass = counts_and_mass(ids, weights)
            cls_count, cls_mass = counts_and_mass(ids[:, :1], weights[:, :1])
            self.routing = (count, mass, cls_count, cls_mass)

        self.moe._routing_diagnostic = observe
        try:
            yield
        finally:
            if had_observer:
                self.moe._routing_diagnostic = original
            else:
                del self.moe._routing_diagnostic

    def measure(self, scaled_cls_loss, scale=1.0):
        """Compute unscaled, pre-clipping L2 norms from CE alone."""
        if self.routing is None:
            raise RuntimeError("The sampled final MoE forward did not report routing")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Loss scale must be finite and positive")
        if scaled_cls_loss.requires_grad:
            grads = torch.autograd.grad(
                scaled_cls_loss, self.params, allow_unused=True,
                retain_graph=True, create_graph=False,
            )
        else:
            grads = (None,) * len(self.params)

        def norm(part):
            # A frozen group is unavailable; an unused trainable group is zero.
            if part.start == part.stop:
                return None
            sq = [(g.detach().float() / scale).square().sum()
                  for g in grads[part] if g is not None]
            value = torch.stack(sq).sum().sqrt().item() if sq else 0.0
            return value if math.isfinite(value) else None

        counts, masses, cls_counts, cls_masses = self.routing
        return [
            dict(token_count=counts[i], gate_mass=masses[i],
                 cls_count=cls_counts[i], cls_gate_mass=cls_masses[i],
                 ffn_norm=norm(parts[0]), head_norm=norm(parts[1]))
            for i, parts in enumerate(self.groups)
        ]

    def commit(self, sample):
        """Keep scalar data only, and only after a successful optimizer step."""
        self.samples.append(sample)

    def log(self, round_index, client_index):
        if not self.samples:
            logger.warning("ExpertClsGrad round=%d client=%s no successful samples (attempts=%d)",
                           round_index, client_index, self.attempts)
            return
        for i in range(len(self.groups)):
            rows = [sample[i] for sample in self.samples]
            def stats(key):
                valid = [row[key] for row in rows if row[key] is not None]
                mean = sum(valid) / len(valid) if valid else float("nan")
                return mean, len(valid), sum(v > 0 for v in valid)
            ffn_mean, ffn_valid, ffn_nonzero = stats("ffn_norm")
            head_mean, head_valid, head_nonzero = stats("head_norm")
            logger.info(
                "ExpertClsGrad round=%d client=%s expert=%d pooling=%s batches=%d "
                "token_count=%d gate_mass=%.6g cls_count=%d cls_gate_mass=%.6g "
                "ffn_ce_grad_l2_mean=%.6g ffn_valid=%d ffn_nonzero=%d "
                "head_ce_grad_l2_mean=%.6g head_valid=%d head_nonzero=%d",
                round_index, client_index, i, self.pooling, len(rows),
                sum(row["token_count"] for row in rows),
                sum(row["gate_mass"] for row in rows),
                sum(row["cls_count"] for row in rows),
                sum(row["cls_gate_mass"] for row in rows),
                ffn_mean, ffn_valid, ffn_nonzero, head_mean, head_valid, head_nonzero,
            )
