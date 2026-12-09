"""Opt-in expert learning-rate groups and sparse diagnostics."""
import logging
import math

import torch

from models.switch_transformer import TopKMoE

logger = logging.getLogger(__name__)


def validate_expert_lr_options(trainer_args):
    multiplier = float(trainer_args.get('expert_lr_multiplier', 1.0))
    interval = int(trainer_args.get('expert_lr_log_interval', 0))
    if not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('expert_lr_multiplier must be finite and positive; use ablation.train to freeze parameters')
    if interval < 0:
        raise ValueError('expert_lr_log_interval must be nonnegative')
    return multiplier, interval


def expert_optimizer_params(model, expert_keys, local_lr, multiplier):
    """Preserve the original optimizer path at multiplier=1."""
    if multiplier == 1.0:
        return model.parameters()
    if not expert_keys:
        raise ValueError('Independent expert LR requires a model with expert parameters')
    expert, shared = [], []
    for name, param in model.named_parameters():
        (expert if name in expert_keys else shared).append(param)
    if not expert or not shared:
        raise ValueError('Expected both expert and non-expert parameters')
    # Frozen parameters are still ignored by SGD because they have no gradients.
    return [
        {'params': shared, 'lr': local_lr},
        {'params': expert, 'lr': local_lr * multiplier},
    ]


class ExpertLRDiagnostics:
    """Client-side statistics only on selected rounds; never modifies the loss."""
    def __init__(self, model, expert_keys, local_lr, multiplier):
        self.expert_keys = expert_keys
        self.local_lr = local_lr
        self.multiplier = multiplier
        self.grad_sums = {}
        self.grad_steps = 0
        self.loads = {}
        self.hooks = []

    def start(self, model):
        for name, module in model.named_modules():
            if isinstance(module, TopKMoE):
                self.hooks.append(module.router.register_forward_hook(
                    self._route_hook(name, module.top_k, module.num_experts)
                ))

    def _route_hook(self, name, top_k, num_experts):
        @torch.no_grad()
        def record(module, inputs, logits):
            # Same selection rule as TopKMoE; count all routed tokens (CLS + patches).
            indices = logits.detach().topk(top_k, dim=-1).indices.reshape(-1)
            counts = torch.bincount(indices, minlength=num_experts)
            self.loads[name] = self.loads[name] + counts if name in self.loads else counts
        return record

    @torch.no_grad()
    def record_gradients(self, model):
        # AMP gradients have already been unscaled, but not clipped.
        sums = {}
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            group = 'expert' if name in self.expert_keys else 'shared'
            sq = p.grad.detach().float().square().sum()
            sums[group] = sums[group] + sq if group in sums else sq
        for group, sq in sums.items():
            self.grad_sums[group] = self.grad_sums[group] + sq if group in self.grad_sums else sq
        self.grad_steps += 1

    @torch.no_grad()
    def finish(self, model, reference, epoch, client_id):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        refs = dict(reference.named_parameters())
        delta2 = {'expert': 0.0, 'shared': 0.0}
        ref2 = {'expert': 0.0, 'shared': 0.0}
        count = {'expert': 0, 'shared': 0}
        for name, p in model.named_parameters():
            group = 'expert' if name in self.expert_keys else 'shared'
            base = refs[name].detach().float()
            delta2[group] += (p.detach().float() - base).square().sum().item()
            ref2[group] += base.square().sum().item()
            count[group] += p.numel()
        relative = {g: math.sqrt(delta2[g]) / max(math.sqrt(ref2[g]), 1e-12) for g in count}
        rms = {g: math.sqrt(self.grad_sums[g].item() / max(self.grad_steps * count[g], 1))
               if g in self.grad_sums else 0.0 for g in count}
        loads = {}
        for name, values in self.loads.items():
            values = values.cpu().tolist()
            total = sum(values)
            loads[name] = [round(v / max(total, 1), 4) for v in values]
        logger.info(
            '[ExpertLR] round=%d client=%s initial_shared_lr=%.8g initial_expert_lr=%.8g '
            'relative_update_expert=%.6g relative_update_shared=%.6g '
            'preclip_grad_rms_expert=%.6g preclip_grad_rms_shared=%.6g '
            'grad_steps=%d routing_fractions=%s',
            epoch + 1, client_id, self.local_lr, self.local_lr * self.multiplier,
            relative['expert'], relative['shared'], rms['expert'], rms['shared'],
            self.grad_steps, loads,
        )
