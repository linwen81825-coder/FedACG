"""Opt-in Switch Transformer expert contribution experiments.

Training: freeze a parameter group throughout local optimization and server aggregation.
Evaluation: use the same trained checkpoint for independent, inference-only interventions.
"""
import copy
import logging

import torch
import torch.nn.functional as F

from models.expert_parameters import switch_expert_parameter_keys
from models.switch_transformer import TopKMoE

logger = logging.getLogger(__name__)


def configure_freezing(model, mode):
    """Set requires_grad before any client is copied from the global model."""
    if mode not in ('freeze_experts', 'freeze_shared'):
        raise ValueError('ablation.train must be all, freeze_experts, or freeze_shared')
    experts = switch_expert_parameter_keys(model)
    frozen = set()
    counts = {'expert': 0, 'shared': 0, 'trainable': 0, 'frozen': 0}
    for name, p in model.named_parameters():
        is_expert = name in experts
        freeze = is_expert if mode == 'freeze_experts' else not is_expert
        p.requires_grad_(not freeze)
        if freeze:
            frozen.add(name)
        counts['expert' if is_expert else 'shared'] += p.numel()
        counts['frozen' if freeze else 'trainable'] += p.numel()
    logger.warning('Expert ablation: mode=%s expert_params=%d shared_params=%d '
                   'trainable_params=%d frozen_params=%d',
                   mode, counts['expert'], counts['shared'],
                   counts['trainable'], counts['frozen'])
    return frozenset(frozen)


@torch.no_grad()
def preserve_frozen_state(updated, previous, server, frozen_keys):
    """Eliminate averaging roundoff and prevent momentum/lookahead drift.

    Local SGD already ignores frozen parameters. Restoring the pre-round
    tensors also ensures bitwise freezing across communication rounds.
    """
    for key in frozen_keys:
        updated[key] = previous[key]
        for name in ('global_delta', 'global_momentum', 'global_v'):
            buffer = getattr(server, name, None)
            if buffer is not None and key in buffer:
                buffer[key].zero_()


def moe_layers(model):
    layers = [m for m in model.modules() if isinstance(m, TopKMoE)]
    if not layers:
        raise ValueError('Expert ablation requires a Switch Transformer with TopKMoE layers')
    return layers


def zero_expert_output(module, inputs, output):
    """Disable routed expert outputs (including expert logits when present)."""
    combined, aux_loss = output[:2]
    if len(output) == 3:
        return torch.zeros_like(combined), aux_loss, torch.zeros_like(output[2])
    return torch.zeros_like(combined), aux_loss


@torch.no_grad()
def average_experts(model):
    """Within each MoE layer, replace every expert with the same mean expert weights."""
    for layer in moe_layers(model):
        states = [expert.state_dict() for expert in layer.experts]
        mean_state = {
            key: torch.stack([state[key] for state in states]).mean(dim=0)
            for key in states[0]
        }
        for expert in layer.experts:
            expert.load_state_dict(mean_state, strict=True)


@torch.no_grad()
def evaluate_accuracy(model, test_loader, device):
    model.eval()
    correct = total = 0
    loss = 0.0
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)['logit']
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.numel()
        loss += F.cross_entropy(logits, labels, reduction='sum').item()
    if total == 0:
        raise ValueError('Empty test dataset')
    return 100.0 * correct / total, loss / total, total


def evaluate_checkpoint(model, checkpoint_path, test_loader, device):
    """Report normal, zero-output, and mean-expert results without training."""
    checkpoint = torch.load(str(checkpoint_path), map_location='cpu')
    if not isinstance(checkpoint, dict) or 'model_state_dict' not in checkpoint:
        raise ValueError('Expected a FedACG .pt checkpoint containing model_state_dict')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    layers = moe_layers(model)
    logger.warning('Expert checkpoint ablation: checkpoint=%s epoch=%s moe_layers=%d',
                   checkpoint_path, checkpoint.get('epoch', 'unknown'), len(layers))
    model.to(device)
    results = {}
    for mode in ('normal', 'zero_expert_output', 'mean_experts'):
        candidate = copy.deepcopy(model)
        hooks = []
        try:
            if mode == 'zero_expert_output':
                hooks = [layer.register_forward_hook(zero_expert_output)
                         for layer in moe_layers(candidate)]
            elif mode == 'mean_experts':
                average_experts(candidate)
            acc, loss, total = evaluate_accuracy(candidate, test_loader, device)
            results[mode] = acc
            logger.warning('[ExpertAblation] mode=%s ACC=%.2f%% loss=%.6f '
                           'delta_vs_normal=%+.2f pp samples=%d',
                           mode, acc, loss, acc - results['normal'], total)
        finally:
            for hook in hooks:
                hook.remove()
            del candidate
    return results
