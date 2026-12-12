"""Identify Switch Transformer expert parameters and their routing exposure."""
from models.switch_transformer import TopKMoE


def switch_expert_parameter_groups(model):
    """Map each layer-specific expert name to all of its trainable parameter keys."""
    groups = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, TopKMoE):
            continue
        prefix = f'{module_name}.' if module_name else ''
        for expert_id, expert in enumerate(module.experts):
            name = f'{prefix}experts.{expert_id}'
            groups[name] = tuple(
                f'{name}.{parameter_name}'
                for parameter_name, _ in expert.named_parameters()
            )
    if not groups:
        raise ValueError('Expected a Switch Transformer containing TopKMoE experts')
    return groups


def switch_expert_parameter_keys(model):
    return frozenset(
        key
        for keys in switch_expert_parameter_groups(model).values()
        for key in keys
    )


def reset_switch_expert_activation_counts(model):
    """Reset per-layer routing counters before one client's local training."""
    for module in model.modules():
        if isinstance(module, TopKMoE):
            module.reset_activation_counts()


def collect_switch_expert_activation_counts(model):
    """Return {layer.experts.k: {tokens, cls_tokens}} for one local training run."""
    counts = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, TopKMoE):
            continue
        prefix = f'{module_name}.' if module_name else ''
        token_counts, cls_counts = module.get_activation_counts()
        for expert_id in range(module.num_experts):
            name = f'{prefix}experts.{expert_id}'
            counts[name] = {
                'tokens': int(token_counts[expert_id]),
                'cls_tokens': int(cls_counts[expert_id]),
            }
    return counts
