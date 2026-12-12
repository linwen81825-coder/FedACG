"""Identify actual Switch Transformer expert parameters (not the router)."""

from models.switch_transformer import TopKMoE


def named_switch_experts(model):
    """Yield unique layer-qualified expert names and modules."""
    for module_name, module in model.named_modules():
        if isinstance(module, TopKMoE):
            prefix = f'{module_name}.' if module_name else ''
            for expert_id, expert in enumerate(module.experts):
                yield f'{prefix}experts.{expert_id}', expert


def switch_expert_parameter_groups(model):
    groups = {
        name: frozenset(f'{name}.{param_name}'
                        for param_name, _ in expert.named_parameters())
        for name, expert in named_switch_experts(model)
    }
    if not groups:
        raise ValueError('Expert aggregation requires a Switch Transformer with TopKMoE experts')
    return groups


def switch_expert_parameter_keys(model):
    return frozenset(key for keys in switch_expert_parameter_groups(model).values()
                     for key in keys)
