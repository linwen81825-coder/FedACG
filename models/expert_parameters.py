"""Identify actual Switch Transformer expert parameters (not the router)."""

from models.switch_transformer import TopKMoE


def switch_expert_parameter_keys(model):
    keys = set()
    for module_name, module in model.named_modules():
        if not isinstance(module, TopKMoE):
            continue
        prefix = f'{module_name}.' if module_name else ''
        for expert_id, expert in enumerate(module.experts):
            for param_name, _ in expert.named_parameters():
                keys.add(f'{prefix}experts.{expert_id}.{param_name}')
    if not keys:
        raise ValueError('Expert FedAvg requires a Switch Transformer with TopKMoE experts')
    return frozenset(keys)
