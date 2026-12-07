import math

import torch

from models.switch_transformer import TopKMoE


class ExpertMomentum:
    """Keep one lookahead coefficient for each Switch Transformer expert."""

    MIN_NORM = 1e-8

    def __init__(self, model, config):
        self.mode = config.expert_momentum_mode
        self.base_momentum = config.momentum
        self.ema_decay = config.get('expert_momentum_ema_decay', 0.8)
        self.ema_strength = config.get('expert_momentum_ema_strength', 0.5)
        if self.mode == 'ema' and not (
            0 <= self.ema_decay < 1 and 0 <= self.ema_strength <= 1
        ):
            raise ValueError('Expert EMA decay must be in [0, 1) and strength in [0, 1]')

        self.parameters_by_expert = {}
        self.expert_by_parameter = {}
        for module_name, module in model.named_modules():
            if not isinstance(module, TopKMoE):
                continue
            prefix = f'{module_name}.' if module_name else ''
            for expert_id, expert in enumerate(module.experts):
                name = f'{prefix}experts.{expert_id}'
                keys = tuple(f'{name}.{key}' for key, _ in expert.named_parameters())
                self.parameters_by_expert[name] = keys
                self.expert_by_parameter.update(dict.fromkeys(keys, name))
        if not self.parameters_by_expert:
            raise ValueError('Adaptive expert momentum requires a Switch Transformer with TopKMoE experts')

        self.coefficients = dict.fromkeys(self.parameters_by_expert, self.base_momentum)
        self.smoothed_conflict = dict.fromkeys(self.parameters_by_expert, 0.0)

    def coefficient(self, param_key):
        expert_name = self.expert_by_parameter.get(param_key)
        return self.coefficients.get(expert_name, self.base_momentum)

    @torch.no_grad()
    def update(self, global_delta, global_momentum):
        for name, keys in self.parameters_by_expert.items():
            delta = torch.cat([global_delta[key].reshape(-1) for key in keys])
            momentum = torch.cat([global_momentum[key].reshape(-1) for key in keys])
            if delta.dtype in (torch.float16, torch.bfloat16):
                delta, momentum = delta.float(), momentum.float()
            delta_norm, momentum_norm, dot = torch.stack(
                (delta.norm(), momentum.norm(), torch.dot(delta, momentum))
            ).tolist()
            if not all(math.isfinite(value) for value in (delta_norm, momentum_norm, dot)):
                continue
            if min(delta_norm, momentum_norm) <= self.MIN_NORM:
                continue

            cosine = dot / (delta_norm * momentum_norm)
            conflict = min(1.0, max(0.0, -cosine))
            if self.mode == 'ema':
                previous = self.smoothed_conflict[name]
                smoothed = self.ema_decay * previous + (1.0 - self.ema_decay) * conflict
                self.smoothed_conflict[name] = smoothed
                conflict = self.ema_strength * smoothed
            self.coefficients[name] = self.base_momentum * (1.0 - conflict)
