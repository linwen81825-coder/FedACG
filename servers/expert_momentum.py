import math
import logging

import torch

from models.switch_transformer import TopKMoE

logger = logging.getLogger(__name__)


class ExpertMomentum:
    """Keep one lookahead coefficient for each Switch Transformer expert."""

    MIN_NORM = 1e-8

    def __init__(self, model, config, total_rounds=None):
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
        self.log_interval = int(config.get('expert_momentum_log_interval', 50))
        if self.log_interval < 0:
            raise ValueError('expert_momentum_log_interval must be nonnegative (0 disables logging)')
        self.total_rounds = total_rounds
        self.round = 0
        self._reset_window()
        if self.log_interval:
            logger.info('Expert momentum: mode=%s reference=%s base_beta=%.4f experts=%d log_interval=%d',
                        self.mode, 'previous',
                        self.base_momentum, len(self.coefficients), self.log_interval)

    def coefficient(self, param_key):
        expert_name = self.expert_by_parameter.get(param_key)
        return self.coefficients.get(expert_name, self.base_momentum)

    @torch.no_grad()
    def update(self, global_delta, global_momentum, active_experts=None,
               active_parameter_keys=None):
        self.round += 1
        for name, keys in self.parameters_by_expert.items():
            if active_experts is not None and name not in active_experts:
                continue
            if active_parameter_keys is not None:
                keys = tuple(key for key in keys if key in active_parameter_keys)
                if not keys:
                    continue
            delta = torch.cat([global_delta[key].reshape(-1) for key in keys])
            momentum = torch.cat([global_momentum[key].reshape(-1) for key in keys])
            if delta.dtype in (torch.float16, torch.bfloat16):
                delta, momentum = delta.float(), momentum.float()
            delta_norm, momentum_norm, dot = torch.stack(
                (delta.norm(), momentum.norm(), torch.dot(delta, momentum))
            ).tolist()
            if (not all(math.isfinite(value) for value in (delta_norm, momentum_norm, dot))
                    or min(delta_norm, momentum_norm) <= self.MIN_NORM):
                self._record(name, None)
                continue

            cosine = dot / (delta_norm * momentum_norm)
            conflict = min(1.0, max(0.0, -cosine))
            if self.mode == 'ema':
                previous = self.smoothed_conflict[name]
                smoothed = self.ema_decay * previous + (1.0 - self.ema_decay) * conflict
                self.smoothed_conflict[name] = smoothed
                conflict = self.ema_strength * smoothed
            self.coefficients[name] = self.base_momentum * (1.0 - conflict)
            self._record(name, cosine)

        if self.log_interval and (
            self.round % self.log_interval == 0 or self.round == self.total_rounds
        ):
            self._log_window()

    def _reset_window(self):
        self.window_start = self.round + 1
        self.window = {
            name: dict(count=0, valid=0, cosine_sum=0.0, negative=0,
                       beta_sum=0.0, beta_min=float('inf'), adjusted=0)
            for name in self.coefficients
        }

    def _record(self, name, cosine):
        if not self.log_interval:
            return
        stats = self.window[name]
        beta = self.coefficients[name]
        stats['count'] += 1
        stats['beta_sum'] += beta
        stats['beta_min'] = min(stats['beta_min'], beta)
        stats['adjusted'] += int(beta < self.base_momentum - 1e-8)
        if cosine is not None and math.isfinite(cosine):
            stats['valid'] += 1
            stats['cosine_sum'] += max(-1.0, min(1.0, cosine))
            stats['negative'] += int(cosine < 0.0)

    @staticmethod
    def _format_stats(stats):
        valid, count = stats['valid'], stats['count']
        cosine = f"{stats['cosine_sum'] / valid:.4f}" if valid else 'NA'
        negative = f"{100 * stats['negative'] / valid:.2f}%" if valid else 'NA'
        beta_mean = f"{stats['beta_sum'] / count:.4f}" if count else 'NA'
        beta_min = f"{stats['beta_min']:.4f}" if count else 'NA'
        adjusted = f"{100 * stats['adjusted'] / count:.2f}%" if count else 'NA'
        return (f"cos_mean={cosine} neg_cos={negative} "
                f"beta_mean={beta_mean} beta_min={beta_min} "
                f"adjusted={adjusted} valid={valid}/{count}")

    def _log_window(self):
        total = {key: sum(stats[key] for stats in self.window.values())
                 for key in ('count', 'valid', 'cosine_sum', 'negative', 'beta_sum', 'adjusted')}
        total['beta_min'] = min(stats['beta_min'] for stats in self.window.values())
        logger.info('[ExpertMomentum %s rounds %d-%d] %s', self.mode,
                    self.window_start, self.round, self._format_stats(total))
        logger.info('[ExpertMomentum per expert] %s', ' | '.join(
            f'{name}: {self._format_stats(stats)}'
            for name, stats in self.window.items()))
        self._reset_window()
