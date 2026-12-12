"""Client agreement and historical momentum for Switch experts only."""
import logging
import math

import torch

from servers.expert_momentum import ExpertMomentum

logger = logging.getLogger(__name__)


class ExpertConsensus(ExpertMomentum):
    """Reuse the original per-expert grouping, including each independent head."""

    def __init__(self, model, config, total_rounds):
        super().__init__(model, config, total_rounds)
        self.adaptive = config.get('expert_aggregation', 'equal') == 'consensus'
        self.temperature = config.get('consensus_temperature', 1.0)
        self.mix = config.get('consensus_uniform_mix', 0.5)
        self.strength = config.get('consensus_strength', 0.5)
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError('consensus_temperature must be finite and positive')
        if not (0 <= self.mix <= 1 and 0 <= self.strength <= 1):
            raise ValueError('consensus_uniform_mix and consensus_strength must be in [0,1]')
        self.stats = []
        logger.info('ExpertConsensus aggregation=%s momentum=%s temperature=%g mix=%g strength=%g',
                    config.get('expert_aggregation', 'equal'), self.mode, self.temperature, self.mix, self.strength)

    def decide(self, updates, history, previous_beta):
        """Return client weights, beta, mean pair cosine and mean history cosine.

        Rows are raw local deltas from the SAME broadcast lookahead. Never use
        reweighted deltas to infer the reliability of the historical direction.
        """
        n = len(updates)
        weights = updates.new_full((n,), 1.0 / n)
        norms = updates.norm(dim=1)
        valid = norms > self.MIN_NORM
        k = int(valid.sum())
        if k < 2:
            return weights, self.base_momentum, None, None

        unit = updates[valid] / norms[valid, None]
        pair = unit @ unit.T
        pair.fill_diagonal_(0)
        q = (pair.sum(dim=1) / (k - 1)).clamp(-1, 1)
        agreement = q.mean().item()
        Q = max(0., agreement)
        beta = self.base_momentum
        H = None
        score = q
        length = history.norm().item()
        if length > self.MIN_NORM:
            direction = history / length
            h = (unit @ direction).clamp(-1, 1)
            H = h.mean().item()
            opposition = max(0., -H)
            # History can compensate a minority, but loses influence if
            # peers agree or collectively oppose the historical direction.
            lam = 0.5 * (1 - Q) * (1 - opposition)
            score = (1 - lam) * q + lam * h
            if self.mode == 'consensus':
                # A small backward correction after lookahead is weak evidence.
                backward = max(0., -(norms[valid] * h).sum().item() / n)
                scale = min(1., backward / max(previous_beta * length, self.MIN_NORM))
                beta *= 1 - self.strength * Q * opposition * scale

        if self.adaptive:
            # Keep zero updates neutral and preserve their equal mass.
            p = torch.softmax(score / self.temperature, dim=0)
            weights[valid] = self.mix / n + (1 - self.mix) * (k / n) * p
        return weights, beta, agreement, H

    @torch.no_grad()
    def client_weights(self, deltas, momentum, active_indices_by_expert=None,
                       active_parameter_keys=None):
        self.round += 1
        by_key = {}
        client_count = len(next(iter(deltas.values())))
        for name, expert_keys in self.parameters_by_expert.items():
            keys = expert_keys
            if active_parameter_keys is not None:
                keys = tuple(key for key in keys if key in active_parameter_keys)
            if not keys:
                continue
            if active_indices_by_expert is None:
                indices = list(range(client_count))
            else:
                indices = list(active_indices_by_expert.get(name, ()))
            if not indices:
                continue
            history = torch.cat([momentum[key].reshape(-1) for key in keys]).float()
            updates = torch.cat([
                torch.stack([deltas[key][i] for i in indices]).flatten(1)
                for key in keys
            ], dim=1).float()
            weights, beta, q, h = self.decide(updates, history, self.coefficients[name])
            self.coefficients[name] = beta
            if self.adaptive:
                value = (
                    {'indices': indices, 'weights': weights.tolist()}
                    if active_indices_by_expert is not None
                    else weights.tolist()
                )
                by_key.update(dict.fromkeys(keys, value))
            if self.log_interval:
                self.stats.append((q, h, beta, weights.max().item()))
        if self.log_interval and (self.round % self.log_interval == 0 or self.round == self.total_rounds):
            def mean(index):
                values = [row[index] for row in self.stats if row[index] is not None]
                return sum(values) / len(values) if values else float('nan')

            logger.info('[ExpertConsensus rounds %d-%d] pair_cos=%.4f history_cos=%.4f '
                        'beta_mean=%.4f max_weight_mean=%.4f valid_pairs_groups=%d/%d',
                        self.window_start, self.round, mean(0), mean(1), mean(2), mean(3),
                        sum(row[0] is not None for row in self.stats), len(self.stats))
            self.stats.clear()
            self.window_start = self.round + 1
        return by_key
