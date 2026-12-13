"""Server-only semantic unmixing of expert deltas, using gate exposure metadata."""
import logging
from collections import defaultdict

import numpy as np
import torch

from models.expert_parameters import switch_expert_parameter_groups
from servers.semantic_unmixing import SemanticUnmixing

logger = logging.getLogger(__name__)
PROBE_KEY = "__unmix_head_probe__"


def class_probe_cos(memory, metadata, cohort, expert_name):
    """Mean cosine against sampled negative per-class CE head gradients."""
    if memory is None:
        return float("nan"), 0
    cosines = []
    for i in cohort:
        vectors = metadata[i].get(PROBE_KEY, {}).get(expert_name, {})
        for cls, vector in vectors.items():
            cls = int(cls)
            vector = np.asarray(vector, dtype=np.float32)
            if not 0 <= cls < memory.shape[0] or vector.shape != (memory.shape[1],):
                raise ValueError("Malformed expert class-gradient probe")
            direction = memory[cls]
            norm = float(np.linalg.norm(direction)) * float(np.linalg.norm(vector))
            if norm > 1e-12 and np.isfinite(norm):
                cos = float(np.dot(direction, vector) / norm)
                if np.isfinite(cos):
                    cosines.append(np.clip(cos, -1., 1.))
    return (float(np.mean(cosines)), len(cosines)) if cosines else (float("nan"), 0)


class ExpertSemanticUnmix:
    def __init__(self, model, config, total_rounds):
        self.groups = {}
        self.models = {}
        self.num_classes = model.num_classes
        self.interval = int(config.get('unmix_log_interval', 50))
        self.total_rounds = total_rounds
        scope = config.get('unmix_scope', 'all')
        if scope not in ('all', 'head') or self.interval < 0:
            raise ValueError('Invalid unmix_scope or unmix_log_interval')
        trainable = {k for k, p in model.named_parameters() if p.requires_grad}
        opts = dict(ridge=float(config.get('unmix_ridge', .1)),
                    warmup=int(config.get('unmix_warmup', 10)),
                    strength=float(config.get('unmix_strength', 1.)),
                    max_ratio=float(config.get('unmix_max_ratio', .5)))
        for name, keys in switch_expert_parameter_groups(model).items():
            parts = defaultdict(list)
            for key in sorted(keys & trainable):
                part = 'head' if key.startswith(name + '.head.') else 'ffn_or_other'
                if scope == 'all' or part == 'head':
                    parts[part].append(key)
            for part, keys in parts.items():
                self.groups[name, part] = keys
                self.models[name, part] = SemanticUnmixing(**opts)
        if not self.groups:
            raise ValueError('Semantic unmix scope contains no trainable expert parameters')
        logger.info('Expert semantic unmix | scope=%s groups=%d classes=%d options=%s',
                    scope, len(self.groups), self.num_classes, opts)

    @torch.no_grad()
    def corrections(self, deltas, metadata, count, masks=None, round_index=0):
        if metadata is None or len(metadata) != count or count == 0:
            raise ValueError('Semantic unmix requires aligned route exposure metadata')
        if masks is not None and len(masks) != count:
            raise ValueError('Semantic unmix requires aligned active masks')
        diagnose = self.interval > 0 and (round_index == 0 or
                   (round_index + 1) % self.interval == 0 or round_index + 1 == self.total_rounds)
        corrections = {}
        for (name, part), keys in self.groups.items():
            cohort = [i for i in range(count) if masks is None or name in masks[i]]
            if not cohort:
                continue
            valid, profiles = [], []
            for i in cohort:
                hist = metadata[i].get(name)
                if hist is None:
                    continue
                hist = np.asarray(hist, dtype=np.float32)
                if hist.shape != (self.num_classes,) or not np.isfinite(hist).all() or (hist < 0).any():
                    raise ValueError('Invalid semantic route histogram for ' + name)
                if hist.sum() > 0:
                    profiles.append(hist / hist.sum())
                    valid.append(i)
            if not valid:
                if diagnose:
                    logger.info('SemanticUnmix round=%d expert=%s part=%s valid=0 skipped=no_exposure',
                                round_index + 1, name, part)
                continue

            def flatten(tensors):
                return np.concatenate([t.detach().float().cpu().reshape(-1).numpy() for t in tensors])
            y = np.stack([flatten([deltas[k][i] for k in keys]) for i in valid])
            raw = flatten([sum(deltas[k][i] for i in cohort) / len(cohort) for k in keys])
            p = np.stack(profiles)
            if not np.isfinite(y).all() or not np.isfinite(raw).all():
                if diagnose:
                    logger.warning('SemanticUnmix round=%d expert=%s part=%s skipped=nonfinite_delta',
                                   round_index + 1, name, part)
                continue
            memory = self.models[name, part]
            prior_cos, prior_n = (class_probe_cos(memory.memory, metadata, cohort, name)
                                  if diagnose and part == 'head' else (float("nan"), 0))
            bias, info = memory.step(p, y, raw, len(cohort), diagnose)
            fitted_cos, fitted_n = (class_probe_cos(memory.memory, metadata, cohort, name)
                                    if diagnose and part == 'head' else (float("nan"), 0))
            if np.any(bias):
                pos = 0
                for key in keys:
                    ref = deltas[key][0]
                    size = ref.numel()
                    corrections[key] = torch.from_numpy(bias[pos:pos + size].copy()).reshape_as(ref).to(ref)
                    pos += size
            if diagnose:
                logger.info(
                    'SemanticUnmix round=%d expert=%s part=%s valid=%d cohort=%d '
                    'history=%d rank=%d seen=%d ready=%d prior_error=%.5g fit_error=%.5g '
                    'loo_error=%.5g loo_mean_error=%.5g ref_tv=%.5g '
                    'raw_norm=%.5g correction_ratio=%.5g clipped=%d corrected_cos=%.5g '
                    'prior_class_ce_cos=%.5g prior_ce_pairs=%d fitted_class_ce_cos=%.5g fitted_ce_pairs=%d',
                    round_index + 1, name, part, info['valid'], len(cohort),
                    info['history'], info['rank'], info['seen'], info['ready'],
                    info['prior_error'], info['fit_error'], info['loo_error'],
                    info['loo_mean_error'], info['drift'], info['raw_norm'],
                    info['ratio'], info['clipped'], info['cosine'],
                    prior_cos, prior_n, fitted_cos, fitted_n)
        return corrections
