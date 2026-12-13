"""Apply historical semantic regression only to trainable expert parameters."""
import logging
from collections import defaultdict

import numpy as np
import torch

from models.expert_parameters import switch_expert_parameter_groups
from servers.semantic_regression import SemanticRegression

logger = logging.getLogger(__name__)


def _pair_correlation(p, y):
    """Pearson correlation of pairwise JSD and raw update cosine (valid pairs)."""
    if len(p) < 3:
        return np.nan
    left, right = np.triu_indices(len(p), 1)
    a, b = p[left], p[right]
    mid = (a + b) / 2
    js = .5 * (np.sum(a * np.log(np.maximum(a, 1e-12) / np.maximum(mid, 1e-12)), axis=1)
               + np.sum(b * np.log(np.maximum(b, 1e-12) / np.maximum(mid, 1e-12)), axis=1))
    norms = np.linalg.norm(y, axis=1)
    valid = (norms[left] * norms[right]) > 1e-20
    cos = (y @ y.T)[left, right][valid] / (norms[left] * norms[right])[valid]
    js = js[valid]
    if len(js) < 3 or np.std(js) < 1e-8 or np.std(cos) < 1e-8:
        return np.nan
    return float(np.corrcoef(js, cos)[0, 1])


class ExpertSemanticBias:
    def __init__(self, model, config, total_rounds):
        self.groups = {}
        self.models = {}
        self.num_classes = model.num_classes
        self.interval = int(config.get('semantic_log_interval', 25))
        self.total_rounds = total_rounds
        scope = config.get('semantic_scope', 'all')
        if scope not in ('all', 'head') or self.interval < 0:
            raise ValueError('Invalid semantic_scope or semantic_log_interval')
        trainable = {k for k, p in model.named_parameters() if p.requires_grad}
        opts = dict(decay=float(config.get('semantic_decay', .95)),
                    ridge=float(config.get('semantic_ridge', .001)),
                    warmup=int(config.get('semantic_warmup', 10)),
                    strength=float(config.get('semantic_strength', 1.)),
                    max_ratio=float(config.get('semantic_max_ratio', .5)))
        for name, keys in switch_expert_parameter_groups(model).items():
            parts = defaultdict(list)
            for key in sorted(keys & trainable):
                part = 'head' if key.startswith(name + '.head.') else 'other'
                if scope == 'all' or part == 'head':
                    parts[part].append(key)
            for part, keys in parts.items():
                self.groups[name, part] = keys
                self.models[name, part] = SemanticRegression(**opts)
        if not self.groups:
            raise ValueError('Semantic bias scope contains no trainable expert parameters')
        logger.info('Expert semantic bias | scope=%s groups=%d classes=%d options=%s',
                    scope, len(self.groups), self.num_classes, opts)

    @torch.no_grad()
    def corrections(self, deltas, metadata, count, masks=None, round_index=0):
        if metadata is None or len(metadata) != count or count == 0:
            raise ValueError('Semantic bias requires one aligned route histogram per client')
        if masks is not None and len(masks) != count:
            raise ValueError('Semantic bias requires aligned active masks')
        diagnose = self.interval > 0 and (round_index == 0 or
                   (round_index + 1) % self.interval == 0 or round_index + 1 == self.total_rounds)
        corrections, summaries = {}, defaultdict(list)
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
                    summaries[part].append(dict(valid=0, history=self.models[name, part].rounds,
                                                ready=0, rank=0, r2=np.nan, drift=np.nan,
                                                ratio=0., clipped=0, cosine=1., corr=np.nan,
                                                cancellation=np.nan))
                continue
            def flatten(tensors):
                return np.concatenate([t.detach().float().cpu().reshape(-1).numpy() for t in tensors])
            y = np.stack([flatten([deltas[k][i] for k in keys]) for i in valid])
            raw = flatten([sum(deltas[k][i] for i in cohort) / len(cohort) for k in keys])
            p = np.stack(profiles)
            correction, info = self.models[name, part].step(p, y, raw, len(cohort), diagnose)
            if info['ready'] and np.any(correction):
                pos = 0
                for key in keys:
                    ref = deltas[key][0]
                    size = ref.numel()
                    corrections[key] = torch.from_numpy(correction[pos:pos+size].copy()).reshape_as(ref).to(ref)
                    pos += size
            if diagnose:
                info['corr'] = _pair_correlation(p, y)
                individual_norms = np.linalg.norm(y, axis=1).sum()
                info['cancellation'] = (1. - float(np.linalg.norm(y.sum(axis=0))) / individual_norms
                                        if individual_norms > 1e-20 else np.nan)
                summaries[part].append(info)
        if diagnose:
            for part, rows in summaries.items():
                def avg(key):
                    values = [r[key] for r in rows if np.isfinite(r[key])]
                    return f'{np.mean(values):.4f}' if values else 'NA'
                ready = sum(r['ready'] for r in rows)
                logger.info('SemanticBias | round=%d part=%s groups=%d ready=%d valid=%s history=%s '
                            'rank=%s ref_tv=%s heldout_r2=%s jsd_cos_r=%s raw_cancel=%s '
                            'correction_ratio=%s clipped=%d raw_corrected_cos=%s',
                            round_index + 1, part, len(rows), ready, avg('valid'), avg('history'),
                            avg('rank'), avg('drift'), avg('r2'), avg('corr'), avg('cancellation'),
                            avg('ratio'), sum(r['clipped'] for r in rows), avg('cosine'))
        return corrections
