"""Read-only diagnostics for fixed-beta, equal/active FedACG."""
import csv
import copy
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from models.expert_parameters import switch_expert_parameter_groups

EPS = 1e-8


def distribution(counts):
    total = sum(counts)
    return [x / total for x in counts] if total > 0 else None


def js_divergence(a, b):
    """Base-2 JS divergence; missing observations are not zero divergence."""
    if a is None or b is None:
        return None
    middle = [(x + y) / 2 for x, y in zip(a, b)]
    def kl(p):
        return sum(x * math.log2(x / m) for x, m in zip(p, middle) if x > 0)
    return (kl(a) + kl(b)) / 2


def entropy(p):
    return -sum(x * math.log2(x) for x in p if x > 0) if p else None


def mean(values):
    return sum(values) / len(values) if values else None


def finite(value):
    return value if math.isfinite(value) else None


def csv_append(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.exists() or path.stat().st_size == 0
    # No persistent handles: trainer is pickled for multiprocessing.
    with path.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if header:
            writer.writeheader()
        writer.writerows({k: format(v, '.8g') if isinstance(v, float) else v
                         for k, v in row.items()} for row in rows)


def parameter_subgroups(name, keys):
    """FFN matrices and independent classifier, without including routers."""
    result = {}
    for key in keys:
        suffix = key[len(name)+1:]
        if suffix.startswith('head.'):
            part = 'head'
        elif suffix.startswith(('0.', 'ffn.0.')):
            part = 'fc1'
        elif suffix.startswith(('3.', 'ffn.3.')):
            part = 'fc2'
        else:
            part = 'projection_or_other'
        result.setdefault(part, []).append(key)
    return result


@torch.no_grad()
def geometry(keys, local_deltas, history, beta, active, class_counts=None):
    """Build small client Gram matrices one parameter tensor at a time.

    All client deltas are measured from the identical broadcast lookahead.
    Zero/non-finite vectors are excluded from cosine denominators, not averages.
    """
    n = len(active)
    gram = torch.zeros((n, n), dtype=torch.float64)
    hist_dot = torch.zeros(n, dtype=torch.float64)
    hist_sq = 0.0
    uniform_sq, active_sq = 0.0, 0.0
    active_idx = [i for i, flag in enumerate(active) if flag]
    for key in sorted(keys):
        x = torch.stack([v.detach().reshape(-1).float().cpu() for v in local_deltas[key]])
        h = history[key].detach().reshape(-1).float().cpu()
        gram += (x @ x.T).double()
        hist_dot += (x @ h).double()
        hist_sq += float(torch.dot(h, h))
        uniform_sq += float(x.mean(dim=0).square().sum())
        if active_idx:
            active_sq += float(x[active_idx].mean(dim=0).square().sum())
    valid = torch.isfinite(gram.diag()) & (gram.diag() > EPS ** 2)
    norms = gram.diag().clamp_min(0).sqrt()
    valid_idx = valid.nonzero(as_tuple=True)[0]
    pairs = []
    paired = []
    if len(valid_idx) >= 2:
        sub = gram[valid_idx][:, valid_idx]
        denom = norms[valid_idx][:, None] * norms[valid_idx][None, :]
        cos = (sub / denom).clamp(-1, 1)
        tri = torch.triu_indices(len(valid_idx), len(valid_idx), offset=1)
        values = cos[tri[0], tri[1]].tolist()
        pairs = [v for v in values if math.isfinite(v)]
        if class_counts is not None:
            ps = [distribution(c) for c in class_counts]
            ids = valid_idx.tolist()
            for a, b, v in zip(tri[0].tolist(), tri[1].tolist(), values):
                js = js_divergence(ps[ids[a]], ps[ids[b]])
                if js is not None and math.isfinite(v):
                    paired.append((js, v))
    hist_norm = math.sqrt(max(hist_sq, 0))
    hc = []
    if math.isfinite(hist_norm) and hist_norm > EPS:
        hcos = (hist_dot[valid] / (norms[valid] * hist_norm)).clamp(-1, 1)
        hc = hcos[torch.isfinite(hcos)].tolist()
    # Uniform counterfactual uses all selected clients, including zero updates.
    all_finite = bool(torch.isfinite(gram).all())
    uniform_norm = math.sqrt(max(uniform_sq, 0)) if all_finite and n else None
    avg_norm = float(norms.mean()) if all_finite and n else None
    active_norm = None
    active_retention = None
    if active_idx and all_finite:
        active_norm = math.sqrt(max(active_sq, 0))
        active_mean_norm = float(norms[active_idx].mean())
        if active_mean_norm > EPS:
            active_retention = min(1., active_norm / active_mean_norm)
    retention = min(1., uniform_norm / avg_norm) if avg_norm and avg_norm > EPS else None
    parallel = None
    orthogonal = None
    if uniform_norm is not None and math.isfinite(hist_norm) and hist_norm > EPS:
        parallel = finite(float(hist_dot.mean()) / hist_norm)
        if parallel is not None:
            orthogonal = math.sqrt(max(uniform_norm**2 - parallel**2, 0))
    def std(values):
        m = mean(values)
        return math.sqrt(sum((v-m)**2 for v in values)/len(values)) if values else None
    corr = None
    if len(paired) >= 3:
        x, y = zip(*paired)
        xm, ym = mean(x), mean(y)
        denom = math.sqrt(sum((v-xm)**2 for v in x) * sum((v-ym)**2 for v in y))
        if denom > 1e-15:
            corr = sum((a-xm)*(b-ym) for a,b in paired)/denom
    return {
        'pair_class_js_cos_n': len(paired),
        'pair_class_js_cos_pearson': corr,
        'valid_clients': len(valid_idx),
        'valid_pairs': len(pairs),
        'pairwise_cos_mean': mean(pairs),
        'pairwise_cos_std': std(pairs),
        'pairwise_conflict_ratio': mean([v < 0 for v in pairs]),
        'client_update_norm_cv': float(norms.std(unbiased=False))/avg_norm if avg_norm and avg_norm > EPS else None,
        'update_retention_ratio': retention,
        'update_cancellation_ratio': 1-retention if retention is not None else None,
        'uniform_update_norm': uniform_norm,
        'active_only_update_norm': active_norm,
        'active_only_update_retention_ratio': active_retention,
        'history_valid_clients': len(hc),
        'client_history_cos_mean': mean(hc),
        'client_history_cos_std': std(hc),
        'client_history_conflict_ratio': mean([v < 0 for v in hc]),
        'history_parallel_signed': parallel,
        'history_parallel_norm': abs(parallel) if parallel is not None else None,
        'history_orthogonal_norm': orthogonal,
        'lookahead_norm': finite(beta * hist_norm),
    }


class ExpertUpdateDiagnostics:
    def __init__(self, model, output_dir, group_interval=10):
        self.groups = switch_expert_parameter_groups(model)
        self.expert_classifier_pooling = getattr(model, "expert_classifier_pooling", "cls")
        self.output_dir = Path(output_dir)
        self.group_interval = int(group_interval)
        if self.group_interval < 0:
            raise ValueError('expert_parameter_log_interval must be nonnegative')
        self.previous_class = {}
        self.previous_cls_class = {}

    def routing(self, name, client_counts, details):
        counts = [int(c.get(name, 0)) for c in client_counts]
        total = sum(counts)
        n = len(counts)
        ess = total**2 / sum(c*c for c in counts) / n if total and n else None
        records = [d.get(name, {}) for d in details]
        def summarize(field, previous):
            histograms = [r.get(field, []) for r in records]
            valid = [h for h in histograms if h and sum(h) > 0]
            combined = [sum(h[i] for h in valid) for i in range(len(valid[0]))] if valid else []
            p = distribution(combined)
            old = previous.get(name)
            previous[name] = p  # an inactive round must break adjacency
            ps = [distribution(h) for h in valid]
            js = [js_divergence(ps[i], ps[j]) for i in range(len(ps)) for j in range(i+1, len(ps))]
            return entropy(p), js_divergence(old, p), mean(js)
        ent, temporal, cross = summarize('class_counts', self.previous_class)
        cls_ent, cls_temporal, cls_cross = summarize('cls_class_counts', self.previous_cls_class)
        cls_counts = [int(r.get('cls_count', 0)) for r in records]
        gate = sum(r.get('gate_mass', 0.) for r in records)
        cls_gate = sum(r.get('cls_gate_mass', 0.) for r in records)
        return {
            'token_count': total, 'active_clients': sum(c > 0 for c in counts),
            'participating_clients': n, 'client_exposure_ess_ratio': ess,
            'gate_mass': gate, 'mean_gate': gate / total if total else None,
            'cls_token_count': sum(cls_counts),
            'cls_active_client_fraction': sum(c > 0 for c in cls_counts)/n if n else None,
            'cls_gate_mass': cls_gate,
            'expert_class_entropy': ent, 'temporal_class_js': temporal,
            'cross_client_class_js': cross, 'cls_class_entropy': cls_ent,
            'temporal_cls_class_js': cls_temporal, 'cross_client_cls_class_js': cls_cross,
        }

    @torch.no_grad()
    def measure(self, round_index, local_deltas, server, counts, details, final_round=False):
        if not counts or len(counts) != len(details):
            raise ValueError("routing records must align with local deltas")
        if any(len(local_deltas[k]) != len(counts) for keys in self.groups.values() for k in keys):
            raise ValueError("one local delta per participating client is required")
        rows, subrows = [], []
        for name, keys in self.groups.items():
            beta = float(server._momentum_coefficient(sorted(keys)[0]))
            meta = self.routing(name, counts, details)
            active = [c.get(name, 0) > 0 for c in counts]
            common = {'round': round_index, 'expert_name': name,
                      'aggregation': 'active' if getattr(server, 'active_expert_aggregation', False) else 'equal'}
            rows.append((keys, {**common, **meta, **geometry(keys, local_deltas, server.global_momentum, beta, active,
                                                              [d.get(name, {}).get("class_counts", []) for d in details])}))
            if self.group_interval and (round_index == 1 or round_index % self.group_interval == 0 or final_round):
                for part, subkeys in parameter_subgroups(name, keys).items():
                    # Use the token population that actually reaches the head.
                    cls_head = part == 'head' and self.expert_classifier_pooling == 'cls'
                    mask = [d.get(name, {}).get('cls_count', 0) > 0 for d in details] if cls_head else active
                    subrows.append((subkeys, {**common, 'parameter_group': part,
                                    'active_clients': sum(mask),
                                    **geometry(subkeys, local_deltas, server.global_momentum, beta, mask,
                                               [d.get(name, {}).get("cls_class_counts" if cls_head else "class_counts", []) for d in details])}))
        return rows, subrows

    @torch.no_grad()
    def write(self, measured, before, after):
        for rows, filename in zip(measured, ('expert_diagnostics.csv', 'expert_parameter_diagnostics.csv')):
            result = []
            for keys, row in rows:
                sq = sum(float((after[k].detach().float()-before[k].detach().float()).square().sum()) for k in keys)
                row['actual_global_update_norm'] = finite(math.sqrt(max(sq, 0)))
                result.append(row)
            csv_append(self.output_dir / filename, result)


@torch.no_grad()
def functional_probe(model, before, after, expert_keys, dataset, device, output_dir,
                     round_index, sample_count=1024, batch_size=128, source='test'):
    """Evaluate four temporary states, with fixed inputs and isolated RNG.

    The normal training model is never mutated. The diagnostic dataset must
    not be used for model selection when it is the existing test dataset.
    """
    if not len(dataset):
        raise ValueError('empty diagnostic dataset')
    rng_py, rng_np = random.getstate(), np.random.get_state()
    # fork_rng protects CPU and CUDA generators, including on other devices.
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        try:
            indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(9271))[:sample_count].tolist()
            loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False,
                                num_workers=0, generator=torch.Generator().manual_seed(9271))
            # Cache fixed inputs once so every candidate sees identical data.
            random.seed(9271)
            np.random.seed(9271)
            torch.manual_seed(9271)
            batches = list(loader)
            probe = copy.deepcopy(model).to(device).eval()
            results = {}
            for label, expert_after, shared_after in [('A', False, False), ('B', True, False),
                                                     ('C', False, True), ('D', True, True)]:
                state = {k: (after[k] if (expert_after if k in expert_keys else shared_after) else before[k])
                         for k in before}
                probe.load_state_dict(state)
                loss, correct, total = 0., 0, 0
                for images, targets in batches:
                    images, targets = images.to(device), targets.to(device)
                    logits = probe(images)['logit']
                    loss += F.cross_entropy(logits, targets, reduction='sum').item()
                    correct += (logits.argmax(dim=1) == targets).sum().item()
                    total += targets.numel()
                results[label] = (100. * correct/total, loss/total)
            row = {'round': round_index, 'dataset_source': source, 'samples': total}
            for name, (acc, loss) in results.items():
                row.update({name+'_acc': acc, name+'_loss': loss})
            row.update({'expert_acc_gain_pp': row['D_acc']-row['C_acc'],
                        'shared_acc_gain_pp': row['D_acc']-row['B_acc'],
                        'expert_loss_reduction': row['C_loss']-row['D_loss'],
                        'shared_loss_reduction': row['B_loss']-row['D_loss']})
            csv_append(Path(output_dir)/'expert_functional_diagnostics.csv', [row])
        finally:
            random.setstate(rng_py)
            np.random.set_state(rng_np)
