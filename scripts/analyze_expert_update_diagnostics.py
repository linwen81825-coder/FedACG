#!/usr/bin/env python3
"""Compact descriptive diagnosis; no p-values or causal claims."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def read(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def corr(rows, x, y):
    pairs = [(number(r.get(x)), number(r.get(y))) for r in rows]
    pairs = [(a,b) for a,b in pairs if a is not None and b is not None]
    if len(pairs) < 3:
        return len(pairs), None
    a,b = zip(*pairs)
    am,bm = mean(a),mean(b)
    den = math.sqrt(sum((v-am)**2 for v in a)*sum((v-bm)**2 for v in b))
    return len(pairs), sum((v-am)*(w-bm) for v,w in pairs)/den if den>1e-15 else None


def write(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment_dir', type=Path)
    args = parser.parse_args()
    root = args.experiment_dir
    updates = read(root/'expert_diagnostics.csv')
    if not updates:
        raise ValueError('no diagnostics rows')
    old = {(r['round'],r['expert_name']):r for r in read(root/'expert_activity_diagnostics.csv')}
    for r in updates:
        r.update({k:v for k,v in old.get((r['round'],r['expert_name']),{}).items() if k not in r})
    max_round = max(int(r['round']) for r in updates)
    groups = defaultdict(list)
    for r in updates:
        phase = min(2, (int(r['round'])-1)*3//max_round)
        groups[(r['expert_name'],str(phase+1))].append(r)
        groups[(r['expert_name'],'all')].append(r)
    fields = ['pairwise_conflict_ratio','update_retention_ratio','client_history_conflict_ratio',
              'temporal_class_js','cross_client_class_js','pair_class_js_cos_pearson',
              'momentum_update_cosine','client_exposure_ess_ratio','actual_global_update_norm']
    stats, associations = [], []
    for (expert, phase), rows in sorted(groups.items()):
        for f in fields:
            values = [v for v in (number(r.get(f)) for r in rows) if v is not None]
            stats.append(dict(expert=expert,phase=phase,metric=f,n=len(values),
                              mean=mean(values) if values else None,median=median(values) if values else None))
        for x,y in [('temporal_class_js','momentum_update_cosine'),
                    ('cross_client_class_js','pairwise_conflict_ratio'),
                    ('client_exposure_ess_ratio','update_retention_ratio'),
                    ('client_history_conflict_ratio','update_retention_ratio')]:
            n,rho = corr(rows,x,y)
            associations.append(dict(expert=expert,phase=phase,x=x,y=y,n=n,pearson=rho))
    write(root/'expert_diagnostic_summary.csv',stats)
    write(root/'expert_diagnostic_associations.csv',associations)
    probe_file = root/'expert_functional_diagnostics.csv'
    if probe_file.exists():
        probe = read(probe_file)
        round_rows = defaultdict(list)
        for r in updates:
            round_rows[r['round']].append(r)
        joined = []
        for p in probe:
            row = dict(p)
            for f in fields:
                vals = [v for v in (number(r.get(f)) for r in round_rows[p['round']]) if v is not None]
                row[f] = mean(vals) if vals else None
            joined.append(row)
        write(root/'expert_functional_joined.csv',joined)
    print('Saved descriptive per-expert phase summary, associations and optional functional join.')


if __name__ == '__main__':
    main()
