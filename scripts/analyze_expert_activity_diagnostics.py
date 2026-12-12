#!/usr/bin/env python3
"""Analyze the association between expert routing exposure and momentum quality.

Example:
  python scripts/analyze_expert_activity_diagnostics.py \
    checkpoints/CIFAR10/dirichlet0.1/<experiment>/expert_activity_diagnostics.csv

The report separates pooled same-round associations, within-expert temporal
associations, and lagged associations (exposure at t-1 vs momentum metric at t).
Correlations are descriptive, not causal.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


ACTIVITY_METRICS = ("token_exposure_ratio", "active_client_fraction")
MOMENTUM_METRICS = (
    "momentum_update_cosine",
    "momentum_projection_ratio",
    "momentum_update_norm_ratio",
)
OUTPUT_FIELDS = (
    "analysis_scope",
    "moe_layer",
    "expert",
    "activity_metric",
    "momentum_metric",
    "n",
    "pearson_r",
    "spearman_rho",
)


def number(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def average_ranks(values):
    """Return one-based average ranks, handling tied values."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank = ((i + 1) + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = rank
        i = j
    return ranks


def pearson(x, y):
    n = len(x)
    if n < 3:
        return None
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    dx = [v - mean_x for v in x]
    dy = [v - mean_y for v in y]
    denom = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    if denom <= 1e-15:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / denom


def correlation(x, y):
    pairs = [
        (number(a), number(b))
        for a, b in zip(x, y)
    ]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if len(pairs) < 3:
        return len(pairs), None, None
    xs = [a for a, _ in pairs]
    ys = [b for _, b in pairs]
    p = pearson(xs, ys)
    s = pearson(average_ranks(xs), average_ranks(ys))
    return len(pairs), p, s


def fmt(value):
    return "" if value is None else f"{value:.6f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="expert_activity_diagnostics.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output summary CSV (default: expert_activity_correlation.csv beside input)",
    )
    args = parser.parse_args()

    with args.csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"No diagnostic rows found in {args.csv_path}")

    by_layer = defaultdict(list)
    by_expert = defaultdict(list)
    for row in rows:
        row["round_num"] = int(row["round"])
        by_layer[row["moe_layer"]].append(row)
        by_expert[(row["moe_layer"], row["expert_name"])].append(row)

    report = []

    def add(scope, layer, expert, activity, momentum, pairs):
        n, p, s = correlation(
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
        )
        report.append({
            "analysis_scope": scope,
            "moe_layer": layer,
            "expert": expert,
            "activity_metric": activity,
            "momentum_metric": momentum,
            "n": n,
            "pearson_r": fmt(p),
            "spearman_rho": fmt(s),
        })

    for layer, layer_rows in sorted(by_layer.items()):
        layer_rows.sort(key=lambda row: (row["round_num"], row["expert_name"]))

        for activity in ACTIVITY_METRICS:
            for momentum in MOMENTUM_METRICS:
                # Pooled contemporaneous association, within a MoE layer.
                pairs = [
                    (row.get(activity), row.get(momentum))
                    for row in layer_rows
                ]
                add("pooled_same_round", layer, "ALL", activity, momentum, pairs)

                # Lagged association: exposure at t-1 against momentum quality at t.
                lagged = []
                for (expert_layer, expert), expert_rows in by_expert.items():
                    if expert_layer != layer:
                        continue
                    ordered = sorted(expert_rows, key=lambda row: row["round_num"])
                    previous = None
                    for row in ordered:
                        if previous is not None and row["round_num"] == previous["round_num"] + 1:
                            lagged.append((previous.get(activity), row.get(momentum)))
                        previous = row
                add("lag1_exposure_to_momentum", layer, "ALL", activity, momentum, lagged)

                # Time-series association for each individual expert.
                for (expert_layer, expert), expert_rows in sorted(by_expert.items()):
                    if expert_layer != layer:
                        continue
                    add(
                        "per_expert_time_series",
                        layer,
                        expert,
                        activity,
                        momentum,
                        [(row.get(activity), row.get(momentum)) for row in expert_rows],
                    )

                # Cross-sectional association among experts at each round;
                # summarize the round-wise Spearman coefficients.
                round_groups = defaultdict(list)
                for row in layer_rows:
                    round_groups[row["round_num"]].append(row)
                round_rhos = []
                for round_rows in round_groups.values():
                    n, _, rho = correlation(
                        [row.get(activity) for row in round_rows],
                        [row.get(momentum) for row in round_rows],
                    )
                    if n >= 3 and rho is not None:
                        round_rhos.append(rho)
                report.append({
                    "analysis_scope": "mean_roundwise_cross_sectional",
                    "moe_layer": layer,
                    "expert": "MEAN_ROUNDS",
                    "activity_metric": activity,
                    "momentum_metric": momentum,
                    "n": len(round_rhos),
                    "pearson_r": "",
                    "spearman_rho": fmt(
                        sum(round_rhos) / len(round_rhos) if round_rhos else None
                    ),
                })

    output = args.output or args.csv_path.with_name("expert_activity_correlation.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(report)

    print(f"Input rows: {len(rows)}")
    print(f"MoE layers: {len(by_layer)} | experts: {len(by_expert)}")
    print(f"Correlation report: {output}")
    print("Interpretation:")
    print("  cosine > 0: historical momentum and current update point in similar directions")
    print("  projection ratio > 0: historical momentum reinforces the current update direction")
    print("  projection ratio < 0: historical momentum opposes the current update direction")
    print("  norm ratio: magnitude of beta*momentum relative to the current update")
    print("  lag1: previous-round exposure vs current-round momentum metric")
    print("Correlations are descriptive; do not interpret them as causal effects.")


if __name__ == "__main__":
    main()
