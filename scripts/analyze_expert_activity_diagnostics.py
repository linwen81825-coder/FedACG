#!/usr/bin/env python3
"""Describe associations between expert routing exposure and update/momentum metrics.

Input is diagnostics/expert_round.csv. All reported correlations are descriptive,
not causal. Pooled and lagged rows are not independent observations.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


ACTIVITY_METRICS = (
    "token_exposure_ratio",
    "active_client_fraction",
    "mean_active_optimizer_steps",
    "mean_selected_gate",
    "mean_router_probability",
    "update_client_fraction",
)
MOMENTUM_METRICS = (
    "momentum_update_cosine",
    "momentum_projection_ratio",
    "momentum_update_norm_ratio",
    "momentum_parallel_energy_ratio",
    "momentum_perpendicular_energy_ratio",
    "pairwise_conflict_rate",
    "mean_client_to_mean_cosine",
    "history_consensus_step_cosine",
    "history_consensus_relative_difference",
)
OUTPUT_FIELDS = (
    "analysis_scope",
    "moe_layer",
    "expert",
    "activity_metric",
    "outcome_metric",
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
    dx = [value - mean_x for value in x]
    dy = [value - mean_y for value in y]
    denominator = math.sqrt(
        sum(value * value for value in dx)
        * sum(value * value for value in dy)
    )
    if denominator <= 1e-15:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / denominator


def correlation(x, y):
    pairs = [
        (number(left), number(right))
        for left, right in zip(x, y)
    ]
    pairs = [
        (left, right)
        for left, right in pairs
        if left is not None and right is not None
    ]
    if len(pairs) < 3:
        return len(pairs), None, None
    xs = [left for left, _ in pairs]
    ys = [right for _, right in pairs]
    return (
        len(pairs),
        pearson(xs, ys),
        pearson(average_ranks(xs), average_ranks(ys)),
    )


def fmt(value):
    return "" if value is None else f"{value:.6f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_path",
        type=Path,
        help="path to diagnostics/expert_round.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output CSV (default: expert_activity_correlations.csv beside input)",
    )
    args = parser.parse_args()

    with args.csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"No diagnostic rows found in {args.csv_path}")

    required = {
        "round", "moe_layer", "expert_name",
        *ACTIVITY_METRICS, *MOMENTUM_METRICS,
    }
    missing = sorted(required - set(rows[0]))
    if missing:
        raise SystemExit(
            "Input is not the comprehensive expert_round.csv; missing columns: "
            + ", ".join(missing)
        )

    by_layer = defaultdict(list)
    by_expert = defaultdict(list)
    for row in rows:
        row["round_num"] = int(row["round"])
        by_layer[row["moe_layer"]].append(row)
        by_expert[(row["moe_layer"], row["expert_name"])].append(row)

    report = []

    def add(scope, layer, expert, activity, outcome, pairs):
        n, pearson_r, spearman_rho = correlation(
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
        )
        report.append({
            "analysis_scope": scope,
            "moe_layer": layer,
            "expert": expert,
            "activity_metric": activity,
            "outcome_metric": outcome,
            "n": n,
            "pearson_r": fmt(pearson_r),
            "spearman_rho": fmt(spearman_rho),
        })

    for layer, layer_rows in sorted(by_layer.items()):
        layer_rows.sort(
            key=lambda row: (row["round_num"], row["expert_name"])
        )
        round_groups = defaultdict(list)
        for row in layer_rows:
            round_groups[row["round_num"]].append(row)

        for activity in ACTIVITY_METRICS:
            for outcome in MOMENTUM_METRICS:
                # Pooled expert-round association within a MoE layer.
                add(
                    "pooled_same_round",
                    layer,
                    "ALL",
                    activity,
                    outcome,
                    [(row.get(activity), row.get(outcome)) for row in layer_rows],
                )

                # Exposure at t-1 against the same expert's outcome at t.
                lagged = []
                for (expert_layer, expert_name), expert_rows in by_expert.items():
                    if expert_layer != layer:
                        continue
                    ordered = sorted(
                        expert_rows, key=lambda row: row["round_num"]
                    )
                    previous = None
                    for row in ordered:
                        if (
                            previous is not None
                            and row["round_num"] == previous["round_num"] + 1
                        ):
                            lagged.append((
                                previous.get(activity),
                                row.get(outcome),
                            ))
                        previous = row
                add(
                    "lag1_exposure_to_outcome",
                    layer,
                    "ALL",
                    activity,
                    outcome,
                    lagged,
                )

                # Within-expert time-series association.
                for (expert_layer, expert_name), expert_rows in sorted(
                    by_expert.items()
                ):
                    if expert_layer != layer:
                        continue
                    ordered = sorted(
                        expert_rows, key=lambda row: row["round_num"]
                    )
                    add(
                        "per_expert_time_series",
                        layer,
                        expert_name,
                        activity,
                        outcome,
                        [
                            (row.get(activity), row.get(outcome))
                            for row in ordered
                        ],
                    )

                # Cross-sectional Spearman correlation among experts per round.
                round_rhos = []
                for round_rows in round_groups.values():
                    n, _, rho = correlation(
                        [row.get(activity) for row in round_rows],
                        [row.get(outcome) for row in round_rows],
                    )
                    if n >= 3 and rho is not None:
                        round_rhos.append(rho)
                report.append({
                    "analysis_scope": "mean_roundwise_cross_sectional",
                    "moe_layer": layer,
                    "expert": "MEAN_ROUNDS",
                    "activity_metric": activity,
                    "outcome_metric": outcome,
                    "n": len(round_rhos),
                    "pearson_r": "",
                    "spearman_rho": fmt(
                        sum(round_rhos) / len(round_rhos)
                        if round_rhos else None
                    ),
                })

    output = args.output or args.csv_path.with_name(
        "expert_activity_correlations.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(report)

    print(f"Input rows: {len(rows)}")
    print(f"MoE layers: {len(by_layer)} | experts: {len(by_expert)}")
    print(f"Correlation report: {output}")
    print("Interpretation:")
    print("  momentum cosine: alignment of pre-round momentum and current innovation")
    print("  projection ratio: signed contribution of beta*m along the current innovation")
    print("  norm ratio: magnitude of beta*m relative to the current innovation")
    print("  pairwise conflict: fraction of client-update pairs with negative cosine")
    print("  lag-1: previous-round exposure vs the same expert's current outcome")
    print("Correlations are descriptive; pooled/lagged rows are not independent samples.")


if __name__ == "__main__":
    main()
