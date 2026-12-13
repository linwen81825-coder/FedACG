#!/usr/bin/env python3
"""Summarize comprehensive federated expert-training diagnostics.

Example:
  python scripts/analyze_expert_training_diagnostics.py PATH_TO_DIAGNOSTICS_DIR

All correlations are descriptive. They are not causal evidence.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


ACTIVITY_METRICS = (
    "token_exposure_ratio",
    "active_client_fraction",
    "active_optimizer_steps_total",
)
MOMENTUM_METRICS = (
    "momentum_update_cosine",
    "momentum_projection_ratio",
    "momentum_update_norm_ratio",
    "momentum_perpendicular_energy_ratio",
    "inactive_expert_server_step_norm",
)
EXPERT_SUMMARY_METRICS = (
    "token_exposure_ratio",
    "active_client_fraction",
    "active_optimizer_steps_total",
    "mean_ffn_grad_norm",
    "mean_head_grad_norm",
    "update_client_fraction",
    "mean_client_update_norm",
    "pairwise_cosine_mean",
    "pairwise_conflict_rate",
    "momentum_update_cosine",
    "momentum_projection_ratio",
    "momentum_update_norm_ratio",
    "momentum_perpendicular_energy_ratio",
    "actual_server_step_norm",
    "inactive_expert_server_step_norm",
)


def number(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def read_csv(path, required=True):
    if not path.exists():
        if required:
            raise SystemExit(f"Required diagnostics file not found: {path}")
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def std(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    average = sum(values) / len(values)
    return math.sqrt(sum((value - average) ** 2 for value in values) / len(values))


def average_ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = ((start + 1) + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = rank
        start = end
    return ranks


def pearson(x, y):
    if len(x) < 3:
        return None
    mean_x, mean_y = mean(x), mean(y)
    dx = [value - mean_x for value in x]
    dy = [value - mean_y for value in y]
    denominator = math.sqrt(
        sum(value * value for value in dx)
        * sum(value * value for value in dy)
    )
    if denominator <= 1e-15:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / denominator


def correlation(pairs):
    valid = [(number(x), number(y)) for x, y in pairs]
    valid = [(x, y) for x, y in valid if x is not None and y is not None]
    if len(valid) < 3:
        return len(valid), None, None
    x = [pair[0] for pair in valid]
    y = [pair[1] for pair in valid]
    return len(valid), pearson(x, y), pearson(average_ranks(x), average_ranks(y))


def fmt(value):
    return "" if value is None else f"{value:.6f}"


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize_experts(rows):
    by_expert = defaultdict(list)
    for row in rows:
        by_expert[(row["moe_layer"], row["expert_id"], row["expert_name"])].append(row)

    fields = ["moe_layer", "expert_id", "expert_name", "rounds"]
    for metric in EXPERT_SUMMARY_METRICS:
        fields.extend((f"{metric}_mean", f"{metric}_std"))
    summary = []
    for (layer, expert_id, name), group in sorted(by_expert.items()):
        result = {
            "moe_layer": layer,
            "expert_id": expert_id,
            "expert_name": name,
            "rounds": len(group),
        }
        for metric in EXPERT_SUMMARY_METRICS:
            values = [number(row.get(metric)) for row in group]
            result[f"{metric}_mean"] = fmt(mean(values))
            result[f"{metric}_std"] = fmt(std(values))
        summary.append(result)
    return fields, summary, by_expert


def summarize_routers(rows):
    by_layer = defaultdict(list)
    for row in rows:
        by_layer[row["moe_layer"]].append(row)
    fields = [
        "moe_layer", "rounds", "mean_router_entropy",
        "mean_normalized_router_entropy", "mean_router_load_cv",
        "mean_router_importance_cv", "mean_router_grad_norm",
    ]
    summary = []
    for layer, group in sorted(by_layer.items()):
        summary.append({
            "moe_layer": layer,
            "rounds": len(group),
            "mean_router_entropy": fmt(mean([
                number(row.get("router_entropy")) for row in group
            ])),
            "mean_normalized_router_entropy": fmt(mean([
                number(row.get("normalized_router_entropy")) for row in group
            ])),
            "mean_router_load_cv": fmt(mean([
                number(row.get("router_load_cv")) for row in group
            ])),
            "mean_router_importance_cv": fmt(mean([
                number(row.get("router_importance_cv")) for row in group
            ])),
            "mean_router_grad_norm": fmt(mean([
                number(row.get("router_grad_norm_mean")) for row in group
            ])),
        })
    return fields, summary


def analyze_activity_momentum(by_expert):
    fields = [
        "analysis_scope", "moe_layer", "expert", "activity_metric",
        "momentum_metric", "n", "pearson_r", "spearman_rho",
    ]
    report = []
    by_layer = defaultdict(list)
    for (layer, expert_id, name), rows in by_expert.items():
        rows.sort(key=lambda row: int(row["round"]))
        by_layer[layer].extend(rows)
        for activity in ACTIVITY_METRICS:
            for momentum in MOMENTUM_METRICS:
                pairs = [
                    (row.get(activity), row.get(momentum))
                    for row in rows
                ]
                n, p, rho = correlation(pairs)
                report.append({
                    "analysis_scope": "per_expert_time_series",
                    "moe_layer": layer,
                    "expert": name,
                    "activity_metric": activity,
                    "momentum_metric": momentum,
                    "n": n,
                    "pearson_r": fmt(p),
                    "spearman_rho": fmt(rho),
                })

                lagged_pairs = [
                    (rows[index - 1].get(activity), rows[index].get(momentum))
                    for index in range(1, len(rows))
                    if int(rows[index]["round"]) == int(rows[index - 1]["round"]) + 1
                ]
                n, p, rho = correlation(lagged_pairs)
                report.append({
                    "analysis_scope": "lag1_within_expert",
                    "moe_layer": layer,
                    "expert": name,
                    "activity_metric": activity,
                    "momentum_metric": momentum,
                    "n": n,
                    "pearson_r": fmt(p),
                    "spearman_rho": fmt(rho),
                })

    for layer, rows in sorted(by_layer.items()):
        for activity in ACTIVITY_METRICS:
            for momentum in MOMENTUM_METRICS:
                n, p, rho = correlation([
                    (row.get(activity), row.get(momentum)) for row in rows
                ])
                report.append({
                    "analysis_scope": "pooled_within_layer",
                    "moe_layer": layer,
                    "expert": "ALL",
                    "activity_metric": activity,
                    "momentum_metric": momentum,
                    "n": n,
                    "pearson_r": fmt(p),
                    "spearman_rho": fmt(rho),
                })

    return fields, report


def analyze_client_heterogeneity(client_round_rows, client_expert_rows):
    loss_by_key = {}
    for row in client_round_rows:
        key = (int(row["round"]), int(row["client_id"]))
        loss_by_key[key] = row

    by_expert = defaultdict(list)
    for row in client_expert_rows:
        key = (int(row["round"]), int(row["client_id"]))
        profile = loss_by_key.get(key, {})
        by_expert[(row["moe_layer"], row["expert_name"])].append({
            "label_entropy": profile.get("label_entropy"),
            "normalized_label_entropy": profile.get("normalized_label_entropy"),
            "max_class_fraction": profile.get("max_class_fraction"),
            "update_norm": row.get("update_norm"),
            "token_exposure_ratio": row.get("token_exposure_ratio"),
            "client_to_mean_update_cosine": row.get(
                "client_to_mean_update_cosine"
            ),
            "momentum_client_update_cosine": row.get(
                "momentum_client_update_cosine"
            ),
        })

    fields = [
        "moe_layer", "expert", "label_metric", "behavior_metric",
        "n", "pearson_r", "spearman_rho",
    ]
    label_metrics = (
        "label_entropy", "normalized_label_entropy", "max_class_fraction"
    )
    behavior_metrics = (
        "update_norm", "token_exposure_ratio",
        "client_to_mean_update_cosine", "momentum_client_update_cosine",
    )
    report = []
    for (layer, expert), rows in sorted(by_expert.items()):
        for label_metric in label_metrics:
            for behavior_metric in behavior_metrics:
                n, p, rho = correlation([
                    (row.get(label_metric), row.get(behavior_metric))
                    for row in rows
                ])
                report.append({
                    "moe_layer": layer,
                    "expert": expert,
                    "label_metric": label_metric,
                    "behavior_metric": behavior_metric,
                    "n": n,
                    "pearson_r": fmt(p),
                    "spearman_rho": fmt(rho),
                })
    return fields, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics_dir", type=Path)
    args = parser.parse_args()
    root = args.diagnostics_dir

    expert_rows = read_csv(root / "expert_round.csv")
    router_rows = read_csv(root / "router_round.csv")
    client_round_rows = read_csv(root / "client_round.csv")
    client_expert_rows = read_csv(root / "client_expert.csv", required=False)
    round_rows = read_csv(root / "round_summary.csv")

    expert_fields, expert_summary, by_expert = summarize_experts(expert_rows)
    write_csv(root / "expert_summary.csv", expert_fields, expert_summary)

    router_fields, router_summary = summarize_routers(router_rows)
    write_csv(root / "router_summary.csv", router_fields, router_summary)

    corr_fields, corr_rows = analyze_activity_momentum(by_expert)
    write_csv(root / "activity_momentum_correlations.csv", corr_fields, corr_rows)

    heterogeneity_fields, heterogeneity_rows = analyze_client_heterogeneity(
        client_round_rows, client_expert_rows
    )
    write_csv(
        root / "client_heterogeneity_correlations.csv",
        heterogeneity_fields, heterogeneity_rows
    )

    metadata_path = root / "run_config.json"
    metadata = {}
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)

    active_fractions = [
        number(row.get("active_client_fraction")) for row in expert_rows
    ]
    conflict_rates = [
        number(row.get("pairwise_conflict_rate")) for row in expert_rows
    ]
    momentum_cosines = [
        number(row.get("momentum_update_cosine")) for row in expert_rows
    ]
    inactive_drifts = [
        number(row.get("inactive_expert_server_step_norm"))
        for row in expert_rows
    ]
    dispatch_mismatches = sum(
        int(row.get("dispatch_count_match", 0) or 0) == 0
        for row in expert_rows
    )

    lines = [
        "# Expert Training Diagnostics Report",
        "",
        "## Run configuration",
        "",
        f"- Git commit: {metadata.get('git_commit') or 'not available'}",
        f"- Dataset: {metadata.get('dataset', {}).get('name', 'unknown')}",
        f"- Dirichlet alpha: {metadata.get('split', {}).get('alpha', 'unknown')}",
        f"- Clients: {metadata.get('num_clients', 'unknown')}",
        f"- Participation rate: {metadata.get('participation_rate', 'unknown')}",
        f"- Expected clients per round: {metadata.get('expected_clients_per_round', 'unknown')}",
        f"- Expert parameter count: {metadata.get('parameter_counts', {}).get('expert', 'unknown')}",
        f"- Router parameter count: {metadata.get('parameter_counts', {}).get('router', 'unknown')}",
        "",
        "## Data coverage and integrity",
        "",
        f"- Expert-round records: {len(expert_rows)}",
        f"- Router-round records: {len(router_rows)}",
        f"- Client-round records: {len(client_round_rows)}",
        f"- Detailed client-expert records: {len(client_expert_rows)}",
        f"- Rounds with evaluation results: {sum(number(row.get('test_accuracy')) is not None for row in round_rows)}",
        f"- Expert/router dispatch-count mismatches: {dispatch_mismatches}",
        f"- Mean active-client fraction: {mean(active_fractions):.4f}" if mean(active_fractions) is not None else "- Mean active-client fraction: unavailable",
        f"- Mean client-pair conflict rate: {mean(conflict_rates):.4f}" if mean(conflict_rates) is not None else "- Mean client-pair conflict rate: unavailable",
        f"- Mean momentum/update cosine: {mean(momentum_cosines):.4f}" if mean(momentum_cosines) is not None else "- Mean momentum/update cosine: unavailable",
        f"- Mean server-step norm for inactive expert-rounds: {mean(inactive_drifts):.6g}" if mean(inactive_drifts) is not None else "- Inactive-expert server drift: unavailable",
        "",
        "## Per-expert summary",
        "",
        "| Layer / expert | Exposure | Active clients | Update clients | Conflict rate | Momentum cosine | Perpendicular energy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in expert_summary:
        lines.append(
            f"| {row['moe_layer']} / {row['expert_id']} "
            f"| {row['token_exposure_ratio_mean']} "
            f"| {row['active_client_fraction_mean']} "
            f"| {row['update_client_fraction_mean']} "
            f"| {row['pairwise_conflict_rate_mean']} "
            f"| {row['momentum_update_cosine_mean']} "
            f"| {row['momentum_perpendicular_energy_ratio_mean']} |"
        )

    lines.extend([
        "",
        "## Router summary (observational only)",
        "",
        "| MoE layer | Normalized entropy | Load CV | Importance CV |",
        "|---|---:|---:|---:|",
    ])
    for row in router_summary:
        lines.append(
            f"| {row['moe_layer']} "
            f"| {row['mean_normalized_router_entropy']} "
            f"| {row['mean_router_load_cv']} "
            f"| {row['mean_router_importance_cv']} |"
        )

    lines.extend([
        "",
        "## Interpretation cautions",
        "",
        "- The router metrics describe exposure formation; no router parameters are modified by this diagnostic path.",
        "- aggregated_innovation_norm is the client-aggregated update relative to the FedACG lookahead broadcast.",
        "- actual_server_step_norm measures the returned global parameter displacement from the pre-lookahead model and therefore includes the lookahead contribution.",
        "- Correlations are descriptive. Pooled associations can be confounded by training time, expert identity and layer identity.",
        "- client_expert.csv is sampled at the configured detail interval; do not interpret its row count as every-round client coverage.",
        "- A nonzero inactive-expert server step is evidence of parameter movement without current-round dispatch, not by itself evidence of harmful drift.",
        "",
        "## Generated files",
        "",
        "- expert_summary.csv: per-expert mean and standard deviation across rounds.",
        "- router_summary.csv: per-layer router exposure statistics.",
        "- activity_momentum_correlations.csv: per-expert, lag-one and pooled activity/momentum associations.",
        "- client_heterogeneity_correlations.csv: client label-profile associations with expert update behavior.",
        "",
        "The diagnostic results should be used to formulate hypotheses and follow-up controlled experiments, not as standalone causal claims.",
    ])
    (root / "diagnostic_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    print(f"Expert rows: {len(expert_rows)} | router rows: {len(router_rows)}")
    print(f"Detailed client-expert rows: {len(client_expert_rows)}")
    print(f"Report: {root / 'diagnostic_report.md'}")


if __name__ == "__main__":
    main()
