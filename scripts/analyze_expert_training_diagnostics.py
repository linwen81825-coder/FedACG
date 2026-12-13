#!/usr/bin/env python3
"""Summarize the multi-granularity Expert Training Diagnostics outputs.

Run:
  python scripts/analyze_expert_training_diagnostics.py \
    checkpoints/CIFAR10/dirichlet0.1/<experiment>/diagnostics

Outputs:
  expert_summary.csv
  layer_summary.csv
  client_heterogeneity.csv
  diagnostic_report.md

All correlations are descriptive associations, not causal evidence.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def mean(values):
    valid = [value for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def std(values):
    valid = [value for value in values if value is not None]
    if not valid:
        return None
    avg = sum(valid) / len(valid)
    return math.sqrt(sum((value - avg) ** 2 for value in valid) / len(valid))


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    output = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        rank = ((index + 1) + end) / 2.0
        for position in range(index, end):
            output[order[position]] = rank
        index = end
    return output


def pearson(x, y):
    if len(x) < 3:
        return None
    mx, my = mean(x), mean(y)
    dx = [value - mx for value in x]
    dy = [value - my for value in y]
    denom = math.sqrt(sum(value * value for value in dx) *
                      sum(value * value for value in dy))
    if denom <= 1e-15:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / denom


def correlations(pairs):
    valid = [(x, y) for x, y in pairs if x is not None and y is not None]
    if len(valid) < 3:
        return len(valid), None, None
    x = [pair[0] for pair in valid]
    y = [pair[1] for pair in valid]
    return len(valid), pearson(x, y), pearson(ranks(x), ranks(y))


def fmt(value):
    return "" if value is None else f"{value:.6f}"


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics_dir", type=Path)
    args = parser.parse_args()
    root = args.diagnostics_dir

    required = [
        "run_config.json", "client_data_profile.csv", "round_summary.csv",
        "expert_round.csv", "client_expert.csv", "client_layer.csv",
        "client_round.csv",
    ]
    missing = [name for name in required if not (root / name).exists()]
    if missing:
        raise SystemExit("Missing diagnostic files: " + ", ".join(missing))

    metadata = json.loads((root / "run_config.json").read_text(encoding="utf-8"))
    profiles = read_csv(root / "client_data_profile.csv")
    round_rows = read_csv(root / "round_summary.csv")
    expert_rows = read_csv(root / "expert_round.csv")
    client_expert_rows = read_csv(root / "client_expert.csv")
    layer_rows = read_csv(root / "client_layer.csv")
    client_round_rows = read_csv(root / "client_round.csv")

    by_expert = defaultdict(list)
    by_layer = defaultdict(list)
    for row in expert_rows:
        by_expert[row["expert_name"]].append(row)
        by_layer[row["moe_layer"]].append(row)

    expert_fields = [
        "moe_layer", "expert_id", "expert_name", "rounds",
        "mean_token_exposure", "std_token_exposure",
        "mean_active_client_fraction", "max_consecutive_inactive_rounds",
        "mean_cls_exposure", "mean_patch_exposure", "mean_gate_mass",
        "mean_grad_norm", "mean_ffn_grad_norm", "mean_head_grad_norm",
        "mean_aggregated_innovation_norm", "mean_server_step_norm",
        "mean_server_step_momentum_cosine", "mean_momentum_norm",
        "mean_momentum_update_cosine", "negative_momentum_cosine_fraction",
        "mean_momentum_projection_ratio", "mean_momentum_update_norm_ratio",
        "mean_momentum_correction_parallel_norm",
        "mean_momentum_correction_perpendicular_norm",
        "mean_momentum_correction_parallel_fraction",
        "mean_momentum_correction_perpendicular_fraction",
        "mean_consensus_replacement_step_norm",
        "mean_momentum_correction_perpendicular_update_ratio",
        "mean_history_consensus_step_cosine",
        "mean_history_consensus_step_relative_difference",
        "mean_pairwise_cosine", "mean_pairwise_conflict_rate",
    ]
    expert_summary = []
    for expert_name, rows in sorted(by_expert.items()):
        def vals(key):
            return [number(row.get(key)) for row in rows]
        cosines = vals("momentum_update_cosine")
        valid_cosines = [value for value in cosines if value is not None]
        expert_summary.append({
            "moe_layer": rows[0]["moe_layer"],
            "expert_id": rows[0]["expert_id"],
            "expert_name": expert_name,
            "rounds": len(rows),
            "mean_token_exposure": fmt(mean(vals("token_exposure_ratio"))),
            "std_token_exposure": fmt(std(vals("token_exposure_ratio"))),
            "mean_active_client_fraction": fmt(mean(vals("active_client_fraction"))),
            "max_consecutive_inactive_rounds": max(
                [
                    int(number(row.get("max_consecutive_inactive_rounds")) or 0)
                    for row in rows
                ],
                default=0,
            ),
            "mean_cls_exposure": fmt(mean(vals("cls_exposure_ratio"))),
            "mean_patch_exposure": fmt(mean(vals("patch_exposure_ratio"))),
            "mean_gate_mass": fmt(mean(vals("gate_mass"))),
            "mean_grad_norm": fmt(mean(vals("mean_grad_norm"))),
            "mean_ffn_grad_norm": fmt(mean(vals("mean_ffn_grad_norm"))),
            "mean_head_grad_norm": fmt(mean(vals("mean_head_grad_norm"))),
            "mean_aggregated_innovation_norm": fmt(mean(vals("aggregated_innovation_norm"))),
            "mean_server_step_norm": fmt(mean(vals("server_step_norm"))),
            "mean_server_step_momentum_cosine": fmt(
                mean(vals("server_step_momentum_cosine"))
            ),
            "mean_momentum_norm": fmt(mean(vals("momentum_norm"))),
            "mean_momentum_update_cosine": fmt(mean(cosines)),
            "negative_momentum_cosine_fraction": fmt(
                sum(value < 0 for value in valid_cosines) / len(valid_cosines)
                if valid_cosines else None
            ),
            "mean_momentum_projection_ratio": fmt(mean(vals("momentum_projection_ratio"))),
            "mean_momentum_update_norm_ratio": fmt(mean(vals("momentum_update_norm_ratio"))),
            "mean_momentum_correction_parallel_norm": fmt(
                mean(vals("momentum_correction_parallel_norm"))
            ),
            "mean_momentum_correction_perpendicular_norm": fmt(
                mean(vals("momentum_correction_perpendicular_norm"))
            ),
            "mean_momentum_correction_parallel_fraction": fmt(
                mean(vals("momentum_correction_parallel_fraction"))
            ),
            "mean_momentum_correction_perpendicular_fraction": fmt(
                mean(vals("momentum_correction_perpendicular_fraction"))
            ),
            "mean_momentum_correction_perpendicular_update_ratio": fmt(
                mean(vals("momentum_correction_perpendicular_update_ratio"))
            ),
            "mean_consensus_replacement_step_norm": fmt(
                mean(vals("consensus_replacement_step_norm"))
            ),
            "mean_history_consensus_step_cosine": fmt(
                mean(vals("history_consensus_step_cosine"))
            ),
            "mean_history_consensus_step_relative_difference": fmt(
                mean(vals("history_consensus_step_relative_difference"))
            ),
            "mean_pairwise_cosine": fmt(mean(vals("pairwise_cosine_mean"))),
            "mean_pairwise_conflict_rate": fmt(mean(vals("pairwise_conflict_rate"))),
        })
    write_csv(root / "expert_summary.csv", expert_fields, expert_summary)

    layer_fields = [
        "moe_layer", "rounds", "mean_router_entropy",
        "mean_router_load_cv", "mean_router_importance_cv",
        "mean_router_grad_norm", "mean_router_update_norm",
        "negative_router_momentum_cosine_fraction",
    ]
    layer_summary = []
    for layer_name in sorted({row["moe_layer"] for row in layer_rows}):
        rows = [row for row in layer_rows if row["moe_layer"] == layer_name]
        cosines = [number(row.get("router_momentum_cosine")) for row in rows]
        valid_cosines = [value for value in cosines if value is not None]
        layer_summary.append({
            "moe_layer": layer_name,
            "rounds": len(rows),
            "mean_router_entropy": fmt(mean([number(row["router_entropy"]) for row in rows])),
            "mean_router_load_cv": fmt(mean([number(row["router_load_cv"]) for row in rows])),
            "mean_router_importance_cv": fmt(mean([
                number(row["router_importance_cv"]) for row in rows
            ])),
            "mean_router_grad_norm": fmt(mean([
                number(row["router_grad_norm_mean"]) for row in rows
            ])),
            "mean_router_update_norm": fmt(mean([
                number(row["router_update_norm"]) for row in rows
            ])),
            "negative_router_momentum_cosine_fraction": fmt(
                sum(value < 0 for value in valid_cosines) / len(valid_cosines)
                if valid_cosines else None
            ),
        })
    write_csv(root / "layer_summary.csv", layer_fields, layer_summary)

    profile_by_client = {int(row["client_id"]): row for row in profiles}
    client_aggregate = defaultdict(lambda: defaultdict(list))
    for row in client_expert_rows:
        key = (row["expert_name"], int(row["client_id"]))
        for metric in ("token_exposure_ratio", "expert_update_norm",
                       "delta_momentum_cosine", "grad_norm_mean"):
            client_aggregate[key][metric].append(number(row.get(metric)))

    heterogeneity_fields = [
        "expert_name", "client_count", "profile_metric", "diagnostic_metric",
        "n", "pearson_r", "spearman_rho",
    ]
    heterogeneity_rows = []
    for expert_name in sorted(by_expert):
        per_client = []
        for (name, client_id), metrics in client_aggregate.items():
            if name != expert_name or client_id not in profile_by_client:
                continue
            profile = profile_by_client[client_id]
            per_client.append({
                "label_entropy": number(profile.get("label_entropy")),
                "normalized_label_entropy": number(profile.get("normalized_label_entropy")),
                "max_class_fraction": number(profile.get("max_class_fraction")),
                **{metric: mean(values) for metric, values in metrics.items()},
            })
        for profile_metric in (
            "label_entropy", "normalized_label_entropy", "max_class_fraction"
        ):
            for diagnostic_metric in (
                "token_exposure_ratio", "expert_update_norm",
                "delta_momentum_cosine", "grad_norm_mean"
            ):
                pairs = [
                    (row[profile_metric], row[diagnostic_metric])
                    for row in per_client
                ]
                n, p, rho = correlations(pairs)
                heterogeneity_rows.append({
                    "expert_name": expert_name,
                    "client_count": len(per_client),
                    "profile_metric": profile_metric,
                    "diagnostic_metric": diagnostic_metric,
                    "n": n,
                    "pearson_r": fmt(p),
                    "spearman_rho": fmt(rho),
                })
    write_csv(root / "client_heterogeneity.csv", heterogeneity_fields, heterogeneity_rows)

    client_summary_fields = [
        "client_id", "rounds", "sample_count", "label_entropy",
        "normalized_label_entropy", "max_class_fraction",
        "mean_local_loss", "std_local_loss",
    ]
    client_rows_by_id = defaultdict(list)
    for row in client_round_rows:
        client_rows_by_id[int(row["client_id"])].append(row)
    client_summary = []
    for client_id, rows in sorted(client_rows_by_id.items()):
        losses = [number(row.get("local_loss")) for row in rows]
        client_summary.append({
            "client_id": client_id,
            "rounds": len(rows),
            "sample_count": rows[0].get("sample_count", ""),
            "label_entropy": rows[0].get("label_entropy", ""),
            "normalized_label_entropy": rows[0].get(
                "normalized_label_entropy", ""
            ),
            "max_class_fraction": rows[0].get("max_class_fraction", ""),
            "mean_local_loss": fmt(mean(losses)),
            "std_local_loss": fmt(std(losses)),
        })
    write_csv(root / "client_summary.csv", client_summary_fields, client_summary)

    participation = metadata.get("participation_rate")
    effective_clients = metadata.get("effective_clients_per_round")
    accuracies = [number(row.get("test_accuracy")) for row in round_rows]
    valid_accuracies = [value for value in accuracies if value is not None]
    all_expert_cosines = [
        number(row.get("momentum_update_cosine")) for row in expert_rows
    ]
    valid_expert_cosines = [
        value for value in all_expert_cosines if value is not None
    ]
    all_conflicts = [
        number(row.get("pairwise_conflict_rate")) for row in expert_rows
    ]
    valid_conflicts = [value for value in all_conflicts if value is not None]
    perpendicular_fractions = [
        number(row.get("momentum_correction_perpendicular_fraction"))
        for row in expert_rows
    ]
    valid_perpendicular_fractions = [
        value for value in perpendicular_fractions if value is not None
    ]
    history_consensus_cosines = [
        number(row.get("history_consensus_step_cosine"))
        for row in expert_rows
    ]
    valid_history_consensus_cosines = [
        value for value in history_consensus_cosines if value is not None
    ]
    history_consensus_differences = [
        number(row.get("history_consensus_step_relative_difference"))
        for row in expert_rows
    ]
    valid_history_consensus_differences = [
        value for value in history_consensus_differences if value is not None
    ]
    expert_step_ratios = [
        number(row.get("expert_to_shared_server_step_ratio"))
        for row in round_rows
    ]
    valid_step_ratios = [
        value for value in expert_step_ratios if value is not None
    ]

    report_lines = [
        "# Expert Training Diagnostics Report",
        "",
        "## Experiment",
        f"- Git commit: `{metadata.get('git_commit')}`",
        f"- Git branch: `{metadata.get('git_branch')}`",
        f"- Python / PyTorch / CUDA: {metadata.get('python_version')} / {metadata.get('torch_version')} / {metadata.get('cuda_version')}",
        f"- GPUs: {', '.join(metadata.get('gpu_names') or []) or 'CPU only'}",
        f"- Clients: {metadata.get('num_clients')}",
        f"- Participation rate: {participation}",
        f"- Effective clients per round: {effective_clients}",
        f"- Rounds recorded: {len(round_rows)}",
        f"- Client-expert records: {len(client_expert_rows)}",
        f"- Client-round records: {len(client_round_rows)}",
        "",
        "## Global training",
        f"- Best recorded test accuracy: {max(valid_accuracies):.4f}" if valid_accuracies else "- Test accuracy: unavailable",
        f"- Final recorded test accuracy: {valid_accuracies[-1]:.4f}" if valid_accuracies else "- Final test accuracy: unavailable",
        "",
        "## Expert update behavior",
        f"- Valid expert momentum/update cosine observations: {len(valid_expert_cosines)}",
        f"- Negative cosine fraction: {sum(v < 0 for v in valid_expert_cosines) / len(valid_expert_cosines):.4f}" if valid_expert_cosines else "- Negative cosine fraction: unavailable",
        f"- Mean expert pairwise client conflict rate: {mean(valid_conflicts):.4f}" if valid_conflicts else "- Pairwise conflict rate: unavailable",
        f"- Mean historical-momentum perpendicular fraction: {mean(valid_perpendicular_fractions):.4f}" if valid_perpendicular_fractions else "- Historical-momentum perpendicular fraction: unavailable",
        f"- Mean historical-vs-consensus server-step cosine: {mean(valid_history_consensus_cosines):.4f}" if valid_history_consensus_cosines else "- Historical-vs-consensus server-step cosine: unavailable",
        f"- Mean relative deviation from same-magnitude consensus-direction step: {mean(valid_history_consensus_differences):.4f}" if valid_history_consensus_differences else "- Historical-vs-consensus step deviation: unavailable",
        f"- Mean expert/shared actual server-step norm ratio: {mean(valid_step_ratios):.4f}" if valid_step_ratios else "- Expert/shared server-step ratio: unavailable",
        "",
        "## Generated summaries",
        "- `expert_summary.csv`: per-expert exposure, gradients, updates, momentum and client conflict.",
        "- `layer_summary.csv`: router entropy, load/importance imbalance, router gradients and updates.",
        "- `client_heterogeneity.csv`: descriptive association between client label heterogeneity and per-client expert behavior.",
        "- `client_summary.csv`: per-client local-loss statistics and static label-profile summaries.",
        "",
        "Correlations are descriptive and should not be interpreted causally. Inspect per-round traces and repeat key findings across random seeds before selecting an algorithmic intervention.",
    ]
    (root / "diagnostic_report.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print(f"Read {len(round_rows)} rounds, {len(client_expert_rows)} client-expert rows.")
    print(f"Wrote summaries and report under: {root}")


if __name__ == "__main__":
    main()
