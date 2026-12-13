"""Comprehensive observational diagnostics for federated Switch-MoE training.

The collector observes routing exposure, client expert updates, gradient
statistics, FedACG momentum and actual server parameter displacement. It never
writes to model parameters, server momentum, client updates or aggregation
weights.
"""
import csv
import json
import logging
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import torch

from models.expert_parameters import switch_expert_parameter_groups
from models.switch_transformer import TopKMoE

logger = logging.getLogger(__name__)


class ExpertActivityDiagnostics:
    EPS = 1e-12

    ROUND_FIELDS = (
        "round", "participating_clients", "learning_rate",
        "local_loss_mean", "local_loss_std", "local_loss_min", "local_loss_max",
        "test_accuracy", "expert_innovation_norm", "shared_innovation_norm",
        "expert_to_shared_innovation_ratio", "expert_server_step_norm",
        "shared_server_step_norm", "expert_to_shared_server_step_ratio",
        "round_seconds",
    )
    ROUTER_ROUND_FIELDS = (
        "round", "moe_layer", "token_positions", "router_entropy",
        "normalized_router_entropy", "router_load_cv", "router_importance_cv",
        "router_grad_norm_mean", "router_grad_observations",
    )
    EXPERT_ROUND_FIELDS = (
        "round", "moe_layer", "expert_id", "expert_name",
        "token_count", "router_dispatch_count", "dispatch_count_match",
        "layer_token_total", "token_exposure_ratio",
        "cls_dispatch_count", "patch_dispatch_count",
        "active_clients", "participating_clients", "active_client_fraction",
        "consecutive_inactive_rounds", "gate_mass", "mean_selected_gate",
        "router_probability_mass", "mean_router_probability",
        "active_optimizer_steps_total", "mean_active_optimizer_steps",
        "mean_ffn_grad_norm", "mean_head_grad_norm", "mean_total_grad_norm",
        "ffn_grad_observations", "head_grad_observations",
        "update_client_count", "update_client_fraction", "mean_client_update_norm",
        "std_client_update_norm", "pairwise_cosine_mean", "pairwise_cosine_min",
        "pairwise_conflict_rate", "mean_client_to_mean_cosine",
        "aggregated_innovation_norm", "momentum_norm", "momentum_after_norm",
        "momentum_beta", "momentum_update_cosine", "momentum_projection_ratio",
        "momentum_update_norm_ratio", "momentum_parallel_norm",
        "momentum_perpendicular_norm", "momentum_parallel_energy_ratio",
        "momentum_perpendicular_energy_ratio", "actual_server_step_norm",
        "inactive_expert_server_step_norm", "history_consensus_step_cosine",
        "history_consensus_relative_difference",
    )
    CLIENT_ROUND_FIELDS = (
        "round", "client_id", "local_loss", "learning_rate", "sample_count",
        "num_classes_present", "label_entropy", "normalized_label_entropy",
        "max_class_fraction", "class_counts",
    )
    CLIENT_EXPERT_FIELDS = (
        "round", "client_id", "moe_layer", "expert_id", "expert_name",
        "token_count", "client_layer_token_total", "token_exposure_ratio",
        "cls_dispatch_count", "patch_dispatch_count", "gate_mass",
        "mean_selected_gate", "mean_router_probability",
        "active_optimizer_steps", "ffn_grad_norm_mean", "head_grad_norm_mean",
        "total_grad_norm_mean", "update_norm", "update_client",
        "momentum_client_update_cosine", "client_to_mean_update_cosine",
    )
    CLIENT_LAYER_FIELDS = (
        "round", "client_id", "moe_layer", "token_positions",
        "router_entropy", "normalized_router_entropy", "router_load_cv",
        "router_importance_cv", "router_grad_norm_mean",
        "router_grad_observations",
    )
    CLIENT_PROFILE_FIELDS = (
        "client_id", "sample_count", "num_classes_present", "label_entropy",
        "normalized_label_entropy", "max_class_fraction", "class_counts",
    )

    def __init__(
        self,
        model,
        output_dir,
        log_interval=50,
        detail_interval=20,
        total_rounds=None,
        config=None,
        train_dataset=None,
        client_split_ids=None,
        subset_classes=None,
    ):
        self.expert_groups = switch_expert_parameter_groups(model)
        if not self.expert_groups:
            raise ValueError(
                "Expert diagnostics require Switch Transformer experts"
            )
        self.output_dir = Path(output_dir)
        self.log_interval = int(log_interval)
        self.detail_interval = int(detail_interval)
        self.total_rounds = (
            int(total_rounds) if total_rounds is not None else None
        )
        if self.log_interval <= 0:
            raise ValueError("diagnostic log interval must be positive")
        if self.detail_interval < 0:
            raise ValueError("diagnostic detail interval must be nonnegative")

        self.inactive_rounds = {name: 0 for name in self.expert_groups}
        self._files = {}
        self._writers = {}
        self.client_profiles = {}
        self.expert_keys = set(
            key for keys in self.expert_groups.values() for key in keys
        )
        self.router_groups = {}
        for layer_name, module in model.named_modules():
            if isinstance(module, TopKMoE):
                prefix = f"{layer_name}." if layer_name else ""
                self.router_groups[layer_name] = tuple(
                    f"{prefix}router.{name}"
                    for name, _ in module.router.named_parameters()
                )
        self.router_keys = set(
            key for keys in self.router_groups.values() for key in keys
        )
        self.state_keys = set(model.state_dict().keys())
        self.shared_keys = self.state_keys - self.expert_keys

        parameter_counts = {
            "total": 0, "expert": 0, "router": 0, "shared": 0
        }
        for name, parameter in model.named_parameters():
            count = int(parameter.numel())
            parameter_counts["total"] += count
            if name in self.expert_keys:
                parameter_counts["expert"] += count
            elif name in self.router_keys:
                parameter_counts["router"] += count
            else:
                parameter_counts["shared"] += count

        config_dict = self._to_plain_dict(config)
        trainer_config = config_dict.get("trainer", {})
        server_config = config_dict.get("server", {})
        self.num_clients = int(trainer_config.get("num_clients", 0))
        self.participation_rate = float(
            trainer_config.get("participation_rate", 0.0)
        )
        self.expected_clients_per_round = (
            max(int(self.num_clients * self.participation_rate), 1)
            if self.num_clients else 0
        )
        self._write_run_config(
            config_dict, parameter_counts, len(self.expert_groups),
            len(self.router_groups), server_config
        )
        if train_dataset is not None and client_split_ids is not None:
            self._write_client_profiles(
                train_dataset, client_split_ids, subset_classes
            )

    @staticmethod
    def _to_plain_dict(config):
        if config is None:
            return {}
        try:
            from omegaconf import OmegaConf
            if OmegaConf.is_config(config):
                return OmegaConf.to_container(config, resolve=True)
        except Exception:
            pass
        return dict(config) if isinstance(config, dict) else {}

    def _write_run_config(
        self, config, parameter_counts, expert_count, router_layer_count,
        server_config
    ):
        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except Exception:
            git_commit = None

        metadata = {
            "git_commit": git_commit,
            "dataset": config.get("dataset", {}),
            "split": config.get("split", {}),
            "trainer": config.get("trainer", {}),
            "server": server_config,
            "model": config.get("model", {}),
            "num_clients": self.num_clients,
            "participation_rate": self.participation_rate,
            "expected_clients_per_round": self.expected_clients_per_round,
            "global_rounds": self.total_rounds,
            "diagnostic_log_interval": self.log_interval,
            "diagnostic_detail_interval": self.detail_interval,
            "expert_count": expert_count,
            "moe_router_layer_count": router_layer_count,
            "parameter_counts": parameter_counts,
            "diagnostic_scope": {
                "algorithm_changes": False,
                "expert_parameters": True,
                "router": "observational only",
            },
        }
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / "run_config.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(metadata, handle, indent=2, ensure_ascii=False, default=str)

    @staticmethod
    def _extract_labels(dataset):
        for attribute in ("targets", "labels"):
            values = getattr(dataset, attribute, None)
            if values is not None:
                if torch.is_tensor(values):
                    return [int(value) for value in values.tolist()]
                return [int(value) for value in values]
        labels = []
        for index in range(len(dataset)):
            label = dataset[index][1]
            labels.append(int(label.item()) if torch.is_tensor(label) else int(label))
        return labels

    def _write_client_profiles(self, dataset, client_split_ids, subset_classes):
        labels = self._extract_labels(dataset)
        allowed = (
            set(int(value) for value in subset_classes)
            if subset_classes is not None else None
        )
        if allowed is not None:
            eligible_classes = sorted(allowed)
        else:
            dataset_classes = getattr(dataset, "classes", None)
            eligible_classes = (
                list(range(len(dataset_classes)))
                if dataset_classes is not None else sorted(set(labels))
            )

        rows = []
        for client_id, indices in sorted(
            client_split_ids.items(), key=lambda item: int(item[0])
        ):
            counts = Counter()
            for index in indices:
                label = labels[int(index)]
                if allowed is None or label in allowed:
                    counts[label] += 1
            sample_count = sum(counts.values())
            probabilities = [
                count / sample_count for count in counts.values()
            ] if sample_count else []
            entropy = -sum(
                probability * math.log(probability)
                for probability in probabilities if probability > 0
            )
            normalized_entropy = (
                entropy / math.log(len(eligible_classes))
                if sample_count and len(eligible_classes) > 1 else 0.0
            )
            rows.append({
                "client_id": int(client_id),
                "sample_count": sample_count,
                "num_classes_present": len(counts),
                "label_entropy": entropy,
                "normalized_label_entropy": normalized_entropy,
                "max_class_fraction": (
                    max(counts.values()) / sample_count if sample_count else 0.0
                ),
                "class_counts": json.dumps(
                    {str(key): counts[key] for key in sorted(counts)},
                    separators=(",", ":"),
                ),
            })
        self.client_profiles = {
            int(row["client_id"]): row for row in rows
        }
        self._write_static_csv(
            "client_data_profile.csv", self.CLIENT_PROFILE_FIELDS, rows
        )

    def _write_static_csv(self, filename, fields, rows):
        path = self.output_dir / filename
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def _write_rows(self, filename, fields, rows):
        if not rows:
            return
        if filename not in self._writers:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            handle = (self.output_dir / filename).open(
                "w", newline="", encoding="utf-8"
            )
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            self._files[filename] = handle
            self._writers[filename] = writer
        self._writers[filename].writerows(rows)
        self._files[filename].flush()

    @staticmethod
    def _flatten(state_dict, parameter_keys):
        tensors = [
            state_dict[key].detach().reshape(-1).to(
                device="cpu", dtype=torch.float32
            )
            for key in sorted(parameter_keys)
        ]
        return (
            torch.cat(tensors) if tensors
            else torch.zeros(0, dtype=torch.float32)
        )

    @classmethod
    def _vector_norm(cls, vector):
        if vector.numel() == 0:
            return 0.0
        return float(torch.linalg.vector_norm(vector).item())

    @classmethod
    def _cosine(cls, left, right):
        left_norm = cls._vector_norm(left)
        right_norm = cls._vector_norm(right)
        if left_norm <= cls.EPS or right_norm <= cls.EPS:
            return None
        value = float(torch.dot(left, right).item() / (left_norm * right_norm))
        return max(-1.0, min(1.0, value)) if math.isfinite(value) else None

    @classmethod
    def _mean(cls, values):
        values = [float(value) for value in values if value is not None]
        return sum(values) / len(values) if values else None

    @classmethod
    def _std(cls, values):
        values = [float(value) for value in values if value is not None]
        if not values:
            return None
        mean_value = sum(values) / len(values)
        return math.sqrt(sum((value - mean_value) ** 2 for value in values) / len(values))

    @staticmethod
    def _cv(values):
        values = [float(value) for value in values]
        if not values:
            return 0.0
        mean_value = sum(values) / len(values)
        if mean_value <= 0:
            return 0.0
        variance = sum((value - mean_value) ** 2 for value in values) / len(values)
        return math.sqrt(variance) / mean_value

    @classmethod
    def _state_norm(cls, state, keys):
        return cls._vector_norm(cls._flatten(state, keys))

    @classmethod
    def _state_difference_norm(cls, current, previous, keys):
        current_vector = cls._flatten(current, keys)
        previous_vector = cls._flatten(previous, keys)
        return cls._vector_norm(current_vector - previous_vector)

    @classmethod
    def _client_vectors(cls, local_deltas, keys, client_count):
        vectors = []
        for client_index in range(client_count):
            tensors = [
                local_deltas[key][client_index].detach().reshape(-1).to(
                    device="cpu", dtype=torch.float32
                )
                for key in sorted(keys)
            ]
            vectors.append(
                torch.cat(tensors) if tensors
                else torch.zeros(0, dtype=torch.float32)
            )
        return vectors

    @classmethod
    def _client_update_metrics(cls, vectors):
        norms = [cls._vector_norm(vector) for vector in vectors]
        nonzero = [
            index for index, norm in enumerate(norms) if norm > cls.EPS
        ]
        pairs = []
        for position, left_index in enumerate(nonzero):
            for right_index in nonzero[position + 1:]:
                cosine = cls._cosine(
                    vectors[left_index], vectors[right_index]
                )
                if cosine is not None:
                    pairs.append(cosine)
        mean_vector = (
            torch.stack(vectors, dim=0).mean(dim=0)
            if vectors else torch.zeros(0, dtype=torch.float32)
        )
        client_to_mean = [
            cls._cosine(vector, mean_vector)
            for vector in vectors
        ]
        valid_client_to_mean = [
            value for value in client_to_mean if value is not None
        ]
        return {
            "norms": norms,
            "vectors": vectors,
            "mean_vector": mean_vector,
            "update_client_count": len(nonzero),
            "update_client_fraction": (
                len(nonzero) / len(vectors) if vectors else 0.0
            ),
            "mean_client_update_norm": cls._mean(norms),
            "std_client_update_norm": cls._std(norms),
            "pairwise_cosine_mean": cls._mean(pairs),
            "pairwise_cosine_min": min(pairs) if pairs else None,
            "pairwise_conflict_rate": (
                sum(value < 0 for value in pairs) / len(pairs)
                if pairs else None
            ),
            "mean_client_to_mean_cosine": cls._mean(valid_client_to_mean),
            "client_to_mean_cosines": client_to_mean,
        }

    @torch.no_grad()
    def snapshot_momentum(self, server):
        """Snapshot m^t before the server updates it for the current round."""
        if not hasattr(server, "global_momentum"):
            raise ValueError("FedACG global momentum is unavailable")
        return {
            name: self._flatten(server.global_momentum, keys)
            for name, keys in self.expert_groups.items()
        }

    def _client_layer_aggregate(self, client_layer_stats):
        by_layer = defaultdict(lambda: {
            "token_positions": 0,
            "entropy_sum": 0.0,
            "normalized_entropy_sum": 0.0,
            "router_grad_norm_sum": 0.0,
            "router_grad_observations": 0,
            "dispatch_counts": None,
            "router_probability_mass": None,
        })
        for stats_by_layer in client_layer_stats:
            for layer, stats in (stats_by_layer or {}).items():
                target = by_layer[layer]
                positions = int(stats.get("token_positions", 0))
                target["token_positions"] += positions
                if stats.get("router_entropy") is not None:
                    target["entropy_sum"] += float(stats["router_entropy"]) * positions
                if stats.get("normalized_router_entropy") is not None:
                    target["normalized_entropy_sum"] += (
                        float(stats["normalized_router_entropy"]) * positions
                    )
                grad_norm = stats.get("router_grad_norm_mean")
                grad_observations = int(
                    stats.get("router_grad_observations", 0)
                )
                if grad_norm is not None and grad_observations > 0:
                    target["router_grad_norm_sum"] += (
                        float(grad_norm) * grad_observations
                    )
                    target["router_grad_observations"] += grad_observations
                for field in ("dispatch_counts", "router_probability_mass"):
                    values = stats.get(field)
                    if values is not None:
                        if target[field] is None:
                            target[field] = [0.0] * len(values)
                        target[field] = [
                            old + float(value)
                            for old, value in zip(target[field], values)
                        ]

        rows = []
        for layer, stats in sorted(by_layer.items()):
            positions = stats["token_positions"]
            dispatch = stats["dispatch_counts"] or []
            probability_mass = stats["router_probability_mass"] or []
            probabilities = [
                value / positions for value in probability_mass
            ] if positions else []
            rows.append({
                "moe_layer": layer,
                "token_positions": positions,
                "router_entropy": (
                    stats["entropy_sum"] / positions if positions else None
                ),
                "normalized_router_entropy": (
                    stats["normalized_entropy_sum"] / positions
                    if positions else None
                ),
                "router_load_cv": self._cv(dispatch),
                "router_importance_cv": self._cv(probabilities),
                "router_grad_norm_mean": (
                    stats["router_grad_norm_sum"]
                    / stats["router_grad_observations"]
                    if stats["router_grad_observations"] else None
                ),
                "router_grad_observations": stats["router_grad_observations"],
            })
        return rows

    def record_round(
        self,
        round_index,
        client_ids,
        client_expert_stats,
        client_layer_stats,
        local_deltas,
        client_loss_by_id,
        momentum_before,
        server,
        previous_model_state,
        updated_model_state,
        current_lr,
        round_seconds,
        test_accuracy=None,
    ):
        client_count = len(client_ids)
        if client_count == 0:
            raise ValueError("Cannot record diagnostics without participating clients")
        if len(client_expert_stats) != client_count:
            raise ValueError("Expected one expert diagnostic summary per client")
        if len(client_layer_stats) != client_count:
            raise ValueError("Expected one router diagnostic summary per client")
        if momentum_before is None:
            raise ValueError("Pre-aggregation momentum snapshot is required")

        expert_client_rows = []
        layer_client_rows = []
        client_round_rows = []
        detail_round = (
            self.detail_interval > 0
            and (
                round_index == 1
                or round_index % self.detail_interval == 0
                or (
                    self.total_rounds is not None
                    and round_index == self.total_rounds
                )
            )
        )

        profile_by_id = self.client_profiles
        per_client_layer_totals = []
        for stats_by_expert in client_expert_stats:
            layer_totals = defaultdict(int)
            for name, stats in (stats_by_expert or {}).items():
                layer = name.rsplit(".experts.", 1)[0]
                layer_totals[layer] += int(stats.get("token_count", 0))
            per_client_layer_totals.append(layer_totals)

        # Per-client loss/profile rows are small and useful at every round.
        loss_values = []
        for index, client_id in enumerate(client_ids):
            client_id = int(client_id)
            profile = profile_by_id.get(client_id, {})
            loss_dict = client_loss_by_id.get(client_id, {})
            local_loss = next(
                (
                    float(value) for key, value in loss_dict.items()
                    if str(key).startswith("loss/")
                ),
                None,
            )
            if local_loss is not None and math.isfinite(local_loss):
                loss_values.append(local_loss)
            client_round_rows.append({
                "round": int(round_index),
                "client_id": client_id,
                "local_loss": local_loss,
                "learning_rate": float(current_lr),
                "sample_count": profile.get("sample_count", ""),
                "num_classes_present": profile.get("num_classes_present", ""),
                "label_entropy": profile.get("label_entropy", ""),
                "normalized_label_entropy": profile.get(
                    "normalized_label_entropy", ""
                ),
                "max_class_fraction": profile.get("max_class_fraction", ""),
                "class_counts": profile.get("class_counts", ""),
            })

            if detail_round:
                for layer, stats in (client_layer_stats[index] or {}).items():
                    layer_client_rows.append({
                        "round": int(round_index),
                        "client_id": client_id,
                        "moe_layer": layer,
                        "token_positions": int(stats.get("token_positions", 0)),
                        "router_entropy": stats.get("router_entropy"),
                        "normalized_router_entropy": stats.get(
                            "normalized_router_entropy"
                        ),
                        "router_load_cv": stats.get("router_load_cv"),
                        "router_importance_cv": stats.get(
                            "router_importance_cv"
                        ),
                        "router_grad_norm_mean": stats.get(
                            "router_grad_norm_mean"
                        ),
                        "router_grad_observations": int(
                            stats.get("router_grad_observations", 0)
                        ),
                    })

        # Build client update vectors once per expert. The same vectors provide
        # norms, pairwise conflicts and alignment with the pre-round momentum.
        expert_rows = []
        total_token_count_by_layer = defaultdict(int)
        for stats_by_expert in client_expert_stats:
            for name, stats in (stats_by_expert or {}).items():
                layer = name.rsplit(".experts.", 1)[0]
                total_token_count_by_layer[layer] += int(
                    stats.get("token_count", 0)
                )

        for name, keys in self.expert_groups.items():
            layer, expert_id = name.rsplit(".experts.", 1)
            per_client_stats = [
                (stats_by_expert or {}).get(name, {})
                for stats_by_expert in client_expert_stats
            ]
            vectors = self._client_vectors(local_deltas, keys, client_count)
            update_metrics = self._client_update_metrics(vectors)
            current_update = self._flatten(server.global_delta, keys)
            old_momentum = momentum_before[name].detach().float().cpu()
            momentum_after = self._flatten(server.global_momentum, keys)
            actual_server_step = (
                self._flatten(updated_model_state, keys)
                - self._flatten(previous_model_state, keys)
            )

            token_count = sum(
                int(stats.get("token_count", 0)) for stats in per_client_stats
            )
            active_count = sum(
                int(stats.get("token_count", 0)) > 0
                for stats in per_client_stats
            )
            layer_token_total = total_token_count_by_layer[layer]
            layer_positions = sum(
                int((stats_by_layer or {}).get(layer, {}).get(
                    "token_positions", 0
                ))
                for stats_by_layer in client_layer_stats
            )
            cls_count = sum(
                int(stats.get("cls_dispatch_count", 0))
                for stats in per_client_stats
            )
            patch_count = sum(
                int(stats.get("patch_dispatch_count", 0))
                for stats in per_client_stats
            )
            router_dispatch_count = sum(
                int(stats.get("router_dispatch_count", 0))
                for stats in per_client_stats
            )
            gate_mass = sum(
                float(stats.get("gate_mass", 0.0) or 0.0)
                for stats in per_client_stats
            )
            router_probability_mass = sum(
                float(stats.get("router_probability_mass", 0.0) or 0.0)
                for stats in per_client_stats
            )
            active_steps = sum(
                int(stats.get("active_optimizer_steps", 0))
                for stats in per_client_stats
            )

            def weighted_gradient_mean(metric, observations):
                numerator = 0.0
                denominator = 0
                for stats in per_client_stats:
                    value = stats.get(metric)
                    count = int(stats.get(observations, 0))
                    if value is not None and count > 0:
                        numerator += float(value) * count
                        denominator += count
                return numerator / denominator if denominator else None

            momentum_norm = self._vector_norm(old_momentum)
            update_norm = self._vector_norm(current_update)
            momentum_after_norm = self._vector_norm(momentum_after)
            actual_step_norm = self._vector_norm(actual_server_step)
            beta = float(server._momentum_coefficient(sorted(keys)[0]))
            cosine = self._cosine(old_momentum, current_update)
            projection_ratio = (
                beta * float(torch.dot(old_momentum, current_update).item())
                / (update_norm * update_norm + self.EPS)
                if math.isfinite(update_norm) else None
            )
            norm_ratio = (
                beta * momentum_norm / (update_norm + self.EPS)
                if math.isfinite(momentum_norm) and math.isfinite(update_norm)
                else None
            )

            parallel_norm = None
            perpendicular_norm = None
            parallel_energy_ratio = None
            perpendicular_energy_ratio = None
            consensus_step_cosine = None
            consensus_relative_difference = None
            if update_norm > self.EPS and momentum_norm >= 0:
                coefficient = float(torch.dot(old_momentum, current_update).item()) / (
                    update_norm * update_norm
                )
                parallel = coefficient * current_update
                perpendicular = old_momentum - parallel
                parallel_norm = self._vector_norm(parallel)
                perpendicular_norm = self._vector_norm(perpendicular)
                momentum_squared = momentum_norm * momentum_norm
                if momentum_squared > self.EPS:
                    parallel_energy_ratio = (
                        parallel_norm * parallel_norm / momentum_squared
                    )
                    perpendicular_energy_ratio = (
                        perpendicular_norm * perpendicular_norm / momentum_squared
                    )
                actual_step = beta * old_momentum + current_update
                consensus_momentum = (
                    current_update / update_norm * momentum_norm
                )
                consensus_step = beta * consensus_momentum + current_update
                consensus_step_cosine = self._cosine(
                    actual_step, consensus_step
                )
                consensus_relative_difference = (
                    self._vector_norm(actual_step - consensus_step)
                    / (self._vector_norm(consensus_step) + self.EPS)
                )

            if token_count == 0:
                self.inactive_rounds[name] += 1
            else:
                self.inactive_rounds[name] = 0

            row = {
                "round": int(round_index),
                "moe_layer": layer,
                "expert_id": expert_id,
                "expert_name": name,
                "token_count": token_count,
                "router_dispatch_count": router_dispatch_count,
                "dispatch_count_match": int(token_count == router_dispatch_count),
                "layer_token_total": layer_token_total,
                "token_exposure_ratio": (
                    token_count / layer_token_total if layer_token_total else 0.0
                ),
                "cls_dispatch_count": cls_count,
                "patch_dispatch_count": patch_count,
                "active_clients": active_count,
                "participating_clients": client_count,
                "active_client_fraction": active_count / client_count,
                "consecutive_inactive_rounds": self.inactive_rounds[name],
                "gate_mass": gate_mass,
                "mean_selected_gate": (
                    gate_mass / token_count if token_count else None
                ),
                "router_probability_mass": router_probability_mass,
                "mean_router_probability": (
                    router_probability_mass / layer_positions
                    if layer_positions else None
                ),
                "active_optimizer_steps_total": active_steps,
                "mean_active_optimizer_steps": (
                    active_steps / active_count if active_count else 0.0
                ),
                "mean_ffn_grad_norm": weighted_gradient_mean(
                    "ffn_grad_norm_mean", "ffn_grad_observations"
                ),
                "mean_head_grad_norm": weighted_gradient_mean(
                    "head_grad_norm_mean", "head_grad_observations"
                ),
                "mean_total_grad_norm": weighted_gradient_mean(
                    "total_grad_norm_mean", "total_grad_observations"
                ),
                "ffn_grad_observations": sum(
                    int(stats.get("ffn_grad_observations", 0))
                    for stats in per_client_stats
                ),
                "head_grad_observations": sum(
                    int(stats.get("head_grad_observations", 0))
                    for stats in per_client_stats
                ),
                "update_client_count": update_metrics["update_client_count"],
                "update_client_fraction": update_metrics["update_client_fraction"],
                "mean_client_update_norm": update_metrics["mean_client_update_norm"],
                "std_client_update_norm": update_metrics["std_client_update_norm"],
                "pairwise_cosine_mean": update_metrics["pairwise_cosine_mean"],
                "pairwise_cosine_min": update_metrics["pairwise_cosine_min"],
                "pairwise_conflict_rate": update_metrics["pairwise_conflict_rate"],
                "mean_client_to_mean_cosine": update_metrics[
                    "mean_client_to_mean_cosine"
                ],
                "aggregated_innovation_norm": update_norm,
                "momentum_norm": momentum_norm,
                "momentum_after_norm": momentum_after_norm,
                "momentum_beta": beta,
                "momentum_update_cosine": cosine,
                "momentum_projection_ratio": (
                    projection_ratio if math.isfinite(projection_ratio)
                    else None
                ) if projection_ratio is not None else None,
                "momentum_update_norm_ratio": norm_ratio,
                "momentum_parallel_norm": parallel_norm,
                "momentum_perpendicular_norm": perpendicular_norm,
                "momentum_parallel_energy_ratio": parallel_energy_ratio,
                "momentum_perpendicular_energy_ratio": perpendicular_energy_ratio,
                "actual_server_step_norm": actual_step_norm,
                "inactive_expert_server_step_norm": (
                    actual_step_norm if token_count == 0 else None
                ),
                "history_consensus_step_cosine": consensus_step_cosine,
                "history_consensus_relative_difference": consensus_relative_difference,
            }
            expert_rows.append(row)

            if detail_round:
                for index, client_id in enumerate(client_ids):
                    stats = per_client_stats[index]
                    layer_client_total = per_client_layer_totals[index][layer]
                    client_vector = update_metrics["vectors"][index]
                    client_momentum_cosine = self._cosine(
                        old_momentum, client_vector
                    )
                    expert_client_rows.append({
                        "round": int(round_index),
                        "client_id": int(client_id),
                        "moe_layer": layer,
                        "expert_id": expert_id,
                        "expert_name": name,
                        "token_count": int(stats.get("token_count", 0)),
                        "client_layer_token_total": layer_client_total,
                        "token_exposure_ratio": (
                            int(stats.get("token_count", 0)) / layer_client_total
                            if layer_client_total else 0.0
                        ),
                        "cls_dispatch_count": int(
                            stats.get("cls_dispatch_count", 0)
                        ),
                        "patch_dispatch_count": int(
                            stats.get("patch_dispatch_count", 0)
                        ),
                        "gate_mass": stats.get("gate_mass", 0.0),
                        "mean_selected_gate": stats.get("mean_selected_gate"),
                        "mean_router_probability": stats.get(
                            "mean_router_probability"
                        ),
                        "active_optimizer_steps": int(
                            stats.get("active_optimizer_steps", 0)
                        ),
                        "ffn_grad_norm_mean": stats.get("ffn_grad_norm_mean"),
                        "head_grad_norm_mean": stats.get("head_grad_norm_mean"),
                        "total_grad_norm_mean": stats.get("total_grad_norm_mean"),
                        "update_norm": update_metrics["norms"][index],
                        "update_client": int(
                            update_metrics["norms"][index] > self.EPS
                        ),
                        "momentum_client_update_cosine": client_momentum_cosine,
                        "client_to_mean_update_cosine": (
                            update_metrics["client_to_mean_cosines"][index]
                        ),
                    })

        router_rows = []
        for row in self._client_layer_aggregate(client_layer_stats):
            router_rows.append({"round": int(round_index), **row})

        expert_innovation_norm = self._state_norm(
            server.global_delta, self.expert_keys
        )
        shared_innovation_norm = self._state_norm(
            server.global_delta, self.shared_keys
        )
        expert_server_step_norm = self._state_difference_norm(
            updated_model_state, previous_model_state, self.expert_keys
        )
        shared_server_step_norm = self._state_difference_norm(
            updated_model_state, previous_model_state, self.shared_keys
        )
        round_row = {
            "round": int(round_index),
            "participating_clients": client_count,
            "learning_rate": float(current_lr),
            "local_loss_mean": self._mean(loss_values),
            "local_loss_std": self._std(loss_values),
            "local_loss_min": min(loss_values) if loss_values else None,
            "local_loss_max": max(loss_values) if loss_values else None,
            "test_accuracy": test_accuracy,
            "expert_innovation_norm": expert_innovation_norm,
            "shared_innovation_norm": shared_innovation_norm,
            "expert_to_shared_innovation_ratio": (
                expert_innovation_norm / (shared_innovation_norm + self.EPS)
            ),
            "expert_server_step_norm": expert_server_step_norm,
            "shared_server_step_norm": shared_server_step_norm,
            "expert_to_shared_server_step_ratio": (
                expert_server_step_norm / (shared_server_step_norm + self.EPS)
            ),
            "round_seconds": float(round_seconds),
        }

        self._write_rows(
            "round_summary.csv", self.ROUND_FIELDS, [round_row]
        )
        self._write_rows(
            "router_round.csv", self.ROUTER_ROUND_FIELDS, router_rows
        )
        self._write_rows(
            "expert_round.csv", self.EXPERT_ROUND_FIELDS, expert_rows
        )
        self._write_rows(
            "client_round.csv", self.CLIENT_ROUND_FIELDS, client_round_rows
        )
        if detail_round:
            self._write_rows(
                "client_expert.csv", self.CLIENT_EXPERT_FIELDS,
                expert_client_rows
            )
            self._write_rows(
                "client_layer.csv", self.CLIENT_LAYER_FIELDS,
                layer_client_rows
            )

        if (
            round_index == 1
            or round_index % self.log_interval == 0
            or (
                self.total_rounds is not None
                and round_index == self.total_rounds
            )
        ):
            self._log_round(round_index, expert_rows, router_rows)

    def _log_round(self, round_index, expert_rows, router_rows):
        for layer in sorted({row["moe_layer"] for row in expert_rows}):
            rows = sorted(
                (row for row in expert_rows if row["moe_layer"] == layer),
                key=lambda row: int(row["expert_id"]),
            )
            exposure = ",".join(
                f"{row['token_exposure_ratio']:.3f}" for row in rows
            )
            active = ",".join(
                f"{row['active_clients']}/{row['participating_clients']}"
                for row in rows
            )
            conflict = ",".join(
                "NA" if row["pairwise_conflict_rate"] is None
                else f"{row['pairwise_conflict_rate']:.2f}"
                for row in rows
            )
            cosine = ",".join(
                "NA" if row["momentum_update_cosine"] is None
                else f"{row['momentum_update_cosine']:.2f}"
                for row in rows
            )
            logger.info(
                "[ExpertDiagnostics round=%d] layer=%s exposure=[%s] "
                "active_clients=[%s] conflict=[%s] momentum_cosine=[%s]",
                round_index, layer, exposure, active, conflict, cosine
            )
        for row in router_rows:
            logger.info(
                "[RouterDiagnostics round=%d] layer=%s entropy=%.4f "
                "load_cv=%.4f importance_cv=%.4f",
                round_index, row["moe_layer"],
                row["router_entropy"] or 0.0,
                row["router_load_cv"] or 0.0,
                row["router_importance_cv"] or 0.0,
            )

    def close(self):
        for handle in self._files.values():
            handle.flush()
            handle.close()
        self._files.clear()
        self._writers.clear()
