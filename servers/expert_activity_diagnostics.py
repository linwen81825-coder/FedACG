"""Comprehensive observational diagnostics for federated Switch-MoE training.

No diagnostic value is fed back into routing, local optimization, aggregation,
or server momentum. Client updates are measured relative to the exact
FedACG-lookahead model broadcast to that client.
"""
import csv
import json
import logging
import math
import platform
import subprocess
from collections import Counter
from pathlib import Path

import torch

from models.expert_parameters import switch_expert_parameter_groups
from models.switch_transformer import TopKMoE

logger = logging.getLogger(__name__)


class ExpertActivityDiagnostics:
    """Write experiment-, round-, client-, and expert-level diagnostic files."""

    EPS = 1e-12

    CLIENT_EXPERT_FIELDS = (
        "round", "client_id", "moe_layer", "expert_id", "expert_name",
        "token_count", "cls_token_count", "patch_token_count",
        "client_layer_token_count", "token_exposure_ratio",
        "cls_exposure_ratio", "patch_exposure_ratio",
        "gate_mass", "cls_gate_mass", "patch_gate_mass",
        "mean_selected_gate", "mean_router_probability",
        "grad_norm_mean", "ffn_grad_norm_mean", "head_grad_norm_mean",
        "expert_update_norm", "ffn_update_norm", "head_update_norm",
        "delta_momentum_cosine", "delta_mean_cosine",
    )
    EXPERT_ROUND_FIELDS = (
        "round", "moe_layer", "expert_id", "expert_name",
        "token_count", "layer_token_total", "token_exposure_ratio",
        "active_clients", "participating_clients", "active_client_fraction",
        "consecutive_inactive_rounds", "max_consecutive_inactive_rounds",
        "cls_token_count", "patch_token_count",
        "cls_exposure_ratio", "patch_exposure_ratio",
        "gate_mass", "mean_selected_gate", "mean_router_probability",
        "mean_grad_norm", "mean_ffn_grad_norm", "mean_head_grad_norm",
        "aggregated_innovation_norm", "server_step_norm",
        "server_step_momentum_cosine", "momentum_norm", "momentum_beta",
        "momentum_update_cosine", "momentum_projection_ratio",
        "momentum_update_norm_ratio",
        "momentum_correction_parallel_norm",
        "momentum_correction_perpendicular_norm",
        "momentum_correction_parallel_fraction",
        "momentum_correction_perpendicular_fraction",
        "momentum_correction_perpendicular_update_ratio",
        "consensus_replacement_step_norm",
        "history_consensus_step_cosine",
        "history_consensus_step_relative_difference",
        "mean_client_update_norm", "std_client_update_norm",
        "mean_client_to_mean_cosine", "pairwise_cosine_mean",
        "pairwise_conflict_rate",
    )
    CLIENT_LAYER_FIELDS = (
        "round", "client_id", "moe_layer", "token_positions",
        "successful_optimizer_steps",
        "router_entropy", "router_load_cv", "router_importance_cv",
        "router_grad_norm_mean", "router_update_norm",
        "router_momentum_norm", "router_momentum_cosine",
        "router_delta_mean_cosine",
    )
    CLIENT_ROUND_FIELDS = (
        "round", "client_id", "local_loss", "learning_rate",
        "sample_count", "label_entropy", "normalized_label_entropy",
        "max_class_fraction",
    )
    ROUND_FIELDS = (
        "round", "participating_clients", "learning_rate",
        "mean_local_loss", "std_local_loss", "min_local_loss", "max_local_loss",
        "test_accuracy", "expert_innovation_norm", "shared_innovation_norm",
        "expert_to_shared_innovation_ratio",
        "expert_server_step_norm", "shared_server_step_norm",
        "expert_to_shared_server_step_ratio", "mean_expert_momentum_cosine",
        "mean_expert_pairwise_conflict_rate", "round_seconds",
    )

    def __init__(self, model, output_dir, interval=50, total_rounds=None):
        self.model = model
        self.output_dir = Path(output_dir)
        self.interval = int(interval)
        self.total_rounds = int(total_rounds) if total_rounds is not None else None
        if self.interval <= 0:
            raise ValueError("diagnostic interval must be positive")

        self.expert_groups = switch_expert_parameter_groups(model)
        self.expert_ffn_groups = {
            name: frozenset(key for key in keys if ".head." not in key)
            for name, keys in self.expert_groups.items()
        }
        self.expert_head_groups = {
            name: frozenset(key for key in keys if ".head." in key)
            for name, keys in self.expert_groups.items()
        }
        self.router_groups = {}
        for module_name, module in model.named_modules():
            if isinstance(module, TopKMoE):
                layer_name = module_name or "moe"
                prefix = f"{module_name}." if module_name else ""
                self.router_groups[layer_name] = frozenset(
                    f"{prefix}router.{parameter_name}"
                    for parameter_name, _ in module.router.named_parameters()
                )

        self._writers = {}
        self._files = {}
        self.client_profiles = {}
        self.inactive_rounds = {name: 0 for name in self.expert_groups}
        self.max_inactive_rounds = {name: 0 for name in self.expert_groups}

    @staticmethod
    def _flatten_state(state_dict, keys):
        tensors = [
            state_dict[key].detach().reshape(-1).to(device="cpu", dtype=torch.float32)
            for key in sorted(keys)
        ]
        return torch.cat(tensors) if tensors else torch.zeros(0, dtype=torch.float32)

    @staticmethod
    def _flatten_client_delta(local_deltas, keys, client_position):
        tensors = [
            local_deltas[key][client_position].detach().reshape(-1).to(
                device="cpu", dtype=torch.float32
            )
            for key in sorted(keys)
        ]
        return torch.cat(tensors) if tensors else torch.zeros(0, dtype=torch.float32)

    @staticmethod
    def _state_norm(state_dict, keys):
        squared_norm = None
        for key in sorted(keys):
            term = state_dict[key].detach().float().pow(2).sum()
            squared_norm = term if squared_norm is None else squared_norm + term
        return math.sqrt(float(squared_norm.item())) if squared_norm is not None else 0.0

    @staticmethod
    def _state_difference_norm(current_state, previous_state, keys):
        squared_norm = None
        for key in sorted(keys):
            difference = (
                current_state[key].detach().float()
                - previous_state[key].detach().float()
            )
            term = difference.pow(2).sum()
            squared_norm = term if squared_norm is None else squared_norm + term
        return math.sqrt(float(squared_norm.item())) if squared_norm is not None else 0.0

    @staticmethod
    def _norm(vector):
        return float(torch.linalg.vector_norm(vector).item())

    @classmethod
    def _cosine(cls, left, right):
        if left.numel() == 0 or right.numel() == 0:
            return None
        left_norm = cls._norm(left)
        right_norm = cls._norm(right)
        if left_norm <= cls.EPS or right_norm <= cls.EPS:
            return None
        value = float(torch.dot(left, right).item() / (left_norm * right_norm))
        return max(-1.0, min(1.0, value)) if math.isfinite(value) else None

    @classmethod
    def _momentum_metrics(cls, momentum, update, beta):
        momentum_norm = cls._norm(momentum)
        update_norm = cls._norm(update)
        cosine = cls._cosine(momentum, update)
        projection = (
            beta * float(torch.dot(momentum, update).item())
            / (update_norm * update_norm)
            if update_norm > cls.EPS else None
        )
        ratio = (
            beta * momentum_norm / update_norm
            if update_norm > cls.EPS else None
        )
        return {
            "momentum_norm": momentum_norm,
            "update_norm": update_norm,
            "momentum_update_cosine": cosine,
            "momentum_projection_ratio": (
                projection if projection is not None and math.isfinite(projection) else None
            ),
            "momentum_update_norm_ratio": (
                ratio if ratio is not None and math.isfinite(ratio) else None
            ),
        }

    @classmethod
    def _momentum_direction_metrics(cls, momentum, update, beta, server_step):
        """Decompose historical momentum against this round's client consensus.

        The consensus counterfactual keeps the historical momentum magnitude
        but replaces its direction with the current-round mean update. This
        isolates directional information carried by history from a mere
        change in momentum magnitude. All vectors are expert-parameter vectors
        measured relative to the same FedACG-lookahead broadcast model.
        """
        momentum_norm = cls._norm(momentum)
        update_norm = cls._norm(update)
        if update_norm <= cls.EPS:
            return {
                "momentum_correction_parallel_norm": None,
                "momentum_correction_perpendicular_norm": None,
                "momentum_correction_parallel_fraction": None,
                "momentum_correction_perpendicular_fraction": None,
                "momentum_correction_perpendicular_update_ratio": None,
                "consensus_replacement_step_norm": None,
                "history_consensus_step_cosine": None,
                "history_consensus_step_relative_difference": None,
            }

        if momentum_norm <= cls.EPS:
            parallel_norm = 0.0
            perpendicular_norm = 0.0
            parallel_fraction = None
            perpendicular_fraction = None
            consensus_momentum = torch.zeros_like(update)
        else:
            coefficient = float(torch.dot(momentum, update).item()) / (
                update_norm * update_norm
            )
            parallel = coefficient * update
            perpendicular = momentum - parallel
            parallel_norm = cls._norm(parallel)
            perpendicular_norm = cls._norm(perpendicular)
            parallel_fraction = min(1.0, max(0.0, parallel_norm / momentum_norm))
            perpendicular_fraction = min(
                1.0, max(0.0, perpendicular_norm / momentum_norm)
            )
            consensus_momentum = (momentum_norm / update_norm) * update

        correction_scale = abs(float(beta))
        consensus_step = update + float(beta) * consensus_momentum
        consensus_step_norm = cls._norm(consensus_step)
        step_cosine = cls._cosine(server_step, consensus_step)
        step_relative_difference = cls._norm(
            server_step - consensus_step
        ) / (consensus_step_norm + cls.EPS)

        return {
            "momentum_correction_parallel_norm": correction_scale * parallel_norm,
            "momentum_correction_perpendicular_norm": correction_scale * perpendicular_norm,
            "momentum_correction_parallel_fraction": parallel_fraction,
            "momentum_correction_perpendicular_fraction": perpendicular_fraction,
            "momentum_correction_perpendicular_update_ratio": (
                correction_scale * perpendicular_norm / (update_norm + cls.EPS)
            ),
            "consensus_replacement_step_norm": consensus_step_norm,
            "history_consensus_step_cosine": step_cosine,
            "history_consensus_step_relative_difference": (
                step_relative_difference
                if math.isfinite(step_relative_difference) else None
            ),
        }

    @staticmethod
    def _pairwise_metrics(vectors):
        similarities = []
        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                value = ExpertActivityDiagnostics._cosine(vectors[i], vectors[j])
                if value is not None:
                    similarities.append(value)
        if not similarities:
            return None, None
        return (
            sum(similarities) / len(similarities),
            sum(value < 0 for value in similarities) / len(similarities),
        )

    def snapshot_momentum(self, server):
        """Snapshot pre-aggregation momentum for experts and routers."""
        if not hasattr(server, "global_momentum"):
            raise ValueError("FedACG global momentum is unavailable")
        return {
            "experts": {
                name: self._flatten_state(server.global_momentum, keys)
                for name, keys in self.expert_groups.items()
            },
            "routers": {
                name: self._flatten_state(server.global_momentum, keys)
                for name, keys in self.router_groups.items()
            },
        }

    def _write_rows(self, filename, fields, rows):
        if not rows:
            return
        if filename not in self._writers:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            file_handle = (self.output_dir / filename).open(
                "w", newline="", encoding="utf-8"
            )
            writer = csv.DictWriter(file_handle, fieldnames=fields)
            writer.writeheader()
            self._files[filename] = file_handle
            self._writers[filename] = writer
        self._writers[filename].writerows(rows)
        self._files[filename].flush()

    def write_run_metadata(self, config, train_dataset, client_split_ids,
                           num_clients, participation_rate, subset_classes=None):
        """Write resolved experiment settings and one-time client label profiles."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        try:
            git_commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True, check=False,
            ).stdout.strip() or None
            git_branch = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True, text=True, check=False,
            ).stdout.strip() or None
        except Exception:
            git_commit = None
            git_branch = None

        gpu_names = (
            [torch.cuda.get_device_name(index)
             for index in range(torch.cuda.device_count())]
            if torch.cuda.is_available() else []
        )
        parameter_counts = {
            name: sum(parameter.numel() for parameter in module.parameters())
            for name, module in self.model.named_modules()
            if isinstance(module, TopKMoE)
        }
        all_parameter_count = sum(p.numel() for p in self.model.parameters())
        expert_parameter_count = sum(
            p.numel() for name, p in self.model.named_parameters()
            if any(name in keys for keys in self.expert_groups.values())
        )
        router_parameter_count = sum(
            p.numel() for name, p in self.model.named_parameters()
            if any(name in keys for keys in self.router_groups.values())
        )

        metadata = {
            "git_commit": git_commit,
            "git_branch": git_branch,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_names": gpu_names,
            "num_clients": int(num_clients),
            "participation_rate": float(participation_rate),
            "effective_clients_per_round": max(
                int(float(participation_rate) * int(num_clients)), 1
            ),
            "total_model_parameters": int(all_parameter_count),
            "expert_parameters": int(expert_parameter_count),
            "router_parameters": int(router_parameter_count),
            "shared_parameters_excluding_experts_and_routers": int(
                all_parameter_count - expert_parameter_count - router_parameter_count
            ),
            "moe_module_parameter_counts": parameter_counts,
            "config": config,
        }
        with (self.output_dir / "run_config.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2, default=str)

        targets = getattr(train_dataset, "targets", None)
        if targets is None:
            targets = getattr(train_dataset, "labels", None)
        if targets is None:
            targets = [train_dataset[index][1] for index in range(len(train_dataset))]
        if torch.is_tensor(targets):
            targets = targets.detach().cpu().tolist()
        else:
            targets = list(targets)
        targets = [int(value.item()) if torch.is_tensor(value) else int(value)
                   for value in targets]

        class_ids = sorted(set(targets))
        allowed_classes = (
            set(int(value) for value in subset_classes)
            if subset_classes is not None else None
        )
        profile_class_ids = (
            [class_id for class_id in class_ids if class_id in allowed_classes]
            if allowed_classes is not None else class_ids
        )
        profile_fields = [
            "client_id", "sample_count", "num_classes_present",
            "label_entropy", "normalized_label_entropy", "max_class_fraction",
        ] + [f"class_{class_id}_count" for class_id in class_ids]
        profile_rows = []
        for client_id, indices in sorted(client_split_ids.items()):
            counts = Counter()
            for index in indices:
                label = targets[int(index)]
                if allowed_classes is None or label in allowed_classes:
                    counts[label] += 1
            sample_count = sum(counts.values())
            probabilities = [
                count / sample_count for count in counts.values()
            ] if sample_count else []
            entropy = -sum(p * math.log(p) for p in probabilities if p > 0)
            normalized_entropy = (
                entropy / math.log(len(profile_class_ids))
                if len(profile_class_ids) > 1 else 0.0
            )
            row = {
                "client_id": int(client_id),
                "sample_count": int(sample_count),
                "num_classes_present": len(counts),
                "label_entropy": entropy,
                "normalized_label_entropy": normalized_entropy,
                "max_class_fraction": (
                    max(counts.values()) / sample_count if sample_count else 0.0
                ),
            }
            row.update({
                f"class_{class_id}_count": int(counts.get(class_id, 0))
                for class_id in class_ids
            })
            profile_rows.append(row)
        self.client_profiles = {
            int(row["client_id"]): row for row in profile_rows
        }
        # Close this one-time file immediately: Trainer.local_update is spawned
        # with multiprocessing after initialization, so no live file handle
        # may be retained on the Trainer diagnostics object at that point.
        with (self.output_dir / "client_data_profile.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=profile_fields)
            writer.writeheader()
            writer.writerows(profile_rows)

    def should_record_round(self, round_index):
        """Whether this round should emit detailed diagnostic rows."""
        return (
            int(round_index) == 1
            or int(round_index) % self.interval == 0
            or (
                self.total_rounds is not None
                and int(round_index) == self.total_rounds
            )
        )

    def record_round(self, round_index, client_ids, client_expert_stats,
                     client_layer_stats, local_deltas, local_loss_dicts,
                     momentum_before, server, current_lr, round_seconds,
                     previous_model_state, updated_model_state,
                     test_accuracy=None):
        """Record one completed round; all client arrays use result-arrival order."""
        count = len(client_ids)
        should_record = self.should_record_round(round_index)
        if count == 0:
            raise ValueError("Cannot diagnose a round with no participating clients")
        if len(client_expert_stats) != count or len(client_layer_stats) != count:
            raise ValueError("Client diagnostic records must align with client update order")
        if should_record and momentum_before is None:
            raise ValueError("Pre-aggregation momentum snapshot is required on sampled rounds")

        # Track inactivity across every round, even when detailed rows are
        # sampled sparsely. This keeps consecutive_inactive_rounds exact.
        round_expert_token_totals = {
            expert_name: sum(
                int(client_expert_stats[i].get(expert_name, {}).get("token_count", 0))
                for i in range(count)
            )
            for expert_name in self.expert_groups
        }
        for expert_name, total_tokens in round_expert_token_totals.items():
            if total_tokens == 0:
                self.inactive_rounds[expert_name] += 1
                self.max_inactive_rounds[expert_name] = max(
                    self.max_inactive_rounds[expert_name],
                    self.inactive_rounds[expert_name],
                )
            else:
                self.inactive_rounds[expert_name] = 0

        if not should_record:
            return

        expert_round_rows = []
        client_expert_rows = []
        client_layer_rows = []
        client_round_rows = []

        layer_token_totals = {}
        for expert_name in self.expert_groups:
            layer_name = expert_name.rsplit(".experts.", 1)[0]
            total = round_expert_token_totals[expert_name]
            layer_token_totals[layer_name] = layer_token_totals.get(layer_name, 0) + total

        for expert_name, keys in self.expert_groups.items():
            layer_name, expert_id = expert_name.rsplit(".experts.", 1)
            ffn_keys = self.expert_ffn_groups[expert_name]
            head_keys = self.expert_head_groups[expert_name]
            vectors = [
                self._flatten_client_delta(local_deltas, keys, i)
                for i in range(count)
            ]
            mean_vector = torch.stack(vectors, dim=0).mean(dim=0)
            mean_cosines = [self._cosine(vector, mean_vector) for vector in vectors]
            valid_mean_cosines = [value for value in mean_cosines if value is not None]
            pairwise_mean, pairwise_conflict = self._pairwise_metrics(vectors)

            momentum = momentum_before["experts"][expert_name]
            global_update = self._flatten_state(server.global_delta, keys)
            beta = float(server._momentum_coefficient(sorted(keys)[0]))
            momentum_metrics = self._momentum_metrics(momentum, global_update, beta)
            server_step_vector = (
                self._flatten_state(updated_model_state, keys)
                - self._flatten_state(previous_model_state, keys)
            )
            server_step_norm = self._norm(server_step_vector)
            server_step_momentum_cosine = self._cosine(
                server_step_vector, momentum
            )
            direction_metrics = self._momentum_direction_metrics(
                momentum, global_update, beta, server_step_vector
            )

            client_update_norms = [self._norm(vector) for vector in vectors]
            client_gradient_norms = []
            client_ffn_gradient_norms = []
            client_head_gradient_norms = []
            total_tokens = 0
            total_cls_tokens = 0
            total_patch_tokens = 0
            total_gate_mass = 0.0
            active_clients = 0

            for i, client_id in enumerate(client_ids):
                stats = client_expert_stats[i].get(expert_name, {})
                token_count = int(stats.get("token_count", 0))
                cls_count = int(stats.get("cls_token_count", 0))
                patch_count = int(stats.get("patch_token_count", 0))
                total_tokens += token_count
                total_cls_tokens += cls_count
                total_patch_tokens += patch_count
                total_gate_mass += float(stats.get("gate_mass", 0.0))
                active_clients += int(token_count > 0)

                client_layer_token_count = sum(
                    int(client_expert_stats[i].get(name, {}).get("token_count", 0))
                    for name in self.expert_groups
                    if name.startswith(layer_name + ".experts.")
                )
                vector = vectors[i]
                momentum_cosine = self._cosine(vector, momentum)
                ffn_norm = self._norm(
                    self._flatten_client_delta(local_deltas, ffn_keys, i)
                )
                head_norm = self._norm(
                    self._flatten_client_delta(local_deltas, head_keys, i)
                ) if head_keys else 0.0

                grad_norm = float(stats.get("grad_norm_mean", 0.0))
                ffn_grad_norm = float(stats.get("ffn_grad_norm_mean", 0.0))
                head_grad_norm = float(stats.get("head_grad_norm_mean", 0.0))
                client_gradient_norms.append(grad_norm)
                client_ffn_gradient_norms.append(ffn_grad_norm)
                client_head_gradient_norms.append(head_grad_norm)

                client_expert_rows.append({
                    "round": int(round_index),
                    "client_id": int(client_id),
                    "moe_layer": layer_name,
                    "expert_id": expert_id,
                    "expert_name": expert_name,
                    "token_count": token_count,
                    "cls_token_count": cls_count,
                    "patch_token_count": patch_count,
                    "client_layer_token_count": client_layer_token_count,
                    "token_exposure_ratio": (
                        token_count / client_layer_token_count
                        if client_layer_token_count else 0.0
                    ),
                    "cls_exposure_ratio": (
                        cls_count / (cls_count + patch_count)
                        if cls_count + patch_count else 0.0
                    ),
                    "patch_exposure_ratio": (
                        patch_count / (cls_count + patch_count)
                        if cls_count + patch_count else 0.0
                    ),
                    "gate_mass": float(stats.get("gate_mass", 0.0)),
                    "cls_gate_mass": float(stats.get("cls_gate_mass", 0.0)),
                    "patch_gate_mass": float(stats.get("patch_gate_mass", 0.0)),
                    "mean_selected_gate": float(stats.get("mean_selected_gate", 0.0)),
                    "mean_router_probability": float(
                        stats.get("mean_router_probability", 0.0)
                    ),
                    "grad_norm_mean": grad_norm,
                    "ffn_grad_norm_mean": ffn_grad_norm,
                    "head_grad_norm_mean": head_grad_norm,
                    "expert_update_norm": client_update_norms[i],
                    "ffn_update_norm": ffn_norm,
                    "head_update_norm": head_norm,
                    "delta_momentum_cosine": (
                        "" if momentum_cosine is None else momentum_cosine
                    ),
                    "delta_mean_cosine": (
                        "" if mean_cosines[i] is None else mean_cosines[i]
                    ),
                })

            layer_total = layer_token_totals.get(layer_name, 0)
            expert_round_rows.append({
                "round": int(round_index),
                "moe_layer": layer_name,
                "expert_id": expert_id,
                "expert_name": expert_name,
                "token_count": total_tokens,
                "layer_token_total": layer_total,
                "token_exposure_ratio": (
                    total_tokens / layer_total if layer_total else 0.0
                ),
                "cls_token_count": total_cls_tokens,
                "patch_token_count": total_patch_tokens,
                "cls_exposure_ratio": (
                    total_cls_tokens / (total_cls_tokens + total_patch_tokens)
                    if total_cls_tokens + total_patch_tokens else 0.0
                ),
                "patch_exposure_ratio": (
                    total_patch_tokens / (total_cls_tokens + total_patch_tokens)
                    if total_cls_tokens + total_patch_tokens else 0.0
                ),
                "gate_mass": total_gate_mass,
                "mean_selected_gate": (
                    total_gate_mass / total_tokens if total_tokens else 0.0
                ),
                "mean_router_probability": (
                    sum(float(client_expert_stats[i].get(
                        expert_name, {}
                    ).get("router_prob_mass", 0.0)) for i in range(count))
                    / max(
                        sum(int(client_layer_stats[i].get(
                            layer_name, {}
                        ).get("token_positions", 0)) for i in range(count)),
                        1,
                    )
                ),
                "active_clients": active_clients,
                "participating_clients": count,
                "active_client_fraction": active_clients / count,
                "consecutive_inactive_rounds": self.inactive_rounds[expert_name],
                "max_consecutive_inactive_rounds": self.max_inactive_rounds[expert_name],
                "mean_grad_norm": (
                    sum(client_gradient_norms) / count if client_gradient_norms else 0.0
                ),
                "mean_ffn_grad_norm": (
                    sum(client_ffn_gradient_norms) / count
                    if client_ffn_gradient_norms else 0.0
                ),
                "mean_head_grad_norm": (
                    sum(client_head_gradient_norms) / count
                    if client_head_gradient_norms else 0.0
                ),
                "aggregated_innovation_norm": momentum_metrics["update_norm"],
                "server_step_norm": server_step_norm,
                "server_step_momentum_cosine": (
                    "" if server_step_momentum_cosine is None
                    else server_step_momentum_cosine
                ),
                "momentum_norm": momentum_metrics["momentum_norm"],
                "momentum_beta": beta,
                "momentum_update_cosine": (
                    "" if momentum_metrics["momentum_update_cosine"] is None
                    else momentum_metrics["momentum_update_cosine"]
                ),
                "momentum_projection_ratio": (
                    "" if momentum_metrics["momentum_projection_ratio"] is None
                    else momentum_metrics["momentum_projection_ratio"]
                ),
                "momentum_update_norm_ratio": (
                    "" if momentum_metrics["momentum_update_norm_ratio"] is None
                    else momentum_metrics["momentum_update_norm_ratio"]
                ),
                "momentum_correction_parallel_norm": (
                    "" if direction_metrics["momentum_correction_parallel_norm"] is None
                    else direction_metrics["momentum_correction_parallel_norm"]
                ),
                "momentum_correction_perpendicular_norm": (
                    "" if direction_metrics["momentum_correction_perpendicular_norm"] is None
                    else direction_metrics["momentum_correction_perpendicular_norm"]
                ),
                "momentum_correction_parallel_fraction": (
                    "" if direction_metrics["momentum_correction_parallel_fraction"] is None
                    else direction_metrics["momentum_correction_parallel_fraction"]
                ),
                "momentum_correction_perpendicular_fraction": (
                    "" if direction_metrics["momentum_correction_perpendicular_fraction"] is None
                    else direction_metrics["momentum_correction_perpendicular_fraction"]
                ),
                "momentum_correction_perpendicular_update_ratio": (
                    "" if direction_metrics["momentum_correction_perpendicular_update_ratio"] is None
                    else direction_metrics["momentum_correction_perpendicular_update_ratio"]
                ),
                "consensus_replacement_step_norm": (
                    "" if direction_metrics["consensus_replacement_step_norm"] is None
                    else direction_metrics["consensus_replacement_step_norm"]
                ),
                "history_consensus_step_cosine": (
                    "" if direction_metrics["history_consensus_step_cosine"] is None
                    else direction_metrics["history_consensus_step_cosine"]
                ),
                "history_consensus_step_relative_difference": (
                    "" if direction_metrics["history_consensus_step_relative_difference"] is None
                    else direction_metrics["history_consensus_step_relative_difference"]
                ),
                "mean_client_update_norm": (
                    sum(client_update_norms) / count if client_update_norms else 0.0
                ),
                "std_client_update_norm": (
                    float(torch.tensor(client_update_norms).std(unbiased=False).item())
                    if client_update_norms else 0.0
                ),
                "mean_client_to_mean_cosine": (
                    sum(valid_mean_cosines) / len(valid_mean_cosines)
                    if valid_mean_cosines else ""
                ),
                "pairwise_cosine_mean": (
                    "" if pairwise_mean is None else pairwise_mean
                ),
                "pairwise_conflict_rate": (
                    "" if pairwise_conflict is None else pairwise_conflict
                ),
            })

        for layer_name, keys in self.router_groups.items():
            momentum = momentum_before["routers"][layer_name]
            global_update = self._flatten_state(server.global_delta, keys)
            beta = float(server._momentum_coefficient(sorted(keys)[0]))
            momentum_metrics = self._momentum_metrics(momentum, global_update, beta)
            router_client_vectors = [
                self._flatten_client_delta(local_deltas, keys, i)
                for i in range(count)
            ]
            router_mean_vector = torch.stack(router_client_vectors, dim=0).mean(dim=0)

            for i, client_id in enumerate(client_ids):
                stats = client_layer_stats[i].get(layer_name, {})
                vector = router_client_vectors[i]
                router_momentum_cosine = self._cosine(vector, momentum)
                router_mean_cosine = self._cosine(vector, router_mean_vector)
                client_layer_rows.append({
                    "round": int(round_index),
                    "client_id": int(client_id),
                    "moe_layer": layer_name,
                    "token_positions": int(stats.get("token_positions", 0)),
                    "successful_optimizer_steps": int(
                        stats.get("successful_optimizer_steps", 0)
                    ),
                    "router_entropy": float(stats.get("router_entropy", 0.0)),
                    "router_load_cv": float(stats.get("router_load_cv", 0.0)),
                    "router_importance_cv": float(
                        stats.get("router_importance_cv", 0.0)
                    ),
                    "router_grad_norm_mean": float(
                        stats.get("router_grad_norm_mean", 0.0)
                    ),
                    "router_update_norm": self._norm(vector),
                    "router_momentum_norm": momentum_metrics["momentum_norm"],
                    "router_momentum_cosine": (
                        "" if router_momentum_cosine is None else router_momentum_cosine
                    ),
                    "router_delta_mean_cosine": (
                        "" if router_mean_cosine is None else router_mean_cosine
                    ),
                })

        all_expert_keys = set(
            key for keys in self.expert_groups.values() for key in keys
        )
        shared_keys = set(server.global_delta) - all_expert_keys
        expert_delta_norm = self._state_norm(server.global_delta, all_expert_keys)
        shared_delta_norm = self._state_norm(server.global_delta, shared_keys)
        expert_server_step_norm = self._state_difference_norm(
            updated_model_state, previous_model_state, all_expert_keys
        )
        shared_server_step_norm = self._state_difference_norm(
            updated_model_state, previous_model_state, shared_keys
        )

        primary_loss_values = (
            next(iter(local_loss_dicts.values()))
            if local_loss_dicts else []
        )
        for i, client_id in enumerate(client_ids):
            profile = self.client_profiles.get(int(client_id), {})
            client_round_rows.append({
                "round": int(round_index),
                "client_id": int(client_id),
                "local_loss": (
                    float(primary_loss_values[i])
                    if i < len(primary_loss_values) else ""
                ),
                "learning_rate": float(current_lr),
                "sample_count": int(profile.get("sample_count", 0)),
                "label_entropy": profile.get("label_entropy", ""),
                "normalized_label_entropy": profile.get(
                    "normalized_label_entropy", ""
                ),
                "max_class_fraction": profile.get("max_class_fraction", ""),
            })

        loss_values = [
            float(value)
            for values in local_loss_dicts.values()
            for value in values
        ]
        if loss_values:
            loss_tensor = torch.tensor(loss_values, dtype=torch.float64)
            loss_mean = float(loss_tensor.mean().item())
            loss_std = float(loss_tensor.std(unbiased=False).item())
            loss_min = min(loss_values)
            loss_max = max(loss_values)
        else:
            loss_mean = loss_std = loss_min = loss_max = ""

        momentum_cosines = [
            row["momentum_update_cosine"] for row in expert_round_rows
            if row["momentum_update_cosine"] != ""
        ]
        conflict_rates = [
            row["pairwise_conflict_rate"] for row in expert_round_rows
            if row["pairwise_conflict_rate"] != ""
        ]
        round_row = {
            "round": int(round_index),
            "participating_clients": count,
            "learning_rate": float(current_lr),
            "mean_local_loss": loss_mean,
            "std_local_loss": loss_std,
            "min_local_loss": loss_min,
            "max_local_loss": loss_max,
            "test_accuracy": "" if test_accuracy is None else float(test_accuracy),
            "expert_innovation_norm": expert_delta_norm,
            "shared_innovation_norm": shared_delta_norm,
            "expert_to_shared_innovation_ratio": (
                expert_delta_norm / (shared_delta_norm + self.EPS)
            ),
            "expert_server_step_norm": expert_server_step_norm,
            "shared_server_step_norm": shared_server_step_norm,
            "expert_to_shared_server_step_ratio": (
                expert_server_step_norm / (shared_server_step_norm + self.EPS)
            ),
            "mean_expert_momentum_cosine": (
                sum(momentum_cosines) / len(momentum_cosines)
                if momentum_cosines else ""
            ),
            "mean_expert_pairwise_conflict_rate": (
                sum(conflict_rates) / len(conflict_rates)
                if conflict_rates else ""
            ),
            "round_seconds": float(round_seconds),
        }

        self._write_rows("client_expert.csv", self.CLIENT_EXPERT_FIELDS, client_expert_rows)
        self._write_rows("expert_round.csv", self.EXPERT_ROUND_FIELDS, expert_round_rows)
        self._write_rows("client_layer.csv", self.CLIENT_LAYER_FIELDS, client_layer_rows)
        self._write_rows("client_round.csv", self.CLIENT_ROUND_FIELDS, client_round_rows)
        self._write_rows("round_summary.csv", self.ROUND_FIELDS, [round_row])

        if should_record:
            logger.info(
                "[ExpertDiagnostics round=%d] clients=%d expert_delta=%.4e "
                "shared_delta=%.4e mean_momentum_cosine=%s mean_client_conflict=%s",
                round_index, count, expert_delta_norm, shared_delta_norm,
                round_row["mean_expert_momentum_cosine"],
                round_row["mean_expert_pairwise_conflict_rate"],
            )
            logger.info(
                "[ExpertDiagnostics] output_dir=%s | client_expert=%d rows, "
                "expert_round=%d rows, client_layer=%d rows",
                self.output_dir, len(client_expert_rows), len(expert_round_rows),
                len(client_layer_rows),
            )

    def close(self):
        for file_handle in self._files.values():
            file_handle.flush()
            file_handle.close()
        self._files.clear()
        self._writers.clear()
