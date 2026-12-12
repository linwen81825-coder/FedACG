"""Diagnostics for expert routing exposure and historical-momentum effectiveness.

This module is observational only. It does not modify aggregation, momentum,
lookahead, client optimization, or model parameters.
"""
import csv
import logging
import math
from pathlib import Path

import torch

from models.expert_parameters import switch_expert_parameter_groups

logger = logging.getLogger(__name__)


class ExpertActivityDiagnostics:
    """Write one CSV row per expert and global round.

    Token counts are accumulated over successful local optimizer steps, local
    epochs, and all participating clients. Momentum statistics use the
    pre-aggregation server momentum m^t and the current aggregated update
    Delta^t, so they measure the historical signal that was available for the
    current round rather than the already-updated momentum m^{t+1}.
    """

    EPS = 1e-12
    FIELDNAMES = (
        "round",
        "moe_layer",
        "expert_id",
        "expert_name",
        "token_count",
        "layer_token_total",
        "token_exposure_ratio",
        "active_clients",
        "participating_clients",
        "active_client_fraction",
        "consecutive_inactive_rounds",
        "momentum_beta",
        "momentum_norm",
        "update_norm",
        "momentum_update_cosine",
        "momentum_projection_ratio",
        "momentum_update_norm_ratio",
    )

    def __init__(self, model, output_path, interval=50, total_rounds=None):
        self.expert_groups = switch_expert_parameter_groups(model)
        if not self.expert_groups:
            raise ValueError("Expert activity diagnostics require Switch Transformer experts")
        self.output_path = Path(output_path)
        self.interval = int(interval)
        self.total_rounds = int(total_rounds) if total_rounds is not None else None
        if self.interval <= 0:
            raise ValueError("diagnostic interval must be positive")
        self.inactive_rounds = {name: 0 for name in self.expert_groups}
        # Open lazily: Trainer.local_update may be spawned in multiprocessing
        # mode, and a live file handle must not be part of the pickled Trainer.
        self._file = None
        self._writer = None

    @staticmethod
    def _flatten(state_dict, parameter_keys):
        return torch.cat([
            state_dict[key].detach().reshape(-1).to(device="cpu", dtype=torch.float32)
            for key in sorted(parameter_keys)
        ])

    @torch.no_grad()
    def snapshot_momentum(self, server):
        """Snapshot m^t before aggregation updates the server momentum buffer."""
        if not hasattr(server, "global_momentum"):
            raise ValueError("FedACG global momentum is unavailable")
        return {
            name: self._flatten(server.global_momentum, keys)
            for name, keys in self.expert_groups.items()
        }

    def _ensure_writer(self):
        if self._writer is None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.output_path.open("w", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDNAMES)
            self._writer.writeheader()

    @torch.no_grad()
    def record_round(
        self,
        round_index,
        client_token_counts,
        participating_clients,
        momentum_before,
        server,
    ):
        if len(client_token_counts) != participating_clients:
            raise ValueError(
                "Expected one expert token-count dictionary per participating client"
            )
        if momentum_before is None:
            raise ValueError("Pre-aggregation momentum snapshot is required")

        token_counts = {}
        active_clients = {}
        layer_totals = {}
        for name in self.expert_groups:
            per_client = [
                int(client_counts.get(name, 0) or 0)
                for client_counts in client_token_counts
            ]
            if any(value < 0 for value in per_client):
                raise ValueError("Expert token counts must be nonnegative")
            token_counts[name] = sum(per_client)
            active_clients[name] = sum(value > 0 for value in per_client)
            layer = name.rsplit(".experts.", 1)[0]
            layer_totals[layer] = layer_totals.get(layer, 0) + token_counts[name]

        rows = []
        for name, keys in self.expert_groups.items():
            layer, expert_id = name.rsplit(".experts.", 1)
            total_tokens = token_counts[name]
            layer_token_total = layer_totals[layer]
            active_count = active_clients[name]
            if total_tokens == 0:
                self.inactive_rounds[name] += 1
            else:
                self.inactive_rounds[name] = 0

            old_momentum = momentum_before[name]
            current_update = self._flatten(server.global_delta, keys)
            momentum_norm = float(torch.linalg.vector_norm(old_momentum).item())
            update_norm = float(torch.linalg.vector_norm(current_update).item())
            beta = float(server._momentum_coefficient(sorted(keys)[0]))

            cosine = None
            if (
                math.isfinite(momentum_norm)
                and math.isfinite(update_norm)
                and momentum_norm > self.EPS
                and update_norm > self.EPS
            ):
                cosine_value = float(
                    torch.dot(old_momentum, current_update).item()
                    / (momentum_norm * update_norm)
                )
                if math.isfinite(cosine_value):
                    cosine = max(-1.0, min(1.0, cosine_value))

            # Keep the epsilon-stabilized ratio defined even when Delta^t=0:
            # this is precisely when a nonzero historical lookahead can dominate.
            ratio = None
            if math.isfinite(momentum_norm) and math.isfinite(update_norm):
                ratio = beta * momentum_norm / (update_norm + self.EPS)

            projection_ratio = None
            if math.isfinite(update_norm):
                projection_ratio = (
                    beta * float(torch.dot(old_momentum, current_update).item())
                    / (update_norm * update_norm + self.EPS)
                )
                if not math.isfinite(projection_ratio):
                    projection_ratio = None

            row = {
                "round": int(round_index),
                "moe_layer": layer,
                "expert_id": expert_id,
                "expert_name": name,
                "token_count": total_tokens,
                "layer_token_total": layer_token_total,
                "token_exposure_ratio": (
                    total_tokens / layer_token_total if layer_token_total else 0.0
                ),
                "active_clients": active_count,
                "participating_clients": int(participating_clients),
                "active_client_fraction": (
                    active_count / participating_clients if participating_clients else 0.0
                ),
                "consecutive_inactive_rounds": self.inactive_rounds[name],
                "momentum_beta": beta,
                "momentum_norm": momentum_norm,
                "update_norm": update_norm,
                "momentum_update_cosine": cosine,
                "momentum_projection_ratio": projection_ratio,
                "momentum_update_norm_ratio": ratio,
            }
            rows.append(row)

        self._ensure_writer()
        self._writer.writerows(rows)
        self._file.flush()

        if (
            round_index % self.interval == 0
            or (self.total_rounds is not None and round_index == self.total_rounds)
        ):
            self._log_round(round_index, rows)

    @staticmethod
    def _format_optional(value):
        return "NA" if value is None else f"{value:.3f}"

    def _log_round(self, round_index, rows):
        by_layer = {}
        for row in rows:
            by_layer.setdefault(row["moe_layer"], []).append(row)

        for layer in sorted(by_layer):
            layer_rows = sorted(by_layer[layer], key=lambda row: int(row["expert_id"]))
            exposure = ",".join(
                f"{row['token_exposure_ratio']:.3f}" for row in layer_rows
            )
            active = ",".join(str(row["active_clients"]) for row in layer_rows)
            cosine = ",".join(
                self._format_optional(row["momentum_update_cosine"])
                for row in layer_rows
            )
            projection = ",".join(
                self._format_optional(row["momentum_projection_ratio"])
                for row in layer_rows
            )
            ratio = ",".join(
                self._format_optional(row["momentum_update_norm_ratio"])
                for row in layer_rows
            )
            inactive = ",".join(
                str(row["consecutive_inactive_rounds"]) for row in layer_rows
            )
            logger.info(
                "[ExpertActivity round=%d] layer=%s exposure=[%s] "
                "active_clients=[%s] momentum_update_cosine=[%s] "
                "momentum_projection_ratio=[%s] beta_momentum_update_ratio=[%s] "
                "inactive_rounds=[%s]",
                round_index, layer, exposure, active, cosine, projection, ratio, inactive,
            )

        logger.info(
            "[ExpertActivityDiagnostics] CSV=%s (one row per expert per round)",
            self.output_path,
        )

    def close(self):
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
            self._writer = None
