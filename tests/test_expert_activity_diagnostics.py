"""Tests for observational expert/router diagnostics."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch
from omegaconf import OmegaConf

from clients.expert_activity import ExpertActivity
from models.expert_parameters import switch_expert_parameter_groups
from models.switch_transformer import SwitchTransformer, TopKMoE
from servers.base import ServerM
from servers.expert_activity_diagnostics import ExpertActivityDiagnostics


class TinyDataset:
    classes = ["zero", "one"]

    def __init__(self):
        self.targets = [0, 0, 1, 1]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return torch.zeros(3, 8, 8), self.targets[index]


class ExpertActivityDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.model = SwitchTransformer(
            None,
            num_classes=2,
            patch_size=4,
            embed_dim=8,
            depth=1,
            num_heads=2,
            num_experts=4,
            top_k=2,
            expert_hidden_dim=16,
        )
        self.groups = switch_expert_parameter_groups(self.model)
        config = OmegaConf.create({
            "server": {
                "FedACG": True,
                "momentum": 0.85,
                "expert_momentum_mode": "fixed",
                "expert_aggregation": "equal",
                "expert_fixed_momentum": None,
            },
            "trainer": {"global_rounds": 2},
        })
        self.server = ServerM(config)
        self.server.set_momentum(self.model)

    def test_activity_records_dispatch_router_and_active_step_gradients(self):
        for module in self.model.modules():
            if isinstance(module, TopKMoE):
                with torch.no_grad():
                    module.router.weight.zero_()
                    module.router.bias.copy_(
                        torch.tensor([4.0, 3.0, -3.0, -4.0])
                    )

        activity = ExpertActivity(self.model, diagnostics=True)
        activity.begin_batch()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        optimizer.zero_grad()
        output = self.model(torch.randn(2, 3, 8, 8))
        loss = output["logit"].sum() + output["aux_loss"]
        loss.backward()
        activity.record_gradients(self.model)
        optimizer.step()
        activity.finish_step()
        active = activity.close()
        summary = activity.summary()

        expected = {
            name for name in self.groups
            if name.endswith((".0", ".1"))
        }
        self.assertEqual(active, expected)
        self.assertEqual(summary["successful_optimizer_steps"], 1)

        layer_name = next(iter(summary["layers"]))
        layer = summary["layers"][layer_name]
        self.assertEqual(layer["token_positions"], 10)
        self.assertEqual(layer["dispatch_counts"], [10, 10, 0, 0])
        self.assertAlmostEqual(layer["router_load_cv"], 1.0, places=6)
        self.assertGreater(layer["normalized_router_entropy"], 0.0)

        for name in expected:
            expert = summary["experts"][name]
            self.assertEqual(expert["token_count"], 10)
            self.assertEqual(expert["router_dispatch_count"], 10)
            self.assertEqual(expert["cls_dispatch_count"], 2)
            self.assertEqual(expert["patch_dispatch_count"], 8)
            self.assertEqual(expert["active_optimizer_steps"], 1)
            self.assertGreater(expert["gate_mass"], 0.0)
            self.assertIsNotNone(expert["ffn_grad_norm_mean"])

        inactive = next(name for name in self.groups if name.endswith(".2"))
        self.assertEqual(summary["experts"][inactive]["token_count"], 0)
        self.assertEqual(
            summary["experts"][inactive]["active_optimizer_steps"], 0
        )

    def _client_stats(self, expert_names, client_index):
        result = {}
        token_by_suffix = {
            ".0": (10, 2),
            ".1": (5, 0),
            ".2": (0, 0),
            ".3": (0, 0),
        }
        for name in expert_names:
            suffix = "." + name.rsplit(".", 1)[1]
            token_count = token_by_suffix[suffix][client_index]
            result[name] = {
                "token_count": token_count,
                "cls_dispatch_count": 2 if token_count else 0,
                "patch_dispatch_count": max(token_count - 2, 0),
                "router_dispatch_count": token_count,
                "gate_mass": token_count * 0.5,
                "mean_selected_gate": 0.5 if token_count else None,
                "router_probability_mass": token_count * 0.2,
                "mean_router_probability": 0.2,
                "active_optimizer_steps": 2 if token_count else 0,
                "ffn_grad_norm_mean": 0.4 if token_count else None,
                "ffn_grad_observations": 2 if token_count else 0,
                "head_grad_norm_mean": None,
                "head_grad_observations": 0,
                "total_grad_norm_mean": 0.4 if token_count else None,
                "total_grad_observations": 2 if token_count else 0,
            }
        return result

    def test_round_diagnostics_distinguish_innovation_and_server_step(self):
        expert_names = sorted(self.groups)
        expert0 = next(name for name in expert_names if name.endswith(".0"))
        expert1 = next(name for name in expert_names if name.endswith(".1"))
        expert2 = next(name for name in expert_names if name.endswith(".2"))
        layer_name = expert0.rsplit(".experts.", 1)[0]

        for value in self.server.global_momentum.values():
            value.fill_(2.0)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "diagnostics"
            diagnostics = ExpertActivityDiagnostics(
                model=self.model,
                output_dir=output_dir,
                log_interval=1,
                detail_interval=1,
                total_rounds=2,
                config=OmegaConf.create({
                    "dataset": {"name": "CIFAR10"},
                    "split": {"mode": "dirichlet", "alpha": 0.1},
                    "trainer": {
                        "num_clients": 100,
                        "participation_rate": 0.05,
                        "global_rounds": 2,
                    },
                    "server": {"momentum": 0.85},
                    "model": {"num_experts": 4, "top_k": 2},
                }),
                train_dataset=TinyDataset(),
                client_split_ids={0: [0, 1], 1: [2, 3]},
            )
            momentum_before = diagnostics.snapshot_momentum(self.server)

            state = self.model.state_dict()
            previous_state = {
                key: value.detach().clone() for key, value in state.items()
            }
            local_deltas = {
                key: [torch.zeros_like(value), torch.zeros_like(value)]
                for key, value in state.items()
            }
            for key in self.groups[expert0]:
                local_deltas[key][0].fill_(1.0)
                local_deltas[key][1].fill_(-0.5)
            for key in self.groups[expert1]:
                local_deltas[key][0].fill_(-1.0)
                local_deltas[key][1].fill_(-0.5)

            for key in self.server.global_delta:
                self.server.global_delta[key].zero_()
                if key in self.groups[expert0]:
                    self.server.global_delta[key].fill_(0.25)
                elif key in self.groups[expert1]:
                    self.server.global_delta[key].fill_(-0.75)

            for key in self.server.global_momentum:
                beta = self.server._momentum_coefficient(key)
                self.server.global_momentum[key].mul_(beta)
                self.server.global_momentum[key].add_(
                    self.server.global_delta[key]
                )

            updated_state = {
                key: value.detach().clone()
                for key, value in previous_state.items()
            }
            for name, keys in self.groups.items():
                for key in keys:
                    updated_state[key] = (
                        previous_state[key] + self.server.global_momentum[key]
                    )

            client_expert_stats = [
                self._client_stats(expert_names, 0),
                self._client_stats(expert_names, 1),
            ]
            client_layer_stats = [
                {
                    layer_name: {
                        "token_positions": 5,
                        "router_entropy": 0.8,
                        "normalized_router_entropy": 0.8 / 1.38629436112,
                        "router_load_cv": 0.5,
                        "router_importance_cv": 0.4,
                        "router_grad_norm_mean": 0.1,
                        "dispatch_counts": [10, 5, 0, 0],
                        "router_probability_mass": [1.0, 1.0, 1.0, 1.0],
                    }
                },
                {
                    layer_name: {
                        "token_positions": 5,
                        "router_entropy": 0.7,
                        "normalized_router_entropy": 0.7 / 1.38629436112,
                        "router_load_cv": 0.6,
                        "router_importance_cv": 0.3,
                        "router_grad_norm_mean": 0.2,
                        "dispatch_counts": [2, 0, 0, 0],
                        "router_probability_mass": [1.0, 1.0, 1.0, 1.0],
                    }
                },
            ]
            diagnostics.record_round(
                round_index=1,
                client_ids=[0, 1],
                client_expert_stats=client_expert_stats,
                client_layer_stats=client_layer_stats,
                local_deltas=local_deltas,
                client_loss_by_id={
                    0: {"loss/CIFAR10": 1.2},
                    1: {"loss/CIFAR10": 0.8},
                },
                momentum_before=momentum_before,
                server=self.server,
                previous_model_state=previous_state,
                updated_model_state=updated_state,
                current_lr=0.01,
                round_seconds=2.5,
                test_accuracy=50.0,
            )
            diagnostics.close()

            with (output_dir / "expert_round.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                rows = {
                    row["expert_name"]: row for row in csv.DictReader(handle)
                }
            with (output_dir / "round_summary.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                round_rows = list(csv.DictReader(handle))
            with (output_dir / "client_expert.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                client_rows = list(csv.DictReader(handle))
            with (output_dir / "client_data_profile.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                profile_rows = list(csv.DictReader(handle))
            with (output_dir / "run_config.json").open(
                "r", encoding="utf-8"
            ) as handle:
                metadata = json.load(handle)

        row0 = rows[expert0]
        self.assertEqual(int(row0["token_count"]), 12)
        self.assertEqual(int(row0["active_clients"]), 2)
        self.assertAlmostEqual(
            float(row0["token_exposure_ratio"]), 12 / 17, places=6
        )
        self.assertEqual(int(row0["dispatch_count_match"]), 1)
        self.assertAlmostEqual(
            float(row0["pairwise_conflict_rate"]), 1.0, places=6
        )
        self.assertAlmostEqual(
            float(row0["momentum_update_cosine"]), 1.0, places=6
        )

        row1 = rows[expert1]
        self.assertEqual(int(row1["token_count"]), 5)
        self.assertEqual(int(row1["active_clients"]), 1)
        self.assertAlmostEqual(
            float(row1["momentum_update_cosine"]), -1.0, places=6
        )

        row2 = rows[expert2]
        self.assertEqual(int(row2["token_count"]), 0)
        self.assertEqual(int(row2["consecutive_inactive_rounds"]), 1)
        self.assertEqual(row2["momentum_update_cosine"], "")
        self.assertGreater(
            float(row2["inactive_expert_server_step_norm"]), 0.0
        )

        self.assertEqual(len(round_rows), 1)
        self.assertEqual(round_rows[0]["participating_clients"], "2")
        self.assertGreater(float(round_rows[0]["expert_server_step_norm"]), 0.0)
        self.assertEqual(len(client_rows), len(expert_names) * 2)
        self.assertEqual(len(profile_rows), 2)
        self.assertEqual(metadata["expected_clients_per_round"], 5)
        self.assertEqual(metadata["diagnostic_scope"]["router"], "observational only")


if __name__ == "__main__":
    unittest.main()
