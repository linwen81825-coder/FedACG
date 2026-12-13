"""Tests for observational client/expert training diagnostics."""
import csv
import json
import pickle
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


def make_model(expert_classifier=True):
    return SwitchTransformer(
        None,
        num_classes=3,
        patch_size=4,
        embed_dim=8,
        depth=1,
        num_heads=2,
        num_experts=4,
        top_k=2,
        expert_hidden_dim=16,
        base_grid_size=2,
        expert_classifier=expert_classifier,
    )


class ExpertActivityCollectorTest(unittest.TestCase):
    def test_diagnostic_callback_failure_does_not_change_forward(self):
        module = TopKMoE(
            embed_dim=8, hidden_dim=16, num_experts=4, top_k=2
        ).eval()
        tokens = torch.randn(2, 5, 8)
        with torch.no_grad():
            expected_output, expected_aux = module(tokens)

            def broken_callback(*_args):
                raise RuntimeError("intentional diagnostic failure")

            module._diagnostic_callback = broken_callback
            actual_output, actual_aux = module(tokens)

        self.assertIsNone(module._diagnostic_callback)
        self.assertTrue(torch.allclose(actual_output, expected_output))
        self.assertTrue(torch.allclose(actual_aux, expected_aux))

    def test_collects_token_gate_cls_patch_and_gradient_statistics(self):
        model = make_model(expert_classifier=True)
        for module in model.modules():
            if isinstance(module, TopKMoE):
                with torch.no_grad():
                    module.router.weight.zero_()
                    module.router.bias.copy_(torch.tensor([4.0, 3.0, -3.0, -4.0]))

        activity = ExpertActivity(model)
        activity.begin_batch()
        output = model(torch.randn(2, 3, 8, 8))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        optimizer.zero_grad()
        (output["logit"].sum() + output["aux_loss"]).backward()
        activity.record_gradients()
        optimizer.step()
        activity.finish_step()
        active = activity.close()

        groups = switch_expert_parameter_groups(model)
        expected = {name for name in groups if name.endswith(("experts.0", "experts.1"))}
        self.assertEqual(active, expected)

        for name in expected:
            stats = activity.expert_stats[name]
            # Two images, five tokens per image (one CLS + four patches), Top-2.
            self.assertEqual(stats["token_count"], 10)
            self.assertEqual(stats["cls_token_count"], 2)
            self.assertEqual(stats["patch_token_count"], 8)
            self.assertAlmostEqual(
                stats["gate_mass"] + activity.expert_stats[
                    name.rsplit(".experts.", 1)[0] + ".experts." +
                    ("1" if name.endswith("experts.0") else "0")
                ]["gate_mass"],
                10.0,
                places=4,
            )
            self.assertGreater(stats["grad_norm_mean"], 0.0)
            self.assertGreater(stats["ffn_grad_norm_mean"], 0.0)
            self.assertGreater(stats["head_grad_norm_mean"], 0.0)

        for name in groups:
            if name not in expected:
                stats = activity.expert_stats[name]
                self.assertEqual(stats["token_count"], 0)
                self.assertEqual(stats["grad_norm_mean"], 0.0)

        layer_stats = next(iter(activity.layer_stats.values()))
        self.assertGreater(layer_stats["router_entropy"], 0.0)
        self.assertGreaterEqual(layer_stats["router_load_cv"], 0.0)
        self.assertGreater(layer_stats["router_grad_norm_mean"], 0.0)


class ExpertTrainingDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.model = make_model(expert_classifier=True)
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

    def test_writes_client_expert_round_and_layer_diagnostics(self):
        names = sorted(self.groups)
        expert0, expert1 = names[:2]
        local_deltas = {
            key: [torch.zeros_like(value), torch.zeros_like(value)]
            for key, value in self.server.global_delta.items()
        }

        for key in self.groups[expert0]:
            local_deltas[key][0].fill_(0.1)
            local_deltas[key][1].fill_(0.1)
        for key in self.groups[expert1]:
            local_deltas[key][0].fill_(0.1)
            local_deltas[key][1].fill_(-0.1)

        for key, values in local_deltas.items():
            self.server.global_delta[key].copy_((values[0] + values[1]) / 2.0)
            self.server.global_momentum[key].fill_(1.0)

        with tempfile.TemporaryDirectory() as temp_dir:
            diagnostics = ExpertActivityDiagnostics(
                self.model, Path(temp_dir), interval=1, total_rounds=1
            )
            momentum_before = diagnostics.snapshot_momentum(self.server)
            client_expert_stats = []
            for client_index in range(2):
                stats = {}
                for expert_name in self.groups:
                    count = 10 if expert_name == expert0 else (
                        5 if expert_name == expert1 else 0
                    )
                    stats[expert_name] = {
                        "token_count": count,
                        "cls_token_count": count // 5,
                        "patch_token_count": count - count // 5,
                        "gate_mass": float(count) * 0.5,
                        "cls_gate_mass": float(count // 5) * 0.5,
                        "patch_gate_mass": float(count - count // 5) * 0.5,
                        "mean_selected_gate": 0.5 if count else 0.0,
                        "mean_router_probability": 0.25,
                        "grad_norm_mean": 0.3,
                        "ffn_grad_norm_mean": 0.2,
                        "head_grad_norm_mean": 0.1,
                    }
                client_expert_stats.append(stats)

            layer_name = next(iter(diagnostics.router_groups))
            client_layer_stats = [
                {
                    layer_name: {
                        "token_positions": 50,
                        "router_entropy": 1.2,
                        "router_load_cv": 0.1,
                        "router_importance_cv": 0.2,
                        "router_grad_norm_mean": 0.4,
                    }
                }
                for _ in range(2)
            ]
            previous_model_state = {
                key: torch.zeros_like(value)
                for key, value in self.model.state_dict().items()
            }
            # FedACG's actual global displacement is the pre-round lookahead
            # correction plus the mean client innovation.
            updated_model_state = {
                key: (
                    previous_model_state[key]
                    + 0.85 * self.server.global_momentum[key]
                    + self.server.global_delta[key]
                )
                for key in self.server.global_delta
            }
            diagnostics.record_round(
                round_index=1,
                client_ids=[7, 3],
                client_expert_stats=client_expert_stats,
                client_layer_stats=client_layer_stats,
                local_deltas=local_deltas,
                local_loss_dicts={"loss/cifar10": [1.0, 2.0]},
                momentum_before=momentum_before,
                server=self.server,
                current_lr=0.01,
                round_seconds=12.5,
                previous_model_state=previous_model_state,
                updated_model_state=updated_model_state,
                test_accuracy=55.5,
            )
            diagnostics.close()

            def read_rows(filename):
                with (Path(temp_dir) / filename).open(
                    newline="", encoding="utf-8"
                ) as handle:
                    return list(csv.DictReader(handle))

            client_rows = read_rows("client_expert.csv")
            expert_rows = read_rows("expert_round.csv")
            layer_rows = read_rows("client_layer.csv")
            client_round_rows = read_rows("client_round.csv")
            round_rows = read_rows("round_summary.csv")

        self.assertEqual(len(client_rows), 2 * len(self.groups))
        self.assertEqual(len(expert_rows), len(self.groups))
        self.assertEqual(
            len(ExpertActivityDiagnostics.EXPERT_ROUND_FIELDS),
            len(set(ExpertActivityDiagnostics.EXPERT_ROUND_FIELDS)),
        )
        self.assertEqual(
            set(ExpertActivityDiagnostics.EXPERT_ROUND_FIELDS),
            set(expert_rows[0]),
        )
        self.assertEqual(len(layer_rows), 2)
        self.assertEqual(len(client_round_rows), 2)
        self.assertEqual(len(round_rows), 1)

        expert1_row = next(row for row in expert_rows if row["expert_name"] == expert1)
        self.assertAlmostEqual(float(expert1_row["pairwise_conflict_rate"]), 1.0, places=6)
        self.assertAlmostEqual(float(expert1_row["token_count"]), 10.0, places=6)
        # The two client updates cancel, so a consensus direction and ratios
        # normalized by its norm are undefined rather than artificially huge.
        self.assertEqual(expert1_row["momentum_projection_ratio"], "")
        self.assertEqual(expert1_row["momentum_update_norm_ratio"], "")
        self.assertEqual(expert1_row["momentum_correction_perpendicular_fraction"], "")
        expert0_row = next(row for row in expert_rows if row["expert_name"] == expert0)
        self.assertGreater(float(expert0_row["server_step_norm"]), 0.0)
        self.assertAlmostEqual(
            float(expert0_row["momentum_correction_perpendicular_fraction"]),
            0.0,
            places=6,
        )
        self.assertAlmostEqual(
            float(expert0_row["momentum_correction_parallel_fraction"]),
            1.0,
            places=6,
        )
        self.assertAlmostEqual(
            float(expert0_row["history_consensus_step_cosine"]),
            1.0,
            places=6,
        )
        self.assertAlmostEqual(
            float(expert0_row["history_consensus_step_relative_difference"]),
            0.0,
            places=6,
        )
        self.assertEqual(int(expert0_row["consecutive_inactive_rounds"]), 0)
        inactive_name = next(
            name for name in names if name not in {expert0, expert1}
        )
        inactive_row = next(
            row for row in expert_rows if row["expert_name"] == inactive_name
        )
        self.assertEqual(int(inactive_row["consecutive_inactive_rounds"]), 1)
        self.assertEqual(int(inactive_row["max_consecutive_inactive_rounds"]), 1)
        self.assertEqual(round_rows[0]["test_accuracy"], "55.5")
        self.assertGreater(float(round_rows[0]["expert_server_step_norm"]), 0.0)
        self.assertEqual(round_rows[0]["participating_clients"], "2")

    def test_momentum_direction_decomposition_detects_orthogonal_history(self):
        update = torch.tensor([1.0, 0.0])
        parallel_history = torch.tensor([3.0, 0.0])
        parallel = ExpertActivityDiagnostics._momentum_direction_metrics(
            parallel_history, update, 0.5, update + 0.5 * parallel_history
        )
        self.assertAlmostEqual(
            parallel["momentum_correction_perpendicular_fraction"], 0.0, places=6
        )
        self.assertAlmostEqual(
            parallel["momentum_correction_parallel_fraction"], 1.0, places=6
        )
        self.assertAlmostEqual(
            parallel["history_consensus_step_cosine"], 1.0, places=6
        )
        self.assertAlmostEqual(
            parallel["history_consensus_step_relative_difference"], 0.0, places=6
        )

        zero_update = ExpertActivityDiagnostics._momentum_direction_metrics(
            parallel_history, torch.zeros_like(update), 0.5, parallel_history
        )
        self.assertIsNone(zero_update["momentum_correction_perpendicular_fraction"])
        self.assertIsNone(zero_update["history_consensus_step_cosine"])

        orthogonal_history = torch.tensor([0.0, 4.0])
        orthogonal = ExpertActivityDiagnostics._momentum_direction_metrics(
            orthogonal_history, update, 0.5, update + 0.5 * orthogonal_history
        )
        self.assertAlmostEqual(
            orthogonal["momentum_correction_parallel_fraction"], 0.0, places=6
        )
        self.assertAlmostEqual(
            orthogonal["momentum_correction_perpendicular_fraction"], 1.0, places=6
        )
        self.assertAlmostEqual(
            orthogonal["momentum_correction_perpendicular_norm"], 2.0, places=6
        )
        self.assertAlmostEqual(
            orthogonal["history_consensus_step_cosine"],
            1.0 / (5.0 ** 0.5),
            places=6,
        )

    def test_unsampled_rounds_still_update_inactivity_counters(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            diagnostics = ExpertActivityDiagnostics(
                self.model, Path(temp_dir), interval=50, total_rounds=4
            )
            stats = [{
                name: {"token_count": 0}
                for name in self.groups
            }]
            for round_index in (2, 3):
                diagnostics.record_round(
                    round_index=round_index,
                    client_ids=[4],
                    client_expert_stats=stats,
                    client_layer_stats=[{}],
                    local_deltas={},
                    local_loss_dicts={},
                    momentum_before={},
                    server=None,
                    current_lr=0.01,
                    round_seconds=1.0,
                    previous_model_state={},
                    updated_model_state={},
                )
            self.assertTrue(all(
                count == 2 for count in diagnostics.inactive_rounds.values()
            ))
            self.assertTrue(all(
                count == 2 for count in diagnostics.max_inactive_rounds.values()
            ))
            self.assertEqual(list(Path(temp_dir).iterdir()), [])
            diagnostics.close()

    def test_run_metadata_preserves_five_clients_per_round(self):
        class TinyDataset:
            targets = [0, 0, 1, 1, 2, 2]
            classes = ["zero", "one", "two"]

        with tempfile.TemporaryDirectory() as temp_dir:
            diagnostics = ExpertActivityDiagnostics(
                self.model, Path(temp_dir), interval=10, total_rounds=2
            )
            diagnostics.write_run_metadata(
                config={"trainer": {"participation_rate": 0.05}},
                train_dataset=TinyDataset(),
                client_split_ids={0: [0, 1, 2], 1: [3, 4, 5]},
                num_clients=100,
                participation_rate=0.05,
                subset_classes=[0, 1],
            )
            # Trainer is pickled into spawn workers; diagnostics must retain
            # no live CSV handles after writing the one-time profile.
            self.assertEqual(diagnostics._files, {})
            pickle.dumps(diagnostics)
            diagnostics.close()

            metadata = json.loads(
                (Path(temp_dir) / "run_config.json").read_text(encoding="utf-8")
            )
            with (Path(temp_dir) / "client_data_profile.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                profiles = list(csv.DictReader(handle))

        self.assertEqual(metadata["participation_rate"], 0.05)
        self.assertEqual(metadata["effective_clients_per_round"], 5)
        self.assertEqual(len(profiles), 2)
        self.assertEqual(int(profiles[0]["sample_count"]), 3)
        self.assertAlmostEqual(
            float(profiles[0]["normalized_label_entropy"]),
            0.9182958340544896,
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
