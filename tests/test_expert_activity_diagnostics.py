"""Unit tests for observational expert exposure/momentum diagnostics."""
import csv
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


class ExpertActivityDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.model = SwitchTransformer(
            None,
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
            },
            "trainer": {"global_rounds": 3},
        })
        self.server = ServerM(config)
        self.server.set_momentum(self.model)

    def test_csv_contains_exposure_and_preupdate_momentum_metrics(self):
        names = sorted(self.groups)
        expert0, expert1, expert2 = names[:3]

        for value in self.server.global_momentum.values():
            value.fill_(2.0)
        with tempfile.TemporaryDirectory() as temp_dir:
            diagnostics = ExpertActivityDiagnostics(
                self.model,
                Path(temp_dir) / "expert_activity_diagnostics.csv",
                interval=50,
                total_rounds=3,
            )
            momentum_before = diagnostics.snapshot_momentum(self.server)

            for key in self.server.global_delta:
                self.server.global_delta[key].zero_()
            for key in self.groups[expert0]:
                self.server.global_delta[key].fill_(1.0)
            for key in self.groups[expert1]:
                self.server.global_delta[key].fill_(-1.0)

            diagnostics.record_round(
                round_index=1,
                client_token_counts=[
                    {expert0: 10, expert1: 5},
                    {expert0: 2},
                ],
                participating_clients=2,
                momentum_before=momentum_before,
                server=self.server,
            )
            diagnostics.close()

            with (Path(temp_dir) / "expert_activity_diagnostics.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                rows = {
                    row["expert_name"]: row
                    for row in csv.DictReader(handle)
                }

        row0 = rows[expert0]
        self.assertEqual(int(row0["token_count"]), 12)
        self.assertEqual(int(row0["active_clients"]), 2)
        self.assertAlmostEqual(float(row0["token_exposure_ratio"]), 12 / 17, places=6)
        self.assertAlmostEqual(float(row0["momentum_update_cosine"]), 1.0, places=5)
        self.assertAlmostEqual(float(row0["momentum_projection_ratio"]), 1.7, places=5)
        self.assertAlmostEqual(float(row0["momentum_update_norm_ratio"]), 1.7, places=5)

        row1 = rows[expert1]
        self.assertEqual(int(row1["token_count"]), 5)
        self.assertEqual(int(row1["active_clients"]), 1)
        self.assertAlmostEqual(float(row1["momentum_update_cosine"]), -1.0, places=5)
        self.assertAlmostEqual(float(row1["momentum_projection_ratio"]), -1.7, places=5)

        row2 = rows[expert2]
        self.assertEqual(int(row2["token_count"]), 0)
        self.assertEqual(int(row2["active_clients"]), 0)
        self.assertEqual(int(row2["consecutive_inactive_rounds"]), 1)
        self.assertEqual(row2["momentum_update_cosine"], "")
        self.assertAlmostEqual(float(row2["momentum_projection_ratio"]), 0.0, places=8)
        self.assertGreater(float(row2["momentum_update_norm_ratio"]), 1e10)

    def test_expert_activity_counts_dispatched_tokens(self):
        for module in self.model.modules():
            if isinstance(module, TopKMoE):
                with torch.no_grad():
                    module.router.weight.zero_()
                    module.router.bias.copy_(torch.tensor([4.0, 3.0, -3.0, -4.0]))

        activity = ExpertActivity(self.model)
        activity.begin_batch()
        output = self.model(torch.randn(2, 3, 8, 8))
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        optimizer.zero_grad()
        output["logit"].sum().backward()
        optimizer.step()
        activity.finish_step()
        active = activity.close()

        expected = {name for name in self.groups if name.endswith((".0", ".1"))}
        self.assertEqual(active, expected)
        # 2 images x (1 CLS + 4 patches) tokens, routed to each top-2 expert.
        for name in expected:
            self.assertEqual(activity.token_counts[name], 10)
        for name in self.groups:
            if name not in expected:
                self.assertEqual(activity.token_counts.get(name, 0), 0)


if __name__ == "__main__":
    unittest.main()
