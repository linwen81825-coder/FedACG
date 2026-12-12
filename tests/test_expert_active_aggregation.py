"""Run with python -m unittest discover -s tests -p test_expert_active_aggregation.py."""
import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from models.switch_transformer import SwitchTransformer
from models.expert_parameters import (
    collect_switch_expert_activation_counts,
    reset_switch_expert_activation_counts,
)
from servers.base import ServerM


class ExpertActiveAggregationTest(unittest.TestCase):
    def setUp(self):
        self.model = SwitchTransformer(
            None, embed_dim=8, num_heads=2, depth=1,
            expert_hidden_dim=16, expert_classifier=True,
        )
        config = OmegaConf.create(dict(
            FedACG=True,
            momentum=0.85,
            expert_aggregation='equal',
            expert_momentum_mode='fixed',
            expert_fixed_momentum=None,
            expert_active_client_aggregation=True,
            expert_active_client_log_interval=0,
        ))
        self.server = ServerM(SimpleNamespace(
            server=config,
            trainer=SimpleNamespace(global_rounds=10),
        ))
        self.server.set_momentum(self.model)

    def test_only_active_clients_update_each_expert(self):
        # Give every expert its own nonzero history before constructing lookahead.
        for key in self.server.global_momentum:
            if key in self.server.expert_by_parameter:
                expert_name = self.server.expert_by_parameter[key]
                expert_id = int(expert_name.rsplit('.', 1)[-1])
                self.server.global_momentum[key].fill_(expert_id + 1.0)
            else:
                self.server.global_momentum[key].fill_(2.0)
        sent = self.server.FedACG_lookahead(deepcopy(self.model)).state_dict()
        client_deltas = {}
        client_weights = {}
        shared_values = (1.0, 2.0, 3.0)
        expert_values = {
            'blocks.0.moe.experts.0': (1.0, 3.0, 99.0),
            'blocks.0.moe.experts.1': (99.0, 5.0, 99.0),
            'blocks.0.moe.experts.2': (7.0, 8.0, 9.0),
            'blocks.0.moe.experts.3': (99.0, 99.0, 7.0),
        }
        for key, value in sent.items():
            if key in self.server.expert_by_parameter:
                values = expert_values[self.server.expert_by_parameter[key]]
            else:
                values = shared_values
            client_deltas[key] = [torch.full_like(value, v) for v in values]
            client_weights[key] = [sent[key] + delta for delta in client_deltas[key]]

        activation_counts = []
        for client_index in range(3):
            row = {
                name: {'tokens': 0, 'cls_tokens': 0}
                for name in self.server.expert_parameters_by_expert
            }
            active = {
                'blocks.0.moe.experts.0': client_index in (0, 1),
                'blocks.0.moe.experts.1': client_index == 1,
                'blocks.0.moe.experts.2': False,
                'blocks.0.moe.experts.3': client_index == 2,
            }
            for name, is_active in active.items():
                if is_active:
                    row[name] = {'tokens': 4, 'cls_tokens': 1}
            activation_counts.append(row)

        result = self.server.aggregate(
            client_weights,
            client_deltas,
            [0, 1, 2],
            sent,
            0.01,
            expert_activation_counts=activation_counts,
            pre_lookahead_model_dict=self.model.state_dict(),
        )

        expected_by_expert = {
            'blocks.0.moe.experts.0': 2.0,
            'blocks.0.moe.experts.1': 5.0,
            'blocks.0.moe.experts.2': None,
            'blocks.0.moe.experts.3': 7.0,
        }
        for key in sent:
            if key in self.server.expert_by_parameter:
                expert_name = self.server.expert_by_parameter[key]
                expected = expected_by_expert[expert_name]
                if expected is None:
                    torch.testing.assert_close(result[key], self.model.state_dict()[key])
                    torch.testing.assert_close(
                        self.server.global_momentum[key],
                        torch.full_like(self.server.global_momentum[key], expert_id + 1.0),
                    )
                else:
                    torch.testing.assert_close(result[key], sent[key] + expected)
                    expert_id = int(expert_name.rsplit('.', 1)[-1])
                    expected_momentum = 0.85 * (expert_id + 1.0) + expected
                    torch.testing.assert_close(
                        self.server.global_momentum[key],
                        torch.full_like(self.server.global_momentum[key], expected_momentum),
                    )
            else:
                torch.testing.assert_close(result[key], sent[key] + 2.0)
                torch.testing.assert_close(
                    self.server.global_momentum[key],
                    torch.full_like(self.server.global_momentum[key], 0.85 * 2.0 + 2.0),
                )

    def test_switch_router_exposure_counters(self):
        reset_switch_expert_activation_counts(self.model)
        _ = self.model.blocks[0].moe(torch.randn(2, 5, 8))
        counts = collect_switch_expert_activation_counts(self.model)
        self.assertEqual(
            sum(item['tokens'] for item in counts.values()),
            2 * 5 * self.model.blocks[0].moe.top_k,
        )
        self.assertEqual(
            sum(item['cls_tokens'] for item in counts.values()),
            2 * self.model.blocks[0].moe.top_k,
        )
        reset_switch_expert_activation_counts(self.model)
        cleared = collect_switch_expert_activation_counts(self.model)
        self.assertTrue(all(
            item['tokens'] == 0 and item['cls_tokens'] == 0
            for item in cleared.values()
        ))


if __name__ == '__main__':
    unittest.main()
