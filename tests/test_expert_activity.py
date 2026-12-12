"""Tests for routed-client cohorts and independent expert history."""
import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from clients.expert_activity import ExpertActivity
from clients.base_client import Client
from models.expert_parameters import switch_expert_parameter_groups
from models.switch_transformer import SwitchTransformer, TopKMoE
from servers.base import ServerM


class ExpertActivityTest(unittest.TestCase):
    def setUp(self):
        self.model = SwitchTransformer(None, embed_dim=8, num_heads=2, depth=2,
                                       expert_hidden_dim=16, expert_classifier=True,
                                       expert_attention_output=True)
        self.groups = switch_expert_parameter_groups(self.model)
        self.e0 = 'blocks.0.moe.experts.0'
        self.e1 = 'blocks.0.moe.experts.1'
        self.e2 = 'blocks.1.moe.experts.0'
        self.router = 'blocks.0.moe.router.bias'

    def server(self, aggregation='active', **options):
        config = dict(FedACG=True, momentum=.85, expert_aggregation=aggregation,
                      expert_momentum_mode='fixed')
        config.update(options)
        server = ServerM(SimpleNamespace(server=OmegaConf.create(config),
                                         trainer=SimpleNamespace(global_rounds=5)))
        server.set_momentum(self.model)
        return server

    def round(self, server, masks, deltas, selected_ids=None):
        previous = deepcopy(self.model.state_dict())
        sent = server.FedACG_lookahead(deepcopy(self.model)).state_dict()
        ds = {key: [torch.full_like(value, d) for d in deltas] for key, value in sent.items()}
        ws = {key: [sent[key] + d for d in ds[key]] for key in sent}
        kwargs = (dict(client_active_experts=masks, previous_model_dict=previous)
                  if server.active_expert_aggregation else {})
        ids = range(len(deltas)) if selected_ids is None else selected_ids
        result = server.aggregate(ws, ds, ids, sent, .01, **kwargs)
        return result, previous, sent

    def test_independent_cohorts_and_reactivation(self):
        server = self.server()
        for value in server.global_momentum.values():
            value.fill_(1)
        # The middle client did not route e0, despite having a nonzero
        # parameter delta (weight decay or prox can cause similar drift).
        # Queue order need not equal the selected ID order.
        result, prev, sent = self.round(
            server, [{self.e0}, {self.e1}, {self.e0}], [2, 100, 4],
            selected_ids=[11, 5, 30])
        for name, expected in ((self.e0, 3.), (self.e1, 100.)):
            for key in self.groups[name]:
                torch.testing.assert_close(result[key], sent[key] + expected)
                torch.testing.assert_close(server.global_momentum[key],
                                           torch.full_like(sent[key], .85 + expected))
        for key in self.groups[self.e2]:
            self.assertTrue(torch.equal(result[key], prev[key]))
            self.assertTrue(torch.equal(server.global_momentum[key], torch.ones_like(sent[key])))
            self.assertTrue(torch.equal(server.global_delta[key], torch.zeros_like(sent[key])))
        torch.testing.assert_close(result[self.router], sent[self.router] + 106 / 3)
        torch.testing.assert_close(server.global_momentum[self.router],
                                   torch.full_like(sent[self.router], .85 + 106 / 3))
        self.model.load_state_dict(result)
        # Reactivation uses the preserved momentum, not a reset/decayed value.
        result, prev, sent = self.round(server, [{self.e2}, set()], [5, 99])
        for key in self.groups[self.e2]:
            torch.testing.assert_close(sent[key], prev[key] + .85)
            torch.testing.assert_close(result[key], prev[key] + .85 + 5)
            torch.testing.assert_close(server.global_momentum[key],
                                       torch.full_like(sent[key], 5.85))

    def test_all_active_matches_fixed_baseline(self):
        active, baseline = self.server(), self.server('equal')
        for key in active.global_momentum:
            active.global_momentum[key].fill_(.25)
            baseline.global_momentum[key].fill_(.25)
        a, _, _ = self.round(active, [set(self.groups)] * 3, [1, 2, -1])
        b, _, _ = self.round(baseline, None, [1, 2, -1])
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)
            self.assertTrue(torch.equal(active.global_momentum[key],
                                        baseline.global_momentum[key]), key)

    def test_metadata_validation(self):
        with self.assertRaises(ValueError):
            self.round(self.server(), None, [1])
        with self.assertRaises(ValueError):
            self.round(self.server(), [{'wrong.layer.experts.0'}], [1])
        with self.assertRaises(ValueError):
            self.server(expert_momentum_mode='ema')

    def test_client_training_reports_dispatch_not_weight_decay(self):
        # A deterministic local training epoch with unused experts. The
        # existing prox/weight decay can change even an unused expert.
        for layer in self.model.modules():
            if isinstance(layer, TopKMoE):
                with torch.no_grad():
                    layer.router.weight.zero_()
                    layer.router.bias.copy_(torch.tensor([4., 3., -3., -4.]))
        dataset = torch.utils.data.TensorDataset(torch.randn(4, 3, 8, 8),
                                                  torch.tensor([0, 1, 0, 1]))
        dataset.class_dict = {0: 2, 1: 2}
        args = OmegaConf.create(dict(
            server=dict(expert_aggregation='active'),
            trainer=dict(local_epochs=1, local_lr_decay=1., global_rounds=2),
            client=dict(ce_loss=dict(weight=1.), prox_loss=dict(weight=.001),
                        switch_aux_loss=dict(weight=.01)),
            dataset=dict(name='toy', num_instances=0),
            batch_size=2, num_workers=0, pin_memory=False, use_amp=False,
            optimizer=dict(momentum=0., wd=.001)))
        client = Client(args, client_index=0, model=deepcopy(self.model))
        initial = deepcopy(self.model.state_dict())
        client.setup(initial, torch.device('cpu'), dataset, .01, 0, None)
        state, _ = client.local_train(0)
        expected = {name for name in self.groups if name.endswith(('.0', '.1'))}
        self.assertEqual(client.active_experts, expected)
        unused = next(iter(self.groups['blocks.0.moe.experts.2']))
        self.assertFalse(torch.equal(state[unused], initial[unused]))
        # Router exposure flags must not persist into a new local round.
        client.setup(initial, torch.device('cpu'), dataset, .01, 1, None)
        for layer in client.model.modules():
            if isinstance(layer, TopKMoE):
                with torch.no_grad():
                    layer.router.bias.copy_(torch.tensor([-4., -3., 3., 4.]))
        client.local_train(1)
        self.assertEqual(client.active_experts,
                         {name for name in self.groups if name.endswith(('.2', '.3'))})

    def test_actual_dispatch_and_reset(self):
        # Route all tokens deterministically to experts 0 and 1.
        for layer in self.model.modules():
            if isinstance(layer, TopKMoE):
                with torch.no_grad():
                    layer.router.weight.zero_()
                    layer.router.bias.copy_(torch.tensor([4., 3., -3., -4.]))
        activity = ExpertActivity(self.model)
        activity.begin_batch()
        self.model(torch.randn(2, 3, 8, 8))
        # Dispatch from an unsuccessful optimizer step must not contribute.
        activity.begin_batch()
        self.assertFalse(activity.active)
        opt = torch.optim.SGD(self.model.parameters(), lr=.01)
        self.model(torch.randn(2, 3, 8, 8))['logit'].sum().backward()
        opt.step()
        activity.finish_step()
        expected = {name for name in self.groups if name.endswith(('.0', '.1'))}
        self.assertEqual(activity.close(), expected)
        # A fresh local round starts with no old dispatch status.
        next_round = ExpertActivity(self.model)
        self.assertEqual(next_round.close(), frozenset())


if __name__ == '__main__':
    unittest.main()
