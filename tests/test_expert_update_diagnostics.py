"""Synthetic geometry, routing, and observational-isolation checks."""
import csv
import copy
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from clients.expert_activity import ExpertActivity
from models.expert_parameters import switch_expert_parameter_groups
from models.switch_transformer import SwitchTransformer, TopKMoE
from servers.expert_update_diagnostics import geometry, js_divergence, parameter_subgroups, functional_probe


class ExpertUpdateDiagnosticsTest(unittest.TestCase):
    def test_cancellation_and_history(self):
        deltas = {'w': [torch.tensor([1., 0.]), torch.tensor([-1., 0.]), torch.zeros(2)]}
        before = copy.deepcopy(deltas)
        history = {'w': torch.tensor([2., 0.])}
        row = geometry(['w'], deltas, history, .85, [True, True, False])
        self.assertEqual(row['valid_clients'], 2)
        self.assertEqual(row['valid_pairs'], 1)
        self.assertAlmostEqual(row['pairwise_cos_mean'], -1.)
        self.assertAlmostEqual(row['update_cancellation_ratio'], 1.)
        self.assertAlmostEqual(row['client_history_conflict_ratio'], .5)
        self.assertAlmostEqual(row['lookahead_norm'], 1.7)
        self.assertTrue(all(torch.equal(a, b) for a,b in zip(deltas['w'], before['w'])))

    def test_dilution_and_zero_history(self):
        row = geometry(['w'], {'w': [torch.ones(2), torch.zeros(2)]},
                       {'w': torch.zeros(2)}, .85, [True, False])
        self.assertAlmostEqual(row['update_retention_ratio'], 1.)
        self.assertAlmostEqual(row['active_only_update_norm']/row['uniform_update_norm'], 2.)
        self.assertIsNone(row['pairwise_cos_mean'])
        self.assertIsNone(row['client_history_cos_mean'])

    def test_js(self):
        self.assertEqual(js_divergence([1.,0.], [0.,1.]), 1.)
        self.assertEqual(js_divergence([.5,.5], [.5,.5]), 0.)
        self.assertIsNone(js_divergence(None, [1.,0.]))

    def test_observer_preserves_logits_and_successful_steps(self):
        model = SwitchTransformer(None, embed_dim=8, depth=1, num_heads=2,
                                  num_experts=4, top_k=2, expert_hidden_dim=16,
                                  expert_classifier=True)
        for module in model.modules():
            if isinstance(module, TopKMoE):
                with torch.no_grad():
                    module.router.weight.zero_()
                    module.router.bias.copy_(torch.tensor([4.,3.,-3.,-4.]))
        x = torch.randn(2,3,8,8)
        labels = torch.tensor([0,1])
        rng = torch.random.get_rng_state()
        baseline = model(x)['logit'].detach()
        torch.random.set_rng_state(rng)
        observer = ExpertActivity(model, detailed=True)
        observer.begin_batch(labels)
        measured = model(x)['logit'].detach()
        self.assertTrue(torch.equal(baseline, measured))
        observer.finish_step()
        observer.begin_batch(labels)
        model(x)  # deliberate skipped step
        observer.close()
        for name, keys in switch_expert_parameter_groups(model).items():
            row = observer.details[name]
            expected = 10 if name.endswith(('.0','.1')) else 0
            self.assertEqual(sum(row['class_counts']), expected)
            self.assertEqual(row['cls_count'], 2 if expected else 0)
            self.assertAlmostEqual(sum(row['class_counts']), observer.token_counts.get(name,0))
            self.assertIn('head', parameter_subgroups(name, keys))
        self.assertFalse(any(hasattr(m, '_routing_diagnostic') for m in model.modules()))

    def test_functional_probe_preserves_state_and_rng(self):
        model = SwitchTransformer(None, embed_dim=8, depth=1, num_heads=2,
                                  num_experts=4, top_k=2, expert_hidden_dim=16,
                                  expert_classifier=True)
        state = copy.deepcopy(model.state_dict())
        keys = {k for g in switch_expert_parameter_groups(model).values() for k in g}
        dataset = TensorDataset(torch.randn(4,3,8,8), torch.tensor([0,1,2,3]))
        rng = torch.random.get_rng_state().clone()
        with tempfile.TemporaryDirectory() as d:
            functional_probe(model, state, state, keys, dataset, 'cpu', d, 50, 4, 2, 'validation')
            with (Path(d)/'expert_functional_diagnostics.csv').open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(float(row['expert_acc_gain_pp']), 0.)
            self.assertEqual(float(row['shared_loss_reduction']), 0.)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(all(torch.equal(v, state[k]) for k,v in model.state_dict().items()))


if __name__ == '__main__':
    unittest.main()
