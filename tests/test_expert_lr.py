"""CPU tests for expert LR groups and diagnostics."""
import unittest

import torch

from clients.expert_lr import (
    expert_optimizer_params, ExpertLRDiagnostics, validate_expert_lr_options,
)
from models.expert_parameters import switch_expert_parameter_keys
from models.switch_transformer import SwitchTransformer


class ExpertLRTests(unittest.TestCase):
    def make_model(self):
        torch.manual_seed(0)
        return SwitchTransformer(None, num_classes=3, embed_dim=8, depth=1,
                                 num_heads=2, expert_hidden_dim=16,
                                 num_experts=4, top_k=2, base_grid_size=2)

    def test_default_path_and_validation(self):
        model = self.make_model()
        params = list(expert_optimizer_params(model, frozenset(), 0.01, 1.0))
        self.assertEqual([id(p) for p in params], [id(p) for p in model.parameters()])
        self.assertEqual(validate_expert_lr_options({}), (1.0, 0))
        for invalid in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                validate_expert_lr_options({'expert_lr_multiplier': invalid})

    def test_group_membership_and_scheduler(self):
        model = self.make_model()
        keys = switch_expert_parameter_keys(model)
        groups = expert_optimizer_params(model, keys, 0.01, 3.0)
        shared_ids = {id(p) for p in groups[0]['params']}
        expert_ids = {id(p) for p in groups[1]['params']}
        self.assertFalse(shared_ids & expert_ids)
        self.assertEqual(expert_ids, {id(p) for n, p in model.named_parameters() if n in keys})
        self.assertEqual(shared_ids, {id(p) for n, p in model.named_parameters() if n not in keys})
        optimizer = torch.optim.SGD(groups, lr=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: 0.995 ** e)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        optimizer.step()
        for n, p in model.named_parameters():
            expected = 0.03 if n in keys else 0.01
            self.assertTrue(torch.allclose(before[n] - p, torch.full_like(p, expected), atol=1e-7))
        scheduler.step()
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'], 0.00995)
        self.assertAlmostEqual(optimizer.param_groups[1]['lr'], 0.02985)

    def test_frozen_experts_and_diagnostics(self):
        model, reference = self.make_model(), self.make_model()
        keys = switch_expert_parameter_keys(model)
        for n, p in model.named_parameters():
            if n in keys:
                p.requires_grad_(False)
        optimizer = torch.optim.SGD(expert_optimizer_params(model, keys, 0.01, 2.0),
                                    lr=0.01, weight_decay=0.001)
        diagnostic = ExpertLRDiagnostics(model, keys, 0.01, 2.0)
        diagnostic.start(model)
        out = model(torch.randn(2, 3, 8, 8))['logit']
        torch.nn.functional.cross_entropy(out, torch.tensor([0, 1])).backward()
        diagnostic.record_gradients(model)
        self.assertEqual(diagnostic.grad_steps, 1)
        self.assertNotIn('expert', diagnostic.grad_sums)
        self.assertEqual(sum(next(iter(diagnostic.loads.values())).tolist()), 20)
        optimizer.step()
        for n, p in model.named_parameters():
            if n in keys:
                self.assertTrue(torch.equal(p, dict(reference.named_parameters())[n]))
        with self.assertLogs('clients.expert_lr', level='INFO') as logs:
            diagnostic.finish(model, reference, 0, 0)
        self.assertIn('relative_update_expert=0', logs.output[0])
        self.assertFalse(diagnostic.hooks)


if __name__ == '__main__':
    unittest.main()
