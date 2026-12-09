"""Small CPU checks; run with python -m unittest discover -s tests."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, TensorDataset

from models.expert_ablation import (
    average_experts, configure_freezing, evaluate_checkpoint,
    moe_layers, preserve_frozen_state, zero_expert_output,
)
from models.expert_parameters import switch_expert_parameter_keys
from models.switch_transformer import SwitchTransformer


class ExpertAblationTests(unittest.TestCase):
    def make_model(self):
        torch.manual_seed(0)
        return SwitchTransformer(None, num_classes=3, embed_dim=8, depth=2,
                                 num_heads=2, expert_hidden_dim=16,
                                 num_experts=4, top_k=2, base_grid_size=2)

    def test_freeze_both_groups(self):
        for mode in ('freeze_experts', 'freeze_shared'):
            model = self.make_model()
            experts = switch_expert_parameter_keys(model)
            before = {k: p.detach().clone() for k, p in model.named_parameters()}
            frozen = configure_freezing(model, mode)
            expected = experts if mode == 'freeze_experts' else set(before) - experts
            self.assertEqual(frozen, expected)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.01)
            logits = model(torch.randn(2, 3, 8, 8))['logit']
            torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
            optimizer.step()
            changed = {k for k, p in model.named_parameters() if not torch.equal(before[k], p)}
            self.assertTrue(changed)
            self.assertFalse(changed.intersection(frozen))
            updated = {k: p + 1 for k, p in before.items()}
            server = SimpleNamespace(global_momentum={k: torch.ones_like(p) for k,p in before.items()},
                                     global_delta={k: torch.ones_like(p) for k,p in before.items()})
            preserve_frozen_state(updated, before, server, frozen)
            for k in frozen:
                self.assertTrue(torch.equal(updated[k], before[k]))
                self.assertEqual(server.global_momentum[k].count_nonzero().item(), 0)
                self.assertEqual(server.global_delta[k].count_nonzero().item(), 0)

    def test_mean_experts_and_zero_output(self):
        model = self.make_model().eval()
        layer = moe_layers(model)[0]
        tokens = torch.randn(2, 4, 8)
        router = {k: v.clone() for k, v in layer.router.state_dict().items()}
        expected = {k: torch.stack([e.state_dict()[k] for e in layer.experts]).mean(0)
                    for k in layer.experts[0].state_dict()}
        average_experts(model)
        for expert in layer.experts:
            for k, v in expert.state_dict().items():
                self.assertTrue(torch.equal(v, expected[k]))
        for k, v in layer.router.state_dict().items():
            self.assertTrue(torch.equal(v, router[k]))
        with torch.no_grad():
            combined, aux = layer(tokens)
            self.assertTrue(torch.allclose(combined, layer.experts[0](tokens), atol=1e-6))
            hook = layer.register_forward_hook(zero_expert_output)
            try:
                zero, aux_after = layer(tokens)
                self.assertEqual(zero.count_nonzero().item(), 0)
                self.assertTrue(torch.equal(aux, aux_after))
            finally:
                hook.remove()
            self.assertTrue(torch.equal(layer(tokens)[0], combined))

    def test_checkpoint_evaluation_does_not_mutate_weights(self):
        model = self.make_model()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        loader = DataLoader(TensorDataset(torch.randn(4, 3, 8, 8),
                                          torch.tensor([0, 1, 2, 0])), batch_size=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt'
            torch.save({'epoch': 999, 'model_state_dict': before}, path)
            results = evaluate_checkpoint(model, path, loader, torch.device('cpu'))
        self.assertEqual(set(results), {'normal', 'zero_expert_output', 'mean_experts'})
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))


if __name__ == '__main__':
    unittest.main()
