"""Offline checks for Switch-Base-8 routing and semantic aggregation."""
import unittest
from unittest.mock import patch

import torch

from clients.expert_activity import ExpertActivity
from clients.expert_semantics import ExpertSemantics
from models.expert_parameters import switch_expert_parameter_groups
from models.switch_base8_text import SwitchBase8Text


class ScratchTextTest(unittest.TestCase):
    def test_widths(self):
        with torch.device("meta"):
            for width in (384, 768):
                model = SwitchBase8Text(None, 2, scratch_width=width)
                self.assertEqual(model.head.in_features, width)
                self.assertEqual(len(switch_expert_parameter_groups(model)), 48)
                self.assertEqual(model.encoder.config.d_ff, 4 * width)
                self.assertEqual(model.encoder.config.num_heads * 64, width)

    def test_scratch_top2(self):
        torch.manual_seed(7)
        with patch("transformers.SwitchTransformersEncoderModel.from_pretrained",
                   side_effect=AssertionError("unexpected pretrained model")):
            model = SwitchBase8Text(None, 4, vocab_size=32, max_length=8)
        self.assertEqual(model.depth, 12)
        cfg = model.encoder.config
        self.assertEqual((cfg.d_model, cfg.d_ff, cfg.num_heads, cfg.d_kv), (384, 1536, 6, 64))
        groups = switch_expert_parameter_groups(model)
        self.assertEqual(len(groups), 48)
        self.assertFalse(model.expert_classifier)
        self.assertEqual(model.head.weight.shape, (4, 384))
        self.assertEqual({k for k in model.state_dict() if "head." in k},
                         {"head.weight", "head.bias"})
        self.assertFalse(set().union(*groups.values()) & {"head.weight", "head.bias"})
        self.assertEqual(len(model.moe_layers), 6)
        self.assertTrue(all(m.top_k == 2 for m in model.moe_layers))
        ids = torch.tensor([[2, 3], [4, 0]], dtype=torch.int32)
        padded = torch.nn.functional.pad(ids, (0, 3))
        model.eval()
        with torch.no_grad():
            short, long = model(ids), model(padded)
            for key in ("logit", "aux_loss", "feature"):
                torch.testing.assert_close(short[key], long[key], atol=1e-5, rtol=1e-4)
            self.assertTrue(torch.isfinite(model(torch.zeros_like(ids))["logit"]).all())

        model.train()
        labels = torch.tensor([0, 3])
        activity = ExpertActivity(model)
        semantics = ExpertSemantics(model)
        semantics.begin_batch(labels)
        counts = [0] * 6

        def count_tokens(i):
            def record(module, inputs, output):
                counts[i] += inputs[0].size(0)
            return record

        handles = [e.register_forward_hook(count_tokens(i))
                   for i, layer in enumerate(model.moe_layers) for e in layer.experts]
        try:
            out = model(padded)
            self.assertEqual(counts, [10] * 6)  # (three words + two CLS) x two
            torch.testing.assert_close(out["logit"], model.head(out["feature"]))
            loss = torch.nn.functional.cross_entropy(out["logit"], labels)
            loss.backward()
            self.assertGreater(model.head.weight.grad.norm().item(), 0)
            self.assertGreater(model.moe_layers[-1].router.weight.grad.norm().item(), 0)
            self.assertTrue(any(e.wo.weight.grad is not None and e.wo.weight.grad.abs().sum() > 0
                                for e in model.moe_layers[-1].experts))
            activity.finish_step()
            semantics.finish_step()
        finally:
            for h in handles:
                h.remove()
            active = activity.close()
            mass = semantics.close()
        self.assertTrue(set(mass) <= active <= set(groups))
        # Last layer counts only the two CLS tokens for the shared classifier.
        self.assertAlmostEqual(sum(map(sum, mass.values())), 5 * 5 + 2, places=4)
        for layer in model.moe_layers:
            self.assertTrue(torch.isfinite(layer.router.weight.grad).all())
            self.assertIsNone(layer.aux)
        self.assertEqual(model.encoder.embed_tokens.weight.grad[0].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
