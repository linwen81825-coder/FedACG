import tempfile
import unittest
from copy import deepcopy

import torch
from transformers import SwitchTransformersConfig, SwitchTransformersForConditionalGeneration

from models.switch_base8 import SwitchBase8Vision
from models.expert_parameters import switch_expert_parameter_groups
from clients.expert_activity import ExpertActivity
from clients.expert_semantics import ExpertSemantics


class SwitchVisionTest(unittest.TestCase):
    def test_scratch(self):
        # A meta-device construction checks the full architecture without allocating 1 GB.
        from unittest.mock import patch
        with torch.device("meta"), patch(
            "transformers.SwitchTransformersEncoderModel.from_pretrained",
            side_effect=AssertionError("unexpected checkpoint load"),
        ):
            model = SwitchBase8Vision(None, 10)
            original = SwitchBase8Vision(None, 10, scratch_width=768)
        self.assertEqual(sum(p.numel() for p in original.parameters()), 283266442)
        cfg = model.encoder.config
        self.assertEqual((cfg.d_model, cfg.d_ff, cfg.num_heads, cfg.d_kv), (384, 1536, 6, 64))
        self.assertEqual(len(model.routers), 6)
        self.assertTrue(all(m.top_k == 2 and len(m.experts) == 8 for m in model.routers))
        self.assertEqual(model.depth, 12)
        self.assertEqual(len(switch_expert_parameter_groups(model)), 48)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 70854346)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_plan_b_classification(self):
        torch.manual_seed(42)
        model = SwitchBase8Vision(None, 10)
        labels = torch.tensor([1, 7])
        observer = ExpertSemantics(model)
        observer.begin_batch(labels)
        result = model(torch.randn(2, 3, 32, 32))
        observer.finish_step()
        mass = observer.close()
        self.assertTrue(set(mass) <= set(switch_expert_parameter_groups(model)))
        self.assertAlmostEqual(sum(map(sum, mass.values())), 2 * 64 * 6, places=2)
        self.assertEqual(result["feature"].shape, (2, 384))
        self.assertEqual(result["logit"].shape, (2, 10))
        self.assertTrue(torch.isfinite(result["aux_loss"]))
        torch.nn.functional.cross_entropy(result["logit"], labels).backward()
        for layer in model.routers:
            self.assertGreater(layer.router.weight.grad.norm().item(), 0)
            self.assertTrue(any(e.wi.weight.grad is not None and e.wi.weight.grad.norm() > 0
                                for e in layer.experts))

    def test_top2(self):
        torch.manual_seed(7)
        cfg = SwitchTransformersConfig(
            vocab_size=64, d_model=16, d_ff=32, d_kv=4, num_heads=4,
            num_layers=4, num_decoder_layers=4, num_sparse_encoder_layers=2,
            num_sparse_decoder_layers=2, num_experts=8, dropout_rate=0.0,
        )
        source = SwitchTransformersForConditionalGeneration(cfg)
        with tempfile.TemporaryDirectory() as folder:
            source.save_pretrained(folder)
            model = SwitchBase8Vision(None, 10, checkpoint=folder, pretrained=True)
        groups = switch_expert_parameter_groups(model)
        self.assertEqual(len(groups), 16)
        self.assertTrue(all(k in model.state_dict() for keys in groups.values() for k in keys))
        self.assertFalse(any('embed_tokens' in k or 'decoder' in k for k in model.state_dict()))
        original = source.encoder.block[1].layer[-1].mlp
        layer = model.routers[0]
        torch.testing.assert_close(layer.router.weight, original.router.classifier.weight)
        for i in range(8):
            torch.testing.assert_close(layer.experts[i].wi.weight, original.experts[f'expert_{i}'].wi.weight)

        # Force two known experts on a single token and verify the exact mixture.
        x = torch.ones(1, 1, 16)
        with torch.no_grad():
            layer.router.weight.zero_()
            layer.router.weight[:2, 0] = torch.tensor([2., 1.])
        y = layer(x)
        a, b = torch.tensor([2., 1.]).softmax(0)
        torch.testing.assert_close(y, a * layer.experts[0](x) + b * layer.experts[1](x))
        y.sum().backward()
        self.assertEqual([i for i, e in enumerate(layer.experts) if e.wi.weight.grad is not None], [0, 1])
        self.assertGreater(layer.router.weight.grad.abs().sum().item(), 0)
        model.zero_grad()
        activity, semantics = ExpertActivity(model), ExpertSemantics(model)
        labels = torch.tensor([1, 3])
        semantics.begin_batch(labels)
        out = model(torch.randn(2, 3, 32, 32))
        self.assertEqual(out["logit"].shape, (2, 10))
        loss = torch.nn.functional.cross_entropy(out["logit"], labels) + 0.01 * out["aux_loss"]
        loss.backward()
        self.assertTrue(torch.isfinite(model.patch_embed.proj.weight.grad).all())
        activity.finish_step()
        semantics.finish_step()
        mass = semantics.close()
        self.assertEqual(activity.close(), set(mass))
        self.assertAlmostEqual(sum(map(sum, mass.values())), 2 * 64 * 2, places=3)
        self.assertEqual(deepcopy(model).eval()(torch.randn(1, 3, 64, 64))["logit"].shape, (1, 10))


if __name__ == "__main__":
    unittest.main()
