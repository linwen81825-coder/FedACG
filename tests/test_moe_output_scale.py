"""CPU checks for the configurable MoE residual output scale."""
import unittest

import torch

from models.switch_transformer import SwitchTransformer, SwitchTransformerBlock


class MoEOutputScaleTests(unittest.TestCase):
    def make_block(self, scale=1.0):
        torch.manual_seed(0)
        return SwitchTransformerBlock(embed_dim=8, num_heads=2,
                                      expert_hidden_dim=16,
                                      moe_output_scale=scale).eval()

    def test_scale_only_moe_branch(self):
        base = self.make_block()
        x = torch.randn(2, 5, 8)
        with torch.no_grad():
            normalized = base.norm1(x)
            attention, _ = base.attention(normalized, normalized, normalized,
                                          need_weights=False)
            residual = x + base.attention_dropout(attention)
            moe, expected_aux = base.moe(base.norm2(residual))
            expected_branch = base.moe_dropout(moe)
            for scale in (1.0, 2.0, 3.0):
                block = self.make_block(scale)
                block.load_state_dict(base.state_dict(), strict=True)
                actual, aux = block(x)
                expected = residual + scale * expected_branch
                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue(torch.equal(aux, expected_aux))

    def test_model_propagates_scale_and_keeps_state_dict(self):
        def model(scale):
            return SwitchTransformer(None, num_classes=3, embed_dim=8,
                                     depth=2, num_heads=2, expert_hidden_dim=16,
                                     base_grid_size=2, moe_output_scale=scale)

        original, scaled = model(1.0), model(3.0)
        scaled.load_state_dict(original.state_dict(), strict=True)
        self.assertEqual(set(original.state_dict()), set(scaled.state_dict()))
        self.assertTrue(all(b.moe_output_scale == 3.0 for b in scaled.blocks))
        out = scaled(torch.randn(2, 3, 8, 8))
        self.assertEqual(out['logit'].shape, (2, 3))

    def test_invalid_scale(self):
        for value in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                self.make_block(value)


if __name__ == '__main__':
    unittest.main()
