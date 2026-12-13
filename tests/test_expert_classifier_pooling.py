"""Regression tests for the last MoE's optional all-token classifier."""
import copy
import unittest

import torch
import torch.nn.functional as F

from models.switch_transformer import SwitchTransformer, TopKMoE


class ExpertClassifierPoolingTest(unittest.TestCase):
    def test_cls_and_patch_only_experts(self):
        torch.manual_seed(42)
        cls = TopKMoE(embed_dim=4, hidden_dim=8, num_experts=4,
                     top_k=2, num_classes=3)
        with torch.no_grad():
            cls.router.weight.zero_()
            cls.router.weight[:, 0].copy_(torch.tensor([4., 3., -3., -4.]))
            cls.router.bias.zero_()
        pooled = copy.deepcopy(cls)
        pooled.expert_classifier_pooling = "all_tokens"
        # CLS routes to experts 0/1, while patches route to 2/3.
        tokens = torch.tensor([[[1., .4, .2, -.3], [-1., .3, -.2, .5],
                                [-2., -.4, .6, .1]]])
        labels = torch.tensor([1])
        old_out, old_aux, old_logits = cls(tokens)
        new_out, new_aux, new_logits = pooled(tokens)
        torch.testing.assert_close(old_out, new_out, rtol=0, atol=0)
        torch.testing.assert_close(old_aux, new_aux, rtol=0, atol=0)
        self.assertEqual(list(cls.state_dict()), list(pooled.state_dict()))
        self.assertEqual(sum(p.numel() for p in cls.parameters()),
                         sum(p.numel() for p in pooled.parameters()))
        with torch.no_grad():
            values, indices = cls.router(tokens).topk(2, dim=-1)
            gates = values.softmax(-1)
            self.assertEqual(indices[0, 0].tolist(), [0, 1])
            self.assertEqual(indices[0, 1].tolist(), [3, 2])
            expected = torch.zeros_like(new_logits)
            for t in range(tokens.shape[1]):
                for slot in range(2):
                    expert = pooled.experts[indices[0, t, slot].item()]
                    expected += expert.classify(expert(tokens[:, t])) * gates[0, t, slot]
            expected /= tokens.shape[1]
        torch.testing.assert_close(new_logits, expected)
        # Backpropagate pure CE, with no proximal or router balancing loss.
        F.cross_entropy(old_logits, labels).backward()
        F.cross_entropy(new_logits, labels).backward()
        for i, (old, new) in enumerate(zip(cls.experts, pooled.experts)):
            for old_part, new_part in ((old.ffn, new.ffn), (old.head, new.head)):
                old_norm = sum(p.grad.abs().sum().item() for p in old_part.parameters()
                               if p.grad is not None)
                new_norm = sum(p.grad.abs().sum().item() for p in new_part.parameters()
                               if p.grad is not None)
                self.assertGreater(new_norm, 0.)
                if i < 2:
                    self.assertGreater(old_norm, 0.)
                else:
                    self.assertEqual(old_norm, 0.)

    def test_config_wiring_and_forward(self):
        args = dict(embed_dim=8, depth=2, num_heads=2, num_experts=4,
                    top_k=2, expert_hidden_dim=16, expert_classifier=True)
        old = SwitchTransformer(None, **args)
        new = SwitchTransformer(None, expert_classifier_pooling="all_tokens", **args)
        new.load_state_dict(old.state_dict(), strict=True)
        self.assertEqual(new.blocks[0].moe.expert_classifier_pooling, "cls")
        self.assertEqual(new.blocks[-1].moe.expert_classifier_pooling, "all_tokens")
        self.assertEqual(new.blocks[-1].moe.top_k, 2)
        self.assertEqual(new.blocks[-1].moe.num_experts, 4)
        logits = new(torch.randn(2, 3, 8, 8))["logit"]
        self.assertEqual(tuple(logits.shape), (2, 10))
        F.cross_entropy(logits, torch.tensor([0, 1])).backward()
        with self.assertRaises(ValueError):
            SwitchTransformer(None, expert_classifier_pooling="all_tokens")


if __name__ == "__main__":
    unittest.main()
