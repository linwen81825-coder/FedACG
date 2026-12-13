"""Controlled routing tests for the pure CE gradient probe."""
import copy
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from clients.expert_cls_grad import ExpertClassificationGradProbe
from models.switch_transformer import TopKMoE


class TinyClassifier(nn.Module):
    def __init__(self, pooling):
        super().__init__()
        self.expert_classifier = True
        block = nn.Module()
        block.moe = TopKMoE(embed_dim=4, hidden_dim=8, num_experts=4,
                            top_k=2, num_classes=3,
                            expert_classifier_pooling=pooling)
        self.blocks = nn.ModuleList([block])
        with torch.no_grad():
            block.moe.router.weight.zero_()
            block.moe.router.weight[:, 0].copy_(torch.tensor([4., 3., -3., -4.]))
            block.moe.router.bias.zero_()

    def forward(self, x):
        return self.blocks[-1].moe(x)


class ExpertClsGradTest(unittest.TestCase):
    def test_probe_is_read_only_and_measures_patch_gradients(self):
        tokens = torch.tensor([[[1., .4, .2, -.3], [-1., .3, -.2, .5],
                                [-2., -.4, .6, .1]]])
        labels = torch.tensor([1])
        for pooling in ("cls", "all_tokens"):
            with self.subTest(pooling=pooling):
                torch.manual_seed(42)
                model = TinyClassifier(pooling)
                baseline = copy.deepcopy(model)
                probe = ExpertClassificationGradProbe(model, max_batches=1)
                seen = []
                moe = model.blocks[-1].moe
                def original(indices, gates):
                    seen.append(indices.clone())
                moe._routing_diagnostic = original
                with probe.capture_routing():
                    _, aux, logits = model(tokens)
                self.assertIs(moe._routing_diagnostic, original)
                self.assertEqual(len(seen), 1)
                self.assertFalse(probe.should_sample)
                ce = F.cross_entropy(logits, labels)
                # A scale factor must not change the reported CE gradient.
                first = probe.measure(ce)
                sample = probe.measure(ce * 128, 128)
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                for i, row in enumerate(sample):
                    self.assertEqual(row["token_count"], 1 if i < 2 else 2)
                    self.assertEqual(row["cls_count"], 1 if i < 2 else 0)
                    for name in ("ffn_norm", "head_norm"):
                        self.assertAlmostEqual(row[name], first[i][name], places=6)
                        if i < 2 or pooling == "all_tokens":
                            self.assertGreater(row[name], 0.)
                        else:
                            self.assertEqual(row[name], 0.)
                self.assertAlmostEqual(sum(row["gate_mass"] for row in sample), 3., places=6)
                self.assertAlmostEqual(sum(row["cls_gate_mass"] for row in sample), 1., places=6)
                probe.commit(sample)
                self.assertEqual(len(probe.samples), 1)
                # The probe must not alter subsequent normal CE+aux+prox gradient.
                prox = sum(p.square().sum() for p in model.parameters())
                (ce + .01 * aux + .001 * prox).backward()
                _, baseline_aux, baseline_logits = baseline(tokens)
                baseline_prox = sum(p.square().sum() for p in baseline.parameters())
                (F.cross_entropy(baseline_logits, labels) + .01 * baseline_aux
                 + .001 * baseline_prox).backward()
                for p, q in zip(model.parameters(), baseline.parameters()):
                    torch.testing.assert_close(p.grad, q.grad)
                self.assertIs(moe._routing_diagnostic, original)

    def test_observer_removed_and_uncommitted_sample_not_logged(self):
        model = TinyClassifier("cls")
        moe = model.blocks[-1].moe
        probe = ExpertClassificationGradProbe(model, max_batches=1)
        with probe.capture_routing():
            _, _, logits = model(torch.ones(1, 2, 4))
        self.assertFalse(hasattr(moe, "_routing_diagnostic"))
        probe.measure(F.cross_entropy(logits, torch.tensor([0])))
        self.assertEqual(probe.samples, [])


if __name__ == "__main__":
    unittest.main()
