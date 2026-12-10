"""CPU and optional CUDA AMP checks for expert function transfer."""
import unittest

import torch
import torch.nn.functional as F

from models.expert_ablation import configure_freezing, zero_expert_output
from models.expert_parameters import switch_expert_parameter_keys
from models.switch_transformer import SwitchTransformer, ExpertOutputAttention, TopKMoE


class ExpertFunctionTransferTests(unittest.TestCase):
    def model(self, classifier=False, attention=False):
        torch.manual_seed(0)
        return SwitchTransformer(None, num_classes=3, embed_dim=8, depth=2,
                                 num_heads=2, expert_hidden_dim=16,
                                 base_grid_size=2, expert_classifier=classifier,
                                 expert_attention_output=attention)

    def test_classifier_uses_selected_expert_logits(self):
        model = self.model(classifier=True)
        moe = model.blocks[-1].moe
        with torch.no_grad():
            moe.router.weight.zero_()
            moe.router.bias.copy_(torch.tensor([2., 1., 0., -1.]))
            for i, expert in enumerate(moe.experts):
                expert.head.weight.zero_()
                expert.head.bias.fill_(float(i + 1))
        _, _, logits = moe(torch.randn(2, 5, 8))
        gates = F.softmax(torch.tensor([2., 1.]), dim=0)
        expected = gates[0] + 2 * gates[1]
        self.assertTrue(torch.allclose(logits, expected.expand(2, 3)))
        self.assertIsNone(model.head)
        self.assertIsNone(model.blocks[0].moe.num_classes)
        handle = moe.register_forward_hook(zero_expert_output)
        try:
            self.assertEqual(model(torch.randn(2, 3, 8, 8))['logit'].count_nonzero().item(), 0)
        finally:
            handle.remove()

    def test_attention_matches_shared_attention_when_projections_equal(self):
        routed = ExpertOutputAttention(8, 2, 4, 2, 0.).eval()
        original = torch.nn.MultiheadAttention(8, 2, batch_first=True).eval()
        with torch.no_grad():
            routed.qkv.weight.copy_(original.in_proj_weight)
            routed.qkv.bias.copy_(original.in_proj_bias)
            for expert in routed.output_moe.experts:
                expert.weight.copy_(original.out_proj.weight)
                expert.bias.copy_(original.out_proj.bias)
            x = torch.randn(2, 5, 8)
            expected, _ = original(x, x, x, need_weights=False)
            actual, aux = routed(x)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
        self.assertTrue(torch.isfinite(aux))

    def test_freezing_and_backward_all_combinations(self):
        for classifier, attention in ((False, False), (True, False),
                                      (False, True), (True, True)):
            for freeze in (False, True):
                model = self.model(classifier, attention)
                keys = switch_expert_parameter_keys(model)
                heads = {k for k in keys if '.head.' in k}
                projections = {k for k in keys if '.output_moe.experts.' in k}
                self.assertEqual(bool(heads), classifier)
                self.assertEqual(bool(projections), attention)
                self.assertFalse(any('.router.' in k or '.qkv.' in k for k in keys))
                if freeze:
                    self.assertEqual(configure_freezing(model, 'freeze_experts'), keys)
                before = {k: p.detach().clone() for k, p in model.named_parameters()}
                opt = torch.optim.SGD(model.parameters(), lr=0.1)
                out = model(torch.randn(2, 3, 8, 8))
                self.assertEqual(out['logit'].shape, (2, 3))
                self.assertEqual(out['feature'].shape, (2, 8))
                loss = F.cross_entropy(out['logit'], torch.tensor([0, 1])) + .01 * out['aux_loss']
                loss.backward()
                opt.step()
                changed = {k for k, p in model.named_parameters()
                           if not torch.equal(before[k], p)}
                if freeze:
                    self.assertFalse(changed & keys)
                    self.assertTrue(changed - keys)
                else:
                    self.assertTrue(changed & keys)
                    if classifier:
                        self.assertTrue(changed & heads)
                    if attention:
                        self.assertTrue(changed & projections)


    def test_mixed_dtype_expert_accumulation(self):
        class FloatRouter(torch.nn.Module):
            def forward(self, tokens):
                return tokens[..., :4].float()

        # Reproduce Half context + Float gates without requiring CUDA.
        moe = TopKMoE(embed_dim=8, num_experts=4, top_k=2,
                      projection_only=True)
        moe.router = FloatRouter()
        moe.experts = torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)])
        tokens = torch.randn(2, 5, 8).half()
        combined, aux = moe(tokens)
        self.assertEqual(combined.dtype, torch.float32)
        self.assertTrue(torch.allclose(combined, tokens.float(), atol=1e-6))
        self.assertTrue(torch.isfinite(aux))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for AMP integration')
    def test_cuda_amp_attention_and_classifier(self):
        for classifier, attention in ((False, True), (True, False), (True, True)):
            for freeze in (False, True):
                with self.subTest(classifier=classifier, attention=attention, freeze=freeze):
                    model = self.model(classifier, attention).cuda()
                    expert_keys = switch_expert_parameter_keys(model)
                    if freeze:
                        configure_freezing(model, 'freeze_experts')
                    before = {k: p.detach().clone() for k, p in model.named_parameters()}
                    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                    with torch.cuda.amp.autocast():
                        out = model(torch.randn(2, 3, 8, 8, device='cuda'))
                        loss = F.cross_entropy(
                            out['logit'], torch.tensor([0, 1], device='cuda')
                        ) + 0.01 * out['aux_loss']
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    optimizer.step()
                    changed = {k for k, p in model.named_parameters()
                               if not torch.equal(before[k], p)}
                    self.assertTrue(changed - expert_keys)
                    if freeze:
                        self.assertFalse(changed & expert_keys)
                    else:
                        self.assertTrue(changed & expert_keys)


if __name__ == '__main__':
    unittest.main()
