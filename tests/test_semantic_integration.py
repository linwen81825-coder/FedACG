"""Integration checks for routing statistics and FedACG correction (requires torch)."""
import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from clients.expert_semantics import ExpertSemantics
from models.switch_transformer import SwitchTransformer, TopKMoE
from servers.base import ServerM


class SemanticIntegrationTest(unittest.TestCase):
    def model(self):
        return SwitchTransformer(None, embed_dim=8, num_heads=2, depth=2,
                                 expert_hidden_dim=16, expert_classifier=True)

    def test_route_mass_cls_only_and_skipped_step(self):
        model = self.model().train()
        for layer in model.modules():
            if isinstance(layer, TopKMoE):
                with torch.no_grad():
                    layer.router.weight.zero_()
                    layer.router.bias.copy_(torch.tensor([4., 3., -3., -4.]))
        tracker = ExpertSemantics(model)
        labels = torch.tensor([0, 1])
        images = torch.randn(2, 3, 8, 8)
        tracker.begin_batch(labels)
        model(images)
        tracker.finish_step()
        tracker.begin_batch(labels)
        model(images)  # skipped step: not committed
        mass = tracker.close()
        self.assertEqual(len(mass), 4)
        for label in (0, 1):
            early = sum(mass[f'blocks.0.moe.experts.{e}'][label] for e in (0, 1))
            final = sum(mass[f'blocks.1.moe.experts.{e}'][label] for e in (0, 1))
            self.assertAlmostEqual(early, 5., places=5)
            self.assertAlmostEqual(final, 1., places=5)
        self.assertTrue(all(getattr(m, 'semantic_route_observer', None) is None
                            for m in model.modules()))

    def test_only_experts_changed_and_momentum_matches(self):
        model = self.model()
        def server(enabled):
            cfg = OmegaConf.create(dict(FedACG=True, momentum=.85, expert_aggregation='equal',
                                    expert_momentum_mode='fixed', expert_semantic_bias=enabled,
                                    semantic_warmup=1, semantic_ridge=1e-7,
                                    semantic_max_ratio=10., semantic_log_interval=0))
            s = ServerM(SimpleNamespace(server=cfg, trainer=SimpleNamespace(global_rounds=2)))
            s.set_momentum(model)
            return s
        method, baseline = server(True), server(False)
        name = 'blocks.1.moe.experts.0'
        key = name + '.head.bias'
        shared = 'blocks.1.moe.router.bias'
        sent = model.state_dict()
        def run(s, profiles, values, t):
            d = {k: [torch.ones_like(v) * val for val in values] for k,v in sent.items()}
            w = {k: [sent[k] + x for x in ds] for k,ds in d.items()}
            kwargs = dict(client_class_mass=[{name: p} for p in profiles], round_index=t) if s.semantic_bias_enabled else {}
            return s.aggregate(w, d, [0,1], sent, .01, **kwargs)
        p0, p1 = [1.] + [0.] * 9, [0., 1.] + [0.] * 8
        warm = run(method, [p0,p1], [3.,1.], 0)
        warm_base = run(baseline, [p0,p1], [3.,1.], 0)
        for k in warm:
            torch.testing.assert_close(warm[k], warm_base[k])
        modified = run(method, [p0,p0], [3.,3.], 1)
        raw = run(baseline, [p0,p0], [3.,3.], 1)
        torch.testing.assert_close(modified[shared], raw[shared])
        torch.testing.assert_close(method.global_momentum[shared], baseline.global_momentum[shared])
        torch.testing.assert_close(raw[key] - modified[key], torch.ones_like(raw[key]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(baseline.global_momentum[key] - method.global_momentum[key],
                                   raw[key] - modified[key], atol=1e-5, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
