"""PyTorch end-to-end aggregation and observational class-head probe tests."""
import unittest

import torch
from models.switch_transformer import SwitchTransformer
from models.expert_parameters import switch_expert_parameter_keys
from servers.base import ServerM
from clients.expert_unmix_head_probe import ExpertUnmixHeadProbe


class AttrDict(dict):
    __getattr__ = dict.__getitem__


class ExpertSemanticUnmixIntegrationTest(unittest.TestCase):
    def make_model(self):
        return SwitchTransformer(None, embed_dim=8, depth=1, num_heads=2,
                                 num_classes=2, num_experts=4, top_k=2,
                                 expert_hidden_dim=16, expert_classifier=True)

    def test_equal_model_and_momentum_use_same_correction(self):
        args = AttrDict(server=AttrDict(momentum=.85, FedACG=True,
                                        expert_aggregation='equal', expert_momentum_mode='fixed',
                                        expert_semantic_bias=False, expert_semantic_unmix=True,
                                        expert_fixed_momentum=None, unmix_warmup=1, unmix_ridge=1e-5,
                                        unmix_max_ratio=10., unmix_log_interval=0),
                        trainer=AttrDict(global_rounds=2), load_model_path=False)
        model = self.make_model()
        server = ServerM(args)
        server.set_momentum(model)
        keys = switch_expert_parameter_keys(model)
        names = {name for name, _ in server.semantic_unmix.groups}
        for rnd in (0, 1):
            broadcast = server.FedACG_lookahead(model).state_dict()
            previous = {k: v.clone() for k, v in server.global_momentum.items()}
            profiles = ([1., 0.], [0., 1.]) if rnd == 0 else ([1., 0.], [1., 0.])
            masses = [{name: p for name in names} for p in profiles]
            deltas = {k: [torch.ones_like(v), torch.ones_like(v)*(2 if rnd == 0 else 1)]
                      for k, v in broadcast.items()}
            weights = {k: [v + d for d in deltas[k]] for k, v in broadcast.items()}
            result = server.aggregate(weights, deltas, [0, 1], broadcast, .01,
                                      client_class_mass=masses, round_index=rnd)
            for k in result:
                delta = server.global_delta[k]
                torch.testing.assert_close(result[k], broadcast[k] + delta)
                torch.testing.assert_close(server.global_momentum[k], previous[k]*.85 + delta)
                if k not in keys or rnd == 0:
                    torch.testing.assert_close(delta, (deltas[k][0] + deltas[k][1])/2)
                else:
                    self.assertFalse(torch.equal(delta, deltas[k][0]))
            model.load_state_dict(result)

    def test_head_probe_does_not_populate_grad(self):
        torch.manual_seed(5)
        model = self.make_model()
        final = model.blocks[-1].moe
        with torch.no_grad():
            final.router.weight.zero_()
            final.router.bias.copy_(torch.tensor([4., 3., -3., -4.]))
        probe = ExpertUnmixHeadProbe(model)
        labels = torch.tensor([0, 1])
        result = model(torch.randn(2, 3, 8, 8))
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        measured = probe.measure(result["logit"], labels, scaler)
        self.assertTrue(measured["blocks.0.moe.experts.0"])
        self.assertTrue(measured["blocks.0.moe.experts.1"])
        self.assertFalse(measured["blocks.0.moe.experts.2"])
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        torch.nn.functional.cross_entropy(result["logit"], labels).backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
