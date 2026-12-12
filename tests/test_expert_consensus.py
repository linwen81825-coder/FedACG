"""Run with python -m unittest discover -s tests -p test_expert_consensus.py."""
import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from models.switch_transformer import SwitchTransformer
from servers.base import ServerM


class ConsensusTest(unittest.TestCase):
    def setUp(self):
        self.model = SwitchTransformer(None, embed_dim=8, num_heads=2, depth=1,
                                       expert_hidden_dim=16, expert_classifier=True)
        self.head = 'blocks.0.moe.experts.0.head.bias'
        self.router = 'blocks.0.moe.router.bias'

    def server(self, agg='consensus', mode='consensus', fixed_beta=None):
        config = OmegaConf.create(dict(FedACG=True, momentum=0.85, expert_aggregation=agg,
                                       expert_momentum_mode=mode, expert_momentum_log_interval=50,
                                       expert_fixed_momentum=fixed_beta))
        server = ServerM(SimpleNamespace(server=config, trainer=SimpleNamespace(global_rounds=1000)))
        server.set_momentum(self.model)
        return server

    def test_factorial(self):
        for agg in ('equal', 'consensus'):
            for mode in ('fixed', 'consensus'):
                with self.subTest(aggregation=agg, momentum=mode):
                    server = self.server(agg, mode)
                    for key in (self.head, self.router):
                        server.global_momentum[key].fill_(1)
                    sent = server.FedACG_lookahead(deepcopy(self.model)).state_dict()
                    ds = {k: [torch.zeros_like(x) for _ in range(5)] for k, x in sent.items()}
                    for key in (self.head, self.router):
                        for d, v in zip(ds[key], [-2, -2, -2, -2, 1]):
                            d.fill_(v)
                    ws = {k: [sent[k]+d for d in ds[k]] for k in ds}
                    result = server.aggregate(ws, ds, range(5), sent, 0.01)
                    beta = server._momentum_coefficient(self.head)
                    self.assertAlmostEqual(beta, .85 if mode == 'fixed' else .85*(1-.5*.2*.6), places=5)
                    delta = server.global_delta[self.head]
                    if agg == 'equal':
                        self.assertAlmostEqual(delta[0].item(), -1.4, places=5)
                    else:
                        self.assertLess(delta[0].item(), -1.4)
                    torch.testing.assert_close(result[self.head], sent[self.head]+delta)
                    torch.testing.assert_close(server.global_momentum[self.head], delta+beta)
                    self.assertEqual(server._momentum_coefficient(self.router), .85)
                    torch.testing.assert_close(result[self.router], sent[self.router]-1.4)
                    model = server.FedACG_lookahead(deepcopy(self.model)).state_dict()
                    torch.testing.assert_close(model[self.head], self.model.state_dict()[self.head]+beta*(delta+beta))

    def test_agreement_and_sparse_updates(self):
        decide = self.server().expert_momentum.decide
        h = torch.ones(1)
        x = torch.ones(5, 1)
        self.assertAlmostEqual(decide(x, h, .85)[1], .85)
        self.assertAlmostEqual(decide(-x, h, .85)[1], .425)
        self.assertGreater(decide(-.01*x, h, .85)[1], .84)
        x[4] = -1
        w = decide(x, h, .85)[0]
        self.assertGreater(w[0], w[4])
        self.assertGreaterEqual(w.min().item(), .1)
        self.assertAlmostEqual(w.sum().item(), 1, places=6)
        self.assertGreater(decide(x, -h, .85)[0][4], w[4])
        x[1:] = 0
        for sparse in (x, x*0):
            weights, beta, *_ = decide(sparse, h, .85)
            torch.testing.assert_close(weights, torch.full((5,), .2))
            self.assertEqual(beta, .85)

    def test_legacy_modes(self):
        for mode in ('direct', 'ema', 'fedavg', 'fixed'):
            self.assertFalse(self.server('equal', mode).consensus)
        with self.assertRaises(ValueError):
            self.server('consensus', 'ema')

    def test_independent_fixed_expert_momentum(self):
        for beta in (0., .1, .2, .3, .4, .5, .6, .7, .8, .85, .9, .95):
            with self.subTest(beta=beta):
                server = self.server('equal', 'fixed', fixed_beta=beta)
                self.assertIn(self.head, server.fixed_expert_keys)
                self.assertNotIn(self.router, server.fixed_expert_keys)
                self.assertFalse(server.expert_fedavg_keys)
                for key in server.global_momentum:
                    server.global_momentum[key].fill_(1)
                original = self.model.state_dict()
                sent = server.FedACG_lookahead(deepcopy(self.model)).state_dict()
                ds = {k: [torch.full_like(x, v) for v in (-2, -1, 0, 1, 3)]
                      for k, x in sent.items()}
                ws = {k: [sent[k]+d for d in ds[k]] for k in ds}
                result = server.aggregate(ws, ds, range(5), sent, .01)
                for key in (self.head, self.router):
                    expected_beta = beta if key == self.head else .85
                    self.assertEqual(server._momentum_coefficient(key), expected_beta)
                    torch.testing.assert_close(sent[key], original[key]+expected_beta)
                    torch.testing.assert_close(result[key], sent[key]+.2)
                    torch.testing.assert_close(server.global_momentum[key],
                                               torch.full_like(sent[key], expected_beta+.2))
                for key in server.fixed_expert_keys:
                    self.assertEqual(server._momentum_coefficient(key), beta)
        for invalid in (-.1, 1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                self.server('equal', 'fixed', fixed_beta=invalid)
        for agg, mode in (('consensus', 'fixed'), ('equal', 'direct'),
                          ('equal', 'ema'), ('equal', 'fedavg'), ('equal', 'consensus')):
            with self.assertRaises(ValueError):
                self.server(agg, mode, fixed_beta=.5)

    def test_fixed_baseline_equivalence(self):
        original = self.server('equal', 'fixed')
        override = self.server('equal', 'fixed', fixed_beta=.85)
        for key in original.global_momentum:
            self.assertEqual(original._momentum_coefficient(key),
                             override._momentum_coefficient(key))
