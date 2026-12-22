import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir
from torch.utils.data import TensorDataset

from clients.base_client import Client
from models.build import build_encoder
from servers.build import build_server
from servers.moe_baseline import domain_weights, eda_weights
from trainers.base_trainer import Trainer


class MoETest(unittest.TestCase):
    def config(self, method):
        with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / 'configs'),
                                   version_base=None):
            return compose(config_name='config', overrides=[
                'client=moe_baseline', 'server=moe_baseline', 'server.method=' + method,
                'dataset=cifar10', 'model=switch_transformer', 'model.expert_classifier=True',
                'model.depth=2', 'model.embed_dim=8', 'model.num_heads=2', 'model.expert_hidden_dim=12',
                'trainer.num_clients=2', 'trainer.participation_rate=1', 'trainer.local_epochs=1',
                'trainer.global_rounds=2', 'batch_size=2', 'use_amp=False', 'eval.freq=0'])

    def test_weights(self):
        v = torch.tensor([[1, 0], [2, 0], [0, 1]])
        torch.testing.assert_close(eda_weights(v), torch.tensor([.4, .4, .2]))
        torch.testing.assert_close(eda_weights(v * 0), torch.ones(3) / 3)
        w = domain_weights(v, 1, 1.)
        torch.testing.assert_close(w[0], torch.tensor([.5, .5, 0.]))
        torch.testing.assert_close(w.sum(1), torch.ones(3))

    def test_private_and_cross_index(self):
        cfg = self.config('fedmoe_da')
        cfg.server.peers = 1
        server = build_server(cfg)
        model = build_encoder(cfg)
        clients = [Client(cfg, i, deepcopy(model)) for i in [1, 0]]
        key = 'blocks.0.moe.experts.0.0.weight'
        shared = model.state_dict()
        local = [server.client_state(c, shared) for c in clients]
        router = 'blocks.0.moe.router.weight'
        local[0][router].copy_(torch.eye(4, 8))
        local[1][router].copy_(torch.eye(4, 8).flip(0))
        local[0][key].fill_(2)
        local[1][key.replace('experts.0', 'experts.3')].fill_(6)
        result = server.aggregate({k: [s[k] for s in local] for k in shared}, {}, [1, 0], shared, .01)
        state = server.client_state(clients[0], result)
        torch.testing.assert_close(state[key], torch.full_like(state[key], 4))
        torch.testing.assert_close(state[router], torch.eye(4, 8))

    def test_eda_layer_scope(self):
        server = build_server(self.config('fedvla'))
        server.sizes = {'m': 2}
        server.routes = {i: {'m': torch.tensor(v)}
                         for i, v in enumerate([[1, 0], [1, 0], [0, 1]])}
        values = [torch.tensor(x) for x in (0., 0., 30.)]
        out = server.aggregate({'m.router.weight': values, 'shared': values},
                               {}, [0, 1, 2], {}, .1)
        self.assertAlmostEqual(out['m.router.weight'].item(), 6.)
        self.assertAlmostEqual(out['shared'].item(), 10.)

    def test_ddome_idle(self):
        server = build_server(self.config('ddome'))
        server.sizes = {'m': 2}
        server.routes = {0: {'m': torch.tensor([2, 0])}, 1: {'m': torch.tensor([0, 0])}}
        old = {'m.experts.0.w': torch.tensor(1.), 'm.experts.1.w': torch.tensor(3.)}
        out = server.aggregate({k: [torch.tensor(5.), torch.tensor(9.)] for k in old},
                               {}, [1, 0], old, .1)
        self.assertEqual(out['m.experts.0.w'], 9)
        self.assertEqual(out['m.experts.1.w'], 3)

    def test_train_two_rounds(self):
        data = TensorDataset(torch.randn(4, 3, 8, 8), torch.arange(4))
        for method in ('fedmoe_da', 'fedvla', 'ddome'):
            with self.subTest(method=method), TemporaryDirectory() as tmp, patch(
                    'trainers.base_trainer.get_dataset', return_value=[[0, 1], [2, 3]]):
                cfg = self.config(method)
                cfg.checkpoint_path = tmp
                model = build_encoder(cfg)
                before = deepcopy(model.state_dict())
                trainer = Trainer(model, Client, build_server(cfg), lambda **kw: None,
                                  dict(train=data, test=data), torch.device('cpu'), cfg)
                trainer.train()
                self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
                self.assertTrue(any(not torch.equal(t, before[k]) for k, t in model.state_dict().items()
                                    if '.experts.' in k))
                for client in trainer.clients:
                    self.assertFalse(client.model.blocks[0].moe.router._forward_hooks)
