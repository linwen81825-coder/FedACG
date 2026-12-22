from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir
from torch.utils.data import TensorDataset

from clients import Client
from models.switch_transformer import SwitchTransformer
from servers import build_server
from servers.expert_compare import correlation_weights, da_weights, eda_weights, reserve_examples
from trainers.base_trainer import Trainer


class Comparisons(TestCase):
    def test_reserve(self):
        splits = {0: list(range(10)), 1: list(range(5, 16))}
        before = deepcopy(splits)
        state = torch.random.get_rng_state()
        remaining, ids = reserve_examples(splits, 4, 10)
        self.assertEqual(splits, before)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(len(set(ids)), 4)
        self.assertFalse(set(ids).intersection(sum(remaining.values(), [])))
        self.assertEqual((remaining, ids), reserve_examples(splits, 4, 10))

    def test_formulas(self):
        counts = torch.tensor([[1, 0], [5, 0], [0, 1]])
        torch.testing.assert_close(eda_weights(counts), torch.tensor([.4, .4, .2]))
        torch.testing.assert_close(eda_weights(counts * 0), torch.ones(3) / 3)
        # Second client's expert numbering is reversed.
        proxies = torch.stack([torch.eye(2), torch.eye(2).flip(0)])
        torch.testing.assert_close(da_weights(proxies, 1, 1.), torch.full((2, 4), .25))
        probs = torch.tensor([[.9, .1], [.2, .8]])
        torch.testing.assert_close(correlation_weights(torch.eye(2), probs), (probs / 2).softmax(1))

    def test_expert_only_update(self):
        with initialize_config_dir(config_dir=str(Path('configs').resolve()), version_base=None):
            cfg = compose(config_name='config', overrides=['server=ExpertCompare', 'client=ACG'])
        model = SwitchTransformer(None, embed_dim=8, depth=1, num_heads=2, expert_hidden_dim=12)
        base = model.state_dict()
        for method, expected in [('fedvla', 1.8), ('fed_moe', .5), ('ddome', 1.)]:
            cfg.server.method = method
            server = build_server(cfg)
            server.set_momentum(model)
            deltas = {k: [torch.full_like(v, x) for x in (1., 2., 3.)] for k, v in base.items()}
            local = {k: [v + d for d in deltas[k]] for k, v in base.items()}
            e = 'blocks.0.moe.experts.0'
            key = next(k for k in base if k.startswith(e + '.'))
            router = 'blocks.0.moe.router.weight'
            result = server.aggregate(
                local, deltas, [6, 3, 5], base, .01,
                counts=[{e: 1}, {e: 2}, {'blocks.0.moe.experts.1': 1}],
                probe_weights={'blocks.0.moe': torch.tensor([[1., 0., 0.]] * 4)},
                previous_model_dict=base, client_active_experts=[{e}, set(), set()])
            torch.testing.assert_close(result[router], base[router] + 2)
            torch.testing.assert_close(result[key], base[key] + expected)
            torch.testing.assert_close(server.global_momentum[key], torch.full_like(base[key], expected))

    def test_training(self):
        # Real Hydra registry, local SGD, queue, model forwards and two server rounds.
        with initialize_config_dir(config_dir=str(Path('configs').resolve()), version_base=None):
            cfg = compose(config_name='config', overrides=[
                'server=ExpertCompare', 'client=ACG', 'dataset=cifar10', 'model=switch_transformer',
                'server.reserve_size=2', 'trainer.local_epochs=1', 'trainer.num_clients=2',
                'trainer.participation_rate=1', 'batch_size=4', 'trainer.global_rounds=2',
                'use_amp=false', 'pin_memory=false', 'eval.freq=0'])
        data = TensorDataset(torch.randn(16, 3, 8, 8), torch.arange(16) % 2)
        data.transform = None
        splits = {0: list(range(8)), 1: list(range(8, 16))}
        for method in ('equal', 'fedmoe_da', 'fedvla', 'ddome', 'fed_moe'):
            with self.subTest(method=method), TemporaryDirectory() as tmp, patch(
                    'trainers.base_trainer.get_dataset', return_value=splits):
                torch.manual_seed(12)
                cfg.server.method = method
                cfg.checkpoint_path = tmp
                model = SwitchTransformer(None, embed_dim=8, depth=1, num_heads=2,
                                          expert_hidden_dim=12, expert_classifier=True,
                                          expert_attention_output=True, num_classes=2)
                server = build_server(cfg)
                trainer = Trainer(model, Client, server, lambda **kw: None,
                                  dict(train=data, test=data), torch.device('cpu'), cfg)
                trainer.train()
                self.assertTrue(all(torch.isfinite(t).all() for t in trainer.model.state_dict().values()))
                self.assertTrue(any(t.abs().sum() for k, t in server.global_delta.items()
                                    if '.experts.' in k))
                if method == 'fedvla':
                    for client in trainer.clients:
                        self.assertEqual(sum(client.dispatch_counts.values()),
                                         len(client.loader.dataset) * 5 * 2 * 2)
