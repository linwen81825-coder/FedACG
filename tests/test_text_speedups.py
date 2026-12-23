"""CPU checks for the reusable client and optimized FedACG calculations."""
import unittest

import numpy as np
import torch
from omegaconf import OmegaConf

from clients.base_client import Client, _chunked_prox_loss
from servers.semantic_regression import SemanticRegression


class TextSpeedupsTest(unittest.TestCase):
    def test_chunked_prox(self):
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
        ref = {k: p.detach().clone() for k, p in model.named_parameters()}
        ref["0.weight"].add_(0.25)
        ref["1.bias"].add_(2)
        loss = _chunked_prox_loss(model, ref, {"1.bias"}, chunk_elements=5)
        loss.backward()
        self.assertAlmostEqual(loss.item(), 0.75, places=5)
        torch.testing.assert_close(model[0].weight.grad, torch.full((4, 3), -0.5))
        self.assertIsNone(model[1].bias.grad)
        torch.testing.assert_close(model[1].weight.grad, torch.zeros_like(model[1].weight))

    def test_reused_fedavg_client_returns_snapshot(self):
        args = OmegaConf.create(dict(server={}, trainer=dict(local_epochs=1),
                                    client=dict(ce_loss=dict(weight=1)), use_amp=False,
                                    dataset=dict(name="SST2")))
        model = torch.nn.Linear(3, 2)
        client = Client(args, 0, model)
        client.pin_to_device(torch.device("cpu"))
        self.assertIsNone(client.global_model)
        client.loader = [(torch.ones(2, 3), torch.tensor([0, 1]))]
        client.expert_lr_diagnostics = None
        client.optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        client.scheduler = torch.optim.lr_scheduler.LambdaLR(client.optimizer, lambda _: 1)
        client._algorithm = lambda x, y: {"cls": client.criterion(model(x), y)}
        state, _ = client.local_train(1)
        self.assertNotEqual(state["weight"].data_ptr(), model.weight.data_ptr())
        torch.testing.assert_close(state["weight"], model.weight)

    def test_lazy_decay_and_workspace(self):
        rng = np.random.default_rng(13)
        reg = SemanticRegression(decay=.5)
        cross = np.zeros((2, 8), dtype=np.float32)
        buf = np.empty_like(cross)
        for i in range(48):
            p = rng.dirichlet([.2, .2], size=1 + i % 4).astype("f")
            y = rng.normal(size=(len(p), 8)).astype("f")
            reg.step(p, y, y.mean(0), len(p), diagnose=i % 3 == 0, out=buf)
            cross = .5 * cross + (p - p.mean(0)).T @ (y - y.mean(0)) / len(p)
            np.testing.assert_allclose(reg.cross * reg.cross_scale, cross, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
