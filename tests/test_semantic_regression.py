"""CPU-only tests: no CIFAR downloads or torch dependency."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    'semantic_regression', Path(__file__).resolve().parents[1] / 'servers' / 'semantic_regression.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
SemanticRegression = module.SemanticRegression


class SemanticRegressionTest(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[1., 0.], [0., 1.]], np.float32)
        self.b = np.array([[2., -1.], [-2., 1.]], np.float32)
        self.q = np.array([.5, .5], np.float32)

    def updates(self, p, common):
        return common + (p - self.q) @ self.b

    def test_recovers_bias_and_uses_prior_reference(self):
        reg = SemanticRegression(warmup=3, ridge=1e-7, max_ratio=10.)
        for i in range(3):
            y = self.updates(self.p, [10 + i, -2 * i])
            corr, info = reg.step(self.p, y, y.mean(0), 2)
            np.testing.assert_array_equal(corr, [0., 0.])
            self.assertEqual(info['ready'], 0)
        p = np.array([[1., 0.], [.8, .2]], np.float32)
        y = self.updates(p, [10, 5])
        corr, info = reg.step(p, y, y.mean(0), 2, diagnose=True)
        np.testing.assert_allclose(corr, (p.mean(0) - self.q) @ self.b, atol=1e-5)
        np.testing.assert_allclose(y.mean(0) - corr, [10, 5], atol=1e-5)
        self.assertGreater(info['r2'], .999)
        self.assertEqual(info['rank'], 1)

    def test_cap_and_missing_routes(self):
        reg = SemanticRegression(warmup=1, ridge=1e-7, max_ratio=.2)
        y = self.updates(self.p, [10, 5])
        reg.step(self.p, y, y.mean(0), 2)
        p = self.p[:1]
        y = self.updates(p, [10, 5])
        raw = np.array([.1, .1])
        corr, info = reg.step(p, y, raw, 2)
        self.assertAlmostEqual(float(np.linalg.norm(corr) / np.linalg.norm(raw)), .2, places=5)
        self.assertEqual(info['clipped'], 1)

    def test_zero_strength_and_singleton_not_informative(self):
        reg = SemanticRegression(warmup=1, strength=0.)
        y = self.updates(self.p[:1], [10, 5])
        corr, info = reg.step(self.p[:1], y, y[0], 1)
        self.assertEqual(reg.rounds, 0)
        y = self.updates(self.p, [10, 5])
        reg.step(self.p, y, y.mean(0), 2)
        corr, info = reg.step(self.p[:1], y[:1], y[0], 1)
        np.testing.assert_array_equal(corr, [0., 0.])
        self.assertEqual(info['ready'], 1)

    def test_missing_route_denominator_and_historical_mean(self):
        reg = SemanticRegression(warmup=1, ridge=1e-7, max_ratio=10.)
        y = self.updates(self.p, [10, 5])
        reg.step(self.p, y, y.mean(0), 2)
        p = self.p[:1]
        y = self.updates(p, [10, 5])
        corr, _ = reg.step(p, y, y[0], 2)
        np.testing.assert_allclose(corr, ((p[0] - self.q) @ self.b) / 2, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
