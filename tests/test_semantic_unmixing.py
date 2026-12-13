"""CPU-only tests for the historical-prior unmixing solver."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    'semantic_unmixing', Path(__file__).resolve().parents[1] / 'servers' / 'semantic_unmixing.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
SemanticUnmixing = module.SemanticUnmixing


class SemanticUnmixingTest(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[.8, .2], [.2, .8]], np.float32)
        self.g = np.array([[10., 0.], [0., 10.]], np.float32)

    def test_joint_recovery(self):
        model = SemanticUnmixing(ridge=1e-6, warmup=1, max_ratio=10)
        y = self.p @ self.g
        bias, info = model.step(self.p, y, y.mean(0), 2, True)
        np.testing.assert_array_equal(bias, [0, 0])
        np.testing.assert_allclose(model.memory, self.g, atol=5e-5)
        self.assertLess(info['fit_error'], info['prior_error'])
        self.assertEqual(info['rank'], 1)

    def test_prior_reference_and_missing_class_preserved(self):
        model = SemanticUnmixing(ridge=1e-6, warmup=1, max_ratio=10)
        y = self.p @ self.g
        model.step(self.p, y, y.mean(0), 2)
        old = model.memory.copy()
        p = np.array([[1., 0.], [1., 0.]], np.float32)
        y = p @ self.g
        bias, info = model.step(p, y, y.mean(0), 2, True)
        self.assertTrue(info['ready'])
        np.testing.assert_array_equal(model.memory[1], old[1])
        np.testing.assert_allclose(y.mean(0) - bias, [5., 5.], atol=5e-5)
        self.assertAlmostEqual(info['drift'], .5)

    def test_underdetermined_matches_ridge_objective_and_absent_class(self):
        p = np.array([[.7, .3, 0.], [.1, .9, 0.]], np.float32)
        y = np.array([[2., -1.], [1., 3.]], np.float32)
        model = SemanticUnmixing(ridge=.1)
        model.step(p, y, y.mean(0), 2)
        expected = np.linalg.solve(p.T @ p + .1*np.eye(3), p.T @ y)
        np.testing.assert_allclose(model.memory, expected, atol=1e-5)
        np.testing.assert_array_equal(model.memory[2], [0, 0])

    def test_loo_matches_explicit_refits(self):
        p = np.array([[.7, .3], [.1, .9], [.5, .5]], np.float32)
        y = np.array([[2., -1.], [1., 3.], [2., .5]], np.float32)
        model = SemanticUnmixing(ridge=.1)
        _, info = model.step(p, y, y.mean(0), len(p), True)
        residuals = []
        for i in range(len(p)):
            keep = np.arange(len(p)) != i
            pk, yk = p[keep], y[keep]
            fit = np.linalg.solve(pk.T @ pk + .1*np.eye(2), pk.T @ yk)
            residuals.append(y[i] - p[i] @ fit)
        expected = np.linalg.norm(residuals) / np.linalg.norm(y)
        self.assertAlmostEqual(info['loo_error'], expected, places=6)

    def test_zero_strength_and_limit(self):
        y = self.p @ self.g
        for strength in (0., 1.):
            model = SemanticUnmixing(ridge=.1, warmup=1, strength=strength, max_ratio=.2)
            model.step(self.p, y, y.mean(0), 2)
            raw = np.array([.1, .1], np.float32)
            bias, info = model.step(self.p[:1], y[:1], raw, 2, True)
            self.assertAlmostEqual(info['ratio'], .2 if strength else 0., places=5)
            self.assertEqual(info['clipped'], bool(strength))
            self.assertTrue(np.isfinite(model.memory).all())

    def test_unseen_class_no_correction_and_informative_warmup(self):
        p = np.array([[1., 0., 0.], [0., 1., 0.]], np.float32)
        y = np.array([[2., 1.], [1., 3.]], np.float32)
        model = SemanticUnmixing(warmup=1)
        for _ in range(3):
            _, info = model.step(p[:1], y[:1], y[0], 1)
            self.assertFalse(info['ready'])
        self.assertEqual(model.informative_rounds, 0)
        model.step(p, y, y.mean(0), 2)
        bias, info = model.step(np.array([[0., 0., 1.]]), y[:1], y[0], 1)
        self.assertFalse(info['ready'])
        np.testing.assert_array_equal(bias, [0, 0])

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            SemanticUnmixing(ridge=0)
        model = SemanticUnmixing()
        with self.assertRaises(ValueError):
            model.step([[.6, .3]], [[1., 1.]], [1., 1.], 1)


if __name__ == '__main__':
    unittest.main()
