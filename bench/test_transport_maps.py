#!/usr/bin/env python3
"""Synthetic tests for the U3 anchor-free latent transport scaffold."""
from __future__ import annotations

import unittest

import numpy as np

from bench import transport_maps as tm


class TestGaussianOTMap(unittest.TestCase):
    def test_recovers_axis_scaling_for_anisotropic_source(self):
        rng = np.random.default_rng(11)
        latent = rng.normal(size=(400, 3)) * np.array([3.0, 1.0, 0.2])
        shift = np.array([1.5, -0.5, 2.0])
        scale = np.array([2.0, 0.5, 3.0])
        tgt = latent * scale + shift
        fit = tm.fit_gaussian_ot_map(latent, tgt)
        mapped = fit.apply(latent)
        metrics = tm.evaluate_map(latent, tgt, fit)
        self.assertGreater(metrics["r2_centered"], 0.98)
        self.assertGreater(metrics["cosine_centered"], 0.98)
        self.assertTrue(np.allclose(mapped.mean(axis=0), tgt.mean(axis=0), atol=1e-6))
        cov_map = np.cov(mapped, rowvar=False)
        cov_tgt = np.cov(tgt, rowvar=False)
        self.assertTrue(np.allclose(cov_map, cov_tgt, atol=5e-4))

    def test_matches_covariance_for_rotated_anisotropic_target(self):
        rng = np.random.default_rng(14)
        latent = rng.normal(size=(500, 3)) * np.array([3.0, 1.0, 0.2])
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, -1] *= -1.0
        tgt = latent @ q + np.array([0.3, -1.2, 0.7])
        fit = tm.fit_gaussian_ot_map(latent, tgt)
        mapped = fit.apply(latent)
        self.assertTrue(np.allclose(mapped.mean(axis=0), tgt.mean(axis=0), atol=1e-6))
        self.assertTrue(np.allclose(np.cov(mapped, rowvar=False), np.cov(tgt, rowvar=False), atol=5e-3))
        metrics = tm.evaluate_map(latent, tgt, fit)
        self.assertTrue(np.isfinite(metrics["r2_centered"]))
        self.assertTrue(np.isfinite(metrics["cosine_centered"]))

    def test_unpaired_permutation_invariance_and_validation(self):
        rng = np.random.default_rng(12)
        src = rng.normal(size=(120, 4))
        tgt = rng.normal(size=(120, 4)) * 1.7 + 0.2
        perm = rng.permutation(len(tgt))
        fit_a = tm.fit_gaussian_ot_map(src, tgt)
        fit_b = tm.fit_gaussian_ot_map(src, tgt[perm])
        np.testing.assert_allclose(fit_a.matrix, fit_b.matrix, atol=1e-10)
        np.testing.assert_allclose(fit_a.source_mean, fit_b.source_mean, atol=1e-12)
        with self.assertRaises(ValueError):
            tm.fit_gaussian_ot_map(np.zeros((5, 3)), np.zeros((4, 3)))
        with self.assertRaises(ValueError):
            tm.fit_gaussian_ot_map(np.zeros((1, 3)), np.zeros((1, 3)))
        with self.assertRaises(ValueError):
            fit_a.apply(np.zeros((2, 5)))


class TestSinkhorn(unittest.TestCase):
    def test_sinkhorn_plan_marginals_and_shape(self):
        rng = np.random.default_rng(13)
        src = rng.normal(size=(6, 2))
        tgt = rng.normal(size=(5, 2))
        cost = tm.squared_distance_cost(src, tgt)
        self.assertEqual(cost.shape, (6, 5))
        plan = tm.sinkhorn_plan(cost, epsilon=0.5, max_iter=200)
        self.assertEqual(plan.shape, (6, 5))
        self.assertTrue(np.all(plan >= 0))
        self.assertTrue(np.allclose(plan.sum(axis=1), np.full(6, 1.0 / 6.0), atol=1e-5))
        self.assertTrue(np.allclose(plan.sum(axis=0), np.full(5, 1.0 / 5.0), atol=1e-5))
        with self.assertRaises(ValueError):
            tm.sinkhorn_plan(np.zeros((2, 3)), epsilon=0.0)
        with self.assertRaises(ValueError):
            tm.sinkhorn_plan(np.array([[0.0, np.inf], [1.0, 2.0]]))


if __name__ == "__main__":
    unittest.main()
