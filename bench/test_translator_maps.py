#!/usr/bin/env python3
"""Synthetic tests for DRAFT-UNIVERSAL-TRANSLATOR map regimes (no model data)."""
from __future__ import annotations

import unittest

import numpy as np

from bench import relay_atlas_core as core
from bench import translator_maps as tm


def _aligned(n=40, ds=5, dt=6, seed=3):
    rng = np.random.default_rng(seed)
    src = rng.normal(size=(n, ds))
    q, _ = np.linalg.qr(rng.normal(size=(ds, dt))) if ds <= dt else (np.linalg.qr(rng.normal(size=(ds, dt)))[0], None)
    # build isometry ds->dt
    if ds <= dt:
        q, _ = np.linalg.qr(rng.normal(size=(dt, ds)))
        q = q.T
    tgt = (src @ q) * 1.3 + 0.4 + rng.normal(scale=0.001, size=(n, dt))
    return src, tgt, q


class TestTranslatorMaps(unittest.TestCase):
    def test_r2_neutral_recovers_aligned_map(self):
        src, tgt, _ = _aligned()
        fit = tm.fit_neutral_map(src[:30], tgt[:30], src[30:], tgt[30:], method="orthogonal")
        self.assertEqual(fit.metadata["regime"], "r2_neutral")
        align = core.evaluate_alignment(src[30:], tgt[30:], fit)
        self.assertGreater(align["cosine_centered"], 0.99)

    def test_r1_vocab_uses_only_selected_shared_rows(self):
        src, tgt, _ = _aligned()
        rows = list(range(0, 30))
        fit = tm.fit_vocab_map(src, tgt, shared_rows=rows, method="orthogonal")
        self.assertEqual(fit.metadata["regime"], "r1_vocab")
        self.assertEqual(fit.metadata["n_pairs"], len(rows))
        align = core.evaluate_alignment(src[30:], tgt[30:], fit)
        self.assertGreater(align["cosine_centered"], 0.99)

    def test_r3_task_map_is_explicit_regime(self):
        src, tgt, _ = _aligned()
        fit = tm.fit_task_map(src[:30], tgt[:30], src[30:], tgt[30:], method="ridge")
        self.assertEqual(fit.metadata["regime"], "r3_task")

    def test_non_finite_or_bad_shapes_raise(self):
        src, tgt, _ = _aligned()
        bad = src.copy(); bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            tm.fit_vocab_map(bad, tgt)
        with self.assertRaises(ValueError):
            tm.fit_vocab_map(src, tgt[:-1])
        with self.assertRaises(ValueError):
            tm.fit_vocab_map(src, tgt, shared_rows=[])
        with self.assertRaises(ValueError):
            tm.fit_neutral_map(src[:3], tgt[:3], src[3:], tgt[3:], method="not-a-map")
        with self.assertRaises(ValueError):
            tm.fit_random_map((0, 3), seed=1)

    def test_retention_ratio_and_zero_denominator(self):
        out = tm.retention_ratio(0.2, 0.8, 1.0)
        self.assertTrue(out["defined"])
        self.assertAlmostEqual(out["value"], 0.75)
        zero = tm.retention_ratio(0.5, 0.7, 0.5)
        self.assertFalse(zero["defined"])
        self.assertIsNone(zero["value"])
        neg = tm.retention_ratio(0.5, 0.4, 0.4)
        self.assertFalse(neg["defined"])
        with self.assertRaises(ValueError):
            tm.retention_ratio(float("nan"), 0.1, 1.0)

    def test_controls_are_deterministic(self):
        r1 = tm.fit_random_map((5, 6), seed=9)
        r2 = tm.fit_random_map((5, 7), seed=10)
        self.assertEqual(r1.matrix.shape, (5, 6))
        self.assertEqual(r1.metadata["regime"], "random_orthogonal")
        self.assertNotEqual(r1.matrix.shape, r2.matrix.shape)
        src, tgt, _ = _aligned()
        wd = tm.fit_wrong_direction_map(src, tgt)
        self.assertEqual(wd.matrix.shape, (5, 6))
        self.assertEqual(wd.metadata["regime"], "wrong_direction")


if __name__ == "__main__":
    unittest.main()
