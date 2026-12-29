#!/usr/bin/env python3
"""Synthetic tests for the U1 information-scaling-law development scaffold."""
from __future__ import annotations

import json
import math
import unittest

from bench import scaling_law as sl
from bench.big_bets.validate_result import validate_result


class TestFormulas(unittest.TestCase):
    def test_gaussian_mi_capacity_and_rate_distortion(self):
        self.assertAlmostEqual(sl.gaussian_mutual_information_bits(0.6), -0.5 * math.log2(1 - 0.36), places=12)
        self.assertEqual(sl.gaussian_mutual_information_bits(0.0), 0.0)
        self.assertAlmostEqual(sl.gaussian_channel_capacity_bits(3.0), 1.0, places=12)
        self.assertAlmostEqual(sl.gaussian_channel_capacity_bits(0.0), 0.0, places=12)
        self.assertAlmostEqual(sl.rate_distortion_bound(0.25, 1.0), 0.0625, places=12)
        with self.assertRaises(ValueError):
            sl.gaussian_mutual_information_bits(1.0)
        with self.assertRaises(ValueError):
            sl.gaussian_channel_capacity_bits(-0.1)
        with self.assertRaises(ValueError):
            sl.rate_distortion_bound(0.0, -1.0)


class TestScalingPrediction(unittest.TestCase):
    def _rows(self, rho_values, noise=0.0):
        rng = __import__("random").Random(7)
        rows = []
        for i, rho in enumerate(rho_values):
            mi = sl.gaussian_mutual_information_bits(rho)
            y = 2.0 * mi + (rng.uniform(-noise, noise) if noise else 0.0)
            rows.append({"pair_id": f"p{i}", "rho": rho, "observed_delta_sym": y})
        return rows

    def test_fit_and_evaluate_envelope(self):
        pilot = self._rows([0.2, 0.4, 0.6, 0.7])
        heldout = self._rows([0.25, 0.45, 0.65, 0.75])
        scalar = sl.fit_mi_scalar(pilot)
        self.assertAlmostEqual(scalar, 2.0, places=9)
        report = sl.evaluate_scaling_law(
            pilot,
            heldout,
            split_id="scaling-synthetic-dev-v1",
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-scaling", "revision": "rev-1"}],
            seeds=[7],
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U1-INFORMATION-SCALING")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertAlmostEqual(report["metrics"]["fitted_scalar"], 2.0, places=9)
        self.assertLess(report["metrics"]["heldout"]["mi_scalar"]["mae"], 1e-9)
        self.assertEqual(validate_result(report), [])
        json.dumps(report, allow_nan=False)

    def test_fit_and_validation_errors(self):
        with self.assertRaises(ValueError):
            sl.fit_mi_scalar([{"pair_id": "a", "rho": 0.1, "observed_delta_sym": 1.0}])
        with self.assertRaises(ValueError):
            sl.fit_mi_scalar(self._rows([0.0, 0.0, 0.0]))
        pilot = self._rows([0.2, 0.4, 0.6])
        heldout = self._rows([0.3, 0.5])
        with self.assertRaises(ValueError):
            sl.evaluate_scaling_law(pilot, heldout, split_id="x", source_commit="bad", model_manifest=[{"id": "m"}], seeds=[0])
        with self.assertRaises(ValueError):
            sl.evaluate_scaling_law(pilot, heldout, split_id="x", source_commit="abcdef1", model_manifest=[], seeds=[0])


if __name__ == "__main__":
    unittest.main()
