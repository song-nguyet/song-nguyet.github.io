"""Tests for the DRAFT-INFO-THEORY formal definitions and pilot scalar prediction envelope."""
from __future__ import annotations

import math
import unittest

from bench import info_theory as it
from bench.big_bets import validate_result


class TestInfoTheoryFormulas(unittest.TestCase):
    def test_gaussian_mi_capacity_and_rate_distortion(self):
        self.assertEqual(it.gaussian_mutual_information(0.0), 0.0)
        self.assertAlmostEqual(it.gaussian_mutual_information(0.5), -0.5 * math.log2(1 - 0.25))
        with self.assertRaises(ValueError):
            it.gaussian_mutual_information(1.0)
        with self.assertRaises(ValueError):
            it.gaussian_mutual_information(1.2)
        self.assertEqual(it.gaussian_channel_capacity(0.0), 0.0)
        self.assertAlmostEqual(it.gaussian_channel_capacity(1.0), 0.5)
        with self.assertRaises(ValueError):
            it.gaussian_channel_capacity(-0.1)
        self.assertAlmostEqual(it.rate_distortion_bound(1.0, 1.0), 0.25)
        self.assertAlmostEqual(it.rate_distortion_bound(0.0, 2.0), 2.0)
        with self.assertRaises(ValueError):
            it.rate_distortion_bound(-1.0, 1.0)

    def test_fit_pilot_scalar_rejects_degenerate_inputs(self):
        records = [
            {"pair_id": "p1", "rho": 0.2, "observed_delta_sym": 0.1},
            {"pair_id": "p2", "rho": 0.5, "observed_delta_sym": 0.3},
        ]
        scalar = it.fit_pilot_scalar(records)
        self.assertTrue(math.isfinite(scalar))
        with self.assertRaises(ValueError):
            it.fit_pilot_scalar([{"pair_id": "p", "rho": 0.0, "observed_delta_sym": 0.0}])
        with self.assertRaises(ValueError):
            it.fit_pilot_scalar(records[:1])


class TestInfoTheoryPrediction(unittest.TestCase):
    def _records(self, rhos, scale=2.0):
        return [
            {"pair_id": f"p{i}", "rho": r, "observed_delta_sym": scale * it.gaussian_mutual_information(r)}
            for i, r in enumerate(rhos)
        ]

    def test_info_prediction_beats_baselines_on_synthetic_heldout(self):
        pilot = self._records([0.2, 0.4, 0.6, 0.8], scale=2.0)
        heldout = self._records([0.15, 0.35, 0.55, 0.75, 0.9], scale=2.0)
        report = it.evaluate_info_theory(
            pilot,
            heldout,
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-pair", "revision": "synthetic"}],
            seeds=[0],
        )
        self.assertEqual(report["schema_version"], it.RESULT_ENVELOPE_SCHEMA)
        self.assertEqual(report["study_id"], "DRAFT-INFO-THEORY")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result.validate_result(report), [])
        self.assertAlmostEqual(report["metrics"]["fitted_scalar"], 2.0, places=9)
        held = report["metrics"]["heldout"]
        self.assertLess(held["info_prediction"]["mae"], 1e-9)
        self.assertAlmostEqual(held["info_prediction"]["spearman_rho"], 1.0)
        self.assertGreater(held["linear_interpolation"]["mae"], held["info_prediction"]["mae"])
        self.assertGreater(held["cosine_identity"]["mae"], held["info_prediction"]["mae"])
        self.assertEqual(len(report["metrics"]["rows"]), len(heldout))
        self.assertIn("constant_baseline_mae", held["info_prediction"])

    def test_heldout_validation_errors(self):
        pilot = self._records([0.2, 0.5], scale=1.0)
        with self.assertRaises(ValueError):
            it.evaluate_info_theory(
                pilot,
                [{"pair_id": "bad", "rho": 1.0, "observed_delta_sym": 0.1}],
                source_commit="abcdef1",
                model_manifest=[{"id": "m", "revision": "r"}],
                seeds=[0],
            )
        with self.assertRaises(ValueError):
            it.evaluate_info_theory(
                pilot,
                pilot,
                source_commit="abcdef1",
                model_manifest=[],
                seeds=[0],
            )


if __name__ == "__main__":
    unittest.main()
