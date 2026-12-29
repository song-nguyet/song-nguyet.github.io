#!/usr/bin/env python3
"""Synthetic tests for the U2 geometry-probe development scaffold."""
from __future__ import annotations

import json
import unittest

import numpy as np

from bench import geometry_probe as gp
from bench.big_bets.validate_result import validate_result


class TestGeometryMetrics(unittest.TestCase):
    def test_isotropic_and_rank_deficient_metrics(self):
        rng = np.random.default_rng(7)
        iso = rng.normal(size=(500, 4))
        metrics = gp.compute_geometry(iso, iso)
        self.assertGreater(metrics["source_participation_ratio"], 3.5)
        self.assertLess(metrics["source_anisotropy"], 2.0)
        self.assertGreater(metrics["source_fisher_trace"], 0.0)
        self.assertAlmostEqual(metrics["source_participation_ratio"], metrics["target_participation_ratio"], places=6)
        self.assertGreater(metrics["mean_canonical_correlation"], 0.99)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))

        latent = rng.normal(size=(400, 2))
        embed = latent @ np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])
        low = gp.compute_geometry(embed, embed)
        self.assertGreater(low["source_participation_ratio"], 1.7)
        self.assertLess(low["source_participation_ratio"], 2.3)
        self.assertLess(low["source_fisher_trace"], metrics["source_fisher_trace"] * 20)

    def test_geometry_validation(self):
        with self.assertRaises(ValueError):
            gp.compute_geometry(np.zeros((5, 3)), np.zeros((4, 3)))
        with self.assertRaises(ValueError):
            gp.compute_geometry(np.array([[1.0, np.nan]]), np.array([[1.0, 2.0]]))


class TestGeometryPrediction(unittest.TestCase):
    def test_leave_one_out_prediction_beats_constant(self):
        rows = [
            {"cell_id": f"c{i}", "features": {"linear": float(i), "noise": float((i * 7) % 3)}, "outcome": 2.0 * i + 1.0}
            for i in range(6)
        ]
        out = gp.evaluate_feature_predictions(rows)
        self.assertEqual(out["n"], 6)
        self.assertLess(out["features"]["linear"]["mae"], 1e-8)
        self.assertGreater(out["features"]["linear"]["spearman_rho"], 0.99)
        self.assertIn("multivariate_linear", out)
        with self.assertRaises(ValueError):
            gp.evaluate_feature_predictions(rows[:2])

    def test_multivariate_requires_enough_cells(self):
        rows = [
            {"cell_id": f"c{i}", "features": {"a": float(i), "b": float(i * i), "c": float((i * 3) % 5)}, "outcome": float(i + 1)}
            for i in range(4)
        ]
        out = gp.evaluate_feature_predictions(rows)
        self.assertEqual(out["multivariate_linear"]["status"], "insufficient_cells")
        self.assertIn("required_cells", out["multivariate_linear"])
        self.assertEqual(out["multivariate_linear"]["required_cells"], 5)
        self.assertIn("a", out["features"])

    def test_run_geometry_probe_emits_valid_envelope(self):
        rng = np.random.default_rng(3)
        cells = []
        for i in range(4):
            src = rng.normal(size=(30, 3))
            tgt = src @ np.eye(3) + 0.1 * rng.normal(size=(30, 3))
            cells.append({"cell_id": f"cell-{i}", "source": src, "target": tgt, "outcome": 0.1 * (i + 1)})
        report = gp.run_geometry_probe(
            cells,
            split_id="geometry-synthetic-dev-v1",
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-geometry", "revision": "rev-1"}],
            seeds=[7],
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U2-GEOMETRY-PROBE")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(report["metrics"]["row_count"], 4)
        self.assertEqual(len(report["metrics"]["rows"]), 4)
        self.assertEqual(validate_result(report), [])
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
