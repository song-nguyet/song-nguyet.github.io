#!/usr/bin/env python3
"""Tests for the U8 v6 calibration/smoothed-bootstrap audit pilot."""
from __future__ import annotations

import json
import unittest

import numpy as np

from bench import privacy_calibration_pilot as pcal
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result


class TestPrivacyCalibrationPilot(unittest.TestCase):
    def test_frozen_v6_threat_model_pinned(self):
        path = pcal.THREAT_MODEL_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(model["split_id"], pcal.SPLIT_ID)
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertEqual(model["interval_methods"], list(pcal.METHODS))
        self.assertEqual(model["calibration"]["seed"], 20261230)
        self.assertEqual(model["validation"]["seed"], 20261231)
        self.assertIn(0.25, model["sigma_grid"])
        sums = (pcal.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(pcal.threat_model_sha256(), digest)

    def test_smoothed_bootstrap_samples(self):
        labels = np.array([0] * 30 + [1] * 30)
        scores = np.concatenate([
            np.linspace(0.0, 1.0, 30),
            np.linspace(2.0, 3.0, 30),
        ])
        rng = np.random.default_rng(7)
        s0 = pcal.smoothed_bootstrap_auc_samples(labels, scores, 0.0, rng, 50)
        self.assertEqual(s0.shape, (50,))
        self.assertTrue(np.all(np.isfinite(s0)))
        self.assertTrue(np.all((s0 >= 0.0) & (s0 <= 1.0)))
        s1 = pcal.smoothed_bootstrap_auc_samples(
            labels, scores, 0.5, np.random.default_rng(7), 50
        )
        self.assertGreaterEqual(float(np.mean(s0)), float(np.mean(s1)) - 1e-12)
        self.assertLess(float(np.min(s1)), 1.0)
        deterministic = pcal.smoothed_bootstrap_auc_samples(
            labels, scores, 0.5, np.random.default_rng(7), 50
        )
        np.testing.assert_allclose(s1, deterministic)

    def test_run_pilot_envelope_small(self):
        artifacts = [
            "bench/privacy_calibration_pilot.py",
            "bench/splits/u8_privacy_calibration_threat_model_v6.json",
            "bench/results/test_v6.json",
            "bench/PRIVACY_FRONTIER_PILOT_V6.md",
        ]
        report = pcal.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-gaussian-calibration", "revision": "v6"}],
            calibration_replicates=4,
            validation_replicates=4,
            bootstrap_resamples=10,
            reference_rows=128,
            sigma_grid=(0.1, 0.2, 0.3),
            target_coverage=0.9,
            artifacts=artifacts,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U8-PRIVACY-FRONTIER")
        self.assertEqual(report["split"]["split_id"], pcal.SPLIT_ID)
        self.assertEqual(report["split"]["split_sha256"], pcal.threat_model_sha256())
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], len(pcal.METHODS))
        rows = {row["method"]: row for row in metrics["rows"]}
        self.assertEqual(set(rows), set(pcal.METHODS))
        for row in rows.values():
            for key in (
                "calibration_coverage",
                "calibration_mean_width",
                "validation_coverage",
                "validation_mean_width",
            ):
                self.assertIn(key, row)
                self.assertGreaterEqual(row[key], 0.0)
        self.assertIn(metrics["selected_sigma"], (0.1, 0.2, 0.3))
        self.assertEqual(len(metrics["sigma_search"]), 3)
        self.assertIn("reference_auc", metrics)
        self.assertEqual(report["artifacts"], artifacts)

    def test_validation_errors(self):
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            calibration_replicates=2,
            validation_replicates=2,
            bootstrap_resamples=5,
            reference_rows=64,
            sigma_grid=(0.1, 0.2),
            target_coverage=0.9,
        )
        with self.assertRaises(ValueError):
            pcal.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            pcal.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            pcal.run_pilot(**{**kwargs, "calibration_replicates": 0})
        with self.assertRaises(ValueError):
            pcal.run_pilot(**{**kwargs, "bootstrap_resamples": 0})
        with self.assertRaises(ValueError):
            pcal.run_pilot(**{**kwargs, "sigma_grid": ()})
        with self.assertRaises(ValueError):
            pcal.run_pilot(**{**kwargs, "sigma_grid": (0.0, 0.2)})
        with self.assertRaises(ValueError):
            pcal.run_pilot(**{**kwargs, "target_coverage": 1.2})
        with self.assertRaises(ValueError):
            pcal.run_pilot(**{**kwargs, "reference_rows": 3})


if __name__ == "__main__":
    unittest.main()
