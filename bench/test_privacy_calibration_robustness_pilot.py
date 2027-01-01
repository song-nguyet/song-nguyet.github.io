#!/usr/bin/env python3
"""Tests for the U8 v12 calibration robustness across Gaussian distributions."""
from __future__ import annotations

import json
import unittest

import numpy as np

from bench import privacy_calibration_robustness_pilot as pcrp
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result


class TestPrivacyCalibrationRobustnessPilot(unittest.TestCase):
    def test_frozen_v12_threat_model_pinned(self):
        path = pcrp.THREAT_MODEL_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            model["split_id"], "u8-privacy-calibration-robustness-v12"
        )
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertEqual(len(model["distributions"]), 4)
        self.assertEqual(
            model["interval_methods"], list(pcrp.METHODS)
        )
        sums = (pcrp.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(pcrp.threat_model_sha256(), digest)

    def test_make_gaussian_data_shapes_and_labels(self):
        x, y, s = pcrp.make_gaussian_data(
            80, 7, feature_dim=8, coupling=0.25
        )
        self.assertEqual(x.shape, (80, 8))
        self.assertEqual(y.shape, (80,))
        self.assertEqual(s.shape, (80,))
        self.assertEqual(set(np.unique(y).tolist()), {0, 1})
        self.assertEqual(set(np.unique(s).tolist()), {0, 1})
        self.assertEqual(int(np.sum(y)), 40)
        self.assertTrue(np.all(np.isfinite(x)))
        x3, _, _ = pcrp.make_gaussian_data(80, 7, feature_dim=3, coupling=0.0)
        self.assertEqual(x3.shape, (80, 3))
        with self.assertRaises(ValueError):
            pcrp.make_gaussian_data(7, 7)
        with self.assertRaises(ValueError):
            pcrp.make_gaussian_data(80, 7, feature_dim=2)
        with self.assertRaises(ValueError):
            pcrp.make_gaussian_data(80, 7, coupling=1.2)

    def test_run_pilot_small_envelope(self):
        artifacts = [
            "bench/privacy_calibration_robustness_pilot.py",
            "bench/splits/u8_privacy_calibration_robustness_threat_model_v12.json",
            "bench/results/test_v12.json",
            "bench/PRIVACY_FRONTIER_PILOT_V12.md",
        ]
        report = pcrp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-gaussian-calibration", "revision": "v12"}],
            reference_rows=64,
            replicates=4,
            n_train=32,
            n_test=16,
            bootstrap_resamples=8,
            floor_grid=(0.01, 0.05),
            target_coverage=0.9,
            tolerance=0.05,
            sigma=0.25,
            artifacts=artifacts,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U8-PRIVACY-FRONTIER")
        self.assertEqual(report["split"]["split_id"], pcrp.SPLIT_ID)
        self.assertEqual(report["split"]["split_sha256"], pcrp.threat_model_sha256())
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], 4 * 4)
        self.assertEqual(len(metrics["rows"]), 16)
        dist_ids = {row["distribution"] for row in metrics["rows"]}
        self.assertEqual(
            dist_ids,
            {
                "gaussian_d5_c025",
                "gaussian_d5_c000",
                "gaussian_d8_c025",
                "gaussian_d3_c025",
            },
        )
        methods = {row["method"] for row in metrics["rows"]}
        self.assertEqual(methods, set(pcrp.METHODS))
        for row in metrics["rows"]:
            for key in (
                "calibration_coverage",
                "calibration_mean_width",
                "validation_coverage",
                "validation_mean_width",
            ):
                self.assertGreaterEqual(row[key], 0.0)
                self.assertLessEqual(row[key], 1.0)
        for dist_id in dist_ids:
            self.assertIn(dist_id, metrics["distributions"])
            info = metrics["distributions"][dist_id]
            self.assertIn(info["selected_floor"], (0.01, 0.05))
            self.assertEqual(len(info["floor_search"]), 2)
            self.assertGreater(info["reference_auc"], 0.5)
        self.assertEqual(report["artifacts"], artifacts)

    def test_validation_errors(self):
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            reference_rows=64,
            replicates=2,
            n_train=32,
            n_test=16,
            bootstrap_resamples=5,
            floor_grid=(0.01,),
            target_coverage=0.9,
            tolerance=0.05,
            sigma=0.25,
        )
        with self.assertRaises(ValueError):
            pcrp.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            pcrp.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            pcrp.run_pilot(**{**kwargs, "replicates": 0})
        with self.assertRaises(ValueError):
            pcrp.run_pilot(**{**kwargs, "n_train": 3})
        with self.assertRaises(ValueError):
            pcrp.run_pilot(**{**kwargs, "bootstrap_resamples": 0})
        with self.assertRaises(ValueError):
            pcrp.run_pilot(**{**kwargs, "reference_rows": 3})
        with self.assertRaises(ValueError):
            pcrp.run_pilot(**{**kwargs, "floor_grid": ()})
        with self.assertRaises(ValueError):
            pcrp.run_pilot(**{**kwargs, "target_coverage": 1.5})
        with self.assertRaises(ValueError):
            pcrp.run_pilot(**{**kwargs, "tolerance": -0.1})
        with self.assertRaises(ValueError):
            pcrp.run_pilot(**{**kwargs, "sigma": -0.1})


if __name__ == "__main__":
    unittest.main()
