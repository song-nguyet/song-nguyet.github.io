#!/usr/bin/env python3
"""Tests for the U8 v13 non-Gaussian calibration robustness pilot."""
from __future__ import annotations

import json
import unittest

import numpy as np

from bench import privacy_calibration_nongaussian_pilot as pcnp
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result


class TestPrivacyCalibrationNongaussianPilot(unittest.TestCase):
    def test_frozen_v13_threat_model_pinned(self):
        path = pcnp.THREAT_MODEL_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            model["split_id"], "u8-privacy-calibration-nongaussian-v13"
        )
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertEqual(len(model["distributions"]), 4)
        families = {d["family"] for d in model["distributions"]}
        self.assertEqual(
            families, {"student_t", "laplace", "uniform"}
        )
        sums = (pcnp.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(pcnp.threat_model_sha256(), digest)

    def test_make_distribution_data_shapes_and_labels(self):
        for family, df in (("student_t", 3), ("laplace", None), ("uniform", None)):
            x, y, s = pcnp.make_distribution_data(
                80,
                7,
                family=family,
                df=df,
                feature_dim=7,
                coupling=0.25,
            )
            self.assertEqual(x.shape, (80, 7))
            self.assertEqual(int(np.sum(y)), 40)
            self.assertEqual(set(np.unique(s).tolist()), {0, 1})
            self.assertTrue(np.all(np.isfinite(x)))
        with self.assertRaises(ValueError):
            pcnp.make_distribution_data(80, 7, family="bogus")
        with self.assertRaises(ValueError):
            pcnp.make_distribution_data(80, 7, family="student_t", df=0)
        with self.assertRaises(ValueError):
            pcnp.make_distribution_data(80, 7, feature_dim=2)
        with self.assertRaises(ValueError):
            pcnp.make_distribution_data(7, 7)

    def test_run_pilot_small_envelope(self):
        artifacts = [
            "bench/privacy_calibration_nongaussian_pilot.py",
            "bench/splits/u8_privacy_calibration_nongaussian_threat_model_v13.json",
            "bench/results/test_v13.json",
            "bench/PRIVACY_FRONTIER_PILOT_V13.md",
        ]
        report = pcnp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-nongaussian-calibration", "revision": "v13"}],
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
        self.assertEqual(report["split"]["split_id"], pcnp.SPLIT_ID)
        self.assertEqual(report["split"]["split_sha256"], pcnp.threat_model_sha256())
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], 16)
        self.assertEqual(len(metrics["rows"]), 16)
        self.assertEqual(
            {row["distribution"] for row in metrics["rows"]},
            {
                "student_t_df3_d5_c025",
                "student_t_df5_d8_c000",
                "laplace_d5_c025",
                "uniform_d5_c025",
            },
        )
        self.assertEqual(
            {row["method"] for row in metrics["rows"]},
            set(pcnp.METHODS),
        )
        for dist, info in metrics["distributions"].items():
            self.assertIn(info["selected_floor"], (0.01, 0.05))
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
            pcnp.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            pcnp.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            pcnp.run_pilot(**{**kwargs, "replicates": 0})
        with self.assertRaises(ValueError):
            pcnp.run_pilot(**{**kwargs, "n_train": 3})
        with self.assertRaises(ValueError):
            pcnp.run_pilot(**{**kwargs, "bootstrap_resamples": 0})
        with self.assertRaises(ValueError):
            pcnp.run_pilot(**{**kwargs, "reference_rows": 3})
        with self.assertRaises(ValueError):
            pcnp.run_pilot(**{**kwargs, "floor_grid": ()})
        with self.assertRaises(ValueError):
            pcnp.run_pilot(**{**kwargs, "target_coverage": 1.5})
        with self.assertRaises(ValueError):
            pcnp.run_pilot(**{**kwargs, "tolerance": -0.1})
        with self.assertRaises(ValueError):
            pcnp.run_pilot(**{**kwargs, "sigma": -0.1})


if __name__ == "__main__":
    unittest.main()
