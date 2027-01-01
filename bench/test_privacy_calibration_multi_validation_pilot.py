#!/usr/bin/env python3
"""Tests for the U8 v18 multi-validation-seed pooled calibration selection pilot."""
from __future__ import annotations

import json
import unittest

from bench import privacy_calibration_multi_validation_pilot as pcmv
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result
from bench.test_privacy_contextual_pilot import RuleEmbedder


class TestPrivacyCalibrationMultiValidationPilot(unittest.TestCase):
    def test_frozen_v18_threat_model_pinned(self):
        path = pcmv.THREAT_MODEL_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            model["split_id"], "u8-privacy-calibration-multi-validation-v18"
        )
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertEqual(len(model["channels"]), 8)
        self.assertEqual(
            [r["id"] for r in model["selection_rules"]],
            ["tolerant_0.01", "strict_0.00", "pooled_strict_0.00"],
        )
        self.assertEqual(
            model["replicates"]["calibration_seeds"], [20270101, 20270103]
        )
        self.assertEqual(
            model["replicates"]["validation_seeds"],
            [20270102, 20270104, 20270105, 20270106],
        )
        sums = (pcmv.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(pcmv.threat_model_sha256(), digest)

    def test_run_pilot_small_envelope(self):
        artifacts = [
            "bench/privacy_calibration_multi_validation_pilot.py",
            "bench/splits/u8_privacy_calibration_multi_validation_threat_model_v18.json",
            "bench/results/test_v18.json",
            "bench/PRIVACY_FRONTIER_PILOT_V18.md",
        ]
        report = pcmv.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "multi-validation-channels", "revision": "v18"}],
            embedder=RuleEmbedder(),
            reference_rows=64,
            replicates=4,
            n_train=32,
            n_test=16,
            bootstrap_resamples=8,
            validation_seeds=(20270102, 20270104),
            floor_grid=(0.01, 0.05),
            target_coverage=0.9,
            artifacts=artifacts,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U8-PRIVACY-FRONTIER")
        self.assertEqual(report["split"]["split_id"], pcmv.SPLIT_ID)
        self.assertEqual(report["split"]["split_sha256"], pcmv.threat_model_sha256())
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], 24)
        self.assertEqual(len(metrics["rows"]), 24)
        for row in metrics["rows"]:
            self.assertIn(row["rule"], {"tolerant_0.01", "strict_0.00", "pooled_strict_0.00"})
            self.assertIn(row["selected_floor"], (0.01, 0.05))
            self.assertEqual(len(row["validation_coverages"]), 2)
            self.assertEqual(len(row["validation_widths"]), 2)
            self.assertGreaterEqual(row["validation_mean_coverage"], 0.0)
            self.assertLessEqual(row["validation_mean_coverage"], 1.0)
            self.assertIn(row["validation_seeds_met"], (0, 1, 2))
        self.assertIn("real_mean_token_embedding", metrics["channels"])
        self.assertEqual(metrics["validation_seeds"], [20270102, 20270104])
        self.assertEqual(report["artifacts"], artifacts)

    def test_validation_errors(self):
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            embedder=RuleEmbedder(),
            reference_rows=64,
            replicates=2,
            n_train=32,
            n_test=16,
            bootstrap_resamples=5,
            validation_seeds=(20270102, 20270104),
            floor_grid=(0.01,),
            target_coverage=0.9,
        )
        with self.assertRaises(ValueError):
            pcmv.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            pcmv.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            pcmv.run_pilot(**{**kwargs, "embedder": object()})
        with self.assertRaises(ValueError):
            pcmv.run_pilot(**{**kwargs, "replicates": 0})
        with self.assertRaises(ValueError):
            pcmv.run_pilot(**{**kwargs, "n_train": 3})
        with self.assertRaises(ValueError):
            pcmv.run_pilot(**{**kwargs, "bootstrap_resamples": 0})
        with self.assertRaises(ValueError):
            pcmv.run_pilot(**{**kwargs, "reference_rows": 3})
        with self.assertRaises(ValueError):
            pcmv.run_pilot(**{**kwargs, "floor_grid": ()})
        with self.assertRaises(ValueError):
            pcmv.run_pilot(**{**kwargs, "target_coverage": 1.5})
        with self.assertRaises(ValueError):
            pcmv.run_pilot(**{**kwargs, "selection_rules": ()})
        with self.assertRaises(ValueError):
            pcmv.run_pilot(**{**kwargs, "validation_seeds": ()})
        with self.assertRaises(ValueError):
            pcmv.run_pilot(**{**kwargs, "channels": ()})


if __name__ == "__main__":
    unittest.main()
