#!/usr/bin/env python3
"""Tests for the U8 v19 expanded calibration-seed pooling pilot."""
from __future__ import annotations

import json
import unittest

from bench import privacy_calibration_expanded_pooling_pilot as pcep
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result
from bench.test_privacy_contextual_pilot import RuleEmbedder


class TestPrivacyCalibrationExpandedPoolingPilot(unittest.TestCase):
    def test_frozen_v19_threat_model_pinned(self):
        path = pcep.THREAT_MODEL_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            model["split_id"], "u8-privacy-calibration-expanded-pooling-v19"
        )
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertEqual(len(model["channels"]), 8)
        self.assertEqual(
            [r["id"] for r in model["selection_rules"]],
            [
                "tolerant_0.01",
                "strict_0.00",
                "pooled_2seed_strict",
                "pooled_6seed_strict",
            ],
        )
        self.assertEqual(
            model["replicates"]["calibration_seeds"],
            [20270101, 20270103, 20270111, 20270112, 20270113, 20270114],
        )
        self.assertEqual(
            model["replicates"]["validation_seeds"],
            [20270115, 20270116, 20270117, 20270118],
        )
        sums = (pcep.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(pcep.threat_model_sha256(), digest)

    def test_run_pilot_small_envelope(self):
        artifacts = [
            "bench/privacy_calibration_expanded_pooling_pilot.py",
            "bench/splits/u8_privacy_calibration_expanded_pooling_threat_model_v19.json",
            "bench/results/test_v19.json",
            "bench/PRIVACY_FRONTIER_PILOT_V19.md",
        ]
        report = pcep.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "expanded-pooling-channels", "revision": "v19"}],
            embedder=RuleEmbedder(),
            reference_rows=64,
            replicates=4,
            n_train=32,
            n_test=16,
            bootstrap_resamples=8,
            validation_seeds=(20270115, 20270116),
            floor_grid=(0.01, 0.05),
            target_coverage=0.9,
            artifacts=artifacts,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U8-PRIVACY-FRONTIER")
        self.assertEqual(report["split"]["split_id"], pcep.SPLIT_ID)
        self.assertEqual(report["split"]["split_sha256"], pcep.threat_model_sha256())
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], 32)
        self.assertEqual(len(metrics["rows"]), 32)
        rules = {
            "tolerant_0.01",
            "strict_0.00",
            "pooled_2seed_strict",
            "pooled_6seed_strict",
        }
        self.assertEqual({row["rule"] for row in metrics["rows"]}, rules)
        for row in metrics["rows"]:
            self.assertIn(row["selected_floor"], (0.01, 0.05))
            self.assertEqual(len(row["validation_coverages"]), 2)
            self.assertEqual(len(row["validation_widths"]), 2)
            self.assertIn(row["validation_seeds_met"], (0, 1, 2))
            self.assertGreaterEqual(row["calibration_coverage"], 0.0)
            self.assertLessEqual(row["calibration_coverage"], 1.0)
        self.assertIn("real_mean_token_embedding", metrics["channels"])
        self.assertEqual(metrics["validation_seeds"], [20270115, 20270116])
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
            validation_seeds=(20270115, 20270116),
            floor_grid=(0.01,),
            target_coverage=0.9,
        )
        with self.assertRaises(ValueError):
            pcep.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            pcep.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            pcep.run_pilot(**{**kwargs, "embedder": object()})
        with self.assertRaises(ValueError):
            pcep.run_pilot(**{**kwargs, "replicates": 0})
        with self.assertRaises(ValueError):
            pcep.run_pilot(**{**kwargs, "n_train": 3})
        with self.assertRaises(ValueError):
            pcep.run_pilot(**{**kwargs, "bootstrap_resamples": 0})
        with self.assertRaises(ValueError):
            pcep.run_pilot(**{**kwargs, "reference_rows": 3})
        with self.assertRaises(ValueError):
            pcep.run_pilot(**{**kwargs, "floor_grid": ()})
        with self.assertRaises(ValueError):
            pcep.run_pilot(**{**kwargs, "target_coverage": 1.5})
        with self.assertRaises(ValueError):
            pcep.run_pilot(**{**kwargs, "selection_rules": ()})
        with self.assertRaises(ValueError):
            pcep.run_pilot(**{**kwargs, "validation_seeds": ()})
        with self.assertRaises(ValueError):
            pcep.run_pilot(**{**kwargs, "channels": ()})
        with self.assertRaises(ValueError):
            pcep.run_pilot(**{**kwargs, "calibration_seeds": (20270101,)})


if __name__ == "__main__":
    unittest.main()
