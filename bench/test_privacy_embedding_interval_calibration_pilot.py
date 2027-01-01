#!/usr/bin/env python3
"""Tests for the U8 v8 channel-specific interval calibration pilot."""
from __future__ import annotations

import json
import unittest

import numpy as np

from bench import privacy_embedding_interval_calibration_pilot as peicp
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result
from bench.test_privacy_contextual_pilot import RuleEmbedder


class TestPrivacyEmbeddingIntervalCalibrationPilot(unittest.TestCase):
    def test_frozen_v8_threat_model_pinned(self):
        path = peicp.THREAT_MODEL_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(model["split_id"], peicp.SPLIT_ID)
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertEqual(
            model["interval_methods"], list(peicp.METHODS)
        )
        self.assertEqual(
            model["min_halfwidth_percentile"]["target_coverage"], 0.95
        )
        self.assertIn(
            0.015, model["min_halfwidth_percentile"]["floor_grid"]
        )
        sums = (peicp.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(peicp.threat_model_sha256(), digest)

    def test_expand_interval_floor(self):
        lo, hi = peicp.expand_interval(0.99, 0.989, 0.9995, 0.015)
        self.assertAlmostEqual(lo, 0.975)
        self.assertAlmostEqual(hi, 1.0)
        lo2, hi2 = peicp.expand_interval(0.8, 0.75, 0.85, 0.02)
        self.assertAlmostEqual(lo2, 0.75)
        self.assertAlmostEqual(hi2, 0.85)
        lo3, hi3 = peicp.expand_interval(0.5, 0.4, 0.55, 0.02)
        self.assertAlmostEqual(lo3, 0.4)
        self.assertAlmostEqual(hi3, 0.6)

    def test_run_pilot_small_fake_embedder_envelope(self):
        artifacts = [
            "bench/privacy_embedding_interval_calibration_pilot.py",
            "bench/splits/u8_privacy_embedding_interval_calibration_threat_model_v8.json",
            "bench/results/test_v8.json",
            "bench/PRIVACY_FRONTIER_PILOT_V8.md",
        ]
        report = peicp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-rule-embedder", "revision": "unit"}],
            embedder=RuleEmbedder(),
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
        self.assertEqual(report["split"]["split_id"], peicp.SPLIT_ID)
        self.assertEqual(report["split"]["split_sha256"], peicp.threat_model_sha256())
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], len(peicp.METHODS))
        rows = {row["method"]: row for row in metrics["rows"]}
        self.assertEqual(set(rows), set(peicp.METHODS))
        for row in rows.values():
            for key in (
                "calibration_coverage",
                "calibration_mean_width",
                "validation_coverage",
                "validation_mean_width",
            ):
                self.assertIn(key, row)
                self.assertGreaterEqual(row[key], 0.0)
        self.assertIn(metrics["selected_floor"], (0.01, 0.05))
        self.assertEqual(metrics["rows"][-1]["method"], "min_halfwidth_percentile")
        self.assertEqual(
            metrics["rows"][-1]["floor"], metrics["selected_floor"]
        )
        self.assertEqual(len(metrics["floor_search"]), 2)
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
            floor_grid=(0.01,),
            target_coverage=0.9,
            tolerance=0.05,
            sigma=0.25,
        )
        with self.assertRaises(ValueError):
            peicp.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            peicp.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            peicp.run_pilot(**{**kwargs, "embedder": object()})
        with self.assertRaises(ValueError):
            peicp.run_pilot(**{**kwargs, "replicates": 0})
        with self.assertRaises(ValueError):
            peicp.run_pilot(**{**kwargs, "n_train": 3})
        with self.assertRaises(ValueError):
            peicp.run_pilot(**{**kwargs, "bootstrap_resamples": 0})
        with self.assertRaises(ValueError):
            peicp.run_pilot(**{**kwargs, "floor_grid": ()})
        with self.assertRaises(ValueError):
            peicp.run_pilot(**{**kwargs, "floor_grid": (-0.01,)})
        with self.assertRaises(ValueError):
            peicp.run_pilot(**{**kwargs, "sigma": -0.1})
        with self.assertRaises(ValueError):
            peicp.run_pilot(**{**kwargs, "target_coverage": 1.5})
        with self.assertRaises(ValueError):
            peicp.run_pilot(**{**kwargs, "tolerance": -0.1})


if __name__ == "__main__":
    unittest.main()
