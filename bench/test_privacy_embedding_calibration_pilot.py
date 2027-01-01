#!/usr/bin/env python3
"""Tests for the U8 v7 real-embedding calibration + defense sweep pilot."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

import numpy as np

from bench import privacy_embedding_calibration_pilot as pecp
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result
from bench.test_privacy_contextual_pilot import RuleEmbedder


class TestPrivacyEmbeddingCalibrationPilot(unittest.TestCase):
    def test_frozen_v7_threat_model_pinned(self):
        path = pecp.THREAT_MODEL_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(model["split_id"], pecp.SPLIT_ID)
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertEqual(
            model["defense_sweep"]["conditions"], list(pecp.CONDITIONS)
        )
        self.assertEqual(model["interval_validation"]["sigma"], 0.25)
        self.assertEqual(
            model["interval_validation"]["methods"],
            ["percentile", "bca", "smoothed_percentile"],
        )
        sums = (pecp.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(pecp.threat_model_sha256(), digest)

    def test_cached_embedder_matches_base_if_cached(self):
        model_dir = Path(
            os.environ.get("TMPDIR", "/data/user/0/ai.antigem/files/usr/tmp")
        ) / "smollm2_safetensors_cache"
        if not (model_dir / "model.safetensors").is_file() or not (
            model_dir / "tokenizer.json"
        ).is_file():
            self.skipTest("SmolLM2-135M cache not present")
        from bench import lifelong_memory_adversarial_pilot as lmap

        base = lmap.SmolTokenEmbedder(model_dir=model_dir)
        cached = pecp.CachedTokenEmbedder(base=base)
        texts = [
            "Case 000: an application from France was approved by the review board.",
            "Case 001: an application from Japan was denied by the review board.",
        ]
        expected = base.encode_texts(texts)
        got = cached.encode_texts(texts)
        np.testing.assert_allclose(got, expected, atol=1e-6)
        got2 = cached.encode_texts(texts)
        np.testing.assert_array_equal(got2, got)

    def test_run_pilot_small_fake_embedder_envelope(self):
        artifacts = [
            "bench/privacy_embedding_calibration_pilot.py",
            "bench/splits/u8_privacy_embedding_calibration_threat_model_v7.json",
            "bench/results/test_v7.json",
            "bench/PRIVACY_FRONTIER_PILOT_V7.md",
        ]
        report = pecp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-rule-embedder", "revision": "unit"}],
            embedder=RuleEmbedder(),
            defense_n_train=40,
            defense_n_test=24,
            defense_seeds=(7,),
            defense_bootstrap_resamples=12,
            val_reference_rows=64,
            val_replicates=3,
            val_n_train=32,
            val_n_test=16,
            val_bootstrap_resamples=8,
            artifacts=artifacts,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U8-PRIVACY-FRONTIER")
        self.assertEqual(report["split"]["split_id"], pecp.SPLIT_ID)
        self.assertEqual(report["split"]["split_sha256"], pecp.threat_model_sha256())
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        defense_rows = {row["id"]: row for row in metrics["rows"]}
        self.assertEqual(set(defense_rows), set(pecp.CONDITIONS))
        interval = metrics["interval_validation"]
        self.assertEqual(len(interval["rows"]), 3)
        self.assertIn("reference_auc", interval)
        interval_rows = {row["method"]: row for row in interval["rows"]}
        self.assertEqual(
            set(interval_rows),
            {"percentile", "bca", "smoothed_percentile"},
        )
        self.assertEqual(interval_rows["smoothed_percentile"]["sigma"], 0.25)
        for row in interval_rows.values():
            self.assertGreaterEqual(row["coverage"], 0.0)
            self.assertLessEqual(row["coverage"], 1.0)
            self.assertGreaterEqual(row["mean_ci_width"], 0.0)
        self.assertEqual(
            metrics["row_count"], len(pecp.CONDITIONS) + 3
        )
        self.assertEqual(report["artifacts"], artifacts)

    def test_validation_errors(self):
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            embedder=RuleEmbedder(),
            defense_n_train=40,
            defense_n_test=24,
            defense_seeds=(7,),
            defense_bootstrap_resamples=8,
            val_reference_rows=64,
            val_replicates=2,
            val_n_train=32,
            val_n_test=16,
            val_bootstrap_resamples=5,
        )
        with self.assertRaises(ValueError):
            pecp.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            pecp.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            pecp.run_pilot(**{**kwargs, "embedder": object()})
        with self.assertRaises(ValueError):
            pecp.run_pilot(**{**kwargs, "defense_n_train": 2})
        with self.assertRaises(ValueError):
            pecp.run_pilot(**{**kwargs, "defense_seeds": ()})
        with self.assertRaises(ValueError):
            pecp.run_pilot(**{**kwargs, "conditions": ("bogus",)})
        with self.assertRaises(ValueError):
            pecp.run_pilot(**{**kwargs, "val_replicates": 0})
        with self.assertRaises(ValueError):
            pecp.run_pilot(**{**kwargs, "val_sigma": -0.1})
        with self.assertRaises(ValueError):
            pecp.run_pilot(**{**kwargs, "val_target_coverage": 1.5})


if __name__ == "__main__":
    unittest.main()
