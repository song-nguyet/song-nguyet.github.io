#!/usr/bin/env python3
"""Tests for the U8 v15 strict selection on real embedding channel."""
from __future__ import annotations

import json
import unittest

from bench import privacy_embedding_strict_selection_pilot as pessp
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result
from bench.test_privacy_contextual_pilot import RuleEmbedder


class TestPrivacyEmbeddingStrictSelectionPilot(unittest.TestCase):
    def test_frozen_v15_threat_model_pinned(self):
        path = pessp.THREAT_MODEL_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            model["split_id"], "u8-privacy-embedding-strict-selection-v15"
        )
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertEqual(
            [r["id"] for r in model["selection_rules"]],
            ["tolerant_0.01", "strict_0.00"],
        )
        sums = (pessp.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(pessp.threat_model_sha256(), digest)

    def test_run_pilot_small_envelope(self):
        artifacts = [
            "bench/privacy_embedding_strict_selection_pilot.py",
            "bench/splits/u8_privacy_embedding_strict_selection_threat_model_v15.json",
            "bench/results/test_v15.json",
            "bench/PRIVACY_FRONTIER_PILOT_V15.md",
        ]
        report = pessp.run_pilot(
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
            artifacts=artifacts,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U8-PRIVACY-FRONTIER")
        self.assertEqual(report["split"]["split_id"], pessp.SPLIT_ID)
        self.assertEqual(report["split"]["split_sha256"], pessp.threat_model_sha256())
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], 2)
        rows = {row["rule"]: row for row in metrics["rows"]}
        self.assertEqual(set(rows), {"tolerant_0.01", "strict_0.00"})
        for row in rows.values():
            self.assertIn(row["selected_floor"], (0.01, 0.05))
            self.assertGreaterEqual(row["validation_coverage"], 0.0)
            self.assertLessEqual(row["validation_coverage"], 1.0)
        self.assertIn("reference_auc", metrics)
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
        )
        with self.assertRaises(ValueError):
            pessp.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            pessp.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            pessp.run_pilot(**{**kwargs, "embedder": object()})
        with self.assertRaises(ValueError):
            pessp.run_pilot(**{**kwargs, "replicates": 0})
        with self.assertRaises(ValueError):
            pessp.run_pilot(**{**kwargs, "n_train": 3})
        with self.assertRaises(ValueError):
            pessp.run_pilot(**{**kwargs, "bootstrap_resamples": 0})
        with self.assertRaises(ValueError):
            pessp.run_pilot(**{**kwargs, "reference_rows": 3})
        with self.assertRaises(ValueError):
            pessp.run_pilot(**{**kwargs, "floor_grid": ()})
        with self.assertRaises(ValueError):
            pessp.run_pilot(**{**kwargs, "target_coverage": 1.5})


if __name__ == "__main__":
    unittest.main()
