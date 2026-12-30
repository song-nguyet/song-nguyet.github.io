#!/usr/bin/env python3
"""Tests for the expanded U8 v5 contextual privacy threat model/runner."""
from __future__ import annotations

import json
import unittest

import numpy as np

from bench import privacy_contextual_pilot as pcp
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result
from bench.test_privacy_contextual_pilot import RuleEmbedder


class TestPrivacyContextualExpandedPilot(unittest.TestCase):
    def test_v5_threat_model_pinned_and_conditions(self):
        path = pcp.THREAT_MODEL_V5_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(model["split_id"], "u8-privacy-contextual-threat-model-v5")
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertEqual(model["data"]["n_train"], 120)
        self.assertEqual(model["data"]["n_test"], 60)
        self.assertEqual(model["bootstrap"]["resamples"], 200)
        self.assertEqual(model["coverage_check"]["replicates"], 200)
        self.assertIn("cluster_16_scrub", model["defense"]["conditions"])
        self.assertEqual(
            len(model["defense"]["conditions"]), 5
        )
        sums = (pcp.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(pcp.threat_model_sha256(path), digest)

    def test_parse_condition_supports_variants(self):
        self.assertEqual(pcp._parse_condition("raw"), ("raw", None))
        self.assertEqual(
            pcp._parse_condition("linear_erasure"), ("linear_erasure", None)
        )
        self.assertEqual(
            pcp._parse_condition("cluster_8_scrub"), ("cluster_scrub", 8)
        )
        self.assertEqual(
            pcp._parse_condition("cluster_16_scrub"), ("cluster_scrub", 16)
        )
        self.assertEqual(
            pcp._parse_condition("pca_16_truncate"), ("pca_truncate", 16)
        )
        with self.assertRaises(ValueError):
            pcp._parse_condition("unknown_condition")

    def test_run_pilot_v5_with_fake_embedder(self):
        artifacts = [
            "bench/privacy_contextual_pilot.py",
            "bench/splits/u8_privacy_contextual_threat_model_v5.json",
            "bench/results/test_v5.json",
            "bench/PRIVACY_FRONTIER_PILOT_V5.md",
        ]
        report = pcp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-rule-embedder", "revision": "unit"}],
            embedder=RuleEmbedder(),
            seeds=(7,),
            n_train=40,
            n_test=24,
            bootstrap_resamples=12,
            coverage_replicates=3,
            coverage_n_train=32,
            coverage_n_test=16,
            coverage_bootstrap_resamples=8,
            coverage_reference_rows=64,
            threat_model_path=pcp.THREAT_MODEL_V5_PATH,
            artifacts=artifacts,
        )
        self.assertEqual(report["split"]["split_id"], "u8-privacy-contextual-threat-model-v5")
        self.assertEqual(
            report["split"]["split_sha256"], pcp.threat_model_sha256(pcp.THREAT_MODEL_V5_PATH)
        )
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], 5)
        self.assertEqual(
            [row["id"] for row in metrics["rows"]],
            [
                "raw",
                "linear_erasure",
                "cluster_8_scrub",
                "cluster_16_scrub",
                "pca_16_truncate",
            ],
        )
        self.assertEqual(metrics["harness"]["conditions"], [
            "raw",
            "linear_erasure",
            "cluster_8_scrub",
            "cluster_16_scrub",
            "pca_16_truncate",
        ])
        self.assertEqual(report["artifacts"], artifacts)
        for row in metrics["rows"]:
            self.assertTrue(np.isfinite(row["utility"]))
            self.assertIn("ci95_bca", row)
            self.assertEqual(row["n_test"], 24)


if __name__ == "__main__":
    unittest.main()
