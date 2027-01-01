#!/usr/bin/env python3
"""Tests for the U8 v10 contextual-channel combined defense pilot."""
from __future__ import annotations

import json
import unittest

from bench import privacy_embedding_combined_defense_pilot as pecdp
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result
from bench.test_privacy_contextual_pilot import RuleEmbedder


class TestPrivacyContextualCombinedDefensePilot(unittest.TestCase):
    def test_frozen_v10_threat_model_pinned(self):
        path = pecdp.THREAT_MODEL_V10_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            model["split_id"], "u8-privacy-contextual-combined-defense-v10"
        )
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertIn(
            "final-layer contextual hidden states",
            model["embedding_channel"]["method"],
        )
        self.assertEqual(
            model["defense_sweep"]["conditions"], list(pecdp.CONDITIONS)
        )
        self.assertEqual(model["defense_sweep"]["n_train"], 120)
        self.assertEqual(model["defense_sweep"]["n_test"], 60)
        sums = (pecdp.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(pecdp.threat_model_sha256(path), digest)

    def test_run_pilot_v10_fake_embedder_envelope(self):
        artifacts = [
            "bench/privacy_embedding_combined_defense_pilot.py",
            "bench/splits/u8_privacy_contextual_combined_defense_threat_model_v10.json",
            "bench/results/test_v10.json",
            "bench/PRIVACY_FRONTIER_PILOT_V10.md",
        ]
        report = pecdp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-rule-embedder", "revision": "unit"}],
            embedder=RuleEmbedder(),
            n_train=40,
            n_test=24,
            seeds=(7,),
            bootstrap_resamples=8,
            threat_model_path=pecdp.THREAT_MODEL_V10_PATH,
            artifacts=artifacts,
        )
        self.assertEqual(
            report["split"]["split_id"],
            "u8-privacy-contextual-combined-defense-v10",
        )
        self.assertEqual(
            report["split"]["split_sha256"],
            pecdp.threat_model_sha256(pecdp.THREAT_MODEL_V10_PATH),
        )
        self.assertEqual(validate_result(report), [])
        self.assertEqual(report["metrics"]["row_count"], len(pecdp.CONDITIONS))
        self.assertEqual(
            [row["id"] for row in report["metrics"]["rows"]],
            list(pecdp.CONDITIONS),
        )
        self.assertEqual(report["artifacts"], artifacts)
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])


if __name__ == "__main__":
    unittest.main()
