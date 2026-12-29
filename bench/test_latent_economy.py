#!/usr/bin/env python3
"""Synthetic tests for the U4 multi-agent latent-economy development scaffold."""
from __future__ import annotations

import json
import unittest

from bench import latent_economy as le
from bench.big_bets.validate_result import validate_result


class TestEconomySplit(unittest.TestCase):
    def test_split_deterministic_and_families(self):
        s1 = le.generate_economy_split(seed=7, items_per_family=2)
        s2 = le.generate_economy_split(seed=7, items_per_family=2)
        s3 = le.generate_economy_split(seed=8, items_per_family=2)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertEqual(s1["schema"], le.ECONOMY_SPLIT_SCHEMA)
        self.assertEqual(set(s1["families"]), set(le.ECONOMY_FAMILIES))
        self.assertEqual(len(s1["items"]), 6)
        for item in s1["items"]:
            self.assertGreaterEqual(len(item["sender_fragments"]), 2)
            self.assertEqual(le.verify_answer(item, le.oracle_answer(item))["passed"], True)
            self.assertEqual(le.verify_answer(item, {"value": "wrong"})["passed"], False)
        self.assertEqual(len(le.split_hash(s1)), 64)

    def test_evaluate_split_envelope_and_synergy(self):
        split = le.generate_economy_split(seed=11, items_per_family=2)
        report = le.evaluate_economy_split(
            split,
            seeds=[7],
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-economy", "revision": "rev-1"}],
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U4-LATENT-ECONOMY")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        agg = report["metrics"]["aggregate"]
        self.assertAlmostEqual(agg["latent_bus"]["success_rate"], 1.0)
        self.assertLess(agg["single_sender_0"]["success_rate"], 1.0)
        self.assertEqual(agg["random_slots"]["success_rate"], 0.0)
        self.assertEqual(agg["no_sender"]["success_rate"], 0.0)
        self.assertAlmostEqual(agg["text_concat"]["success_rate"], 1.0)
        self.assertGreater(report["metrics"]["synergy"]["latent_minus_best_single"], 0.0)
        self.assertLess(
            report["metrics"]["aggregate"]["latent_bus"]["mean_payload_bytes"],
            report["metrics"]["aggregate"]["text_concat"]["mean_payload_bytes"],
        )
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
