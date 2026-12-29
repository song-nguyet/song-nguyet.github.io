#!/usr/bin/env python3
"""Synthetic tests for the U6 counterfactual cross-modal world-model scaffold."""
from __future__ import annotations

import json
import unittest

from bench import counterfactual_cross_modal as cm
from bench.big_bets.validate_result import validate_result


class TestCounterfactualCrossModal(unittest.TestCase):
    def test_split_deterministic_and_answers(self):
        s1 = cm.generate_counterfactual_split(seed=7, items_per_family=2)
        s2 = cm.generate_counterfactual_split(seed=7, items_per_family=2)
        s3 = cm.generate_counterfactual_split(seed=8, items_per_family=2)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertEqual(s1["schema"], cm.CROSS_MODAL_SCHEMA)
        self.assertEqual(set(s1["families"]), set(cm.CM_FAMILIES))
        self.assertEqual(len(s1["items"]), 6)
        for item in s1["items"]:
            oracle = cm.oracle_answer(item)
            self.assertTrue(cm.verify_answer(item, oracle)["passed"])
            self.assertFalse(cm.verify_answer(item, {"actions": ["U"] * 99})["passed"])

    def test_evaluate_envelope_and_baselines(self):
        split = cm.generate_counterfactual_split(seed=11, items_per_family=2)
        report = cm.evaluate_cross_modal(
            split,
            seeds=[7],
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-counterfactual", "revision": "rev-1"}],
        )
        self.assertEqual(report["study_id"], "U6-COUNTERFACTUAL-WORLD-MODEL")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertTrue(report["jepa_track_separate"])
        self.assertEqual(validate_result(report), [])
        agg = report["metrics"]["aggregate"]
        self.assertAlmostEqual(agg["oracle_latent"]["success_rate"], 1.0)
        self.assertAlmostEqual(agg["latent_relay"]["success_rate"], 1.0)
        self.assertLess(agg["text_caption"]["success_rate"], 1.0)
        self.assertEqual(agg["no_sender"]["success_rate"], 0.0)
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
