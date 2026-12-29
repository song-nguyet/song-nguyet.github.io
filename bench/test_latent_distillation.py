#!/usr/bin/env python3
"""Synthetic tests for the U9 latent distillation / recurrent latent reasoning scaffold."""
from __future__ import annotations

import json
import unittest

from bench import latent_distillation as ld
from bench.big_bets.validate_result import validate_result


class TestLatentDistillation(unittest.TestCase):
    def test_split_deterministic_and_oracle(self):
        s1 = ld.generate_distillation_split(seed=7, items_per_family=2)
        s2 = ld.generate_distillation_split(seed=7, items_per_family=2)
        s3 = ld.generate_distillation_split(seed=8, items_per_family=2)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertEqual(s1["schema"], ld.DISTILLATION_SPLIT_SCHEMA)
        self.assertEqual(set(s1["families"]), set(ld.DISTILLATION_FAMILIES))
        self.assertEqual(len(s1["items"]), 6)
        for item in s1["items"]:
            self.assertTrue(ld.verify_answer(item, ld.oracle_answer(item))["passed"])
            self.assertFalse(ld.verify_answer(item, {"value": -999999})["passed"])

    def test_evaluate_envelope_and_controls(self):
        split = ld.generate_distillation_split(seed=11, items_per_family=2)
        report = ld.evaluate_distillation(
            split,
            seeds=[7],
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-distillation", "revision": "rev-1"}],
        )
        self.assertEqual(report["study_id"], "U9-LATENT-DISTILLATION")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        agg = report["metrics"]["aggregate"]
        self.assertAlmostEqual(agg["latent_trace"]["success_rate"], 1.0)
        self.assertLess(agg["shallow_latent"]["success_rate"], 1.0)
        self.assertEqual(agg["no_trace"]["success_rate"], 0.0)
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
