#!/usr/bin/env python3
"""Tests for the U8 synthetic leakage/utility/detectability pilot runner."""
from __future__ import annotations

import unittest

from bench import privacy_pilot as pp
from bench.big_bets.validate_result import validate_result


class TestPrivacyPilot(unittest.TestCase):
    def test_sweep_builds_valid_envelope_with_tradeoff(self):
        report = pp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-channel", "revision": "rev-1"}],
            seeds=[7],
            strengths=(0.0, 0.5, 0.9, 1.0),
            n_train=80,
            n_test=40,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U8-PRIVACY-FRONTIER")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        rows = {r["id"]: r for r in report["metrics"]["rows"]}
        self.assertEqual(set(rows), {"defense_0.00", "defense_0.50", "defense_0.90", "defense_1.00"})
        self.assertGreater(rows["defense_0.00"]["leakage_auc"], 0.85)
        self.assertLess(rows["defense_1.00"]["leakage_auc"], 0.70)
        self.assertLess(rows["defense_1.00"]["leakage_auc"], rows["defense_0.50"]["leakage_auc"])
        for row in rows.values():
            self.assertGreater(row["utility"], 0.75)
        self.assertGreaterEqual(len(report["metrics"]["frontier"]), 1)
        self.assertIn("harness", report["metrics"])

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            pp.run_pilot(source_commit="bad", model_manifest=[{"id": "m"}], seeds=[7])
        with self.assertRaises(ValueError):
            pp.run_pilot(source_commit="abcdef1", model_manifest=[], seeds=[7])
        with self.assertRaises(ValueError):
            pp.run_pilot(source_commit="abcdef1", model_manifest=[{"id": "m"}], seeds=[7], strengths=())
        with self.assertRaises(ValueError):
            pp.run_pilot(source_commit="abcdef1", model_manifest=[{"id": "m"}], seeds=[7], n_train=2)


if __name__ == "__main__":
    unittest.main()
