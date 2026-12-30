#!/usr/bin/env python3
"""Tests for the U6 counterfactual cross-modal grid-size CPU pilot."""
from __future__ import annotations

import unittest

from bench import counterfactual_cross_modal as cm
from bench import counterfactual_pilot as cp
from bench.big_bets.validate_result import validate_result


class TestCounterfactualPilot(unittest.TestCase):
    def test_grid_tasks_solvable_and_caption_baseline_harder(self):
        tasks = cp.generate_size_tasks(5, items_per_family=2)
        self.assertEqual(len(tasks), 6)
        for item in tasks:
            self.assertEqual(set(item), {"id", "family", "prompt", "caption", "spec"})
            oracle = cm.oracle_answer(item)
            self.assertTrue(cm.verify_answer(item, oracle)["passed"])

    def test_run_pilot_emits_valid_envelope(self):
        report = cp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-grid", "revision": "rev-1"}],
            seeds=[7],
            sizes=(4, 5),
            repeats=2,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U6-COUNTERFACTUAL-WORLD-MODEL")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertTrue(report["jepa_track_separate"])
        self.assertEqual(validate_result(report), [])
        rows = report["metrics"]["rows"]
        self.assertEqual(len(rows), 2 * 3)
        latent = [r for r in rows if r["mode"] == "latent_relay"]
        caption = [r for r in rows if r["mode"] == "text_caption"]
        no_sender = [r for r in rows if r["mode"] == "no_sender"]
        self.assertTrue(all(r["success_rate"] == 1.0 for r in latent))
        self.assertTrue(all(r["success_rate"] < 1.0 for r in caption))
        self.assertTrue(all(r["success_rate"] == 0.0 for r in no_sender))
        self.assertTrue(all(r["median_ms_per_item"] > 0.0 for r in rows))
        self.assertTrue(all(r["peak_python_bytes"] > 0 for r in rows))

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            cp.run_pilot(source_commit="bad", model_manifest=[{"id": "m"}], seeds=[7])
        with self.assertRaises(ValueError):
            cp.run_pilot(source_commit="abcdef1", model_manifest=[], seeds=[7])
        with self.assertRaises(ValueError):
            cp.run_pilot(source_commit="abcdef1", model_manifest=[{"id": "m"}], seeds=[7], sizes=(3,))
        with self.assertRaises(ValueError):
            cp.run_pilot(source_commit="abcdef1", model_manifest=[{"id": "m"}], seeds=[7], repeats=0)


if __name__ == "__main__":
    unittest.main()
