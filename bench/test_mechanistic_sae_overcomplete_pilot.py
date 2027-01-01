#!/usr/bin/env python3
"""Tests for the U7 overcomplete SAE-baseline pilot (v10)."""
from __future__ import annotations

import unittest

from bench import mechanistic_sae_overcomplete_pilot as msop
from bench.big_bets.validate_result import validate_result
from bench.test_mechanistic_sae_pilot import FakePatchingBackend


class TestMechanisticSaeOvercompletePilot(unittest.TestCase):
    def test_run_pilot_small_envelope(self):
        artifacts = [
            "bench/mechanistic_sae_overcomplete_pilot.py",
            "bench/results/test_u7_v10.json",
            "bench/MECHANISTIC_PROBE_PILOT_V10.md",
        ]
        report = msop.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-sae-backend", "revision": "unit"}],
            seeds=(7,),
            backend=FakePatchingBackend(),
            layers=(18,),
            train_facts=(("France", "Paris"), ("Japan", "Tokyo")),
            test_facts=(("Italy", "Rome"), ("Spain", "Madrid")),
            sae_dict_size=32,
            sae_top_k=4,
            sae_epochs=4,
            sae_top_features=3,
            artifacts=artifacts,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U7-MECHANISTIC-PROBE")
        self.assertEqual(report["split"]["split_id"], msop.SPLIT_ID)
        self.assertEqual(msop.SPLIT_ID, "u7-mechanistic-sae-qwen-l18-overcomplete-v10")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["sae_diagnostics"]["dict_size"], 32)
        self.assertEqual(len(metrics["sae_diagnostics"]["selected_features"]), 3)
        self.assertEqual(metrics["row_count"], 7)
        self.assertEqual(report["artifacts"], artifacts)

    def test_default_dict_size_is_overcomplete(self):
        self.assertEqual(msop.DEFAULT_SAE_DICT_SIZE, 1792)
        self.assertEqual(msop.DEFAULT_SAE_DICT_MULTIPLIER, 2)


if __name__ == "__main__":
    unittest.main()
