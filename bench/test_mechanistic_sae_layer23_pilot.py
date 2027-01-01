#!/usr/bin/env python3
"""Tests for the U7 Qwen layer-23 SAE-baseline pilot (v11)."""
from __future__ import annotations

import unittest

from bench import mechanistic_sae_layer23_pilot as msl23
from bench.big_bets.validate_result import validate_result
from bench.test_mechanistic_sae_pilot import FakePatchingBackend


class TestMechanisticSaeLayer23Pilot(unittest.TestCase):
    def test_run_pilot_small_envelope(self):
        artifacts = [
            "bench/mechanistic_sae_layer23_pilot.py",
            "bench/results/test_u7_v11.json",
            "bench/MECHANISTIC_PROBE_PILOT_V11.md",
        ]
        report = msl23.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-sae-backend", "revision": "unit"}],
            seeds=(7,),
            backend=FakePatchingBackend(),
            layers=(23,),
            train_facts=(("France", "Paris"), ("Japan", "Tokyo")),
            test_facts=(("Italy", "Rome"), ("Spain", "Madrid")),
            sae_dict_size=16,
            sae_top_k=4,
            sae_epochs=4,
            sae_top_features=3,
            artifacts=artifacts,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U7-MECHANISTIC-PROBE")
        self.assertEqual(report["split"]["split_id"], msl23.SPLIT_ID)
        self.assertEqual(
            msl23.SPLIT_ID, "u7-mechanistic-sae-qwen-l23-v11"
        )
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["layers"], [23])
        self.assertEqual(metrics["component_layer_index"], 23)
        self.assertEqual(metrics["row_count"], 7)
        self.assertEqual(report["artifacts"], artifacts)

    def test_defaults_are_layer23_and_1x(self):
        self.assertEqual(msl23.DEFAULT_LAYERS, (23,))
        self.assertEqual(msl23.DEFAULT_SAE_DICT_SIZE, 896)


if __name__ == "__main__":
    unittest.main()
