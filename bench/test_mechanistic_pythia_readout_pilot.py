#!/usr/bin/env python3
"""Tests for the U7 Pythia-70M clean/corrupt readout feasibility pilot."""
from __future__ import annotations

import unittest

from bench import mechanistic_pythia_readout_pilot as mprp
from bench.big_bets.validate_result import validate_result


class FakePythiaBackend:
    def encode(self, text):
        if text == " yes":
            return [1]
        if text == " no":
            return [2]
        return [ord(c) % 50 for c in text[:4]]

    def forward_margin(self, text, yes_id, no_id):
        return float((sum(ord(c) for c in text) % 17) - 8), len(self.encode(text))


class TestMechanisticPythiaReadoutPilot(unittest.TestCase):
    def test_run_pilot_fake_backend_envelope(self):
        artifacts = [
            "bench/mechanistic_pythia_readout_pilot.py",
            "bench/results/test_pythia.json",
            "bench/MECHANISTIC_PROBE_PILOT_V7.md",
        ]
        report = mprp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-pythia-readout", "revision": "unit"}],
            seeds=(7,),
            backend=FakePythiaBackend(),
            train_facts=(("France", "Paris"), ("Japan", "Tokyo")),
            test_facts=(("Italy", "Rome"), ("Spain", "Madrid")),
            artifacts=artifacts,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U7-MECHANISTIC-PROBE")
        self.assertEqual(report["status"], "pilot")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertIn("reference", metrics)
        for key in (
            "clean_mean_margin",
            "corrupt_mean_margin",
            "mean_margin_gap",
            "positive_margin_pairs",
        ):
            self.assertIn(key, metrics["reference"])
        self.assertIn("train", metrics)
        self.assertIn("test", metrics)
        self.assertEqual(metrics["train"]["n_pairs"], 2)
        self.assertEqual(metrics["test"]["n_pairs"], 2)
        self.assertEqual(len(metrics["test"]["pairs"]), 2)
        self.assertEqual(metrics["target_token_ids"], {"yes": 1, "no": 2})
        self.assertIn("prompt_token_length_min", metrics)
        self.assertEqual(report["artifacts"], artifacts)

    def test_validation_errors(self):
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            seeds=(7,),
            backend=FakePythiaBackend(),
            train_facts=(("France", "Paris"), ("Japan", "Tokyo")),
            test_facts=(("Italy", "Rome"), ("Spain", "Madrid")),
        )
        with self.assertRaises(ValueError):
            mprp.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            mprp.run_pilot(**{**kwargs, "seeds": ()})
        with self.assertRaises(ValueError):
            mprp.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            mprp.run_pilot(**{**kwargs, "train_facts": (("France", "Paris"),)})
        with self.assertRaises(ValueError):
            mprp.run_pilot(
                **{**kwargs, "test_facts": (("France", "Lyon"), ("Spain", "Madrid"))}
            )
        with self.assertRaises(ValueError):
            mprp.run_pilot(**{**kwargs, "backend": object()})


if __name__ == "__main__":
    unittest.main()
