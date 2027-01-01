#!/usr/bin/env python3
"""Tests for the U7 Pythia-70M boundary-patching feasibility pilot (v8)."""
from __future__ import annotations

import unittest

import numpy as np

from bench import mechanistic_pythia_patching_pilot as mppp
from bench.big_bets.validate_result import validate_result


class FakePythiaPatchingBackend:
    num_layers = 2
    hidden_size = 4

    def encode(self, text):
        if text == " yes":
            return [1]
        if text == " no":
            return [0]
        return [2, 3, (sum(ord(c) for c in text) % 89) + 4]

    def capture_full_sequences(self, sequences, boundary_layers):
        taps = [int(x) for x in boundary_layers]
        out = {t: [] for t in taps}
        for seq in sequences:
            base = np.zeros((len(seq), self.hidden_size), dtype=np.float32)
            for pos, tok in enumerate(seq):
                base[pos, 0] = float(tok)
                base[pos, 1] = float(pos + 1)
                base[pos, 2] = float(len(seq))
                base[pos, 3] = float(tok % 5)
            for t in taps:
                arr = base.copy()
                arr[:, 1] += float(t)
                out[t].append(arr)
        return out

    def continue_margin(self, layer, sequence_hidden, yes_id, no_id):
        arr = np.asarray(sequence_hidden, dtype=np.float32)
        last = arr[-1]
        return float((last[0] * 0.1 + last[1] * 0.01 + layer * 0.02) * (yes_id - no_id))

    def logit_lens_margin(self, layer, last_hidden, yes_id, no_id):
        arr = np.asarray(last_hidden, dtype=np.float32)
        return float((arr[0] * 0.05 + layer * 0.01) * (yes_id - no_id))


class TestMechanisticPythiaPatchingPilot(unittest.TestCase):
    def test_run_pilot_fake_backend_envelope(self):
        artifacts = [
            "bench/mechanistic_pythia_patching_pilot.py",
            "bench/results/test_pythia_v8.json",
            "bench/MECHANISTIC_PROBE_PILOT_V8.md",
        ]
        report = mppp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-pythia-patching", "revision": "unit"}],
            seeds=(7,),
            backend=FakePythiaPatchingBackend(),
            layers=(1, 2),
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
        self.assertEqual(metrics["layers"], [1, 2])
        self.assertEqual(metrics["final_layer"], 2)
        self.assertEqual(metrics["row_count"], 8)
        self.assertEqual(len(metrics["rows"]), 8)
        self.assertEqual(len(metrics["items"]), 4)
        self.assertEqual(set(metrics["summary_by_layer"].keys()), {"1", "2"})
        self.assertEqual(set(metrics["logit_lens_by_layer"].keys()), {"1", "2"})
        self.assertEqual(set(metrics["probe_by_layer"].keys()), {"1", "2"})
        for key in ("full_delta", "probe_direction_delta", "random_direction_delta"):
            for layer in ("1", "2"):
                self.assertTrue(np.isfinite(metrics["summary_by_layer"][layer][key]))
        self.assertEqual(metrics["target_token_ids"], {"yes": 1, "no": 0})
        self.assertEqual(
            metrics["prompt_token_length_min"], metrics["prompt_token_length_max"]
        )
        self.assertEqual(report["artifacts"], artifacts)

    def test_validation_errors(self):
        backend = FakePythiaPatchingBackend()
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            seeds=(7,),
            backend=backend,
            layers=(1, 2),
            train_facts=(("France", "Paris"), ("Japan", "Tokyo")),
            test_facts=(("Italy", "Rome"), ("Spain", "Madrid")),
        )
        with self.assertRaises(ValueError):
            mppp.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            mppp.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            mppp.run_pilot(**{**kwargs, "seeds": ()})
        with self.assertRaises(ValueError):
            mppp.run_pilot(**{**kwargs, "layers": ()})
        with self.assertRaises(ValueError):
            mppp.run_pilot(**{**kwargs, "layers": (1, 3)})
        with self.assertRaises(ValueError):
            mppp.run_pilot(**{**kwargs, "layers": (1,)})
        with self.assertRaises(ValueError):
            mppp.run_pilot(
                **{**kwargs, "test_facts": (("France", "Lyon"), ("Spain", "Madrid"))}
            )
        with self.assertRaises(ValueError):
            mppp.run_pilot(**{**kwargs, "backend": object()})


if __name__ == "__main__":
    unittest.main()
