#!/usr/bin/env python3
"""Tests for the U4 held-out LLM text-receiver baseline pilot (v6)."""
from __future__ import annotations

import hashlib
import unittest

import numpy as np

from bench import latent_economy_text_baseline_pilot as letbp
from bench.big_bets.validate_result import validate_result


class FakeTextBackend:
    final_layer = 30
    hidden_size = 8

    def encode(self, text):
        if text == " A":
            return [10]
        if text == " B":
            return [11]
        return [b % 20 for b in hashlib.sha256(text.encode()).digest()[:4]]

    def capture_states(self, sequences, boundary_layers):
        out = {}
        for layer in boundary_layers:
            max_len = max(len(seq) for seq in sequences)
            arr = np.zeros((len(sequences), max_len, self.hidden_size), dtype=np.float32)
            for i, seq in enumerate(sequences):
                arr[i, : len(seq), 0] = float(sum(seq) % 13)
                arr[i, : len(seq), 1] = float(len(seq) % 7)
            out[int(layer)] = arr
        return out

    def logit_lens_margin(self, hidden_batch, a_id, b_id):
        arr = np.asarray(hidden_batch, dtype=np.float64)
        return arr[:, -1, 0] - arr[:, -1, 1]


class TestLatentEconomyTextBaselinePilot(unittest.TestCase):
    def test_run_pilot_small_envelope(self):
        artifacts = [
            "bench/latent_economy_text_baseline_pilot.py",
            "bench/results/test_u4_v6.json",
            "bench/LATENT_ECONOMY_PILOT_V6.md",
        ]
        report = letbp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-text-backend", "revision": "unit"}],
            seeds=(7,),
            items_per_family=1,
            backend=FakeTextBackend(),
            artifacts=artifacts,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["pilot_schema"], letbp.PILOT_SCHEMA)
        self.assertEqual(report["study_id"], "U4-LATENT-ECONOMY")
        self.assertEqual(report["status"], "pilot")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], 4)
        self.assertEqual(len(metrics["rows"]), 4)
        self.assertEqual({row["mode"] for row in metrics["rows"]}, set(letbp.MODES))
        for row in metrics["rows"]:
            self.assertEqual(row["n_items"], 3)
            self.assertEqual(len(row["predictions"]), 3)
            self.assertEqual(row["model_calls_per_item"], 1.0)
            self.assertEqual(row["latent_payload_bytes_per_item"], 0.0)
            self.assertGreater(row["text_prompt_bytes_per_item"], 0.0)
            if row["mode"] == "no_sender":
                self.assertEqual(row["sender_fragment_bytes_per_item"], 0.0)
            else:
                self.assertGreater(row["sender_fragment_bytes_per_item"], 0.0)
        self.assertEqual(set(metrics["by_family"]), set(letbp.MODES))
        for mode in letbp.MODES:
            self.assertEqual(
                set(metrics["by_family"][mode]),
                {"sum_chain", "role_permutation", "set_intersection"},
            )
        self.assertEqual(
            metrics["readout"]["option_token_ids"], {"A": 10, "B": 11}
        )
        self.assertEqual(metrics["split"]["split_seed"], 20261231)
        self.assertEqual(report["artifacts"], artifacts)

    def test_validation_errors(self):
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            seeds=(7,),
            items_per_family=1,
            backend=FakeTextBackend(),
        )
        with self.assertRaises(ValueError):
            letbp.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            letbp.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            letbp.run_pilot(**{**kwargs, "seeds": ()})
        with self.assertRaises(ValueError):
            letbp.run_pilot(**{**kwargs, "items_per_family": 0})
        with self.assertRaises(ValueError):
            letbp.run_pilot(**{**kwargs, "backend": object()})


if __name__ == "__main__":
    unittest.main()
