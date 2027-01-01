#!/usr/bin/env python3
"""Tests for the U4 yes/no candidate-scoring format pilot (A-bias control)."""
from __future__ import annotations

import hashlib
import unittest

import numpy as np

from bench import latent_economy as le
from bench import latent_economy_yesno_pilot as leyp
from bench.big_bets.validate_result import validate_result


class FakeYesNoBackend:
    final_layer = 30
    hidden_size = 8

    def encode(self, text):
        if text == " yes":
            return [1]
        if text == " no":
            return [2]
        return [b % 20 for b in hashlib.sha256(text.encode()).digest()[:4]]

    def capture_states(self, sequences, boundary_layers):
        out = {}
        for layer in boundary_layers:
            max_len = max(len(seq) for seq in sequences)
            arr = np.zeros((len(sequences), max_len, self.hidden_size), dtype=np.float32)
            for i, seq in enumerate(sequences):
                arr[i, : len(seq), 0] = float(sum(seq) % 13)
                arr[i, : len(seq), 1] = float(len(seq))
            out[int(layer)] = arr
        return out

    def logit_lens_margin(self, hidden_batch, yes_id, no_id):
        arr = np.asarray(hidden_batch, dtype=np.float64)
        return arr[:, -1, 0] - arr[:, -1, 1]


class TestLatentEconomyYesNoPilot(unittest.TestCase):
    def test_prompt_contains_candidate_and_mode_fragments(self):
        split = le.generate_economy_split(seed=20261229, items_per_family=1)
        role = [it for it in split["items"] if it["family"] == "role_permutation"][0]
        frags = role["sender_fragments"]
        prompt = leyp.build_yesno_prompt(role, "text_concat", "admin")
        for frag in frags:
            self.assertIn(frag["text"], prompt)
        self.assertIn("Candidate answer: admin", prompt)
        self.assertIn("yes or no", prompt)
        only0 = leyp.build_yesno_prompt(role, "single_sender_0", "admin")
        self.assertIn(frags[0]["text"], only0)
        self.assertNotIn(frags[1]["text"], only0)
        none = leyp.build_yesno_prompt(role, "no_sender", "admin")
        for frag in frags:
            self.assertNotIn(frag["text"], none)
        with self.assertRaises(ValueError):
            leyp.build_yesno_prompt(role, "bogus", "admin")

    def test_run_pilot_fake_backend_envelope(self):
        artifacts = [
            "bench/latent_economy_yesno_pilot.py",
            "bench/results/test_v4.json",
            "bench/LATENT_ECONOMY_PILOT_V4.md",
        ]
        report = leyp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-yesno-backend", "revision": "unit"}],
            seeds=(7,),
            items_per_family=1,
            backend=FakeYesNoBackend(),
            artifacts=artifacts,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U4-LATENT-ECONOMY")
        self.assertEqual(report["status"], "pilot")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], len(leyp.TEXT_MODES))
        rows = {row["mode"]: row for row in metrics["rows"]}
        self.assertEqual(set(rows), set(leyp.TEXT_MODES))
        self.assertEqual(
            metrics["option_scoring"]["option_token_ids"], {"yes": 1, "no": 2}
        )
        for row in rows.values():
            self.assertEqual(row["n_items"], 3)
            self.assertEqual(row["model_calls_per_item"], 2.0)
            self.assertEqual(row["model_calls_total"], 6)
            self.assertEqual(len(row["predictions"]), 3)
            self.assertGreater(row["text_prompt_bytes_per_item"], 0.0)
            if row["mode"] == "no_sender":
                self.assertEqual(row["sender_fragment_bytes_per_item"], 0.0)
            else:
                self.assertGreater(row["sender_fragment_bytes_per_item"], 0.0)
            self.assertEqual(row["predicted_win_rate"], row["accuracy"])
            for key in ("correct_candidate_mean_margin", "wrong_candidate_mean_margin"):
                self.assertIn(key, row)
                self.assertTrue(np.isfinite(row[key]))
        self.assertGreater(
            rows["text_concat"]["sender_fragment_bytes_per_item"],
            rows["single_sender_0"]["sender_fragment_bytes_per_item"],
        )
        self.assertEqual(rows["no_sender"]["sender_fragment_bytes_per_item"], 0.0)
        self.assertEqual(report["artifacts"], artifacts)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            leyp.run_pilot(source_commit="bad", backend=FakeYesNoBackend())
        with self.assertRaises(ValueError):
            leyp.run_pilot(
                source_commit="abcdef1", model_manifest=[], backend=FakeYesNoBackend()
            )
        with self.assertRaises(ValueError):
            leyp.run_pilot(
                source_commit="abcdef1", seeds=(), backend=FakeYesNoBackend()
            )
        with self.assertRaises(ValueError):
            leyp.run_pilot(
                source_commit="abcdef1", items_per_family=0,
                backend=FakeYesNoBackend(),
            )
        with self.assertRaises(ValueError):
            leyp.run_pilot(source_commit="abcdef1", backend=object())


if __name__ == "__main__":
    unittest.main()
