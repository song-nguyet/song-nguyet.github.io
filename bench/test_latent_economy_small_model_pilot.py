#!/usr/bin/env python3
"""Tests for the U4 real small-model multi-sender feasibility pilot."""
from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np

from bench import latent_economy as le
from bench import latent_economy_small_model_pilot as lesm
from bench import mechanistic_patching_pilot_v2 as mpp2
from bench.big_bets.validate_result import validate_result


class FakeBackend:
    final_layer = 30
    hidden_size = 8

    def encode(self, text):
        if text == " A":
            return [1]
        if text == " B":
            return [2]
        return [3 + (sum(ord(c) for c in text) % 5), 8]

    def capture_states(self, sequences, boundary_layers):
        out = {}
        for layer in boundary_layers:
            max_len = max(len(seq) for seq in sequences)
            arr = np.zeros((len(sequences), max_len, self.hidden_size), dtype=np.float32)
            for i, seq in enumerate(sequences):
                arr[i, : len(seq), 0] = float(len(seq))
                arr[i, : len(seq), 1] = float(sum(seq) % 7)
            out[int(layer)] = arr
        return out

    def logit_lens_margin(self, hidden_batch, token_a_id, token_b_id):
        h = np.asarray(hidden_batch, dtype=np.float64)[:, -1, 0]
        return h + 1.0


class TestLatentEconomySmallModelPilot(unittest.TestCase):
    def test_option_pair_balanced_and_distinct(self):
        split = le.generate_economy_split(seed=20261229, items_per_family=2)
        items = split["items"]
        for idx, item in enumerate(items):
            opt_a, opt_b, correct = lesm.option_pair_for_item(item, idx)
            self.assertNotEqual(opt_a, opt_b)
            expected = str(le.oracle_answer(item)["value"])
            self.assertIn(expected, {opt_a, opt_b})
            self.assertEqual(correct, "A" if idx % 2 == 0 else "B")
            self.assertEqual(opt_a if correct == "A" else opt_b, expected)

    def test_prompt_modes_include_expected_fragments(self):
        split = le.generate_economy_split(seed=20261229, items_per_family=1)
        role_item = [it for it in split["items"] if it["family"] == "role_permutation"][0]
        frags = role_item["sender_fragments"]
        for mode in ("text_concat", "single_sender_0", "single_sender_1", "no_sender"):
            prompt = lesm.build_multiple_choice_prompt(
                role_item, mode, "admin", "courier"
            )
            self.assertIsInstance(prompt, str)
            self.assertIn(" A)", prompt)
            self.assertIn(" B)", prompt)
        concat = lesm.build_multiple_choice_prompt(role_item, "text_concat", "admin", "courier")
        for frag in frags:
            self.assertIn(frag["text"], concat)
        only0 = lesm.build_multiple_choice_prompt(role_item, "single_sender_0", "admin", "courier")
        self.assertIn(frags[0]["text"], only0)
        self.assertNotIn(frags[1]["text"], only0)
        self.assertNotIn(frags[2]["text"], only0)
        only1 = lesm.build_multiple_choice_prompt(role_item, "single_sender_1", "admin", "courier")
        self.assertIn(frags[1]["text"], only1)
        self.assertNotIn(frags[0]["text"], only1)
        none = lesm.build_multiple_choice_prompt(role_item, "no_sender", "admin", "courier")
        for frag in frags:
            self.assertNotIn(frag["text"], none)
        with self.assertRaises(ValueError):
            lesm.build_multiple_choice_prompt(role_item, "latent_mean_hidden", "a", "b")
        with self.assertRaises(ValueError):
            lesm.build_multiple_choice_prompt(role_item, "bogus", "a", "b")

    def test_run_pilot_envelope_and_accounting_with_fake_backend(self):
        report = lesm.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-backend", "revision": "unit"}],
            seeds=(7,),
            items_per_family=1,
            backend=FakeBackend(),
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U4-LATENT-ECONOMY")
        self.assertEqual(report["status"], "pilot")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        rows = {row["mode"]: row for row in metrics["rows"]}
        self.assertEqual(set(rows), set(lesm.PILOT_MODES))
        self.assertEqual(metrics["row_count"], len(lesm.PILOT_MODES))
        self.assertEqual(metrics["option_scoring"]["option_token_ids"], {"A": 1, "B": 2})
        for mode, row in rows.items():
            self.assertEqual(row["n_items"], 3)
            # FakeBackend always predicts A; idx0/idx2 have correct A, idx1 has correct B.
            self.assertAlmostEqual(row["accuracy"], 2.0 / 3.0)
            self.assertEqual(len(row["predictions"]), 3)
            self.assertGreater(row["total_accounted_bytes_per_item"], 0.0)
            if mode == "latent_mean_hidden":
                self.assertEqual(row["text_prompt_bytes_per_item"], 0.0)
                self.assertEqual(row["sender_fragment_bytes_per_item"], 0.0)
                self.assertAlmostEqual(row["model_calls_per_item"], 7.0 / 3.0)
                self.assertAlmostEqual(
                    row["latent_payload_bytes_per_item"], (7.0 / 3.0) * 8 * 4
                )
            else:
                self.assertEqual(row["model_calls_per_item"], 1.0)
                self.assertEqual(row["latent_payload_bytes_per_item"], 0.0)
                self.assertGreater(row["text_prompt_bytes_per_item"], 0.0)
                if mode == "no_sender":
                    self.assertEqual(row["sender_fragment_bytes_per_item"], 0.0)
                else:
                    self.assertGreater(row["sender_fragment_bytes_per_item"], 0.0)
        self.assertGreater(
            rows["text_concat"]["sender_fragment_bytes_per_item"],
            rows["single_sender_0"]["sender_fragment_bytes_per_item"],
        )
        self.assertEqual(len(report["artifacts"]), 3)

    def test_artifacts_override(self):
        artifacts = ["bench/a.py", "bench/results/a.json", "bench/A.md"]
        report = lesm.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-backend", "revision": "unit"}],
            seeds=(7,),
            items_per_family=1,
            backend=FakeBackend(),
            artifacts=artifacts,
        )
        self.assertEqual(report["artifacts"], artifacts)

    def test_qwen_option_tokens_if_cached(self):
        model_dir = Path(
            os.environ.get("TMPDIR", "/data/user/0/ai.antigem/files/usr/tmp")
        ) / "qwen25_05b_safetensors_cache"
        if not (model_dir / "model.safetensors").is_file() or not (
            model_dir / "tokenizer.json"
        ).is_file():
            self.skipTest("Qwen2.5-0.5B cache not present")
        from bench import mechanistic_patching_pilot as mpp

        backend = mpp.QwenPatchingBackend(model_dir=model_dir)
        a_ids = backend.encode(" A")
        b_ids = backend.encode(" B")
        self.assertEqual(len(a_ids), 1)
        self.assertEqual(len(b_ids), 1)
        self.assertNotEqual(a_ids[0], b_ids[0])
        self.assertEqual(backend.num_layers, 24)
        self.assertEqual(backend.hidden_size, 896)

    def test_real_smollm2_if_cached(self):
        model_dir = Path(
            os.environ.get("TMPDIR", "/data/user/0/ai.antigem/files/usr/tmp")
        ) / "smollm2_safetensors_cache"
        if not (model_dir / "model.safetensors").is_file() or not (
            model_dir / "tokenizer.json"
        ).is_file():
            self.skipTest("SmolLM2-135M cache not present")
        backend = mpp2.SmolPatchingBackend(model_dir=model_dir)
        report = lesm.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "HuggingFaceTB/SmolLM2-135M", "revision": "test"}],
            seeds=(7,),
            items_per_family=1,
            backend=backend,
        )
        self.assertEqual(validate_result(report), [])
        self.assertEqual(
            report["metrics"]["option_scoring"]["option_token_ids"],
            {"A": 330, "B": 389},
        )
        for row in report["metrics"]["rows"]:
            self.assertGreaterEqual(row["accuracy"], 0.0)
            self.assertLessEqual(row["accuracy"], 1.0)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            lesm.run_pilot(source_commit="bad", backend=FakeBackend())
        with self.assertRaises(ValueError):
            lesm.run_pilot(
                source_commit="abcdef1",
                model_manifest=[],
                backend=FakeBackend(),
            )
        with self.assertRaises(ValueError):
            lesm.run_pilot(
                source_commit="abcdef1", items_per_family=0, backend=FakeBackend()
            )
        with self.assertRaises(ValueError):
            lesm.run_pilot(source_commit="abcdef1", seeds=(), backend=FakeBackend())
        with self.assertRaises(ValueError):
            lesm.run_pilot(source_commit="abcdef1", backend=object())


if __name__ == "__main__":
    unittest.main()
