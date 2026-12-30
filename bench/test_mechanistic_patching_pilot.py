#!/usr/bin/env python3
"""Tests for the real-model U7 activation-patching feasibility pilot."""
from __future__ import annotations

import unittest

import numpy as np

from bench import mechanistic_patching_pilot as mpp
from bench import qwen25_streaming as qs
from bench.big_bets.validate_result import validate_result


class TestMechanisticPatchingPilot(unittest.TestCase):
    def test_fact_prompts_and_split(self):
        self.assertGreaterEqual(len(mpp.TRAIN_FACTS), 6)
        self.assertGreaterEqual(len(mpp.TEST_FACTS), 4)
        train_countries = {c for c, _ in mpp.TRAIN_FACTS}
        test_countries = {c for c, _ in mpp.TEST_FACTS}
        self.assertFalse(train_countries & test_countries)
        self.assertEqual(
            mpp.build_prompt("France", "Paris"),
            "Is the capital of France Paris? Answer yes or no.",
        )
        split = mpp.pilot_split_payload()
        self.assertEqual(split["split_id"], "u7-mechanistic-patching-real-dev-v1")
        self.assertEqual(len(split["train_facts"]), len(mpp.TRAIN_FACTS))
        self.assertEqual(len(split["test_facts"]), len(mpp.TEST_FACTS))
        # Layer 0 last-token states are identical for clean/corrupt prompts (same final token),
        # so the centroid probe direction is undefined there.
        self.assertTrue(all(1 <= layer < 24 for layer in mpp.PATCH_LAYERS))

    def test_fit_probe_recovers_direction_and_accuracy(self):
        rng = np.random.default_rng(1)
        clean = np.array([[1.0, 0.1, 0.0], [0.9, -0.1, 0.0], [1.1, 0.0, 0.0]])
        corrupt = np.array([[-1.0, 0.0, 0.2], [-0.9, 0.2, 0.0], [-1.1, -0.1, 0.0]])
        direction, midpoint = mpp.fit_centroid_probe(clean, corrupt)
        self.assertAlmostEqual(float(np.linalg.norm(direction)), 1.0, places=6)
        self.assertGreater(direction[0], 0.95)
        self.assertAlmostEqual(midpoint[0], 0.0, places=6)
        self.assertEqual(mpp.probe_accuracy(clean, corrupt, direction, midpoint), 1.0)
        with self.assertRaises(ValueError):
            mpp.fit_centroid_probe(clean[:1], corrupt[:2])
        with self.assertRaises(ValueError):
            mpp.fit_centroid_probe(np.ones((2, 3)), np.ones((2, 3)))

    def test_patch_last_token_modes(self):
        states = np.zeros((2, 2, 3), dtype=np.float64)
        clean = np.array([[2.0, 1.0, 0.0], [4.0, 0.0, 2.0]])
        states[:, -1, :] = np.array([[-1.0, 1.0, 0.0], [-2.0, 0.0, 3.0]])
        original = states.copy()
        full = mpp.patch_last_token(states, clean, "full_patch")
        self.assertTrue(np.array_equal(full[:, -1, :], clean))
        self.assertTrue(np.array_equal(full[:, 0, :], states[:, 0, :]))
        direction = np.array([1.0, 0.0, 0.0])
        probe = mpp.patch_last_token(states, clean, "probe_direction_patch", direction)
        expected_probe = states[:, -1, :].copy()
        expected_probe[:, 0] = clean[:, 0]
        self.assertTrue(np.allclose(probe[:, -1, :], expected_probe))
        none = mpp.patch_last_token(states, clean, "no_patch")
        self.assertTrue(np.array_equal(none, original))
        self.assertFalse(np.shares_memory(none, states))
        with self.assertRaises(ValueError):
            mpp.patch_last_token(states, clean, "bogus")
        with self.assertRaises(ValueError):
            mpp.patch_last_token(states, clean, "probe_direction_patch")

    def test_random_unit_directions_deterministic(self):
        a = mpp.random_unit_directions(3, 5, 11)
        b = mpp.random_unit_directions(3, 5, 11)
        c = mpp.random_unit_directions(3, 5, 12)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        self.assertEqual(a.shape, (3, 5))
        self.assertTrue(np.allclose(np.linalg.norm(a, axis=1), 1.0))
        with self.assertRaises(ValueError):
            mpp.random_unit_directions(0, 5, 1)
        with self.assertRaises(ValueError):
            mpp.random_unit_directions(2, 0, 1)

    def test_analyze_patching_rows_and_envelope(self):
        # 2 train facts (4 prompts) + 2 test facts (4 prompts), last token carries x signal.
        n_prompts, seq_len, dim = 8, 2, 3
        boundary_states = {}
        for layer in (6, 12, 24):
            arr = np.zeros((n_prompts, seq_len, dim), dtype=np.float64)
            if layer == 24:
                arr[:, -1, 0] = [2.0, 2.0, 2.0, 2.0, 1.0, 1.0, -1.0, -1.0]
            else:
                arr[:, -1, 0] = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0]
            boundary_states[layer] = arr

        def fake_continue(layer, hidden):
            self.assertIn(layer, (6, 12, 24))
            return 5.0 * hidden[:, -1, 0]

        metrics = mpp.analyze_patching(
            boundary_states,
            train_clean_indices=[0, 1],
            train_corrupt_indices=[2, 3],
            test_clean_indices=[4, 5],
            test_corrupt_indices=[6, 7],
            test_pair_ids=["pair-a", "pair-b"],
            continue_margin=fake_continue,
            layers=(6, 12),
            seeds=(7,),
        )
        self.assertEqual(metrics["row_count"], 8)
        rows = {(r["layer"], r["mode"], r["seed"]): r for r in metrics["rows"]}
        self.assertAlmostEqual(rows[(6, "full_patch", 7)]["mean_margin"], 5.0)
        self.assertAlmostEqual(rows[(6, "probe_direction_patch", 7)]["mean_margin"], 5.0)
        self.assertAlmostEqual(rows[(6, "no_patch", 7)]["mean_margin"], -5.0)
        self.assertAlmostEqual(rows[(6, "full_patch", 7)]["mean_recovery_fraction"], 1.0)
        self.assertAlmostEqual(metrics["reference"]["clean_mean_margin"], 5.0)
        self.assertAlmostEqual(metrics["reference"]["corrupt_mean_margin"], -5.0)
        for layer in (6, 12):
            self.assertEqual(metrics["probe_by_layer"][str(layer)]["test_accuracy"], 1.0)
        self.assertEqual(len(metrics["items"]), 4)

        envelope = mpp.build_result_envelope(
            metrics,
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-test", "revision": "rev-1"}],
            seeds=[7],
            artifacts=["bench/mechanistic_patching_pilot.py"],
        )
        self.assertEqual(envelope["study_id"], "U7-MECHANISTIC-PROBE")
        self.assertTrue(envelope["development_only"])
        self.assertFalse(envelope["confirmatory_claim"])
        self.assertEqual(validate_result(envelope), [])

    def test_batch_layer_forward_matches_single(self):
        rng = np.random.default_rng(3)
        batch, seq_len, n_heads, n_kv, head_dim = 2, 3, 2, 1, 4
        dim = n_heads * head_dim
        kv_dim = n_kv * head_dim
        inter = 8
        layer = {
            "in_norm": rng.normal(size=dim).astype(np.float32),
            "q": rng.normal(scale=0.2, size=(dim, dim)).astype(np.float32),
            "qb": rng.normal(scale=0.1, size=(dim,)).astype(np.float32),
            "k": rng.normal(scale=0.2, size=(kv_dim, dim)).astype(np.float32),
            "kb": rng.normal(scale=0.1, size=(kv_dim,)).astype(np.float32),
            "v": rng.normal(scale=0.2, size=(kv_dim, dim)).astype(np.float32),
            "vb": rng.normal(scale=0.1, size=(kv_dim,)).astype(np.float32),
            "o": rng.normal(scale=0.2, size=(dim, dim)).astype(np.float32),
            "post_norm": rng.normal(size=dim).astype(np.float32),
            "gate": rng.normal(scale=0.2, size=(inter, dim)).astype(np.float32),
            "up": rng.normal(scale=0.2, size=(inter, dim)).astype(np.float32),
            "down": rng.normal(scale=0.2, size=(dim, inter)).astype(np.float32),
        }
        h = rng.normal(size=(batch, seq_len, dim)).astype(np.float32)
        cos, sin = qs._rope_tables(seq_len, head_dim, 10000.0)
        got = mpp._layer_forward_batch(h, layer, cos, sin, n_heads, n_kv, head_dim, 1e-6)
        single = np.stack([
            qs._layer_forward_single(h[i], layer, cos, sin, n_heads, n_kv, head_dim, 1e-6)
            for i in range(batch)
        ])
        self.assertEqual(got.shape, single.shape)
        self.assertTrue(np.allclose(got, single, rtol=1e-5, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
