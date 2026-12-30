#!/usr/bin/env python3
"""Tests for the U7 final-layer head/MLP component localization pilot (v3)."""
from __future__ import annotations

import hashlib
import os
import unittest
from pathlib import Path

import numpy as np

from bench import mechanistic_component_pilot_v3 as mcp3
from bench import mechanistic_patching_pilot as mpp
from bench.big_bets.validate_result import validate_result


def _tiny_layer_weights(hidden=8, heads=2, kv_heads=1, head_dim=4, mlp_dim=16, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "in_norm": np.ones(hidden, dtype=np.float32),
        "post_norm": np.ones(hidden, dtype=np.float32),
        "q": (rng.normal(size=(heads * head_dim, hidden)) * 0.05).astype(np.float32),
        "qb": np.zeros(heads * head_dim, dtype=np.float32),
        "k": (rng.normal(size=(kv_heads * head_dim, hidden)) * 0.05).astype(np.float32),
        "kb": np.zeros(kv_heads * head_dim, dtype=np.float32),
        "v": (rng.normal(size=(kv_heads * head_dim, hidden)) * 0.05).astype(np.float32),
        "vb": np.zeros(kv_heads * head_dim, dtype=np.float32),
        "o": (rng.normal(size=(hidden, hidden)) * 0.05).astype(np.float32),
        "gate": (rng.normal(size=(mlp_dim, hidden)) * 0.05).astype(np.float32),
        "up": (rng.normal(size=(mlp_dim, hidden)) * 0.05).astype(np.float32),
        "down": (rng.normal(size=(hidden, mlp_dim)) * 0.05).astype(np.float32),
    }


class FakeComponentBackend:
    hidden_size = 8
    num_heads = 2
    num_kv_heads = 1
    head_dim = 4
    eps = 1e-5
    num_layers = 2
    last_layer_index = 1

    def __init__(self):
        rng = np.random.default_rng(11)
        self.embed = (rng.normal(size=(128, self.hidden_size)) * 0.1).astype(np.float32)
        self.layers = [
            _tiny_layer_weights(seed=1),
            _tiny_layer_weights(seed=2),
        ]
        self.cos = np.ones((128, self.head_dim), dtype=np.float32)
        self.sin = np.zeros((128, self.head_dim), dtype=np.float32)

    def encode(self, text):
        if text == " yes":
            return [126]
        if text == " no":
            return [127]
        return [b % 100 for b in hashlib.sha256(text.encode()).digest()[:4]]

    def _embed_sequences(self, sequences):
        return np.stack(
            [self.embed[np.asarray(seq, dtype=np.int64)] for seq in sequences],
            axis=0,
        ).astype(np.float32)

    def capture_states(self, sequences, boundary_layers):
        wanted = {int(x) for x in boundary_layers}
        h = self._embed_sequences(sequences)
        out = {}
        if 0 in wanted:
            out[0] = h.copy()
        for idx, lw in enumerate(self.layers):
            h = mpp._layer_forward_batch(
                h,
                lw,
                self.cos,
                self.sin,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.eps,
            )
            if idx + 1 in wanted:
                out[idx + 1] = h.copy()
        return out

    def continue_margin(self, boundary_layer, hidden_batch, yes_id, no_id):
        h = np.asarray(hidden_batch, dtype=np.float32).copy()
        for idx in range(int(boundary_layer), self.num_layers):
            h = mpp._layer_forward_batch(
                h,
                self.layers[idx],
                self.cos,
                self.sin,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.eps,
            )
        return self.logit_lens_margin(h, yes_id, no_id)

    def logit_lens_margin(self, hidden_batch, yes_id, no_id):
        h = np.asarray(hidden_batch, dtype=np.float32)[:, -1, :]
        delta = self.embed[int(yes_id)] - self.embed[int(no_id)]
        return (h @ delta).astype(np.float64)

    def load_last_layer_weights(self):
        return self.layers[self.last_layer_index]


class TestMechanisticComponentPilotV3(unittest.TestCase):
    def test_attention_components_match_layer_forward(self):
        rng = np.random.default_rng(7)
        hidden, heads, kv_heads, head_dim = 8, 2, 1, 4
        lw = _tiny_layer_weights(hidden, heads, kv_heads, head_dim, seed=3)
        cos = rng.normal(size=(32, head_dim)).astype(np.float32)
        sin = rng.normal(size=(32, head_dim)).astype(np.float32)
        h = rng.normal(size=(2, 5, hidden)).astype(np.float32)
        comp = mcp3.attention_components(
            h, lw, cos, sin, heads, kv_heads, head_dim, 1e-5
        )
        ref = mpp._layer_forward_batch(
            h, lw, cos, sin, heads, kv_heads, head_dim, 1e-5
        )
        np.testing.assert_allclose(comp["post_layer"], ref, atol=1e-5)
        self.assertEqual(comp["attn_flat"].shape, (2, 5, heads * head_dim))
        np.testing.assert_allclose(
            comp["post_attn"],
            h + comp["attn_flat"] @ lw["o"].T,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            comp["post_layer"], comp["post_attn"] + comp["mlp_out"], atol=1e-5
        )
        post_attn_flat = comp["post_attn"].reshape(-1, hidden)
        mlp_flat = mcp3.apply_last_layer_mlp(post_attn_flat, lw, 1e-5)
        np.testing.assert_allclose(
            mlp_flat.reshape(comp["mlp_out"].shape), comp["mlp_out"], atol=1e-5
        )

    def test_run_pilot_fake_component_envelope(self):
        backend = FakeComponentBackend()
        report = mcp3.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-component-backend", "revision": "unit"}],
            seeds=(7,),
            backend=backend,
            train_facts=(("France", "Paris"), ("Japan", "Tokyo")),
            test_facts=(("Italy", "Rome"), ("Spain", "Madrid")),
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U7-MECHANISTIC-PROBE")
        self.assertEqual(report["status"], "pilot")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        rows = {row["mode"]: row for row in metrics["rows"]}
        expected = {
            "no_patch",
            "full_patch",
            "probe_direction_patch",
            "attn_all_heads",
            "mlp",
            "attn_head_00",
            "attn_head_01",
        }
        self.assertEqual(set(rows), expected)
        self.assertEqual(metrics["row_count"], len(expected))
        self.assertEqual(rows["no_patch"]["mean_delta_vs_corrupt"], 0.0)
        for row in rows.values():
            self.assertEqual(row["layer"], backend.last_layer_index)
            self.assertTrue(np.isfinite(row["mean_margin"]))
            self.assertTrue(np.isfinite(row["mean_delta_vs_corrupt"]))
        self.assertEqual(len(metrics["test_pairs"]), 2)
        for pair in metrics["test_pairs"]:
            for key in (
                "pair_id",
                "clean_margin",
                "corrupt_margin",
                "full_patch_margin",
                "probe_patch_margin",
            ):
                self.assertIn(key, pair)
        self.assertIn("train_accuracy", metrics["probe"])
        self.assertIn("test_accuracy", metrics["probe"])
        self.assertEqual(metrics["component_layer_index"], backend.last_layer_index)
        self.assertEqual(metrics["num_heads"], backend.num_heads)
        self.assertEqual(len(report["artifacts"]), 3)

    def test_validation_errors(self):
        backend = FakeComponentBackend()
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            seeds=(7,),
            backend=backend,
            train_facts=(("France", "Paris"), ("Japan", "Tokyo")),
            test_facts=(("Italy", "Rome"), ("Spain", "Madrid")),
        )
        with self.assertRaises(ValueError):
            mcp3.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            mcp3.run_pilot(**{**kwargs, "seeds": ()})
        with self.assertRaises(ValueError):
            mcp3.run_pilot(**{**kwargs, "train_facts": (("France", "Paris"),)})
        with self.assertRaises(ValueError):
            mcp3.run_pilot(
                **{
                    **kwargs,
                    "test_facts": (("France", "Lyon"), ("Spain", "Madrid")),
                }
            )
        with self.assertRaises(ValueError):
            mcp3.run_pilot(**{**kwargs, "backend": object()})

    def test_qwen_component_backend_if_cached(self):
        model_dir = Path(
            os.environ.get("TMPDIR", "/data/user/0/ai.antigem/files/usr/tmp")
        ) / "qwen25_05b_safetensors_cache"
        if not (model_dir / "model.safetensors").is_file() or not (
            model_dir / "tokenizer.json"
        ).is_file():
            self.skipTest("Qwen2.5-0.5B cache not present")
        backend = mcp3.QwenComponentBackend(model_dir=model_dir)
        self.assertEqual(backend.num_layers, 24)
        self.assertEqual(backend.last_layer_index, 23)
        self.assertEqual(backend.hidden_size, 896)
        self.assertEqual(backend.num_heads, 14)
        self.assertEqual(backend.head_dim, 64)
        weights = backend.load_last_layer_weights()
        self.assertEqual(weights["q"].shape, (896, 896))
        self.assertEqual(weights["o"].shape, (896, 896))
        self.assertGreater(weights["gate"].shape[0], 896)
        self.assertEqual(backend.cos.shape[1], 64)
        self.assertEqual(len(backend.encode(" yes")), 1)
        self.assertEqual(len(backend.encode(" no")), 1)


if __name__ == "__main__":
    unittest.main()
