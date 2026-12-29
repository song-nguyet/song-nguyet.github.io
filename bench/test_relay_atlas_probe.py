from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench import relay_atlas_probe
from bench import run_causal_relay_audit


class _FakeTokenizer:
    def encode(self, text: str) -> list[int]:
        return {" alpha": [1], " beta": [1, 2]}[text]


class TestRelayAtlasProbe(unittest.TestCase):
    def test_requires_single_token_answer(self):
        tokenizer = _FakeTokenizer()
        self.assertEqual(relay_atlas_probe.require_single_token(tokenizer, "alpha"), 1)
        with self.assertRaises(ValueError):
            relay_atlas_probe.require_single_token(tokenizer, "beta")

    def test_missing_model_file_fails_before_backend_construction(self):
        descriptor = {
            "id": "HuggingFaceTB/SmolLM2-135M",
            "revision": "revision",
            "hidden_dim": 576,
            "num_layers": 30,
            "files": {
                "weights": {"path": "missing/model.safetensors"},
                "tokenizer": {"path": "missing/tokenizer.json"},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(relay_atlas_probe, "_construct_backend", side_effect=AssertionError("backend allocated")) as construct:
                with patch("urllib.request.urlopen", side_effect=AssertionError("network used")) as urlopen:
                    with self.assertRaises(FileNotFoundError):
                        relay_atlas_probe.open_family_model(descriptor, Path(tmp))
        construct.assert_not_called()
        urlopen.assert_not_called()

    def test_prefix_slots_require_four_finite_vectors_of_model_width(self):
        model = relay_atlas_probe.AtlasFamilyModel(
            model_id="fake",
            revision="fake-revision",
            hidden_dim=6,
            num_layers=3,
            tokenizer=_FakeTokenizer(),
            engine_kind="fake",
            engine=None,
        )
        boundary = np.zeros((5, 6), dtype=np.float32)
        prefix = np.ones((4, 6), dtype=np.float32)
        self.assertEqual(model.insert_prefix(boundary, prefix).shape, (9, 6))
        with self.assertRaises(ValueError):
            model.insert_prefix(boundary, np.ones((3, 6), dtype=np.float32))
        with self.assertRaises(ValueError):
            model.insert_prefix(boundary, np.ones((4, 5), dtype=np.float32))
        prefix[0, 0] = np.nan
        with self.assertRaises(ValueError):
            model.insert_prefix(boundary, prefix)
        with self.assertRaises(ValueError):
            model.insert_prefix(np.full((5, 6), np.inf, dtype=np.float32), None)

    def test_batched_boundaries_and_scoring_match_single_sequence_forward(self):
        rng = np.random.default_rng(7)
        hidden_dim, vocab, num_layers = 4, 12, 2
        head_dim, num_heads, num_kv_heads = 2, 2, 1
        intermediate = 8

        def matrix(rows, cols):
            return rng.normal(0.0, 0.15, size=(rows, cols)).astype(np.float32)

        class TinySmolEngine:
            pass

        engine = TinySmolEngine()
        engine.hidden_size = hidden_dim
        engine.num_layers = num_layers
        engine.num_heads = num_heads
        engine.num_kv_heads = num_kv_heads
        engine.head_dim = head_dim
        engine.kv_groups = num_heads // num_kv_heads
        engine.eps = 1e-5
        engine.embed_tokens = matrix(vocab, hidden_dim)
        engine.final_norm = np.ones(hidden_dim, dtype=np.float32)
        engine.cos_cache = np.ones((64, head_dim), dtype=np.float32)
        engine.sin_cache = np.zeros((64, head_dim), dtype=np.float32)

        def rmsnorm(x, w, eps=1e-5):
            rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
            return (x / rms) * w

        engine._rmsnorm = rmsnorm
        engine.layers = [
            {
                "in_norm": np.ones(hidden_dim, dtype=np.float32),
                "q": matrix(num_heads * head_dim, hidden_dim),
                "k": matrix(num_kv_heads * head_dim, hidden_dim),
                "v": matrix(num_kv_heads * head_dim, hidden_dim),
                "o": matrix(hidden_dim, num_heads * head_dim),
                "post_norm": np.ones(hidden_dim, dtype=np.float32),
                "gate": matrix(intermediate, hidden_dim),
                "up": matrix(intermediate, hidden_dim),
                "down": matrix(hidden_dim, intermediate),
            }
            for _ in range(num_layers)
        ]

        model = relay_atlas_probe.AtlasFamilyModel(
            model_id="tiny-smol",
            revision="rev",
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            tokenizer=_FakeTokenizer(),
            engine_kind="smollm2",
            engine=engine,
            helpers={
                "forward_hooked": run_causal_relay_audit.forward_hooked,
                "log_softmax_f64": run_causal_relay_audit.log_softmax_f64,
            },
        )

        texts = ["alpha", "alpha", "alpha"]
        # Integer token ids are not needed because boundaries_batch uses the tokenizer.
        tokenized = {"a": [1], "bb": [2, 3, 4], "ccc": [5, 6]}
        model._token_ids = lambda text: tokenized[text]
        layers = [0, 1, 2]
        batched_boundaries = model.boundaries_batch(["a", "bb", "ccc"], layers)
        self.assertEqual(len(batched_boundaries), 3)
        for text, result in zip(["a", "bb", "ccc"], batched_boundaries):
            for layer in layers:
                single = model.boundary(text, layer)
                self.assertEqual(result[layer].shape, single.shape)
                np.testing.assert_allclose(result[layer], single, atol=1e-5, rtol=1e-5)

        cases = [
            (
                rng.normal(size=(5, hidden_dim)).astype(np.float32),
                0,
                None,
                2,
                5,
            ),
            (
                rng.normal(size=(5, hidden_dim)).astype(np.float32),
                1,
                rng.normal(size=(4, hidden_dim)).astype(np.float32),
                3,
                7,
            ),
            (
                rng.normal(size=(7, hidden_dim)).astype(np.float32),
                2,
                None,
                1,
                9,
            ),
        ]
        pairs = model.score_pairs_batch(cases)
        for (boundary, layer, prefix_slots, target, alternate), pair in zip(cases, pairs):
            logprobs = model.logprobs_from_boundary(boundary, layer, prefix_slots)
            self.assertAlmostEqual(pair[0], float(logprobs[target]), places=5)
            self.assertAlmostEqual(pair[1], float(logprobs[alternate]), places=5)


if __name__ == "__main__":
    unittest.main()
