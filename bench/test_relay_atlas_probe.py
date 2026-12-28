from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench import relay_atlas_probe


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


if __name__ == "__main__":
    unittest.main()
