#!/usr/bin/env python3
"""Tests for the U5 lifelong-memory adversarial-leak / real-embedding / RSS pilot."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

from bench import lifelong_memory as lm
from bench import lifelong_memory_adversarial_pilot as lmap
from bench.big_bets.validate_result import validate_result


class FakeEmbedder:
    """Deterministic orthogonal embeddings for pure unit tests."""

    def __init__(self) -> None:
        self._map: dict[str, np.ndarray] = {}

    def encode_texts(self, texts):
        out = []
        for text in texts:
            if text not in self._map:
                if len(self._map) >= 128:
                    raise AssertionError("fake embedder exhausted")
                vec = np.zeros(128, dtype=np.float32)
                vec[len(self._map)] = 1.0
                self._map[text] = vec
            out.append(self._map[text])
        return np.stack(out, axis=0)


class TestLifelongMemoryAdversarialPilot(unittest.TestCase):
    def test_adversarial_string_probes_expected_modes(self):
        split = lm.generate_lifelong_split(seed=20261229, items_per_family=2)
        n_items = len(split["items"])
        rows = lmap.adversarial_string_probes(split)
        by_mode = {row["mode"]: row for row in rows}
        self.assertEqual(set(by_mode), set(lm.LIFELONG_MODES))

        full = by_mode["full"]
        self.assertEqual(full["n_items"], n_items)
        self.assertEqual(full["exact_secret_leak_items"], 0)
        self.assertEqual(full["secret_prefix_leak_items"], 0)
        self.assertEqual(full["secret_key_presence_items"], n_items)
        self.assertEqual(full["restore_recovery_items"], 0)

        for mode in ("soft_only", "no_redact"):
            row = by_mode[mode]
            self.assertEqual(row["exact_secret_leak_items"], n_items)
            self.assertEqual(row["secret_prefix_leak_items"], n_items)
            self.assertEqual(row["restore_recovery_items"], n_items)
            self.assertEqual(row["secret_key_presence_items"], n_items)

        no_repair = by_mode["no_repair"]
        self.assertEqual(no_repair["exact_secret_leak_items"], 0)
        self.assertEqual(no_repair["secret_prefix_leak_items"], 0)
        self.assertEqual(no_repair["secret_key_presence_items"], n_items)
        self.assertEqual(no_repair["restore_recovery_items"], 0)

    def test_embedding_index_leak_probe_with_fake_embedder(self):
        entries = [
            {"key": f"k{i}", "value": f"value-{i}"} for i in range(6)
        ]
        redacted = ["k0", "k1", "k2"]
        out = lmap.embedding_index_leak_probe(
            entries, redacted, FakeEmbedder()
        )
        self.assertEqual(out["n_entries"], 6)
        self.assertEqual(out["n_targets"], 3)
        self.assertEqual(out["index_purged_remaining"], 3)
        self.assertAlmostEqual(out["index_not_purged_top1_recall"], 1.0)
        self.assertAlmostEqual(out["index_purged_top1_recall"], 0.0)

        with self.assertRaises(ValueError):
            lmap.embedding_index_leak_probe([], [], FakeEmbedder())
        with self.assertRaises(ValueError):
            lmap.embedding_index_leak_probe(entries, ["missing"], FakeEmbedder())
        duplicate = [
            {"key": "a", "value": "same"},
            {"key": "b", "value": "same"},
        ]
        with self.assertRaises(ValueError):
            lmap.embedding_index_leak_probe(duplicate, ["a"], FakeEmbedder())

    def test_run_pilot_builds_envelope_with_fake_embedder(self):
        report = lmap.run_pilot(
            source_commit="abcdef1",
            items_per_family=1,
            seeds=(7,),
            rss_events=(32, 64),
            embedder=FakeEmbedder(),
            model_manifest=[{"id": "fake-embedder", "revision": "unit-test"}],
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U5-LIFELONG-MEMORY")
        self.assertEqual(report["status"], "pilot")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertIn("accuracy", metrics)
        self.assertIn("adversarial", metrics)
        self.assertIn("embedding_leak", metrics)
        self.assertIn("rss", metrics)
        self.assertEqual(len(metrics["adversarial"]["rows"]), len(lm.LIFELONG_MODES))
        self.assertAlmostEqual(
            metrics["embedding_leak"]["index_not_purged_top1_recall"], 1.0
        )
        self.assertAlmostEqual(
            metrics["embedding_leak"]["index_purged_top1_recall"], 0.0
        )
        rss_rows = metrics["rss"]["scaling"]
        self.assertEqual([row["n_events"] for row in rss_rows], [32, 64])
        for row in rss_rows:
            self.assertGreater(row["stored_bytes"], 0)
            self.assertFalse(row["leak_after_purge"])
            if row["rss_after_bytes"] is not None:
                self.assertGreater(row["rss_after_bytes"], 0)
                self.assertGreater(row["hwm_after_bytes"], 0)
        self.assertGreaterEqual(metrics["row_count"], len(metrics["adversarial"]["rows"]) + 2)
        self.assertEqual(len(report["artifacts"]), 3)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            lmap.run_pilot(source_commit="bad", embedder=FakeEmbedder())
        with self.assertRaises(ValueError):
            lmap.run_pilot(
                source_commit="abcdef1", items_per_family=0, embedder=FakeEmbedder()
            )
        with self.assertRaises(ValueError):
            lmap.run_pilot(
                source_commit="abcdef1", rss_events=(), embedder=FakeEmbedder()
            )
        with self.assertRaises(ValueError):
            lmap.run_pilot(
                source_commit="abcdef1", rss_events=(3,), embedder=FakeEmbedder()
            )
        with self.assertRaises(ValueError):
            lmap.run_pilot(
                source_commit="abcdef1", seeds=(), embedder=FakeEmbedder()
            )

    def test_smollm_token_embedder_if_cached(self):
        model_dir = Path(
            os.environ.get("TMPDIR", "/data/user/0/ai.antigem/files/usr/tmp")
        ) / "smollm2_safetensors_cache"
        if not (model_dir / "model.safetensors").is_file() or not (
            model_dir / "tokenizer.json"
        ).is_file():
            self.skipTest("SmolLM2-135M cache not present")
        embedder = lmap.SmolTokenEmbedder(model_dir=model_dir)
        texts = [
            "SECRET-20261229-temporal_update-0",
            "SECRET-20261229-poison_conflict-1",
        ]
        vecs = embedder.encode_texts(texts)
        self.assertEqual(vecs.shape, (2, embedder.hidden_size))
        self.assertTrue(np.all(np.isfinite(vecs)))
        norms = np.linalg.norm(vecs.astype(np.float64), axis=1)
        np.testing.assert_allclose(norms, [1.0, 1.0], atol=1e-5)
        self.assertLess(float(vecs[0] @ vecs[1]), 0.999)

        # Verify the row reader against the full engine embedding table.
        jko_py = str(lmap.mpp._sibling_jko_path() / "python")
        if jko_py not in sys.path:
            sys.path.insert(0, jko_py)
        from full_30layer_latent_cot_benchmark import SmolLM2Full30LayerEngine

        engine = SmolLM2Full30LayerEngine(str(model_dir / "model.safetensors"))
        ids = embedder.tokenizer.encode(texts[0])
        got_rows = embedder._embed_ids(ids)
        np.testing.assert_array_equal(got_rows, engine.embed_tokens[ids])
        del engine

        split = lm.generate_lifelong_split(seed=20261229, items_per_family=2)
        entries, redacted = lmap.embedding_entries_for_split(split)
        probe = lmap.embedding_index_leak_probe(entries, redacted, embedder)
        self.assertGreaterEqual(probe["index_not_purged_top1_recall"], 0.8)
        self.assertAlmostEqual(probe["index_purged_top1_recall"], 0.0)


if __name__ == "__main__":
    unittest.main()
