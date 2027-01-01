#!/usr/bin/env python3
"""Tests for the U4 trained/cost-matched latent-bus feasibility pilot (v5)."""
from __future__ import annotations

import hashlib
import unittest

import numpy as np

from bench import latent_economy_trained_bus_pilot as letbp
from bench.big_bets.validate_result import validate_result


class FakeEmbedder:
    hidden_size = 8

    def encode_texts(self, texts):
        rows = []
        for text in texts:
            h = hashlib.sha256(text.encode("utf-8")).digest()
            v = np.array([(h[i] % 23) / 23.0 for i in range(self.hidden_size)], dtype=np.float32)
            norm = float(np.linalg.norm(v))
            rows.append(v / norm)
        return np.stack(rows, axis=0)


class TestLatentEconomyTrainedBusPilot(unittest.TestCase):
    def test_run_pilot_small_envelope(self):
        artifacts = [
            "bench/latent_economy_trained_bus_pilot.py",
            "bench/results/test_u4_v5.json",
            "bench/LATENT_ECONOMY_PILOT_V5.md",
        ]
        report = letbp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-embedder", "revision": "unit"}],
            seeds=(7,),
            embedder=FakeEmbedder(),
            train_items_per_family=3,
            test_items_per_family=2,
            train_epochs=6,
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
        self.assertEqual(metrics["row_count"], 12)
        self.assertEqual(len(metrics["rows"]), 12)
        self.assertEqual(set(metrics["modes"]), set(letbp.MODES))
        modes = {row["mode"] for row in metrics["rows"]}
        families = {row["family"] for row in metrics["rows"]}
        self.assertEqual(modes, set(letbp.MODES))
        self.assertEqual(
            families, {"sum_chain", "role_permutation", "set_intersection"}
        )
        for mode in letbp.MODES:
            summary = metrics["modes"][mode]
            self.assertEqual(summary["overall"]["n_items"], 6)
            self.assertIn("accounting", summary)
            acc = summary["accounting"]
            self.assertEqual(
                acc["latent_bytes_per_sender"], letbp.LATENT_BYTES_PER_SENDER
            )
            if mode == "no_sender":
                self.assertEqual(acc["latent_payload_bytes_per_item"], 0.0)
            else:
                self.assertGreater(acc["latent_payload_bytes_per_item"], 0.0)
            for fam in ("sum_chain", "role_permutation", "set_intersection"):
                self.assertIn(fam, summary["per_family"])
                self.assertEqual(summary["per_family"][fam]["n"], 2)
        self.assertIn("training", metrics)
        train_info = metrics["training"]["seeds"]["7"]
        for fam in ("sum_chain", "role_permutation", "set_intersection"):
            self.assertTrue(np.isfinite(train_info[fam]["final_loss"]))
        self.assertLess(
            train_info["role_permutation"]["initial_loss"],
            train_info["set_intersection"]["initial_loss"],
        )
        self.assertEqual(
            metrics["latent_budget"]["latent_dtype"], "float16"
        )
        self.assertEqual(report["artifacts"], artifacts)

    def test_validation_errors(self):
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            seeds=(7,),
            embedder=FakeEmbedder(),
            train_items_per_family=1,
            test_items_per_family=1,
            train_epochs=1,
        )
        with self.assertRaises(ValueError):
            letbp.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            letbp.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            letbp.run_pilot(**{**kwargs, "seeds": ()})
        with self.assertRaises(ValueError):
            letbp.run_pilot(**{**kwargs, "embedder": object()})
        with self.assertRaises(ValueError):
            letbp.run_pilot(**{**kwargs, "train_items_per_family": 0})
        with self.assertRaises(ValueError):
            letbp.run_pilot(**{**kwargs, "test_items_per_family": 0})
        with self.assertRaises(ValueError):
            letbp.run_pilot(**{**kwargs, "train_epochs": 0})


if __name__ == "__main__":
    unittest.main()
