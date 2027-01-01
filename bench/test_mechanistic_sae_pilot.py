#!/usr/bin/env python3
"""Tests for the U7 Qwen layer-18 SAE baseline pilot (v9)."""
from __future__ import annotations

import hashlib
import unittest

import numpy as np

from bench import mechanistic_sae_pilot as msp
from bench.big_bets.validate_result import validate_result


class FakePatchingBackend:
    num_layers = 24
    hidden_size = 8

    def encode(self, text):
        if text == " yes":
            return [1]
        if text == " no":
            return [0]
        return [3, 5, (sum(ord(c) for c in text) % 89) + 7]

    def capture_states(self, sequences, boundary_layers):
        out = {}
        for layer in boundary_layers:
            arr = np.zeros((len(sequences), 3, self.hidden_size), dtype=np.float32)
            for i, seq in enumerate(sequences):
                arr[i, 0, 0] = seq[0] / 10.0
                arr[i, 1, 0] = seq[1] / 10.0
                arr[i, 2, 0] = seq[2] / 100.0
                arr[i, 2, 1] = float(layer) / 100.0
                arr[i, :, 2] = np.linspace(0.1, 0.3, 3)
                arr[i, :, 3] = 0.25
            out[int(layer)] = arr
        return out

    def continue_margin(self, layer, hidden_batch, yes_id, no_id):
        arr = np.asarray(hidden_batch, dtype=np.float64)
        last = arr[:, -1, :]
        return (last[:, 0] * 2.0 + last[:, 2] * 0.5) + float(layer) * 0.01


class TestMechanisticSaePilot(unittest.TestCase):
    def test_sae_training_decreases_loss(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(12, 8)).astype(np.float32)
        sae = msp.train_topk_sae(
            x, dict_size=16, top_k=3, epochs=40, lr=0.01, seed=0
        )
        self.assertLess(
            sae["reconstruction_mse_final"],
            sae["reconstruction_mse_initial"] * 0.8,
        )

    def test_run_pilot_small_envelope(self):
        artifacts = [
            "bench/mechanistic_sae_pilot.py",
            "bench/results/test_u7_v9.json",
            "bench/MECHANISTIC_PROBE_PILOT_V9.md",
        ]
        report = msp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-sae-backend", "revision": "unit"}],
            seeds=(7,),
            backend=FakePatchingBackend(),
            layers=(18,),
            train_facts=(("France", "Paris"), ("Japan", "Tokyo")),
            test_facts=(("Italy", "Rome"), ("Spain", "Madrid")),
            sae_dict_size=16,
            sae_top_k=4,
            sae_epochs=4,
            sae_top_features=3,
            artifacts=artifacts,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U7-MECHANISTIC-PROBE")
        self.assertEqual(report["status"], "pilot")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["layers"], [18])
        self.assertEqual(metrics["row_count"], 7)
        self.assertEqual(len(metrics["rows"]), 7)
        self.assertEqual(len(metrics["items"]), 2)
        modes = {row["mode"] for row in metrics["rows"]}
        for mode in (
            "full_patch",
            "probe_direction_patch",
            "random_direction_patch",
            "no_patch",
            "sae_feature_00",
            "sae_feature_01",
            "sae_feature_02",
        ):
            self.assertIn(mode, modes)
        self.assertEqual(
            len(metrics["sae_diagnostics"]["selected_features"]), 3
        )
        self.assertIn("reconstruction_mse_train", metrics["sae_diagnostics"])
        self.assertTrue(np.isfinite(metrics["sae_diagnostics"]["reconstruction_mse_train"]))
        self.assertIn("summary_by_layer", metrics)
        self.assertIn("probe_by_layer", metrics)
        self.assertIn("18", metrics["probe_by_layer"])
        self.assertEqual(report["artifacts"], artifacts)

    def test_validation_errors(self):
        backend = FakePatchingBackend()
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            seeds=(7,),
            backend=backend,
            layers=(18,),
            train_facts=(("France", "Paris"), ("Japan", "Tokyo")),
            test_facts=(("Italy", "Rome"), ("Spain", "Madrid")),
            sae_dict_size=16,
            sae_top_k=4,
            sae_epochs=2,
            sae_top_features=2,
        )
        with self.assertRaises(ValueError):
            msp.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            msp.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            msp.run_pilot(**{**kwargs, "seeds": ()})
        with self.assertRaises(ValueError):
            msp.run_pilot(**{**kwargs, "backend": object()})
        with self.assertRaises(ValueError):
            msp.run_pilot(**{**kwargs, "layers": ()})
        with self.assertRaises(ValueError):
            msp.run_pilot(**{**kwargs, "layers": (25,)})
        with self.assertRaises(ValueError):
            msp.run_pilot(**{**kwargs, "sae_dict_size": 0})
        with self.assertRaises(ValueError):
            msp.run_pilot(**{**kwargs, "sae_top_k": 0})
        with self.assertRaises(ValueError):
            msp.run_pilot(**{**kwargs, "sae_epochs": 0})
        with self.assertRaises(ValueError):
            msp.run_pilot(**{**kwargs, "sae_top_features": 0})
        with self.assertRaises(ValueError):
            msp.run_pilot(**{**kwargs, "sae_top_k": 200})
        with self.assertRaises(ValueError):
            msp.run_pilot(
                **{
                    **kwargs,
                    "test_facts": (("France", "Lyon"), ("Spain", "Madrid")),
                }
            )


if __name__ == "__main__":
    unittest.main()
