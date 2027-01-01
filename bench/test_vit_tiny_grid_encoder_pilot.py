#!/usr/bin/env python3
"""Tests for the U6 pretrained ViT-Tiny grid-encoder feasibility pilot (v3)."""
from __future__ import annotations

import unittest

import numpy as np

from bench import vit_tiny_grid_encoder_pilot as vtep
from bench.big_bets.validate_result import validate_result


class FakeFrameEncoder:
    hidden_size = 8

    def encode_frames(self, frames):
        rows = []
        for frame in frames:
            arr = np.asarray(frame, dtype=np.float64)
            v = np.array(
                [
                    arr[..., 0].mean() / 255.0,
                    arr[..., 1].mean() / 255.0,
                    arr[..., 2].mean() / 255.0,
                    arr[0, 0, 0] / 255.0,
                    arr[0, 0, 1] / 255.0,
                    arr[-1, -1, 2] / 255.0,
                    float(arr.shape[0]),
                    float(arr.shape[1]),
                ],
                dtype=np.float64,
            )
            rows.append(v)
        return np.stack(rows, axis=0)


class TestVitTinyGridEncoderPilot(unittest.TestCase):
    def test_run_pilot_small_envelope(self):
        artifacts = [
            "bench/vit_tiny_grid_encoder_pilot.py",
            "bench/results/test_u6_v3.json",
            "bench/COUNTERFACTUAL_CROSS_MODAL_PILOT_V3.md",
        ]
        report = vtep.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-vit-grid-encoder", "revision": "unit"}],
            seeds=(7,),
            encoder=FakeFrameEncoder(),
            train_items=12,
            test_items=6,
            grid_size=4,
            cell_size=16,
            artifacts=artifacts,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U6-COUNTERFACTUAL-WORLD-MODEL")
        self.assertEqual(report["status"], "pilot")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], 4)
        self.assertEqual(len(metrics["rows"]), 4)
        self.assertEqual(
            [r["condition"] for r in metrics["rows"]],
            [
                "vit_raw_fp32",
                "vit_raw_fp16",
                "vit_pca16_fp16",
                "vit_pca8_fp16",
            ],
        )
        for row in metrics["rows"]:
            self.assertGreater(row["bytes_per_item"], 0)
            self.assertGreaterEqual(row["cell_accuracy"], 0.0)
            self.assertLessEqual(row["cell_accuracy"], 1.0)
            self.assertGreaterEqual(row["exact_grid_accuracy"], 0.0)
            self.assertLessEqual(row["exact_grid_accuracy"], 1.0)
        self.assertIn("patch_tokens_baseline", metrics["budgets"])
        self.assertIn("png_bytes_mean", metrics["budgets"])
        self.assertEqual(metrics["split"]["grid_size"], 4)
        self.assertEqual(metrics["split"]["train_items"], 12)
        self.assertEqual(metrics["split"]["test_items"], 6)
        self.assertIn("latency_ms", metrics)
        self.assertIn("median", metrics["latency_ms"])
        self.assertEqual(report["artifacts"], artifacts)

    def test_validation_errors(self):
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            seeds=(7,),
            encoder=FakeFrameEncoder(),
            train_items=12,
            test_items=6,
            grid_size=4,
            cell_size=16,
        )
        with self.assertRaises(ValueError):
            vtep.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            vtep.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            vtep.run_pilot(**{**kwargs, "seeds": ()})
        with self.assertRaises(ValueError):
            vtep.run_pilot(**{**kwargs, "encoder": object()})
        with self.assertRaises(ValueError):
            vtep.run_pilot(**{**kwargs, "train_items": 0})
        with self.assertRaises(ValueError):
            vtep.run_pilot(**{**kwargs, "test_items": 0})
        with self.assertRaises(ValueError):
            vtep.run_pilot(**{**kwargs, "grid_size": 3})
        with self.assertRaises(ValueError):
            vtep.run_pilot(**{**kwargs, "cell_size": 3})


if __name__ == "__main__":
    unittest.main()
