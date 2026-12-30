#!/usr/bin/env python3
"""Tests for the U6 CPU vision/video encoder feasibility audit."""
from __future__ import annotations

import shutil
import unittest

import numpy as np

from bench import counterfactual_cross_modal as cm
from bench import counterfactual_pilot as cp
from bench import cpu_vision_video_audit as cva
from bench.big_bets.validate_result import validate_result


class TestCpuVisionVideoAudit(unittest.TestCase):
    def test_grid_tokens_render_and_patch_decode_roundtrip(self):
        for size in (4, 5, 6):
            tasks = cp.generate_size_tasks(size, items_per_family=1)
            for task in tasks:
                tokens = cva.grid_token_map(task)
                self.assertEqual(len(tokens), size)
                self.assertTrue(all(len(row) == size for row in tokens))
                frame = cva.render_grid_frame(task, cell_size=8)
                self.assertEqual(frame.shape, (size * 8, size * 8, 3))
                self.assertEqual(frame.dtype, np.uint8)
                decoded = cva.decode_patch_tokens(frame, size, cell_size=8)
                self.assertEqual(decoded, tokens)

        task = cp.generate_size_tasks(4, items_per_family=1)[0]
        tokens = cva.grid_token_map(task)
        self.assertEqual(tokens[task["spec"]["start"][0]][task["spec"]["start"][1]], cva.TOKEN_START)
        self.assertEqual(tokens[task["spec"]["goal"][0]][task["spec"]["goal"][1]], cva.TOKEN_GOAL)
        self.assertEqual(tokens[1][0], cva.TOKEN_OBSTACLE)

    def test_png_roundtrip_if_pil_available(self):
        if shutil.which("python3") is None:
            self.skipTest("python3 unavailable")
        try:
            import PIL  # noqa: F401
        except Exception:
            self.skipTest("PIL unavailable")
        tasks = cp.generate_size_tasks(4, items_per_family=1)
        raw_total = 0
        encoded_total = 0
        for task in tasks:
            frame = cva.render_grid_frame(task, cell_size=8)
            data = cva.encode_png_bytes(frame)
            decoded = cva.decode_png_bytes(data)
            self.assertEqual(decoded.shape, frame.shape)
            np.testing.assert_array_equal(decoded, frame)
            self.assertEqual(
                cva.decode_patch_tokens(decoded, 4, cell_size=8),
                cva.grid_token_map(task),
            )
            raw_total += frame.nbytes
            encoded_total += len(data)
        self.assertGreater(encoded_total, 0)
        self.assertLess(encoded_total, raw_total)

    def test_video_roundtrip_if_ffmpeg_available(self):
        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg unavailable")
        task = cp.generate_size_tasks(4, items_per_family=1)[0]
        frame = cva.render_grid_frame(task, cell_size=16)
        frames = [frame for _ in range(3)]
        data = cva.encode_mp4_bytes(frames, width=64, height=64, fps=4)
        self.assertGreater(len(data), 0)
        decoded = cva.decode_mp4_frames(data, width=64, height=64)
        self.assertEqual(len(decoded), 3)
        expected = cva.grid_token_map(task)
        for decoded_frame in decoded:
            self.assertEqual(decoded_frame.shape, (64, 64, 3))
            self.assertEqual(
                cva.decode_patch_tokens(decoded_frame, 4, cell_size=16),
                expected,
            )

    def test_cache_scan_reports_structured_result(self):
        out = cva.scan_local_vision_caches(cva.TMP_ROOT)
        self.assertIsInstance(out["pretrained_vision_encoder_cache_found"], bool)
        self.assertIsInstance(out["candidates"], list)
        self.assertIn("scan_scope", out)

    def test_run_pilot_builds_valid_envelope(self):
        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg unavailable")
        try:
            import PIL  # noqa: F401
        except Exception:
            self.skipTest("PIL unavailable")
        report = cva.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "cpu-codec-patch-encoder", "revision": "unit"}],
            seeds=(7,),
            sizes=(4,),
            repeats=1,
            items_per_family=1,
            cell_size=16,
            frames_per_item=2,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U6-COUNTERFACTUAL-WORLD-MODEL")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertTrue(report["jepa_track_separate"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], len(metrics["rows"]))
        self.assertEqual({row["variant"] for row in metrics["rows"]}, {"png_still", "mp4_video"})
        for row in metrics["rows"]:
            self.assertAlmostEqual(row["patch_token_accuracy"], 1.0)
            self.assertGreater(row["encoded_bytes_per_item"], 0)
            self.assertLess(row["encoded_bytes_per_item"], row["raw_bytes_per_item"])
            self.assertGreater(row["encode_ms_per_item"], 0.0)
            self.assertGreater(row["decode_ms_per_item"], 0.0)
        self.assertFalse(metrics["cache_audit"]["pretrained_vision_encoder_cache_found"])
        self.assertEqual(len(report["artifacts"]), 3)

    def test_validation_errors(self):
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            sizes=(4,),
            repeats=1,
            items_per_family=1,
        )
        with self.assertRaises(ValueError):
            cva.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            cva.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            cva.run_pilot(**{**kwargs, "sizes": ()})
        with self.assertRaises(ValueError):
            cva.run_pilot(**{**kwargs, "sizes": (3,)})
        with self.assertRaises(ValueError):
            cva.run_pilot(**{**kwargs, "repeats": 0})
        with self.assertRaises(ValueError):
            cva.run_pilot(**{**kwargs, "items_per_family": 0})
        with self.assertRaises(ValueError):
            cva.run_pilot(**{**kwargs, "cell_size": 3})


if __name__ == "__main__":
    unittest.main()
