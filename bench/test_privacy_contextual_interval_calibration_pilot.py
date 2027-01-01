#!/usr/bin/env python3
"""Tests for the U8 v11 contextual-channel interval calibration pilot."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

import numpy as np

from bench import privacy_embedding_interval_calibration_pilot as peicp
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result
from bench.test_privacy_contextual_pilot import RuleEmbedder


class TestPrivacyContextualIntervalCalibrationPilot(unittest.TestCase):
    def test_frozen_v11_threat_model_pinned(self):
        path = peicp.THREAT_MODEL_V11_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            model["split_id"], "u8-privacy-contextual-interval-calibration-v11"
        )
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertIn(
            "boundary 6", model["embedding_channel"]["method"]
        )
        self.assertEqual(model["embedding_channel"]["layer_boundary"], 6)
        self.assertEqual(model["replicates"]["replicates"], 40)
        self.assertEqual(model["reference"]["rows"], 400)
        sums = (peicp.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(peicp.threat_model_sha256(path), digest)

    def test_boundary_hidden_embedder_if_cached(self):
        model_dir = Path(
            os.environ.get("TMPDIR", "/data/user/0/ai.antigem/files/usr/tmp")
        ) / "smollm2_safetensors_cache"
        if not (model_dir / "model.safetensors").is_file() or not (
            model_dir / "tokenizer.json"
        ).is_file():
            self.skipTest("SmolLM2-135M cache not present")
        embedder = peicp.SmolBoundaryHiddenEmbedder(
            model_dir=model_dir, boundary=6
        )
        texts = [
            "Case 000: an application from France was approved by the review board.",
            "Case 001: an application from Japan was denied by the review board.",
        ]
        vecs = embedder.encode_texts(texts)
        self.assertEqual(vecs.shape, (2, 576))
        self.assertTrue(np.all(np.isfinite(vecs)))
        norms = np.linalg.norm(vecs.astype(np.float64), axis=1)
        np.testing.assert_allclose(norms, [1.0, 1.0], atol=1e-5)
        self.assertLess(float(vecs[0] @ vecs[1]), 0.999)

    def test_run_pilot_v11_fake_embedder_envelope(self):
        artifacts = [
            "bench/privacy_embedding_interval_calibration_pilot.py",
            "bench/splits/u8_privacy_contextual_interval_calibration_threat_model_v11.json",
            "bench/results/test_v11.json",
            "bench/PRIVACY_FRONTIER_PILOT_V11.md",
        ]
        report = peicp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-rule-embedder", "revision": "unit"}],
            embedder=RuleEmbedder(),
            reference_rows=64,
            replicates=4,
            n_train=32,
            n_test=16,
            bootstrap_resamples=8,
            floor_grid=(0.01, 0.05),
            target_coverage=0.9,
            tolerance=0.05,
            sigma=0.25,
            threat_model_path=peicp.THREAT_MODEL_V11_PATH,
            artifacts=artifacts,
        )
        self.assertEqual(
            report["split"]["split_id"],
            "u8-privacy-contextual-interval-calibration-v11",
        )
        self.assertEqual(
            report["split"]["split_sha256"],
            peicp.threat_model_sha256(peicp.THREAT_MODEL_V11_PATH),
        )
        self.assertEqual(validate_result(report), [])
        self.assertEqual(report["metrics"]["row_count"], 4)
        self.assertEqual(
            [row["method"] for row in report["metrics"]["rows"]],
            list(peicp.METHODS),
        )
        self.assertEqual(report["artifacts"], artifacts)
        self.assertEqual(
            report["metrics"]["embedding_channel"]["layer_boundary"], 6
        )


if __name__ == "__main__":
    unittest.main()
