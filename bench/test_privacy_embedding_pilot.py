#!/usr/bin/env python3
"""Tests for the U8 real-embedding privacy pilot with broader attackers and coverage check."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

import numpy as np

from bench import lifelong_memory_adversarial_pilot as lmap
from bench import privacy_embedding_pilot as pep
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result


class RuleEmbedder:
    """Deterministic low-dimensional stand-in for real text embeddings."""

    def encode_texts(self, texts):
        rows = []
        for text in texts:
            v = np.zeros(6, dtype=np.float32)
            if any(word in text for word in pep.SENSITIVE_GROUP_1_COUNTRIES):
                v[0] = 1.0
            elif any(word in text for word in pep.SENSITIVE_GROUP_0_COUNTRIES):
                v[0] = -1.0
            if any(word in text for word in pep.UTILITY_GROUP_1_WORDS):
                v[1] = 1.0
            elif any(word in text for word in pep.UTILITY_GROUP_0_WORDS):
                v[1] = -1.0
            norm = float(np.linalg.norm(v))
            if norm <= 1e-12:
                raise AssertionError(f"unmatched fake text: {text!r}")
            rows.append(v / norm)
        return np.stack(rows, axis=0)


class TestPrivacyEmbeddingPilot(unittest.TestCase):
    def test_frozen_threat_model_pinned(self):
        path = pep.THREAT_MODEL_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(model["split_id"], pep.SPLIT_ID)
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertEqual(model["defense"]["strengths"], list(pep.DEFAULT_STRENGTHS))
        self.assertEqual(model["data"]["seeds"], list(pep.DEFAULT_SEEDS))
        self.assertEqual(
            model["embedding_channel"]["model_id"],
            "HuggingFaceTB/SmolLM2-135M",
        )
        self.assertIn("logistic_linear", model["attacker_family"]["adaptive"])
        self.assertIn("knn_cosine", model["attacker_family"]["adaptive"])
        sums = (pep.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(pep.threat_model_sha256(), digest)

    def test_scrub_and_direction_remove_sensitive_signal(self):
        rng = np.random.default_rng(5)
        y = np.array([0, 1] * 60)
        s = np.array([0, 1] * 60)
        x = np.column_stack([
            2.0 * s + rng.normal(0.0, 0.3, size=120),
            2.0 * y + rng.normal(0.0, 0.3, size=120),
            rng.normal(0.0, 1.0, size=(120, 2)),
        ])
        direction = pep.sensitive_direction(x, s)
        self.assertEqual(direction.shape, (4,))
        self.assertAlmostEqual(float(np.linalg.norm(direction)), 1.0)
        scrubbed = pep.scrub_sensitive_direction(x, direction, 1.0)
        np.testing.assert_allclose(scrubbed @ direction, 0.0, atol=1e-9)
        partial = pep.scrub_sensitive_direction(x, direction, 0.5)
        np.testing.assert_allclose(
            partial @ direction, 0.5 * (x @ direction), atol=1e-9
        )
        self.assertLess(float(np.std(partial[:, 0])), float(np.std(x[:, 0])))

    def test_broader_attackers_detect_signal(self):
        rng = np.random.default_rng(5)
        n_train, n_test = 120, 60
        y_tr = np.array([0, 1] * (n_train // 2))
        y_te = np.array([0, 1] * (n_test // 2))
        x_tr = rng.normal(size=(n_train, 4))
        x_te = rng.normal(size=(n_test, 4))
        x_tr[:, 1] += 2.0 * y_tr
        x_te[:, 1] += 2.0 * y_te
        self.assertGreater(pep.logistic_linear_auc(x_tr, y_tr, x_te, y_te), 0.85)
        self.assertGreater(pep.knn_cosine_auc(x_tr, y_tr, x_te, y_te), 0.85)

    def test_coverage_check_returns_fields(self):
        out = pep.coverage_check(
            replicates=4,
            n_train=40,
            n_test=24,
            bootstrap_resamples=15,
            reference_rows=128,
        )
        self.assertEqual(out["replicates"], 4)
        self.assertEqual(out["n_train"], 40)
        self.assertEqual(out["n_test"], 24)
        self.assertGreater(out["reference_auc"], 0.5)
        self.assertLessEqual(out["coverage_fraction"], 1.0)
        self.assertGreaterEqual(out["coverage_fraction"], 0.0)
        self.assertGreaterEqual(out["mean_ci_width"], 0.0)

    def test_run_pilot_envelope_with_fake_embedder(self):
        report = pep.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-rule-embedder", "revision": "unit"}],
            embedder=RuleEmbedder(),
            seeds=(7,),
            strengths=(0.0, 1.0),
            n_train=40,
            n_test=24,
            bootstrap_resamples=20,
            coverage_replicates=4,
            coverage_n_train=40,
            coverage_n_test=24,
            coverage_bootstrap_resamples=12,
            coverage_reference_rows=128,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U8-PRIVACY-FRONTIER")
        self.assertEqual(report["split"]["split_id"], pep.SPLIT_ID)
        self.assertEqual(report["split"]["split_sha256"], pep.threat_model_sha256())
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], 2)
        rows = metrics["rows"]
        self.assertEqual([r["id"] for r in rows], ["defense_0.00", "defense_1.00"])
        for row in rows:
            for metric in (
                "utility",
                "leakage_fixed_auc",
                "leakage_adaptive_nb_auc",
                "leakage_adaptive_ridge_auc",
                "leakage_adaptive_logistic_auc",
                "leakage_adaptive_knn_auc",
            ):
                self.assertIn(metric, row)
                lo, hi = row["ci95"][metric]
                self.assertLessEqual(lo, hi)
                self.assertLessEqual(lo, row[metric] + 1e-9)
                self.assertGreaterEqual(hi, row[metric] - 1e-9)
            self.assertEqual(len(row["per_seed"]), 1)
            self.assertEqual(row["embedding_bytes_per_item_f32"], row["embedding_dim"] * 4)
        self.assertGreater(rows[0]["leakage_adaptive_nb_auc"], 0.9)
        self.assertLess(
            rows[1]["leakage_adaptive_nb_auc"],
            rows[0]["leakage_adaptive_nb_auc"],
        )
        self.assertGreater(rows[0]["utility"], 0.9)
        self.assertGreater(rows[1]["utility"], 0.9)
        self.assertEqual(metrics["coverage_check"]["replicates"], 4)
        self.assertGreaterEqual(len(metrics["frontier"]), 1)
        self.assertEqual(len(report["artifacts"]), 4)

    def test_real_embedder_if_cached(self):
        model_dir = Path(
            os.environ.get("TMPDIR", "/data/user/0/ai.antigem/files/usr/tmp")
        ) / "smollm2_safetensors_cache"
        if not (model_dir / "model.safetensors").is_file() or not (
            model_dir / "tokenizer.json"
        ).is_file():
            self.skipTest("SmolLM2-135M cache not present")
        embedder = lmap.SmolTokenEmbedder(model_dir=model_dir)
        report = pep.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "HuggingFaceTB/SmolLM2-135M", "revision": "test"}],
            embedder=embedder,
            seeds=(7,),
            strengths=(0.0, 1.0),
            n_train=24,
            n_test=12,
            bootstrap_resamples=10,
            coverage_replicates=3,
            coverage_n_train=32,
            coverage_n_test=16,
            coverage_bootstrap_resamples=8,
            coverage_reference_rows=96,
        )
        self.assertEqual(validate_result(report), [])
        self.assertEqual(report["metrics"]["embedding_channel"]["hidden_size"], 576)
        self.assertEqual(len(report["metrics"]["rows"]), 2)
        for row in report["metrics"]["rows"]:
            self.assertEqual(row["embedding_bytes_per_item_f32"], 2304)
            self.assertTrue(np.isfinite(row["utility"]))
            self.assertGreaterEqual(row["utility"], 0.0)
            self.assertLessEqual(row["utility"], 1.0)

    def test_validation_errors(self):
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            embedder=RuleEmbedder(),
            n_train=32,
            n_test=16,
            bootstrap_resamples=10,
            coverage_replicates=2,
            coverage_n_train=24,
            coverage_n_test=12,
            coverage_bootstrap_resamples=8,
            coverage_reference_rows=64,
        )
        with self.assertRaises(ValueError):
            pep.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            pep.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            pep.run_pilot(**{**kwargs, "seeds": ()})
        with self.assertRaises(ValueError):
            pep.run_pilot(**{**kwargs, "strengths": (1.2,)})
        with self.assertRaises(ValueError):
            pep.run_pilot(**{**kwargs, "n_train": 2})
        with self.assertRaises(ValueError):
            pep.run_pilot(**{**kwargs, "n_test": 3})
        with self.assertRaises(ValueError):
            pep.run_pilot(**{**kwargs, "bootstrap_resamples": 0})
        with self.assertRaises(ValueError):
            pep.run_pilot(**{**kwargs, "coverage_replicates": 0})
        with self.assertRaises(ValueError):
            pep.run_pilot(**{**kwargs, "embedder": object()})


if __name__ == "__main__":
    unittest.main()
