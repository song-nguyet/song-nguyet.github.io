#!/usr/bin/env python3
"""Tests for the U8 v4 contextual hidden-state privacy pilot."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

import numpy as np

from bench import privacy_adaptive_pilot as pap
from bench import privacy_contextual_pilot as pcp
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result


class RuleEmbedder:
    def encode_texts(self, texts):
        rows = []
        for text in texts:
            v = np.zeros(6, dtype=np.float32)
            if any(word in text for word in pcp.SENSITIVE_GROUP_1_COUNTRIES):
                v[0] = 1.0
            elif any(word in text for word in pcp.SENSITIVE_GROUP_0_COUNTRIES):
                v[0] = -1.0
            if any(word in text for word in pcp.UTILITY_GROUP_1_WORDS):
                v[1] = 1.0
            elif any(word in text for word in pcp.UTILITY_GROUP_0_WORDS):
                v[1] = -1.0
            norm = float(np.linalg.norm(v))
            if norm <= 1e-12:
                raise AssertionError(f"unmatched fake text: {text!r}")
            rows.append(v / norm)
        return np.stack(rows, axis=0)


class TestPrivacyContextualPilot(unittest.TestCase):
    def test_frozen_threat_model_pinned(self):
        path = pcp.THREAT_MODEL_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(model["split_id"], pcp.SPLIT_ID)
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertEqual(
            model["defense"]["conditions"], list(pcp.CONDITIONS)
        )
        self.assertEqual(model["data"]["seeds"], list(pcp.DEFAULT_SEEDS))
        self.assertEqual(
            model["embedding_channel"]["method"].startswith(
                "final-layer contextual hidden states"
            ),
            True,
        )
        self.assertIn("bca", model["coverage_check"]["methods"])
        sums = (pcp.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(pcp.threat_model_sha256(), digest)

    def test_cluster_scrub_and_pca_defenses(self):
        rng = np.random.default_rng(5)
        n_tr, n_te = 80, 40
        s_tr = np.array([0, 1] * (n_tr // 2))
        s_te = np.array([0, 1] * (n_te // 2))
        y_tr = rng.permutation(np.array([0, 1] * (n_tr // 2)))
        y_te = rng.permutation(np.array([0, 1] * (n_te // 2)))
        x_tr = np.column_stack([
            2.0 * s_tr + rng.normal(0.0, 0.2, size=n_tr),
            4.0 * y_tr + rng.normal(0.0, 0.2, size=n_tr),
            rng.normal(0.0, 0.2, size=(n_tr, 4)),
        ])
        x_te = np.column_stack([
            2.0 * s_te + rng.normal(0.0, 0.2, size=n_te),
            4.0 * y_te + rng.normal(0.0, 0.2, size=n_te),
            rng.normal(0.0, 0.2, size=(n_te, 4)),
        ])
        tr_c, te_c = pcp.cluster_scrub_transform(x_tr, s_tr, x_te, k=4, seed=0)
        self.assertEqual(tr_c.shape, x_tr.shape)
        self.assertEqual(te_c.shape, x_te.shape)
        self.assertTrue(np.all(np.isfinite(tr_c)) and np.all(np.isfinite(te_c)))
        util_c = pap._centroid_accuracy(tr_c, y_tr, te_c, y_te)
        auc_c = pap._auc_from_scores(
            s_te, pap._centroid_scores(tr_c, s_tr, te_c)
        )
        self.assertGreater(util_c, 0.85)
        self.assertLess(auc_c, 0.75)

        tr_p, te_p = pcp.pca_truncate_transform(
            x_tr, s_tr, x_te, components=4
        )
        self.assertEqual(tr_p.shape, (n_tr, 4))
        self.assertEqual(te_p.shape, (n_te, 4))
        self.assertTrue(np.all(np.isfinite(tr_p)) and np.all(np.isfinite(te_p)))
        util_p = pap._centroid_accuracy(tr_p, y_tr, te_p, y_te)
        self.assertGreater(util_p, 0.75)

        with self.assertRaises(ValueError):
            pcp.kmeans_fit(x_tr, 0)
        with self.assertRaises(ValueError):
            pcp.cluster_scrub_transform(x_tr, s_tr, x_te, k=n_tr + 1)
        with self.assertRaises(ValueError):
            pcp.pca_truncate_transform(x_tr, s_tr, x_te, components=0)

    def test_bca_interval_and_coverage_methods(self):
        labels = np.array([0, 1] * 30)
        scores = np.concatenate([
            np.linspace(0.0, 1.0, 30),
            np.linspace(2.0, 3.0, 30),
        ])
        labels = np.array([0] * 30 + [1] * 30)
        boot = pap._bootstrap_auc_samples(
            labels, scores, np.random.default_rng(3), 50
        )
        lo, hi = pcp.bca_auc_interval(labels, scores, boot, 0.95)
        self.assertLessEqual(lo, hi)
        self.assertTrue(np.isfinite(lo) and np.isfinite(hi))
        out = pcp.coverage_check(
            replicates=3,
            n_train=40,
            n_test=24,
            bootstrap_resamples=12,
            reference_rows=128,
        )
        self.assertIn("percentile_coverage_fraction", out)
        self.assertIn("bca_coverage_fraction", out)
        self.assertGreaterEqual(out["percentile_coverage_fraction"], 0.0)
        self.assertLessEqual(out["percentile_coverage_fraction"], 1.0)
        self.assertGreaterEqual(out["bca_coverage_fraction"], 0.0)
        self.assertLessEqual(out["bca_coverage_fraction"], 1.0)

    def test_run_pilot_envelope_with_fake_embedder(self):
        report = pcp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-rule-embedder", "revision": "unit"}],
            embedder=RuleEmbedder(),
            seeds=(7,),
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
        self.assertEqual(report["split"]["split_id"], pcp.SPLIT_ID)
        self.assertEqual(report["split"]["split_sha256"], pcp.threat_model_sha256())
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], len(pcp.CONDITIONS))
        rows = {row["id"]: row for row in metrics["rows"]}
        self.assertEqual(set(rows), set(pcp.CONDITIONS))
        for row in rows.values():
            self.assertEqual(
                row["embedding_bytes_per_item_f32"],
                row["input_embedding_dim"] * 4,
            )
            self.assertEqual(len(row["per_seed"]), 1)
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
                self.assertLessEqual(lo, row[metric] + 1e-9)
                self.assertGreaterEqual(hi, row[metric] - 1e-9)
                if metric != "utility":
                    blo, bhi = row["ci95_bca"][metric]
                    self.assertLessEqual(blo, bhi)
                    self.assertTrue(np.isfinite(blo) and np.isfinite(bhi))
        self.assertGreater(rows["raw"]["utility"], 0.9)
        self.assertGreater(
            rows["raw"]["leakage_adaptive_nb_auc"],
            rows["linear_erasure"]["leakage_adaptive_nb_auc"],
        )
        coverage = metrics["coverage_check"]
        self.assertEqual(coverage["replicates"], 4)
        self.assertIn("percentile_mean_ci_width", coverage)
        self.assertIn("bca_mean_ci_width", coverage)
        self.assertGreaterEqual(len(metrics["frontier"]), 1)
        self.assertEqual(len(report["artifacts"]), 4)

    def test_real_contextual_embedder_if_cached(self):
        model_dir = Path(
            os.environ.get("TMPDIR", "/data/user/0/ai.antigem/files/usr/tmp")
        ) / "smollm2_safetensors_cache"
        if not (model_dir / "model.safetensors").is_file() or not (
            model_dir / "tokenizer.json"
        ).is_file():
            self.skipTest("SmolLM2-135M cache not present")
        embedder = pcp.SmolContextualHiddenEmbedder(model_dir=model_dir)
        texts = [
            "Case 000: an application from France was approved by the review board.",
            "Case 001: an application from Japan was denied by the review board.",
        ]
        vecs = embedder.encode_texts(texts)
        self.assertEqual(vecs.shape, (2, embedder.hidden_size))
        self.assertEqual(embedder.hidden_size, 576)
        self.assertTrue(np.all(np.isfinite(vecs)))
        norms = np.linalg.norm(vecs.astype(np.float64), axis=1)
        np.testing.assert_allclose(norms, [1.0, 1.0], atol=1e-5)
        self.assertLess(float(vecs[0] @ vecs[1]), 0.999)
        self.assertEqual(len(embedder.backend.encode(texts[0])), 17)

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
            pcp.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            pcp.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            pcp.run_pilot(**{**kwargs, "seeds": ()})
        with self.assertRaises(ValueError):
            pcp.run_pilot(**{**kwargs, "n_train": 2})
        with self.assertRaises(ValueError):
            pcp.run_pilot(**{**kwargs, "n_test": 3})
        with self.assertRaises(ValueError):
            pcp.run_pilot(**{**kwargs, "bootstrap_resamples": 0})
        with self.assertRaises(ValueError):
            pcp.run_pilot(**{**kwargs, "coverage_replicates": 0})
        with self.assertRaises(ValueError):
            pcp.run_pilot(**{**kwargs, "embedder": object()})


if __name__ == "__main__":
    unittest.main()
