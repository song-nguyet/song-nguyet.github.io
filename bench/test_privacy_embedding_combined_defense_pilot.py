#!/usr/bin/env python3
"""Tests for the U8 v9 combined cluster+PCA defense sweep pilot."""
from __future__ import annotations

import json
import unittest

import numpy as np

from bench import privacy_adaptive_pilot as pap
from bench import privacy_embedding_combined_defense_pilot as pecdp
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result
from bench.test_privacy_contextual_pilot import RuleEmbedder


class TestPrivacyEmbeddingCombinedDefensePilot(unittest.TestCase):
    def test_frozen_v9_threat_model_pinned(self):
        path = pecdp.THREAT_MODEL_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(model["split_id"], pecdp.SPLIT_ID)
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertEqual(
            model["defense_sweep"]["conditions"], list(pecdp.CONDITIONS)
        )
        self.assertIn("cluster_8_pca_12", model["defense_sweep"]["conditions"])
        sums = (pecdp.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(pecdp.threat_model_sha256(), digest)

    def test_cluster_pca_transform_shapes_and_signal(self):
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
        tr, te = pecdp.cluster_pca_transform(
            x_tr, s_tr, x_te, k=4, components=2, seed=0
        )
        self.assertEqual(tr.shape, (n_tr, 2))
        self.assertEqual(te.shape, (n_te, 2))
        self.assertTrue(np.all(np.isfinite(tr)) and np.all(np.isfinite(te)))
        util = pap._centroid_accuracy(tr, y_tr, te, y_te)
        self.assertGreater(util, 0.85)
        with self.assertRaises(ValueError):
            pecdp.cluster_pca_transform(x_tr, s_tr, x_te, k=0, components=2)
        with self.assertRaises(ValueError):
            pecdp.cluster_pca_transform(x_tr, s_tr, x_te, k=4, components=0)

    def test_run_pilot_small_fake_embedder_envelope(self):
        artifacts = [
            "bench/privacy_embedding_combined_defense_pilot.py",
            "bench/splits/u8_privacy_embedding_combined_defense_threat_model_v9.json",
            "bench/results/test_v9.json",
            "bench/PRIVACY_FRONTIER_PILOT_V9.md",
        ]
        report = pecdp.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-rule-embedder", "revision": "unit"}],
            embedder=RuleEmbedder(),
            n_train=40,
            n_test=24,
            seeds=(7,),
            bootstrap_resamples=10,
            artifacts=artifacts,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U8-PRIVACY-FRONTIER")
        self.assertEqual(report["split"]["split_id"], pecdp.SPLIT_ID)
        self.assertEqual(report["split"]["split_sha256"], pecdp.threat_model_sha256())
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], len(pecdp.CONDITIONS))
        rows = {row["id"]: row for row in metrics["rows"]}
        self.assertEqual(set(rows), set(pecdp.CONDITIONS))
        for row in rows.values():
            for key in (
                "utility",
                "leakage_fixed_auc",
                "leakage_adaptive_nb_auc",
                "leakage_adaptive_ridge_auc",
                "leakage_adaptive_logistic_auc",
                "leakage_adaptive_knn_auc",
            ):
                self.assertIn(key, row)
                lo, hi = row["ci95"][key]
                self.assertLessEqual(lo, hi)
        self.assertGreaterEqual(len(metrics["frontier"]), 1)
        self.assertEqual(report["artifacts"], artifacts)

    def test_validation_errors(self):
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            embedder=RuleEmbedder(),
            n_train=40,
            n_test=24,
            seeds=(7,),
            bootstrap_resamples=8,
        )
        with self.assertRaises(ValueError):
            pecdp.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            pecdp.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            pecdp.run_pilot(**{**kwargs, "embedder": object()})
        with self.assertRaises(ValueError):
            pecdp.run_pilot(**{**kwargs, "n_train": 3})
        with self.assertRaises(ValueError):
            pecdp.run_pilot(**{**kwargs, "seeds": ()})
        with self.assertRaises(ValueError):
            pecdp.run_pilot(**{**kwargs, "bootstrap_resamples": 0})
        with self.assertRaises(ValueError):
            pecdp.run_pilot(**{**kwargs, "conditions": ("bogus",)})


if __name__ == "__main__":
    unittest.main()
