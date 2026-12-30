#!/usr/bin/env python3
"""Tests for the U8 adaptive-attacker privacy pilot and frozen threat model."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from bench import privacy_adaptive_pilot as pap
from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result


class TestPrivacyAdaptivePilot(unittest.TestCase):
    def test_frozen_threat_model_file_is_pinned_and_well_formed(self):
        path = pap.THREAT_MODEL_PATH
        self.assertTrue(path.is_file())
        model = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(model["split_id"], pap.SPLIT_ID)
        self.assertTrue(model["development_only"])
        self.assertFalse(model["confirmatory_claim"])
        self.assertIn("attacker_family", model)
        self.assertIn("adaptive", model["attacker_family"])
        self.assertGreaterEqual(model["bootstrap"]["resamples"], 100)
        self.assertEqual(model["defense"]["strengths"], list(pap.DEFAULT_STRENGTHS))
        sums = (pap.BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        digest = pf.canonical_json_sha256(model)
        self.assertIn(f"{digest}  {path.name}", sums)
        self.assertEqual(pap.threat_model_sha256(), digest)

    def test_adaptive_attackers_detect_signal(self):
        rng = np.random.default_rng(5)
        n_train, n_test = 120, 60
        y_tr = np.array([0, 1] * (n_train // 2))
        y_te = np.array([0, 1] * (n_test // 2))
        x_tr = rng.normal(size=(n_train, 4))
        x_te = rng.normal(size=(n_test, 4))
        x_tr[:, 1] += 2.0 * y_tr
        x_te[:, 1] += 2.0 * y_te
        nb = pap.gaussian_nb_auc(x_tr, y_tr, x_te, y_te)
        ridge = pap.ridge_linear_auc(x_tr, y_tr, x_te, y_te)
        self.assertGreater(nb, 0.85)
        self.assertGreater(ridge, 0.85)
        self.assertGreaterEqual(pf.tpr_at_fpr(
            [1.5 + i * 0.01 for i in range(20)],
            [0.0 for _ in range(20)],
            max_fpr=0.05,
        ), 0.9)

    def test_run_pilot_builds_frozen_threat_model_envelope(self):
        report = pap.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-adaptive-channel", "revision": "v2-dev"}],
            seeds=(7, 11),
            n_train=128,
            n_test=64,
            bootstrap_resamples=80,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U8-PRIVACY-FRONTIER")
        self.assertEqual(report["split"]["split_id"], pap.SPLIT_ID)
        self.assertEqual(report["split"]["split_sha256"], pap.threat_model_sha256())
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], len(pap.DEFAULT_STRENGTHS))
        self.assertEqual(len(metrics["rows"]), len(pap.DEFAULT_STRENGTHS))
        rows = {row["id"]: row for row in metrics["rows"]}
        self.assertEqual(set(rows), {f"defense_{s:.2f}" for s in pap.DEFAULT_STRENGTHS})
        for row in rows.values():
            self.assertGreater(row["utility"], 0.7)
            self.assertIn("leakage_fixed_auc", row)
            self.assertIn("leakage_adaptive_auc", row)
            self.assertIn("leakage_adaptive_ridge_auc", row)
            self.assertEqual(row["bytes"], 256)
            self.assertEqual(len(row["per_seed"]), 2)
            for key in ("utility", "leakage_fixed_auc", "leakage_adaptive_auc"):
                lo, hi = row["ci95"][key]
                self.assertLessEqual(lo, hi)
                self.assertLessEqual(lo, row[key] + 1e-9)
                self.assertGreaterEqual(hi, row[key] - 1e-9)
        self.assertGreater(rows["defense_0.00"]["leakage_adaptive_auc"], 0.80)
        self.assertLess(rows["defense_1.00"]["leakage_adaptive_auc"], 0.75)
        self.assertGreaterEqual(len(metrics["frontier"]), 1)
        self.assertEqual(metrics["bootstrap"]["resamples"], 80)

    def test_validation_errors(self):
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            seeds=(7,),
            n_train=64,
            n_test=32,
            bootstrap_resamples=20,
        )
        with self.assertRaises(ValueError):
            pap.run_pilot(**{**kwargs, "source_commit": "bad"})
        with self.assertRaises(ValueError):
            pap.run_pilot(**{**kwargs, "model_manifest": []})
        with self.assertRaises(ValueError):
            pap.run_pilot(**{**kwargs, "seeds": ()})
        with self.assertRaises(ValueError):
            pap.run_pilot(**{**kwargs, "strengths": (1.2,)})
        with self.assertRaises(ValueError):
            pap.run_pilot(**{**kwargs, "n_train": 2})
        with self.assertRaises(ValueError):
            pap.run_pilot(**{**kwargs, "bootstrap_resamples": 0})


if __name__ == "__main__":
    unittest.main()
