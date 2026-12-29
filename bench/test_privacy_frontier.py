#!/usr/bin/env python3
"""Synthetic tests for the U8 privacy-utility-detectability frontier scaffold."""
from __future__ import annotations

import json
import unittest

import numpy as np

from bench import privacy_frontier as pf
from bench.big_bets.validate_result import validate_result


class TestMetrics(unittest.TestCase):
    def test_roc_auc_and_tpr_at_fpr(self):
        self.assertEqual(pf.roc_auc([0.9, 0.8, 0.7], [0.1, 0.2, 0.3]), 1.0)
        self.assertEqual(pf.roc_auc([0.1, 0.2, 0.3], [0.9, 0.8, 0.7]), 0.0)
        self.assertEqual(pf.roc_auc([0.5, 0.5], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(pf.tpr_at_fpr([0.9, 0.8, 0.7, 0.6], [0.1, 0.2, 0.3, 0.4], max_fpr=0.25), 1.0)
        with self.assertRaises(ValueError):
            pf.roc_auc([], [0.1])
        with self.assertRaises(ValueError):
            pf.roc_auc([0.5], [float("nan")])
        with self.assertRaises(ValueError):
            pf.tpr_at_fpr([0.5], [0.1], max_fpr=0.0)

    def test_attribute_inference_auc_separable_and_chance(self):
        rng = np.random.default_rng(5)
        x0 = rng.normal(loc=0.0, scale=0.5, size=(40, 2))
        x1 = rng.normal(loc=4.0, scale=0.5, size=(40, 2))
        train_x = np.vstack([x0[:20], x1[:20]])
        train_y = np.array([0] * 20 + [1] * 20)
        test_x = np.vstack([x0[20:], x1[20:]])
        test_y = np.array([0] * 20 + [1] * 20)
        auc = pf.attribute_inference_auc(train_x, train_y, test_x, test_y)
        self.assertGreater(auc, 0.95)
        with self.assertRaises(ValueError):
            pf.attribute_inference_auc(np.zeros((2, 2)), [0, 1], np.zeros((2, 2)), [0])


class TestParetoAndEnvelope(unittest.TestCase):
    def test_pareto_frontier(self):
        rows = [
            {"id": "A", "utility": 0.9, "leakage": 0.5, "detectability": 0.5},
            {"id": "B", "utility": 0.8, "leakage": 0.2, "detectability": 0.2},
            {"id": "C", "utility": 0.7, "leakage": 0.4, "detectability": 0.4},
            {"id": "D", "utility": 0.6, "leakage": 0.6, "detectability": 0.6},
        ]
        out = pf.pareto_frontier(rows, maximize=("utility",), minimize=("leakage", "detectability"))
        self.assertEqual({r["id"] for r in out["frontier"]}, {"A", "B"})
        self.assertEqual({r["id"] for r in out["dominated"]}, {"C", "D"})

    def test_privacy_report_envelope_valid(self):
        rng = np.random.default_rng(6)
        points = [
            {"id": "raw", "utility": 0.85, "leakage_auc": 0.80, "detectability_auc": 0.70, "bytes": 512},
            {"id": "scrub", "utility": 0.70, "leakage_auc": 0.55, "detectability_auc": 0.50, "bytes": 256},
            {"id": "heavy", "utility": 0.40, "leakage_auc": 0.25, "detectability_auc": 0.30, "bytes": 128},
        ]
        report = pf.build_privacy_report(
            points,
            split_id="privacy-synthetic-dev-v1",
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-privacy", "revision": "rev-1"}],
            seeds=[7],
        )
        self.assertEqual(report["study_id"], "U8-PRIVACY-FRONTIER")
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(len(report["metrics"]["rows"]), 3)
        self.assertIn("frontier", report["metrics"])
        self.assertEqual(validate_result(report), [])
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
