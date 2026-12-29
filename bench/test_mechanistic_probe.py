#!/usr/bin/env python3
"""Synthetic tests for the U7 mechanistic activation-patching scaffold."""
from __future__ import annotations

import json
import unittest

from bench import mechanistic_probe as mp
from bench.big_bets.validate_result import validate_result


class TestMechanisticProbe(unittest.TestCase):
    def test_probe_recovers_signal_indices(self):
        split = mp.generate_mechanistic_split(seed=5)
        weights = mp.fit_linear_probe(split["train"])
        top_two = sorted(range(len(weights)), key=lambda i: abs(float(weights[i])), reverse=True)[:2]
        self.assertEqual(top_two, [0, 1])
        with self.assertRaises(ValueError):
            mp.fit_linear_probe([])

    def test_patch_modes_and_envelope(self):
        split = mp.generate_mechanistic_split(seed=5)
        report = mp.evaluate_mechanistic_split(
            split,
            split_id="mechanistic-synthetic-dev-v1",
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-circuit", "revision": "rev-1"}],
            seeds=[7],
        )
        agg = report["metrics"]["aggregate"]
        self.assertEqual(report["study_id"], "U7-MECHANISTIC-PROBE")
        self.assertAlmostEqual(agg["oracle_patch"]["success_rate"], 1.0)
        self.assertAlmostEqual(agg["probe_patch"]["success_rate"], 1.0)
        self.assertLess(agg["random_patch"]["success_rate"], 1.0)
        self.assertEqual(agg["no_patch"]["success_rate"], 0.0)
        self.assertEqual(validate_result(report), [])
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
