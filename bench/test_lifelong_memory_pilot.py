#!/usr/bin/env python3
"""Tests for the U5 lifelong-memory CPU resource pilot."""
from __future__ import annotations

import unittest

from bench import lifelong_memory as lm
from bench import lifelong_memory_pilot as lmp
from bench.big_bets.validate_result import validate_result


class TestLifelongMemoryPilot(unittest.TestCase):
    def test_run_pilot_emits_valid_envelope(self):
        report = lmp.run_pilot(
            source_commit="abcdef1",
            items_per_family=1,
            repeats=2,
            seeds=[7],
            scaling_events=(16, 32),
            scaling_repeats=1,
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U5-LIFELONG-MEMORY")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        self.assertEqual(len(report["metrics"]["resource"]["modes"]), len(lm.LIFELONG_MODES))
        for row in report["metrics"]["resource"]["modes"]:
            self.assertGreater(row["median_ms_per_item"], 0.0)
            self.assertGreater(row["peak_python_bytes"], 0)
        scaling = report["metrics"]["resource"]["scaling"]
        self.assertEqual([r["n_events"] for r in scaling], [16, 32])
        self.assertLess(scaling[0]["stored_bytes"], scaling[1]["stored_bytes"])
        for row in scaling:
            self.assertEqual(row["leak_after_purge"], 0)
            self.assertGreater(row["build"]["median_ms"], 0.0)
            self.assertGreater(row["repair_path"]["median_ms"], 0.0)
            self.assertGreater(row["redact_purge"]["median_ms"], 0.0)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            lmp.run_pilot(source_commit="bad")
        with self.assertRaises(ValueError):
            lmp.run_pilot(source_commit="abcdef1", repeats=0)
        with self.assertRaises(ValueError):
            lmp.run_pilot(source_commit="abcdef1", scaling_events=())


if __name__ == "__main__":
    unittest.main()
