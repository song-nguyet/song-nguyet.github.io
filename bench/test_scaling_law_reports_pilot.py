#!/usr/bin/env python3
"""Tests for the U1 scaling-law pilot extracted from committed relay reports."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bench import scaling_law_reports_pilot as slr
from bench.big_bets.validate_result import validate_result


class TestScalingLawReportsPilot(unittest.TestCase):
    def test_extracts_and_evaluates_committed_reports(self):
        bench_dir = Path(__file__).resolve().parent
        pilot_rows, heldout_rows = slr.extract_rows(bench_dir)
        self.assertGreaterEqual(len(pilot_rows), 15)
        self.assertGreaterEqual(len(heldout_rows), 10)
        self.assertTrue(any("causal_relay_26_report" in row["pair_id"] for row in heldout_rows))
        for row in pilot_rows + heldout_rows:
            self.assertGreater(row["rho"], 0.0)
            self.assertLess(row["rho"], 1.0)
        report = slr.run_pilot(
            bench_dir,
            source_commit="abcdef1",
            model_manifest=[{"id": "report-proxy", "revision": "rev-1"}],
            seeds=[7],
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U1-INFORMATION-SCALING")
        self.assertEqual(report["metrics"]["row_count"], len(heldout_rows))
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        self.assertIn("proxy", report["metrics"])

    def test_missing_reports_raise(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                slr.extract_rows(Path(td))


if __name__ == "__main__":
    unittest.main()
