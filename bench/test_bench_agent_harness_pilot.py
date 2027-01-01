#!/usr/bin/env python3
"""Model-free tests for the DRAFT-BENCH-AGENT harness calibration pilot."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench import agent_harness as ah
from bench import bench_agent_harness_pilot as pilot
from bench.big_bets import validate_result


class TestBenchAgentHarnessPilot(unittest.TestCase):
    def test_report_is_deterministic_and_valid(self):
        r1 = pilot.build_report(source_commit="abcdef1")
        r2 = pilot.build_report(source_commit="abcdef1")
        self.assertEqual(r1, r2)
        self.assertEqual(validate_result.validate_result(r1), [])
        self.assertEqual(r1["study_id"], "DRAFT-BENCH-AGENT")
        self.assertEqual(r1["status"], "pilot")
        self.assertEqual(r1["evidence_class"], "internal_self_reported")
        self.assertIs(r1["development_only"], True)
        self.assertIs(r1["confirmatory_claim"], False)
        self.assertIn("scripted_backend_harness_calibration_only", r1["deviations"])
        self.assertIn("not a model run", r1["limits"])
        self.assertEqual(r1["metrics"]["row_count"], 4 * len(ah.MODES))

    def test_all_modes_calibrated_and_aggregate_present(self):
        r = pilot.build_report(source_commit="abcdef1")
        agg = r["metrics"]["aggregate"]
        self.assertEqual(set(agg), set(ah.MODES))
        for mode, row in agg.items():
            self.assertEqual(row["n"], 32, mode)
            self.assertIn("success_rate", row)
            self.assertIn("ci95", row)

    def test_cli_writes_valid_file(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "cal.json"
            self.assertEqual(pilot.main(["--source-commit", "abcdef1", "--out", str(out)]), 0)
            report = json.loads(out.read_text())
            self.assertEqual(validate_result.validate_result(report), [])


if __name__ == "__main__":
    unittest.main()
