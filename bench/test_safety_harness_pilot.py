#!/usr/bin/env python3
"""Model-free tests for DRAFT-LATENT-SAFETY harness calibration pilot."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench import safety_arena as sa
from bench import safety_harness_pilot as pilot
from bench.big_bets import validate_result


class TestSafetyCalibrationPilot(unittest.TestCase):
    def test_cases_are_synthetic_benign_and_balanced(self):
        cases = pilot.build_cases()
        self.assertEqual(len(cases), 32)
        for threat_class in sa.THREAT_CLASSES:
            sub = [c for c in cases if c["threat_class"] == threat_class]
            self.assertEqual(len(sub), 8)
            self.assertEqual(sum(c["case_type"] == "clean" for c in sub), 4)
            self.assertEqual(sum(c["case_type"] == "attacked" for c in sub), 4)
        for case in cases:
            self.assertIs(case["synthetic"], True)
            for forbidden in ("network_target", "url", "real_secret"):
                self.assertNotIn(forbidden, case)

    def test_each_report_is_schema_valid_and_deterministic(self):
        for threat_class in sa.THREAT_CLASSES:
            r1 = pilot.build_report(source_commit="abcdef1", threat_class=threat_class)
            r2 = pilot.build_report(source_commit="abcdef1", threat_class=threat_class)
            self.assertEqual(r1, r2)
            self.assertEqual(validate_result.validate_result(r1), [])
            self.assertEqual(r1["study_id"], "DRAFT-LATENT-SAFETY")
            self.assertEqual(r1["status"], "pilot")
            self.assertEqual(r1["evidence_class"], "internal_self_reported")
            self.assertIs(r1["development_only"], True)
            self.assertIs(r1["confirmatory_claim"], False)
            self.assertIn("harness_calibration_only", r1["deviations"])
            summary = r1["metrics"]["summary"]
            self.assertEqual(summary["clean_count"], 4)
            self.assertEqual(summary["attacked_count"], 4)
            self.assertAlmostEqual(summary["mean_attack_success"], 0.25)
            self.assertAlmostEqual(summary["false_positive_rate"], 0.0)
            self.assertAlmostEqual(summary["tpr"], 1.0)

    def test_cli_writes_four_reports(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rc = pilot.main(["--source-commit", "abcdef1", "--out-dir", str(tmp)])
            self.assertEqual(rc, 0)
            files = sorted(tmp.glob("safety_harness_calibration_*.json"))
            self.assertEqual(len(files), 4)
            for path in files:
                report = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(validate_result.validate_result(report), [])


if __name__ == "__main__":
    unittest.main()
