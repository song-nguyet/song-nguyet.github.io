#!/usr/bin/env python3
"""Tests for the v1 rule-text parser ceiling probe on DRAFT-BENCH-AGENT v2."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench import agent_rule_text_baseline_v2 as baseline_v2
from bench.big_bets import validate_result

SPLIT = Path(__file__).resolve().parent / "agent_dev_split_v2.json"


class TestAgentRuleTextBaselineV2(unittest.TestCase):
    def test_report_is_valid_deterministic_and_below_ceiling(self):
        r1 = baseline_v2.build_report(source_commit="abcdef1", split_path=SPLIT)
        r2 = baseline_v2.build_report(source_commit="abcdef1", split_path=SPLIT)
        self.assertEqual(r1, r2)
        self.assertEqual(validate_result.validate_result(r1), [])
        agg = r1["metrics"]["aggregate"]["text_relay"]
        self.assertEqual(agg["n"], 32)
        self.assertLess(agg["success_rate"], 1.0)
        self.assertIn("rule_text_parser_baseline_v1_on_v2", r1["deviations"])
        self.assertTrue(r1["development_only"])
        self.assertFalse(r1["confirmatory_claim"])
        self.assertIn("not a model", r1["limits"])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "r.json"
            self.assertEqual(
                baseline_v2.main(["--source-commit", "abcdef1", "--split", str(SPLIT), "--out", str(out)]),
                0,
            )
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(validate_result.validate_result(payload), [])
            self.assertLess(payload["metrics"]["aggregate"]["text_relay"]["success_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
