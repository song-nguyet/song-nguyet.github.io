#!/usr/bin/env python3
"""Model-free tests for the rule-text baseline calibration on DRAFT-BENCH-AGENT."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench import agent_harness as ah
from bench import agent_rule_text_baseline as baseline
from bench.big_bets import validate_result

SPLIT = Path(__file__).resolve().parent / "agent_dev_split_v1.json"


class TestAgentRuleTextBaseline(unittest.TestCase):
    def test_parses_all_split_prompts_without_spec_access(self):
        split = json.loads(SPLIT.read_text(encoding="utf-8"))
        backend = baseline.RuleTextBackend()
        for task in split["items"]:
            result = backend.solve(task["prompt"], mode="text_relay", budget=ah.mode_budget("text_relay"), seed=0)
            self.assertLessEqual(result["payload_bytes"], 64, task["id"])
            print_verdict = ah.verify_answer(task, result["answer"])
            self.assertTrue(print_verdict["passed"], (task["id"], print_verdict))

    def test_only_text_relay_mode_supported(self):
        backend = baseline.RuleTextBackend()
        with self.assertRaises(ValueError):
            backend.solve("anything", mode="latent_bus_k3", budget=ah.mode_budget("latent_bus_k3"), seed=0)

    def test_report_valid_and_deterministic(self):
        r1 = baseline.build_report(source_commit="abcdef1")
        r2 = baseline.build_report(source_commit="abcdef1")
        self.assertEqual(r1, r2)
        self.assertEqual(validate_result.validate_result(r1), [])
        agg = r1["metrics"]["aggregate"]["text_relay"]
        self.assertEqual(agg["n"], 32)
        self.assertEqual(agg["success_rate"], 1.0)
        self.assertEqual(agg["budget_failures"], 0)
        self.assertIn("rule_text_parser_baseline_only", r1["deviations"])
        self.assertIn("not a model", r1["limits"])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "r.json"
            self.assertEqual(baseline.main(["--source-commit", "abcdef1", "--out", str(out)]), 0)
            self.assertEqual(validate_result.validate_result(json.loads(out.read_text())), [])


if __name__ == "__main__":
    unittest.main()
