#!/usr/bin/env python3
"""Development-fixture checks for the C15 synthetic feasibility pilot."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parent
V1 = BENCH / "c15_synthetic_development_v1.json"
V2 = BENCH / "c15_synthetic_development_v2.json"
AUDIT_V1 = BENCH / "c15_synthetic_tokenizer_audit_v1.json"
AUDIT_V2 = BENCH / "c15_synthetic_tokenizer_audit_v2.json"


class TestC15SyntheticPilot(unittest.TestCase):
    def test_v1_fixture_rebuild_is_byte_deterministic(self) -> None:
        committed = json.loads(V1.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "v1.json"
            proc = subprocess.run(
                [sys.executable, str(BENCH / "build_c15_synthetic_pilot.py"), "--output", str(out), "--seed", "1501"],
                cwd=str(BENCH.parent),
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rebuilt = json.loads(out.read_text(encoding="utf-8"))
        committed_manifest = dict(committed["manifest"])
        rebuilt_manifest = dict(rebuilt["manifest"])
        committed_manifest.pop("python_version", None)
        rebuilt_manifest.pop("python_version", None)
        self.assertEqual(rebuilt_manifest, committed_manifest)
        self.assertEqual(rebuilt["rows"], committed["rows"])
        self.assertEqual(len(committed["rows"]), 288)
        self.assertEqual(committed["manifest"]["family_count"], 12)
        self.assertFalse(committed["manifest"]["confirmatory_eligible"])

    def test_v1_audit_marks_all_aliases_ineligible(self) -> None:
        audit = json.loads(AUDIT_V1.read_text(encoding="utf-8"))
        self.assertEqual(audit["alias_count"], 96)
        self.assertEqual(audit["row_count"], 288)
        self.assertEqual(audit["eligible_alias_count"], 0)
        self.assertEqual(audit["single_token_row_count"], 0)
        self.assertFalse(audit["ready_for_model_pilot"])

    def test_v2_fixture_and_full_prompt_audit_counts(self) -> None:
        corpus = json.loads(V2.read_text(encoding="utf-8"))
        audit = json.loads(AUDIT_V2.read_text(encoding="utf-8"))
        self.assertEqual(len(corpus["rows"]), 288)
        self.assertEqual(len(audit["rows"]), 288)
        self.assertEqual(audit["single_token_positions"]["subject"], 288)
        self.assertEqual(audit["single_token_positions"]["reference"], 1536)
        self.assertFalse(corpus["manifest"]["confirmatory_eligible"])
        # Lookup fixtures embed the public reference table; the irrelevant
        # fixture does not. The audit records actual tokenizer positions.
        lookup_rows = [row for row in corpus["rows"] if row["fixture"] in {"many_to_one", "required"}]
        self.assertEqual(len(lookup_rows), 192)
        self.assertTrue(all(row["prompt"].startswith("Reference table:") for row in lookup_rows))


if __name__ == "__main__":
    unittest.main()
