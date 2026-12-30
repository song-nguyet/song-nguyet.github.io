#!/usr/bin/env python3
"""Tests for repro/external_report.py (local reproduction-report draft helper)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from repro import external_report as er


def _report() -> dict:
    return {
        "schema": 1,
        "generated_at": "2026-12-30T00:00:00Z",
        "baseline": {"name": "Neuralese Baseline 2026", "version": "v5.0.0"},
        "environment": {
            "python": "3.12.8",
            "numpy": "2.5.5",
            "pillow": "13.0.0",
            "system": "Linux",
            "machine": "x86_64",
        },
        "result": "PASS",
        "runs": [
            {
                "id": "adapter",
                "title": "Adapter",
                "claim_ids": ["C03"],
                "status": "PASS",
                "elapsed_seconds": 12.5,
                "artifact": "artifacts/adapter.json",
                "checkpoint": "artifacts/adapter.safetensors",
                "checkpoint_sha256": "a" * 64,
                "checks": [
                    {"label": "params", "status": "PASS", "detail": "ok"},
                    {"label": "grad", "status": "INFO", "info": True, "detail": "expected 1, got 2"},
                ],
            }
        ],
    }


class TestExternalReport(unittest.TestCase):
    def test_renders_markdown_draft_from_valid_report(self) -> None:
        report = _report()
        self.assertEqual(er.validate_report(report), [])
        md = er.render_markdown(report)
        self.assertIn("**Result:** PASS", md)
        self.assertIn("**Claim(s):** C03", md)
        self.assertIn("Linux x86_64", md)
        self.assertIn("`adapter`", md)
        self.assertIn("1/1", md)
        self.assertIn("grad", md)
        self.assertIn("make repro", md)
        self.assertIn("external-ledger status changes only after maintainer review", md)

    def test_rejects_missing_or_bad_fields(self) -> None:
        report = _report()
        report["runs"] = []
        self.assertTrue(er.validate_report(report))
        self.assertTrue(er.validate_report([]))
        report = _report()
        report["environment"]["python"] = ""
        self.assertTrue(any("environment.python" in e for e in er.validate_report(report)))

    def test_cli_writes_output_and_rejects_invalid_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "report.json"
            dst = root / "draft.md"
            src.write_text(json.dumps(_report()), encoding="utf-8")
            self.assertEqual(er.main([str(src), "--out", str(dst)]), 0)
            self.assertIn("Reproduction report draft", dst.read_text(encoding="utf-8"))
            bad = root / "bad.json"
            bad.write_text("{}", encoding="utf-8")
            self.assertEqual(er.main([str(bad)]), 2)


if __name__ == "__main__":
    unittest.main()
