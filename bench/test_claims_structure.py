#!/usr/bin/env python3
"""Structural checks on CLAIMS.md rows (no science/reproduction claims)."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CLAIMS_PATH = REPO_ROOT / "CLAIMS.md"
SECTION_RE = re.compile(r"(?ms)^## (C\d+)\b.*?$\n(.*?)(?=^## |\Z)")
STATUS_RE = re.compile(r"\*\*(Measured|Demo|Formal model)(?: \([^)]*\))?\.\*\*")


class TestClaimsStructure(unittest.TestCase):
    def test_claims_have_unique_ids_status_and_evidence(self) -> None:
        text = CLAIMS_PATH.read_text(encoding="utf-8")
        matches = list(SECTION_RE.finditer(text))
        self.assertTrue(matches)
        ids = [m.group(1) for m in matches]
        self.assertEqual(len(ids), len(set(ids)), "duplicate claim headings")
        for match in matches:
            cid, body = match.group(1), match.group(2)
            self.assertRegex(body, STATUS_RE, f"{cid}: missing Measured/Demo/Formal model label")
            self.assertIn("**Evidence.**", body, f"{cid}: missing Evidence line")
            self.assertIn("**Not measured / limits.**", body, f"{cid}: missing limits line")
            evidence = body.split("**Evidence.**", 1)[1].strip()
            self.assertTrue(evidence, f"{cid}: empty Evidence line")

    def test_claims_are_contiguous_from_c01(self) -> None:
        text = CLAIMS_PATH.read_text(encoding="utf-8")
        ids = sorted(int(m.group(1)[1:]) for m in SECTION_RE.finditer(text))
        self.assertEqual(ids, list(range(1, len(ids) + 1)))


if __name__ == "__main__":
    unittest.main()
