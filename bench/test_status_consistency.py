#!/usr/bin/env python3
"""Consistency checks for STATUS.md against committed evidence state.

This is an internal documentation-consistency test only. It does not rerun
experiments, verify external reproductions, or create confirmatory claims.
"""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STATUS_PATH = REPO_ROOT / "STATUS.md"
README_PATH = REPO_ROOT / "README.md"
CLAIMS_PATH = REPO_ROOT / "CLAIMS.md"
STATE_PATH = REPO_ROOT / "bench" / "STATE_OF_NEURALESE.json"

LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
CLAIM_HEADING_RE = re.compile(r"^## C(\d+)\b", re.MULTILINE)
EXTERNAL_REPRO_RE = re.compile(r"(\d+)\s+external empirical reproductions", re.IGNORECASE)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _claim_ids(claims_text: str) -> set[int]:
    return {int(match) for match in CLAIM_HEADING_RE.findall(claims_text)}


def _check_relative_links(status_text: str, root: Path) -> list[str]:
    missing: list[str] = []
    for raw_target in LINK_RE.findall(status_text):
        target = raw_target.strip()
        if not target or target.startswith(("#", "http://", "https://", "mailto:")):
            continue
        path_part = target.split("#", 1)[0]
        if not path_part:
            continue
        candidate = (root / path_part).resolve()
        if not candidate.exists():
            missing.append(target)
    return missing


class TestStatusConsistency(unittest.TestCase):
    def test_status_links_resolve(self) -> None:
        status = _read(STATUS_PATH)
        missing = _check_relative_links(status, REPO_ROOT)
        self.assertEqual(missing, [], f"broken relative links in STATUS.md: {missing}")

    def test_status_claim_range_matches_claims_ledger(self) -> None:
        status = _read(STATUS_PATH)
        claims = _read(CLAIMS_PATH)
        ids = _claim_ids(claims)
        self.assertTrue(ids, "CLAIMS.md has no Cxx headings")
        max_claim = max(ids)
        self.assertIn(f"C16–C{max_claim}", status)
        self.assertIn(f"C01–C{max_claim}", _read(README_PATH))

    def test_key_docs_cite_existing_claims_only(self) -> None:
        claim_ids = _claim_ids(_read(CLAIMS_PATH))
        for name in (
            "README.md",
            "STATUS.md",
            "MEASURED.md",
            "MEASURED.vi.md",
            "ROADMAP.md",
            "REPRO.md",
            "CONTRIBUTING.md",
            "bench/README.md",
        ):
            cited = {int(n) for n in re.findall(r"\bC(\d{2})\b", _read(REPO_ROOT / name))}
            missing = sorted(cited - claim_ids)
            self.assertEqual(missing, [], f"{name}: unknown claim IDs {missing}")

    def test_measured_scope_docs_mention_latest_claim(self) -> None:
        claims = _read(CLAIMS_PATH)
        max_claim = max(_claim_ids(claims))
        for name in ("MEASURED.md", "MEASURED.vi.md"):
            self.assertIn(f"C16–C{max_claim}", _read(REPO_ROOT / name), name)

    def test_pre_registered_claims_are_not_mislabeled_as_results(self) -> None:
        status = _read(STATUS_PATH)
        claims = _read(CLAIMS_PATH)
        ids = _claim_ids(claims)
        preregistered = {54, 55, 56}
        missing = sorted(preregistered - ids)
        if missing:
            self.assertIn("results not yet claimed", status)
        else:
            self.assertNotIn("results not yet claimed", status)

    def test_pilot_counts_match_state_of_neuralese_summary(self) -> None:
        status = _read(STATUS_PATH)
        state = json.loads(_read(STATE_PATH))
        valid = state["big_bet_valid"]
        self.assertIn(f"{valid} valid big-bet pilot envelopes", status)
        self.assertTrue(state["development_only"])
        self.assertFalse(state["confirmatory_claim"])

    def test_external_reproduction_count_matches_claims_and_readme(self) -> None:
        status = _read(STATUS_PATH)
        claims = _read(CLAIMS_PATH)
        readme = _read(README_PATH)
        claims_match = EXTERNAL_REPRO_RE.search(claims)
        self.assertIsNotNone(claims_match)
        claims_count = int(claims_match.group(1))
        status_match = re.search(
            r"External reproductions\*\*.*?\*\*(\d+)\*\*",
            status,
            re.DOTALL,
        )
        self.assertIsNotNone(status_match)
        status_count = int(status_match.group(1))
        readme_match = re.search(
            r"External independent reproductions:\s*\*\*(\d+)\*\*",
            readme,
        )
        self.assertIsNotNone(readme_match)
        readme_count = int(readme_match.group(1))
        self.assertEqual({claims_count, status_count, readme_count}, {claims_count})


if __name__ == "__main__":
    unittest.main()
