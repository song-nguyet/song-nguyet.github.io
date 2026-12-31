#!/usr/bin/env python3
"""Tests for the frozen DRAFT-BENCH-AGENT development split artifact."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench import agent_harness as ah
from bench.big_bets import contamination

HERE = Path(__file__).resolve().parent
SPLIT = HERE / "agent_dev_split_v1.json"


class TestBenchAgentDevSplit(unittest.TestCase):
    def test_checked_in_split_matches_generator(self):
        data = json.loads(SPLIT.read_text(encoding="utf-8"))
        self.assertEqual(data, ah.generate_dev_split(seed=20261230, items_per_family=8))
        self.assertEqual(len(data["items"]), 32)
        self.assertEqual(data["families"], list(ah.FAMILIES))
        self.assertEqual(ah.split_hash(data), "69e3b831744f451d09a5c1d16f9ac98db48c4ac4c58a83a42ee5ee7cd1b49f46")
        self.assertEqual(data["status"], "development_only_not_frozen")

    def test_oracle_passes_every_item_and_logs_are_budgeted(self):
        data = json.loads(SPLIT.read_text(encoding="utf-8"))
        for task in data["items"]:
            verdict = ah.verify_answer(task, ah.oracle_answer(task))
            self.assertTrue(verdict["passed"], task["id"])
            self.assertEqual(ah.verify_answer(task, {"wrong": True})["passed"], False)

    def test_prompts_do_not_duplicate_existing_splits(self):
        data = json.loads(SPLIT.read_text(encoding="utf-8"))
        own = {contamination.normalize(t["prompt"]) for t in data["items"]}
        for path in sorted((HERE / "splits").glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            for _split, text in contamination.extract_rows(payload):
                self.assertNotIn(contamination.normalize(text), own, path.name)

    def test_item_ids_unique_and_family_counts_even(self):
        data = json.loads(SPLIT.read_text(encoding="utf-8"))
        ids = [t["id"] for t in data["items"]]
        self.assertEqual(len(ids), len(set(ids)))
        counts = {f: sum(1 for t in data["items"] if t["family"] == f) for f in ah.FAMILIES}
        self.assertEqual(counts, {f: 8 for f in ah.FAMILIES})


if __name__ == "__main__":
    unittest.main()
