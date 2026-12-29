"""Synthetic tests for the DRAFT-MEMORY-OS development generator/API/harness."""
from __future__ import annotations

import json
import time
from pathlib import Path

import unittest

from bench import memory_os as mo
from bench.big_bets import validate_result


class TestMemoryOSApi(unittest.TestCase):
    def test_add_update_query_and_repair(self):
        mem = mo.MemoryOS()
        mem.add("alpha", "red", timestamp=1, session=1, source="courier")
        mem.update("alpha", "blue", timestamp=2, session=2, source="auditor")
        self.assertEqual(mem.query("alpha"), "blue")
        mem.add("beta", "old", timestamp=4, session=2, source="courier")
        mem.add("beta", "x", timestamp=5, session=3, source="courier")
        mem.add("beta", "y", timestamp=5, session=3, source="auditor")
        self.assertIsNone(mem.query("beta"))
        self.assertEqual(mem.conflicts(), ["beta"])
        repaired = mem.repair()
        self.assertEqual(repaired, ["beta"])
        self.assertEqual(mem.query("beta"), "y")
        self.assertEqual(mem.conflicts(), [])
        self.assertIsNone(mem.query("missing"))
        with self.assertRaises(ValueError):
            mem.add("", "v", timestamp=1, session=1, source="auditor")

    def test_conflicts_and_repair_scale_with_many_distinct_keys(self):
        mem = mo.MemoryOS()
        n = 3000
        for i in range(n - 2):
            mem.add(f"key.{i}", f"v{i}", timestamp=i + 1, session=0, source="courier")
        mem.add("target.key", "loser", timestamp=n, session=0, source="courier")
        mem.add("target.key", "winner", timestamp=n, session=0, source="auditor")
        start = time.perf_counter()
        self.assertEqual(mem.conflicts(), ["target.key"])
        self.assertEqual(mem.repair(), ["target.key"])
        elapsed = time.perf_counter() - start
        self.assertEqual(mem.query("target.key"), "winner")
        self.assertEqual(mem.conflicts(), [])
        self.assertLess(elapsed, 0.5)


class TestMemorySplitAndHarness(unittest.TestCase):
    def test_split_deterministic_and_four_families(self):
        s1 = mo.generate_memory_split(seed=7, items_per_family=2)
        s2 = mo.generate_memory_split(seed=7, items_per_family=2)
        s3 = mo.generate_memory_split(seed=8, items_per_family=2)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertEqual(s1["schema"], mo.MEMORY_SPLIT_SCHEMA)
        self.assertEqual(set(s1["families"]), set(mo.MEMORY_FAMILIES))
        items = s1["items"]
        self.assertEqual(len(items), 8)
        self.assertEqual(len({it["id"] for it in items}), len(items))
        self.assertEqual(len({it["prompt"] for it in items}), len(items))
        self.assertEqual(len(mo.split_hash(s1)), 64)

    def test_evaluate_split_emits_valid_envelope_and_ablations(self):
        split = mo.generate_memory_split(seed=11, items_per_family=2)
        report = mo.evaluate_memory_split(
            split,
            seeds=[0],
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-memory-probe", "revision": "synthetic"}],
        )
        self.assertEqual(report["schema_version"], mo.RESULT_ENVELOPE_SCHEMA)
        self.assertEqual(report["study_id"], "DRAFT-MEMORY-OS")
        self.assertEqual(report["status"], "pilot")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(report["split"]["split_sha256"], mo.split_hash(split))
        self.assertEqual(validate_result.validate_result(report), [])
        agg = report["metrics"]["aggregate"]
        self.assertEqual(
            set(agg),
            {"unified_repair", "unified_no_repair", "cosine_rag", "text_memory", "shuffled_order"},
        )
        self.assertAlmostEqual(agg["unified_repair"]["success_rate"], 1.0)
        self.assertLess(agg["unified_no_repair"]["success_rate"], 1.0)
        self.assertLess(agg["shuffled_order"]["success_rate"], 1.0)
        self.assertGreaterEqual(agg["cosine_rag"]["success_rate"], 0.0)
        self.assertGreaterEqual(agg["text_memory"]["success_rate"], 0.0)
        self.assertEqual(report["metrics"]["row_count"], 20)
        for row in report["metrics"]["rows"]:
            self.assertEqual(len(row["ci95"]), 2)
            self.assertGreater(row["mean_stored_bytes"], 0)

    def test_known_synthetic_answers_pass_verification(self):
        split = mo.generate_memory_split(seed=3, items_per_family=1)
        for item in split["items"]:
            answer = mo.oracle_answer(item)
            self.assertTrue(mo.verify_answer(item, answer)["passed"], item["id"])
            self.assertFalse(mo.verify_answer(item, {"wrong": True})["passed"])


if __name__ == "__main__":
    unittest.main()
