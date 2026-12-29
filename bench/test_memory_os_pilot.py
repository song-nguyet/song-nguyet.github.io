#!/usr/bin/env python3
"""Tests for the DRAFT-MEMORY-OS CPU/phone resource pilot."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench import memory_os as mo
from bench import memory_os_pilot as pilot
from bench.big_bets import validate_result


class TestMemoryPilotHelpers(unittest.TestCase):
    def test_summarize_latencies_ns_uses_nearest_rank_p95(self):
        out = pilot.summarize_latencies_ns([3_000_000, 1_000_000, 2_000_000])
        self.assertEqual(out["n"], 3)
        self.assertAlmostEqual(out["median_ms"], 2.0, places=6)
        self.assertAlmostEqual(out["p95_ms"], 3.0, places=6)
        self.assertAlmostEqual(out["min_ms"], 1.0, places=6)
        self.assertAlmostEqual(out["max_ms"], 3.0, places=6)
        with self.assertRaises(ValueError):
            pilot.summarize_latencies_ns([])
        with self.assertRaises(ValueError):
            pilot.summarize_latencies_ns([1, -1])

    def test_scaling_item_has_controlled_conflict(self):
        item = pilot.make_scaling_item(10)
        self.assertEqual(len(item["events"]), 10)
        mem = mo.MemoryOS()
        for e in item["events"]:
            mem.add(e["key"], e["value"], timestamp=e["timestamp"], session=e["session"], source=e["source"])
        self.assertIsNone(mem.query("target.key"))
        self.assertIn("target.key", mem.conflicts())
        mem.repair()
        self.assertEqual(mem.query("target.key"), "winner")


class TestMemoryPilotRun(unittest.TestCase):
    def test_run_pilot_emits_valid_envelope_with_resources(self):
        report = pilot.run_pilot(
            items_per_family=1,
            repeats=2,
            scaling_events=(32, 64),
            scaling_repeats=1,
            source_commit="abcdef1",
            seeds=[7],
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "DRAFT-MEMORY-OS")
        self.assertEqual(report["status"], "pilot")
        self.assertEqual(report["evidence_class"], "internal_self_reported")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(report["seeds"], [7])
        self.assertEqual(validate_result.validate_result(report), [])
        metrics = report["metrics"]
        self.assertEqual(set(metrics["accuracy"]["aggregate"]), set(mo.MEMORY_MODES))
        self.assertEqual(len(metrics["resource"]["modes"]), len(mo.MEMORY_MODES))
        for row in metrics["resource"]["modes"]:
            self.assertIn(row["mode"], mo.MEMORY_MODES)
            self.assertGreater(row["median_ms_per_item"], 0.0)
            self.assertGreater(row["peak_python_bytes"], 0)
            self.assertGreaterEqual(row["mean_stored_bytes"], 0)
        self.assertEqual(len(metrics["resource"]["scaling"]), 2)
        first, second = metrics["resource"]["scaling"]
        self.assertEqual(first["n_events"], 32)
        self.assertEqual(second["n_events"], 64)
        self.assertLess(first["stored_bytes"], second["stored_bytes"])
        for row in metrics["resource"]["scaling"]:
            self.assertGreater(row["build"]["median_ms"], 0.0)
            self.assertGreater(row["repair_path"]["median_ms"], 0.0)
            self.assertGreater(row["query"]["median_ms"], 0.0)
        self.assertEqual(metrics["resource"]["environment"]["python"], pilot.platform.python_version())

    def test_run_pilot_validation_errors(self):
        with self.assertRaises(ValueError):
            pilot.run_pilot(source_commit="not-a-commit")
        with self.assertRaises(ValueError):
            pilot.run_pilot(source_commit="abcdef1", modes=[])
        with self.assertRaises(ValueError):
            pilot.run_pilot(source_commit="abcdef1", modes=["unknown"])
        with self.assertRaises(ValueError):
            pilot.run_pilot(source_commit="abcdef1", repeats=0)
        with self.assertRaises(ValueError):
            pilot.run_pilot(source_commit="abcdef1", scaling_events=[])

    def test_cli_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pilot.json"
            rc = pilot.main([
                "--out-result", str(out),
                "--source-commit", "abcdef1",
                "--items-per-family", "1",
                "--repeats", "1",
                "--scaling-events", "16",
                "--scaling-repeats", "1",
            ])
            self.assertEqual(rc, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["study_id"], "DRAFT-MEMORY-OS")
            self.assertEqual(validate_result.validate_result(report), [])


if __name__ == "__main__":
    unittest.main()
