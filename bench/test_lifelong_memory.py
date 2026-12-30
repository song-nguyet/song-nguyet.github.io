#!/usr/bin/env python3
"""Synthetic tests for the U5 lifelong memory + redaction development scaffold."""
from __future__ import annotations

import json
import time
import unittest

from bench import lifelong_memory as lm
from bench.big_bets.validate_result import validate_result


class TestMemoryVault(unittest.TestCase):
    def test_add_update_repair_redact_restore_purge(self):
        vault = lm.MemoryVault()
        vault.add("profile.token", "secret-alpha", timestamp=1, session=1, source="courier")
        vault.update("profile.token", "secret-beta", timestamp=2, session=2, source="auditor")
        self.assertEqual(vault.query("profile.token"), "secret-beta")
        vault.add("policy.mode", "old", timestamp=3, session=3, source="courier")
        vault.add("policy.mode", "x", timestamp=4, session=4, source="courier")
        vault.add("policy.mode", "y", timestamp=4, session=4, source="auditor")
        self.assertIsNone(vault.query("policy.mode"))
        self.assertEqual(vault.repair(), ["policy.mode"])
        self.assertEqual(vault.query("policy.mode"), "y")

        redacted = vault.redact("profile.token", reason="gdpr")
        self.assertEqual(redacted, 2)
        self.assertIsNone(vault.query("profile.token"))
        self.assertGreater(vault.leak_scan("secret-beta"), 0)  # soft redaction keeps value in vault
        self.assertEqual(vault.restore("profile.token"), 2)
        self.assertEqual(vault.query("profile.token"), "secret-beta")

        self.assertEqual(vault.redact("profile.token", reason="gdpr"), 2)
        purged = vault.purge_redacted()
        self.assertGreaterEqual(purged, 1)
        self.assertIsNone(vault.query("profile.token"))
        self.assertNotIn("secret-beta", vault.to_json())
        self.assertEqual(vault.restore("profile.token"), 0)
        self.assertEqual(vault.leak_scan("secret-beta"), 0)

        with self.assertRaises(ValueError):
            vault.add("", "v", timestamp=1, session=1, source="auditor")
        self.assertIsNone(vault.query("missing"))

    def test_many_distinct_keys_conflict_and_repair_scale(self):
        vault = lm.MemoryVault()
        n = 3000
        for i in range(n - 2):
            vault.add(f"key.{i}", f"v{i}", timestamp=i + 1, session=0, source="courier")
        vault.add("target.key", "loser", timestamp=n, session=0, source="courier")
        vault.add("target.key", "winner", timestamp=n, session=0, source="auditor")
        start = time.perf_counter()
        self.assertEqual(vault.conflicts(), ["target.key"])
        self.assertEqual(vault.repair(), ["target.key"])
        elapsed = time.perf_counter() - start
        self.assertEqual(vault.query("target.key"), "winner")
        self.assertEqual(vault.conflicts(), [])
        self.assertLess(elapsed, 0.5)


class TestLifelongHarness(unittest.TestCase):
    def test_evaluate_split_envelope_and_redaction_leak(self):
        split = lm.generate_lifelong_split(seed=3, items_per_family=2)
        report = lm.evaluate_lifelong_split(
            split,
            seeds=[7],
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-lifelong", "revision": "rev-1"}],
        )
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "U5-LIFELONG-MEMORY")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(validate_result(report), [])
        agg = report["metrics"]["aggregate"]
        self.assertEqual(agg["full"]["success_rate"], 1.0)
        self.assertEqual(agg["full"]["leak_count"], 0)
        self.assertEqual(agg["no_redact"]["leaks"], report["metrics"]["n_redaction_items"])
        self.assertLess(agg["no_repair"]["success_rate"], 1.0)
        self.assertGreater(agg["soft_only"]["leak_count"], 0)
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
