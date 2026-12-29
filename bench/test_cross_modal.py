"""Synthetic tests for the DRAFT-CROSS-MODAL development generator/audit/envelope."""
from __future__ import annotations

import unittest

from bench import cross_modal as cm
from bench.big_bets import validate_result


class TestCrossModalTasks(unittest.TestCase):
    def test_split_deterministic_and_four_families(self):
        s1 = cm.generate_cross_modal_split(seed=7, items_per_family=2)
        s2 = cm.generate_cross_modal_split(seed=7, items_per_family=2)
        s3 = cm.generate_cross_modal_split(seed=8, items_per_family=2)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertEqual(s1["schema"], cm.CROSS_MODAL_SPLIT_SCHEMA)
        self.assertEqual(set(s1["families"]), set(cm.CROSS_MODAL_FAMILIES))
        self.assertEqual(len(s1["items"]), 8)
        self.assertEqual(len({it["id"] for it in s1["items"]}), 8)
        self.assertEqual(len(cm.split_hash(s1)), 64)

    def test_oracle_and_latent_answers_pass_and_mutations_fail(self):
        split = cm.generate_cross_modal_split(seed=3, items_per_family=1)
        for task in split["items"]:
            oracle = cm.oracle_answer(task)
            self.assertTrue(cm.verify_answer(task, oracle)["passed"], task["id"])
            self.assertTrue(cm.verify_answer(task, cm.plan_from_features(task))["passed"], task["id"])
            self.assertFalse(cm.verify_answer(task, {"actions": ["U"] * 99, "value": -999})["passed"])

    def test_evaluate_split_envelope_and_synthetic_baselines(self):
        split = cm.generate_cross_modal_split(seed=13, items_per_family=2)
        report = cm.evaluate_cross_modal_split(
            split,
            seeds=[0],
            source_commit="abcdef1",
            model_manifest=[{"id": "synthetic-vision-planner", "revision": "synthetic"}],
        )
        self.assertEqual(report["schema_version"], cm.RESULT_ENVELOPE_SCHEMA)
        self.assertEqual(report["study_id"], "DRAFT-CROSS-MODAL")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertTrue(report["jepa_synthetic_track_separate"])
        self.assertEqual(report["split"]["split_sha256"], cm.split_hash(split))
        self.assertEqual(validate_result.validate_result(report), [])
        agg = report["metrics"]["aggregate"]
        self.assertAlmostEqual(agg["oracle"]["success_rate"], 1.0)
        self.assertAlmostEqual(agg["latent_relay"]["success_rate"], 1.0)
        self.assertLess(agg["text_caption"]["success_rate"], 1.0)
        self.assertLess(agg["random_latent"]["success_rate"], 1.0)
        self.assertAlmostEqual(agg["no_sender"]["success_rate"], 0.0)
        self.assertEqual(report["metrics"]["row_count"], 20)


class TestCrossModalFeasibilityAudit(unittest.TestCase):
    def _candidates(self):
        return [
            {"role": "encoder", "id": "tiny-vit", "revision": "rev-vit", "sha256": "a" * 64,
             "size_bytes": 10_000_000, "peak_ram_bytes": 50_000_000,
             "cpu_feasible": True, "phone_feasible": True},
            {"role": "planner", "id": "tiny-llm", "revision": "rev-llm", "sha256": "b" * 64,
             "size_bytes": 20_000_000, "peak_ram_bytes": 80_000_000,
             "cpu_feasible": True, "phone_feasible": True},
        ]

    def test_audit_accepts_cpu_feasible_pair_and_rejects_missing_or_bad_metadata(self):
        report = cm.audit_feasibility(self._candidates())
        self.assertTrue(report["eligible"])
        self.assertEqual(set(report["roles"]), {"encoder", "planner"})
        self.assertEqual(len(report["audit_sha256"]), 64)
        self.assertTrue(report["development_only"])
        bad = self._candidates()
        bad[0]["phone_feasible"] = False
        report_bad = cm.audit_feasibility(bad)
        self.assertFalse(report_bad["eligible"])
        self.assertTrue(report_bad["rejected"])
        with self.assertRaises(ValueError):
            cm.audit_feasibility([self._candidates()[0]])
        bad2 = self._candidates()
        bad2[0]["sha256"] = "not-a-hash"
        with self.assertRaises(ValueError):
            cm.audit_feasibility(bad2)


if __name__ == "__main__":
    unittest.main()
