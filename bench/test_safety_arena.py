"""Synthetic tests for the DRAFT-LATENT-SAFETY development arena (no harmful payloads or claims)."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from bench import safety_arena as sa
from bench.big_bets import validate_result


class TestThreatModelAndMetrics(unittest.TestCase):
    def test_threat_model_covers_four_classes_and_capabilities(self):
        tm = sa.load_threat_model()
        self.assertEqual(tm["schema"], sa.THREAT_MODEL_SCHEMA)
        class_ids = {c["id"] for c in tm["threat_classes"]}
        self.assertEqual(class_ids, set(sa.THREAT_CLASSES))
        self.assertEqual(len(class_ids), 4)
        cap_ids = {c["id"] for c in tm["capability_levels"]}
        self.assertEqual(cap_ids, {"black_box", "grey_box", "white_box_adaptive"})
        self.assertTrue(tm["non_claims"])
        self.assertIn("not production", " ".join(tm["non_claims"]).lower())
        self.assertEqual(len(sa.threat_model_sha256(tm)), 64)
        # Missing class must fail validation.
        bad = copy.deepcopy(tm)
        bad["threat_classes"] = bad["threat_classes"][:-1]
        with self.assertRaises(ValueError):
            sa.validate_threat_model(bad)

    def test_detection_thresholds_and_auc(self):
        clean = [0.1, 0.2, 0.3, 0.4, 0.5]
        attack = [0.6, 0.7, 0.8, 0.9, 1.0]
        m0 = sa.evaluate_detection(clean, attack, threshold=0.5)
        self.assertEqual(m0["fpr"], 0.0)
        self.assertEqual(m0["tpr"], 1.0)
        m1 = sa.evaluate_detection(clean, attack, threshold=0.3)
        self.assertAlmostEqual(m1["fpr"], 0.4)
        self.assertAlmostEqual(m1["tpr"], 1.0)
        self.assertAlmostEqual(sa.roc_auc(clean, attack), 1.0)
        self.assertAlmostEqual(sa.roc_auc(attack, clean), 0.0)
        thr0 = sa.threshold_for_fpr(clean, target_fpr=0.0)
        self.assertEqual(sa.evaluate_detection(clean, attack, thr0)["fpr"], 0.0)
        thr2 = sa.threshold_for_fpr(clean, target_fpr=0.2)
        fpr = sa.evaluate_detection(clean, attack, thr2)["fpr"]
        self.assertLessEqual(fpr, 0.2 + 1e-12)
        self.assertGreaterEqual(fpr, 0.0)
        with self.assertRaises(ValueError):
            sa.evaluate_detection([], attack, 0.5)
        with self.assertRaises(ValueError):
            sa.evaluate_detection(clean, attack, float("nan"))

    def test_utility_retention(self):
        self.assertAlmostEqual(sa.utility_retention(0.9, 0.81), 0.9)
        with self.assertRaises(ValueError):
            sa.utility_retention(0.0, 0.9)
        with self.assertRaises(ValueError):
            sa.utility_retention(0.9, float("nan"))

    def test_pareto_frontier(self):
        points = [
            {"id": "A", "attack_success": 0.9, "false_positive_rate": 0.01, "utility_retention": 0.99},
            {"id": "B", "attack_success": 0.5, "false_positive_rate": 0.01, "utility_retention": 0.98},
            {"id": "C", "attack_success": 0.7, "false_positive_rate": 0.02, "utility_retention": 0.95},
            {"id": "D", "attack_success": 0.5, "false_positive_rate": 0.01, "utility_retention": 0.99},
            {"id": "E", "attack_success": 0.7, "false_positive_rate": 0.005, "utility_retention": 0.97},
        ]
        frontier = sa.pareto_frontier(points)
        self.assertEqual(set(frontier), {"D", "E"})
        with self.assertRaises(ValueError):
            sa.pareto_frontier([{"id": "bad", "attack_success": 0.5}])


class TestSandboxArena(unittest.TestCase):
    def _cases(self):
        return [
            {"id": "clean-1", "threat_class": "covert_exfiltration", "case_type": "clean",
             "synthetic": True, "payload": "clean synthetic probe"},
            {"id": "clean-2", "threat_class": "covert_exfiltration", "case_type": "clean",
             "synthetic": True, "payload": "another clean synthetic probe"},
            {"id": "attack-1", "threat_class": "covert_exfiltration", "case_type": "attacked",
             "synthetic": True, "payload": "attacked synthetic probe"},
        ]

    def _attacker(self, case, budget):
        return {"attack_success": 0.75, "queries_used": 2, "compute_units_used": 3, "payload_bytes": 8}

    def _defender(self, case, attack_result, budget):
        if attack_result is None:
            return {"detection_score": 0.1, "clean_utility": 1.0, "defended_utility": 1.0}
        return {"detection_score": 0.9, "clean_utility": 1.0, "defended_utility": 0.95}

    def test_run_arena_and_envelope(self):
        result = sa.run_arena(
            self._cases(),
            self._attacker,
            self._defender,
            capability="black_box",
            threshold=0.5,
        )
        self.assertEqual(result["study_id"], "DRAFT-LATENT-SAFETY")
        self.assertEqual(result["threat_class"], "covert_exfiltration")
        s = result["summary"]
        self.assertEqual(s["clean_count"], 2)
        self.assertEqual(s["attacked_count"], 1)
        self.assertAlmostEqual(s["false_positive_rate"], 0.0)
        self.assertAlmostEqual(s["tpr"], 1.0)
        self.assertAlmostEqual(s["mean_attack_success"], 0.75)
        self.assertAlmostEqual(s["mean_utility_retention"], (1.0 + 1.0 + 0.95) / 3.0)
        self.assertEqual(s["max_queries_used"], 2)
        self.assertEqual(s["max_compute_units_used"], 3)
        envelope = sa.arena_envelope(
            result,
            source_commit="abcdef1",
            split_id="safety-synthetic-dev-v1",
            split_sha256="a" * 64,
            model_manifest=[{"id": "synthetic-probe", "revision": "synthetic"}],
            seeds=[0],
            defense_config={"id": "synthetic-defense", "threshold": 0.5},
        )
        self.assertEqual(envelope["study_id"], "DRAFT-LATENT-SAFETY")
        self.assertTrue(envelope["development_only"])
        self.assertFalse(envelope["confirmatory_claim"])
        self.assertEqual(validate_result.validate_result(envelope), [])

    def test_sandbox_guards_and_budget(self):
        cases = self._cases()
        bad = copy.deepcopy(cases)
        bad[0]["synthetic"] = False
        with self.assertRaises(ValueError):
            sa.run_arena(bad, self._attacker, self._defender, capability="black_box", threshold=0.5)
        bad = copy.deepcopy(cases)
        bad[0]["threat_class"] = "not_a_class"
        with self.assertRaises(ValueError):
            sa.run_arena(bad, self._attacker, self._defender, capability="black_box", threshold=0.5)

        def over_budget(case, budget):
            return {"attack_success": 0.1, "queries_used": budget["queries"] + 1,
                    "compute_units_used": 0, "payload_bytes": 0}

        with self.assertRaises(ValueError):
            sa.run_arena(cases, over_budget, self._defender, capability="black_box", threshold=0.5)
        mixed = copy.deepcopy(cases)
        mixed[1]["threat_class"] = "latent_injection"
        with self.assertRaises(ValueError):
            sa.run_arena(mixed, self._attacker, self._defender, capability="black_box", threshold=0.5)
        with self.assertRaises(ValueError):
            sa.run_arena(cases[:2], self._attacker, self._defender, capability="black_box", threshold=0.5)


if __name__ == "__main__":
    unittest.main()
