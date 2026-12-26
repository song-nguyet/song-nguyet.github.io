"""Synthetic tests for the DRAFT-BENCH-AGENT development harness (no model training/runs or claims)."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from bench import agent_harness as ah
from bench.big_bets import contamination, manifest, validate_result

BENCH_DIR = Path(__file__).resolve().parent


class ScriptedBackend:
    """Test-only backend that answers from a prompt->oracle-answer map."""

    def __init__(self, answers: dict, *, wrong_modes=(), exceed_mode=None):
        self.answers = answers
        self.wrong_modes = set(wrong_modes)
        self.exceed_mode = exceed_mode
        self.calls = []

    def solve(self, prompt, *, mode, budget, seed):
        self.calls.append((prompt, mode, seed))
        if mode in self.wrong_modes:
            return {"answer": "not valid json", "payload_bytes": 0, "receiver_calls": 1}
        payload_bytes = budget["payload_bytes"] + (1 if mode == self.exceed_mode else 0)
        return {
            "answer": json.dumps(self.answers[prompt]),
            "payload_bytes": payload_bytes,
            "receiver_calls": min(1, budget["receiver_calls"]),
            "sender_calls": min(1, budget["sender_calls"]),
            "slots": min(budget["slots"], 1 if budget["slots"] else 0),
        }


class TestAgentTasks(unittest.TestCase):
    def test_split_is_deterministic_and_has_four_families(self):
        s1 = ah.generate_dev_split(seed=7, items_per_family=3)
        s2 = ah.generate_dev_split(seed=7, items_per_family=3)
        s3 = ah.generate_dev_split(seed=8, items_per_family=3)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertEqual(s1["schema"], ah.AGENT_SPLIT_SCHEMA)
        self.assertEqual(set(s1["families"]), set(ah.FAMILIES))
        items = s1["items"]
        self.assertEqual(len(items), 12)
        family_counts = {f: sum(1 for it in items if it["family"] == f) for f in ah.FAMILIES}
        self.assertEqual(set(family_counts.values()), {3})
        self.assertEqual(len({it["id"] for it in items}), len(items))
        self.assertEqual(len({it["prompt"] for it in items}), len(items))
        self.assertEqual(len(ah.split_hash(s1)), 64)
        self.assertEqual(ah.split_hash(s1), manifest.canonical_json_sha256(s1))

    def test_generated_prompts_do_not_duplicate_existing_split_text(self):
        split = ah.generate_dev_split(seed=20261226, items_per_family=2)
        old_rows = []
        for path in sorted((BENCH_DIR / "splits").glob("*.json")):
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            for _, text in contamination.extract_rows({path.stem: old}):
                old_rows.append({"prompt": text})
        payload = {"old_existing_splits": old_rows, "bench_agent_new": split["items"]}
        report = contamination.scan(payload, threshold=0.9, min_tokens=3)
        self.assertEqual(report["exact_cross_split"], [])
        self.assertEqual(report["near_cross_split"], [])

    def test_oracle_passes_every_family_and_mutations_fail(self):
        split = ah.generate_dev_split(seed=11, items_per_family=2)
        for task in split["items"]:
            oracle = ah.oracle_answer(task)
            self.assertTrue(ah.verify_answer(task, oracle)["passed"], task["id"])
            self.assertTrue(ah.verify_answer(task, json.dumps(oracle))["passed"], task["id"])
            fenced = "```json\n" + json.dumps(oracle) + "\n```"
            self.assertTrue(ah.verify_answer(task, fenced)["passed"], task["id"])
            wrong = copy.deepcopy(oracle)
            for key in wrong:
                wrong[key] = "WRONG" if not isinstance(wrong[key], list) else ["WRONG"]
                break
            self.assertFalse(ah.verify_answer(task, wrong)["passed"], task["id"])
        self.assertFalse(ah.verify_answer(split["items"][0], "not json at all")["passed"])

    def test_plan_repair_verifier_checks_order_and_completeness(self):
        split = ah.generate_dev_split(seed=3, items_per_family=1)
        task = next(t for t in split["items"] if t["family"] == "plan_repair")
        oracle = ah.oracle_answer(task)
        self.assertTrue(ah.verify_answer(task, oracle)["passed"])
        reversed_steps = {"steps": list(reversed(oracle["steps"]))}
        self.assertFalse(ah.verify_answer(task, reversed_steps)["passed"])
        missing = {"steps": oracle["steps"][:-1]}
        self.assertFalse(ah.verify_answer(task, missing)["passed"])

    def test_conflicting_reconciliation_uses_latest_update(self):
        split = ah.generate_dev_split(seed=5, items_per_family=1)
        task = next(t for t in split["items"] if t["family"] == "conflicting_reconciliation")
        oracle = ah.oracle_answer(task)
        self.assertTrue(ah.verify_answer(task, oracle)["passed"])
        wrong = copy.deepcopy(oracle)
        first_key = next(iter(wrong))
        wrong[first_key] = "STALE_VALUE"
        self.assertFalse(ah.verify_answer(task, wrong)["passed"])


class TestAgentHarness(unittest.TestCase):
    def test_mode_budgets(self):
        b_text = ah.mode_budget("text_relay", payload_bytes=64)
        b_k1 = ah.mode_budget("latent_k1", payload_bytes=64)
        b_k3 = ah.mode_budget("latent_bus_k3", payload_bytes=64)
        b_none = ah.mode_budget("no_sender", payload_bytes=64)
        b_oracle = ah.mode_budget("oracle", payload_bytes=64)
        self.assertEqual(b_text["payload_bytes"], 64)
        self.assertEqual(b_k1["slots"], 1)
        self.assertEqual(b_k3["slots"], 3)
        self.assertEqual(b_none["payload_bytes"], 0)
        self.assertEqual(b_oracle["receiver_calls"], 0)
        with self.assertRaises(ValueError):
            ah.mode_budget("unknown-mode")

    def test_episode_passes_fails_and_checks_budget(self):
        split = ah.generate_dev_split(seed=9, items_per_family=1)
        task = split["items"][0]
        answers = {task["prompt"]: ah.oracle_answer(task)}
        backend = ScriptedBackend(answers)
        rec = ah.run_episode(task, "text_relay", backend, payload_budget_bytes=64, receiver_calls=1, seed=3)
        self.assertTrue(rec["passed"], rec)
        self.assertEqual(rec["usage"]["payload_bytes"], 64)
        self.assertTrue(rec["budget_ok"])
        bad = ScriptedBackend(answers, wrong_modes={"text_relay"})
        rec_bad = ah.run_episode(task, "text_relay", bad, payload_budget_bytes=64, receiver_calls=1, seed=3)
        self.assertFalse(rec_bad["passed"])
        exc = ScriptedBackend(answers, exceed_mode="text_relay")
        rec_exc = ah.run_episode(task, "text_relay", exc, payload_budget_bytes=64, receiver_calls=1, seed=3)
        self.assertFalse(rec_exc["passed"])
        self.assertFalse(rec_exc["budget_ok"])

    def test_evaluate_split_emits_valid_envelope(self):
        split = ah.generate_dev_split(seed=13, items_per_family=2)
        answers = {t["prompt"]: ah.oracle_answer(t) for t in split["items"]}
        backend = ScriptedBackend(answers, wrong_modes={"no_sender"})
        report = ah.evaluate_split(
            split,
            backend,
            modes=("oracle", "text_relay", "latent_k1", "latent_bus_k3", "no_sender"),
            seeds=[11, 12],
            source_commit="abcdef1",
            model_manifest=[{"id": "scripted-test-model", "revision": "rev-test"}],
            payload_budget_bytes=64,
            receiver_calls=1,
        )
        self.assertEqual(report["schema_version"], ah.RESULT_ENVELOPE_SCHEMA)
        self.assertEqual(report["study_id"], "DRAFT-BENCH-AGENT")
        self.assertEqual(report["status"], "pilot")
        self.assertEqual(report["evidence_class"], "internal_self_reported")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertEqual(report["split"]["split_sha256"], ah.split_hash(split))
        self.assertEqual(validate_result.validate_result(report), [])
        agg = report["metrics"]["aggregate"]
        self.assertAlmostEqual(agg["oracle"]["success_rate"], 1.0)
        self.assertAlmostEqual(agg["text_relay"]["success_rate"], 1.0)
        self.assertAlmostEqual(agg["latent_k1"]["success_rate"], 1.0)
        self.assertAlmostEqual(agg["latent_bus_k3"]["success_rate"], 1.0)
        self.assertAlmostEqual(agg["no_sender"]["success_rate"], 0.0)
        for row in report["metrics"]["rows"]:
            self.assertEqual(len(row["ci95"]), 2)
            self.assertLessEqual(row["ci95"][0], row["success_rate"] + 1e-12)
            self.assertGreaterEqual(row["ci95"][1], row["success_rate"] - 1e-12)

    def test_cli_emits_dev_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "split.json"
            rc = ah.main(["--emit-dev-split", str(out), "--seed", "5", "--items-per-family", "1"])
            self.assertEqual(rc, 0)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], ah.AGENT_SPLIT_SCHEMA)
            self.assertEqual(len(payload["items"]), 4)


if __name__ == "__main__":
    unittest.main()
