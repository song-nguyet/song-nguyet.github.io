"""Tests for the harder DRAFT-BENCH-AGENT dev split v2 (no model calls)."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from bench import agent_harness as ah
from bench import agent_harness_v2 as ah2
from bench.big_bets import contamination, validate_result

HERE = Path(__file__).resolve().parent
SPLIT = HERE / "agent_dev_split_v2.json"


class ScriptedV2Backend:
    def __init__(self, answers):
        self.answers = answers

    def solve(self, prompt, *, mode, budget, seed):
        return {
            "answer": json.dumps(self.answers[prompt]),
            "payload_bytes": 0,
            "receiver_calls": min(1, budget["receiver_calls"]),
            "sender_calls": min(1, budget["sender_calls"]),
            "slots": min(budget["slots"], 1 if budget["slots"] else 0),
        }


class TestAgentTasksV2(unittest.TestCase):
    def test_split_is_deterministic_and_has_four_families(self):
        s1 = ah2.generate_dev_split(seed=7, items_per_family=3)
        s2 = ah2.generate_dev_split(seed=7, items_per_family=3)
        s3 = ah2.generate_dev_split(seed=8, items_per_family=3)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertEqual(s1["schema"], ah.AGENT_SPLIT_SCHEMA)
        self.assertEqual(s1["task_version"], "v2")
        self.assertEqual(set(s1["families"]), set(ah.FAMILIES))
        self.assertEqual(len(s1["items"]), 12)
        counts = {f: sum(1 for it in s1["items"] if it["family"] == f) for f in ah.FAMILIES}
        self.assertEqual(set(counts.values()), {3})
        self.assertEqual(len({it["id"] for it in s1["items"]}), len(s1["items"]))
        self.assertEqual(len({it["prompt"] for it in s1["items"]}), len(s1["items"]))
        self.assertEqual(len(ah.split_hash(s1)), 64)

    def test_oracle_passes_every_family_and_mutations_fail(self):
        split = ah2.generate_dev_split(seed=11, items_per_family=2)
        for task in split["items"]:
            oracle = ah2.oracle_answer(task)
            self.assertTrue(ah2.verify_answer(task, oracle)["passed"], task["id"])
            self.assertTrue(ah2.verify_answer(task, json.dumps(oracle))["passed"], task["id"])
            self.assertTrue(ah2.verify_answer(task, "```json\n" + json.dumps(oracle) + "\n```")["passed"], task["id"])
            wrong = copy.deepcopy(oracle)
            first_key = next(iter(wrong))
            if isinstance(wrong[first_key], list):
                wrong[first_key] = ["WRONG"]
            else:
                wrong[first_key] = "WRONG"
            self.assertFalse(ah2.verify_answer(task, wrong)["passed"], task["id"])

    def test_evaluate_split_emits_valid_v2_envelope(self):
        split = ah2.generate_dev_split(seed=13, items_per_family=2)
        backend = ScriptedV2Backend({t["prompt"]: ah2.oracle_answer(t) for t in split["items"]})
        report = ah.evaluate_split(
            split,
            backend,
            modes=("oracle", "text_relay"),
            seeds=[0],
            source_commit="abcdef1",
            model_manifest=[{"id": "scripted-v2-test", "revision": "test"}],
        )
        self.assertEqual(validate_result.validate_result(report), [])
        self.assertEqual(report["split"]["split_sha256"], ah.split_hash(split))
        self.assertAlmostEqual(report["metrics"]["aggregate"]["oracle"]["success_rate"], 1.0)
        self.assertAlmostEqual(report["metrics"]["aggregate"]["text_relay"]["success_rate"], 1.0)

    def test_checked_in_split_matches_generator(self):
        data = json.loads(SPLIT.read_text(encoding="utf-8"))
        self.assertEqual(data, ah2.generate_dev_split(seed=20270101, items_per_family=8))
        self.assertEqual(len(data["items"]), 32)
        self.assertEqual(data["status"], "development_only_not_frozen")
        self.assertEqual(data["task_version"], "v2")
        self.assertEqual(ah.split_hash(data), ah2.split_hash(data))

    def test_v2_prompts_do_not_duplicate_existing_splits_or_v1(self):
        split = ah2.generate_dev_split(seed=20270101, items_per_family=8)
        own = {contamination.normalize(t["prompt"]) for t in split["items"]}
        v1 = json.loads((HERE / "agent_dev_split_v1.json").read_text(encoding="utf-8"))
        for task in v1["items"]:
            self.assertNotIn(contamination.normalize(task["prompt"]), own)
        for path in sorted((HERE / "splits").glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            for _split, text in contamination.extract_rows(payload):
                self.assertNotIn(contamination.normalize(text), own, path.name)

    def test_cli_emits_v2_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "split.json"
            self.assertEqual(ah2.main(["--emit-dev-split", str(out), "--seed", "5", "--items-per-family", "1"]), 0)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["task_version"], "v2")
            self.assertEqual(len(payload["items"]), 4)


if __name__ == "__main__":
    unittest.main()
