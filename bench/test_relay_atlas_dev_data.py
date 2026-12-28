from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench import relay_atlas_dev_data


class TestRelayAtlasDevData(unittest.TestCase):
    def test_builds_deterministic_development_suite(self):
        suite = relay_atlas_dev_data.build_dev_suite()
        self.assertEqual(suite, relay_atlas_dev_data.build_dev_suite())
        self.assertEqual(suite["schema"], "neuralese.relay-atlas.dev-suite.v1")
        self.assertEqual(
            suite["task_families"],
            ["compass_turn", "season_cycle", "color_mix", "weekday_next"],
        )
        self.assertEqual(len(suite["alignment"]["fit"]), 96)
        self.assertEqual(len(suite["alignment"]["val"]), 32)
        self.assertEqual(len(suite["items"]), 32)
        self.assertEqual(len({item["id"] for item in suite["items"]}), 32)
        self.assertEqual(len({item["scenario_id"] for item in suite["items"]}), 16)
        self.assertEqual(len(suite["task_families"]), len(set(suite["task_families"])))
        for scenario_id in {item["scenario_id"] for item in suite["items"]}:
            pair = [item for item in suite["items"] if item["scenario_id"] == scenario_id]
            self.assertEqual(len(pair), 2)
            self.assertEqual(pair[0]["receiver_prompt"], pair[1]["receiver_prompt"])
            self.assertEqual(pair[0]["target"], pair[1]["alternate"])
            self.assertEqual(pair[1]["target"], pair[0]["alternate"])

    def test_exact_match_against_existing_split_fails_clean_gate(self):
        suite = relay_atlas_dev_data.build_dev_suite()
        with tempfile.TemporaryDirectory() as tmp:
            split_dir = Path(tmp)
            split = split_dir / "old.json"
            split.write_text(
                json.dumps({"items": [{"prompt": suite["items"][0]["sender_prompt"]}]}),
                encoding="utf-8",
            )

            report = relay_atlas_dev_data.scan_against_existing(suite, split_dir)
            self.assertTrue(report["exact_matches"])
            with self.assertRaises(ValueError):
                relay_atlas_dev_data.assert_clean_suite(suite, split_dir)

    def test_in_suite_exact_and_near_duplicates_are_reported(self):
        suite = relay_atlas_dev_data.build_dev_suite()
        suite["items"][1]["sender_prompt"] = suite["items"][0]["sender_prompt"]
        suite["items"][2]["sender_prompt"] = suite["items"][0]["sender_prompt"] + " velvet"

        report = relay_atlas_dev_data.scan_against_existing(suite, Path("/nonexistent/splits"))

        self.assertTrue(report["in_suite_exact_duplicates"])
        self.assertTrue(report["in_suite_near_matches"])
        with self.assertRaises(ValueError):
            relay_atlas_dev_data.assert_clean_suite(suite, Path("/nonexistent/splits"))

    def test_rejects_duplicate_item_ids_and_blank_prompts(self):
        suite = relay_atlas_dev_data.build_dev_suite()
        suite["items"][1]["id"] = suite["items"][0]["id"]
        suite["items"][2]["receiver_prompt"] = "   "

        report = relay_atlas_dev_data.scan_against_existing(suite, Path("/nonexistent/splits"))

        self.assertTrue(any("duplicate item id" in error for error in report["structural_errors"]))
        self.assertTrue(any("blank prompt" in error for error in report["structural_errors"]))
        with self.assertRaises(ValueError):
            relay_atlas_dev_data.assert_clean_suite(suite, Path("/nonexistent/splits"))


if __name__ == "__main__":
    unittest.main()
