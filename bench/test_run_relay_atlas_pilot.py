from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

from bench import relay_atlas_core as core
from bench import relay_atlas_dev_data as dev_data
from bench import relay_atlas_measure as measure
from bench import run_relay_atlas_pilot as runner
from bench.big_bets.validate_result import validate_result
from bench.test_relay_atlas_measure import FakeAtlasModel, _suite


def _audit():
    return {
        "schema": "neuralese.relay-atlas-resource-audit.v1",
        "eligible": [
            {"id": "fake/A", "revision": "fake/A-rev", "hidden_dim": 8, "num_layers": 4},
            {"id": "fake/B", "revision": "fake/B-rev", "hidden_dim": 6, "num_layers": 4},
        ],
        "unavailable": [],
        "reserved": [{"id": "EleutherAI/pythia-70m", "reason": "active C50/C51 workstream"}],
        "eligible_count": 2,
        "minimum_eligible_for_freeze": 3,
        "scope_deviation": "two_family_pilot",
        "freeze_ready": False,
    }


def _models():
    return {
        "fake/A": FakeAtlasModel("fake/A", 8),
        "fake/B": FakeAtlasModel("fake/B", 6),
    }


class TestRunRelayAtlasPilot(unittest.TestCase):
    def _run(self, *, audit=None, seeds=(20261227, 20261228)):
        with patch.object(measure, "SOURCE_LAYERS", (1,)), patch.object(measure, "DEST_LAYERS", (2,)):
            return runner.run_pilot(
                audit=_audit() if audit is None else audit,
                suite=_suite(),
                models=_models(),
                seeds=seeds,
                source_commit="9b61929",
            )

    def test_pilot_report_is_schema_valid_and_development_only(self):
        report = self._run()

        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "DRAFT-RELAY-ATLAS")
        self.assertEqual(report["status"], "pilot")
        self.assertEqual(report["evidence_class"], "internal_self_reported")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertTrue(report["metrics"]["rows"])
        self.assertTrue(all(row["label"] == "development_exploratory" for row in report["metrics"]["rows"]))
        self.assertEqual(validate_result(report), [])
        self.assertIn("pair_prediction", report["metrics"])
        self.assertIn("controls", report["metrics"])
        self.assertIn("two_family_pilot", report["deviations"])
        self.assertTrue(any("Pythia" in item for item in report["deviations"]))
        suite_sha = dev_data.canonical_sha256(_suite())
        self.assertEqual(report["artifacts"]["suite_sha256"], suite_sha)
        prediction = report["metrics"]["pair_prediction"]
        self.assertIn("mae", prediction["metrics"])
        self.assertEqual(len(prediction["bootstrap_by_seed"]), 2)
        self.assertIn("per_cell_seed_ranges", report["uncertainties"])

    def test_fewer_than_two_families_refuses_to_run(self):
        audit = _audit()
        audit["eligible"] = audit["eligible"][:1]
        audit["eligible_count"] = 1
        with self.assertRaises(ValueError):
            self._run(audit=audit)

    def test_parse_int_csv_accepts_layer_and_seed_overrides(self):
        self.assertEqual(runner._parse_int_csv("6,12,18,22"), (6, 12, 18, 22))
        self.assertEqual(runner._parse_int_csv(" 20261227 "), (20261227,))
        with self.assertRaises(ValueError):
            runner._parse_int_csv("")
        with self.assertRaises(ValueError):
            runner._parse_int_csv("6,oops")

    def test_custom_grid_records_reduced_grid_deviation(self):
        with patch.object(measure, "SOURCE_LAYERS", (1, 2)), patch.object(measure, "DEST_LAYERS", (2,)):
            report = runner.run_pilot(
                audit=_audit(),
                suite=_suite(),
                models=_models(),
                seeds=(20261227, 20261228),
                source_commit="9b61929",
                source_layers=(1,),
                dest_layers=(2,),
            )
        self.assertTrue(any(item.startswith("reduced_grid_dev_fallback") for item in report["deviations"]))


if __name__ == "__main__":
    unittest.main()
