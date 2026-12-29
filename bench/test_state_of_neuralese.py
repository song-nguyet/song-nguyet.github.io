#!/usr/bin/env python3
"""Tests for the State of Neuralese consolidation report generator."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench import state_of_neuralese as son


def _valid_envelope(study_id: str = "DRAFT-TEST") -> dict:
    return {
        "schema_version": "neuralese-big-bet-result-v1",
        "study_id": study_id,
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": "abcdef1",
        "split": {"split_id": "test-split", "split_sha256": "a" * 64},
        "model_manifest": [{"id": "synthetic", "revision": "rev-1"}],
        "seeds": [7],
        "metrics": {"row_count": 3},
        "uncertainties": {"note": "dev only"},
        "deviations": [],
        "artifacts": ["bench/demo.py"],
        "limits": "development-only synthetic fixture",
        "development_only": True,
        "confirmatory_claim": False,
    }


class TestStateOfNeuralese(unittest.TestCase):
    def test_build_state_classifies_valid_invalid_and_non_big_bet(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td) / "results"
            prereg = Path(td) / "prereg"
            results.mkdir()
            prereg.mkdir()
            (results / "valid.json").write_text(json.dumps(_valid_envelope()), encoding="utf-8")
            bad = _valid_envelope("DRAFT-BAD")
            bad["limits"] = ""
            (results / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
            (results / "broken.json").write_text("{not json", encoding="utf-8")
            (results / "other.json").write_text(json.dumps({"schema_version": "other-v1"}), encoding="utf-8")
            (prereg / "DRAFT-TEST.md").write_text("# test", encoding="utf-8")
            (prereg / "DRAFT-MISSING.md").write_text("# missing", encoding="utf-8")
            state = son.build_state(results, prereg)
            self.assertEqual(state["schema"], son.STATE_SCHEMA)
            self.assertEqual(state["total_json_files"], 4)
            self.assertEqual(state["big_bet_valid"], 1)
            self.assertEqual(len(state["big_bet_invalid"]), 2)
            self.assertEqual(state["non_big_bet_files"], ["other.json"])
            self.assertEqual([e["study_id"] for e in state["envelopes"]], ["DRAFT-TEST"])
            drafts = {d["slug"]: d for d in state["draft_bets"]}
            self.assertTrue(drafts["DRAFT-TEST"]["has_result"])
            self.assertEqual(drafts["DRAFT-TEST"]["status"], "pilot_result_present")
            self.assertFalse(drafts["DRAFT-MISSING"]["has_result"])
            self.assertEqual(drafts["DRAFT-MISSING"]["status"], "draft_only")

    def test_cli_writes_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td) / "results"
            prereg = Path(td) / "prereg"
            results.mkdir()
            prereg.mkdir()
            (results / "valid.json").write_text(json.dumps(_valid_envelope()), encoding="utf-8")
            (prereg / "DRAFT-TEST.md").write_text("# test", encoding="utf-8")
            out_json = Path(td) / "state.json"
            out_md = Path(td) / "state.md"
            rc = son.main([
                "--results-dir", str(results),
                "--prereg-dir", str(prereg),
                "--out-json", str(out_json),
                "--out-md", str(out_md),
            ])
            self.assertEqual(rc, 0)
            state = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(state["schema"], son.STATE_SCHEMA)
            text = out_md.read_text(encoding="utf-8")
            self.assertIn("DRAFT-TEST", text)
            self.assertIn("development_only", text)
            self.assertIn("STRUCTURAL VALIDATION ONLY", text)

    def test_real_repo_results_are_all_valid(self):
        bench_dir = Path(__file__).resolve().parent
        state = son.build_state(bench_dir / "results", bench_dir / "prereg")
        self.assertEqual(state["big_bet_invalid"], [])
        self.assertGreaterEqual(state["big_bet_valid"], 4)
        slugs = {d["slug"] for d in state["draft_bets"]}
        self.assertIn("DRAFT-RELAY-ATLAS", slugs)
        self.assertIn("DRAFT-MEMORY-OS", slugs)


if __name__ == "__main__":
    unittest.main()
