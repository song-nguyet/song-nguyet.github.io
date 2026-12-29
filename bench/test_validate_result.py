#!/usr/bin/env python3
"""Tests for bench/validate_result.py schema dispatch (NB2 vs Big-Bet envelopes)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench import validate_result as vr


class TestValidateResultDispatch(unittest.TestCase):
    def test_big_bet_envelope_is_dispatched_to_big_bets_validator(self):
        payload = {
            "schema_version": "neuralese-big-bet-result-v1",
            "study_id": "DRAFT-RELAY-ATLAS",
            "status": "pilot",
            "evidence_class": "internal_self_reported",
            "source_commit": "abcdef1",
            "split": {"split_id": "dev-v1", "split_sha256": "0" * 64},
            "model_manifest": [{"id": "m"}],
            "seeds": [1],
            "metrics": {"row_count": 1},
            "uncertainties": {},
            "deviations": ["two_family_pilot"],
            "artifacts": ["a"],
            "limits": ["l"],
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bigbet.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            errors = vr.validate(p, {})
        self.assertEqual(errors, [])

    def test_invalid_big_bet_envelope_still_fails(self):
        payload = {"schema_version": "neuralese-big-bet-result-v1", "study_id": "X"}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            errors = vr.validate(p, {})
        self.assertTrue(errors)

    def test_nb2_path_unchanged_for_non_big_bet(self):
        payload = {"schema_version": "neuralese-bench-result/2.0"}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "nb2.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            errors = vr.validate(p, {"required": ["schema_version", "task"]})
        self.assertTrue(errors)


if __name__ == "__main__":
    unittest.main()
