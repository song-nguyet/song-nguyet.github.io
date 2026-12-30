#!/usr/bin/env python3
"""Tests for metadata-only DRAFT-UNIVERSAL-TRANSLATOR freeze gate."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bench import check_translator_freeze as gate


class TestTranslatorFreezeGate(unittest.TestCase):
    def _audit(self):
        return {"eligible_count": 3, "unseen_pair_available": True, "scope_deviation": None}

    def _report(self):
        return {
            "status": "pilot",
            "evidence_class": "internal_self_reported",
            "confirmatory_claim": False,
            "development_only": True,
        }

    def _release(self):
        return {
            "owner_approval": True,
            "prereg_sha256": "a" * 64,
            "hidden_split_sha256": "b" * 64,
            "custodian": "custodian",
            "reveal_rule": "reveal after owner approval",
            "external_reviewer_contact": "reviewer@example.org",
        }

    def test_valid_fixture_is_ready(self):
        out = gate.evaluate_translator_gate(self._audit(), self._report(), self._release())
        self.assertTrue(out["freeze_ready"])
        self.assertEqual(out["blockers"], [])
        self.assertTrue(out["metadata_only"])

    def test_confirmatory_claim_must_be_exact_false(self):
        for value in (True, None, 0, "false", "missing"):
            report = self._report()
            if value == "missing":
                del report["confirmatory_claim"]
            else:
                report["confirmatory_claim"] = value
            out = gate.evaluate_translator_gate(self._audit(), report, self._release())
            self.assertFalse(out["freeze_ready"], value)
            self.assertIn("confirmatory_claim_must_be_false", out["blockers"])

    def test_each_missing_condition_blocks(self):
        cases = [
            ("audit", lambda a, r, l: a.update(eligible_count=2), "fewer_than_three_eligible_families"),
            ("audit", lambda a, r, l: a.update(unseen_pair_available=False), "no_unseen_model_pair"),
            ("audit", lambda a, r, l: a.update(scope_deviation="two_family_no_unseen_pair"), "no_unseen_model_pair"),
            ("report", lambda a, r, l: r.update(status="confirmatory"), "status_not_pilot"),
            ("report", lambda a, r, l: r.update(evidence_class="external_reproduced"), "evidence_class_not_internal_self_reported"),
            ("report", lambda a, r, l: r.update(development_only=False), "development_only_must_be_true"),
            ("release", lambda a, r, l: l.pop("owner_approval"), "owner_approval_missing"),
            ("release", lambda a, r, l: l.update(prereg_sha256="bad"), "prereg_sha256_missing"),
            ("release", lambda a, r, l: l.pop("hidden_split_sha256"), "hidden_split_not_frozen"),
            ("release", lambda a, r, l: l.update(custodian=" "), "custodian_missing"),
            ("release", lambda a, r, l: l.pop("reveal_rule"), "reveal_rule_missing"),
            ("release", lambda a, r, l: l.pop("external_reviewer_contact"), "external_reviewer_contact_missing"),
        ]
        for kind, mutate, code in cases:
            audit, report, release = self._audit(), self._report(), self._release()
            target = {"audit": audit, "report": report, "release": release}[kind]
            mutate(audit, report, release) if kind == "audit" else mutate(audit, report, release)
            out = gate.evaluate_translator_gate(audit, report, release)
            self.assertFalse(out["freeze_ready"], code)
            self.assertIn(code, out["blockers"])

    def test_current_audit_without_report_is_blocked_without_file_access(self):
        audit = json.loads(
            (Path(__file__).resolve().parent / "translator_resource_audit.json").read_text(encoding="utf-8")
        )
        with mock.patch("builtins.open", side_effect=AssertionError("opened a file")):
            out = gate.evaluate_translator_gate(audit, None)
        self.assertFalse(out["freeze_ready"])
        for code in (
            "fewer_than_three_eligible_families",
            "no_unseen_model_pair",
            "pilot_report_pending",
            "owner_approval_missing",
            "prereg_sha256_missing",
            "hidden_split_not_frozen",
            "custodian_missing",
            "reveal_rule_missing",
            "external_reviewer_contact_missing",
        ):
            self.assertIn(code, out["blockers"])

    def test_cli_outputs_blocked_gate(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            audit = tmp / "audit.json"
            audit.write_text(json.dumps({"eligible_count": 2, "unseen_pair_available": False}), encoding="utf-8")
            out_path = tmp / "gate.json"
            rc = gate.main(["--audit", str(audit), "--out", str(out_path)])
            self.assertEqual(rc, 0)
            out = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertFalse(out["freeze_ready"])


if __name__ == "__main__":
    unittest.main()
