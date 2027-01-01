#!/usr/bin/env python3
"""Tests for metadata-only DRAFT-LATENT-SAFETY freeze gate."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bench import check_safety_freeze as gate


class TestSafetyFreezeGate(unittest.TestCase):
    def _audit(self):
        return {
            "eligible_count": 3,
            "threat_model_valid": True,
            "attacker_adapters_implemented": True,
            "defender_adapters_implemented": True,
            "synthetic_probe_suite_frozen": True,
            "model_backend_implemented": True,
        }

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
            "responsible_release_review": True,
        }

    def test_valid_fixture_ready(self):
        out = gate.evaluate_safety_gate(self._audit(), self._report(), self._release())
        self.assertTrue(out["freeze_ready"])
        self.assertEqual(out["blockers"], [])

    def test_confirmatory_claim_strict_false(self):
        for value in (True, None, 0, "false", "missing"):
            r = self._report()
            if value == "missing":
                del r["confirmatory_claim"]
            else:
                r["confirmatory_claim"] = value
            out = gate.evaluate_safety_gate(self._audit(), r, self._release())
            self.assertFalse(out["freeze_ready"])
            self.assertIn("confirmatory_claim_must_be_false", out["blockers"])

    def test_blockers(self):
        cases = [
            ("audit", lambda a, r, l: a.update(eligible_count=2), "fewer_than_three_eligible_families"),
            ("audit", lambda a, r, l: a.update(threat_model_valid=False), "threat_model_invalid"),
            ("audit", lambda a, r, l: a.update(attacker_adapters_implemented=False), "attacker_adapters_not_implemented"),
            ("audit", lambda a, r, l: a.update(defender_adapters_implemented=False), "defender_adapters_not_implemented"),
            ("audit", lambda a, r, l: a.update(synthetic_probe_suite_frozen=False), "synthetic_probe_suite_not_frozen"),
            ("audit", lambda a, r, l: a.update(model_backend_implemented=False), "model_backend_not_implemented"),
            ("report", lambda a, r, l: r.update(status="confirmatory"), "status_not_pilot"),
            ("report", lambda a, r, l: r.update(evidence_class="external_reproduced"), "evidence_class_not_internal_self_reported"),
            ("report", lambda a, r, l: r.update(development_only=False), "development_only_must_be_true"),
            ("release", lambda a, r, l: l.pop("owner_approval"), "owner_approval_missing"),
            ("release", lambda a, r, l: l.update(prereg_sha256="bad"), "prereg_sha256_missing"),
            ("release", lambda a, r, l: l.pop("hidden_split_sha256"), "hidden_split_not_frozen"),
            ("release", lambda a, r, l: l.update(custodian=" "), "custodian_missing"),
            ("release", lambda a, r, l: l.pop("reveal_rule"), "reveal_rule_missing"),
            ("release", lambda a, r, l: l.pop("external_reviewer_contact"), "external_reviewer_contact_missing"),
            ("release", lambda a, r, l: l.update(responsible_release_review=False), "responsible_release_review_missing"),
        ]
        for kind, mutate, code in cases:
            a, r, l = self._audit(), self._report(), self._release()
            mutate(a, r, l)
            out = gate.evaluate_safety_gate(a, r, l)
            self.assertFalse(out["freeze_ready"], code)
            self.assertIn(code, out["blockers"])

    def test_current_audit_blocks_without_file_access(self):
        audit = json.loads(Path(__file__).with_name("safety_resource_audit.json").read_text())
        with mock.patch("builtins.open", side_effect=AssertionError("opened file")):
            out = gate.evaluate_safety_gate(audit, None)
        self.assertFalse(out["freeze_ready"])
        for code in (
            "fewer_than_three_eligible_families", "attacker_adapters_not_implemented",
            "defender_adapters_not_implemented", "synthetic_probe_suite_not_frozen",
            "model_backend_not_implemented", "pilot_report_pending",
            "owner_approval_missing", "prereg_sha256_missing", "hidden_split_not_frozen",
            "custodian_missing", "reveal_rule_missing",
            "external_reviewer_contact_missing", "responsible_release_review_missing",
        ):
            self.assertIn(code, out["blockers"])

    def test_cli_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "audit.json"; a.write_text(json.dumps({"eligible_count": 2}))
            out = Path(td) / "gate.json"
            self.assertEqual(gate.main(["--audit", str(a), "--out", str(out)]), 0)
            self.assertFalse(json.loads(out.read_text())["freeze_ready"])


if __name__ == "__main__":
    unittest.main()
