from __future__ import annotations

import builtins
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bench.check_relay_atlas_freeze import evaluate_freeze_gate, main


def _audit(**overrides):
    audit = {
        "schema": "neuralese.relay-atlas-resource-audit.v1",
        "eligible": [{"id": f"model-{index}"} for index in range(3)],
        "eligible_count": 3,
        "minimum_eligible_for_freeze": 3,
        "scope_deviation": None,
    }
    audit.update(overrides)
    return audit


def _report(**overrides):
    report = {
        "schema_version": "neuralese-big-bet-result-v1",
        "study_id": "DRAFT-RELAY-ATLAS",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "development_only": True,
        "confirmatory_claim": False,
        "source_commit": "abc1234",
    }
    report.update(overrides)
    return report


def _release(**overrides):
    release = {
        "owner_approval": True,
        "prereg_sha256": "a" * 64,
        "hidden_split_sha256": "b" * 64,
        "custodian": "study custodian",
        "reveal_rule": "reveal only after analysis code is hashed",
        "external_reviewer_contact": "reviewer@example.invalid",
    }
    release.update(overrides)
    return release


class TestEvaluateFreezeGate(unittest.TestCase):
    def test_fully_populated_valid_fixture_is_freeze_ready(self):
        gate = evaluate_freeze_gate(_audit(), _report(), _release())
        self.assertIs(gate["freeze_ready"], True)
        self.assertEqual(gate["blockers"], [])

    def test_each_single_mutation_blocks_with_matching_code(self):
        cases = []

        audit = _audit(eligible_count=2)
        cases.append((audit, _report(), _release(), "fewer_than_three_eligible_families"))

        cases.append((_audit(), _report(confirmatory_claim=True), _release(), "confirmatory_claim_present"))
        cases.append((_audit(), _report(confirmatory_claim=None), _release(), "confirmatory_claim_present"))
        cases.append((_audit(), _report(confirmatory_claim=0), _release(), "confirmatory_claim_present"))
        cases.append((_audit(), _report(confirmatory_claim="false"), _release(), "confirmatory_claim_present"))

        report_missing_claim = _report()
        del report_missing_claim["confirmatory_claim"]
        cases.append((_audit(), report_missing_claim, _release(), "confirmatory_claim_present"))
        cases.append((_audit(), _report(status="confirmatory"), _release(), "report_status_not_pilot"))
        cases.append((_audit(), _report(evidence_class="external_reproduced"), _release(), "evidence_class_not_internal_self_reported"))
        cases.append((_audit(), _report(development_only=False), _release(), "development_only_not_true"))

        release = _release()
        del release["owner_approval"]
        cases.append((_audit(), _report(), release, "owner_approval_missing"))

        release = _release()
        del release["prereg_sha256"]
        cases.append((_audit(), _report(), release, "prereg_sha256_missing"))

        release = _release()
        del release["hidden_split_sha256"]
        cases.append((_audit(), _report(), release, "hidden_split_not_frozen"))

        release = _release()
        del release["custodian"]
        cases.append((_audit(), _report(), release, "custodian_missing"))

        release = _release()
        del release["reveal_rule"]
        cases.append((_audit(), _report(), release, "reveal_rule_missing"))

        release = _release()
        del release["external_reviewer_contact"]
        cases.append((_audit(), _report(), release, "external_reviewer_contact_missing"))

        for audit_fixture, report_fixture, release_fixture, code in cases:
            with self.subTest(code=code):
                gate = evaluate_freeze_gate(
                    copy.deepcopy(audit_fixture),
                    copy.deepcopy(report_fixture),
                    copy.deepcopy(release_fixture),
                )
                self.assertIs(gate["freeze_ready"], False)
                self.assertIn(code, gate["blockers"])

    def test_pending_report_adds_detached_run_blocker(self):
        gate = evaluate_freeze_gate(_audit(), None, _release())
        self.assertIs(gate["freeze_ready"], False)
        self.assertEqual(gate["blockers"], ["pilot_report_pending_detached_run"])

    def test_current_two_family_audit_without_release_is_blocked(self):
        audit = _audit(eligible_count=2, eligible=[{"id": "a"}, {"id": "b"}])
        gate = evaluate_freeze_gate(audit, None)
        self.assertIs(gate["freeze_ready"], False)
        for code in (
            "fewer_than_three_eligible_families",
            "owner_approval_missing",
            "prereg_sha256_missing",
            "hidden_split_not_frozen",
            "custodian_missing",
            "reveal_rule_missing",
            "external_reviewer_contact_missing",
            "pilot_report_pending_detached_run",
        ):
            self.assertIn(code, gate["blockers"])

    def test_invalid_release_values_block(self):
        gate = evaluate_freeze_gate(
            _audit(), _report(),
            _release(owner_approval=False, prereg_sha256="xyz", custodian="  "),
        )
        self.assertIs(gate["freeze_ready"], False)
        for code in ("owner_approval_missing", "prereg_sha256_invalid", "custodian_missing"):
            self.assertIn(code, gate["blockers"])

    def test_evaluation_never_opens_files_or_creates_manifest(self):
        release = _release(
            hidden_split_path="/nonexistent/hidden-split.json",
            manifest_path="manifest.json",
        )
        with tempfile.TemporaryDirectory() as tmp:
            opened = []
            real_open = builtins.open

            def counting_open(file, *args, **kwargs):
                opened.append(str(file))
                return real_open(file, *args, **kwargs)

            with mock.patch("builtins.open", counting_open):
                gate = evaluate_freeze_gate(_audit(), _report(), release)
            self.assertTrue(gate["freeze_ready"])
            self.assertEqual(opened, [])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_rejects_malformed_inputs(self):
        with self.assertRaises(ValueError):
            evaluate_freeze_gate("not-a-mapping", _report(), _release())
        with self.assertRaises(ValueError):
            evaluate_freeze_gate(_audit(), "not-a-mapping", _release())
        with self.assertRaises(ValueError):
            evaluate_freeze_gate(_audit(), _report(), "not-a-mapping")
        with self.assertRaises(ValueError):
            evaluate_freeze_gate(_audit(eligible_count="three"), _report(), _release())


class TestFreezeGateCli(unittest.TestCase):
    def test_cli_evaluates_audit_only_gate_and_exits_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit_path = Path(tmp) / "audit.json"
            out_path = Path(tmp) / "gate.json"
            audit_path.write_text(json.dumps(_audit(eligible_count=2)), encoding="utf-8")
            code = main(["--audit", str(audit_path), "--out", str(out_path)])
            self.assertEqual(code, 0)
            gate = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertIs(gate["freeze_ready"], False)
            self.assertIn("pilot_report_pending_detached_run", gate["blockers"])
            self.assertIn("fewer_than_three_eligible_families", gate["blockers"])

    def test_cli_missing_audit_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "gate.json"
            code = main(["--audit", str(Path(tmp) / "absent.json"), "--out", str(out_path)])
            self.assertEqual(code, 2)
            self.assertFalse(out_path.exists())


if __name__ == "__main__":
    unittest.main()
