from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bench.check_relay_atlas_freeze as freeze


def _audit(eligible_count: int = 3) -> dict:
    return {
        "schema": "neuralese.relay-atlas-resource-audit.v1",
        "eligible": [
            {"id": f"family-{index}", "revision": f"rev-{index}"}
            for index in range(eligible_count)
        ],
        "eligible_count": eligible_count,
        "minimum_eligible_for_freeze": 3,
        "scope_deviation": "two_family_pilot" if eligible_count < 3 else None,
        "freeze_ready": False,
    }


def _report() -> dict:
    return {
        "schema_version": "neuralese-big-bet-result-v1",
        "study_id": "DRAFT-RELAY-ATLAS",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "confirmatory_claim": False,
        "development_only": True,
    }


def _release() -> dict:
    return {
        "owner_approval": True,
        "prereg_sha256": "a" * 64,
        "hidden_split_sha256": "b" * 64,
        "custodian": "owner",
        "reveal_rule": "reveal after preregistration freeze and owner sign-off",
        "external_reviewer_contact": "reviewer@example.invalid",
    }


class TestRelayAtlasFreezeGate(unittest.TestCase):
    def test_complete_release_metadata_is_freeze_ready(self):
        gate = freeze.evaluate_freeze_gate(_audit(3), _report(), _release())

        self.assertTrue(gate["freeze_ready"])
        self.assertEqual(gate["blockers"], [])
        self.assertEqual(gate["schema"], "neuralese.relay-atlas-freeze-gate.v1")
        self.assertEqual(gate["eligible_count"], 3)
        for key in (
            "owner_approval",
            "prereg_sha256",
            "hidden_split_sha256",
            "custodian",
            "reveal_rule",
            "external_reviewer_contact",
        ):
            self.assertEqual(gate["release"][key], _release()[key])

    def test_two_family_audit_and_missing_release_metadata_are_blocked(self):
        gate = freeze.evaluate_freeze_gate(_audit(2), _report(), None)

        self.assertFalse(gate["freeze_ready"])
        self.assertIn("fewer_than_three_eligible_families", gate["blockers"])
        self.assertIn("owner_approval_missing", gate["blockers"])
        self.assertIn("hidden_split_not_frozen", gate["blockers"])
        self.assertEqual(gate["eligible_count"], 2)
        self.assertEqual(gate["minimum_eligible_for_freeze"], 3)

    def test_each_single_gate_violation_blocks_with_matching_code(self):
        cases = [
            ("eligible_count", lambda audit, report, release: audit.update(eligible_count=2, eligible=audit["eligible"][:2]), "fewer_than_three_eligible_families"),
            ("confirmatory", lambda audit, report, release: report.update(confirmatory_claim=True), "confirmatory_claim_must_be_false"),
            ("status", lambda audit, report, release: report.update(status="confirmatory"), "status_not_pilot"),
            ("evidence", lambda audit, report, release: report.update(evidence_class="external_reproduced"), "evidence_class_not_internal_self_reported"),
            ("owner", lambda audit, report, release: release.pop("owner_approval"), "owner_approval_missing"),
            ("owner false", lambda audit, report, release: release.update(owner_approval=False), "owner_approval_missing"),
            ("prereg", lambda audit, report, release: release.pop("prereg_sha256"), "prereg_sha256_missing"),
            ("prereg bad", lambda audit, report, release: release.update(prereg_sha256="z" * 64), "prereg_sha256_missing"),
            ("hidden", lambda audit, report, release: release.pop("hidden_split_sha256"), "hidden_split_not_frozen"),
            ("hidden bad", lambda audit, report, release: release.update(hidden_split_sha256="short"), "hidden_split_not_frozen"),
            ("custodian", lambda audit, report, release: release.pop("custodian"), "custodian_missing"),
            ("custodian blank", lambda audit, report, release: release.update(custodian="  "), "custodian_missing"),
            ("reveal", lambda audit, report, release: release.pop("reveal_rule"), "reveal_rule_missing"),
            ("external", lambda audit, report, release: release.pop("external_reviewer_contact"), "external_reviewer_contact_missing"),
        ]
        for label, mutate, expected in cases:
            with self.subTest(label):
                audit = _audit(3)
                report = _report()
                release = _release()
                mutate(audit, report, release)
                gate = freeze.evaluate_freeze_gate(audit, report, release)
                self.assertFalse(gate["freeze_ready"])
                self.assertIn(expected, gate["blockers"])
                self.assertEqual(freeze.evaluate_freeze_gate(_audit(3), _report(), _release())["blockers"], [])

    def test_gate_is_metadata_only_and_never_opens_split_files(self):
        release = _release()
        release["hidden_split_path"] = "/nonexistent/confirmatory_split.json"
        with patch("builtins.open", side_effect=AssertionError("must not open files")), patch.object(
            Path, "open", side_effect=AssertionError("must not open files")
        ), patch.object(Path, "exists", side_effect=AssertionError("must not probe files")):
            gate = freeze.evaluate_freeze_gate(_audit(3), _report(), release)

        self.assertTrue(gate["freeze_ready"])
        self.assertNotIn("hidden_split_path", gate["release"])
        self.assertNotIn("hidden_split_path", json.dumps(gate))

    def test_release_metadata_is_never_mutated(self):
        release = _release()
        original = copy.deepcopy(release)
        freeze.evaluate_freeze_gate(_audit(3), _report(), release)
        self.assertEqual(release, original)

    def test_cli_writes_blocked_gate_and_returns_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit_path = root / "audit.json"
            report_path = root / "report.json"
            out_path = root / "gate.json"
            audit_path.write_text(json.dumps(_audit(2)), encoding="utf-8")
            report_path.write_text(json.dumps(_report()), encoding="utf-8")

            code = freeze.main(["--audit", str(audit_path), "--report", str(report_path), "--out", str(out_path)])

            self.assertEqual(code, 0)
            gate = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertFalse(gate["freeze_ready"])
            self.assertIn("fewer_than_three_eligible_families", gate["blockers"])
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["audit.json", "gate.json", "report.json"])

    def test_cli_accepts_release_metadata_and_returns_two_on_invalid_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit_path = root / "audit.json"
            report_path = root / "report.json"
            release_path = root / "release.json"
            out_path = root / "gate.json"
            audit_path.write_text(json.dumps(_audit(3)), encoding="utf-8")
            report_path.write_text(json.dumps(_report()), encoding="utf-8")
            release_path.write_text(json.dumps(_release()), encoding="utf-8")

            code = freeze.main([
                "--audit", str(audit_path),
                "--report", str(report_path),
                "--release", str(release_path),
                "--out", str(out_path),
            ])
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(out_path.read_text(encoding="utf-8"))["freeze_ready"])

            bad_path = root / "bad.json"
            bad_path.write_text("[]", encoding="utf-8")
            self.assertEqual(
                freeze.main(["--audit", str(bad_path), "--report", str(report_path), "--out", str(root / "bad-gate.json")]),
                2,
            )
            bad_audit = root / "bad-audit.json"
            bad_audit.write_text(json.dumps({"eligible_count": True}), encoding="utf-8")
            self.assertEqual(
                freeze.main(["--audit", str(bad_audit), "--report", str(report_path), "--out", str(root / "bad-gate-2.json")]),
                2,
            )
            self.assertFalse((root / "bad-gate.json").exists())
            self.assertFalse((root / "bad-gate-2.json").exists())


if __name__ == "__main__":
    unittest.main()
