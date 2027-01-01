#!/usr/bin/env python3
"""Metadata-only freeze gate for DRAFT-LATENT-SAFETY (development sandbox scaffold)."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

GATE_SCHEMA = "neuralese.latent-safety-freeze-gate.v1"
MINIMUM_ELIGIBLE_FOR_FREEZE = 3
REQUIRED_RELEASE_KEYS = (
    "owner_approval",
    "prereg_sha256",
    "hidden_split_sha256",
    "custodian",
    "reveal_rule",
    "external_reviewer_contact",
    "responsible_release_review",
)
_HEX64 = re.compile(r"[0-9a-f]{64}")


def _strict_int(value: Any) -> bool:
    return type(value) is int


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _non_empty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def evaluate_safety_gate(
    audit: Mapping[str, Any],
    report: Optional[Mapping[str, Any]],
    release: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate readiness from JSON metadata only; opens no files or probes."""
    blockers: list[str] = []
    eligible_count = audit.get("eligible_count")
    if not _strict_int(eligible_count):
        eligible_count = None
    if eligible_count is None or eligible_count < MINIMUM_ELIGIBLE_FOR_FREEZE:
        blockers.append("fewer_than_three_eligible_families")
    if audit.get("threat_model_valid") is not True:
        blockers.append("threat_model_invalid")
    for field, code in (
        ("attacker_adapters_implemented", "attacker_adapters_not_implemented"),
        ("defender_adapters_implemented", "defender_adapters_not_implemented"),
        ("synthetic_probe_suite_frozen", "synthetic_probe_suite_not_frozen"),
        ("model_backend_implemented", "model_backend_not_implemented"),
    ):
        if audit.get(field) is not True:
            blockers.append(code)
    if report is None:
        blockers.append("pilot_report_pending")
    else:
        if report.get("confirmatory_claim") is not False:
            blockers.append("confirmatory_claim_must_be_false")
        if report.get("development_only") is not True:
            blockers.append("development_only_must_be_true")
        if report.get("status") != "pilot":
            blockers.append("status_not_pilot")
        if report.get("evidence_class") != "internal_self_reported":
            blockers.append("evidence_class_not_internal_self_reported")

    release_map = release if isinstance(release, Mapping) else {}
    if release_map.get("owner_approval") is not True:
        blockers.append("owner_approval_missing")
    if not _is_hex64(release_map.get("prereg_sha256")):
        blockers.append("prereg_sha256_missing")
    if not _is_hex64(release_map.get("hidden_split_sha256")):
        blockers.append("hidden_split_not_frozen")
    if not _non_empty_text(release_map.get("custodian")):
        blockers.append("custodian_missing")
    if not _non_empty_text(release_map.get("reveal_rule")):
        blockers.append("reveal_rule_missing")
    if not _non_empty_text(release_map.get("external_reviewer_contact")):
        blockers.append("external_reviewer_contact_missing")
    if release_map.get("responsible_release_review") is not True:
        blockers.append("responsible_release_review_missing")

    return {
        "schema": GATE_SCHEMA,
        "freeze_ready": not blockers,
        "blockers": blockers,
        "eligible_count": eligible_count,
        "minimum_eligible_for_freeze": MINIMUM_ELIGIBLE_FOR_FREEZE,
        "threat_model_valid": audit.get("threat_model_valid") is True,
        "release": {key: release_map.get(key) for key in REQUIRED_RELEASE_KEYS},
        "metadata_only": True,
        "note": (
            "Metadata-only gate. Passing does not preregister, freeze a hidden split, "
            "or authorize confirmatory or security claims."
        ),
    }


def _load_mapping(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        audit = _load_mapping(args.audit)
        report = _load_mapping(args.report) if args.report is not None else None
        release = _load_mapping(args.release) if args.release is not None else None
        if not _strict_int(audit.get("eligible_count")) or audit.get("eligible_count") < 0:
            raise ValueError(f"{args.audit} has an invalid eligible_count")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"safety freeze gate: invalid input: {exc}", file=sys.stderr)
        return 2
    gate = evaluate_safety_gate(audit, report, release)
    try:
        args.out.write_text(
            json.dumps(gate, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        print(f"safety freeze gate: cannot write {args.out}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"out": str(args.out), "freeze_ready": gate["freeze_ready"], "blockers": gate["blockers"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
