#!/usr/bin/env python3
"""Metadata-only freeze-gate check for DRAFT-RELAY-ATLAS.

The gate evaluates audit/report/release *metadata* only: it never opens a
split file and never creates a manifest. A missing pilot report (detached
run still pending) blocks with ``pilot_report_pending_detached_run``.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

GATE_SCHEMA = "neuralese.relay-atlas-freeze-gate.v1"
STUDY_ID = "DRAFT-RELAY-ATLAS"
MINIMUM_ELIGIBLE_FOR_FREEZE = 3
REPORT_PENDING_BLOCKER = "pilot_report_pending_detached_run"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_RELEASE_TEXT_FIELDS = ("custodian", "reveal_rule", "external_reviewer_contact")


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _eligible_count(audit: Mapping[str, Any]) -> int:
    if "eligible_count" in audit:
        count = audit["eligible_count"]
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError("audit eligible_count must be an integer")
        return count
    eligible = audit.get("eligible")
    if not isinstance(eligible, list):
        raise ValueError("audit must carry an integer eligible_count or an eligible list")
    return len(eligible)


def _eligible_ids(audit: Mapping[str, Any]) -> list[str]:
    eligible = audit.get("eligible")
    if not isinstance(eligible, list):
        return []
    return [str(entry["id"]) for entry in eligible if isinstance(entry, Mapping) and "id" in entry]


def evaluate_freeze_gate(
    audit: Mapping[str, Any],
    report: Optional[Mapping[str, Any]],
    release: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate freeze readiness from audit/report/release metadata only."""
    audit_map = _require_mapping(audit, "audit")
    if report is not None:
        _require_mapping(report, "report")
    release_map: Mapping[str, Any] = {} if release is None else _require_mapping(release, "release")

    blockers: list[str] = []

    eligible_count = _eligible_count(audit_map)
    if eligible_count < MINIMUM_ELIGIBLE_FOR_FREEZE:
        blockers.append("fewer_than_three_eligible_families")

    if report is None:
        blockers.append(REPORT_PENDING_BLOCKER)
    else:
        if report.get("confirmatory_claim") is not False:
            blockers.append("confirmatory_claim_present")
        if report.get("status") != "pilot":
            blockers.append("report_status_not_pilot")
        if report.get("evidence_class") != "internal_self_reported":
            blockers.append("evidence_class_not_internal_self_reported")
        if report.get("development_only") is not True:
            blockers.append("development_only_not_true")

    if release_map.get("owner_approval") is not True:
        blockers.append("owner_approval_missing")

    prereg_sha = release_map.get("prereg_sha256")
    if prereg_sha is None:
        blockers.append("prereg_sha256_missing")
    elif not isinstance(prereg_sha, str) or not _HEX64_RE.fullmatch(prereg_sha):
        blockers.append("prereg_sha256_invalid")

    hidden_split_sha = release_map.get("hidden_split_sha256")
    if not isinstance(hidden_split_sha, str) or not _HEX64_RE.fullmatch(hidden_split_sha):
        blockers.append("hidden_split_not_frozen")

    for field in _RELEASE_TEXT_FIELDS:
        value = release_map.get(field)
        if not isinstance(value, str) or not value.strip():
            blockers.append(f"{field}_missing")

    return {
        "schema": GATE_SCHEMA,
        "study_id": STUDY_ID,
        "freeze_ready": not blockers,
        "blockers": blockers,
        "audit": {
            "eligible_count": eligible_count,
            "minimum_eligible_for_freeze": MINIMUM_ELIGIBLE_FOR_FREEZE,
            "eligible_ids": _eligible_ids(audit_map),
            "scope_deviation": audit_map.get("scope_deviation"),
            "resource_gate_ready": audit_map.get("resource_gate_ready"),
        },
        "report": None if report is None else {
            "status": report.get("status"),
            "evidence_class": report.get("evidence_class"),
            "development_only": report.get("development_only"),
            "confirmatory_claim": report.get("confirmatory_claim"),
            "source_commit": report.get("source_commit"),
            "split_id": (report.get("split") or {}).get("split_id")
            if isinstance(report.get("split"), Mapping) else None,
        },
        "release": {
            "owner_approval": release_map.get("owner_approval") is True,
            "prereg_sha256": release_map.get("prereg_sha256"),
            "hidden_split_sha256": release_map.get("hidden_split_sha256"),
            "custodian": release_map.get("custodian"),
            "reveal_rule": release_map.get("reveal_rule"),
            "external_reviewer_contact": release_map.get("external_reviewer_contact"),
        },
        "metadata_only": True,
    }


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read {label} JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} JSON must be an object: {path}")
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True, help="resource audit JSON")
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="pilot report JSON; omit while the detached pilot run is still pending",
    )
    parser.add_argument(
        "--release",
        type=Path,
        default=None,
        help="optional release-metadata JSON (owner approval, hashes, custodian, reveal rule, reviewer)",
    )
    parser.add_argument("--out", type=Path, default=None, help="gate report path (overwritten; derived artifact)")
    args = parser.parse_args(argv)

    try:
        audit = _load_json_object(args.audit, "audit")
        report = _load_json_object(args.report, "report") if args.report is not None else None
        release = _load_json_object(args.release, "release") if args.release is not None else None
        gate = evaluate_freeze_gate(audit, report, release)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    text = json.dumps(gate, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(json.dumps({
            "out": str(args.out),
            "freeze_ready": gate["freeze_ready"],
            "blockers": gate["blockers"],
        }))
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
