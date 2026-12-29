#!/usr/bin/env python3
"""Evaluate the metadata-only Relay Atlas freeze gate."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, TextIO

GATE_SCHEMA = "neuralese.relay-atlas-freeze-gate.v1"
MINIMUM_ELIGIBLE_FOR_FREEZE = 3
REQUIRED_RELEASE_KEYS = (
    "owner_approval",
    "prereg_sha256",
    "hidden_split_sha256",
    "custodian",
    "reveal_rule",
    "external_reviewer_contact",
)
_HEX64 = re.compile(r"[0-9a-f]{64}")


def _strict_int(value: Any) -> bool:
    return type(value) is int


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _non_empty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def evaluate_freeze_gate(
    audit: Mapping[str, Any],
    report: Mapping[str, Any],
    release: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate release readiness from JSON metadata only.

    No paths from the inputs are opened, resolved, or probed. Output contains
    only the known release metadata keys so extra input fields never leak into
    the gate artifact.
    """
    blockers: list[str] = []

    eligible_count = audit.get("eligible_count")
    if not _strict_int(eligible_count):
        eligible_count = None
    if eligible_count is None or eligible_count < MINIMUM_ELIGIBLE_FOR_FREEZE:
        blockers.append("fewer_than_three_eligible_families")

    if report.get("confirmatory_claim") is not False:
        blockers.append("confirmatory_claim_must_be_false")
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

    copied_release = {
        key: release_map.get(key) for key in REQUIRED_RELEASE_KEYS
    }
    return {
        "schema": GATE_SCHEMA,
        "freeze_ready": not blockers,
        "blockers": blockers,
        "eligible_count": eligible_count,
        "minimum_eligible_for_freeze": MINIMUM_ELIGIBLE_FOR_FREEZE,
        "release": copied_release,
        "metadata_only": True,
        "note": (
            "Metadata-only gate. Passing does not preregister, freeze a hidden "
            "split, or authorize confirmatory evaluation."
        ),
    }


def _load_mapping(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _valid_audit(audit: Mapping[str, Any]) -> bool:
    count = audit.get("eligible_count")
    if not _strict_int(count) or count < 0:
        return False
    eligible = audit.get("eligible")
    if eligible is not None and not isinstance(eligible, list):
        return False
    return True


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    stderr: Optional[TextIO] = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    error_stream = stderr if stderr is not None else sys.stderr

    try:
        audit = _load_mapping(args.audit)
        report = _load_mapping(args.report)
        release = _load_mapping(args.release) if args.release is not None else None
        if not _valid_audit(audit):
            raise ValueError(f"{args.audit} has an invalid eligible_count")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"relay atlas freeze gate: invalid input: {exc}", file=error_stream)
        return 2

    gate = evaluate_freeze_gate(audit, report, release)
    try:
        args.out.write_text(
            json.dumps(gate, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        print(f"relay atlas freeze gate: cannot write output: {exc}", file=error_stream)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
