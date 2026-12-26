#!/usr/bin/env python3
"""Validate the Neuralese Big-Bet result envelope (stdlib only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "neuralese-big-bet-result-v1"
HEX40_OR_SHORT = re.compile(r"^[0-9a-f]{7,40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
VALID_STATUS = {"pilot", "confirmatory", "exploratory", "formal_model", "negative", "failed"}
VALID_EVIDENCE = {"internal_self_reported", "external_reproduced", "formal_result", "demo"}


def canonical_json_sha256(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_result(result: Any, split_dir: Path | None = None) -> list[str]:
    errors: list[str] = []
    if not isinstance(result, dict):
        return ["result must be a JSON object"]
    required = [
        "schema_version", "study_id", "status", "evidence_class", "source_commit",
        "split", "model_manifest", "seeds", "metrics", "uncertainties",
        "deviations", "artifacts", "limits",
    ]
    for key in required:
        if key not in result:
            errors.append(f"missing required field: {key}")
    if result.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}")
    if not isinstance(result.get("study_id"), str) or not result.get("study_id"):
        errors.append("study_id must be a non-empty string")
    if result.get("status") not in VALID_STATUS:
        errors.append(f"status must be one of {sorted(VALID_STATUS)}")
    if result.get("evidence_class") not in VALID_EVIDENCE:
        errors.append(f"evidence_class must be one of {sorted(VALID_EVIDENCE)}")
    commit = result.get("source_commit")
    if not isinstance(commit, str) or not HEX40_OR_SHORT.match(commit):
        errors.append("source_commit must be a 7-40 character lowercase hex commit hash")
    split = result.get("split")
    if not isinstance(split, dict):
        errors.append("split must be an object with split_id and split_sha256")
    else:
        if not isinstance(split.get("split_id"), str) or not split.get("split_id"):
            errors.append("split.split_id must be a non-empty string")
        digest = split.get("split_sha256")
        if not isinstance(digest, str) or not HEX64.match(digest):
            errors.append("split.split_sha256 must be a 64-character lowercase hex digest")
        elif split_dir is not None:
            split_id = split.get("split_id")
            match = None
            for candidate in sorted(split_dir.glob("*.json")):
                try:
                    payload = json.loads(candidate.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if isinstance(payload, dict) and payload.get("split_id") == split_id:
                    match = candidate
                    break
            if match is None:
                errors.append(f"split_id {split_id!r} not found in {split_dir}")
            else:
                actual = canonical_json_sha256(json.loads(match.read_text(encoding="utf-8")))
                if actual != digest:
                    errors.append(f"split hash mismatch for {match.name}: {digest} != {actual}")
    manifest = result.get("model_manifest")
    if not manifest or not isinstance(manifest, (dict, list)):
        errors.append("model_manifest must be a non-empty object or list")
    if not isinstance(result.get("seeds"), list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in result.get("seeds", [])):
        errors.append("seeds must be a list of integers")
    metrics = result.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        errors.append("metrics must be a non-empty object")
    if not isinstance(result.get("uncertainties"), dict):
        errors.append("uncertainties must be an object")
    if not isinstance(result.get("deviations"), list):
        errors.append("deviations must be a list")
    artifacts = result.get("artifacts")
    if not isinstance(artifacts, (list, dict)) or not artifacts:
        errors.append("artifacts must be a non-empty list or object")
    limits = result.get("limits")
    if not limits or not isinstance(limits, (str, list)):
        errors.append("limits must be a non-empty string or list")
    elif isinstance(limits, str) and not limits.strip():
        errors.append("limits must not be blank")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--split-dir", type=Path)
    args = parser.parse_args()
    failed = 0
    for path in args.results:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"FAIL {path}: invalid JSON: {exc}")
            failed += 1
            continue
        errors = validate_result(payload, split_dir=args.split_dir)
        if errors:
            failed += 1
            print(f"FAIL {path}")
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"PASS {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
