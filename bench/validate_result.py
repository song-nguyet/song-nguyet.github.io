#!/usr/bin/env python3
"""Validate NeuraleseBench v2 result JSON files against the schema and frozen splits.

Usage:
    python3 bench/validate_result.py bench/results/*.json

Checks:
  1. The result validates against bench/result.schema.json (requires `jsonschema`).
  2. `task.split_id` names a frozen split in bench/splits/.
  3. `task.split_sha256` matches the canonical (sorted-key, no-whitespace) hash of that file.

It does not rerun a submission and does not verify artifact paths outside this repo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent


def canonical_sha256(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def find_split(split_id: str) -> Path | None:
    for candidate in sorted((BENCH / "splits").glob("*.json")):
        if json.loads(candidate.read_text(encoding="utf-8")).get("split_id") == split_id:
            return candidate
    return None


def _validate_big_bet(path: Path) -> list[str]:
    """Validate a Big-Bet result envelope with the Big-Bet result validator."""
    try:
        from .big_bets.validate_result import validate_result as _validate_big_bet_payload
    except ImportError:  # executed as a script: python bench/validate_result.py
        from big_bets.validate_result import validate_result as _validate_big_bet_payload

    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(_validate_big_bet_payload(payload))


def validate(path: Path, schema: dict) -> list[str]:
    try:
        import jsonschema
    except ImportError:
        return ["jsonschema is not installed: python3 -m pip install jsonschema"]

    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("schema_version") == "neuralese-big-bet-result-v1":
        return _validate_big_bet(path)
    errors: list[str] = []
    try:
        jsonschema.validate(result, schema)
    except jsonschema.ValidationError as exc:
        errors.append(f"schema: {exc.message} at {list(exc.absolute_path)}")

    task = result.get("task", {})
    split = find_split(task.get("split_id", ""))
    if split is None:
        errors.append(f"unknown split_id: {task.get('split_id')!r}")
        return errors
    actual = canonical_sha256(split)
    if task.get("split_sha256") != actual:
        errors.append(
            f"split hash mismatch for {split.name}: result says {task.get('split_sha256')}, file hashes to {actual}"
        )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    args = parser.parse_args()

    schema = json.loads((BENCH / "result.schema.json").read_text(encoding="utf-8"))
    failed = 0
    for path in args.results:
        errors = validate(path, schema)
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
