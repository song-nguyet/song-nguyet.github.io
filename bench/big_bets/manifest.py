#!/usr/bin/env python3
"""Build a canonical manifest for a frozen Neuralese Big-Bet split JSON."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_json_sha256(payload: Any) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _item_count(payload: Any) -> int | None:
    if isinstance(payload, list):
        return len(payload)
    if isinstance(payload, dict):
        for key in ("items", "tasks", "examples", "pairs"):
            value = payload.get(key)
            if isinstance(value, list):
                return len(value)
        if all(isinstance(value, list) for value in payload.values() if isinstance(value, (list, dict))):
            total = sum(len(v) for v in payload.values() if isinstance(v, list))
            if total:
                return total
    return None


def build_manifest(split_path: Path) -> dict[str, Any]:
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    manifest: dict[str, Any] = {
        "schema": "neuralese-split-manifest-v1",
        "split_file": split_path.name,
        "split_sha256": canonical_json_sha256(payload),
        "file_sha256": file_sha256(split_path),
        "item_count": _item_count(payload),
    }
    if isinstance(payload, dict):
        for key in ("split_id", "family", "version", "seed", "description"):
            if key in payload and isinstance(payload[key], (str, int, float, bool)):
                manifest[key] = payload[key]
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    manifest = build_manifest(args.split)
    text = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
