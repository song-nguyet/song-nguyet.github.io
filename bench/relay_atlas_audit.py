#!/usr/bin/env python3
"""Verify cached model inputs for the development-only Relay Atlas pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

AUDIT_SCHEMA = "neuralese.relay-atlas-resource-audit.v1"
MINIMUM_ELIGIBLE_FOR_FREEZE = 3
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

DEFAULT_PINS: dict[str, dict[str, Any]] = {
    "smollm2_135m": {
        "id": "HuggingFaceTB/SmolLM2-135M",
        "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        "hidden_dim": 576,
        "num_layers": 30,
        "files": {
            "weights": {
                "path": "smollm2_safetensors_cache/model.safetensors",
                "size": 269060552,
                "sha256": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
            },
            "tokenizer": {
                "path": "smollm2_safetensors_cache/tokenizer.json",
                "size": 2104556,
                "sha256": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
            },
        },
    },
    "qwen25_05b": {
        "id": "Qwen/Qwen2.5-0.5B",
        "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "hidden_dim": 896,
        "num_layers": 24,
        "files": {
            "weights": {
                "path": "qwen25_05b_safetensors_cache/model.safetensors",
                "size": 988097824,
                "sha256": "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
            },
            "tokenizer": {
                "path": "qwen25_05b_safetensors_cache/tokenizer.json",
                "size": 7031645,
                "sha256": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
            },
            "config": {
                "path": "qwen25_05b_safetensors_cache/config.json",
                "size": 681,
                "sha256": "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b",
            },
        },
    },
}

DEFAULT_RESERVED = [
    {
        "id": "EleutherAI/pythia-70m",
        "local_cache": "pythia_70m",
        "reason": "active C50/C51 workstream",
    }
]
DEFAULT_UNAVAILABLE = [
    {
        "id": "openai-community/gpt2",
        "reason": "full_model_weights_not_cached",
        "available_artifact": "embeddings_only",
    }
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_file(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"relative model path escapes tmp root: {value}")
    return resolved


def _inspect_model(root: Path, key: str, model: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, str]]]:
    required = ("id", "revision", "hidden_dim", "num_layers", "files")
    missing_fields = [field for field in required if field not in model]
    if missing_fields:
        raise ValueError(f"model pin {key!r} missing fields: {', '.join(missing_fields)}")
    if not isinstance(model["id"], str) or not model["id"] or not isinstance(model["revision"], str) or not model["revision"]:
        raise ValueError(f"model pin {key!r} must have a non-empty id and revision")
    for field in ("hidden_dim", "num_layers"):
        if isinstance(model[field], bool) or not isinstance(model[field], int) or model[field] <= 0:
            raise ValueError(f"model pin {key!r} has invalid {field}")
    files = model["files"]
    if not isinstance(files, Mapping) or not files:
        raise ValueError(f"model pin {key!r} must declare at least one file")

    record: dict[str, Any] = {
        "id": model["id"],
        "revision": model["revision"],
        "hidden_dim": model["hidden_dim"],
        "num_layers": model["num_layers"],
        "layers": model["num_layers"],
        "files": {},
    }
    errors: list[dict[str, str]] = []
    for logical_name, expected in files.items():
        if not isinstance(expected, Mapping) or not isinstance(expected.get("path"), str):
            raise ValueError(f"model pin {key!r} file {logical_name!r} needs a string path")
        expected_size = expected.get("size")
        expected_sha256 = expected.get("sha256")
        if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0:
            raise ValueError(f"model pin {key!r} file {logical_name!r} has invalid size")
        if not isinstance(expected_sha256, str) or not _SHA256_RE.fullmatch(expected_sha256):
            raise ValueError(f"model pin {key!r} file {logical_name!r} has invalid sha256")

        path = _resolve_file(root, expected["path"])
        file_record = {
            "path": expected["path"],
            "expected_size": expected_size,
            "expected_sha256": expected_sha256,
        }
        if not path.is_file():
            file_record["status"] = "missing"
            errors.append({"file": str(logical_name), "reason": "missing_file"})
        else:
            actual_size = path.stat().st_size
            file_record["actual_size"] = actual_size
            file_record["actual_sha256"] = _sha256_file(path)
            if actual_size != expected_size:
                file_record["status"] = "size_mismatch"
                errors.append({"file": str(logical_name), "reason": "size_mismatch"})
            elif file_record["actual_sha256"] != expected_sha256:
                file_record["status"] = "sha256_mismatch"
                errors.append({"file": str(logical_name), "reason": "sha256_mismatch"})
            else:
                file_record["status"] = "verified"
        record["files"][str(logical_name)] = file_record
    return record, errors


def _available_memory_bytes() -> Optional[int]:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _resources(root: Path) -> dict[str, Optional[int]]:
    try:
        stats = os.statvfs(root)
        free_disk = int(stats.f_bavail * stats.f_frsize)
    except OSError:
        free_disk = None
    return {"free_disk_bytes": free_disk, "available_memory_bytes": _available_memory_bytes()}


def audit_models(
    tmp_root: Path | str,
    *,
    pins: Optional[Mapping[str, Mapping[str, Any]]] = None,
    reserved: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    root = Path(tmp_root).expanduser().resolve()
    selected_pins = DEFAULT_PINS if pins is None else pins
    if not isinstance(selected_pins, Mapping):
        raise ValueError("pins must be a mapping")

    eligible: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = list(DEFAULT_UNAVAILABLE) if pins is None else []
    for key, model in selected_pins.items():
        if not isinstance(model, Mapping):
            raise ValueError(f"model pin {key!r} must be a mapping")
        record, errors = _inspect_model(root, str(key), model)
        if errors:
            unavailable.append({**record, "errors": errors})
        else:
            eligible.append(record)

    reserved_records = list(DEFAULT_RESERVED if reserved is None else reserved)
    if any(not isinstance(item, Mapping) for item in reserved_records):
        raise ValueError("reserved entries must be mappings")
    eligible_count = len(eligible)
    resource_gate_ready = eligible_count >= MINIMUM_ELIGIBLE_FOR_FREEZE
    scope_deviation = "two_family_pilot" if eligible_count == 2 else (
        "insufficient_families" if eligible_count < 2 else None
    )
    return {
        "schema": AUDIT_SCHEMA,
        "eligible": eligible,
        "unavailable": unavailable,
        "reserved": [dict(item) for item in reserved_records],
        "eligible_count": eligible_count,
        "minimum_eligible_for_freeze": MINIMUM_ELIGIBLE_FOR_FREEZE,
        "resource_gate_ready": resource_gate_ready,
        "scope_deviation": scope_deviation,
        "freeze_ready": False,
        "downloads_attempted": False,
        "tmp_root": str(root),
        "resources": _resources(root),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tmp-root",
        type=Path,
        default=Path(os.environ.get("TMPDIR", Path.home() / "tmp")),
        help="local cache root to inspect; no files are downloaded or modified",
    )
    parser.add_argument("--out", type=Path, default=None, help="optional new JSON report path")
    args = parser.parse_args(argv)
    report = audit_models(args.tmp_root)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.out is not None:
        if args.out.exists():
            print(f"error: refusing to overwrite existing report: {args.out}", file=sys.stderr)
            return 2
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(json.dumps({"out": str(args.out), "eligible_count": report["eligible_count"]}))
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
