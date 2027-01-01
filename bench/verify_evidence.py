#!/usr/bin/env python3
"""Offline evidence-integrity gate (internal consistency audit only).

This gate is an INTERNAL audit of committed evidence files. It is not an
external independent reproduction, not an expert review, and not a security
audit. External independent reproductions remain 0.

What it checks, using only the Python standard library and no network/GPU:
  1. Strict finite JSON for evidence JSON files under bench/, assets/ and
     root evidence metadata (rejects NaN, Infinity, -Infinity and overflow).
  2. Artifact hashes recorded in CLAIMS.md against files in the repo. Split
     JSON under bench/splits/ is hashed with canonical JSON SHA-256; other
     artifacts use raw file SHA-256. Shortened prefixes ending in "…" are
     supported. External/non-repo paths are skipped only with an explicit
     warning, never silently.
  3. bench/splits/SHA256SUMS entries against canonical JSON SHA-256 of the
     listed split files.
  4. C24–C31 report structure: seed provenance, internal_self_reported class,
     study id, artifacts (report path, figure hash, optional per-item hash),
     and H1–H4 flags consistent with failed_criteria.

Scope note: CLAIMS.md hash pairs before the C32 section (the frozen Baseline
and the post-freeze C24–C31 audit target) are gating. Newer claims (C32+) are
still checked, but mismatches there are reported as out-of-scope warnings so a
concurrent workstream cannot make this C24–C31 gate silently green or block
it without visibility. Pass --strict-all-claims to gate on every CLAIMS pair.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

# C24–C31 reports and expected study ids (frozen post-freeze audit target).
REQUIRED_REPORTS: dict[str, tuple[str, str]] = {
    "C24": ("bench/causal_relay_audit_report.json", "CAUSAL-RELAY-01"),
    "C25": ("bench/causal_relay_02_report.json", "CAUSAL-RELAY-02"),
    "C26": ("bench/causal_relay_03_report.json", "CAUSAL-RELAY-03"),
    "C27": ("bench/causal_relay_04_report.json", "CAUSAL-RELAY-04"),
    "C28": ("bench/causal_relay_05_report.json", "CAUSAL-RELAY-05"),
    "C29": ("bench/causal_relay_06_report.json", "CAUSAL-RELAY-06"),
    "C30": ("bench/causal_relay_07_report.json", "CAUSAL-RELAY-07"),
    "C31": ("bench/causal_relay_08_report.json", "CAUSAL-RELAY-08"),
}

# Paths in CLAIMS.md that refer to outside repos, release assets, caches or
# model-hub artifacts, not committed files in this hub. Every skip is warned.
EXTERNAL_PREFIXES = (
    "artifacts/",
    "results/",
    "benchmarks/",
    "python/",
    "Qwen/",
)
EXTERNAL_EXACT = {
    "assets/benchmark_metrics.json",
    "model.safetensors",
    "Neuralese_Pocket_Lab_v4.0.0.apk",
    "Neuralese_Pocket_Lab_v4.0.4.apk",
    "Neuralese_Pocket_Lab_v4.0.5.apk",
    "Neuralese_Pocket_Lab_v4.0.6.apk",
    "Neuralese_Pocket_Lab_v4.0.7.apk",
    "Neuralese_Pocket_Lab_v4.0.8.apk",
    "Neuralese_Pocket_Lab_v4.0.9.apk",
    "Neuralese_Pocket_Lab_v4.0.10.apk",
}

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
HASH_TOKEN_RE = re.compile(r"^(?:[0-9a-f]{64}|[0-9a-f]{7,63}…)$")
TOKEN_RE = re.compile(r"`([^`\n]+)`")


def canonical_json_sha256(obj: Any) -> str:
    """SHA-256 of canonical JSON (sorted keys, compact separators, UTF-8)."""
    payload = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def raw_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant {value!r} rejected")


def _assert_finite(value: Any, label: str) -> None:
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError(f"non-finite float {item!r} in {label}")
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)


def parse_strict_json(path: Path) -> Any:
    """Parse JSON rejecting NaN/Infinity/-Infinity and non-finite floats."""
    text = path.read_text(encoding="utf-8")
    obj = json.loads(text, parse_constant=_reject_constant)
    _assert_finite(obj, str(path))
    return obj


def discover_evidence_json(root: Path) -> list[Path]:
    files: set[Path] = set()
    bench = root / "bench"
    if bench.is_dir():
        files.update(p for p in bench.rglob("*.json") if p.is_file())
    assets = root / "assets"
    if assets.is_dir():
        files.update(p for p in assets.rglob("*.json") if p.is_file())
    for name in ("codemeta.json", "zenodo-dois.json", ".zenodo.json"):
        candidate = root / name
        if candidate.is_file():
            files.add(candidate)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def _between_tokens_is_hash_bridge(between: str) -> bool:
    compact = between.strip()
    if len(compact) > 90 or "](" in compact or "http" in compact:
        return False
    if not compact:
        # Plain separator, e.g. "`model.safetensors` `88c14255…`".
        return True
    # e.g. "(`hash`)", " (canonical `hash`)", " · `hash`" or "(`prefix…`)".
    if re.fullmatch(r"[\s()·:;,\-]*(?:canonical[\s()·:;,\-]*)?", compact):
        return True
    # Release asset lines, e.g. "`, **637,776 bytes**, SHA-256 `".
    if "SHA-256" in compact and not any(ch in compact for ch in "\n`[]"):
        return True
    return False


def extract_claims_hash_pairs(text: str) -> list[tuple[int, str, str]]:
    """Return (line, path, hash) pairs from adjacent backticked tokens."""
    tokens = list(TOKEN_RE.finditer(text))
    pairs: list[tuple[int, str, str]] = []
    for idx, token in enumerate(tokens[:-1]):
        path_value = token.group(1)
        if (
            not path_value
            or " " in path_value
            or "\n" in path_value
            or path_value.startswith("sig=")
            or HASH_TOKEN_RE.match(path_value)
        ):
            continue
        if "/" not in path_value and "." not in path_value:
            continue
        next_token = tokens[idx + 1]
        hash_value = next_token.group(1)
        if not HASH_TOKEN_RE.match(hash_value):
            continue
        between = text[token.end() : next_token.start()]
        if not _between_tokens_is_hash_bridge(between):
            continue
        line = text.count("\n", 0, token.start()) + 1
        pairs.append((line, path_value, hash_value))
    return pairs


def _is_external_path(path_str: str) -> bool:
    return path_str.startswith(EXTERNAL_PREFIXES) or path_str in EXTERNAL_EXACT


def _hash_matches(expected: str, actual: str) -> bool:
    if expected.endswith("…"):
        prefix = expected[:-1]
        return bool(re.fullmatch(r"[0-9a-f]{7,63}", prefix)) and actual.startswith(prefix)
    return expected == actual


def _split_uses_canonical_hash(path_str: str) -> bool:
    return path_str.startswith("bench/splits/") and path_str.endswith(".json")


def _format_short(value: str) -> str:
    return value if len(value) <= 20 else value[:12] + "…"


def _strict_scope_line(text: str) -> int | None:
    """Line where `## C32` section begins; pairs before it are gating."""
    match = re.search(r"^##\s+C32\b", text, flags=re.MULTILINE)
    if not match:
        return None
    return text.count("\n", 0, match.start()) + 1


def _get_seed_source(report: dict[str, Any]) -> tuple[str, Any] | tuple[None, None]:
    for container, key in (
        ("protocol", "seeds"),
        ("split", "seeds"),
        ("splits", "seeds"),
        ("design", "seeds"),
    ):
        value = report.get(container)
        if isinstance(value, dict) and key in value:
            return f"{container}.{key}", value[key]
    return None, None


def validate_report_structure(
    root: Path,
    claim: str,
    rel_path: str,
    expected_study_id: str,
    report: dict[str, Any],
    errors: list[str],
) -> None:
    prefix = f"[report:{claim}] {rel_path}"
    if not isinstance(report, dict):
        errors.append(f"{prefix}: top-level JSON is not an object")
        return

    if report.get("evidence_class") != "internal_self_reported":
        errors.append(
            f"{prefix}: evidence_class must be 'internal_self_reported', "
            f"got {report.get('evidence_class')!r}"
        )
    if report.get("study_id") != expected_study_id:
        errors.append(
            f"{prefix}: study_id must be {expected_study_id!r}, "
            f"got {report.get('study_id')!r}"
        )

    seed_path, seeds = _get_seed_source(report)
    if seed_path is None:
        errors.append(f"{prefix}: missing seed provenance (protocol/split/splits/design.seeds)")
    elif (
        not isinstance(seeds, list)
        or len(seeds) < 2
        or any(not isinstance(s, int) or isinstance(s, bool) for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        errors.append(f"{prefix}: invalid seed list at {seed_path}: {seeds!r}")
    else:
        per_seed = report.get("per_seed")
        if isinstance(per_seed, list) and per_seed and all(
            isinstance(row, dict) and "seed" in row for row in per_seed
        ):
            row_seeds = [row.get("seed") for row in per_seed]
            if row_seeds != list(seeds):
                errors.append(
                    f"{prefix}: per_seed seeds {row_seeds!r} do not match {seed_path} {seeds!r}"
                )

    hypotheses = report.get("hypotheses")
    if not isinstance(hypotheses, dict):
        errors.append(f"{prefix}: missing hypotheses object")
    else:
        if set(hypotheses.keys()) != {"H1", "H2", "H3", "H4"}:
            errors.append(
                f"{prefix}: hypotheses keys must be H1–H4, got {sorted(hypotheses.keys())}"
            )
        for name in ("H1", "H2", "H3", "H4"):
            entry = hypotheses.get(name)
            if not isinstance(entry, dict):
                errors.append(f"{prefix}: hypothesis {name} missing or not an object")
                continue
            supported = entry.get("supported")
            failed = entry.get("failed_criteria")
            if not isinstance(supported, bool):
                errors.append(f"{prefix}: hypothesis {name}.supported must be bool")
            if not isinstance(failed, list) or any(not isinstance(x, str) for x in failed):
                errors.append(f"{prefix}: hypothesis {name}.failed_criteria must be list[str]")
            elif isinstance(supported, bool):
                if supported and failed:
                    errors.append(
                        f"{prefix}: hypothesis {name} supported=true but failed_criteria={failed!r}"
                    )
                if not supported and not failed:
                    errors.append(
                        f"{prefix}: hypothesis {name} supported=false but failed_criteria is empty"
                    )

    artifacts = report.get("artifacts")
    if not isinstance(artifacts, dict):
        errors.append(f"{prefix}: missing artifacts object")
        return

    report_path = artifacts.get("report_path")
    if not isinstance(report_path, str) or not report_path:
        errors.append(f"{prefix}: artifacts.report_path missing")
    else:
        normalized = report_path[2:] if report_path.startswith("./") else report_path
        if normalized != rel_path:
            errors.append(
                f"{prefix}: artifacts.report_path {report_path!r} != {rel_path!r}"
            )
        if not (root / normalized).is_file():
            errors.append(f"{prefix}: artifacts.report_path file missing: {normalized}")

    figure_path = artifacts.get("figure_path")
    figure_sha = artifacts.get("figure_sha256")
    if not isinstance(figure_path, str) or not figure_path:
        errors.append(f"{prefix}: artifacts.figure_path missing")
    elif not (root / figure_path).is_file():
        errors.append(f"{prefix}: figure file missing: {figure_path}")
    if not isinstance(figure_sha, str) or not HEX64_RE.match(figure_sha):
        errors.append(f"{prefix}: artifacts.figure_sha256 must be 64 lowercase hex")
    elif isinstance(figure_path, str) and (root / figure_path).is_file():
        actual = raw_sha256(root / figure_path)
        if actual != figure_sha:
            errors.append(
                f"{prefix}: figure hash mismatch for {figure_path} "
                f"(report {figure_sha}, actual {actual})"
            )

    per_item_path = artifacts.get("per_item_path")
    per_item_sha = artifacts.get("per_item_sha256")
    if per_item_path is not None or per_item_sha is not None:
        if not isinstance(per_item_path, str) or not per_item_path:
            errors.append(f"{prefix}: artifacts.per_item_path missing")
        elif not (root / per_item_path).is_file():
            errors.append(f"{prefix}: per-item file missing: {per_item_path}")
        if not isinstance(per_item_sha, str) or not HEX64_RE.match(per_item_sha):
            errors.append(f"{prefix}: artifacts.per_item_sha256 must be 64 lowercase hex")
        elif isinstance(per_item_path, str) and (root / per_item_path).is_file():
            actual = raw_sha256(root / per_item_path)
            if actual != per_item_sha:
                errors.append(
                    f"{prefix}: per-item hash mismatch for {per_item_path} "
                    f"(report {per_item_sha}, actual {actual})"
                )


def validate_sha256sums(
    root: Path,
    parsed_json: dict[str, Any],
    errors: list[str],
    warnings: list[str],
) -> int:
    splits_dir = root / "bench" / "splits"
    sums_path = splits_dir / "SHA256SUMS"
    if not sums_path.is_file():
        errors.append(f"[sha256sums] missing file: bench/splits/SHA256SUMS")
        return 0

    listed: set[str] = set()
    checked = 0
    for lineno, raw_line in enumerate(
        sums_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            errors.append(f"[sha256sums] line {lineno}: malformed entry: {raw_line!r}")
            continue
        expected, name = parts
        if not HEX64_RE.match(expected):
            errors.append(f"[sha256sums] line {lineno}: invalid SHA-256 {expected!r}")
            continue
        if "/" in name or "\\" in name or name in {".", ".."} or not name.endswith(".json"):
            errors.append(f"[sha256sums] line {lineno}: invalid split filename {name!r}")
            continue
        listed.add(name)
        split_path = splits_dir / name
        rel = split_path.relative_to(root).as_posix()
        if not split_path.is_file():
            errors.append(f"[sha256sums] line {lineno}: split file missing: {rel}")
            continue
        obj = parsed_json.get(rel)
        if obj is None:
            # Parsing failures are already reported by the strict JSON phase.
            try:
                obj = parse_strict_json(split_path)
            except Exception as exc:  # pragma: no cover - defensive
                errors.append(f"[sha256sums] line {lineno}: cannot parse {rel}: {exc}")
                continue
        actual = canonical_json_sha256(obj)
        if actual != expected:
            errors.append(
                f"[sha256sums] line {lineno}: canonical mismatch for {name}: "
                f"SHA256SUMS={expected}, actual={actual}"
            )
        checked += 1

    if splits_dir.is_dir():
        for split_file in sorted(splits_dir.glob("*.json")):
            if split_file.name not in listed:
                warnings.append(
                    f"[sha256sums:unlisted] {split_file.name} has no SHA256SUMS line "
                    "(not required by gate; canonical hash still checked if listed in CLAIMS.md)"
                )
    return checked


def run_gate(root: Path, strict_all_claims: bool = False) -> tuple[list[str], list[str], dict[str, int]]:
    root = root.resolve()
    errors: list[str] = []
    warnings: list[str] = []
    stats = {
        "json_files": 0,
        "claims_pairs": 0,
        "claims_strict": 0,
        "claims_external_skipped": 0,
        "claims_out_of_scope": 0,
        "sha256sums_checked": 0,
        "reports_checked": 0,
    }

    # 1. Strict finite JSON over all evidence JSON files.
    json_files = discover_evidence_json(root)
    if not (root / "bench").is_dir():
        errors.append("[strict-json] missing bench/ directory")
    parsed_json: dict[str, Any] = {}
    for path in json_files:
        rel = path.relative_to(root).as_posix()
        stats["json_files"] += 1
        try:
            parsed_json[rel] = parse_strict_json(path)
        except Exception as exc:
            errors.append(f"[strict-json] {rel}: {exc}")

    # 2. CLAIMS.md artifact hashes.
    claims_path = root / "CLAIMS.md"
    if not claims_path.is_file():
        errors.append("[claims] missing CLAIMS.md")
        claims_text = ""
    else:
        claims_text = claims_path.read_text(encoding="utf-8")

    scope_line = _strict_scope_line(claims_text)
    pairs = extract_claims_hash_pairs(claims_text)
    stats["claims_pairs"] = len(pairs)
    for lineno, path_str, expected in pairs:
        in_scope = (
            strict_all_claims
            or scope_line is None
            or lineno < scope_line
        )
        label = "[claims]" if in_scope else "[claims:out-of-scope]"
        if in_scope:
            stats["claims_strict"] += 1
        else:
            stats["claims_out_of_scope"] += 1

        target = root / path_str
        if not target.is_file():
            if _is_external_path(path_str):
                stats["claims_external_skipped"] += 1
                warnings.append(
                    f"[external-skip] CLAIMS.md:{lineno}: {path_str} ({_format_short(expected)}) "
                    "is external/non-repo; not present in hub, skipped"
                )
                continue
            message = (
                f"{label} CLAIMS.md:{lineno}: missing repo artifact {path_str} "
                f"({_format_short(expected)})"
            )
            (errors if in_scope else warnings).append(message)
            continue

        try:
            if _split_uses_canonical_hash(path_str):
                rel = target.relative_to(root).as_posix()
                obj = parsed_json.get(rel)
                if obj is None:
                    obj = parse_strict_json(target)
                actual = canonical_json_sha256(obj)
                hash_kind = "canonical-json"
            else:
                actual = raw_sha256(target)
                hash_kind = "raw"
        except Exception as exc:
            message = f"{label} CLAIMS.md:{lineno}: cannot hash {path_str}: {exc}"
            (errors if in_scope else warnings).append(message)
            continue

        if not _hash_matches(expected, actual):
            message = (
                f"{label} CLAIMS.md:{lineno}: hash mismatch for {path_str} "
                f"({hash_kind}; CLAIMS={expected}, actual={actual})"
            )
            (errors if in_scope else warnings).append(message)

    # 3. bench/splits/SHA256SUMS -> canonical JSON SHA-256.
    stats["sha256sums_checked"] = validate_sha256sums(root, parsed_json, errors, warnings)

    # 4. C24–C31 report structure, seeds, artifacts and hypothesis flags.
    for claim, (rel_path, study_id) in REQUIRED_REPORTS.items():
        stats["reports_checked"] += 1
        report_path = root / rel_path
        if not report_path.is_file():
            errors.append(f"[report:{claim}] missing required report: {rel_path}")
            continue
        report = parsed_json.get(rel_path)
        if report is None:
            try:
                report = parse_strict_json(report_path)
            except Exception:
                # Strict JSON parsing error already reported above.
                continue
        validate_report_structure(root, claim, rel_path, study_id, report, errors)

    return errors, warnings, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Offline evidence-integrity gate. Internal consistency audit only; "
            "external independent reproductions remain 0."
        )
    )
    parser.add_argument("--root", default=".", help="repository root (default: .)")
    parser.add_argument(
        "--strict-all-claims",
        action="store_true",
        help="treat out-of-scope (C32+) CLAIMS.md mismatches as errors too",
    )
    args = parser.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        print(f"ERROR: --root is not a directory: {root}", file=sys.stderr)
        return 1

    print("EVIDENCE INTEGRITY GATE — INTERNAL CONSISTENCY AUDIT ONLY")
    print("NOT an external independent reproduction. External independent reproductions: 0.")
    print(f"root: {root.resolve()}")

    errors, warnings, stats = run_gate(root, strict_all_claims=args.strict_all_claims)

    print(
        "checked: "
        f"{stats['json_files']} JSON files (strict finite), "
        f"{stats['claims_strict']} gating CLAIMS pairs "
        f"({stats['claims_pairs']} total, {stats['claims_out_of_scope']} out-of-scope, "
        f"{stats['claims_external_skipped']} external skips), "
        f"{stats['sha256sums_checked']} SHA256SUMS splits, "
        f"{stats['reports_checked']} C24–C31 reports"
    )
    for warning in warnings:
        print(f"WARN {warning}")
    for error in errors:
        print(f"ERROR {error}")

    if errors:
        print(f"RESULT: FAIL ({len(errors)} errors, {len(warnings)} warnings)")
        print("Internal audit failed. External independent reproductions remain 0.")
        return 1
    print(
        f"RESULT: PASS (0 errors, {len(warnings)} warnings) — internal consistency only; "
        "external independent reproductions remain 0; Phase 0 not complete."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
