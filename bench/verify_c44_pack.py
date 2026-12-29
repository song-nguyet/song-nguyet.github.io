#!/usr/bin/env python3
"""Offline validator for the frozen C44 clean-room pack.

Checks a ``neuralese.c44-cleanroom-manifest.v1`` manifest against a hub
checkout (pinned file hashes/sizes, canonical split SHAs vs
``bench/splits/SHA256SUMS``, HF revisions vs
``repro/baseline_v5_metrics.json``, and the ordered Task 1 producer
chain) and, when a report is supplied, compares its H1-H4 aggregates
against the manifest's frozen expectations/tolerances.

This is an offline, reference comparison only.  The verdict dict always
carries ``evidence_class="internal_self_reported"``; a pass here never
upgrades C44 to external evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCHEMA = "neuralese.c44-cleanroom-manifest.v1"
CLAIM = "C44"
STUDY_ID = "CAUSAL-RELAY-21"
REPORT_SCHEMA = "causal-relay-audit/21.0"
EVIDENCE_CLASS = "internal_self_reported"

EXPECTED_PRODUCER_IDS = [
    "prestage_qwen25_05b",
    "prestage_smollm2_135m",
    "bootstrap_bridge_cache",
    "extract_qwen_neutral_l24",
    "extract_qwen_recv_bounds",
    "extract_relay15_neutral_maps",
    "extract_relay21_sq_l12_maps",
    "runner_check_grads",
    "runner_causal_relay21",
]

SPLIT_FILES = [
    "relay_contextual_audit_v2.json",
    "relay_oot_paraphrase_v1.json",
    "relay_neutral_align_v1.json",
]
_SPLIT_ALIASES = {
    "v2": "relay_contextual_audit_v2.json",
    "relay_contextual_audit_v2": "relay_contextual_audit_v2.json",
    "contextual_audit_v2": "relay_contextual_audit_v2.json",
    "oot": "relay_oot_paraphrase_v1.json",
    "relay_oot_paraphrase_v1": "relay_oot_paraphrase_v1.json",
    "oot_paraphrase_v1": "relay_oot_paraphrase_v1.json",
    "neutral": "relay_neutral_align_v1.json",
    "relay_neutral_align_v1": "relay_neutral_align_v1.json",
    "neutral_align_v1": "relay_neutral_align_v1.json",
}

EXPECTED_HF_MODELS = ["Qwen/Qwen2.5-0.5B", "HuggingFaceTB/SmolLM2-135M"]
HYPOTHESES = ["H1", "H2", "H3", "H4"]
_DEFAULT_AGGREGATE_KEYS = {
    "H1": "H1_ctx_anc_S18_Q12_minus_Q20_dsym",
    "H2": "H2_neg_pol_S18_Q12_minus_Q20_dsym",
    "H3": "H3_v2_S12_orth_Q12_dsym",
    "H4": "H4_v2_S18_Q12_minus_nosnd_logp",
}
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, int) or math.isfinite(value)


def _normalize_split_key(key: str) -> str:
    stem = key[:-5] if key.endswith(".json") else key
    if stem in _SPLIT_ALIASES:
        return _SPLIT_ALIASES[stem]
    candidate = f"{stem}.json"
    return candidate if candidate in SPLIT_FILES else key


def verify_pack(
    manifest: Mapping,
    *,
    hub_root: Path,
    report_path: Optional[Path] = None,
) -> dict:
    """Validate ``manifest`` against ``hub_root`` (and optionally a report).

    Returns ``{"errors": [...], "warnings": [...], "verdict": "pass"|"fail",
    "evidence_class": "internal_self_reported"}``.  Warnings never turn a
    fail into a pass, and the evidence class is never external.
    """
    errors: list[str] = []
    warnings: list[str] = []
    hub_root = Path(hub_root)

    def error(message: str) -> None:
        errors.append(message)

    if not isinstance(manifest, Mapping):
        return {
            "errors": ["manifest: expected a mapping"],
            "warnings": warnings,
            "verdict": "fail",
            "evidence_class": EVIDENCE_CLASS,
        }

    # --- schema / identity -------------------------------------------------
    if manifest.get("schema") != SCHEMA:
        error(f"schema: expected {SCHEMA!r}, got {manifest.get('schema')!r}")
    if manifest.get("claim") != CLAIM:
        error(f"claim: expected {CLAIM!r}, got {manifest.get('claim')!r}")
    if manifest.get("study_id") != STUDY_ID:
        error(
            f"study_id: expected {STUDY_ID!r}, got {manifest.get('study_id')!r}"
        )
    run_signature = manifest.get("run_signature")
    if not isinstance(run_signature, str) or not run_signature:
        error("run_signature: expected a non-empty string")
    for field in ("hub_ref", "jko_ref"):
        value = manifest.get(field)
        if not isinstance(value, str) or not _HEX40.match(value):
            error(f"{field}: expected a full 40-hex commit, got {value!r}")

    # --- files[] ------------------------------------------------------------
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        error("files: expected a non-empty list")
        files = []
    seen_paths: set[str] = set()
    for entry in files:
        if not isinstance(entry, Mapping):
            error(f"files[]: expected a mapping, got {entry!r}")
            continue
        rel_path = entry.get("path")
        if not isinstance(rel_path, str) or not rel_path:
            error(f"files[]: entry without a path: {entry!r}")
            continue
        label = f"files[{rel_path}]"
        if rel_path in seen_paths:
            error(f"{label}: duplicate entry")
            continue
        seen_paths.add(rel_path)
        path_obj = Path(rel_path)
        if path_obj.is_absolute() or ".." in path_obj.parts:
            error(f"{label}: path must be relative and stay inside hub_root")
            continue
        expected_sha = entry.get("sha256")
        expected_size = entry.get("size")
        if not isinstance(expected_sha, str) or not _HEX64.match(expected_sha):
            error(f"{label}: sha256 must be 64 hex chars, got {expected_sha!r}")
        if not isinstance(expected_size, int) or isinstance(expected_size, bool) \
                or expected_size < 0:
            error(f"{label}: size must be a non-negative int, got {expected_size!r}")
        actual_path = hub_root / path_obj
        if not actual_path.is_file():
            error(f"{label}: missing file {actual_path}")
            continue
        if isinstance(expected_size, int) and not isinstance(expected_size, bool):
            actual_size = actual_path.stat().st_size
            if actual_size != expected_size:
                error(
                    f"{label}: size mismatch {actual_size} != {expected_size}"
                )
        if isinstance(expected_sha, str) and _HEX64.match(expected_sha):
            actual_sha = _file_sha256(actual_path)
            if actual_sha != expected_sha:
                error(
                    f"{label} ({rel_path}): sha256 mismatch "
                    f"{actual_sha} != {expected_sha}"
                )

    # --- splits{} ------------------------------------------------------------
    splits_manifest = manifest.get("splits")
    normalized_splits: dict[str, Any] = {}
    if not isinstance(splits_manifest, Mapping) or not splits_manifest:
        error("splits: expected a non-empty mapping")
        splits_manifest = {}
    for key, value in splits_manifest.items():
        normalized = _normalize_split_key(str(key))
        if normalized in normalized_splits:
            error(f"splits.{key}: duplicate split after normalization")
        normalized_splits[normalized] = value
    for filename in SPLIT_FILES:
        if filename not in normalized_splits:
            error(f"splits.{filename}: missing canonical SHA in manifest")
    for key in normalized_splits:
        if key not in SPLIT_FILES:
            error(f"splits.{key}: unexpected split key")

    sums: dict[str, str] = {}
    sums_path = hub_root / "bench" / "splits" / "SHA256SUMS"
    if not sums_path.is_file():
        error(f"splits.SHA256SUMS: missing file {sums_path}")
    else:
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                sums[parts[1].lstrip("*")] = parts[0]

    for filename in SPLIT_FILES:
        manifest_sha = normalized_splits.get(filename)
        if filename not in sums:
            error(f"splits.{filename}: missing from bench/splits/SHA256SUMS")
        elif manifest_sha is not None and sums[filename] != manifest_sha:
            error(
                f"splits.{filename}: SHA256SUMS mismatch "
                f"{sums[filename]} != manifest {manifest_sha}"
            )
        split_path = hub_root / "bench" / "splits" / filename
        if not split_path.is_file():
            error(f"splits.{filename}: missing split file {split_path}")
            continue
        try:
            split_obj = json.loads(split_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            error(f"splits.{filename}: cannot parse split JSON: {exc}")
            continue
        canonical_sha = _canonical_json_sha256(split_obj)
        if manifest_sha is not None and canonical_sha != manifest_sha:
            error(
                f"splits.{filename}: canonical SHA mismatch "
                f"{canonical_sha} != manifest {manifest_sha}"
            )
        if filename in sums and canonical_sha != sums[filename]:
            error(
                f"splits.{filename}: canonical SHA {canonical_sha} != "
                f"SHA256SUMS {sums[filename]}"
            )

    # --- hf{} revisions vs baseline -----------------------------------------
    hf_manifest = manifest.get("hf")
    if not isinstance(hf_manifest, Mapping) or not hf_manifest:
        error("hf: expected a non-empty mapping")
        hf_manifest = {}
    for model in EXPECTED_HF_MODELS:
        if model not in hf_manifest:
            error(f"hf.{model}: missing model entry in manifest")
    baseline_path = hub_root / "repro" / "baseline_v5_metrics.json"
    baseline_revisions: Mapping = {}
    if not baseline_path.is_file():
        error(f"hf: missing baseline file {baseline_path}")
    else:
        try:
            baseline_obj = json.loads(baseline_path.read_text(encoding="utf-8"))
            baseline_revisions = baseline_obj.get("hf_revisions") or {}
            if not isinstance(baseline_revisions, Mapping):
                error("hf: repro/baseline_v5_metrics.json hf_revisions is not a mapping")
                baseline_revisions = {}
        except (OSError, ValueError) as exc:
            error(f"hf: cannot parse {baseline_path}: {exc}")
    for model, entry in hf_manifest.items():
        if not isinstance(entry, Mapping):
            error(f"hf.{model}: expected a mapping")
            continue
        revision = entry.get("revision")
        files_map = entry.get("files")
        if model in EXPECTED_HF_MODELS or revision is not None:
            if not isinstance(revision, str) or not revision:
                error(
                    f"hf.{model}.revision: expected a non-empty revision "
                    f"string, got {revision!r}"
                )
            else:
                baseline_entry = baseline_revisions.get(model)
                if not isinstance(baseline_entry, Mapping):
                    error(f"hf.{model}.revision: model not in baseline hf_revisions")
                elif baseline_entry.get("revision") != revision:
                    error(
                        f"hf.{model}.revision: manifest {revision!r} != "
                        f"baseline {baseline_entry.get('revision')!r}"
                    )
            if not isinstance(files_map, Mapping) or not files_map:
                error(f"hf.{model}.files: expected a non-empty mapping")
                files_map = {}
            for logical, file_entry in (
                files_map.items() if isinstance(files_map, Mapping) else []
            ):
                label = f"hf.{model}.files.{logical}"
                if not isinstance(file_entry, Mapping):
                    error(f"{label}: expected a mapping")
                    continue
                for field in ("url", "sha256", "size"):
                    if field not in file_entry:
                        error(f"{label}.{field}: missing")
                if "sha256" in file_entry and (
                    not isinstance(file_entry["sha256"], str)
                    or not _HEX64.match(file_entry["sha256"])
                ):
                    error(f"{label}.sha256: expected 64 hex chars")
                if "size" in file_entry and (
                    not isinstance(file_entry["size"], int)
                    or isinstance(file_entry["size"], bool)
                ):
                    error(f"{label}.size: expected an int")
        else:
            # Non-model entries (e.g. produced bridge cache pins): files
            # carry sha256/size but no download url/revision.
            if isinstance(files_map, Mapping):
                for logical, file_entry in files_map.items():
                    if isinstance(file_entry, Mapping) and (
                        "sha256" in file_entry or "size" in file_entry
                    ):
                        for field in ("sha256", "size"):
                            if field not in file_entry:
                                error(
                                    f"hf.{model}.files.{logical}.{field}: missing"
                                )

    # --- producers[] ----------------------------------------------------------
    producers = manifest.get("producers")
    if not isinstance(producers, list) or not producers:
        error("producers: expected a non-empty list")
        producers = []
    producer_ids = [
        entry.get("id") if isinstance(entry, Mapping) else None
        for entry in producers
    ]
    if producer_ids != EXPECTED_PRODUCER_IDS:
        error(
            f"producers: ids {producer_ids!r} != expected Task 1 chain "
            f"{EXPECTED_PRODUCER_IDS!r}"
        )
    for entry in producers:
        if not isinstance(entry, Mapping):
            error(f"producers[]: expected a mapping, got {entry!r}")
            continue
        pid = entry.get("id")
        command = entry.get("command")
        command_ok = (
            (isinstance(command, str) and bool(command))
            or (
                isinstance(command, list)
                and bool(command)
                and all(isinstance(part, str) for part in command)
            )
        )
        if not command_ok:
            error(f"producers.{pid}.command: expected a non-empty command")
        outputs = entry.get("outputs")
        if not isinstance(outputs, list) or not all(
            isinstance(item, str) for item in outputs
        ):
            error(f"producers.{pid}.outputs: expected a list of strings")

    # --- expected / tolerances presence --------------------------------------
    expected = manifest.get("expected")
    if not isinstance(expected, Mapping):
        error("expected: expected a mapping")
        expected = {}
    tolerances = manifest.get("tolerances")
    abs_mean_tol: Mapping = {}
    if not isinstance(tolerances, Mapping):
        error("tolerances: expected a mapping")
    else:
        abs_mean_tol = tolerances.get("abs_mean_tol") or {}
        if not isinstance(abs_mean_tol, Mapping):
            error("tolerances.abs_mean_tol: expected a mapping")
            abs_mean_tol = {}
    for h in HYPOTHESES:
        tol = abs_mean_tol.get(h) if isinstance(abs_mean_tol, Mapping) else None
        if not _is_number(tol) or float(tol) <= 0:
            error(f"tolerances.abs_mean_tol.{h}: expected a positive number")

    # --- reference-only files (never gated) -----------------------------------
    reference_files = expected.get("reference_files") if isinstance(expected, Mapping) else None
    reference_entries: list[tuple[str, Any]] = []
    if isinstance(reference_files, Mapping):
        reference_entries = [(str(k), v) for k, v in reference_files.items()]
    elif isinstance(reference_files, list):
        reference_entries = [
            (str(entry.get("path", i)) if isinstance(entry, Mapping) else str(i), entry)
            for i, entry in enumerate(reference_files)
        ]
    for name, ref in reference_entries:
        if not isinstance(ref, Mapping):
            warnings.append(f"reference_files.{name}: not gated (malformed entry)")
            continue
        ref_path = ref.get("path")
        if not isinstance(ref_path, str) or not ref_path:
            warnings.append(f"reference_files.{name}: not gated (missing path)")
            continue
        actual_path = hub_root / ref_path
        if not actual_path.is_file():
            warnings.append(
                f"reference_files.{name} ({ref_path}): missing (not gated)"
            )
            continue
        if ref.get("size") is not None and actual_path.stat().st_size != ref.get("size"):
            warnings.append(
                f"reference_files.{name} ({ref_path}): size mismatch (not gated)"
            )
        if ref.get("sha256") is not None and _file_sha256(actual_path) != ref.get("sha256"):
            warnings.append(
                f"reference_files.{name} ({ref_path}): sha256 mismatch (not gated)"
            )

    # --- report comparison ------------------------------------------------------
    if report_path is not None:
        report_path = Path(report_path)
        if not report_path.is_file():
            error(f"report: missing report file {report_path}")
        else:
            report_parsed = False
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                report_parsed = True
            except (OSError, ValueError) as exc:
                error(f"report: cannot parse report JSON: {exc}")
                report = None
            if isinstance(report, Mapping):
                if report.get("schema") != REPORT_SCHEMA:
                    error(
                        f"report.schema: expected {REPORT_SCHEMA!r}, "
                        f"got {report.get('schema')!r}"
                    )
                if report.get("study_id") is not None and \
                        report.get("study_id") != manifest.get("study_id"):
                    error(
                        f"report.study_id: {report.get('study_id')!r} != "
                        f"manifest {manifest.get('study_id')!r}"
                    )
                if report.get("run_signature") != run_signature:
                    error(
                        "report.run_signature: "
                        f"{report.get('run_signature')!r} != manifest "
                        f"{run_signature!r}"
                    )
                report_evidence = report.get("evidence_class")
                if report_evidence is not None and report_evidence != EVIDENCE_CLASS:
                    error(
                        f"report.evidence_class: {report_evidence!r} != "
                        f"{EVIDENCE_CLASS!r}"
                    )
                design = report.get("design") or {}
                if not isinstance(design, Mapping):
                    error("report.design: expected a mapping")
                    design = {}
                expected_seeds = expected.get("seeds")
                if design.get("seeds") != expected_seeds:
                    error(
                        f"report.design.seeds: {design.get('seeds')!r} != "
                        f"expected {expected_seeds!r}"
                    )
                expected_thresholds = expected.get("thresholds") or {}
                report_thresholds = design.get("thresholds_nats") or {}
                if isinstance(expected_thresholds, Mapping) and isinstance(
                    report_thresholds, Mapping
                ):
                    for h in HYPOTHESES:
                        exp_val = expected_thresholds.get(h)
                        rep_val = report_thresholds.get(h)
                        if not _is_number(exp_val) or not _is_number(rep_val) \
                                or float(rep_val) != float(exp_val):
                            error(
                                f"report.design.thresholds_nats.{h}: "
                                f"{rep_val!r} != expected {exp_val!r}"
                            )
                else:
                    error("report.design.thresholds_nats: expected a mapping")

                aggregates = report.get("aggregates") or {}
                if not isinstance(aggregates, Mapping):
                    error("report.aggregates: expected a mapping")
                    aggregates = {}
                hypotheses_report = report.get("hypotheses") or {}
                if not isinstance(hypotheses_report, Mapping):
                    error("report.hypotheses: expected a mapping")
                    hypotheses_report = {}
                expected_hypotheses = expected.get("hypotheses") or {}
                if not isinstance(expected_hypotheses, Mapping):
                    error("expected.hypotheses: expected a mapping")
                    expected_hypotheses = {}

                for h in HYPOTHESES:
                    exp_h = expected_hypotheses.get(h)
                    if not isinstance(exp_h, Mapping):
                        error(f"expected.hypotheses.{h}: missing in manifest")
                        continue
                    aggregate_key = (
                        exp_h.get("aggregate_key")
                        or _DEFAULT_AGGREGATE_KEYS[h]
                    )
                    agg = aggregates.get(aggregate_key)
                    if agg is None and aggregate_key != h:
                        agg = aggregates.get(h)
                    if not isinstance(agg, Mapping):
                        error(
                            f"report.aggregates.{aggregate_key} ({h}): missing"
                        )
                        continue
                    ci = agg.get("seed_t_ci95") or {}
                    if not isinstance(ci, Mapping):
                        error(f"report.aggregates.{aggregate_key} ({h}).seed_t_ci95: expected a mapping")
                        ci = {}
                    mean = ci.get("mean")
                    low = ci.get("low")
                    high = ci.get("high")
                    exp_mean = exp_h.get("mean")
                    exp_low = exp_h.get("ci95_low")
                    exp_high = exp_h.get("ci95_high")
                    if not (_is_number(mean) and _is_number(low) and _is_number(high)):
                        error(
                            f"report.aggregates.{aggregate_key} ({h}).seed_t_ci95: "
                            f"mean/low/high must be numbers, got {ci!r}"
                        )
                    elif not (_is_number(exp_mean) and _is_number(exp_low) and _is_number(exp_high)):
                        error(f"expected.hypotheses.{h}: mean/ci95_low/ci95_high must be numbers")
                    else:
                        tol = abs_mean_tol.get(h) if isinstance(abs_mean_tol, Mapping) else None
                        if _is_number(tol) and abs(float(mean) - float(exp_mean)) > float(tol):
                            error(
                                f"report.aggregates.{aggregate_key} ({h}).seed_t_ci95.mean: "
                                f"{mean} outside tolerance {tol} of expected {exp_mean}"
                            )
                        if float(low) > float(high):
                            error(
                                f"report.aggregates.{aggregate_key} ({h}).seed_t_ci95: "
                                f"low {low} > high {high}"
                            )
                        elif not (float(low) <= float(exp_high) and float(exp_low) <= float(high)):
                            error(
                                f"report.aggregates.{aggregate_key} ({h}).seed_t_ci95 CI: "
                                f"[{low}, {high}] does not overlap expected "
                                f"[{exp_low}, {exp_high}]"
                            )
                    exp_positive = (
                        exp_h.get("positive_seeds")
                        if "positive_seeds" in exp_h
                        else exp_h.get("positive_seeds_expected")
                    )
                    if exp_positive is not None:
                        if "positive_seeds" in agg and agg.get("positive_seeds") != exp_positive:
                            error(
                                f"report.aggregates.{aggregate_key} ({h}).positive_seeds: "
                                f"{agg.get('positive_seeds')!r} != expected {exp_positive!r}"
                            )
                        hyp_entry = hypotheses_report.get(h)
                        if isinstance(hyp_entry, Mapping) and "positive_seeds" in hyp_entry \
                                and hyp_entry.get("positive_seeds") != exp_positive:
                            error(
                                f"report.hypotheses.{h}.positive_seeds: "
                                f"{hyp_entry.get('positive_seeds')!r} != expected {exp_positive!r}"
                            )
                        if "positive_seeds" not in agg and not (
                            isinstance(hypotheses_report.get(h), Mapping)
                            and "positive_seeds" in hypotheses_report.get(h, {})
                        ):
                            error(
                                f"report.aggregates.{aggregate_key} ({h}).positive_seeds: missing"
                            )
                    exp_supported = (
                        exp_h.get("supported")
                        if "supported" in exp_h
                        else exp_h.get("supported_expected")
                    )
                    if exp_supported is not None:
                        hyp_entry = hypotheses_report.get(h)
                        if not isinstance(hyp_entry, Mapping):
                            error(f"report.hypotheses.{h}: missing in report")
                        elif hyp_entry.get("supported") != exp_supported:
                            error(
                                f"report.hypotheses.{h}.supported: "
                                f"{hyp_entry.get('supported')!r} != expected {exp_supported!r}"
                            )
            elif report_parsed:
                error(
                    f"report: expected a JSON object (mapping), "
                    f"got {type(report).__name__}"
                )

    verdict = "fail" if errors else "pass"
    return {
        "errors": errors,
        "warnings": warnings,
        "verdict": verdict,
        "evidence_class": EVIDENCE_CLASS,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate the frozen C44 clean-room pack (offline)."
    )
    parser.add_argument("--manifest", required=True, help="Path to manifest.json")
    parser.add_argument("--report", default=None, help="Optional C44 report JSON to compare")
    parser.add_argument(
        "--hub-root",
        default=None,
        help="Hub checkout root (default: manifest's repo root, parents[2])",
    )
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"FAIL: C44 pack verification failed\nerror: manifest: cannot load {manifest_path}: {exc}")
        return 1
    if args.hub_root is not None:
        hub_root = Path(args.hub_root)
    else:
        hub_root = manifest_path.resolve().parents[2]
    report_path = Path(args.report) if args.report else None
    result = verify_pack(manifest, hub_root=hub_root, report_path=report_path)
    if result["verdict"] == "pass":
        print("PASS: C44 pack verification passed")
    else:
        print("FAIL: C44 pack verification failed")
    for warning in result["warnings"]:
        print(f"warning: {warning}")
    for err in result["errors"]:
        print(f"error: {err}")
    if args.report:
        print(
            "note: reference comparison only; "
            "evidence_class=internal_self_reported"
        )
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
