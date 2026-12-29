#!/usr/bin/env python3
"""Generate the State of Neuralese consolidation report from bench/results and bench/prereg.

Pure-stdlib audit of all `neuralese-big-bet-result-v1` envelopes (structural validation only),
non-big-bet result files, and DRAFT preregistration coverage. Development-only consolidation: no
confirmatory claim is created and external reproductions remain separately tracked.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from .big_bets.validate_result import validate_result
except ImportError:  # executed as a script
    from big_bets.validate_result import validate_result  # type: ignore

STATE_SCHEMA = "neuralese.state-of-neuralese.v1"
RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"


def _summary(payload: Mapping[str, Any], filename: str) -> Dict[str, Any]:
    metrics = payload.get("metrics")
    row_count = metrics.get("row_count") if isinstance(metrics, Mapping) else None
    split = payload.get("split")
    return {
        "file": filename,
        "study_id": payload.get("study_id"),
        "status": payload.get("status"),
        "evidence_class": payload.get("evidence_class"),
        "source_commit": payload.get("source_commit"),
        "split_id": split.get("split_id") if isinstance(split, Mapping) else None,
        "split_sha256": split.get("split_sha256") if isinstance(split, Mapping) else None,
        "development_only": bool(payload.get("development_only", False)),
        "confirmatory_claim": bool(payload.get("confirmatory_claim", False)),
        "row_count": row_count if isinstance(row_count, int) and not isinstance(row_count, bool) else None,
        "limits": payload.get("limits"),
    }


def build_state(results_dir: Path, prereg_dir: Path | None = None) -> Dict[str, Any]:
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        raise ValueError(f"results_dir not found: {results_dir}")
    prereg_path = Path(prereg_dir) if prereg_dir is not None else None
    if prereg_path is not None and not prereg_path.is_dir():
        raise ValueError(f"prereg_dir not found: {prereg_path}")
    json_files = sorted(results_dir.glob("*.json"))
    envelopes: List[Dict[str, Any]] = []
    invalid: List[Dict[str, Any]] = []
    non_big_bet: List[str] = []
    for path in json_files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            invalid.append({"file": path.name, "errors": [f"invalid JSON: {exc}"]})
            continue
        if not isinstance(payload, dict) or payload.get("schema_version") != RESULT_ENVELOPE_SCHEMA:
            non_big_bet.append(path.name)
            continue
        errors = validate_result(payload)
        if errors:
            invalid.append({"file": path.name, "errors": errors})
            continue
        envelopes.append(_summary(payload, path.name))
    by_study: Dict[str, Dict[str, Any]] = {}
    for env in envelopes:
        study_id = str(env["study_id"])
        bucket = by_study.setdefault(study_id, {
            "count": 0,
            "files": [],
            "statuses": set(),
            "evidence_classes": set(),
            "all_development_only": True,
            "any_confirmatory_claim": False,
        })
        bucket["count"] += 1
        bucket["files"].append(env["file"])
        bucket["statuses"].add(env["status"])
        bucket["evidence_classes"].add(env["evidence_class"])
        bucket["all_development_only"] = bucket["all_development_only"] and env["development_only"]
        bucket["any_confirmatory_claim"] = bucket["any_confirmatory_claim"] or env["confirmatory_claim"]
    by_study_out = {
        study_id: {
            "count": bucket["count"],
            "files": sorted(bucket["files"]),
            "statuses": sorted(bucket["statuses"]),
            "evidence_classes": sorted(bucket["evidence_classes"]),
            "all_development_only": bool(bucket["all_development_only"]),
            "any_confirmatory_claim": bool(bucket["any_confirmatory_claim"]),
        }
        for study_id, bucket in sorted(by_study.items())
    }
    drafts: List[Dict[str, Any]] = []
    if prereg_path is not None:
        for path in sorted(prereg_path.glob("DRAFT-*.md")):
            slug = path.stem
            matched = [env for env in envelopes if env["study_id"] == slug]
            drafts.append({
                "slug": slug,
                "file": path.name,
                "has_result": bool(matched),
                "study_ids": sorted({str(env["study_id"]) for env in matched}),
                "status": "pilot_result_present" if matched else "draft_only",
            })
    return {
        "schema": STATE_SCHEMA,
        "results_dir": results_dir.name,
        "total_json_files": len(json_files),
        "big_bet_valid": len(envelopes),
        "big_bet_invalid": invalid,
        "non_big_bet_files": non_big_bet,
        "envelopes": sorted(envelopes, key=lambda e: (str(e["study_id"]), str(e["file"]))),
        "by_study": by_study_out,
        "draft_bets": drafts,
        "limits": (
            "Structural consolidation only: validates big-bet result envelopes and maps DRAFT files; "
            "does not rerun experiments, verify external reproductions, or create confirmatory claims."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def render_markdown(state: Mapping[str, Any]) -> str:
    lines = [
        "# State of Neuralese",
        "",
        "**STRUCTURAL VALIDATION ONLY** — generated from `bench/results` and `bench/prereg`; no",
        "confirmatory claim is created, external reproductions remain separately tracked, and all rows",
        "carry `development_only` / `confirmatory_claim` flags unless a future frozen preregistration says otherwise.",
        "",
        "## Summary",
        "",
        f"- JSON files scanned: {state['total_json_files']}",
        f"- Valid big-bet envelopes: {state['big_bet_valid']}",
        f"- Invalid big-bet envelopes: {len(state['big_bet_invalid'])}",
        f"- Non-big-bet result files: {len(state['non_big_bet_files'])}",
        "",
        "## Big-bet result envelopes",
        "",
        "| File | Study | Status | Evidence | Dev-only | Confirmatory | Rows | Source commit |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | ---: | :--- |",
    ]
    for env in state["envelopes"]:
        rows = "" if env["row_count"] is None else str(env["row_count"])
        lines.append(
            f"| `{env['file']}` | `{env['study_id']}` | {env['status']} | {env['evidence_class']} | "
            f"{str(env['development_only']).lower()} | {str(env['confirmatory_claim']).lower()} | {rows} | `{env['source_commit']}` |"
        )
    if not state["envelopes"]:
        lines.append("| — | — | — | — | — | — | — | — |")
    lines += ["", "## Invalid big-bet envelopes", ""]
    if state["big_bet_invalid"]:
        for item in state["big_bet_invalid"]:
            lines.append(f"- `{item['file']}`: " + "; ".join(item["errors"]))
    else:
        lines.append("- None.")
    lines += ["", "## Preregistration drafts", "", "| Draft | File | Status |", "| :--- | :--- | :--- |"]
    for draft in state["draft_bets"]:
        lines.append(f"| `{draft['slug']}` | `{draft['file']}` | {draft['status']} |")
    if not state["draft_bets"]:
        lines.append("| — | — | — |")
    lines += [
        "",
        "## Limits",
        "",
        str(state["limits"]),
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=BENCH_DIR / "results")
    parser.add_argument("--prereg-dir", type=Path, default=BENCH_DIR / "prereg")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args(argv)
    state = build_state(args.results_dir, args.prereg_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(state, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    args.out_md.write_text(render_markdown(state), encoding="utf-8")
    print(json.dumps({
        "out_json": str(args.out_json),
        "out_md": str(args.out_md),
        "valid": state["big_bet_valid"],
        "invalid": len(state["big_bet_invalid"]),
    }))
    return 1 if state["big_bet_invalid"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
