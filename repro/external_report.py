#!/usr/bin/env python3
"""Generate a Markdown reproduction-report skeleton from a local repro_report.json.

The output is a convenience draft for opening the repository's Reproduction
report issue. It does not mark a result as external; the external ledger is
updated only after maintainer review of public evidence.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


def validate_report(report: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(report, Mapping):
        return ["report must be a JSON object"]
    if report.get("schema") != 1:
        errors.append("schema must be 1")
    if report.get("result") not in {"PASS", "FAIL"}:
        errors.append("result must be PASS or FAIL")
    env = report.get("environment")
    if not isinstance(env, Mapping):
        errors.append("environment must be an object")
    else:
        for key in ("python", "numpy", "pillow", "system", "machine"):
            if not isinstance(env.get(key), str) or not env.get(key):
                errors.append(f"environment.{key} must be a non-empty string")
    runs = report.get("runs")
    if not isinstance(runs, list) or not runs:
        errors.append("runs must be a non-empty list")
        return errors
    for index, run in enumerate(runs):
        if not isinstance(run, Mapping):
            errors.append(f"runs[{index}] must be an object")
            continue
        for key in ("id", "title", "status"):
            if not isinstance(run.get(key), str) or not run.get(key):
                errors.append(f"runs[{index}].{key} must be a non-empty string")
        if not isinstance(run.get("claim_ids"), list):
            errors.append(f"runs[{index}].claim_ids must be a list")
        checks = run.get("checks")
        if not isinstance(checks, list):
            errors.append(f"runs[{index}].checks must be a list")
    return errors


def _cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: Mapping[str, Any]) -> str:
    env = report["environment"]
    runs = report["runs"]
    claims = sorted({claim for run in runs for claim in run.get("claim_ids", [])})
    baseline = report.get("baseline") if isinstance(report.get("baseline"), Mapping) else {}

    lines = [
        "## Reproduction report draft",
        "",
        "> Generated locally by `repro/external_report.py`. This is a draft for the public issue; "
        "external-ledger status changes only after maintainer review.",
        "",
        f"**Result:** {report['result']}",
        f"**Claim(s):** {', '.join(claims) if claims else 'see runs below'}",
        f"**Baseline:** {baseline.get('name', 'Neuralese Baseline 2026')} `{baseline.get('version', 'v5.0.0')}`",
        f"**Environment:** {env['system']} {env['machine']} · Python {env['python']} · "
        f"NumPy {env['numpy']} · Pillow {env['pillow']}",
        f"**Generated at:** {report.get('generated_at', 'unknown')}",
        "",
        "### Runs",
        "",
        "| Run | Claims | Status | Gating checks PASS | Elapsed (s) |",
        "| :--- | :--- | :--- | ---: | ---: |",
    ]
    for run in runs:
        checks = [c for c in run.get("checks", []) if isinstance(c, Mapping) and not c.get("info")]
        passed = sum(1 for c in checks if c.get("status") == "PASS")
        lines.append(
            f"| `{_cell(run['id'])}` — {_cell(run['title'])} | "
            f"{_cell(', '.join(run.get('claim_ids', [])))} | {_cell(run['status'])} | "
            f"{passed}/{len(checks)} | {_cell(run.get('elapsed_seconds', ''))} |"
        )

    lines.extend(["", "### Failing or informational checks", ""])
    notable: list[str] = []
    for run in runs:
        for check in run.get("checks", []):
            if not isinstance(check, Mapping):
                continue
            if check.get("status") != "PASS" or check.get("info"):
                notable.append(
                    f"- `{run['id']}` / {_cell(check.get('label', 'check'))}: "
                    f"{_cell(check.get('status', 'INFO'))} — {_cell(check.get('detail', ''))}"
                )
    if notable:
        lines.extend(notable)
    else:
        lines.append("- None.")

    lines.extend(["", "### Commands", "", "```bash", "make repro", "```", ""])
    lines.append("### Checkpoints and artifacts")
    lines.append("")
    for run in runs:
        checkpoint = run.get("checkpoint")
        checkpoint_sha = run.get("checkpoint_sha256")
        artifact = run.get("artifact")
        lines.append(
            f"- `{run['id']}`: checkpoint `{_cell(checkpoint)}` "
            f"SHA-256 `{_cell(checkpoint_sha)}`; artifact `{_cell(artifact)}`"
        )

    lines.extend([
        "",
        "### Evidence",
        "",
        "- Attach or link the full `repro_report.json` and `.repro/logs/`.",
        "- State any deviation from the documented recipe: None / describe.",
        "",
    ])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path, default=Path(".repro/repro_report.json"))
    parser.add_argument("--out", type=Path, default=None, help="write Markdown to this path")
    args = parser.parse_args(argv)
    if not args.report.is_file():
        print(f"report not found: {args.report}", file=sys.stderr)
        return 2
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"cannot read report: {exc}", file=sys.stderr)
        return 2
    errors = validate_report(report)
    if errors:
        for error in errors:
            print(f"invalid report: {error}", file=sys.stderr)
        return 2
    markdown = render_markdown(report)
    if args.out is not None:
        args.out.write_text(markdown + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
