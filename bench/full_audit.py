#!/usr/bin/env python3
"""Comprehensive repository audit.

Runs the internal evidence gates, documentation checks, full Python test suite,
Academy Node tests, benchmark result schema validation, generated-status drift
check, and local HTML asset checks. Exit code is non-zero if any check fails.

This is an internal consistency audit, not an external independent
reproduction or a scientific review.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HTML_ATTR_RE = re.compile(r'(?:href|src)\s*=\s*["\']([^"\']+)', re.IGNORECASE)
SKIP_PREFIXES = ("http://", "https://", "mailto:", "#", "data:", "blob:", "javascript:", "//")


def _tail(text: str, limit: int = 5000) -> str:
    return text if len(text) <= limit else text[-limit:]


def run_command(name: str, args: list[str], cwd: Path, timeout: int = 600) -> dict:
    started = time.monotonic()
    try:
        proc = subprocess.run(
            args,
            cwd=str(cwd),
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        status = "PASS" if proc.returncode == 0 else "FAIL"
        detail = ""
        if status == "FAIL":
            detail = _tail((proc.stdout or "") + "\n" + (proc.stderr or ""))
        return {
            "name": name,
            "status": status,
            "returncode": proc.returncode,
            "seconds": round(time.monotonic() - started, 3),
            "command": args,
            "detail": detail,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "name": name,
            "status": "FAIL",
            "returncode": None,
            "seconds": round(time.monotonic() - started, 3),
            "command": args,
            "detail": f"{type(exc).__name__}: {exc}",
        }


def check_html_local_refs(root: Path) -> dict:
    started = time.monotonic()
    broken: list[str] = []
    checked = 0
    for html in sorted(root.glob("*.html")):
        text = html.read_text(encoding="utf-8", errors="ignore")
        for target in HTML_ATTR_RE.findall(text):
            target = target.strip()
            if not target or target.startswith(SKIP_PREFIXES):
                continue
            path_part = target.split("#", 1)[0].split("?", 1)[0]
            if not path_part or path_part.startswith("/"):
                continue
            checked += 1
            if not (html.parent / path_part).exists():
                broken.append(f"{html.name}: {target}")
    return {
        "name": "Local HTML asset references",
        "status": "PASS" if not broken else "FAIL",
        "returncode": 0 if not broken else 1,
        "seconds": round(time.monotonic() - started, 3),
        "checked": checked,
        "detail": "\n".join(broken[:50]),
    }


def check_state_drift(root: Path) -> dict:
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        out_json = tmp_dir / "STATE_OF_NEURALESE.json"
        out_md = tmp_dir / "STATE_OF_NEURALESE.md"
        proc = subprocess.run(
            [
                sys.executable,
                str(root / "bench" / "state_of_neuralese.py"),
                "--results-dir",
                str(root / "bench" / "results"),
                "--prereg-dir",
                str(root / "bench" / "prereg"),
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
            ],
            cwd=str(root),
            text=True,
            capture_output=True,
            timeout=120,
        )
        if proc.returncode != 0:
            return {
                "name": "State of Neuralese drift check",
                "status": "FAIL",
                "returncode": proc.returncode,
                "seconds": round(time.monotonic() - started, 3),
                "detail": _tail((proc.stdout or "") + "\n" + (proc.stderr or "")),
            }
        diffs: list[str] = []
        for generated, committed in (
            (out_json, root / "bench" / "STATE_OF_NEURALESE.json"),
            (out_md, root / "bench" / "STATE_OF_NEURALESE.md"),
        ):
            if generated.read_text(encoding="utf-8") != committed.read_text(encoding="utf-8"):
                diffs.append(f"drift: {committed.relative_to(root).as_posix()}")
    return {
        "name": "State of Neuralese drift check",
        "status": "PASS" if not diffs else "FAIL",
        "returncode": 0 if not diffs else 1,
        "seconds": round(time.monotonic() - started, 3),
        "detail": "\n".join(diffs),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(REPO_ROOT))
    parser.add_argument("--json-out", help="Optional path to write the JSON report")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    py = sys.executable

    checks: list[dict] = []
    checks.append(run_command("Evidence integrity gate (strict all claims)", [py, "bench/verify_evidence.py", "--root", ".", "--strict-all-claims"], root))
    checks.append(run_command("Evidence gate unit tests", [py, "bench/test_verify_evidence.py", "-v"], root))
    checks.append(run_command("Signature/doc drift gate", [py, "bench/verify_signature_docs.py", "--root", "."], root))
    checks.append(run_command("Signature/doc drift tests", [py, "bench/test_verify_signature_docs.py", "-v"], root))
    checks.append(run_command("STATUS consistency tests", [py, "bench/test_status_consistency.py", "-v"], root))
    checks.append(run_command("Markdown link tests", [py, "bench/test_documentation_links.py", "-v"], root))
    checks.append(run_command("Benchmark result schema validation", [py, "bench/validate_result.py", *sorted(str(p) for p in (root / "bench" / "results").glob("*.json"))], root))
    checks.append(run_command("Paper bundle consistency check", [py, "paper/check_bundle.py", "--root", "."], root))
    checks.append(check_state_drift(root))
    checks.append(run_command("Full Python test suite", [py, "-m", "unittest", "discover", "-s", "bench", "-p", "test_*.py"], root, timeout=900))
    node_tests = sorted((root / "tests" / "academy").glob("*.test.mjs"))
    checks.append(run_command("Academy Node tests", ["node", "--test", *[str(p.relative_to(root)) for p in node_tests]], root, timeout=300))
    checks.append(check_html_local_refs(root))

    failed = [c for c in checks if c["status"] != "PASS"]
    report = {
        "schema": "neuralese.full-audit.v1",
        "root": str(root),
        "scope": "internal consistency audit only; not an external independent reproduction",
        "summary": {
            "total": len(checks),
            "passed": len(checks) - len(failed),
            "failed": len(failed),
            "status": "PASS" if not failed else "FAIL",
        },
        "checks": checks,
    }
    print(f"FULL AUDIT — INTERNAL CONSISTENCY ONLY — {report['summary']['status']}")
    for check in checks:
        suffix = f" ({check.get('seconds', 0)}s)"
        print(f"  {check['status']:4s}  {check['name']}{suffix}")
        if check["status"] != "PASS" and check.get("detail"):
            for line in check["detail"].splitlines():
                print(f"        {line}")
    print(f"RESULT: {report['summary']['passed']}/{report['summary']['total']} checks passed")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
