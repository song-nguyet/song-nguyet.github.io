#!/usr/bin/env python3
"""One-command CPU reproduction of the three headline JKO v5.0.0 results.

What it does
------------
1. Clones the pinned ``jko-neuralese`` v5.0.0 and ``neuralese-stego-sspj``
   v2.0.0 sources into ``.repro/src/`` and verifies their commit and script
   SHA-256 hashes.
2. Ensures the pinned Hugging Face input cache is present and matches the
   released SHA-256 values (downloading through ``repro/bootstrap_cache.py``
   on first use).
3. Runs the three released CPU scripts in order:
   ``train_smollm2_30layer_latent_cot.py``, ``train_qwen_to_smollm2_30layer_relay.py``,
   and ``train_cross_family_safetensors_bridge.py``.
4. Compares the fresh JSON metrics with ``repro/baseline_v5_metrics.json`` and
   prints a pass/fail table. A JSON report is written to
   ``.repro/repro_report.json``.

This is an *internal* reproduction. It does not turn a claim into an
independent reproduction; see CLAIMS.md and REPRO.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPRO_DIR = Path(__file__).resolve().parent
DEFAULT_BASELINE = REPRO_DIR / "baseline_v5_metrics.json"
REQUIREMENTS = REPRO_DIR / "requirements.txt"
MIN_PYTHON = (3, 12)


class ReproError(RuntimeError):
    """A setup or run failure that should stop the harness."""


class RunFailure(RuntimeError):
    """A single reproduction run failed; other runs may continue."""


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def human_size(n: int) -> str:
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{n} B"


def ensure_dependencies(workdir: Path) -> None:
    """Ensure NumPy + Pillow exist, creating a private venv if needed."""
    try:
        import numpy  # noqa: F401
        import PIL  # noqa: F401
        return
    except Exception:
        pass

    if os.environ.get("NEURALESE_REPRO_VENV") == "1":
        raise ReproError(
            "NumPy/Pillow are still unavailable inside the private venv. "
            f"Install them manually with: {sys.executable} -m pip install -r {REQUIREMENTS}"
        )

    venv_dir = workdir / "venv"
    py = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        print(f"[setup] creating private venv at {venv_dir}")
        try:
            subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
        except Exception as exc:
            raise ReproError(
                "Could not create a Python venv. Install the dependencies manually:\n"
                f"  {sys.executable} -m pip install -r {REQUIREMENTS}\n"
                f"Original error: {exc}"
            ) from exc
    print("[setup] installing pinned CPU dependencies (NumPy, Pillow)")
    subprocess.run(
        [str(py), "-m", "pip", "install", "--disable-pip-version-check", "-q", "-r", str(REQUIREMENTS)],
        check=True,
    )
    env = os.environ.copy()
    env["NEURALESE_REPRO_VENV"] = "1"
    print("[setup] re-executing inside the private venv")
    if os.name == "nt":
        raise SystemExit(subprocess.run([str(py), str(Path(__file__).resolve()), *sys.argv[1:]], env=env).returncode)
    os.execve(str(py), [str(py), str(Path(__file__).resolve()), *sys.argv[1:]], env)


def run_streaming(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    timeout: int,
    label: str,
) -> None:
    """Run a command, streaming output to the console and a log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(f"$ {' '.join(cmd)}\n# cwd: {cwd}\n# started: {now_utc()}\n\n", encoding="utf-8")
    print(f"\n[run] {label}")
    print(f"[run] $ {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    timed_out = {"value": False}

    def _kill() -> None:
        timed_out["value"] = True
        proc.kill()

    timer = threading.Timer(timeout, _kill)
    timer.start()
    try:
        with log_path.open("a", encoding="utf-8") as log:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
            rc = proc.wait()
            log.write(f"\n# finished: {now_utc()}  exit={rc}  timeout={timed_out['value']}\n")
    finally:
        timer.cancel()

    if timed_out["value"]:
        raise RunFailure(f"{label} exceeded the {timeout}s timeout; see {log_path}")
    if rc != 0:
        raise RunFailure(f"{label} exited with code {rc}; see {log_path}")


def clone_pinned_repo(name: str, cfg: dict[str, Any], dest: Path, log_path: Path) -> dict[str, Any]:
    """Clone a pinned ref and verify commit + every pinned source hash."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[source] cloning {name} {cfg['ref']} -> {dest}")
    cmd = ["git", "clone", "--depth", "1", "--branch", cfg["ref"], cfg["url"], str(dest)]
    proc = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        f"$ {' '.join(cmd)}\n\n{proc.stdout}\n{proc.stderr}\n",
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise ReproError(
            f"git clone failed for {name}. Check network access and the pinned ref.\n"
            f"See {log_path}"
        )

    head = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if head != cfg["commit"]:
        raise ReproError(
            f"{name} {cfg['ref']} resolved to {head}, expected {cfg['commit']}.\n"
            "The tag may have moved; refusing to reproduce from an unpinned tree."
        )

    verified: dict[str, str] = {}
    for rel, expected in cfg.get("sources", {}).items():
        path = dest / rel
        if not path.exists():
            raise ReproError(f"{name}: pinned source {rel} is missing")
        actual = sha256_file(path)
        if actual != expected:
            raise ReproError(
                f"{name}: source hash mismatch for {rel}\n  expected {expected}\n  actual   {actual}"
            )
        verified[rel] = actual
    print(f"[source] {name} @ {head[:7]} verified ({len(verified)} source hashes)")
    return {"commit": head, "sources": verified}


def validate_cache(config: dict[str, Any], cache_dir: Path) -> list[dict[str, Any]]:
    """Return pinned inputs that are missing or fail size/SHA-256 checks."""
    problems: list[dict[str, Any]] = []
    for item in config["pinned_inputs"]:
        path = cache_dir / item["path"]
        if not path.exists():
            problems.append({"item": item, "reason": "missing"})
            continue
        size = path.stat().st_size
        digest = sha256_file(path)
        if size != item["size"] or digest != item["sha256"]:
            problems.append(
                {
                    "item": item,
                    "reason": f"size={size} sha256={digest[:16]}… (expected {item['size']} / {item['sha256'][:16]}…)",
                }
            )
    return problems


def prepare_cache(
    config: dict[str, Any],
    *,
    cache_dir: Path,
    jko_dir: Path,
    stego_dir: Path,
    baseline_path: Path,
    log_path: Path,
) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    problems = validate_cache(config, cache_dir)
    if not problems:
        print(f"[cache] {len(config['pinned_inputs'])}/{len(config['pinned_inputs'])} pinned inputs verified")
        return {"bootstrapped": False, "verified": len(config["pinned_inputs"])}

    print(f"[cache] {len(problems)} pinned input(s) need attention:")
    for problem in problems:
        print(f"[cache]   - {problem['item']['path']}: {problem['reason']}")
        path = cache_dir / problem["item"]["path"]
        if path.exists():
            path.unlink()

    env = os.environ.copy()
    env["TMPDIR"] = str(cache_dir.resolve())
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        sys.executable,
        str(REPRO_DIR / "bootstrap_cache.py"),
        "--jko-dir",
        str(jko_dir),
        "--stego-dir",
        str(stego_dir),
        "--cache-dir",
        str(cache_dir),
        "--config",
        str(baseline_path),
    ]
    run_streaming(
        cmd,
        cwd=ROOT,
        env=env,
        log_path=log_path,
        timeout=3600,
        label="pinned Hugging Face cache bootstrap",
    )

    problems = validate_cache(config, cache_dir)
    if problems:
        details = "\n".join(f"  - {p['item']['path']}: {p['reason']}" for p in problems)
        raise ReproError(f"cache bootstrap did not produce the pinned inputs:\n{details}")
    print(f"[cache] {len(config['pinned_inputs'])}/{len(config['pinned_inputs'])} pinned inputs verified")
    return {"bootstrapped": True, "verified": len(config["pinned_inputs"])}


def lookup(obj: Any, dotted_path: str) -> Any:
    cur = obj
    for part in dotted_path.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            if part not in cur:
                raise KeyError(dotted_path)
            cur = cur[part]
        else:
            raise KeyError(dotted_path)
    return cur


def compare_check(spec: dict[str, Any], artifact: dict[str, Any]) -> dict[str, Any]:
    path = spec["path"]
    label = spec.get("label", path)
    try:
        actual = lookup(artifact, path)
    except (KeyError, IndexError, ValueError):
        return {"label": label, "path": path, "status": "FAIL", "detail": "metric missing from artifact"}

    expected = spec["eq"]
    if isinstance(expected, bool):
        ok = actual is expected
    elif isinstance(expected, (int, float)):
        tol = float(spec.get("abs_tol", 0.0))
        try:
            ok = math.isfinite(float(actual)) and abs(float(actual) - float(expected)) <= tol
        except (TypeError, ValueError):
            ok = False
    else:
        ok = actual == expected

    detail = f"expected {expected!r}"
    if isinstance(expected, (int, float)) and not isinstance(expected, bool) and spec.get("abs_tol"):
        detail += f" ± {spec['abs_tol']}"
    detail += f", got {actual!r}"
    info = bool(spec.get("info", False))
    return {
        "label": label,
        "path": path,
        "expected": expected,
        "actual": actual,
        "abs_tol": spec.get("abs_tol", 0.0),
        "status": "INFO" if info else ("PASS" if ok else "FAIL"),
        "match": ok,
        "info": info,
        "detail": detail,
    }


def run_one(
    run: dict[str, Any],
    *,
    jko_dir: Path,
    cache_dir: Path,
    logs_dir: Path,
) -> dict[str, Any]:
    script = jko_dir / run["script"]
    artifact_path = jko_dir / run["artifact"]
    checkpoint_path = jko_dir / run["checkpoint"]
    if not script.exists():
        raise RunFailure(f"script not found: {script}")

    # The tag contains the released JSON/checkpoints. Remove them first so a
    # failed or skipped run can never silently pass on committed artifacts.
    for path in (artifact_path, checkpoint_path):
        if path.exists():
            path.unlink()

    env = os.environ.copy()
    env["TMPDIR"] = str(cache_dir.resolve())
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str((REPRO_DIR / "font_shim").resolve()),
            str((jko_dir / "python").resolve()),
            str((jko_dir.parent / "neuralese-stego-sspj" / "src").resolve()),
        ]
    )
    log_path = logs_dir / f"{run['id']}.log"
    started = time.time()
    run_streaming(
        [sys.executable, str(script)],
        cwd=jko_dir / "python",
        env=env,
        log_path=log_path,
        timeout=int(run.get("timeout_seconds", 3600)),
        label=run["title"],
    )
    elapsed = time.time() - started

    if not artifact_path.exists():
        raise RunFailure(f"{run['id']}: script exited 0 but did not write {artifact_path}")
    if not checkpoint_path.exists():
        raise RunFailure(f"{run['id']}: script exited 0 but did not write {checkpoint_path}")

    try:
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RunFailure(f"{run['id']}: cannot parse {artifact_path}: {exc}") from exc

    checks = [compare_check(spec, artifact) for spec in run["checks"]]
    gating = [check for check in checks if not check.get("info")]
    failed = [check for check in gating if check["status"] == "FAIL"]
    artifact_sha = sha256_file(artifact_path)
    checkpoint_sha = sha256_file(checkpoint_path)
    return {
        "id": run["id"],
        "title": run["title"],
        "claim_ids": run.get("claim_ids", []),
        "status": "PASS" if not failed else "FAIL",
        "elapsed_seconds": round(elapsed, 2),
        "gating_checks": len(gating),
        "gating_passed": sum(1 for check in gating if check["status"] == "PASS"),
        "info_checks": len(checks) - len(gating),
        "info_mismatches": [check["label"] for check in checks if check.get("info") and not check.get("match")],
        "artifact": str(artifact_path.relative_to(jko_dir)),
        "artifact_sha256": artifact_sha,
        "checkpoint": str(checkpoint_path.relative_to(jko_dir)),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_sha256_matches_release": checkpoint_sha == run.get("checkpoint_sha256"),
        "checks": checks,
        "failed_checks": [check["label"] for check in failed],
        "log": str(log_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce the three headline JKO v5.0.0 results on CPU (no GPU, no cloud).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--workdir", type=Path, default=ROOT / ".repro", help="workspace for sources, cache and logs")
    parser.add_argument("--cache-dir", type=Path, default=None, help="override the pinned input cache directory")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE, help="baseline metrics manifest")
    parser.add_argument("--jko-repo", default=None, help="override jko-neuralese clone URL")
    parser.add_argument("--stego-repo", default=None, help="override neuralese-stego-sspj clone URL")
    parser.add_argument("--only", default=None, help="comma-separated run ids (adapter,relay,bridge)")
    parser.add_argument("--json-out", type=Path, default=None, help="report path (default: <workdir>/repro_report.json)")
    parser.add_argument("--version", action="version", version="neuralese-repro 1.0")
    args = parser.parse_args()

    workdir = args.workdir.resolve()
    cache_dir = (args.cache_dir or (workdir / "cache")).resolve()
    report_path = (args.json_out or (workdir / "repro_report.json")).resolve()
    logs_dir = workdir / "logs"
    workdir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if sys.version_info < MIN_PYTHON:
        print(
            f"[setup] Python {'.'.join(map(str, MIN_PYTHON))}+ is required; "
            f"this interpreter is {platform.python_version()}.",
            file=sys.stderr,
        )
        return 2

    ensure_dependencies(workdir)

    import numpy  # noqa: PLC0415
    import PIL  # noqa: PLC0415

    if not args.baseline.exists():
        print(f"[setup] baseline manifest not found: {args.baseline}", file=sys.stderr)
        return 2
    config = json.loads(args.baseline.read_text(encoding="utf-8"))
    config["repositories"]["jko-neuralese"]["url"] = args.jko_repo or config["repositories"]["jko-neuralese"]["url"]
    config["repositories"]["neuralese-stego-sspj"]["url"] = (
        args.stego_repo or config["repositories"]["neuralese-stego-sspj"]["url"]
    )

    selected = None
    if args.only:
        selected = {part.strip() for part in args.only.split(",") if part.strip()}
        unknown = selected - {run["id"] for run in config["runs"]}
        if unknown:
            print(f"[setup] unknown --only ids: {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2

    print("=" * 78)
    print("Neuralese Baseline 2026 — one-command CPU reproduction")
    print("=" * 78)
    print(f"Baseline       : {config['baseline']['version']} ({config['baseline']['released']})")
    print(f"Python         : {platform.python_version()}")
    print(f"NumPy / Pillow : {numpy.__version__} / {PIL.__version__}")
    print(f"Platform       : {platform.system()} {platform.machine()}")
    print(f"Workspace      : {workdir}")
    print(f"Cache          : {cache_dir}")
    if not Path("/system/fonts/DroidSans-Bold.ttf").exists():
        print("[setup] Android display font absent; telemetry PNGs use a local fallback font")
    print("External repros: 0 (this run is an internal reproduction; see CLAIMS.md)")

    report: dict[str, Any] = {
        "schema": 1,
        "generated_at": now_utc(),
        "baseline": config["baseline"],
        "environment": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "pillow": PIL.__version__,
            "system": platform.system(),
            "machine": platform.machine(),
        },
        "external_reproductions": 0,
        "sources": {},
        "cache": {},
        "runs": [],
        "result": "FAIL",
    }

    try:
        jko_cfg = config["repositories"]["jko-neuralese"]
        stego_cfg = config["repositories"]["neuralese-stego-sspj"]
        src_dir = workdir / "src"
        src_dir.mkdir(parents=True, exist_ok=True)
        jko_dir = src_dir / "jko-neuralese"
        stego_dir = src_dir / "neuralese-stego-sspj"
        report["sources"]["jko-neuralese"] = clone_pinned_repo(
            "jko-neuralese", jko_cfg, jko_dir, logs_dir / "clone-jko.log"
        )
        report["sources"]["neuralese-stego-sspj"] = clone_pinned_repo(
            "neuralese-stego-sspj", stego_cfg, stego_dir, logs_dir / "clone-stego.log"
        )

        report["cache"] = prepare_cache(
            config,
            cache_dir=cache_dir,
            jko_dir=jko_dir,
            stego_dir=stego_dir,
            baseline_path=args.baseline.resolve(),
            log_path=logs_dir / "bootstrap-cache.log",
        )
    except ReproError as exc:
        print(f"\n[setup] ERROR: {exc}", file=sys.stderr)
        return 2

    for run in config["runs"]:
        if selected is not None and run["id"] not in selected:
            continue
        try:
            result = run_one(run, jko_dir=jko_dir, cache_dir=cache_dir, logs_dir=logs_dir)
        except (RunFailure, ReproError) as exc:
            print(f"\n[run] FAIL: {exc}", file=sys.stderr)
            result = {
                "id": run["id"],
                "title": run["title"],
                "claim_ids": run.get("claim_ids", []),
                "status": "FAIL",
                "error": str(exc),
                "gating_checks": len(run.get("checks", [])),
                "gating_passed": 0,
                "info_checks": 0,
                "checks": [],
                "failed_checks": ["run did not complete"],
                "log": str(logs_dir / f"{run['id']}.log"),
            }
        report["runs"].append(result)
        status = result["status"]
        checks = result.get("checks", [])
        gating = [check for check in checks if not check.get("info")]
        info = [check for check in checks if check.get("info")]
        passed = sum(1 for check in gating if check["status"] == "PASS")
        info_note = f" (+{len(info)} info)" if info else ""
        print(
            f"\n[{run['id']}] {status} — {passed}/{len(gating)} checks{info_note}"
            + (f" in {result['elapsed_seconds']:.1f}s" if "elapsed_seconds" in result else "")
        )
        for check in gating:
            if check["status"] == "FAIL":
                print(f"  FAIL {check['label']}: {check['detail']}")
        for check in info:
            if not check.get("match"):
                print(f"  INFO {check['label']} differs on this platform: {check['detail']}")
        if result.get("error"):
            print(f"  ERROR {result['error']}")

    print("\n" + "=" * 78)
    print("Reproduction summary")
    print("=" * 78)
    print(f"{'run':<10} {'status':<7} {'time':>9} {'checks':>9}  {'checkpoint sha256 (release)':<32}")
    for result in report["runs"]:
        checks = result.get("checks", [])
        gating = [check for check in checks if not check.get("info")]
        passed = sum(1 for check in gating if check["status"] == "PASS")
        info_count = len(checks) - len(gating)
        label = f"{passed}/{len(gating)}" + (f"+{info_count}i" if info_count else "")
        elapsed = f"{result.get('elapsed_seconds', 0):.1f}s"
        sha = result.get("checkpoint_sha256", "—")
        match = "yes" if result.get("checkpoint_sha256_matches_release") else "no/different platform"
        print(f"{result['id']:<10} {result['status']:<7} {elapsed:>9} {label:>9}  {sha[:16] + '…':<20} {match}")

    total = len(report["runs"])
    passed_runs = sum(1 for result in report["runs"] if result["status"] == "PASS")
    report["result"] = "PASS" if total and passed_runs == total else "FAIL"
    all_checks = [check for result in report["runs"] for check in result.get("checks", [])]
    gating_checks = [check for check in all_checks if not check.get("info")]
    report["summary"] = {
        "runs_total": total,
        "runs_passed": passed_runs,
        "checks_total": len(all_checks),
        "gating_checks_total": len(gating_checks),
        "gating_checks_passed": sum(1 for check in gating_checks if check["status"] == "PASS"),
        "info_checks_total": len(all_checks) - len(gating_checks),
        "info_checks_mismatched": [
            check["label"] for check in all_checks if check.get("info") and not check.get("match")
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("-" * 78)
    if report["result"] == "PASS":
        print(f"RESULT: PASS — {passed_runs}/{total} headline runs reproduced")
    else:
        print(f"RESULT: FAIL — {passed_runs}/{total} headline runs passed; inspect the table and logs")
    print(f"Report: {report_path}")
    print("External reproductions remain at 0 until an independent report is submitted.")
    print("=" * 78)
    return 0 if report["result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
