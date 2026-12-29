#!/usr/bin/env python3
"""Isolated clean-room runner for the frozen C44 pack.

Materializes ``hub_ref`` from the hub checkout into a throwaway temp
checkout (``git archive``, never the live tree), clones the pinned
``jko-neuralese`` / ``neuralese-stego-sspj`` siblings into the isolated
work area, pre-stages and SHA-256-verifies the pinned Hugging Face files
into an isolated ``tmp_root``, then replays the manifest producer chain
(06 -> 08 -> 15 -> 21 -> grad-check -> runner) with
``TMPDIR=<tmp_root>`` and ``NEURALESE_JKO_DIR=<jko_dir>`` exported for
every producer/runner subprocess, and finally compares the fresh report
against the manifest's frozen expectations/tolerances.

This is an internal rerun.  The verdict dict always carries
``evidence_class="internal_self_reported"``; a ``confirmed`` verdict here
never upgrades C44 to external evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCHEMA = "neuralese.c44-cleanroom-run.v1"
EVIDENCE_CLASS = "internal_self_reported"
MANIFEST_SCHEMA = "neuralese.c44-cleanroom-manifest.v1"
HYPOTHESES = ("H1", "H2", "H3", "H4")
_DEFAULT_AGGREGATE_KEYS = {
    "H1": "H1_ctx_anc_S18_Q12_minus_Q20_dsym",
    "H2": "H2_neg_pol_S18_Q12_minus_Q20_dsym",
    "H3": "H3_v2_S12_orth_Q12_dsym",
    "H4": "H4_v2_S18_Q12_minus_nosnd_logp",
}
PRESTAGE_MODELS = {
    "prestage_qwen25_05b": "Qwen/Qwen2.5-0.5B",
    "prestage_smollm2_135m": "HuggingFaceTB/SmolLM2-135M",
}
PRESTAGE_CACHE_DIRS = {
    "Qwen/Qwen2.5-0.5B": "qwen25_05b_safetensors_cache",
    "HuggingFaceTB/SmolLM2-135M": "smollm2_safetensors_cache",
}
# Isolated $TMPDIR layout mirroring what the hub chain scripts expect.
TMP_LAYOUT_DIRS = [
    "qwen25_05b_safetensors_cache",
    "smollm2_safetensors_cache",
    "cross_family_safetensors_v2",
    "causal_relay_06_cache",
    "causal_relay_08_cache",
    "causal_relay_15_cache",
    "causal_relay_21_cache",
    "causal_relay_21_ckpt",
]
PRODUCER_TIMEOUTS = {
    "bootstrap_bridge_cache": 7200,
    "extract_qwen_neutral_l24": 3600,
    "extract_qwen_recv_bounds": 7200,
    "extract_relay15_neutral_maps": 3600,
    "extract_relay21_sq_l12_maps": 3600,
    "runner_check_grads": 3600,
    "runner_causal_relay21": 10800,
}
DEFAULT_TIMEOUT = 3600
TAIL_CHARS = 4000
_HEX40 = re.compile(r"^[0-9a-f]{40}$")

_verify_pack_fn = None


class _BlockedError(RuntimeError):
    """A fail-closed stop: verdict ``blocked``, nothing further executed."""


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_within(path: Path, parent: Path) -> bool:
    return path == parent or path.is_relative_to(parent)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tail(value: Any, limit: int = TAIL_CHARS) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = str(value)
    return text[-limit:]


def _load_verify_pack():
    """Import Task 2's ``verify_pack`` from this worktree's ``bench/``.

    The archived temp checkout at ``hub_ref`` predates the pack files, so
    the validator is imported from the controller worktree that hosts
    this runner, never from the temp checkout.
    """
    global _verify_pack_fn
    if _verify_pack_fn is not None:
        return _verify_pack_fn
    bench_dir = Path(__file__).resolve().parent.parent / "bench"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    try:
        from verify_c44_pack import verify_pack
    except Exception as exc:  # pragma: no cover - import path guard
        raise _BlockedError(f"cannot import Task 2 validator from {bench_dir}: {exc}")
    _verify_pack_fn = verify_pack
    return _verify_pack_fn


def _default_command_runner(argv, *, cwd, env, timeout):
    return subprocess.run(
        [str(part) for part in argv],
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        timeout=timeout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _download_and_verify(url: str, dest: Path, expected_sha256: str,
                         expected_size: int) -> None:
    """Stream ``url`` to ``dest`` atomically; fail closed on mismatch."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if part.exists():
        part.unlink()
    req = urllib.request.Request(
        str(url), headers={"User-Agent": "neuralese-c44-cleanroom/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, part.open("wb") as out:
            while True:
                chunk = resp.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    except Exception:
        if part.exists():
            part.unlink()
        raise
    actual_size = part.stat().st_size
    actual_sha = _sha256_file(part)
    if actual_size != expected_size or actual_sha != expected_sha256:
        part.unlink()
        raise _BlockedError(
            f"prestage download failed verification for {dest.name}: "
            f"size={actual_size} sha256={actual_sha} "
            f"(expected size={expected_size} sha256={expected_sha256})")
    os.replace(part, dest)


def _isolated_env(tmp_root: Path, jko_dir: Path) -> dict[str, str]:
    """Environment for *every* subprocess (producers and internal git alike).

    Parent ``NEURALESE_*`` overrides are stripped so nothing leaks in from
    the author shell; only the isolated ``TMPDIR`` and ``NEURALESE_JKO_DIR``
    are set (plus ``GIT_TERMINAL_PROMPT`` for git).
    """
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("NEURALESE_")}
    env["TMPDIR"] = str(tmp_root)
    env["NEURALESE_JKO_DIR"] = str(jko_dir)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _git_text(args: Sequence[str], *, env: Mapping[str, str],
              timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *[str(a) for a in args]],
        capture_output=True, text=True, timeout=timeout, env=dict(env))


def _materialize_checkout(hub_root: Path, hub_ref: str, work_root: Path,
                            *, env: Mapping[str, str]) -> None:
    """Extract ``git archive <hub_ref>`` from ``hub_root`` into ``work_root``."""
    if not _HEX40.match(hub_ref or ""):
        raise _BlockedError(f"hub_ref is not a full 40-hex commit: {hub_ref!r}")
    work_root.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "-C", str(hub_root), "archive", hub_ref],
        capture_output=True, timeout=900, env=dict(env))
    if proc.returncode != 0:
        raise _BlockedError(
            f"git archive of {hub_ref} from {hub_root} failed "
            f"(exit {proc.returncode}): {_tail(proc.stderr)}")
    try:
        with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
            try:
                tf.extractall(work_root, filter="data")
            except TypeError:  # pragma: no cover - Python < 3.12 fallback
                tf.extractall(work_root)
    except Exception as exc:
        raise _BlockedError(f"cannot extract git archive into {work_root}: {exc}")


def _sibling_sources(hub_root: Path, sibling_name: str,
                     baseline_key: str) -> list[str]:
    sources: list[str] = []
    sibling = hub_root.parent / sibling_name
    if sibling.is_dir():
        sources.append(str(sibling))
    baseline_path = hub_root / "repro" / "baseline_v5_metrics.json"
    if baseline_path.is_file():
        try:
            baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
            url = (baseline.get("repositories") or {}).get(baseline_key, {}).get("url")
            if isinstance(url, str) and url:
                sources.append(url)
        except (OSError, ValueError):
            pass
    return sources


def _ensure_pinned_clone(dest: Path, ref: str, sources: list[str], label: str,
                          *, env: Mapping[str, str],
                          forbidden_root: Optional[Path] = None) -> None:
    """Clone ``label`` at ``ref`` into ``dest`` (or checkout ``ref`` in place).

    A pre-existing checkout must be clean; a dirty one is a hard refusal.
    Sources are never modified: clones are read-only copies.  A destination
    inside ``forbidden_root`` (the author hub checkout) is always refused,
    so a clone/checkout can never be performed in the live author tree.
    """
    if not _HEX40.match(ref or ""):
        raise _BlockedError(f"{label} ref is not a full 40-hex commit: {ref!r}")
    dest = Path(dest).resolve()
    if forbidden_root is not None and _is_within(dest, Path(forbidden_root).resolve()):
        raise _BlockedError(
            f"{label} destination {dest} is inside forbidden root "
            f"{Path(forbidden_root).resolve()}; refusing to clone/checkout there")
    if dest.exists():
        if not dest.is_dir():
            raise _BlockedError(
                f"{label} destination exists and is not a directory: {dest}")
        probe = _git_text(["-C", str(dest), "rev-parse", "--git-dir"], env=env)
        if probe.returncode != 0:
            raise _BlockedError(
                f"{label} destination exists but is not a git checkout: {dest}")
        status = _git_text(["-C", str(dest), "status", "--porcelain"], env=env)
        if status.returncode != 0:
            raise _BlockedError(
                f"cannot check {label} checkout cleanliness at {dest}: "
                f"{_tail(status.stderr)}")
        if status.stdout.strip():
            raise _BlockedError(
                f"{label} checkout at {dest} is dirty; refusing to use it")
        head = _git_text(["-C", str(dest), "rev-parse", "HEAD"], env=env).stdout.strip()
        if head != ref:
            checkout = _git_text(["-C", str(dest), "checkout", "--detach", ref], env=env)
            if checkout.returncode != 0:
                raise _BlockedError(
                    f"cannot checkout {label} ref {ref} at {dest}: "
                    f"{_tail(checkout.stderr)}")
            head = _git_text(["-C", str(dest), "rev-parse", "HEAD"], env=env).stdout.strip()
        if head != ref:
            raise _BlockedError(
                f"{label} checkout at {dest} is at {head}, expected {ref}")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error = ""
    cloned = False
    for source in sources:
        proc = _git_text(
            ["clone", "--no-hardlinks", "--no-checkout", source, str(dest)],
            env=env, timeout=3600)
        if proc.returncode == 0:
            cloned = True
            break
        last_error = _tail(proc.stderr or proc.stdout)
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
    if not cloned:
        raise _BlockedError(
            f"failed to clone {label} into {dest} from {sources!r}: {last_error}")
    checkout = _git_text(["-C", str(dest), "checkout", "--detach", ref], env=env)
    if checkout.returncode != 0:
        raise _BlockedError(
            f"failed to checkout {label} ref {ref} in {dest}: "
            f"{_tail(checkout.stderr)}")
    head = _git_text(["-C", str(dest), "rev-parse", "HEAD"], env=env).stdout.strip()
    if head != ref:
        raise _BlockedError(
            f"{label} clone at {dest} is at {head}, expected {ref}")


def _stego_ref(manifest: Mapping, hub_root: Path) -> Optional[str]:
    hf = manifest.get("hf") or {}
    cross = hf.get("cross_family_safetensors_v2") or {}
    refs = cross.get("requires_sibling_refs") or {}
    value = refs.get("neuralese-stego-sspj")
    if isinstance(value, str) and _HEX40.match(value):
        return value
    baseline_path = hub_root / "repro" / "baseline_v5_metrics.json"
    if baseline_path.is_file():
        try:
            baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
            value = ((baseline.get("repositories") or {})
                     .get("neuralese-stego-sspj") or {}).get("commit")
            if isinstance(value, str) and _HEX40.match(value):
                return value
        except (OSError, ValueError):
            pass
    return value if isinstance(value, str) and value else None


def _array_digest(path: Path) -> dict:
    """SHA-256 over each array's name+shape+dtype+bytes, in sorted order."""
    info: dict[str, Any] = {"size": path.stat().st_size if path.exists() else None}
    try:
        import numpy as np
    except Exception as exc:  # pragma: no cover - numpy is a chain dependency
        info["digest"] = None
        info["error"] = f"numpy unavailable for array digest: {exc}"
        return info

    def digest_array(digest, name: str, arr) -> dict:
        data = arr.tobytes(order="C")
        digest.update(name.encode("utf-8"))
        digest.update(repr(tuple(arr.shape)).encode("utf-8"))
        digest.update(arr.dtype.str.encode("utf-8"))
        digest.update(data)
        return {
            "name": name,
            "shape": list(arr.shape),
            "dtype": arr.dtype.str,
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    try:
        digest = hashlib.sha256()
        arrays: list[dict] = []
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as bundle:
                for name in sorted(bundle.files):
                    arrays.append(digest_array(digest, name, bundle[name]))
        else:
            arr = np.load(path, allow_pickle=False)
            arrays.append(digest_array(digest, path.stem, arr))
        info["digest"] = digest.hexdigest()
        info["arrays"] = arrays
    except Exception as exc:
        info["digest"] = None
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _collect_array_digests(manifest: Mapping, *, work_root: Path,
                           tmp_root: Path) -> dict[str, dict]:
    digests: dict[str, dict] = {}
    for entry in manifest.get("producers") or []:
        if not isinstance(entry, Mapping):
            continue
        for output in entry.get("outputs") or []:
            if not isinstance(output, str):
                continue
            if not output.endswith((".npz", ".npy")):
                continue
            if output.startswith(("bench/", "assets/")):
                base = work_root
            else:
                base = tmp_root
            candidate = base / output
            if candidate.is_file():
                digests[output] = _array_digest(candidate)
    return digests


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _compare_report(manifest: Mapping, report: Mapping) -> dict:
    expected_hypotheses = manifest.get("expected", {}).get("hypotheses") or {}
    tolerances = (manifest.get("tolerances") or {}).get("abs_mean_tol") or {}
    aggregates = report.get("aggregates") or {}
    hypotheses_report = report.get("hypotheses") or {}
    comparisons: dict[str, Any] = {}
    for h in HYPOTHESES:
        exp = expected_hypotheses.get(h) or {}
        aggregate_key = exp.get("aggregate_key") or _DEFAULT_AGGREGATE_KEYS[h]
        agg = aggregates.get(aggregate_key)
        if agg is None and aggregate_key != h:
            agg = aggregates.get(h)
        if not isinstance(agg, Mapping):
            raise _BlockedError(
                f"report missing aggregate {aggregate_key!r} for {h}")
        ci = agg.get("seed_t_ci95") or {}
        mean = ci.get("mean") if isinstance(ci, Mapping) else None
        low = ci.get("low") if isinstance(ci, Mapping) else None
        high = ci.get("high") if isinstance(ci, Mapping) else None
        exp_mean = exp.get("mean")
        tol = tolerances.get(h)
        if not (_is_number(mean) and _is_number(exp_mean) and _is_number(tol)):
            raise _BlockedError(
                f"report/manifest mean or tolerance for {h} is not numeric: "
                f"mean={mean!r} expected={exp_mean!r} tol={tol!r}")
        hyp_entry = hypotheses_report.get(h)
        if isinstance(hyp_entry, Mapping) and "supported" in hyp_entry:
            actual_supported = hyp_entry.get("supported")
        elif "supported" in agg:
            actual_supported = agg.get("supported")
        else:
            raise _BlockedError(f"report missing hypotheses.{h}.supported")
        exp_supported = exp.get("supported")
        ci_overlap = None
        if _is_number(low) and _is_number(high) \
                and _is_number(exp.get("ci95_low")) and _is_number(exp.get("ci95_high")):
            ci_overlap = bool(
                float(low) <= float(exp["ci95_high"])
                and float(exp["ci95_low"]) <= float(high))
        abs_diff = abs(float(mean) - float(exp_mean))
        comparisons[h] = {
            "aggregate_key": aggregate_key,
            "expected_mean": exp_mean,
            "actual_mean": mean,
            "abs_diff": abs_diff,
            "tolerance": tol,
            "within_tolerance": abs_diff <= float(tol),
            "ci95": [low, high],
            "expected_ci95": [exp.get("ci95_low"), exp.get("ci95_high")],
            "ci_overlap": ci_overlap,
            "expected_supported": exp_supported,
            "actual_supported": actual_supported,
            "supported_match": actual_supported == exp_supported,
        }
    return comparisons


def _prestage_plan(manifest: Mapping, tmp_root: Path) -> list[dict]:
    """Concrete pre-stage steps from the manifest's pinned HF entries."""
    hf = manifest.get("hf") or {}
    plan: list[dict] = []
    for entry in manifest.get("producers") or []:
        if not isinstance(entry, Mapping):
            continue
        pid = entry.get("id")
        if pid not in PRESTAGE_MODELS:
            continue
        model = PRESTAGE_MODELS[pid]
        model_entry = hf.get(model) or {}
        files_map = model_entry.get("files") or {}
        cache_dir = PRESTAGE_CACHE_DIRS[model]
        files = []
        for filename, file_entry in files_map.items():
            if not isinstance(file_entry, Mapping) or "url" not in file_entry:
                continue
            files.append({
                "name": filename,
                "url": file_entry["url"],
                "sha256": file_entry.get("sha256"),
                "size": file_entry.get("size"),
                "dest": str(tmp_root / cache_dir / filename),
            })
        plan.append({"id": pid, "model": model, "cache_dir": cache_dir,
                     "files": files, "outputs": list(entry.get("outputs") or [])})
    return plan


def _resolve_argv(command: Any, *, jko_dir: Path, stego_dir: Path,
                  tmp_root: Path) -> list[str]:
    if isinstance(command, list):
        parts = [str(p) for p in command]
    else:
        parts = shlex.split(str(command))
    replacements = {
        "<jko>": str(jko_dir),
        "<stego>": str(stego_dir),
        "<tmp_root>": str(tmp_root),
    }
    resolved = []
    for part in parts:
        for placeholder, value in replacements.items():
            part = part.replace(placeholder, value)
        resolved.append(part)
    return resolved


def _write_result(result: dict, result_path: Path) -> None:
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8")


def run_cleanroom(
    *,
    manifest_path: Path,
    work_root: Path,
    tmp_root: Path,
    jko_dir: Path,
    hub_root: Optional[Path] = None,
    stego_dir: Optional[Path] = None,
    keep_workdir: bool = False,
    dry_run: bool = False,
    command_runner=None,
    download_file=None,
    json_out: Optional[Path] = None,
) -> dict:
    """Run (or, with ``dry_run``, only plan) the isolated C44 clean room.

    Returns a dict with ``verdict`` in
    ``confirmed | partial | did_not_reproduce | blocked``, always
    ``evidence_class="internal_self_reported"``, the result/report path,
    per-hypothesis ``comparisons``, per-cache ``array_digests`` and the
    ordered ``commands`` (executed or, for dry-run, planned).
    """
    manifest_path = Path(manifest_path).resolve()
    work_root = Path(work_root).resolve()
    tmp_root = Path(tmp_root).resolve()
    jko_dir = Path(jko_dir).resolve()
    hub_root = Path(hub_root).resolve() if hub_root is not None \
        else manifest_path.parents[2]
    stego_dir = Path(stego_dir).resolve() if stego_dir is not None \
        else (work_root.parent / "neuralese-stego-sspj").resolve()
    runner = command_runner if command_runner is not None else _default_command_runner
    downloader = download_file if download_file is not None else _download_and_verify
    json_out_path = Path(json_out).resolve() if json_out is not None else None
    default_result_path = (work_root / "c44_cleanroom_result.json").resolve()
    result_path = json_out_path if json_out_path is not None else default_result_path

    result: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": _now_utc(),
        "verdict": "blocked",
        "evidence_class": EVIDENCE_CLASS,
        "dry_run": bool(dry_run),
        "manifest_path": str(manifest_path),
        "hub_root": str(hub_root),
        "work_root": str(work_root),
        "tmp_root": str(tmp_root),
        "jko_dir": str(jko_dir),
        "stego_dir": str(stego_dir),
        "report_path": str(result_path),
        "result_path": str(result_path),
        "c44_report_path": None,
        "comparisons": {},
        "array_digests": {},
        "tmp_cache_dirs_pre_run": {},
        "commands": [],
        "errors": [],
        "error": None,
    }
    # Set by the refusal block when an explicit json_out destination is
    # itself refused (inside the hub or overlapping another root): the
    # result must then NOT be written there.
    suppress_json_write = False

    def finish(*, materialized: bool) -> dict:
        # Record digests for whatever caches exist before any cleanup.
        manifest_obj = result.get("_manifest")
        if materialized and isinstance(manifest_obj, Mapping):
            try:
                result["array_digests"] = _collect_array_digests(
                    manifest_obj, work_root=work_root, tmp_root=tmp_root)
            except Exception:
                pass
        result.pop("_manifest", None)
        # Write the result JSON (explicit path always; default path only
        # for executed runs, never for refusals/dry-runs that must not
        # create the work_root).
        wrote_path: Optional[Path] = None
        if json_out_path is not None and not suppress_json_write:
            _write_result(result, json_out_path)
            wrote_path = json_out_path
        elif materialized:
            _write_result(result, default_result_path)
            wrote_path = default_result_path
        if materialized and not keep_workdir:
            shutil.rmtree(work_root, ignore_errors=True)
            if wrote_path is not None and _is_within(wrote_path, work_root):
                # Keep a result written inside the checkout discoverable
                # after the checkout itself is removed.
                _write_result(result, wrote_path)
        return result

    def blocked(reason: str, *, materialized: bool = False) -> dict:
        result["verdict"] = "blocked"
        result["error"] = reason
        result["errors"].append(reason)
        return finish(materialized=materialized)

    # --- hard refusals (zero commands executed) ------------------------------
    # Record pre-run state of the causal cache dirs: they must be absent or
    # empty at start, otherwise a stale .npz from a prior run could satisfy
    # a producer's output check without being produced in this run (I4).
    pre_run_cache_dirs: dict[str, dict] = {}
    for dirname in TMP_LAYOUT_DIRS:
        if dirname.startswith("causal_relay_") and dirname.endswith("_cache"):
            cache_dir = tmp_root / dirname
            present = cache_dir.is_dir()
            entries = sum(1 for _ in cache_dir.iterdir()) if present else 0
            pre_run_cache_dirs[dirname] = {
                "present": present, "empty": entries == 0, "entries": entries,
            }
    result["tmp_cache_dirs_pre_run"] = pre_run_cache_dirs

    refusal_reasons: list[str] = []
    if not manifest_path.is_file():
        refusal_reasons.append(f"manifest not found: {manifest_path}")
    if not hub_root.is_dir():
        refusal_reasons.append(f"hub_root not found: {hub_root}")
    for dirname, info in pre_run_cache_dirs.items():
        if info["entries"]:
            refusal_reasons.append(
                f"tmp_root causal cache {tmp_root / dirname} is non-empty "
                f"({info['entries']} entr{'y' if info['entries'] == 1 else 'ies'}); "
                f"refusing to reuse stale cache outputs")
    # Pairwise disjointness: destinations (work/tmp/jko/stego and an
    # explicitly given json_out) must never lie inside the author hub
    # checkout or inside/equal/contain another destination root.  Clone
    # *sources* (siblings of the hub) are unaffected — only destinations.
    destinations = {
        "work_root": work_root,
        "tmp_root": tmp_root,
        "jko_dir": jko_dir,
        "stego_dir": stego_dir,
    }
    for name, dest in destinations.items():
        if _is_within(dest, hub_root) or _is_within(hub_root, dest):
            refusal_reasons.append(
                f"{name} {dest} overlaps the author hub checkout {hub_root}")
    dest_items = list(destinations.items())
    for idx, (name_a, path_a) in enumerate(dest_items):
        for name_b, path_b in dest_items[idx + 1:]:
            if _is_within(path_a, path_b) or _is_within(path_b, path_a):
                refusal_reasons.append(
                    f"{name_a} {path_a} and {name_b} {path_b} overlap")
    if json_out_path is not None:
        json_out_refused = False
        if _is_within(json_out_path, hub_root) \
                or _is_within(hub_root, json_out_path):
            refusal_reasons.append(
                f"json_out {json_out_path} overlaps the author hub checkout {hub_root}")
            json_out_refused = True
        for name, dest in destinations.items():
            if _is_within(json_out_path, dest) or _is_within(dest, json_out_path):
                refusal_reasons.append(
                    f"json_out {json_out_path} overlaps {name} {dest}")
                json_out_refused = True
        if json_out_refused:
            suppress_json_write = True
    author_tmp = Path(
        os.environ.get("TMPDIR") or tempfile.gettempdir()).resolve()
    if tmp_root == author_tmp:
        refusal_reasons.append(
            f"tmp_root {tmp_root} is the author TMPDIR itself")
    if author_tmp.is_dir():
        author_caches = sorted(author_tmp.glob("causal_relay_*_cache"))
        ckpt = author_tmp / "causal_relay_21_ckpt"
        if ckpt.exists() and ckpt not in author_caches:
            author_caches.append(ckpt)
        for cache in author_caches:
            cache = cache.resolve()
            if tmp_root == cache or _is_within(tmp_root, cache) \
                    or _is_within(cache, tmp_root):
                refusal_reasons.append(
                    f"tmp_root {tmp_root} overlaps existing author cache {cache}")
                break
    if work_root.exists() and not work_root.is_dir():
        refusal_reasons.append(f"work_root exists and is not a directory: {work_root}")
    prior_report = work_root / "bench" / "causal_relay_21_report.json"
    if prior_report.is_file():
        refusal_reasons.append(
            f"work_root contains a prior C44 report {prior_report}; "
            f"refusing to reuse it (stale-output risk)")
    elif work_root.is_dir() and any(work_root.iterdir()) and not keep_workdir:
        refusal_reasons.append(
            f"work_root {work_root} already exists and is non-empty "
            f"(pass --keep to reuse it)")
    if refusal_reasons:
        return blocked("; ".join(refusal_reasons))

    # --- load manifest ---------------------------------------------------------
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return blocked(f"manifest: cannot load {manifest_path}: {exc}")
    if not isinstance(manifest, Mapping):
        return blocked("manifest: expected a JSON object")
    result["_manifest"] = manifest
    result["claim"] = manifest.get("claim") or "C44"
    result["study_id"] = manifest.get("study_id")
    result["hub_ref"] = manifest.get("hub_ref")
    result["jko_ref"] = manifest.get("jko_ref")
    stego_ref = _stego_ref(manifest, hub_root)
    result["stego_ref"] = stego_ref
    env_overrides = {"TMPDIR": str(tmp_root), "NEURALESE_JKO_DIR": str(jko_dir)}

    # --- dry-run plan ------------------------------------------------------------
    prestage_plan = _prestage_plan(manifest, tmp_root)
    prestage_by_id = {item["id"]: item for item in prestage_plan}
    planned: list[dict] = []
    for entry in manifest.get("producers") or []:
        if not isinstance(entry, Mapping):
            continue
        pid = entry.get("id")
        if pid in PRESTAGE_MODELS:
            item = prestage_by_id.get(pid)
            steps = []
            if item:
                for f in item["files"]:
                    steps.append(
                        f"download {f['url']} -> {f['dest']} "
                        f"(sha256={f['sha256']} size={f['size']}) and verify sha256/size")
            command_text = "; ".join(steps) if steps else str(entry.get("command"))
            planned.append({
                "id": pid, "kind": "prestage", "argv": None,
                "command": command_text, "cwd": str(work_root),
                "env": dict(env_overrides),
                "timeout": PRODUCER_TIMEOUTS.get(str(pid), DEFAULT_TIMEOUT),
                "returncode": None, "executed": False,
                "outputs": list(entry.get("outputs") or []),
                "files": [
                    {"name": f["name"], "url": f["url"], "dest": f["dest"],
                     "sha256": f["sha256"], "size": f["size"]}
                    for f in (item["files"] if item else [])
                ],
            })
        else:
            argv = _resolve_argv(entry.get("command"), jko_dir=jko_dir,
                                 stego_dir=stego_dir, tmp_root=tmp_root)
            planned.append({
                "id": pid, "kind": "command", "argv": argv,
                "command": shlex.join(argv), "cwd": str(work_root),
                "env": dict(env_overrides),
                "timeout": PRODUCER_TIMEOUTS.get(str(pid), DEFAULT_TIMEOUT),
                "returncode": None, "executed": False,
                "outputs": list(entry.get("outputs") or []),
            })

    if dry_run:
        result["commands"] = planned
        result["blocked_reason"] = "dry_run: plan only, nothing executed"
        print("C44 clean-room dry-run (nothing will be executed):", flush=True)
        for entry in planned:
            print(f"{entry['id']}: {entry['command']}", flush=True)
        return finish(materialized=False)

    if not isinstance(manifest.get("hub_ref"), str) \
            or not _HEX40.match(manifest.get("hub_ref") or ""):
        return blocked(f"hub_ref is not a full 40-hex commit: {manifest.get('hub_ref')!r}")
    if not isinstance(manifest.get("jko_ref"), str) \
            or not _HEX40.match(manifest.get("jko_ref") or ""):
        return blocked(f"jko_ref is not a full 40-hex commit: {manifest.get('jko_ref')!r}")
    if not stego_ref or not _HEX40.match(stego_ref):
        return blocked(
            "stego ref (neuralese-stego-sspj) not pinned in manifest/baseline; "
            "bootstrap_cache.py needs it")

    # --- executed run ------------------------------------------------------------
    iso_env = _isolated_env(tmp_root, jko_dir)
    materialized = False
    try:
        # tmp_root must exist before any git subprocess runs under it.
        tmp_root.mkdir(parents=True, exist_ok=True)
        for dirname in TMP_LAYOUT_DIRS:
            (tmp_root / dirname).mkdir(parents=True, exist_ok=True)

        _materialize_checkout(hub_root, str(manifest["hub_ref"]), work_root,
                                env=iso_env)
        materialized = True

        verify_pack = _load_verify_pack()
        pack_validation = verify_pack(manifest, hub_root=work_root)
        result["pack_validation"] = pack_validation
        if pack_validation.get("verdict") != "pass":
            errors = pack_validation.get("errors") or ["unknown"]
            raise _BlockedError(
                "pack validation failed against temp checkout: "
                + "; ".join(str(e) for e in errors[:10]))

        _ensure_pinned_clone(
            jko_dir, str(manifest["jko_ref"]),
            _sibling_sources(hub_root, "jko-neuralese", "jko-neuralese"),
            "jko-neuralese", env=iso_env, forbidden_root=hub_root)
        _ensure_pinned_clone(
            stego_dir, str(stego_ref),
            _sibling_sources(hub_root, "neuralese-stego-sspj", "neuralese-stego-sspj"),
            "neuralese-stego-sspj", env=iso_env, forbidden_root=hub_root)

        # Pre-stage pinned HF files (manifest URLs only), verifying SHA-256
        # + size before use so ensure_cached never downloads resolve/main.
        for item in prestage_plan:
            files_info = []
            for f in item["files"]:
                dest = Path(f["dest"])
                dest.parent.mkdir(parents=True, exist_ok=True)
                downloaded = False
                if dest.is_file():
                    actual_size = dest.stat().st_size
                    actual_sha = _sha256_file(dest)
                    if actual_size != f["size"] or actual_sha != f["sha256"]:
                        raise _BlockedError(
                            f"prestage sha256/size mismatch for {dest}: "
                            f"size={actual_size} sha256={actual_sha} "
                            f"(expected size={f['size']} sha256={f['sha256']}); "
                            f"refusing to reuse or overwrite it")
                else:
                    downloader(str(f["url"]), dest, str(f["sha256"]), int(f["size"]))
                    downloaded = True
                    actual_size = dest.stat().st_size if dest.is_file() else None
                    actual_sha = _sha256_file(dest) if dest.is_file() else None
                    if actual_size != f["size"] or actual_sha != f["sha256"]:
                        raise _BlockedError(
                            f"prestage download failed verification for {dest}: "
                            f"size={actual_size} sha256={actual_sha} "
                            f"(expected size={f['size']} sha256={f['sha256']})")
                files_info.append({
                    "name": f["name"], "url": f["url"], "dest": str(dest),
                    "sha256": f["sha256"], "size": f["size"],
                    "verified": True, "downloaded": downloaded,
                })
            result["commands"].append({
                "id": item["id"], "kind": "prestage", "argv": None,
                "command": "; ".join(
                    f"download {f['url']} -> {f['dest']} "
                    f"(sha256={f['sha256']} size={f['size']}) and verify sha256/size"
                    for f in item["files"]),
                "cwd": str(work_root), "env": dict(env_overrides),
                "timeout": PRODUCER_TIMEOUTS.get(item["id"], DEFAULT_TIMEOUT),
                "returncode": 0, "executed": True,
                "outputs": item["outputs"], "files": files_info,
            })

        # Producer chain from the manifest (pre-stage steps already done).
        env = {**iso_env, "PYTHONUNBUFFERED": "1"}
        for entry in manifest.get("producers") or []:
            if not isinstance(entry, Mapping):
                continue
            pid = str(entry.get("id"))
            if pid in PRESTAGE_MODELS:
                continue
            argv = _resolve_argv(entry.get("command"), jko_dir=jko_dir,
                                 stego_dir=stego_dir, tmp_root=tmp_root)
            timeout = PRODUCER_TIMEOUTS.get(pid, DEFAULT_TIMEOUT)
            record: dict[str, Any] = {
                "id": pid, "kind": "command", "argv": argv,
                "command": shlex.join(argv), "cwd": str(work_root),
                "env": dict(env_overrides), "timeout": timeout,
                "returncode": None, "executed": True,
                "outputs": list(entry.get("outputs") or []),
                "stdout_tail": "", "stderr_tail": "",
            }
            result["commands"].append(record)
            started = time.time()
            try:
                proc = runner(argv, cwd=work_root, env=env, timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                record["stdout_tail"] = _tail(getattr(exc, "stdout", ""))
                record["stderr_tail"] = _tail(getattr(exc, "stderr", ""))
                raise _BlockedError(
                    f"producer {pid} timed out after {timeout}s")
            except _BlockedError:
                raise
            except Exception as exc:
                record["stderr_tail"] = _tail(f"{type(exc).__name__}: {exc}")
                raise _BlockedError(f"producer {pid} failed to run: {exc}")
            record["elapsed_seconds"] = round(time.time() - started, 3)
            record["returncode"] = getattr(proc, "returncode", None)
            record["stdout_tail"] = _tail(getattr(proc, "stdout", ""))
            record["stderr_tail"] = _tail(getattr(proc, "stderr", ""))
            if record["returncode"] != 0:
                raise _BlockedError(
                    f"producer {pid} exited with code {record['returncode']}; "
                    f"stdout tail: {record['stdout_tail'][-500:]!r} "
                    f"stderr tail: {record['stderr_tail'][-500:]!r}")
            for output in record["outputs"]:
                base = work_root if output.startswith(("bench/", "assets/")) else tmp_root
                if not (base / output).is_file():
                    raise _BlockedError(
                        f"producer {pid} exited 0 but did not produce {output}")

        c44_report = work_root / "bench" / "causal_relay_21_report.json"
        result["c44_report_path"] = str(c44_report)
        if not c44_report.is_file():
            raise _BlockedError(f"runner did not write report {c44_report}")
        try:
            report = json.loads(c44_report.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise _BlockedError(f"cannot parse runner report {c44_report}: {exc}")
        if not isinstance(report, Mapping):
            raise _BlockedError("runner report: expected a JSON object")

        try:
            result["verify_pack_report"] = verify_pack(
                manifest, hub_root=work_root, report_path=c44_report)
        except Exception as exc:
            result["verify_pack_report"] = {
                "verdict": "error", "errors": [str(exc)], "warnings": [],
                "evidence_class": EVIDENCE_CLASS,
            }

        comparisons = _compare_report(manifest, report)
        result["comparisons"] = comparisons
        # Verdict mapping (fail-closed): a supported-flag mismatch is
        # did_not_reproduce; otherwise any H mean outside tolerance is
        # partial; otherwise confirmed additionally requires Task 2's
        # verify_pack(report) to pass outright — any other failure there
        # (CI non-overlap, signature/seeds/threshold/positive-seed checks,
        # or a validator error) downgrades to partial, never confirmed.
        verify_report_verdict = (
            (result.get("verify_pack_report") or {}).get("verdict"))
        if any(not c["supported_match"] for c in comparisons.values()):
            result["verdict"] = "did_not_reproduce"
        elif any(not c["within_tolerance"] for c in comparisons.values()):
            result["verdict"] = "partial"
        elif verify_report_verdict != "pass":
            result["verdict"] = "partial"
        else:
            result["verdict"] = "confirmed"
        result["finished_at"] = _now_utc()
        return finish(materialized=True)
    except _BlockedError as exc:
        return blocked(str(exc), materialized=materialized)
    except Exception as exc:  # fail closed with the error recorded
        return blocked(f"{type(exc).__name__}: {exc}", materialized=materialized)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run (or dry-run) the isolated C44 clean-room pack.")
    parser.add_argument("--manifest", required=True, help="Path to repro/c44/manifest.json")
    parser.add_argument("--hub-root", default=None,
                        help="Hub checkout root (default: manifest parents[2])")
    parser.add_argument("--work-root", required=True,
                        help="Temp checkout dir (git archive of hub_ref)")
    parser.add_argument("--tmp-root", required=True,
                        help="Isolated TMPDIR for all producer/runner subprocesses")
    parser.add_argument("--jko-dir", required=True,
                        help="Where to clone/checkout the pinned jko-neuralese")
    parser.add_argument("--stego-dir", default=None,
                        help="Where to clone/checkout pinned neuralese-stego-sspj "
                             "(default: sibling <work-root-parent>/neuralese-stego-sspj)")
    parser.add_argument("--keep", action="store_true",
                        help="Keep work_root after the run (and allow reusing a "
                             "pre-existing non-empty work_root)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the ordered producer commands and execute nothing")
    parser.add_argument("--json-out", default=None,
                        help="Result JSON path (default: <work-root>/c44_cleanroom_result.json)")
    args = parser.parse_args(argv)

    result = run_cleanroom(
        manifest_path=Path(args.manifest),
        work_root=Path(args.work_root),
        tmp_root=Path(args.tmp_root),
        jko_dir=Path(args.jko_dir),
        hub_root=Path(args.hub_root) if args.hub_root else None,
        stego_dir=Path(args.stego_dir) if args.stego_dir else None,
        keep_workdir=bool(args.keep),
        dry_run=bool(args.dry_run),
        json_out=Path(args.json_out) if args.json_out else None,
    )
    if args.dry_run:
        print(f"dry-run: {len(result['commands'])} producer commands planned; "
              "nothing executed", flush=True)
        return 0
    print(
        f"C44 clean-room verdict: {result['verdict']} "
        f"(evidence_class={result['evidence_class']}); "
        f"result: {result['result_path']}",
        flush=True)
    if result.get("error"):
        print(f"error: {result['error']}", flush=True)
    return {
        "confirmed": 0,
        "partial": 1,
        "did_not_reproduce": 1,
        "blocked": 2,
    }.get(result["verdict"], 2)


if __name__ == "__main__":
    sys.exit(main())
