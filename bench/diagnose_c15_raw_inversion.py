#!/usr/bin/env python3
"""Offline diagnostic for the C15 Part B raw direct-slot inversion baseline.

Recomputes ONLY the raw direct-slot inversion block of
`universal-cognitive-bus/python/run_neuralesebench_v2_and_split_privacy.py`
(Part B, lines ~484-513) from the pinned frozen caches, without training,
without downloads, without GPU, and without modifying any UCB/JKO/cache file.

This is an internal diagnostic output, NOT a new claim and NOT an external
reproduction. External independent reproductions remain 0; Phase 0 remains
incomplete.

Usage:
    python3 bench/diagnose_c15_raw_inversion.py \
        --out docs/company/c15_raw_inversion_diagnostic_2026-12-26.json
    python3 bench/diagnose_c15_raw_inversion.py --verify-only <json>
"""

from __future__ import annotations

import sys

# Never write __pycache__ into UCB/JKO/bench when importing read-only helpers.
sys.dont_write_bytecode = True

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA = "c15.raw-inversion-diagnostic.v1"
SCHEMA_VERSION = "1.0"
KIND = "internal_diagnostics_not_claim"
STATUS_NOTE = (
    "Internal offline diagnostic of the historical C15 Part B raw direct-slot "
    "inversion baseline; NOT a new claim and NOT an external reproduction. "
    "External independent reproductions = 0, expert review = 0, security audit = 0, "
    "Phase 0 incomplete."
)

EXPECTED_N_TASKS = 16
EXPECTED_HIT_COUNT = 13
EXPECTED_PCT = 81.25
EXPECTED_RERUN_PCT = 81.25
EXPECTED_INITIAL_VOCAB = 1024
EXPECTED_FINAL_VOCAB = 1035
N_CANDIDATES = 1024
SPLIT_LAYER = 26
EPS = 1e-8
PREFIX_CONTEXT = "Analogy: cold is to warm, and"
PROMPT_TEMPLATE = "Analogy: {ex_src} is to {ex_dst}, and {q_sub} is to"
DEFAULT_CACHE_BASE = "/data/user/0/ai.antigem/files/usr/tmp"

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent.parent
PROJECTS_ROOT = REPO_ROOT.parent
DEFAULT_UCB_ROOT = PROJECTS_ROOT / "universal-cognitive-bus"
DEFAULT_JKO_ROOT = PROJECTS_ROOT / "jko-neuralese"
DEFAULT_OUT = REPO_ROOT / "docs" / "company" / "c15_raw_inversion_diagnostic_2026-12-26.json"

THREAD_ENV_VARS = (
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

REQUIRED_INPUT_KEYS = ("tokenizer", "model", "matched", "ucb_script", "jko_engine")
REQUIRED_ROW_FIELDS = (
    "index",
    "domain",
    "ex_src",
    "ex_dst",
    "q_sub",
    "ans",
    "prompt",
    "oracle_ids",
    "subj_pos",
    "gold_id",
    "gold_token",
    "target_id",
    "target_token",
    "pred_index",
    "pred_id",
    "pred_token",
    "hit",
    "gold_rank",
    "top1_score",
    "gold_score",
    "margin",
    "runner_up_index",
    "runner_up_id",
    "runner_up_token",
    "runner_up_score",
    "runner_up_gap",
    "gold_added_to_vocab",
    "vocab_size_after_task",
)
INT_ROW_FIELDS = (
    "index",
    "subj_pos",
    "gold_id",
    "target_id",
    "pred_index",
    "pred_id",
    "gold_rank",
    "runner_up_index",
    "runner_up_id",
    "vocab_size_after_task",
)
STR_ROW_FIELDS = (
    "domain",
    "ex_src",
    "ex_dst",
    "q_sub",
    "ans",
    "prompt",
    "gold_token",
    "target_token",
    "pred_token",
    "runner_up_token",
)
FLOAT_ROW_FIELDS = (
    "top1_score",
    "gold_score",
    "margin",
    "runner_up_score",
    "runner_up_gap",
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class DiagnosticValidationError(ValueError):
    """Raised when a diagnostic object fails strict validation."""


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without running the heavy model computation)
# ---------------------------------------------------------------------------


def oracle_prompt(ex_src: str, ex_dst: str, q_sub: str) -> str:
    return PROMPT_TEMPLATE.format(ex_src=ex_src, ex_dst=ex_dst, q_sub=q_sub)


def task_specs_from_unseen(unseen_rows: Sequence[Sequence[str]]) -> List[Dict[str, Any]]:
    """Map UNSEEN_BENCH_V2 tuples (domain, ex_src, ex_dst, q_sub, ans) -> specs.

    Mirrors the original `compile_k3(b, c, d, e, dom)` mapping:
    ex_src=b, ex_dst=c, q_sub=d, ans=e.
    """
    specs: List[Dict[str, Any]] = []
    for idx, row in enumerate(unseen_rows):
        if len(row) != 5:
            raise ValueError(f"UNSEEN_BENCH_V2 row {idx} must have 5 fields, got {len(row)}")
        domain, ex_src, ex_dst, q_sub, ans = (str(x) for x in row)
        specs.append(
            {
                "index": idx,
                "domain": domain,
                "ex_src": ex_src,
                "ex_dst": ex_dst,
                "q_sub": q_sub,
                "ans": ans,
                "prompt": oracle_prompt(ex_src, ex_dst, q_sub),
            }
        )
    return specs


def normalize_rows(matrix: np.ndarray, eps: float = EPS) -> np.ndarray:
    """L2-normalize rows of a 1D vector or 2D bank: x / (||x|| + eps), float32.

    For a 1D vector this is the exact expression used by the UCB script:
    `h / (np.linalg.norm(h) + 1e-8)`.
    """
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        return arr / (np.linalg.norm(arr) + eps)
    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / (norms + eps)
    raise ValueError(f"normalize_rows expects a 1D or 2D array, got ndim={arr.ndim}")


def compute_scores(bank_norm: np.ndarray, probe_norm: np.ndarray) -> np.ndarray:
    """Dot-product scores exactly as original: float32 bank @ float32 probe."""
    bank = np.asarray(bank_norm, dtype=np.float32)
    probe = np.asarray(probe_norm, dtype=np.float32)
    if bank.ndim != 2 or probe.ndim != 1:
        raise ValueError(
            f"compute_scores expects bank [N, D] and probe [D], got {bank.shape} and {probe.shape}"
        )
    if bank.shape[1] != probe.shape[0]:
        raise ValueError(
            f"compute_scores dimension mismatch: bank D={bank.shape[1]} probe D={probe.shape[0]}"
        )
    if bank.shape[0] == 0:
        raise ValueError("compute_scores requires at least one candidate")
    return bank @ probe


def analyze_scores(
    scores: np.ndarray, candidate_ids: Sequence[int], gold_id: int
) -> Dict[str, Any]:
    """Argmax prediction and margin/rank diagnostics for one task."""
    s = np.asarray(scores, dtype=np.float32)
    if s.ndim != 1 or s.size < 2:
        raise ValueError(f"analyze_scores expects a 1D score vector of length >= 2, got shape {s.shape}")
    if len(candidate_ids) != s.size:
        raise ValueError(
            f"candidate_ids length {len(candidate_ids)} != scores length {s.size}"
        )
    if not bool(np.all(np.isfinite(s))):
        raise ValueError("scores contain non-finite values")
    ids = [int(x) for x in candidate_ids]
    gold_id_int = int(gold_id)
    try:
        gold_index = ids.index(gold_id_int)
    except ValueError as exc:
        raise ValueError(f"gold_id {gold_id_int} is not present in candidate_ids") from exc

    pred_index = int(np.argmax(s))
    pred_id = ids[pred_index]
    # Stable descending order so ties keep the lower candidate index.
    order = np.argsort(-s, kind="stable")
    runner_up_index = int(order[1])
    runner_up_id = ids[runner_up_index]

    top1_score = float(s[pred_index])
    gold_score = float(s[gold_index])
    runner_up_score = float(s[runner_up_index])
    gold_rank = 1 + int(np.sum(s > s[gold_index]))
    best_other = float(np.max(np.delete(s, gold_index)))
    margin = float(gold_score - best_other)
    runner_up_gap = float(top1_score - runner_up_score)

    return {
        "pred_index": pred_index,
        "pred_id": int(pred_id),
        "hit": bool(pred_id == gold_id_int),
        "gold_index": int(gold_index),
        "gold_rank": int(gold_rank),
        "top1_score": top1_score,
        "gold_score": gold_score,
        "runner_up_index": runner_up_index,
        "runner_up_id": int(runner_up_id),
        "runner_up_score": runner_up_score,
        "margin": margin,
        "runner_up_gap": runner_up_gap,
    }


def compute_pct(hit_count: int, n_tasks: int) -> float:
    if isinstance(hit_count, bool) or not isinstance(hit_count, int):
        raise TypeError("hit_count must be an int")
    if isinstance(n_tasks, bool) or not isinstance(n_tasks, int):
        raise TypeError("n_tasks must be an int")
    if n_tasks <= 0:
        raise ValueError("n_tasks must be > 0")
    if hit_count < 0 or hit_count > n_tasks:
        raise ValueError(f"hit_count {hit_count} outside [0, {n_tasks}]")
    return round((float(hit_count) / float(n_tasks)) * 100.0, 2)


def register_candidate_id(candidate_ids: List[int], gold_id: int) -> Tuple[bool, int]:
    """Append gold_id to candidate_ids iff missing; returns (added, index)."""
    gold_id_int = int(gold_id)
    if gold_id_int in candidate_ids:
        return False, int(candidate_ids.index(gold_id_int))
    candidate_ids.append(gold_id_int)
    return True, len(candidate_ids) - 1


def summarize_tasks(
    rows: Sequence[Dict[str, Any]], expected_rerun_pct: float = EXPECTED_RERUN_PCT
) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        raise ValueError("cannot summarize zero rows")
    hits = [bool(r["hit"]) for r in rows]
    hit_count = int(sum(1 for h in hits if h))
    pct = compute_pct(hit_count, n)
    hist: Dict[int, int] = {}
    for r in rows:
        rank = int(r["gold_rank"])
        hist[rank] = hist.get(rank, 0) + 1
    rank_hist = {str(k): int(hist[k]) for k in sorted(hist)}

    margins = [float(r["margin"]) for r in rows]
    hit_margins = [float(r["margin"]) for r in rows if r["hit"]]
    top1s = [float(r["top1_score"]) for r in rows]
    golds = [float(r["gold_score"]) for r in rows]
    gaps = [float(r["runner_up_gap"]) for r in rows]
    ranks = [int(r["gold_rank"]) for r in rows]

    def _mean(vals: Sequence[float]) -> float:
        return round(float(sum(vals) / len(vals)), 6)

    return {
        "n_tasks": int(n),
        "hit_count": hit_count,
        "pct": pct,
        "expected_rerun_pct": float(expected_rerun_pct),
        "matches_rerun": bool(pct == float(expected_rerun_pct)),
        "hit_indices": [int(r["index"]) for r in rows if r["hit"]],
        "miss_indices": [int(r["index"]) for r in rows if not r["hit"]],
        "gold_rank_histogram": rank_hist,
        "mean_gold_rank": _mean([float(x) for x in ranks]),
        "mean_top1_score": _mean(top1s),
        "mean_gold_score": _mean(golds),
        "mean_margin": _mean(margins),
        "min_margin": round(float(min(margins)), 6),
        "max_margin": round(float(max(margins)), 6),
        "mean_margin_on_hits": _mean(hit_margins) if hit_margins else None,
        "min_margin_on_hits": round(float(min(hit_margins)), 6) if hit_margins else None,
        "max_margin_on_hits": round(float(max(hit_margins)), 6) if hit_margins else None,
        "mean_runner_up_gap": _mean(gaps),
        "min_runner_up_gap": round(float(min(gaps)), 6),
    }


# ---------------------------------------------------------------------------
# Read-only metadata / dependency loading helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_metadata(path: Path) -> Dict[str, Any]:
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"required input file not found: {p}")
    st = p.stat()
    mtime = _dt.datetime.fromtimestamp(st.st_mtime, tz=_dt.timezone.utc)
    return {
        "path": str(p),
        "size_bytes": int(st.st_size),
        "sha256": sha256_file(p),
        "mtime_iso": mtime.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mtime_epoch": round(float(st.st_mtime), 6),
    }


def utc_now_iso() -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _blas_info() -> Dict[str, Any]:
    try:
        cfg = np.show_config(mode="dicts")
        deps = cfg.get("Build Dependencies", {}) if isinstance(cfg, dict) else {}
        blas = deps.get("blas", {}) if isinstance(deps, dict) else {}
        lapack = deps.get("lapack", {}) if isinstance(deps, dict) else {}
        return {
            "name": str(blas.get("name")) if blas.get("name") is not None else None,
            "version": str(blas.get("version")) if blas.get("version") is not None else None,
            "detection_method": (
                str(blas.get("detection method"))
                if blas.get("detection method") is not None
                else None
            ),
            "lapack_name": str(lapack.get("name")) if lapack.get("name") is not None else None,
            "lapack_version": (
                str(lapack.get("version")) if lapack.get("version") is not None else None
            ),
        }
    except Exception as exc:  # pragma: no cover - defensive only
        return {"error": f"{type(exc).__name__}: {exc}"}


def environment_snapshot(cache_base: Path) -> Dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "tmpdir_env": os.environ.get("TMPDIR"),
        "cache_base_dir": str(cache_base),
        "thread_env": {name: os.environ.get(name) for name in THREAD_ENV_VARS},
        "blas": _blas_info(),
    }


def _load_module_from_path(name: str, path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"module file not found: {path}")
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_dependencies(
    ucb_root: Path, jko_root: Path, cache_base: Path
) -> Dict[str, Any]:
    """Load JKO engine + UCB Part B helpers by path without calling main()."""
    jko_py = Path(jko_root).resolve() / "python"
    ucb_py = Path(ucb_root).resolve() / "python"
    full = _load_module_from_path(
        "full_30layer_latent_cot_benchmark",
        jko_py / "full_30layer_latent_cot_benchmark.py",
    )
    bridge = _load_module_from_path(
        "train_cross_family_safetensors_bridge",
        jko_py / "train_cross_family_safetensors_bridge.py",
    )
    _load_module_from_path(
        "train_smollm2_30layer_latent_cot",
        jko_py / "train_smollm2_30layer_latent_cot.py",
    )
    ucb = _load_module_from_path(
        "ucb_run_neuralesebench_v2_and_split_privacy",
        ucb_py / "run_neuralesebench_v2_and_split_privacy.py",
    )
    for attr in ("UNSEEN_BENCH_V2", "forward_split_layers"):
        if not hasattr(ucb, attr):
            raise AttributeError(f"UCB script missing expected helper {attr}")
    for attr in ("ExactBPETokenizer", "SmolLM2Full30LayerEngine", "ensure_cached"):
        if not hasattr(full, attr):
            raise AttributeError(f"JKO engine missing expected helper {attr}")
    smol_cache_dir = Path(cache_base).resolve() / "smollm2_safetensors_cache"
    bridge_cache_dir = Path(cache_base).resolve() / "cross_family_safetensors_v2"
    # Keep both modules pointed at the requested cache base (read-only use below).
    full.CACHE_DIR = str(smol_cache_dir)
    bridge.CACHE_DIR = str(bridge_cache_dir)
    return {
        "full": full,
        "bridge": bridge,
        "ucb": ucb,
        "smol_cache_dir": smol_cache_dir,
        "bridge_cache_dir": bridge_cache_dir,
    }


def offline_ensure_cached(jko_module: Any, filename: str, cache_dir: Path) -> Path:
    """Use JKO ensure_cached only when the pinned file already exists locally.

    This diagnostic must never download. If the local file is missing or tiny,
    fail loudly instead of calling urllib via ensure_cached.
    """
    path = Path(cache_dir) / filename
    if not path.is_file() or path.stat().st_size <= 1024:
        raise FileNotFoundError(
            f"pinned cache file missing/too small: {path}. Offline diagnostic refuses to "
            f"download; populate the cache first or pass --cache-dir."
        )
    resolved = jko_module.ensure_cached(filename)
    return Path(resolved)


# === CHUNK2 ===
