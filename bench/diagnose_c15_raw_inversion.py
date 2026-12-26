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


def _token_text(tok: Any, tid: int) -> str:
    tid_int = int(tid)
    if hasattr(tok, "decode_token"):
        text = str(tok.decode_token(tid_int))
    else:
        text = str(tok.id_to_tok.get(tid_int, "?")).replace("Ġ", " ")
    return text if text != "" else "?"


def _display_script_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def run_diagnostic(ucb_root: Path, jko_root: Path, cache_base: Path) -> Dict[str, Any]:
    t_start = time.perf_counter()
    ucb_root = Path(ucb_root).resolve()
    jko_root = Path(jko_root).resolve()
    cache_base = Path(cache_base).resolve()
    smol_cache_dir = cache_base / "smollm2_safetensors_cache"
    bridge_cache_dir = cache_base / "cross_family_safetensors_v2"

    script_path = Path(__file__).resolve()
    ucb_script_path = ucb_root / "python" / "run_neuralesebench_v2_and_split_privacy.py"
    jko_engine_path = jko_root / "python" / "full_30layer_latent_cot_benchmark.py"
    matched_path = bridge_cache_dir / "matched3_16384.json"
    tokenizer_path_expected = smol_cache_dir / "tokenizer.json"
    model_path_expected = smol_cache_dir / "model.safetensors"

    t_meta0 = time.perf_counter()
    script_meta = file_metadata(script_path)
    script_meta["path"] = _display_script_path(script_path)
    inputs = {
        "tokenizer": file_metadata(tokenizer_path_expected),
        "model": file_metadata(model_path_expected),
        "matched": file_metadata(matched_path),
        "ucb_script": file_metadata(ucb_script_path),
        "jko_engine": file_metadata(jko_engine_path),
    }
    t_meta = time.perf_counter() - t_meta0

    t_mod0 = time.perf_counter()
    deps = load_dependencies(ucb_root, jko_root, cache_base)
    full = deps["full"]
    ucb = deps["ucb"]
    t_mod = time.perf_counter() - t_mod0

    tokenizer_path = offline_ensure_cached(full, "tokenizer.json", smol_cache_dir)
    model_path = offline_ensure_cached(full, "model.safetensors", smol_cache_dir)

    t_load0 = time.perf_counter()
    tok = full.ExactBPETokenizer(str(tokenizer_path))
    engine = full.SmolLM2Full30LayerEngine(str(model_path))
    with open(matched_path, "r", encoding="utf-8") as f:
        matched = json.load(f)
    t_load = time.perf_counter() - t_load0

    if not isinstance(matched, list) or len(matched) < N_CANDIDATES:
        raise ValueError(
            f"matched table must be a list with >= {N_CANDIDATES} entries, got "
            f"{type(matched).__name__} len={len(matched) if isinstance(matched, list) else '?'}"
        )
    for idx_m in range(N_CANDIDATES):
        entry = matched[idx_m]
        if not isinstance(entry, (list, tuple)) or len(entry) < 4:
            raise ValueError(f"matched[{idx_m}] malformed: {entry!r}")

    # Part B raw direct-slot inversion setup, mirrored from the original UCB script.
    cand_tok_ids: List[int] = [int(m[3]) for m in matched[:N_CANDIDATES]]
    initial_vocab_count = len(cand_tok_ids)
    prefix_ids = tok.encode(PREFIX_CONTEXT)
    prefix_ctx_emb = engine.embed_tokens[prefix_ids].astype(np.float32)
    hidden_size = int(engine.hidden_size)

    t_bank0 = time.perf_counter()
    l_sp_bank = np.zeros((len(cand_tok_ids), hidden_size), dtype=np.float32)
    for idx_c, tid_c in enumerate(cand_tok_ids):
        e_seq = np.concatenate(
            [prefix_ctx_emb, engine.embed_tokens[[tid_c]].astype(np.float32)], axis=0
        )
        h_sp = ucb.forward_split_layers(engine, e_seq, 0, SPLIT_LAYER)[-1]
        l_sp_bank[idx_c] = normalize_rows(h_sp)
    t_bank = time.perf_counter() - t_bank0

    specs = task_specs_from_unseen(ucb.UNSEEN_BENCH_V2)
    rows: List[Dict[str, Any]] = []
    vocab_additions: List[Dict[str, Any]] = []

    t_eval0 = time.perf_counter()
    for spec in specs:
        oracle_ids = [int(x) for x in tok.encode(spec["prompt"])]
        if len(oracle_ids) < 4:
            raise ValueError(f"oracle prompt too short for {spec['prompt']!r}: {oracle_ids}")
        subj_pos = len(oracle_ids) - 3
        gold_id = int(oracle_ids[subj_pos])
        ans_ids = tok.encode(spec["ans"])
        if len(ans_ids) != 1:
            raise ValueError(f"Multi-token target {spec['ans']!r}: {ans_ids}")
        target_id = int(ans_ids[0])

        added, _gold_index = register_candidate_id(cand_tok_ids, gold_id)
        if added:
            e_seq = np.concatenate(
                [prefix_ctx_emb, engine.embed_tokens[[gold_id]].astype(np.float32)], axis=0
            )
            h_extra = ucb.forward_split_layers(engine, e_seq, 0, SPLIT_LAYER)[-1]
            h_extra_n = normalize_rows(h_extra)[None, :]
            l_sp_bank = np.concatenate([l_sp_bank, h_extra_n], axis=0)
            gold_token_for_add = _token_text(tok, gold_id)
            vocab_additions.append(
                {
                    "task_index": int(spec["index"]),
                    "token_id": int(gold_id),
                    "token": gold_token_for_add,
                }
            )

        oracle_emb = engine.embed_tokens[oracle_ids].astype(np.float32)
        h_edge = ucb.forward_split_layers(engine, oracle_emb, 0, SPLIT_LAYER)
        v_raw = normalize_rows(h_edge[subj_pos])
        scores = compute_scores(l_sp_bank, v_raw)
        res = analyze_scores(scores, cand_tok_ids, gold_id)

        row: Dict[str, Any] = {
            "index": int(spec["index"]),
            "domain": spec["domain"],
            "ex_src": spec["ex_src"],
            "ex_dst": spec["ex_dst"],
            "q_sub": spec["q_sub"],
            "ans": spec["ans"],
            "prompt": spec["prompt"],
            "oracle_ids": oracle_ids,
            "subj_pos": int(subj_pos),
            "gold_id": int(gold_id),
            "gold_token": _token_text(tok, gold_id),
            "target_id": int(target_id),
            "target_token": _token_text(tok, target_id),
            "pred_index": int(res["pred_index"]),
            "pred_id": int(res["pred_id"]),
            "pred_token": _token_text(tok, res["pred_id"]),
            "hit": bool(res["hit"]),
            "gold_rank": int(res["gold_rank"]),
            "top1_score": float(res["top1_score"]),
            "gold_score": float(res["gold_score"]),
            "margin": float(res["margin"]),
            "runner_up_index": int(res["runner_up_index"]),
            "runner_up_id": int(res["runner_up_id"]),
            "runner_up_token": _token_text(tok, res["runner_up_id"]),
            "runner_up_score": float(res["runner_up_score"]),
            "runner_up_gap": float(res["runner_up_gap"]),
            "gold_added_to_vocab": bool(added),
            "vocab_size_after_task": int(len(cand_tok_ids)),
        }
        rows.append(row)
    t_eval = time.perf_counter() - t_eval0

    final_vocab_count = len(cand_tok_ids)
    vocab_growth = int(final_vocab_count - initial_vocab_count)
    summary = summarize_tasks(rows, expected_rerun_pct=EXPECTED_RERUN_PCT)

    t_total = time.perf_counter() - t_start
    timings = {
        "input_metadata_seconds": round(t_meta, 3),
        "module_import_seconds": round(t_mod, 3),
        "tokenizer_and_model_load_seconds": round(t_load, 3),
        "bank_build_seconds": round(t_bank, 3),
        "task_eval_seconds": round(t_eval, 3),
        "total_computation_seconds": round(t_total, 3),
    }
    runtime_seconds = round(t_total, 3)

    method = {
        "description": (
            "Verbatim recomputation of the UCB Part B raw direct-slot inversion block "
            "(universal-cognitive-bus/python/run_neuralesebench_v2_and_split_privacy.py, "
            "lines ~484-513): build a normalized SmolLM2 L0..L25 last-token bank for "
            "candidate tokens from matched[:1024], then for each UNSEEN_BENCH_V2 task "
            "run the full-text oracle prompt through L0..L25, normalize h_edge[subj_pos], "
            "dot with the bank, and check whether argmax equals the gold subject token. "
            "No training, no downloads, no GPU, no scrubbed/cloud metrics."
        ),
        "source_script": "universal-cognitive-bus/python/run_neuralesebench_v2_and_split_privacy.py",
        "source_lines": "484-513 (Part B raw direct-slot inversion setup and hit check)",
        "prefix_context": PREFIX_CONTEXT,
        "prompt_template": PROMPT_TEMPLATE,
        "candidate_source": "matched3_16384.json matched[:1024] column 3 (SmolLM2 token id)",
        "edge_layers": [0, SPLIT_LAYER],
        "subject_position": "len(oracle_ids) - 3",
        "gold_subject": "oracle_ids[len(oracle_ids) - 3]",
        "bank_normalization": "float32 row / (L2_norm(row) + 1e-8)",
        "probe_normalization": "float32 h_edge[subj_pos] / (L2_norm(h_edge[subj_pos]) + 1e-8)",
        "score": "float32 dot product bank_norm @ v_raw (cosine similarity)",
        "prediction": "candidate_ids[int(np.argmax(scores))]",
        "hit": "pred_id == gold subject token id",
        "out_of_vocab_handling": (
            "If the gold subject token id is not in candidate_ids, append it and its "
            "normalized L0..L25 embedding bank row exactly as in the original script "
            "(done per task in UNSEEN_BENCH_V2 order; bank grows 1024 -> 1035)."
        ),
        "gold_rank_definition": "1 + number of candidates with score strictly greater than gold_score",
        "margin_definition": (
            "gold_score - max(score of candidates excluding gold); positive on a hit, "
            "negative on a miss, 0 on an exact tie"
        ),
        "runner_up_definition": (
            "second-best candidate overall by score (stable descending argsort); "
            "runner_up_gap = top1_score - runner_up_score"
        ),
        "single_pass": True,
        "computed_metrics": ["raw_l4_cloud_token_inversion_pct (direct-slot probe)"],
        "not_computed": [
            "scrubbed_l4_cloud_token_inversion_pct",
            "raw_split_l29 / scrubbed_split_l29 top-1/top-5 utility",
            "8-epoch multi-slot training (deliberately never run)",
        ],
    }

    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "status_note": STATUS_NOTE,
        "generated_at_utc": utc_now_iso(),
        "script": script_meta,
        "inputs": inputs,
        "runtime_seconds": runtime_seconds,
        "timings": timings,
        "environment": environment_snapshot(cache_base),
        "method": method,
        "initial_vocab_count": int(initial_vocab_count),
        "final_vocab_count": int(final_vocab_count),
        "expected_initial_vocab_count": int(EXPECTED_INITIAL_VOCAB),
        "expected_final_vocab_count": int(EXPECTED_FINAL_VOCAB),
        "vocab_growth": int(vocab_growth),
        "vocab_additions": vocab_additions,
        "summary": summary,
        "tasks": rows,
    }


# ---------------------------------------------------------------------------
# Strict validation (usable from CLI --verify-only and unit tests)
# ---------------------------------------------------------------------------


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and value != ""


def _finite_errors(obj: Any, path: str = "root") -> List[str]:
    errs: List[str] = []
    if obj is None or isinstance(obj, (str, bool)):
        return errs
    if isinstance(obj, int):
        return errs
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errs.append(f"{path}: non-finite float {obj!r}")
        return errs
    if isinstance(obj, list):
        for i, value in enumerate(obj):
            errs.extend(_finite_errors(value, f"{path}[{i}]"))
        return errs
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not isinstance(key, str):
                errs.append(f"{path}: non-string key {key!r}")
            errs.extend(_finite_errors(value, f"{path}.{key}"))
        return errs
    errs.append(f"{path}: unsupported JSON type {type(obj).__name__}")
    return errs


def _valid_utc_z(value: Any) -> bool:
    if not isinstance(value, str) or not value.endswith("Z"):
        return False
    try:
        _dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
        return True
    except ValueError:
        return False


def _validate_meta(meta: Any, label: str, errors: List[str]) -> None:
    if not isinstance(meta, dict):
        errors.append(f"{label}: expected object")
        return
    if not _is_nonempty_str(meta.get("path")):
        errors.append(f"{label}.path: expected non-empty string")
    if not _is_int(meta.get("size_bytes")) or meta.get("size_bytes") <= 0:
        errors.append(f"{label}.size_bytes: expected positive int")
    sha = meta.get("sha256")
    if not isinstance(sha, str) or not SHA256_RE.fullmatch(sha):
        errors.append(f"{label}.sha256: expected 64 lowercase hex chars")
    if not _valid_utc_z(meta.get("mtime_iso")):
        errors.append(f"{label}.mtime_iso: expected YYYY-MM-DDTHH:MM:SSZ")
    if "mtime_epoch" in meta and not _is_number(meta.get("mtime_epoch")):
        errors.append(f"{label}.mtime_epoch: expected number")


def _validate_row(row: Any, expected_index: int) -> List[str]:
    errs: List[str] = []
    p = f"tasks[{expected_index}]"
    if not isinstance(row, dict):
        return [f"{p}: expected object"]
    missing = [k for k in REQUIRED_ROW_FIELDS if k not in row]
    if missing:
        return [f"{p}: missing fields {missing}"]
    for key in INT_ROW_FIELDS:
        if not _is_int(row[key]):
            errs.append(f"{p}.{key}: expected int")
    for key in STR_ROW_FIELDS:
        if not _is_nonempty_str(row[key]):
            errs.append(f"{p}.{key}: expected non-empty string")
    for key in FLOAT_ROW_FIELDS:
        if not _is_number(row[key]):
            errs.append(f"{p}.{key}: expected number")
    for key in ("hit", "gold_added_to_vocab"):
        if not isinstance(row[key], bool):
            errs.append(f"{p}.{key}: expected bool")
    oracle_ids = row["oracle_ids"]
    if (
        not isinstance(oracle_ids, list)
        or len(oracle_ids) < 4
        or not all(_is_int(x) for x in oracle_ids)
    ):
        errs.append(f"{p}.oracle_ids: expected list of >= 4 ints")
        oracle_ids = None
    if errs:
        return errs

    if row["index"] != expected_index:
        errs.append(f"{p}.index: expected {expected_index}, got {row['index']}")
    if oracle_ids is not None:
        if row["subj_pos"] != len(oracle_ids) - 3:
            errs.append(f"{p}.subj_pos: expected len(oracle_ids)-3={len(oracle_ids) - 3}")
        if not (0 <= row["subj_pos"] < len(oracle_ids)):
            errs.append(f"{p}.subj_pos: out of range")
        elif row["gold_id"] != oracle_ids[row["subj_pos"]]:
            errs.append(f"{p}.gold_id: does not equal oracle_ids[subj_pos]")
    if row["prompt"] != oracle_prompt(row["ex_src"], row["ex_dst"], row["q_sub"]):
        errs.append(f"{p}.prompt: does not match template for ex_src/ex_dst/q_sub")
    vocab_size = row["vocab_size_after_task"]
    if vocab_size <= 0:
        errs.append(f"{p}.vocab_size_after_task: expected positive int")
    if not (0 <= row["pred_index"] < vocab_size):
        errs.append(f"{p}.pred_index: out of range")
    if not (0 <= row["runner_up_index"] < vocab_size):
        errs.append(f"{p}.runner_up_index: out of range")
    if row["pred_index"] == row["runner_up_index"]:
        errs.append(f"{p}: pred_index must differ from runner_up_index")
    if row["pred_id"] == row["runner_up_id"]:
        errs.append(f"{p}: pred_id must differ from runner_up_id")
    if not (1 <= row["gold_rank"] <= vocab_size):
        errs.append(f"{p}.gold_rank: out of range")
    if row["hit"] != (row["pred_id"] == row["gold_id"]):
        errs.append(f"{p}.hit: inconsistent with pred_id == gold_id")
    if row["hit"] != (row["gold_rank"] == 1):
        errs.append(f"{p}: hit must match gold_rank == 1")

    top1 = float(row["top1_score"])
    gold = float(row["gold_score"])
    ru = float(row["runner_up_score"])
    margin = float(row["margin"])
    gap = float(row["runner_up_gap"])
    if top1 + 1e-9 < ru:
        errs.append(f"{p}: top1_score < runner_up_score")
    if top1 + 1e-9 < gold:
        errs.append(f"{p}: top1_score < gold_score")
    if row["hit"]:
        if abs(gold - top1) > 1e-9:
            errs.append(f"{p}: gold_score != top1_score on hit")
        if abs(margin - (gold - ru)) > 1e-6:
            errs.append(f"{p}.margin: inconsistent with gold_score - runner_up_score on hit")
        if margin < -1e-9:
            errs.append(f"{p}.margin: must be >= 0 on hit")
    else:
        if abs(margin - (gold - top1)) > 1e-6:
            errs.append(f"{p}.margin: inconsistent with gold_score - top1_score on miss")
        if margin > 1e-9:
            errs.append(f"{p}.margin: must be <= 0 on miss")
    if abs(gap - (top1 - ru)) > 1e-6:
        errs.append(f"{p}.runner_up_gap: inconsistent with top1_score - runner_up_score")
    if row["gold_rank"] == 2:
        if abs(gold - ru) > 1e-9 or row["runner_up_id"] != row["gold_id"]:
            errs.append(f"{p}: gold_rank == 2 requires runner_up to be the gold candidate")
    elif row["gold_rank"] > 2:
        if ru + 1e-9 < gold:
            errs.append(f"{p}: runner_up_score < gold_score despite gold_rank > 2")
    return errs


def validate_diagnostic(obj: Any, *, require_expected: bool = True) -> bool:
    """Validate schema, strict finiteness, per-task consistency and pinned expectations.

    Raises DiagnosticValidationError listing all detected problems; returns True if valid.
    """
    if not isinstance(obj, dict):
        raise DiagnosticValidationError("root must be a JSON object")
    finite_errs = _finite_errors(obj)
    if finite_errs:
        raise DiagnosticValidationError(
            "strict-finite check failed: " + "; ".join(finite_errs[:10])
        )

    errors: List[str] = []
    missing = [k for k in ("schema", "schema_version", "kind", "status_note", "generated_at_utc",
                           "script", "inputs", "runtime_seconds", "timings", "environment",
                           "method", "initial_vocab_count", "final_vocab_count",
                           "expected_initial_vocab_count", "expected_final_vocab_count",
                           "vocab_growth", "vocab_additions", "summary", "tasks")
               if k not in obj]
    if missing:
        errors.append(f"missing top-level fields: {missing}")

    if obj.get("schema") != SCHEMA:
        errors.append(f"schema must be {SCHEMA!r}")
    if obj.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}")
    if obj.get("kind") != KIND:
        errors.append(f"kind must be {KIND!r}")
    if not _is_nonempty_str(obj.get("status_note")):
        errors.append("status_note must be a non-empty string")
    if not _valid_utc_z(obj.get("generated_at_utc")):
        errors.append("generated_at_utc must be YYYY-MM-DDTHH:MM:SSZ")

    _validate_meta(obj.get("script"), "script", errors)
    inputs = obj.get("inputs")
    if not isinstance(inputs, dict):
        errors.append("inputs must be an object")
    else:
        for key in REQUIRED_INPUT_KEYS:
            if key not in inputs:
                errors.append(f"inputs missing key {key!r}")
            else:
                _validate_meta(inputs.get(key), f"inputs.{key}", errors)

    runtime = obj.get("runtime_seconds")
    if not _is_number(runtime) or runtime < 0:
        errors.append("runtime_seconds must be a non-negative number")
    timings = obj.get("timings")
    if not isinstance(timings, dict):
        errors.append("timings must be an object")
    else:
        for key, value in timings.items():
            if not _is_number(value) or value < 0:
                errors.append(f"timings.{key}: expected non-negative number")

    env = obj.get("environment")
    if not isinstance(env, dict):
        errors.append("environment must be an object")
    else:
        for key in ("python_version", "numpy_version", "platform"):
            if not _is_nonempty_str(env.get(key)):
                errors.append(f"environment.{key}: expected non-empty string")
        thread_env = env.get("thread_env")
        if not isinstance(thread_env, dict):
            errors.append("environment.thread_env must be an object")
        else:
            for key, value in thread_env.items():
                if not isinstance(key, str) or not (value is None or isinstance(value, str)):
                    errors.append(f"environment.thread_env.{key}: expected string or null")
        if "blas" in env:
            blas = env.get("blas")
            if not isinstance(blas, dict):
                errors.append("environment.blas must be an object")
            else:
                for key, value in blas.items():
                    if not isinstance(key, str) or not (value is None or isinstance(value, str)):
                        errors.append(f"environment.blas.{key}: expected string or null")

    method = obj.get("method")
    if not isinstance(method, dict):
        errors.append("method must be an object")
    else:
        if not _is_nonempty_str(method.get("description")):
            errors.append("method.description: expected non-empty string")
        if "edge_layers" in method and method.get("edge_layers") != [0, SPLIT_LAYER]:
            errors.append("method.edge_layers: expected [0, 26]")

    for key in ("initial_vocab_count", "final_vocab_count", "expected_initial_vocab_count",
                "expected_final_vocab_count", "vocab_growth"):
        if not _is_int(obj.get(key)):
            errors.append(f"{key}: expected int")
    init = obj.get("initial_vocab_count")
    fin = obj.get("final_vocab_count")
    exp_init = obj.get("expected_initial_vocab_count")
    exp_fin = obj.get("expected_final_vocab_count")
    growth = obj.get("vocab_growth")
    vocab_ints_ok = all(_is_int(x) for x in (init, fin, exp_init, exp_fin, growth))
    if vocab_ints_ok:
        if exp_init != EXPECTED_INITIAL_VOCAB:
            errors.append(f"expected_initial_vocab_count must be {EXPECTED_INITIAL_VOCAB}")
        if exp_fin != EXPECTED_FINAL_VOCAB:
            errors.append(f"expected_final_vocab_count must be {EXPECTED_FINAL_VOCAB}")
        if init != exp_init:
            errors.append(f"initial_vocab_count {init} != expected_initial_vocab_count {exp_init}")
        if fin != exp_fin:
            errors.append(f"final_vocab_count {fin} != expected_final_vocab_count {exp_fin}")
        if growth != fin - init:
            errors.append(f"vocab_growth {growth} != final - initial ({fin - init})")
        if init <= 0 or fin < init:
            errors.append("invalid vocab counts")

    rows = obj.get("tasks")
    rows_ok = False
    if not isinstance(rows, list) or len(rows) == 0:
        errors.append("tasks must be a non-empty list")
    else:
        rows_ok = True
        for i, row in enumerate(rows):
            row_errs = _validate_row(row, i)
            if row_errs:
                rows_ok = False
                errors.extend(row_errs)

    if rows_ok and vocab_ints_ok:
        if require_expected and len(rows) != EXPECTED_N_TASKS:
            errors.append(f"tasks length {len(rows)} != expected {EXPECTED_N_TASKS}")
        added_rows = [r for r in rows if r["gold_added_to_vocab"]]
        if len(added_rows) != growth:
            errors.append(
                f"vocab_growth {growth} != number of rows with gold_added_to_vocab ({len(added_rows)})"
            )
        running = init
        for r in rows:
            if r["gold_added_to_vocab"]:
                running += 1
            if r["vocab_size_after_task"] != running:
                errors.append(
                    f"tasks[{r['index']}].vocab_size_after_task {r['vocab_size_after_task']} "
                    f"!= running {running}"
                )
                break
        else:
            if running != fin:
                errors.append(f"final running vocab {running} != final_vocab_count {fin}")

        additions = obj.get("vocab_additions")
        if not isinstance(additions, list):
            errors.append("vocab_additions must be a list")
        elif len(additions) != len(added_rows):
            errors.append(
                f"vocab_additions length {len(additions)} != {len(added_rows)} added rows"
            )
        else:
            for pos, (add, row) in enumerate(zip(additions, added_rows)):
                if not isinstance(add, dict):
                    errors.append(f"vocab_additions[{pos}]: expected object")
                    continue
                if not _is_int(add.get("task_index")) or not _is_int(add.get("token_id")):
                    errors.append(f"vocab_additions[{pos}]: task_index/token_id must be ints")
                    continue
                if not _is_nonempty_str(add.get("token")):
                    errors.append(f"vocab_additions[{pos}].token: expected non-empty string")
                    continue
                if (
                    add.get("task_index") != row["index"]
                    or add.get("token_id") != row["gold_id"]
                    or add.get("token") != row["gold_token"]
                ):
                    errors.append(f"vocab_additions[{pos}] does not match added task row")

        summary = obj.get("summary")
        if not isinstance(summary, dict):
            errors.append("summary must be an object")
        else:
            if summary.get("expected_rerun_pct") != EXPECTED_RERUN_PCT:
                errors.append(
                    f"summary.expected_rerun_pct must be {EXPECTED_RERUN_PCT}"
                )
            try:
                recomputed = summarize_tasks(rows, expected_rerun_pct=EXPECTED_RERUN_PCT)
            except Exception as exc:  # pragma: no cover - defensive only
                errors.append(f"cannot recompute summary from tasks: {type(exc).__name__}: {exc}")
            else:
                if summary != recomputed:
                    all_keys = sorted(set(summary.keys()) | set(recomputed.keys()))
                    bad_keys = [k for k in all_keys if summary.get(k) != recomputed.get(k)]
                    errors.append(
                        f"summary does not match recomputation from tasks: mismatched keys {bad_keys}"
                    )
            if require_expected:
                if summary.get("hit_count") != EXPECTED_HIT_COUNT:
                    errors.append(
                        f"summary.hit_count {summary.get('hit_count')} != expected {EXPECTED_HIT_COUNT}"
                    )
                if summary.get("pct") != EXPECTED_PCT:
                    errors.append(f"summary.pct {summary.get('pct')} != expected {EXPECTED_PCT}")
                if summary.get("matches_rerun") is not True:
                    errors.append("summary.matches_rerun must be true for the pinned expectation")

    if errors:
        raise DiagnosticValidationError(
            f"diagnostic validation failed ({len(errors)} issue(s)): "
            + "; ".join(errors[:25])
        )
    return True


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {value}")


def load_strict_json(path: Any) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f, parse_constant=_reject_constant)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline C15 Part B raw direct-slot inversion diagnostic (no training, "
            "no network, no GPU, read-only on UCB/JKO/caches)."
        )
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help=f"output JSON path (default: {DEFAULT_OUT})",
    )
    parser.add_argument("--ucb-root", default=str(DEFAULT_UCB_ROOT))
    parser.add_argument("--jko-root", default=str(DEFAULT_JKO_ROOT))
    parser.add_argument(
        "--cache-dir",
        default=None,
        help=(
            "base cache directory containing smollm2_safetensors_cache/ and "
            "cross_family_safetensors_v2/ (default: $TMPDIR or "
            f"{DEFAULT_CACHE_BASE})"
        ),
    )
    parser.add_argument(
        "--verify-only",
        metavar="JSON_PATH",
        default=None,
        help="validate an existing diagnostic JSON (strict-finite + consistency) and exit",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.verify_only:
        try:
            obj = load_strict_json(args.verify_only)
            validate_diagnostic(obj)
        except Exception as exc:
            print(f"[verify-only] FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        s = obj["summary"]
        print(
            f"[verify-only] OK: {args.verify_only} | hit_count={s['hit_count']}/{s['n_tasks']} "
            f"pct={s['pct']} matches_rerun={s['matches_rerun']} "
            f"vocab={obj['initial_vocab_count']}->{obj['final_vocab_count']}"
        )
        return 0

    cache_base = (
        Path(args.cache_dir)
        if args.cache_dir
        else Path(os.environ.get("TMPDIR", DEFAULT_CACHE_BASE))
    )
    try:
        obj = run_diagnostic(Path(args.ucb_root), Path(args.jko_root), cache_base)
    except Exception as exc:
        print(f"[diagnose] ERROR during computation: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    validation_error: Optional[DiagnosticValidationError] = None
    try:
        validate_diagnostic(obj)
    except DiagnosticValidationError as exc:
        validation_error = exc

    try:
        text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        parsed_back = json.loads(text, parse_constant=_reject_constant)
    except (TypeError, ValueError) as exc:
        print(f"[diagnose] ERROR: output is not strict JSON: {exc}", file=sys.stderr)
        return 3

    if validation_error is None:
        try:
            validate_diagnostic(parsed_back)
        except DiagnosticValidationError as exc:
            validation_error = exc

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)

    s = obj["summary"]
    print(f"[diagnose] wrote {out_path}")
    print(
        f"[diagnose] hit_count={s['hit_count']}/{s['n_tasks']} pct={s['pct']} "
        f"expected_rerun_pct={s['expected_rerun_pct']} matches_rerun={s['matches_rerun']}"
    )
    print(
        f"[diagnose] vocab {obj['initial_vocab_count']} -> {obj['final_vocab_count']} "
        f"runtime_seconds={obj['runtime_seconds']}"
    )
    if validation_error is not None:
        print(f"[diagnose] VALIDATION FAILED: {validation_error}", file=sys.stderr)
        return 1
    print("[diagnose] validation OK (strict-finite + internal consistency + pinned 13/16=81.25%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
