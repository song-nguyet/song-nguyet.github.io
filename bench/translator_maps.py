#!/usr/bin/env python3
"""Map regimes R1/R2/R3 for the DRAFT-UNIVERSAL-TRANSLATOR development pilot.

Pure NumPy; development-only. R1 fits only on paired vocabulary embeddings
(no task labels), R2 only on neutral-corpus alignment arrays, R3 is the
explicit task-fitted reference fitter. No confirmatory or claim logic here.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

try:
    from . import relay_atlas_core as core
except ImportError:  # script mode
    import relay_atlas_core as core

RIDGE_GRID = (0.01, 0.1, 0.5, 1.0, 5.0, 20.0)


def _validate_arrays(source: Any, target: Any, *, name: str = "pair") -> tuple[np.ndarray, np.ndarray]:
    src = np.asarray(source, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if src.ndim != 2 or tgt.ndim != 2:
        raise ValueError(f"{name} arrays must be 2D, got {src.shape} and {tgt.shape}")
    if src.shape[0] != tgt.shape[0] or src.shape[0] < 2:
        raise ValueError(f"{name} needs matching row count >= 2, got {src.shape[0]} and {tgt.shape[0]}")
    if src.shape[1] < 1 or tgt.shape[1] < 1:
        raise ValueError(f"{name} arrays must have at least one column")
    if not np.isfinite(src).all() or not np.isfinite(tgt).all():
        raise ValueError(f"{name} arrays contain non-finite values")
    return src, tgt


def _fit(method: str, src: np.ndarray, tgt: np.ndarray, *, seed: int, val_src: Any = None, val_tgt: Any = None,
         regime: str) -> core.AtlasMap:
    if method not in ("orthogonal", "ridge", "cca", "raw"):
        raise ValueError(f"unsupported method {method!r}")
    fit = core.fit_atlas_map(
        method,
        src,
        tgt,
        val_source=val_src,
        val_target=val_tgt,
        ridge_grid=RIDGE_GRID,
        seed=seed,
    )
    if not (np.isfinite(fit.matrix).all() and np.isfinite(fit.source_mean).all() and np.isfinite(fit.target_mean).all()):
        raise ValueError(f"non-finite fitted {regime} map")
    fit.metadata["regime"] = regime
    return fit


def fit_vocab_map(
    source_emb: Any,
    target_emb: Any,
    *,
    shared_rows: Optional[Sequence[int]] = None,
    method: str = "orthogonal",
    seed: int = 20261230,
) -> core.AtlasMap:
    """R1: vocabulary-frozen embedding map fit only on shared vocabulary rows."""
    src, tgt = _validate_arrays(source_emb, target_emb, name="vocabulary embeddings")
    if shared_rows is not None:
        rows = list(shared_rows)
        if not rows or any(isinstance(i, bool) or not isinstance(i, int) for i in rows):
            raise ValueError("shared_rows must be a non-empty sequence of int row indices")
        if any(i < 0 or i >= src.shape[0] for i in rows):
            raise ValueError("shared_rows index out of range")
        if len(set(rows)) != len(rows):
            raise ValueError("shared_rows must be unique")
        src, tgt = src[rows], tgt[rows]
    if src.shape[0] < 2:
        raise ValueError("R1 vocabulary map needs at least two shared rows")
    return _fit(method, src, tgt, seed=seed, regime="r1_vocab")


def fit_neutral_map(
    src_fit: Any,
    tgt_fit: Any,
    src_val: Any,
    tgt_val: Any,
    *,
    method: str = "orthogonal",
    seed: int = 20261230,
) -> core.AtlasMap:
    """R2: neutral-corpus map (no task labels or answers allowed)."""
    fit_src, fit_tgt = _validate_arrays(src_fit, tgt_fit, name="neutral fit")
    val_src, val_tgt = _validate_arrays(src_val, tgt_val, name="neutral val")
    if fit_src.shape[1] != val_src.shape[1] or fit_tgt.shape[1] != val_tgt.shape[1]:
        raise ValueError("neutral fit/val dimensions do not match")
    return _fit(method, fit_src, fit_tgt, seed=seed, val_src=val_src, val_tgt=val_tgt, regime="r2_neutral")


def fit_task_map(
    src_fit: Any,
    tgt_fit: Any,
    src_val: Any,
    tgt_val: Any,
    *,
    method: str = "orthogonal",
    seed: int = 20261230,
) -> core.AtlasMap:
    """R3: task-fitted reference map (separate provenance from R1/R2)."""
    fit_src, fit_tgt = _validate_arrays(src_fit, tgt_fit, name="task fit")
    val_src, val_tgt = _validate_arrays(src_val, tgt_val, name="task val")
    if fit_src.shape[1] != val_src.shape[1] or fit_tgt.shape[1] != val_tgt.shape[1]:
        raise ValueError("task fit/val dimensions do not match")
    return _fit(method, fit_src, fit_tgt, seed=seed, val_src=val_src, val_tgt=val_tgt, regime="r3_task")


def fit_random_map(shape: Sequence[int], *, seed: int) -> core.AtlasMap:
    """Seeded random-orthogonal control map of shape (source_dim, target_dim)."""
    if len(shape) != 2:
        raise ValueError("shape must be (source_dim, target_dim)")
    ds, dt = int(shape[0]), int(shape[1])
    if ds < 1 or dt < 1:
        raise ValueError("shape dimensions must be positive")
    rng = np.random.default_rng(int(seed))
    if ds <= dt:
        q, _ = np.linalg.qr(rng.normal(size=(dt, ds)))
        w = q.T
    else:
        q, _ = np.linalg.qr(rng.normal(size=(ds, dt)))
        w = q
    return core.AtlasMap(
        w,
        np.zeros(ds, dtype=np.float64),
        np.zeros(dt, dtype=np.float64),
        {"regime": "random_orthogonal", "seed": int(seed), "n_pairs": 0},
    )


def fit_wrong_direction_map(source: Any, target: Any, *, method: str = "orthogonal", seed: int = 20261230) -> core.AtlasMap:
    """Reverse-fit control mapped back to the requested source->target orientation."""
    src, tgt = _validate_arrays(source, target, name="wrong-direction")
    rev = _fit(method, tgt, src, seed=seed, regime="wrong_direction_reverse")
    return core.AtlasMap(
        rev.matrix.T,
        rev.target_mean,
        rev.source_mean,
        {**rev.metadata, "regime": "wrong_direction"},
    )


def retention_ratio(m_raw: Any, m_r2: Any, m_r3: Any) -> dict[str, Any]:
    """Retention R = (M_R2 - M_raw) / (M_R3 - M_raw), undefined when denom <= eps."""
    raw, r2, r3 = float(m_raw), float(m_r2), float(m_r3)
    if not all(math.isfinite(v) for v in (raw, r2, r3)):
        raise ValueError("retention inputs must be finite")
    denom = r3 - raw
    defined = math.isfinite(denom) and denom > 1e-9
    return {
        "value": (r2 - raw) / denom if defined else None,
        "numerator": r2 - raw,
        "denominator": denom,
        "defined": bool(defined),
    }
