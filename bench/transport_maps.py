#!/usr/bin/env python3
"""U3 anchor-free latent transport development scaffold (Gaussian OT map + Sinkhorn plan).

Provides label-free distribution-level maps between latent spaces of equal dimension:
- Gaussian (Bures-Wasserstein) optimal-transport affine map fitted from unpaired row sets;
- entropic Sinkhorn transport plan for discrete unpaired samples.

Development-only: synthetic checks and alignment diagnostics; no cross-tokenizer claim, no hidden
split, and no confirmatory claim. Rotation within isotropic subspaces is mathematically
unidentifiable without anchors, which is an intentional falsification target.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np


def _validate_2d(x: Any, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be a 2D array with >= 2 rows and >= 1 column, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _validate_pair(source: Any, target: Any) -> tuple[np.ndarray, np.ndarray]:
    src = _validate_2d(source, "source")
    tgt = _validate_2d(target, "target")
    if src.shape != tgt.shape:
        raise ValueError(f"source/target shape mismatch: {src.shape} vs {tgt.shape}")
    return src, tgt


def _sym_sqrt_psd(matrix: np.ndarray, floor: float) -> np.ndarray:
    vals, vecs = np.linalg.eigh((matrix + matrix.T) * 0.5)
    vals = np.clip(vals, floor, None)
    return vecs @ np.diag(np.sqrt(vals)) @ vecs.T


def _inv_sqrt_psd(matrix: np.ndarray, floor: float) -> np.ndarray:
    vals, vecs = np.linalg.eigh((matrix + matrix.T) * 0.5)
    vals = np.clip(vals, floor, None)
    return vecs @ np.diag(vals ** -0.5) @ vecs.T


class GaussianOTMap:
    """Affine Gaussian optimal-transport map `target_mean + (x - source_mean) @ matrix`."""

    def __init__(self, matrix: np.ndarray, source_mean: np.ndarray, target_mean: np.ndarray, metadata: Optional[Dict[str, Any]] = None):
        self.matrix = np.asarray(matrix, dtype=np.float64)
        self.source_mean = np.asarray(source_mean, dtype=np.float64)
        self.target_mean = np.asarray(target_mean, dtype=np.float64)
        self.metadata = dict(metadata or {})

    def apply(self, x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape[0] != self.matrix.shape[0]:
                raise ValueError(f"expected vector dim {self.matrix.shape[0]}, got {arr.shape[0]}")
            return self.target_mean + (arr - self.source_mean) @ self.matrix
        if arr.ndim == 2:
            if arr.shape[1] != self.matrix.shape[0]:
                raise ValueError(f"expected vectors with dim {self.matrix.shape[0]}, got {arr.shape[1]}")
            return self.target_mean + (arr - self.source_mean) @ self.matrix
        raise ValueError("expected 1D or 2D vectors")


def fit_gaussian_ot_map(source: Any, target: Any, *, ridge: float = 1e-5) -> GaussianOTMap:
    """Fit a label-free Bures-Wasserstein affine map between equal-dim Gaussian proxies."""
    src, tgt = _validate_pair(source, target)
    if isinstance(ridge, bool) or not isinstance(ridge, (int, float)) or not math.isfinite(float(ridge)) or float(ridge) <= 0.0:
        raise ValueError("ridge must be a finite number > 0")
    d = src.shape[1]
    mu_s = src.mean(axis=0)
    mu_t = tgt.mean(axis=0)
    xc = src - mu_s
    yc = tgt - mu_t
    n = max(1, src.shape[0] - 1)
    cov_s = (xc.T @ xc) / n
    cov_t = (yc.T @ yc) / n
    reg_s = float(ridge) * max(float(np.trace(cov_s)) / d, 1e-12)
    reg_t = float(ridge) * max(float(np.trace(cov_t)) / d, 1e-12)
    cov_s_reg = cov_s + reg_s * np.eye(d)
    cov_t_reg = cov_t + reg_t * np.eye(d)
    floor = 1e-12
    sqrt_s = _sym_sqrt_psd(cov_s_reg, floor)
    inv_sqrt_s = _inv_sqrt_psd(cov_s_reg, floor)
    middle = sqrt_s @ cov_t_reg @ sqrt_s
    sqrt_middle = _sym_sqrt_psd(middle, floor)
    w = inv_sqrt_s @ sqrt_middle @ inv_sqrt_s
    w = (w + w.T) * 0.5
    return GaussianOTMap(
        matrix=w,
        source_mean=mu_s,
        target_mean=mu_t,
        metadata={"method": "gaussian_bures_wasserstein", "ridge": float(ridge), "n_pairs": int(src.shape[0])},
    )


def evaluate_map(source: Any, target: Any, fit: GaussianOTMap) -> Dict[str, Any]:
    src, tgt = _validate_pair(source, target)
    if src.shape[1] != fit.matrix.shape[0] or tgt.shape[1] != fit.matrix.shape[0]:
        raise ValueError("source/target dimensions do not match map")
    yt = tgt - fit.target_mean
    yp = (src - fit.source_mean) @ fit.matrix
    r2 = 1.0 - float(np.sum((yt - yp) ** 2)) / (float(np.sum(yt * yt)) + 1e-12)
    ytn = np.linalg.norm(yt, axis=1) + 1e-12
    ypn = np.linalg.norm(yp, axis=1) + 1e-12
    cos = float(np.mean(np.sum(yt * yp, axis=1) / (ytn * ypn)))
    return {"n_rows": int(src.shape[0]), "r2_centered": r2, "cosine_centered": cos}


def squared_distance_cost(source: Any, target: Any) -> np.ndarray:
    src = _validate_2d(source, "source")
    tgt = _validate_2d(target, "target")
    if src.shape[1] != tgt.shape[1]:
        raise ValueError(f"source/target dim mismatch: {src.shape[1]} vs {tgt.shape[1]}")
    src_n = np.sum(src * src, axis=1, keepdims=True)
    tgt_n = np.sum(tgt * tgt, axis=1, keepdims=True).T
    cost = src_n + tgt_n - 2.0 * (src @ tgt.T)
    return np.clip(cost, 0.0, None)


def sinkhorn_plan(cost: Any, *, epsilon: float = 0.5, max_iter: int = 200) -> np.ndarray:
    """Entropic optimal-transport coupling with uniform marginals (row/col sums 1/n, 1/m)."""
    c = np.asarray(cost, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] < 1 or c.shape[1] < 1:
        raise ValueError("cost must be a non-empty 2D array")
    if not np.all(np.isfinite(c)) or np.any(c < 0.0):
        raise ValueError("cost must contain finite non-negative entries")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or not math.isfinite(float(epsilon)) or float(epsilon) <= 0.0:
        raise ValueError("epsilon must be a finite number > 0")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be a positive int")
    n, m = c.shape
    shifted = (c - float(np.min(c))) / float(epsilon)
    k = np.exp(-shifted)
    k = np.maximum(k, 1e-300)
    a = np.full(n, 1.0 / n)
    b = np.full(m, 1.0 / m)
    u = np.ones(n)
    v = np.ones(m)
    for _ in range(max_iter):
        u = a / np.maximum(k @ v, 1e-300)
        v = b / np.maximum(k.T @ u, 1e-300)
    plan = (u[:, None] * k) * v[None, :]
    return plan
