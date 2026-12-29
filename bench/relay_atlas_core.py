"""Pure-NumPy core for the DRAFT-RELAY-ATLAS development sweep scaffold.

Reuses the CAUSAL-RELAY map-fitting formulas (C15/C24/C44 `W_orth` / `W_ridge` scaling and
centered R^2/cosine diagnostics) without importing heavy model engines. Development-only: no
hidden split, no confirmatory claim, and no fabricated empirical results.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ATLAS_INPUT_SCHEMA = "neuralese.relay-atlas.dev-input.v1"
RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
VALID_MAP_CLASSES: Tuple[str, ...] = (
    "raw",
    "orthogonal",
    "ridge",
    "cca",
    "random_orthogonal",
    "wrong_direction",
)
RIDGE_MULT_GRID: Tuple[float, ...] = (0.01, 0.1, 0.5, 1.0, 5.0, 20.0)
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def cell_seed(seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{int(seed)}|{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _cell_seed(seed: int, key: str) -> int:
    return cell_seed(seed, key)


class AtlasMap:
    """Centered affine map `target_mean + (x - source_mean) @ matrix`."""

    def __init__(self, matrix: np.ndarray, source_mean: np.ndarray, target_mean: np.ndarray, metadata: Dict[str, Any]):
        self.matrix = np.asarray(matrix, dtype=np.float64)
        self.source_mean = np.asarray(source_mean, dtype=np.float64)
        self.target_mean = np.asarray(target_mean, dtype=np.float64)
        self.metadata = dict(metadata)

    def apply(self, vectors: Any) -> np.ndarray:
        x = np.asarray(vectors, dtype=np.float64)
        if x.ndim == 1:
            if x.shape[0] != self.matrix.shape[0]:
                raise ValueError(f"expected vector dim {self.matrix.shape[0]}, got {x.shape[0]}")
            return self.target_mean + (x - self.source_mean) @ self.matrix
        if x.ndim == 2:
            if x.shape[1] != self.matrix.shape[0]:
                raise ValueError(f"expected vector dim {self.matrix.shape[0]}, got {x.shape[1]}")
            return self.target_mean + (x - self.source_mean) @ self.matrix
        raise ValueError(f"expected 1D or 2D vectors, got shape {x.shape}")


def _validate_pair(source: Any, target: Any) -> Tuple[np.ndarray, np.ndarray]:
    src = np.asarray(source, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if src.ndim != 2 or tgt.ndim != 2:
        raise ValueError(f"source/target must be 2D, got {src.shape} and {tgt.shape}")
    if src.shape[0] != tgt.shape[0]:
        raise ValueError(f"source/target row mismatch: {src.shape[0]} vs {tgt.shape[0]}")
    if src.shape[0] < 2 or src.shape[1] < 1 or tgt.shape[1] < 1:
        raise ValueError(f"need at least 2 rows and 1 column, got {src.shape} and {tgt.shape}")
    if not np.all(np.isfinite(src)) or not np.all(np.isfinite(tgt)):
        raise ValueError("source/target contains non-finite values")
    return src, tgt


def _r2_cosine(yt: np.ndarray, yp: np.ndarray) -> Tuple[float, float]:
    r2 = 1.0 - float(np.sum((yt - yp) ** 2)) / (float(np.sum(yt * yt)) + 1e-12)
    ytn = np.linalg.norm(yt, axis=1) + 1e-12
    ypn = np.linalg.norm(yp, axis=1) + 1e-12
    cos = float(np.mean(np.sum(yt * yp, axis=1) / (ytn * ypn)))
    return r2, cos


def _fit_orthogonal(xc: np.ndarray, yc: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    u, _s, vt = np.linalg.svd(xc.T @ yc, full_matrices=False)
    w = u @ vt
    if w.shape[0] == w.shape[1] and np.linalg.det(w) < 0.0:
        u = u.copy()
        u[:, -1] *= -1.0
        w = u @ vt
    orth_err = (
        float(np.linalg.norm(w.T @ w - np.eye(w.shape[1]), ord="fro"))
        if w.shape[0] >= w.shape[1]
        else float(np.linalg.norm(w @ w.T - np.eye(w.shape[0]), ord="fro"))
    )
    rms_s = float(np.sqrt(np.mean(np.sum(xc * xc, axis=1))))
    rms_t = float(np.sqrt(np.mean(np.sum(yc * yc, axis=1))))
    scale = rms_t / (rms_s + 1e-12)
    return w * scale, {
        "orthogonality_error": orth_err,
        "scale_factor": scale,
        "rms_source_centered": rms_s,
        "rms_target_centered": rms_t,
    }


def fit_atlas_map(
    map_class: str,
    source: Any,
    target: Any,
    *,
    val_source: Any = None,
    val_target: Any = None,
    ridge_mult: Optional[float] = None,
    ridge_grid: Optional[Sequence[float]] = None,
    cca_ridge: float = 1e-3,
    cca_components: Optional[int] = None,
    seed: int = 0,
) -> AtlasMap:
    """Fit one map class on development-fit arrays (all classes are label-free)."""
    if map_class not in VALID_MAP_CLASSES:
        raise ValueError(f"unknown map_class {map_class!r}; expected one of {VALID_MAP_CLASSES}")
    src, tgt = _validate_pair(source, target)
    mu_s = src.mean(0, keepdims=True)
    mu_t = tgt.mean(0, keepdims=True)
    xc = src - mu_s
    yc = tgt - mu_t
    ds, dt = src.shape[1], tgt.shape[1]
    metadata: Dict[str, Any] = {"map_class": map_class, "n_pairs": int(src.shape[0])}

    if map_class == "raw":
        w = np.zeros((ds, dt), dtype=np.float64)
        for i in range(min(ds, dt)):
            w[i, i] = 1.0
        metadata.update({"scale_factor": 1.0, "description": "identity pad/trim baseline"})
    elif map_class == "orthogonal":
        w, extra = _fit_orthogonal(xc, yc)
        metadata.update(extra)
    elif map_class == "wrong_direction":
        rev, rev_meta = _fit_orthogonal(yc, xc)
        w = rev.T
        metadata.update({
            "scale_factor": rev_meta["scale_factor"],
            "description": "orthogonal map fitted target->source then transposed",
        })
    elif map_class == "random_orthogonal":
        rng = np.random.default_rng(int(seed))
        if ds >= dt:
            q, _ = np.linalg.qr(rng.normal(size=(ds, dt)))
            base = q
        else:
            q, _ = np.linalg.qr(rng.normal(size=(dt, ds)))
            base = q.T
        rms_s = float(np.sqrt(np.mean(np.sum(xc * xc, axis=1))))
        rms_t = float(np.sqrt(np.mean(np.sum(yc * yc, axis=1))))
        scale = rms_t / (rms_s + 1e-12)
        w = base * scale
        orth_err = (
            float(np.linalg.norm(base.T @ base - np.eye(dt), ord="fro"))
            if ds >= dt
            else float(np.linalg.norm(base @ base.T - np.eye(ds), ord="fro"))
        )
        metadata.update({
            "seed": int(seed),
            "scale_factor": scale,
            "orthogonality_error": orth_err,
        })
    elif map_class == "ridge":
        xtx = xc.T @ xc
        xty = xc.T @ yc
        mean_var = float(np.trace(xtx) / ds)
        if mean_var <= 0.0:
            raise ValueError("source activations have zero variance; cannot fit ridge map")
        eye = np.eye(ds, dtype=np.float64)

        def solve(mult: float) -> np.ndarray:
            return np.linalg.solve(xtx + float(mult) * mean_var * eye, xty)

        grid = tuple(float(x) for x in (ridge_grid if ridge_grid is not None else RIDGE_MULT_GRID))
        if not grid or any((not math.isfinite(x)) or x <= 0.0 for x in grid):
            raise ValueError("ridge_grid must contain finite positive values")
        chosen = float(ridge_mult) if ridge_mult is not None else float(grid[0])
        if not math.isfinite(chosen) or chosen <= 0.0:
            raise ValueError("ridge_mult must be finite and > 0")
        w = solve(chosen)
        grid_rows: List[Dict[str, float]] = []
        if val_source is not None or val_target is not None:
            if val_source is None or val_target is None:
                raise ValueError("provide both val_source and val_target together")
            vsrc, vtgt = _validate_pair(val_source, val_target)
            if vsrc.shape[1] != ds or vtgt.shape[1] != dt:
                raise ValueError("validation dimensions do not match fit dimensions")
            vxc = vsrc - mu_s
            vyc = vtgt - mu_t
            best_r2 = -math.inf
            if ridge_mult is None:
                chosen = grid[0]
                w = solve(chosen)
            for mult in grid:
                wm = solve(mult)
                r2m, cosm = _r2_cosine(vyc, vxc @ wm)
                grid_rows.append({"mult": mult, "val_r2_centered": r2m, "val_cosine_centered": cosm})
                if ridge_mult is None and r2m > best_r2:
                    best_r2 = r2m
                    chosen = mult
                    w = wm
        metadata.update({
            "ridge_mult": float(chosen),
            "mean_var": mean_var,
            "ridge_grid": grid_rows,
        })
    elif map_class == "cca":
        n = float(src.shape[0] - 1)
        cxx = (xc.T @ xc) / n
        cyy = (yc.T @ yc) / n
        cxy = (xc.T @ yc) / n
        if not math.isfinite(float(cca_ridge)) or float(cca_ridge) <= 0.0:
            raise ValueError("cca_ridge must be finite and > 0")

        def sqrt_pair(cov: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            reg = float(cca_ridge) * max(float(np.trace(cov) / cov.shape[0]), 1e-12)
            vals, vecs = np.linalg.eigh(cov + reg * np.eye(cov.shape[0]))
            if np.any(vals <= 0.0):
                raise ValueError("covariance not positive definite after ridge")
            invsqrt = vecs @ np.diag(vals ** -0.5) @ vecs.T
            sqrt = vecs @ np.diag(vals ** 0.5) @ vecs.T
            return invsqrt, sqrt

        invsqrt_x, _sqrt_x = sqrt_pair(cxx)
        invsqrt_y, sqrt_y = sqrt_pair(cyy)
        middle = invsqrt_x @ cxy @ invsqrt_y
        u_c, s_c, vt_c = np.linalg.svd(middle, full_matrices=False)
        max_k = min(ds, dt)
        k = max_k if cca_components is None else int(cca_components)
        if k < 1 or k > max_k:
            raise ValueError(f"cca_components must be in [1, {max_k}]")
        s_top = np.clip(s_c[:k], 0.0, 1.0)
        w = invsqrt_x @ u_c[:, :k] @ np.diag(s_top) @ vt_c[:k, :] @ sqrt_y
        metadata.update({
            "cca_ridge": float(cca_ridge),
            "n_components": int(k),
            "canonical_correlations": [float(v) for v in s_top],
        })
    else:  # pragma: no cover - guarded above
        raise ValueError(map_class)

    fit = AtlasMap(w, mu_s[0], mu_t[0], metadata)
    fit_r2, fit_cos = _r2_cosine(yc, xc @ fit.matrix)
    fit.metadata.update({"fit_r2_centered": fit_r2, "fit_cosine_centered": fit_cos})
    return fit


def evaluate_alignment(source: Any, target: Any, fit: AtlasMap) -> Dict[str, Any]:
    src, tgt = _validate_pair(source, target)
    ds, dt = fit.matrix.shape
    if src.shape[1] != ds or tgt.shape[1] != dt:
        raise ValueError(f"validation dims ({src.shape[1]},{tgt.shape[1]}) != map dims ({ds},{dt})")
    yt = tgt - fit.target_mean
    yp = (src - fit.source_mean) @ fit.matrix
    r2, cos = _r2_cosine(yt, yp)
    return {"n_pairs": int(src.shape[0]), "r2_centered": r2, "cosine_centered": cos}


def _average_ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0  # 1-based average rank
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def evaluate_prediction(predicted: Sequence[float], observed: Sequence[float]) -> Dict[str, float]:
    """Compute MAE, constant-baseline MAE, and Spearman rank correlation for pair prediction."""
    pred = list(predicted)
    obs = list(observed)
    if len(pred) != len(obs) or len(pred) < 2:
        raise ValueError("predicted and observed must have the same length >= 2")
    p = [float(x) for x in pred]
    o = [float(x) for x in obs]
    if not all(math.isfinite(x) for x in p + o):
        raise ValueError("predicted and observed must be finite")
    n = len(p)
    mae = sum(abs(a - b) for a, b in zip(p, o)) / n
    mean_o = sum(o) / n
    constant_mae = sum(abs(b - mean_o) for b in o) / n
    rp = _average_ranks(p)
    ro = _average_ranks(o)
    mp = sum(rp) / n
    mo = sum(ro) / n
    num = sum((a - mp) * (b - mo) for a, b in zip(rp, ro))
    den_p = math.sqrt(sum((a - mp) ** 2 for a in rp))
    den_o = math.sqrt(sum((b - mo) ** 2 for b in ro))
    rho = 0.0 if den_p == 0.0 or den_o == 0.0 else num / (den_p * den_o)
    return {
        "n": n,
        "mae": mae,
        "constant_baseline_mae": constant_mae,
        "mae_improvement_vs_constant": constant_mae - mae,
        "spearman_rho": rho,
    }


def _load_cell_arrays(cell: Mapping[str, Any], base_dir: Optional[Path]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if "arrays_npz" in cell:
        rel = Path(str(cell["arrays_npz"]))
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"arrays_npz must be a relative path inside the input directory: {rel}")
        root = base_dir if base_dir is not None else Path(".")
        path = root / rel
        if not path.is_file():
            raise ValueError(f"arrays_npz file not found: {path}")
        try:
            with np.load(path, allow_pickle=False) as data:
                need = ("fit_source", "fit_target", "val_source", "val_target")
                missing = [k for k in need if k not in data.files]
                if missing:
                    raise ValueError(f"arrays_npz missing keys {missing}")
                return (
                    np.asarray(data["fit_source"], dtype=np.float64),
                    np.asarray(data["fit_target"], dtype=np.float64),
                    np.asarray(data["val_source"], dtype=np.float64),
                    np.asarray(data["val_target"], dtype=np.float64),
                )
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"cannot load arrays_npz {path}: {exc}") from exc
    try:
        fit = cell["fit"]
        val = cell["val"]
        return (
            np.asarray(fit["source"], dtype=np.float64),
            np.asarray(fit["target"], dtype=np.float64),
            np.asarray(val["source"], dtype=np.float64),
            np.asarray(val["target"], dtype=np.float64),
        )
    except Exception as exc:
        raise ValueError(f"cell missing inline fit/val arrays or arrays_npz: {exc}") from exc


def _validate_model_descriptor(name: str, value: Any) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    for key in ("id", "revision", "hidden_dim"):
        if key not in value:
            raise ValueError(f"{name} missing required key {key!r}")
    if not isinstance(value["id"], str) or not value["id"]:
        raise ValueError(f"{name}.id must be a non-empty string")
    if not isinstance(value["revision"], str) or not value["revision"]:
        raise ValueError(f"{name}.revision must be a non-empty string")
    if not isinstance(value["hidden_dim"], int) or isinstance(value["hidden_dim"], bool) or value["hidden_dim"] < 1:
        raise ValueError(f"{name}.hidden_dim must be a positive int")
    return copy.deepcopy(dict(value))


def _array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr, dtype="<f8")
    h = hashlib.sha256()
    h.update(f"f64:{a.shape}:".encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def _prepare_payload(payload: Mapping[str, Any], base_dir: Optional[Path | str]):
    if not isinstance(payload, Mapping) or payload.get("schema") != ATLAS_INPUT_SCHEMA:
        raise ValueError(f"input schema must be {ATLAS_INPUT_SCHEMA!r}")
    split_id = payload.get("split_id")
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    source_commit = payload.get("source_commit")
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be a 7-40 char lowercase hex commit")
    manifest = payload.get("model_manifest")
    if not manifest or not isinstance(manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    seeds = payload.get("seeds")
    if not isinstance(seeds, list) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    map_classes = payload.get("map_classes", list(VALID_MAP_CLASSES))
    if not isinstance(map_classes, list) or not map_classes:
        raise ValueError("map_classes must be a non-empty list")
    if len(set(map_classes)) != len(map_classes):
        raise ValueError("map_classes must be unique")
    for mc in map_classes:
        if mc not in VALID_MAP_CLASSES:
            raise ValueError(f"unknown map_class {mc!r}")
    ridge_grid = payload.get("ridge_grid", list(RIDGE_MULT_GRID))
    if not isinstance(ridge_grid, list) or not ridge_grid:
        raise ValueError("ridge_grid must be a non-empty list")
    ridge_grid = [float(x) for x in ridge_grid]
    if any((not math.isfinite(x)) or x <= 0.0 for x in ridge_grid):
        raise ValueError("ridge_grid values must be finite and > 0")
    pairs = payload.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("pairs must be a non-empty list")
    root = Path(base_dir) if base_dir is not None else None
    loaded_pairs = []
    split_pairs_material = []
    seen_pair_ids = set()
    for pair in pairs:
        if not isinstance(pair, Mapping):
            raise ValueError("each pair must be an object")
        for key in ("pair_id", "direction", "sender", "receiver", "cells"):
            if key not in pair:
                raise ValueError(f"pair missing required key {key!r}")
        pair_id = pair["pair_id"]
        direction = pair["direction"]
        if not isinstance(pair_id, str) or not pair_id or not isinstance(direction, str) or not direction:
            raise ValueError("pair_id and direction must be non-empty strings")
        if pair_id in seen_pair_ids:
            raise ValueError(f"duplicate pair_id {pair_id!r}")
        seen_pair_ids.add(pair_id)
        sender = _validate_model_descriptor("sender", pair["sender"])
        receiver = _validate_model_descriptor("receiver", pair["receiver"])
        cells = pair["cells"]
        if not isinstance(cells, list) or not cells:
            raise ValueError(f"pair {pair_id!r} cells must be a non-empty list")
        loaded_cells = []
        material_cells = []
        for cell in cells:
            if not isinstance(cell, Mapping):
                raise ValueError("each cell must be an object")
            src_layer = cell.get("src_layer")
            dst_layer = cell.get("dst_layer")
            if not isinstance(src_layer, int) or isinstance(src_layer, bool) or src_layer < 0:
                raise ValueError("cell.src_layer must be a non-negative int")
            if not isinstance(dst_layer, int) or isinstance(dst_layer, bool) or dst_layer < 0:
                raise ValueError("cell.dst_layer must be a non-negative int")
            fixed_ridge_mult = cell.get("ridge_mult")
            if fixed_ridge_mult is not None:
                if isinstance(fixed_ridge_mult, bool) or not isinstance(fixed_ridge_mult, (int, float)):
                    raise ValueError("cell.ridge_mult must be a finite number > 0")
                fixed_ridge_mult = float(fixed_ridge_mult)
                if not math.isfinite(fixed_ridge_mult) or fixed_ridge_mult <= 0.0:
                    raise ValueError("cell.ridge_mult must be a finite number > 0")
            fit_src, fit_tgt, val_src, val_tgt = _load_cell_arrays(cell, root)
            _validate_pair(fit_src, fit_tgt)
            _validate_pair(val_src, val_tgt)
            if fit_src.shape[1] != sender["hidden_dim"]:
                raise ValueError(
                    f"pair {pair_id!r} sender.hidden_dim {sender['hidden_dim']} != fit source dim {fit_src.shape[1]}"
                )
            if fit_tgt.shape[1] != receiver["hidden_dim"]:
                raise ValueError(
                    f"pair {pair_id!r} receiver.hidden_dim {receiver['hidden_dim']} != fit target dim {fit_tgt.shape[1]}"
                )
            if val_src.shape[1] != fit_src.shape[1] or val_tgt.shape[1] != fit_tgt.shape[1]:
                raise ValueError("validation feature dimensions differ from fit dimensions")
            observed_map = cell.get("observed_delta_sym")
            if observed_map is not None:
                if not isinstance(observed_map, Mapping):
                    raise ValueError("cell.observed_delta_sym must be an object mapping map_class -> number")
                for key, value in observed_map.items():
                    if value is not None:
                        try:
                            fv = float(value)
                        except (TypeError, ValueError) as exc:
                            raise ValueError("observed_delta_sym values must be numbers") from exc
                        if not math.isfinite(fv):
                            raise ValueError("observed_delta_sym values must be finite")
            array_shas = {
                "fit_source": _array_sha256(fit_src),
                "fit_target": _array_sha256(fit_tgt),
                "val_source": _array_sha256(val_src),
                "val_target": _array_sha256(val_tgt),
            }
            loaded_cells.append({
                "src_layer": int(src_layer),
                "dst_layer": int(dst_layer),
                "fit_src": fit_src,
                "fit_tgt": fit_tgt,
                "val_src": val_src,
                "val_tgt": val_tgt,
                "observed_map": dict(observed_map) if observed_map is not None else None,
                "fixed_ridge_mult": fixed_ridge_mult,
            })
            material_cell = {
                "src_layer": int(src_layer),
                "dst_layer": int(dst_layer),
                "array_sha256": array_shas,
                "observed_delta_sym": dict(observed_map) if observed_map is not None else None,
            }
            if fixed_ridge_mult is not None:
                material_cell["ridge_mult"] = fixed_ridge_mult
            material_cells.append(material_cell)
        loaded_pairs.append({
            "pair_id": pair_id,
            "direction": direction,
            "sender": sender,
            "receiver": receiver,
            "cells": loaded_cells,
        })
        split_pairs_material.append({
            "pair_id": pair_id,
            "direction": direction,
            "sender": sender,
            "receiver": receiver,
            "cells": material_cells,
        })
    split_material = {"split_id": split_id, "pairs": split_pairs_material}
    computed_split_sha = canonical_json_sha256(split_material)
    expected_split_sha = payload.get("split_sha256")
    if expected_split_sha is not None:
        if not isinstance(expected_split_sha, str) or not _HEX64_RE.match(expected_split_sha):
            raise ValueError("split_sha256 must be 64-char lowercase hex")
        if expected_split_sha != computed_split_sha:
            raise ValueError("split_sha256 does not match canonical split + array contents")
    return {
        "split_id": split_id,
        "source_commit": source_commit,
        "manifest": manifest,
        "seeds": [int(s) for s in seeds],
        "map_classes": list(map_classes),
        "ridge_grid": ridge_grid,
        "pairs": loaded_pairs,
        "split_sha256": computed_split_sha,
    }


def run_atlas_sweep(payload: Mapping[str, Any], base_dir: Optional[Path | str] = None) -> Dict[str, Any]:
    """Validate a dev-input payload, sweep map classes across seeds, and return a result envelope."""
    prepared = _prepare_payload(payload, base_dir)
    map_classes = prepared["map_classes"]
    ridge_grid = prepared["ridge_grid"]
    rows: List[Dict[str, Any]] = []
    deviations: List[str] = []
    for pair in prepared["pairs"]:
        for cell in pair["cells"]:
            src_layer = cell["src_layer"]
            dst_layer = cell["dst_layer"]
            fit_src = cell["fit_src"]
            fit_tgt = cell["fit_tgt"]
            val_src = cell["val_src"]
            val_tgt = cell["val_tgt"]
            observed_map = cell["observed_map"]
            fixed_ridge = cell["fixed_ridge_mult"]
            for seed in prepared["seeds"]:
                for map_class in map_classes:
                    cell_seed = _cell_seed(seed, f"{pair['pair_id']}|{pair['direction']}|{src_layer}|{dst_layer}|{map_class}")
                    fit_kwargs: Dict[str, Any] = {}
                    if map_class == "ridge" and fixed_ridge is not None:
                        fit_kwargs["ridge_mult"] = fixed_ridge
                    fit = fit_atlas_map(
                        map_class,
                        fit_src,
                        fit_tgt,
                        val_source=val_src,
                        val_target=val_tgt,
                        ridge_grid=ridge_grid,
                        seed=cell_seed,
                        **fit_kwargs,
                    )
                    align = evaluate_alignment(val_src, val_tgt, fit)
                    observed = None
                    if observed_map is not None and map_class in observed_map and observed_map[map_class] is not None:
                        observed = float(observed_map[map_class])
                    matrix = fit.matrix.astype(np.float32)
                    rows.append({
                        "pair_id": pair["pair_id"],
                        "direction": pair["direction"],
                        "sender": copy.deepcopy(pair["sender"]),
                        "receiver": copy.deepcopy(pair["receiver"]),
                        "src_layer": int(src_layer),
                        "dst_layer": int(dst_layer),
                        "layer_offset": int(dst_layer - src_layer),
                        "seed": int(seed),
                        "map_class": map_class,
                        "label": "development_exploratory",
                        "status": "measured",
                        "alignment": align,
                        "map": {
                            "dtype": "float32",
                            "bytes": int(matrix.size * 4 + fit.source_mean.size * 4 + fit.target_mean.size * 4),
                            "matrix_elements": int(matrix.size),
                            "seed": fit.metadata.get("seed"),
                            "ridge_mult": fit.metadata.get("ridge_mult"),
                            "scale_factor": fit.metadata.get("scale_factor"),
                        },
                        "map_fit": copy.deepcopy(fit.metadata),
                        "observed_delta_sym": observed,
                    })
    by_class: Dict[str, Dict[str, Any]] = {}
    for mc in map_classes:
        subset = [r for r in rows if r["map_class"] == mc]
        obs_vals = [r["observed_delta_sym"] for r in subset if r["observed_delta_sym"] is not None]
        by_class[mc] = {
            "rows": len(subset),
            "mean_r2_centered": float(np.mean([r["alignment"]["r2_centered"] for r in subset])) if subset else None,
            "mean_cosine_centered": float(np.mean([r["alignment"]["cosine_centered"] for r in subset])) if subset else None,
            "mean_observed_delta_sym": float(np.mean(obs_vals)) if obs_vals else None,
        }
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "DRAFT-RELAY-ATLAS",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": prepared["source_commit"],
        "split": {"split_id": prepared["split_id"], "split_sha256": prepared["split_sha256"]},
        "model_manifest": copy.deepcopy(prepared["manifest"]),
        "seeds": prepared["seeds"],
        "metrics": {
            "row_count": len(rows),
            "rows": rows,
            "summary": {"by_map_class": by_class},
        },
        "uncertainties": {
            "note": "development scaffold only; no confidence intervals or confirmatory inference",
        },
        "deviations": deviations,
        "artifacts": list(payload.get("artifacts") or ["bench/relay_atlas_core.py", "bench/run_relay_atlas.py"]),
        "limits": (
            "Development-only alignment sweep scaffold: does not run model inference or receiver logP evaluation; "
            "observed_delta_sym values must come from a separate development-only receiver run; "
            "no confirmatory split or claim is authorized."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }
