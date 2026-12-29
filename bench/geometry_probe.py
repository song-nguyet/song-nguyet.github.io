#!/usr/bin/env python3
"""U2 geometry-probe development scaffold: measurable geometry vs held-out relay outcome.

Computes pre-registerable classical geometry proxies from aligned fit/val activation blocks
(participation ratio, Gaussian Fisher covariance proxies, anisotropy, canonical correlations,
principal angles) and evaluates leave-one-cell-out linear prediction of an observed development
outcome against a constant baseline. Development-only scaffold: no task-utility claim, no hidden
split, no confirmatory claim.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

try:
    from bench.relay_atlas_core import evaluate_prediction
except ImportError:  # executed directly from bench/
    from relay_atlas_core import evaluate_prediction  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _validate_activation_matrix(name: str, value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be a 2D array with >= 2 rows and >= 1 column, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _covariance(xc: np.ndarray) -> np.ndarray:
    n = max(1, xc.shape[0] - 1)
    return (xc.T @ xc) / n


def _covariance_metrics(xc: np.ndarray) -> Dict[str, float]:
    cov = _covariance(xc)
    vals = np.linalg.eigvalsh(cov)
    vals = np.clip(vals, 0.0, None)
    total = float(np.sum(vals))
    if total <= 0.0:
        return {"participation_ratio": 0.0, "fisher_trace": 0.0, "anisotropy": 0.0}
    participation = float((total * total) / (float(np.sum(vals * vals)) + 1e-18))
    return {
        "participation_ratio": participation,
        "fisher_trace": total,
        "anisotropy": float(np.max(vals) / (np.mean(vals) + 1e-18)),
    }


def _inv_sqrt_psd(cov: np.ndarray, reg: float) -> np.ndarray:
    vals, vecs = np.linalg.eigh(cov)
    floor = max(reg, 1e-12)
    vals = np.clip(vals, floor, None)
    return vecs @ np.diag(vals ** -0.5) @ vecs.T


def compute_geometry(source: Any, target: Any) -> Dict[str, float]:
    """Compute deterministic geometry descriptors for one aligned source/target block."""
    src = _validate_activation_matrix("source", source)
    tgt = _validate_activation_matrix("target", target)
    if src.shape[0] != tgt.shape[0]:
        raise ValueError(f"source/target row mismatch: {src.shape[0]} vs {tgt.shape[0]}")
    src_c = src - src.mean(0, keepdims=True)
    tgt_c = tgt - tgt.mean(0, keepdims=True)
    src_metrics = _covariance_metrics(src_c)
    tgt_metrics = _covariance_metrics(tgt_c)
    cov_s = _covariance(src_c)
    cov_t = _covariance(tgt_c)
    reg_s = max(1e-6 * float(np.trace(cov_s)) / max(1, cov_s.shape[0]), 1e-12)
    reg_t = max(1e-6 * float(np.trace(cov_t)) / max(1, cov_t.shape[0]), 1e-12)
    inv_s = _inv_sqrt_psd(cov_s, reg_s)
    inv_t = _inv_sqrt_psd(cov_t, reg_t)
    cross = (src_c.T @ tgt_c) / max(1, src_c.shape[0] - 1)
    canonical = np.linalg.svd(inv_s @ cross @ inv_t, compute_uv=False)
    canonical = np.clip(canonical, 0.0, 1.0)
    angles = np.arccos(canonical)
    out: Dict[str, float] = {
        "source_participation_ratio": src_metrics["participation_ratio"],
        "target_participation_ratio": tgt_metrics["participation_ratio"],
        "source_fisher_trace": src_metrics["fisher_trace"],
        "target_fisher_trace": tgt_metrics["fisher_trace"],
        "source_anisotropy": src_metrics["anisotropy"],
        "target_anisotropy": tgt_metrics["anisotropy"],
        "mean_canonical_correlation": float(np.mean(canonical)),
        "mean_canonical_r2": float(np.mean(canonical * canonical)),
        "principal_angle_mean_rad": float(np.mean(angles)),
        "source_dim": float(src.shape[1]),
        "target_dim": float(tgt.shape[1]),
    }
    return {k: float(v) for k, v in out.items()}


def _validate_feature_rows(rows: Sequence[Mapping[str, Any]], outcome_key: str) -> Tuple[List[str], List[Dict[str, float]], List[float]]:
    if not isinstance(rows, (list, tuple)) or len(rows) < 3:
        raise ValueError("need at least 3 feature rows for leave-one-out prediction")
    feature_names: List[str] | None = None
    features: List[Dict[str, float]] = []
    outcomes: List[float] = []
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {i} must be an object")
        feats = row.get("features")
        if not isinstance(feats, Mapping) or not feats:
            raise ValueError(f"row {i}.features must be a non-empty object")
        names = sorted(feats)
        if feature_names is None:
            feature_names = names
        elif names != feature_names:
            raise ValueError("all rows must have the same feature names")
        clean: Dict[str, float] = {}
        for name in names:
            val = feats[name]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"row {i} feature {name!r} must be finite")
            clean[name] = float(val)
        outcome = row.get(outcome_key)
        if isinstance(outcome, bool) or not isinstance(outcome, (int, float)) or not math.isfinite(float(outcome)):
            raise ValueError(f"row {i}.{outcome_key} must be finite")
        features.append(clean)
        outcomes.append(float(outcome))
    assert feature_names is not None
    return feature_names, features, outcomes


def _fit_predict_loo(train_features: List[List[float]], train_y: List[float], test_features: List[float]) -> float:
    x = np.asarray(train_features, dtype=np.float64)
    y = np.asarray(train_y, dtype=np.float64)
    design = np.column_stack([np.ones(len(x)), x])
    try:
        coef, _res, _rank, _s = np.linalg.lstsq(design, y, rcond=None)
        pred = float(np.dot(np.array([1.0] + list(test_features)), coef))
        if math.isfinite(pred):
            return pred
    except np.linalg.LinAlgError:
        pass
    return float(np.mean(y))


def evaluate_feature_predictions(rows: Sequence[Mapping[str, Any]], *, outcome_key: str = "outcome") -> Dict[str, Any]:
    """Leave-one-cell-out OLS prediction per feature and multivariate; MAE/Spearman via core."""
    feature_names, features, outcomes = _validate_feature_rows(rows, outcome_key)
    n = len(rows)
    predictions_by_feature: Dict[str, List[float]] = {name: [] for name in feature_names}
    multivariate_pred: List[float] = []
    required_cells = len(feature_names) + 2
    multivariate_supported = n >= required_cells
    for i in range(n):
        train_rows = [j for j in range(n) if j != i]
        train_y = [outcomes[j] for j in train_rows]
        if multivariate_supported:
            all_train = [[features[j][name] for name in feature_names] for j in train_rows]
            multivariate_pred.append(_fit_predict_loo(all_train, train_y, [features[i][name] for name in feature_names]))
        for name in feature_names:
            x_train = [[features[j][name]] for j in train_rows]
            predictions_by_feature[name].append(_fit_predict_loo(x_train, train_y, [features[i][name]]))
    if multivariate_supported:
        multivariate_out: Dict[str, Any] = evaluate_prediction(multivariate_pred, outcomes)
    else:
        multivariate_out = {
            "n": n,
            "status": "insufficient_cells",
            "required_cells": required_cells,
            "note": "skip multivariate LOO OLS to avoid underdetermined overfitting; per-feature predictions remain available",
        }
    return {
        "n": n,
        "features": {
            name: evaluate_prediction(predictions_by_feature[name], outcomes)
            for name in feature_names
        },
        "multivariate_linear": multivariate_out,
    }


def run_geometry_probe(
    cells: Sequence[Mapping[str, Any]],
    *,
    split_id: str,
    source_commit: str,
    model_manifest: Any,
    seeds: Sequence[int],
    outcome_key: str = "outcome",
) -> Dict[str, Any]:
    """Compute geometry features for cells and emit a development-only result envelope."""
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    if not isinstance(cells, (list, tuple)) or len(cells) < 3:
        raise ValueError("cells must contain at least 3 entries for prediction")
    feature_rows: List[Dict[str, Any]] = []
    split_material: List[Dict[str, Any]] = []
    seen_ids = set()
    for idx, cell in enumerate(cells):
        if not isinstance(cell, Mapping):
            raise ValueError(f"cell {idx} must be an object")
        cell_id = cell.get("cell_id")
        if not isinstance(cell_id, str) or not cell_id:
            raise ValueError(f"cell {idx}.cell_id must be a non-empty string")
        if cell_id in seen_ids:
            raise ValueError(f"duplicate cell_id {cell_id!r}")
        seen_ids.add(cell_id)
        src = _validate_activation_matrix(f"{cell_id}.source", cell.get("source"))
        tgt = _validate_activation_matrix(f"{cell_id}.target", cell.get("target"))
        features = compute_geometry(src, tgt)
        outcome = cell.get(outcome_key)
        if isinstance(outcome, bool) or not isinstance(outcome, (int, float)) or not math.isfinite(float(outcome)):
            raise ValueError(f"cell {cell_id!r}.{outcome_key} must be finite")
        feature_rows.append({"cell_id": cell_id, "features": features, outcome_key: float(outcome)})
        split_material.append({
            "cell_id": cell_id,
            "feature_sha256": canonical_json_sha256(features),
            "outcome": float(outcome),
            "shape": [int(src.shape[0]), int(src.shape[1]), int(tgt.shape[1])],
        })
    predictions = evaluate_feature_predictions(feature_rows, outcome_key=outcome_key)
    split_sha = canonical_json_sha256({"split_id": split_id, "cells": split_material})
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "U2-GEOMETRY-PROBE",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {"split_id": split_id, "split_sha256": split_sha},
        "model_manifest": copy.deepcopy(model_manifest),
        "seeds": [int(s) for s in seeds],
        "metrics": {
            "row_count": len(feature_rows),
            "outcome_key": outcome_key,
            "rows": feature_rows,
            "predictions": predictions,
        },
        "uncertainties": {
            "method": "leave-one-cell-out OLS across cells; point MAE and Spearman only",
            "note": "small-n development probe; no confidence intervals or confirmatory inference",
        },
        "deviations": [],
        "artifacts": ["bench/geometry_probe.py", "bench/GEOMETRY_PROBE.md"],
        "limits": (
            "Development-only geometry-prediction scaffold: leave-one-cell-out on synthetic/dev cells, "
            "no task utility, no hidden split, no confirmatory claim. Geometry metrics are classical "
            "covariance/subspace proxies, not physical or causal evidence."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }
