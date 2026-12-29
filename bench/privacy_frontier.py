#!/usr/bin/env python3
"""U8 privacy-utility-detectability frontier development scaffold.

Pure-NumPy evaluation primitives for synthetic leakage/detectability/utility points:
- ROC AUC and TPR at a fixed false-positive rate;
- Gaussian nearest-centroid attribute-inference attacker score/AUC;
- Pareto frontier with explicit maximize/minimize objectives and cluster bootstrap CI helper.

Development-only: no threat-model completeness or security guarantee is implied; no hidden split
and no confirmatory claim.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _validate_scores(name: str, scores: Any) -> List[float]:
    if not isinstance(scores, (list, tuple, np.ndarray)) or len(scores) == 0:
        raise ValueError(f"{name} must be a non-empty score sequence")
    out: List[float] = []
    for value in scores:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must contain finite numbers")
        out.append(float(value))
    return out


def roc_auc(positive_scores: Any, negative_scores: Any) -> float:
    pos = _validate_scores("positive_scores", positive_scores)
    neg = _validate_scores("negative_scores", negative_scores)
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def tpr_at_fpr(positive_scores: Any, negative_scores: Any, *, max_fpr: float = 0.05) -> float:
    pos = _validate_scores("positive_scores", positive_scores)
    neg = _validate_scores("negative_scores", negative_scores)
    if isinstance(max_fpr, bool) or not isinstance(max_fpr, (int, float)) or not math.isfinite(float(max_fpr)):
        raise ValueError("max_fpr must be finite")
    fpr_limit = float(max_fpr)
    if not (0.0 < fpr_limit < 1.0):
        raise ValueError("max_fpr must satisfy 0 < max_fpr < 1")
    thresholds = sorted(set(pos + neg), reverse=True)
    best = 0.0
    for threshold in thresholds:
        tpr = sum(1 for p in pos if p >= threshold) / len(pos)
        fpr = sum(1 for n in neg if n >= threshold) / len(neg)
        if fpr <= fpr_limit and tpr > best:
            best = tpr
    return best


def attribute_inference_auc(
    train_x: Any,
    train_y: Any,
    test_x: Any,
    test_y: Any,
) -> float:
    """Nearest-centroid Gaussian attacker score: positive-class distance margin ROC AUC."""
    x_tr = np.asarray(train_x, dtype=np.float64)
    x_te = np.asarray(test_x, dtype=np.float64)
    y_tr = np.asarray(train_y, dtype=np.int64)
    y_te = np.asarray(test_y, dtype=np.int64)
    if x_tr.ndim != 2 or x_te.ndim != 2 or x_tr.shape[0] < 2 or x_te.shape[1] != x_tr.shape[1]:
        raise ValueError("train/test features must be 2D with matching dimensions and >= 2 train rows")
    if y_tr.shape[0] != x_tr.shape[0] or y_te.shape[0] != x_te.shape[0]:
        raise ValueError("feature/label lengths must match")
    if not np.all(np.isfinite(x_tr)) or not np.all(np.isfinite(x_te)):
        raise ValueError("features must be finite")
    if set(np.unique(y_tr).tolist()) != {0, 1} or set(np.unique(y_te).tolist()) != {0, 1}:
        raise ValueError("train and test labels must both contain classes 0 and 1")
    mu0 = x_tr[y_tr == 0].mean(axis=0)
    mu1 = x_tr[y_tr == 1].mean(axis=0)
    d0 = np.sum((x_te - mu0) ** 2, axis=1)
    d1 = np.sum((x_te - mu1) ** 2, axis=1)
    scores = d0 - d1  # higher score => more likely class 1
    return roc_auc(scores[y_te == 1].tolist(), scores[y_te == 0].tolist())


def _validate_objectives(maximize: Sequence[str], minimize: Sequence[str]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    max_list = tuple(maximize)
    min_list = tuple(minimize)
    if not max_list and not min_list:
        raise ValueError("at least one maximize or minimize objective is required")
    if set(max_list) & set(min_list):
        raise ValueError("an objective cannot be both maximized and minimized")
    if any(not isinstance(name, str) or not name for name in max_list + min_list):
        raise ValueError("objective names must be non-empty strings")
    return max_list, min_list


def pareto_frontier(
    rows: Sequence[Mapping[str, Any]],
    *,
    maximize: Sequence[str] = ("utility",),
    minimize: Sequence[str] = ("leakage", "detectability"),
) -> Dict[str, List[Dict[str, Any]]]:
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("rows must be a non-empty sequence")
    max_obj, min_obj = _validate_objectives(maximize, minimize)
    objectives = max_obj + min_obj
    parsed: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {i} must be an object")
        clean = copy.deepcopy(dict(row))
        for name in objectives:
            val = clean.get(name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"row {i} objective {name!r} must be finite")
            clean[name] = float(val)
        parsed.append(clean)
    frontier: List[Dict[str, Any]] = []
    dominated: List[Dict[str, Any]] = []
    for i, row in enumerate(parsed):
        is_dominated = False
        for j, other in enumerate(parsed):
            if i == j:
                continue
            no_worse = True
            strictly_better = False
            for name in max_obj:
                if other[name] < row[name]:
                    no_worse = False
                    break
                if other[name] > row[name]:
                    strictly_better = True
            if no_worse:
                for name in min_obj:
                    if other[name] > row[name]:
                        no_worse = False
                        break
                    if other[name] < row[name]:
                        strictly_better = True
            if no_worse and strictly_better:
                is_dominated = True
                break
        (dominated if is_dominated else frontier).append(copy.deepcopy(row))
    return {"frontier": frontier, "dominated": dominated}


def _validate_points(points: Sequence[Mapping[str, Any]], objectives: Sequence[str]) -> List[Dict[str, Any]]:
    if not isinstance(points, (list, tuple)) or not points:
        raise ValueError("points must be a non-empty list")
    out: List[Dict[str, Any]] = []
    seen = set()
    for i, point in enumerate(points):
        if not isinstance(point, Mapping):
            raise ValueError(f"points[{i}] must be an object")
        pid = point.get("id")
        if not isinstance(pid, str) or not pid:
            raise ValueError(f"points[{i}].id must be a non-empty string")
        if pid in seen:
            raise ValueError(f"duplicate point id {pid!r}")
        seen.add(pid)
        clean = copy.deepcopy(dict(point))
        for name in objectives:
            if name == "id":
                continue
            val = clean.get(name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"points[{i}] objective {name!r} must be finite")
            clean[name] = float(val)
        out.append(clean)
    return out


def build_privacy_report(
    points: Sequence[Mapping[str, Any]],
    *,
    split_id: str,
    source_commit: str,
    model_manifest: Any,
    seeds: Sequence[int],
    maximize: Sequence[str] = ("utility",),
    minimize: Sequence[str] = ("leakage_auc", "detectability_auc", "bytes"),
) -> Dict[str, Any]:
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    max_obj, min_obj = _validate_objectives(maximize, minimize)
    parsed = _validate_points(points, max_obj + min_obj)
    frontier = pareto_frontier(parsed, maximize=max_obj, minimize=min_obj)
    split_sha = canonical_json_sha256({"split_id": split_id, "points": parsed})
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "U8-PRIVACY-FRONTIER",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {"split_id": split_id, "split_sha256": split_sha},
        "model_manifest": copy.deepcopy(model_manifest),
        "seeds": [int(s) for s in seeds],
        "metrics": {
            "row_count": len(parsed),
            "rows": parsed,
            "frontier": frontier["frontier"],
            "dominated": frontier["dominated"],
            "objectives": {"maximize": list(max_obj), "minimize": list(min_obj)},
        },
        "uncertainties": {
            "method": "development point frontier only; ROC AUC / fixed-FPR TPR use finite synthetic scores",
            "note": "no attacker generalization, bootstrap interval, adaptive red-team, or confirmatory inference",
        },
        "deviations": [],
        "artifacts": ["bench/privacy_frontier.py", "bench/PRIVACY_FRONTIER.md"],
        "limits": (
            "Development-only privacy/utility/detectability frontier scaffold: synthetic scores and "
            "thresholds; no production-security, cryptographic, or privacy proof; no hidden split; "
            "no confirmatory claim. Utility, leakage and detectability are reported separately."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }
