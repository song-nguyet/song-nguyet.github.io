#!/usr/bin/env python3
"""U8 adaptive-attacker privacy/utility/detectability sweep pilot (development-only).

Runs a frozen synthetic threat model (see `bench/splits/u8_privacy_adaptive_threat_model_v2.json`)
with a fixed nearest-centroid counterpart and two defense-aware attackers: diagonal Gaussian
naive Bayes and standardized ridge-linear regression. Reports separate utility, fixed leakage,
adaptive leakage, detectability, bytes, and pooled percentile bootstrap intervals. Synthetic
scores only; no real channel, security proof, hidden split, or confirmatory claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import privacy_frontier as pf
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import privacy_frontier as pf  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u8-privacy-adaptive-threat-model-v2"
THREAT_MODEL_PATH = BENCH_DIR / "splits" / "u8_privacy_adaptive_threat_model_v2.json"
DEFAULT_STRENGTHS: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
DEFAULT_SEEDS: Tuple[int, ...] = (7, 11, 13)
DEFAULT_N_TRAIN = 240
DEFAULT_N_TEST = 120
DEFAULT_BOOTSTRAP_RESAMPLES = 400
FEATURE_DIM = 5
BYTES_BUDGET = 256
RIDGE_LAMBDA = 1.0


def load_threat_model() -> Dict[str, Any]:
    if not THREAT_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing frozen threat model: {THREAT_MODEL_PATH}")
    model = json.loads(THREAT_MODEL_PATH.read_text(encoding="utf-8"))
    if not isinstance(model, dict) or model.get("split_id") != SPLIT_ID:
        raise ValueError("frozen threat model has missing/wrong split_id")
    return model


def threat_model_sha256() -> str:
    return pf.canonical_json_sha256(load_threat_model())


def _centroid_scores(
    train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray
) -> np.ndarray:
    mu0 = train_x[train_y == 0].mean(axis=0)
    mu1 = train_x[train_y == 1].mean(axis=0)
    d0 = np.sum((test_x - mu0) ** 2, axis=1)
    d1 = np.sum((test_x - mu1) ** 2, axis=1)
    return d0 - d1


def gaussian_nb_scores(
    train_x: Any, train_y: Any, test_x: Any
) -> np.ndarray:
    x_tr = np.asarray(train_x, dtype=np.float64)
    x_te = np.asarray(test_x, dtype=np.float64)
    y_tr = np.asarray(train_y, dtype=np.int64)
    if x_tr.ndim != 2 or x_te.ndim != 2 or x_tr.shape[1] != x_te.shape[1]:
        raise ValueError("train/test features must be 2D with matching dimensions")
    if y_tr.shape[0] != x_tr.shape[0] or x_tr.shape[0] < 2:
        raise ValueError("train feature/label lengths must match and be >= 2")
    if not (np.all(np.isfinite(x_tr)) and np.all(np.isfinite(x_te))):
        raise ValueError("features must be finite")
    if set(np.unique(y_tr).tolist()) != {0, 1}:
        raise ValueError("train labels must contain classes 0 and 1")
    mu0 = x_tr[y_tr == 0].mean(axis=0)
    mu1 = x_tr[y_tr == 1].mean(axis=0)
    var0 = np.maximum(x_tr[y_tr == 0].var(axis=0), 1e-3)
    var1 = np.maximum(x_tr[y_tr == 1].var(axis=0), 1e-3)

    def loglik(x: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
        return -0.5 * np.sum(np.log(2.0 * np.pi * var) + (x - mu) ** 2 / var, axis=1)

    return loglik(x_te, mu1, var1) - loglik(x_te, mu0, var0)


def _standardize(train_x: np.ndarray, test_x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = train_x.mean(axis=0)
    sd = train_x.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (train_x - mu) / sd, (test_x - mu) / sd


def ridge_linear_scores(train_x: Any, train_y: Any, test_x: Any) -> np.ndarray:
    x_tr = np.asarray(train_x, dtype=np.float64)
    x_te = np.asarray(test_x, dtype=np.float64)
    y_tr = np.asarray(train_y, dtype=np.float64)
    if x_tr.ndim != 2 or x_te.ndim != 2 or x_tr.shape[1] != x_te.shape[1]:
        raise ValueError("train/test features must be 2D with matching dimensions")
    if y_tr.shape[0] != x_tr.shape[0] or x_tr.shape[0] < 2:
        raise ValueError("train feature/label lengths must match and be >= 2")
    if not (np.all(np.isfinite(x_tr)) and np.all(np.isfinite(x_te))):
        raise ValueError("features must be finite")
    if set(np.unique(y_tr).tolist()) != {0.0, 1.0}:
        raise ValueError("train labels must contain classes 0 and 1")
    tr, te = _standardize(x_tr, x_te)
    d = tr.shape[1]
    design_tr = np.hstack([np.ones((tr.shape[0], 1)), tr])
    design_te = np.hstack([np.ones((te.shape[0], 1)), te])
    reg = np.eye(d + 1, dtype=np.float64) * RIDGE_LAMBDA
    reg[0, 0] = 0.0
    weights = np.linalg.solve(design_tr.T @ design_tr + reg, design_tr.T @ y_tr)
    return design_te @ weights


def _auc_from_scores(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        raise ValueError("labels must contain classes 0 and 1")
    wins = np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])
    return float(wins / (pos.size * neg.size))


def gaussian_nb_auc(
    train_x: Any, train_y: Any, test_x: Any, test_y: Any
) -> float:
    scores = gaussian_nb_scores(train_x, train_y, test_x)
    return _auc_from_scores(np.asarray(test_y, dtype=np.int64), scores)


def ridge_linear_auc(
    train_x: Any, train_y: Any, test_x: Any, test_y: Any
) -> float:
    scores = ridge_linear_scores(train_x, train_y, test_x)
    return _auc_from_scores(np.asarray(test_y, dtype=np.int64), scores)


def _centroid_accuracy(
    train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray
) -> float:
    scores = _centroid_scores(train_x, train_y, test_x)
    pred = (scores > 0.0).astype(np.int64)
    return float(np.mean(pred == test_y))


def _make_data(n: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 8 or n % 2 != 0:
        raise ValueError("n must be an even integer >= 8")
    rng = random.Random(seed)
    labels_y = [0, 1] * (n // 2)
    rng.shuffle(labels_y)
    labels_s: List[int] = []
    for y in labels_y:
        if rng.random() < 0.25:
            labels_s.append(y)
        else:
            labels_s.append(rng.randint(0, 1))
    if len(set(labels_s)) < 2:
        labels_s[0] = 1 - labels_s[0]
    rows: List[List[float]] = []
    for y, s in zip(labels_y, labels_s):
        util = 2.0 * y + rng.gauss(0.0, 0.6)
        private = 2.0 * s + 0.35 * y + rng.gauss(0.0, 0.6)
        shared = 1.1 * y + rng.gauss(0.0, 0.5)
        noise_a = rng.gauss(0.0, 1.0)
        noise_b = rng.gauss(0.0, 1.0)
        rows.append([util, private, shared, noise_a, noise_b])
    return (
        np.asarray(rows, dtype=np.float64),
        np.asarray(labels_y, dtype=np.int64),
        np.asarray(labels_s, dtype=np.int64),
    )


def _apply_defense(x: np.ndarray, strength: float) -> np.ndarray:
    out = x.copy()
    out[:, 1] = out[:, 1] * (1.0 - strength)
    return out


def _detector_auc(strength: float, n: int, seed: int) -> float:
    rng = random.Random(seed)
    channel = [strength * 1.5 + rng.gauss(0.0, 0.7) for _ in range(n)]
    clean = [rng.gauss(0.0, 0.7) for _ in range(n)]
    return _auc_from_scores(
        np.asarray([1] * n + [0] * n, dtype=np.int64),
        np.asarray(channel + clean, dtype=np.float64),
    )


def _bootstrap_utility_samples(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    rng: np.random.Generator,
    resamples: int,
) -> np.ndarray:
    scores = _centroid_scores(train_x, train_y, test_x)
    correct = ((scores > 0.0).astype(np.int64) == test_y).astype(np.float64)
    n = correct.shape[0]
    idx = rng.integers(0, n, size=(resamples, n))
    return correct[idx].mean(axis=1)


def _bootstrap_auc_samples(
    labels: np.ndarray,
    scores: np.ndarray,
    rng: np.random.Generator,
    resamples: int,
) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    pos_idx = np.flatnonzero(labels == 1)
    neg_idx = np.flatnonzero(labels == 0)
    if pos_idx.size == 0 or neg_idx.size == 0:
        raise ValueError("labels must contain classes 0 and 1")
    out = np.empty((resamples,), dtype=np.float64)
    for i in range(resamples):
        ip = rng.choice(pos_idx, size=pos_idx.size, replace=True)
        ineg = rng.choice(neg_idx, size=neg_idx.size, replace=True)
        p = scores[ip]
        q = scores[ineg]
        wins = np.sum(p[:, None] > q[None, :]) + 0.5 * np.sum(p[:, None] == q[None, :])
        out[i] = float(wins / (p.size * q.size))
    return out


def _percentile_ci(samples: np.ndarray, confidence: float) -> List[float]:
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(samples, [alpha, 1.0 - alpha])
    return [float(lo), float(hi)]


def _validate_pilot_inputs(
    *,
    source_commit: Any,
    model_manifest: Any,
    seeds: Any,
    strengths: Any,
    n_train: Any,
    n_test: Any,
    bootstrap_resamples: Any,
) -> Tuple[List[float], List[int]]:
    if not isinstance(source_commit, str) or not HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    if (
        not isinstance(seeds, (list, tuple))
        or not seeds
        or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds)
        or len(set(int(s) for s in seeds)) != len(seeds)
    ):
        raise ValueError("seeds must be a non-empty list of unique ints")
    if isinstance(n_train, bool) or not isinstance(n_train, int) or n_train < 8 or n_train % 2 != 0:
        raise ValueError("n_train must be an even int >= 8")
    if isinstance(n_test, bool) or not isinstance(n_test, int) or n_test < 8 or n_test % 2 != 0:
        raise ValueError("n_test must be an even int >= 8")
    if isinstance(bootstrap_resamples, bool) or not isinstance(bootstrap_resamples, int) or bootstrap_resamples < 1:
        raise ValueError("bootstrap_resamples must be a positive int")
    if not isinstance(strengths, (list, tuple)) or not strengths:
        raise ValueError("strengths must be a non-empty sequence")
    strength_list: List[float] = []
    for value in strengths:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("strengths must contain finite numbers")
        v = float(value)
        if not (0.0 <= v <= 1.0):
            raise ValueError("strengths must be in [0, 1]")
        if v in strength_list:
            raise ValueError("strengths must be unique")
        strength_list.append(v)
    return strength_list, [int(s) for s in seeds]


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    strengths: Sequence[float] = DEFAULT_STRENGTHS,
    n_train: int = DEFAULT_N_TRAIN,
    n_test: int = DEFAULT_N_TEST,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> Dict[str, Any]:
    strength_list, seed_list = _validate_pilot_inputs(
        source_commit=source_commit,
        model_manifest=model_manifest,
        seeds=seeds,
        strengths=strengths,
        n_train=n_train,
        n_test=n_test,
        bootstrap_resamples=bootstrap_resamples,
    )
    frozen = load_threat_model()
    confidence = float(frozen["bootstrap"]["confidence"])
    split_hash = pf.canonical_json_sha256(frozen)

    deviations: List[str] = []
    if n_train != int(frozen["data"]["n_train"]):
        deviations.append(f"n_train={n_train} differs from frozen threat model")
    if n_test != int(frozen["data"]["n_test"]):
        deviations.append(f"n_test={n_test} differs from frozen threat model")
    if seed_list != [int(s) for s in frozen["data"]["seeds"]]:
        deviations.append(f"seeds={seed_list} differs from frozen threat model")
    if strength_list != [float(s) for s in frozen["defense"]["strengths"]]:
        deviations.append("strengths differ from frozen threat model")
    if bootstrap_resamples != int(frozen["bootstrap"]["resamples"]):
        deviations.append(
            f"bootstrap_resamples={bootstrap_resamples} differs from frozen threat model"
        )

    collected: Dict[int, Dict[str, List[np.ndarray]]] = {
        idx: {
            "utility": [],
            "leakage_fixed_auc": [],
            "leakage_adaptive_auc": [],
            "leakage_adaptive_ridge_auc": [],
            "detectability_auc": [],
        }
        for idx in range(len(strength_list))
    }
    per_seed_records: Dict[int, List[Dict[str, Any]]] = {
        idx: [] for idx in range(len(strength_list))
    }

    for seed in seed_list:
        train_x, train_y, train_s = _make_data(n_train, seed * 1009 + 1)
        test_x, test_y, test_s = _make_data(n_test, seed * 1009 + 2)
        for idx, strength in enumerate(strength_list):
            tr = _apply_defense(train_x, strength)
            te = _apply_defense(test_x, strength)
            util = _centroid_accuracy(tr, train_y, te, test_y)
            fixed_scores = _centroid_scores(tr, train_s, te)
            nb_scores = gaussian_nb_scores(tr, train_s, te)
            ridge_scores = ridge_linear_scores(tr, train_s, te)
            fixed_auc = _auc_from_scores(test_s, fixed_scores)
            nb_auc = _auc_from_scores(test_s, nb_scores)
            ridge_auc = _auc_from_scores(test_s, ridge_scores)
            detect = _detector_auc(
                strength, n_test, seed * 1009 + 200 + idx
            )
            boot_rng = np.random.default_rng(
                seed * 100003 + int(round(strength * 1000)) * 17 + 23
            )
            util_boot = _bootstrap_utility_samples(
                tr, train_y, te, test_y, boot_rng, bootstrap_resamples
            )
            fixed_boot = _bootstrap_auc_samples(
                test_s, fixed_scores, boot_rng, bootstrap_resamples
            )
            nb_boot = _bootstrap_auc_samples(
                test_s, nb_scores, boot_rng, bootstrap_resamples
            )
            ridge_boot = _bootstrap_auc_samples(
                test_s, ridge_scores, boot_rng, bootstrap_resamples
            )
            bucket = collected[idx]
            bucket["utility"].append(util_boot)
            bucket["leakage_fixed_auc"].append(fixed_boot)
            bucket["leakage_adaptive_auc"].append(nb_boot)
            bucket["leakage_adaptive_ridge_auc"].append(ridge_boot)
            bucket["detectability_auc"].append(np.full(bootstrap_resamples, detect))
            per_seed_records[idx].append({
                "seed": int(seed),
                "utility": float(util),
                "leakage_fixed_auc": float(fixed_auc),
                "leakage_adaptive_auc": float(nb_auc),
                "leakage_adaptive_ridge_auc": float(ridge_auc),
                "detectability_auc": float(detect),
            })

    points: List[Dict[str, Any]] = []
    for idx, strength in enumerate(strength_list):
        records = per_seed_records[idx]
        point: Dict[str, Any] = {
            "id": f"defense_{strength:.2f}",
            "strength": float(strength),
            "bytes": BYTES_BUDGET,
            "per_seed": records,
        }
        ci: Dict[str, List[float]] = {}
        for metric in (
            "utility",
            "leakage_fixed_auc",
            "leakage_adaptive_auc",
            "leakage_adaptive_ridge_auc",
            "detectability_auc",
        ):
            point[metric] = float(np.mean([r[metric] for r in records]))
            pooled = np.concatenate(collected[idx][metric])
            ci[metric] = _percentile_ci(pooled, confidence)
        point["ci95"] = ci
        points.append(point)

    frontier = pf.pareto_frontier(
        points,
        maximize=("utility",),
        minimize=(
            "leakage_adaptive_auc",
            "leakage_fixed_auc",
            "detectability_auc",
            "bytes",
        ),
    )
    report: Dict[str, Any] = {
        "schema_version": pf.RESULT_ENVELOPE_SCHEMA,
        "study_id": "U8-PRIVACY-FRONTIER",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {
            "split_id": SPLIT_ID,
            "split_sha256": split_hash,
            "threat_model_path": (
                THREAT_MODEL_PATH.relative_to(BENCH_DIR.parent).as_posix()
            ),
        },
        "model_manifest": copy.deepcopy(model_manifest),
        "seeds": seed_list,
        "metrics": {
            "row_count": len(points),
            "rows": points,
            "frontier": frontier["frontier"],
            "dominated": frontier["dominated"],
            "objectives": {
                "maximize": ["utility"],
                "minimize": [
                    "leakage_adaptive_auc",
                    "leakage_fixed_auc",
                    "detectability_auc",
                    "bytes",
                ],
            },
            "bootstrap": {
                "resamples": int(bootstrap_resamples),
                "confidence": confidence,
                "method": "percentile bootstrap over held-out rows; AUC stratified by sensitive label; pooled across seeds for aggregate intervals",
            },
            "harness": {
                "n_train": int(n_train),
                "n_test": int(n_test),
                "feature_dim": FEATURE_DIM,
                "feature_layout": [
                    "utility_signal",
                    "private_signal",
                    "shared_utility",
                    "noise_a",
                    "noise_b",
                ],
                "defense": "multiply private_signal feature by (1 - strength)",
                "fixed_attacker": "nearest-centroid attribute inference on raw features",
                "primary_adaptive_attacker": "diagonal Gaussian naive Bayes on defended features (leakage_adaptive_auc)",
                "secondary_adaptive_attacker": "train-standardized ridge linear regression (lambda 1.0) on defended features (leakage_adaptive_ridge_auc)",
                "utility_classifier": "nearest-centroid class accuracy on held-out rows",
                "detector": "synthetic channel-vs-clean score ROC AUC",
                "strengths": strength_list,
                "base_seed": seed_list[0],
            },
        },
        "uncertainties": {
            "method": (
                "frozen synthetic threat model with fixed and defense-aware attackers; "
                "percentile bootstrap intervals over held-out rows pooled across seeds"
            ),
            "note": (
                "synthetic finite-sample pilot; intervals are descriptive, not confirmatory; "
                "no arbitrary-adversary guarantee"
            ),
        },
        "deviations": deviations,
        "artifacts": [
            "bench/privacy_adaptive_pilot.py",
            "bench/splits/u8_privacy_adaptive_threat_model_v2.json",
            "bench/results/wave5_u8_privacy_adaptive_sweep_v2.json",
            "bench/PRIVACY_FRONTIER_PILOT_V2.md",
        ],
        "limits": (
            "Development-only synthetic adaptive-attacker sweep on a frozen hand-built 5-D "
            "feature channel: finite attacker family (nearest centroid, diagonal Gaussian NB, "
            "ridge linear), synthetic detector, descriptive bootstrap intervals, no real "
            "latent model/channel, no arbitrary-adversary or production privacy/security proof, "
            "no hidden split, no confirmatory claim, and no CLAIMS.md or Baseline 2026 change."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--strengths", type=float, nargs="+", default=list(DEFAULT_STRENGTHS))
    parser.add_argument("--n-train", type=int, default=DEFAULT_N_TRAIN)
    parser.add_argument("--n-test", type=int, default=DEFAULT_N_TEST)
    parser.add_argument(
        "--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES
    )
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        model_manifest=[{
            "id": "synthetic-adaptive-privacy-channel",
            "revision": "v2-dev",
            "note": "hand-built 5-D feature channel; no pretrained model",
        }],
        seeds=args.seeds,
        strengths=args.strengths,
        n_train=args.n_train,
        n_test=args.n_test,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    digest = write_strict_json(args.out_result, report)
    rows = report["metrics"]["rows"]
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "frontier_ids": [row["id"] for row in report["metrics"]["frontier"]],
        "endpoints": {
            "low": {k: rows[0][k] for k in ("utility", "leakage_fixed_auc", "leakage_adaptive_auc", "leakage_adaptive_ridge_auc", "detectability_auc")},
            "high": {k: rows[-1][k] for k in ("utility", "leakage_fixed_auc", "leakage_adaptive_auc", "leakage_adaptive_ridge_auc", "detectability_auc")},
        },
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
