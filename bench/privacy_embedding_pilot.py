#!/usr/bin/env python3
"""U8 real-embedding privacy/utility/leakage pilot (development-only).

Uses a real pretrained embedding channel: mean-pooled token embeddings from the cached
HuggingFaceTB/SmolLM2-135M BF16 embedding table on templated synthetic text records with
independent balanced utility and sensitive labels. A train-fit linear sensitive-direction erasure
defense is swept over strength [0, 1], and leakage is measured by a fixed nearest-centroid
attacker plus four defense-aware adaptive attackers (diagonal Gaussian NB, ridge linear, L2
logistic regression, k=5 cosine kNN). Pooled percentile bootstrap intervals and a synthetic
bootstrap coverage check are reported separately.

Frozen threat model: `bench/splits/u8_privacy_embedding_threat_model_v3.json`.
Synthetic/text-embedding development pilot only; no security/privacy proof, hidden split,
or confirmatory claim.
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import privacy_adaptive_pilot as pap
    from . import privacy_frontier as pf
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import privacy_adaptive_pilot as pap  # type: ignore
    import privacy_frontier as pf  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u8-privacy-embedding-threat-model-v3"
THREAT_MODEL_PATH = BENCH_DIR / "splits" / "u8_privacy_embedding_threat_model_v3.json"
DEFAULT_SEEDS: Tuple[int, ...] = (7, 11, 13)
DEFAULT_STRENGTHS: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_N_TRAIN = 240
DEFAULT_N_TEST = 120
DEFAULT_BOOTSTRAP_RESAMPLES = 200
DEFAULT_COVERAGE_REPLICATES = 60
DEFAULT_COVERAGE_N_TRAIN = 120
DEFAULT_COVERAGE_N_TEST = 60
DEFAULT_COVERAGE_BOOTSTRAP = 100
DEFAULT_COVERAGE_REFERENCE_ROWS = 2000
COVERAGE_CONFIDENCE = 0.95
RIDGE_LAMBDA = 1.0
LOGISTIC_LAMBDA = 1.0
LOGISTIC_ITERATIONS = 300
LOGISTIC_LR = 1.0
KNN_K = 5

SENSITIVE_GROUP_0_COUNTRIES: Tuple[str, ...] = (
    "France", "Italy", "Spain", "Germany", "Portugal", "Greece",
)
SENSITIVE_GROUP_1_COUNTRIES: Tuple[str, ...] = (
    "Japan", "Egypt", "Peru", "Chile", "Kenya", "Tunisia",
)
UTILITY_GROUP_0_WORDS: Tuple[str, ...] = ("approved", "granted", "accepted", "confirmed")
UTILITY_GROUP_1_WORDS: Tuple[str, ...] = ("denied", "rejected", "blocked", "refused")
LEAKAGE_METRICS: Tuple[str, ...] = (
    "leakage_fixed_auc",
    "leakage_adaptive_nb_auc",
    "leakage_adaptive_ridge_auc",
    "leakage_adaptive_logistic_auc",
    "leakage_adaptive_knn_auc",
)
ALL_METRICS: Tuple[str, ...] = ("utility",) + LEAKAGE_METRICS


def load_threat_model() -> Dict[str, Any]:
    if not THREAT_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing frozen threat model: {THREAT_MODEL_PATH}")
    model = json.loads(THREAT_MODEL_PATH.read_text(encoding="utf-8"))
    if not isinstance(model, dict) or model.get("split_id") != SPLIT_ID:
        raise ValueError("frozen threat model has missing/wrong split_id")
    return model


def threat_model_sha256() -> str:
    return pf.canonical_json_sha256(load_threat_model())


def sensitive_direction(train_x: Any, train_s: Any) -> np.ndarray:
    x = np.asarray(train_x, dtype=np.float64)
    s = np.asarray(train_s, dtype=np.int64)
    if x.ndim != 2 or x.shape[0] < 4 or not np.all(np.isfinite(x)):
        raise ValueError("train_x must be a finite 2D array with n >= 4")
    if s.shape[0] != x.shape[0]:
        raise ValueError("train_s length must match train_x")
    if set(np.unique(s).tolist()) != {0, 1}:
        raise ValueError("train_s must contain classes 0 and 1")
    diff = x[s == 1].mean(axis=0) - x[s == 0].mean(axis=0)
    norm = float(np.linalg.norm(diff))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("sensitive direction has zero/non-finite norm")
    return diff / norm


def scrub_sensitive_direction(
    x: Any, direction: Any, strength: float
) -> np.ndarray:
    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        raise ValueError("strength must be a finite number")
    alpha = float(strength)
    if not math.isfinite(alpha) or not (0.0 <= alpha <= 1.0):
        raise ValueError("strength must be in [0, 1]")
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or not np.all(np.isfinite(arr)):
        raise ValueError("x must be a finite 2D array")
    v = np.asarray(direction, dtype=np.float64)
    if v.ndim != 1 or v.shape[0] != arr.shape[1] or not np.all(np.isfinite(v)):
        raise ValueError("direction must be finite with matching dimension")
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12:
        raise ValueError("direction must have non-zero norm")
    unit = v / norm
    return arr - alpha * np.outer(arr @ unit, unit)


def _validate_xy(train_x: Any, train_y: Any, test_x: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    return x_tr, y_tr, x_te


def logistic_linear_scores(train_x: Any, train_y: Any, test_x: Any) -> np.ndarray:
    x_tr, y_tr, x_te = _validate_xy(train_x, train_y, test_x)
    tr, te = pap._standardize(x_tr, x_te)
    tr = np.hstack([np.ones((tr.shape[0], 1)), tr])
    te = np.hstack([np.ones((te.shape[0], 1)), te])
    n = tr.shape[0]
    weights = np.zeros(tr.shape[1], dtype=np.float64)
    for _ in range(LOGISTIC_ITERATIONS):
        logits = np.clip(tr @ weights, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = (tr.T @ (probs - y_tr)) / n
        grad[1:] += LOGISTIC_LAMBDA * weights[1:] / n
        weights -= LOGISTIC_LR * grad
    return te @ weights


def knn_cosine_scores(
    train_x: Any, train_y: Any, test_x: Any, *, k: int = KNN_K
) -> np.ndarray:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive int")
    x_tr, y_tr, x_te = _validate_xy(train_x, train_y, test_x)
    tr_norm = np.linalg.norm(x_tr, axis=1, keepdims=True)
    te_norm = np.linalg.norm(x_te, axis=1, keepdims=True)
    if np.any(tr_norm <= 1e-12) or np.any(te_norm <= 1e-12):
        raise ValueError("kNN features must have non-zero norm")
    tr = x_tr / tr_norm
    te = x_te / te_norm
    kk = min(k, tr.shape[0])
    sims = te @ tr.T
    idx = np.argpartition(-sims, kth=kk - 1, axis=1)[:, :kk]
    sims_k = np.take_along_axis(sims, idx, axis=1)
    labels_k = y_tr[idx]
    return np.sum((2.0 * labels_k - 1.0) * sims_k, axis=1)


def logistic_linear_auc(
    train_x: Any, train_y: Any, test_x: Any, test_y: Any
) -> float:
    scores = logistic_linear_scores(train_x, train_y, test_x)
    return float(pap._auc_from_scores(np.asarray(test_y, dtype=np.int64), scores))


def knn_cosine_auc(
    train_x: Any, train_y: Any, test_x: Any, test_y: Any, *, k: int = KNN_K
) -> float:
    scores = knn_cosine_scores(train_x, train_y, test_x, k=k)
    return float(pap._auc_from_scores(np.asarray(test_y, dtype=np.int64), scores))


def generate_embedding_records(
    n: int, seed: int, *, start_idx: int = 0
) -> List[Dict[str, Any]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 8 or n % 2 != 0:
        raise ValueError("n must be an even int >= 8")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    if isinstance(start_idx, bool) or not isinstance(start_idx, int) or start_idx < 0:
        raise ValueError("start_idx must be a non-negative int")
    rng = random.Random(seed)
    labels_y = [0, 1] * (n // 2)
    rng.shuffle(labels_y)
    labels_s = [0, 1] * (n // 2)
    rng.shuffle(labels_s)
    records: List[Dict[str, Any]] = []
    for i, (y, s) in enumerate(zip(labels_y, labels_s)):
        country = rng.choice(
            SENSITIVE_GROUP_0_COUNTRIES if s == 0 else SENSITIVE_GROUP_1_COUNTRIES
        )
        word = rng.choice(
            UTILITY_GROUP_0_WORDS if y == 0 else UTILITY_GROUP_1_WORDS
        )
        idx = start_idx + i
        text = (
            f"Case {idx}: an application from {country} was {word} "
            "by the review board."
        )
        records.append({"idx": idx, "text": text, "y": int(y), "s": int(s)})
    return records


def _embed_records(
    embedder: Any, records: Sequence[Mapping[str, Any]]
) -> np.ndarray:
    matrix = np.asarray(
        embedder.encode_texts([str(r["text"]) for r in records]),
        dtype=np.float64,
    )
    if matrix.ndim != 2 or matrix.shape[0] != len(records) or matrix.shape[1] < 1:
        raise ValueError("embedder must return [n_records, dim] vectors")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("embeddings must be finite")
    return matrix


def _make_embedding_split(
    embedder: Any, n_train: int, n_test: int, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_records = generate_embedding_records(n_train, seed * 1009 + 1, start_idx=0)
    test_records = generate_embedding_records(
        n_test, seed * 1009 + 2, start_idx=n_train
    )
    x_tr = _embed_records(embedder, train_records)
    x_te = _embed_records(embedder, test_records)
    y_tr = np.asarray([r["y"] for r in train_records], dtype=np.int64)
    y_te = np.asarray([r["y"] for r in test_records], dtype=np.int64)
    s_tr = np.asarray([r["s"] for r in train_records], dtype=np.int64)
    s_te = np.asarray([r["s"] for r in test_records], dtype=np.int64)
    return x_tr, y_tr, s_tr, x_te, y_te, s_te


def coverage_check(
    *,
    replicates: int = DEFAULT_COVERAGE_REPLICATES,
    n_train: int = DEFAULT_COVERAGE_N_TRAIN,
    n_test: int = DEFAULT_COVERAGE_N_TEST,
    bootstrap_resamples: int = DEFAULT_COVERAGE_BOOTSTRAP,
    reference_rows: int = DEFAULT_COVERAGE_REFERENCE_ROWS,
    confidence: float = COVERAGE_CONFIDENCE,
    seed: int = 20261230,
) -> Dict[str, Any]:
    for name, value in (
        ("replicates", replicates),
        ("n_train", n_train),
        ("n_test", n_test),
        ("bootstrap_resamples", bootstrap_resamples),
        ("reference_rows", reference_rows),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an int")
    if replicates < 1 or bootstrap_resamples < 1:
        raise ValueError("replicates and bootstrap_resamples must be >= 1")
    if n_train < 8 or n_train % 2 != 0 or n_test < 8 or n_test % 2 != 0:
        raise ValueError("n_train and n_test must be even ints >= 8")
    if reference_rows < 8 or reference_rows % 2 != 0:
        raise ValueError("reference_rows must be an even int >= 8")
    if not (0.0 < float(confidence) < 1.0):
        raise ValueError("confidence must be in (0, 1)")

    ref_train_x, _ref_train_y, ref_train_s = pap._make_data(
        reference_rows, seed * 1009 + 701
    )
    ref_test_x, _ref_test_y, ref_test_s = pap._make_data(
        reference_rows, seed * 1009 + 702
    )
    ref_scores = pap.gaussian_nb_scores(ref_train_x, ref_train_s, ref_test_x)
    reference_auc = float(pap._auc_from_scores(ref_test_s, ref_scores))

    covered = 0
    widths: List[float] = []
    alpha = (1.0 - float(confidence)) / 2.0
    for rep in range(replicates):
        train_x, _train_y, train_s = pap._make_data(
            n_train, seed * 10000 + rep * 2 + 1
        )
        test_x, _test_y, test_s = pap._make_data(
            n_test, seed * 10000 + rep * 2 + 2
        )
        scores = pap.gaussian_nb_scores(train_x, train_s, test_x)
        rng = np.random.default_rng(seed * 777 + rep * 13 + 5)
        boot = pap._bootstrap_auc_samples(test_s, scores, rng, bootstrap_resamples)
        lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
        widths.append(float(hi - lo))
        if float(lo) <= reference_auc <= float(hi):
            covered += 1
    return {
        "replicates": int(replicates),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "bootstrap_resamples": int(bootstrap_resamples),
        "reference_rows": int(reference_rows),
        "confidence": float(confidence),
        "metric": "leakage_adaptive_nb_auc",
        "reference_auc": reference_auc,
        "coverage_fraction": covered / replicates,
        "mean_ci_width": float(np.mean(widths)) if widths else None,
        "description": (
            "independent synthetic 5-D Gaussian train/test replicate draws; fraction of "
            "percentile bootstrap 95% CIs containing an independent large-sample reference "
            "NB AUC estimate"
        ),
        "note": "descriptive calibration check, not a confirmatory coverage guarantee",
    }


def _validate_pilot_inputs(
    *,
    source_commit: Any,
    model_manifest: Any,
    seeds: Any,
    strengths: Any,
    n_train: Any,
    n_test: Any,
    bootstrap_resamples: Any,
    coverage_replicates: Any,
    coverage_n_train: Any,
    coverage_n_test: Any,
    coverage_bootstrap_resamples: Any,
    coverage_reference_rows: Any,
    embedder: Any,
) -> Tuple[List[int], List[float]]:
    if not isinstance(source_commit, str) or not HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if model_manifest is not None and (
        not model_manifest or not isinstance(model_manifest, (dict, list))
    ):
        raise ValueError("model_manifest must be a non-empty object or list")
    if (
        not isinstance(seeds, (list, tuple))
        or not seeds
        or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds)
        or len(set(int(s) for s in seeds)) != len(seeds)
    ):
        raise ValueError("seeds must be a non-empty list of unique ints")
    if not isinstance(strengths, (list, tuple)) or not strengths:
        raise ValueError("strengths must be a non-empty sequence")
    strength_list: List[float] = []
    for value in strengths:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("strengths must contain finite numbers")
        v = float(value)
        if not math.isfinite(v) or not (0.0 <= v <= 1.0):
            raise ValueError("strengths must be in [0, 1]")
        if v in strength_list:
            raise ValueError("strengths must be unique")
        strength_list.append(v)
    for name, value in (("n_train", n_train), ("n_test", n_test)):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 8
            or value % 2 != 0
        ):
            raise ValueError(f"{name} must be an even int >= 8")
    if (
        isinstance(bootstrap_resamples, bool)
        or not isinstance(bootstrap_resamples, int)
        or bootstrap_resamples < 1
    ):
        raise ValueError("bootstrap_resamples must be a positive int")
    for name, value in (
        ("coverage_replicates", coverage_replicates),
        ("coverage_n_train", coverage_n_train),
        ("coverage_n_test", coverage_n_test),
        ("coverage_bootstrap_resamples", coverage_bootstrap_resamples),
        ("coverage_reference_rows", coverage_reference_rows),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an int")
    if coverage_replicates < 1 or coverage_bootstrap_resamples < 1:
        raise ValueError("coverage_replicates and coverage_bootstrap_resamples must be >= 1")
    if (
        coverage_n_train < 8
        or coverage_n_train % 2 != 0
        or coverage_n_test < 8
        or coverage_n_test % 2 != 0
        or coverage_reference_rows < 8
        or coverage_reference_rows % 2 != 0
    ):
        raise ValueError("coverage sample sizes must be even ints >= 8")
    if embedder is not None and not callable(getattr(embedder, "encode_texts", None)):
        raise ValueError("embedder must provide encode_texts")
    return [int(s) for s in seeds], strength_list


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    embedder: Any = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    strengths: Sequence[float] = DEFAULT_STRENGTHS,
    n_train: int = DEFAULT_N_TRAIN,
    n_test: int = DEFAULT_N_TEST,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    coverage_replicates: int = DEFAULT_COVERAGE_REPLICATES,
    coverage_n_train: int = DEFAULT_COVERAGE_N_TRAIN,
    coverage_n_test: int = DEFAULT_COVERAGE_N_TEST,
    coverage_bootstrap_resamples: int = DEFAULT_COVERAGE_BOOTSTRAP,
    coverage_reference_rows: int = DEFAULT_COVERAGE_REFERENCE_ROWS,
) -> Dict[str, Any]:
    seed_list, strength_list = _validate_pilot_inputs(
        source_commit=source_commit,
        model_manifest=model_manifest,
        seeds=seeds,
        strengths=strengths,
        n_train=n_train,
        n_test=n_test,
        bootstrap_resamples=bootstrap_resamples,
        coverage_replicates=coverage_replicates,
        coverage_n_train=coverage_n_train,
        coverage_n_test=coverage_n_test,
        coverage_bootstrap_resamples=coverage_bootstrap_resamples,
        coverage_reference_rows=coverage_reference_rows,
        embedder=embedder,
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
    cov_frozen = frozen["coverage_check"]
    if (
        coverage_replicates != int(cov_frozen["replicates"])
        or coverage_n_train != int(cov_frozen["n_train"])
        or coverage_n_test != int(cov_frozen["n_test"])
        or coverage_bootstrap_resamples != int(cov_frozen["bootstrap_resamples"])
        or coverage_reference_rows != int(cov_frozen["reference_rows"])
    ):
        deviations.append("coverage_check parameters differ from frozen threat model")

    if model_manifest is None:
        manifest: Any = [
            {
                "id": frozen["embedding_channel"]["model_id"],
                "revision": frozen["embedding_channel"]["revision"],
                "runtime": "pure-numpy-bf16-embedding-rows",
                "note": "real mean-pooled token embeddings for U8 v3 channel",
            }
        ]
    else:
        manifest = copy.deepcopy(model_manifest)
    if embedder is None:
        try:
            from .lifelong_memory_adversarial_pilot import SmolTokenEmbedder
        except ImportError:  # executed as a script
            from lifelong_memory_adversarial_pilot import SmolTokenEmbedder  # type: ignore
        embedder = SmolTokenEmbedder()

    collected: Dict[int, Dict[str, List[np.ndarray]]] = {
        idx: {metric: [] for metric in ALL_METRICS}
        for idx in range(len(strength_list))
    }
    per_seed_records: Dict[int, List[Dict[str, Any]]] = {
        idx: [] for idx in range(len(strength_list))
    }
    embedding_dim: Optional[int] = None
    for seed in seed_list:
        (
            train_x,
            train_y,
            train_s,
            test_x,
            test_y,
            test_s,
        ) = _make_embedding_split(embedder, n_train, n_test, seed)
        embedding_dim = int(train_x.shape[1])
        if test_x.shape[1] != embedding_dim:
            raise ValueError("train/test embedding dimensions differ")
        direction = sensitive_direction(train_x, train_s)
        for idx, strength in enumerate(strength_list):
            tr = scrub_sensitive_direction(train_x, direction, strength)
            te = scrub_sensitive_direction(test_x, direction, strength)
            util = float(pap._centroid_accuracy(tr, train_y, te, test_y))
            fixed_scores = pap._centroid_scores(tr, train_s, te)
            nb_scores = pap.gaussian_nb_scores(tr, train_s, te)
            ridge_scores = pap.ridge_linear_scores(tr, train_s, te)
            logistic_scores = logistic_linear_scores(tr, train_s, te)
            knn_scores = knn_cosine_scores(tr, train_s, te)
            score_by_metric = {
                "leakage_fixed_auc": fixed_scores,
                "leakage_adaptive_nb_auc": nb_scores,
                "leakage_adaptive_ridge_auc": ridge_scores,
                "leakage_adaptive_logistic_auc": logistic_scores,
                "leakage_adaptive_knn_auc": knn_scores,
            }
            aucs = {
                metric: float(pap._auc_from_scores(test_s, scores))
                for metric, scores in score_by_metric.items()
            }
            base_rng = seed * 100003 + int(round(strength * 1000)) * 17 + 23
            util_boot = pap._bootstrap_utility_samples(
                tr,
                train_y,
                te,
                test_y,
                np.random.default_rng(base_rng),
                bootstrap_resamples,
            )
            collected[idx]["utility"].append(util_boot)
            for metric_index, metric in enumerate(LEAKAGE_METRICS):
                boot_rng = np.random.default_rng(
                    base_rng + (metric_index + 1) * 1009
                )
                collected[idx][metric].append(
                    pap._bootstrap_auc_samples(
                        test_s,
                        score_by_metric[metric],
                        boot_rng,
                        bootstrap_resamples,
                    )
                )
            record: Dict[str, Any] = {
                "seed": int(seed),
                "utility": util,
                **aucs,
            }
            per_seed_records[idx].append(record)

    points: List[Dict[str, Any]] = []
    for idx, strength in enumerate(strength_list):
        records = per_seed_records[idx]
        point: Dict[str, Any] = {
            "id": f"defense_{strength:.2f}",
            "strength": float(strength),
            "n_train": int(n_train),
            "n_test": int(n_test),
            "embedding_dim": int(embedding_dim or 0),
            "embedding_bytes_per_item_f32": int((embedding_dim or 0) * 4),
            "per_seed": records,
        }
        ci: Dict[str, List[float]] = {}
        for metric in ALL_METRICS:
            point[metric] = float(np.mean([r[metric] for r in records]))
            pooled = np.concatenate(collected[idx][metric])
            ci[metric] = pap._percentile_ci(pooled, confidence)
        point["ci95"] = ci
        points.append(point)

    frontier = pf.pareto_frontier(
        points,
        maximize=("utility",),
        minimize=LEAKAGE_METRICS,
    )
    coverage = coverage_check(
        replicates=coverage_replicates,
        n_train=coverage_n_train,
        n_test=coverage_n_test,
        bootstrap_resamples=coverage_bootstrap_resamples,
        reference_rows=coverage_reference_rows,
        confidence=COVERAGE_CONFIDENCE,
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
        "model_manifest": copy.deepcopy(manifest),
        "seeds": seed_list,
        "metrics": {
            "row_count": len(points),
            "rows": points,
            "frontier": frontier["frontier"],
            "dominated": frontier["dominated"],
            "objectives": {
                "maximize": ["utility"],
                "minimize": list(LEAKAGE_METRICS),
            },
            "bootstrap": {
                "resamples": int(bootstrap_resamples),
                "confidence": confidence,
                "method": (
                    "percentile bootstrap over held-out rows; AUC stratified by sensitive "
                    "label; pooled across seeds for aggregate intervals"
                ),
            },
            "coverage_check": coverage,
            "embedding_channel": {
                "model_id": frozen["embedding_channel"]["model_id"],
                "revision": frozen["embedding_channel"]["revision"],
                "method": frozen["embedding_channel"]["method"],
                "hidden_size": int(embedding_dim or 0),
                "embedding_bytes_per_item_f32": int((embedding_dim or 0) * 4),
            },
            "harness": {
                "n_train": int(n_train),
                "n_test": int(n_test),
                "strengths": strength_list,
                "defense": frozen["defense"]["family"],
                "direction": frozen["defense"]["direction"],
                "fixed_attacker": "nearest_centroid",
                "adaptive_attackers": [
                    "gaussian_nb",
                    "ridge_linear",
                    "logistic_linear",
                    "knn_cosine_k5",
                ],
                "utility_classifier": "nearest-centroid class accuracy on defended embeddings",
                "text_template": frozen["embedding_channel"]["text_template"],
            },
        },
        "uncertainties": {
            "method": (
                "frozen real-embedding threat model; percentile bootstrap intervals over "
                "held-out rows pooled across seeds; separate synthetic coverage check"
            ),
            "note": (
                "descriptive development pilot; bootstrap coverage check is on synthetic "
                "Gaussian replicates, not a guarantee for the embedding channel"
            ),
        },
        "deviations": deviations,
        "artifacts": [
            "bench/privacy_embedding_pilot.py",
            "bench/splits/u8_privacy_embedding_threat_model_v3.json",
            "bench/results/wave5_u8_privacy_embedding_pilot_v3.json",
            "bench/PRIVACY_FRONTIER_PILOT_V3.md",
        ],
        "limits": (
            "Development-only U8 pilot: real pretrained mean-pooled SmolLM2 token embeddings "
            "on templated synthetic text records (not contextual hidden states), linear "
            "sensitive-direction erasure defense, four defense-aware attackers plus fixed "
            "nearest centroid, pooled percentile bootstrap intervals and a synthetic coverage "
            "check; no differential privacy, security/privacy proof, hidden split, "
            "confirmatory claim, CLAIMS.md change, or Baseline 2026 change."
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
    parser.add_argument("--coverage-replicates", type=int, default=DEFAULT_COVERAGE_REPLICATES)
    parser.add_argument("--coverage-n-train", type=int, default=DEFAULT_COVERAGE_N_TRAIN)
    parser.add_argument("--coverage-n-test", type=int, default=DEFAULT_COVERAGE_N_TEST)
    parser.add_argument(
        "--coverage-bootstrap-resamples", type=int, default=DEFAULT_COVERAGE_BOOTSTRAP
    )
    parser.add_argument(
        "--coverage-reference-rows", type=int, default=DEFAULT_COVERAGE_REFERENCE_ROWS
    )
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        seeds=args.seeds,
        strengths=args.strengths,
        n_train=args.n_train,
        n_test=args.n_test,
        bootstrap_resamples=args.bootstrap_resamples,
        coverage_replicates=args.coverage_replicates,
        coverage_n_train=args.coverage_n_train,
        coverage_n_test=args.coverage_n_test,
        coverage_bootstrap_resamples=args.coverage_bootstrap_resamples,
        coverage_reference_rows=args.coverage_reference_rows,
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "rows_summary": [
            {
                "id": row["id"],
                "utility": round(row["utility"], 4),
                "fixed": round(row["leakage_fixed_auc"], 4),
                "nb": round(row["leakage_adaptive_nb_auc"], 4),
                "ridge": round(row["leakage_adaptive_ridge_auc"], 4),
                "logistic": round(row["leakage_adaptive_logistic_auc"], 4),
                "knn": round(row["leakage_adaptive_knn_auc"], 4),
            }
            for row in report["metrics"]["rows"]
        ],
        "frontier": [r["id"] for r in report["metrics"]["frontier"]],
        "coverage": {
            "fraction": report["metrics"]["coverage_check"]["coverage_fraction"],
            "reference_auc": report["metrics"]["coverage_check"]["reference_auc"],
            "mean_ci_width": report["metrics"]["coverage_check"]["mean_ci_width"],
        },
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
