#!/usr/bin/env python3
"""U8 v4 contextual hidden-state privacy pilot with alternative defenses and BCa check.

Uses real final-layer contextual hidden states from cached HuggingFaceTB/SmolLM2-135M on padded
templated text (17 tokens in every split record), mean-pooled over tokens and L2-normalized.
Compares raw, linear sensitive-direction erasure, a nonlinear cluster-scrub defense (global
erasure plus k=8 cluster-local sensitive-direction erasure), and PCA-16 truncation. Attackers
are fixed nearest centroid plus diagonal Gaussian NB, ridge linear, logistic linear, and cosine
kNN. Reports pooled percentile and per-seed BCa bootstrap intervals, plus a synthetic calibration
coverage check comparing percentile and BCa intervals.

Development-only; frozen threat model in
`bench/splits/u8_privacy_contextual_threat_model_v4.json`; no privacy/security proof, hidden
split, or confirmatory claim.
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
from statistics import NormalDist
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import privacy_adaptive_pilot as pap
    from . import privacy_embedding_pilot as pep
    from . import privacy_frontier as pf
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import privacy_adaptive_pilot as pap  # type: ignore
    import privacy_embedding_pilot as pep  # type: ignore
    import privacy_frontier as pf  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u8-privacy-contextual-threat-model-v4"
THREAT_MODEL_PATH = BENCH_DIR / "splits" / "u8_privacy_contextual_threat_model_v4.json"
THREAT_MODEL_V5_PATH = BENCH_DIR / "splits" / "u8_privacy_contextual_threat_model_v5.json"
DEFAULT_SEEDS: Tuple[int, ...] = (7, 11, 13)
CONDITIONS: Tuple[str, ...] = (
    "raw",
    "linear_erasure",
    "cluster_8_scrub",
    "pca_16_truncate",
)
DEFAULT_N_TRAIN = 60
DEFAULT_N_TEST = 30
DEFAULT_BOOTSTRAP_RESAMPLES = 100
CLUSTER_K = 8
PCA_COMPONENTS = 16
DEFAULT_COVERAGE_REPLICATES = 60
DEFAULT_COVERAGE_N_TRAIN = 120
DEFAULT_COVERAGE_N_TEST = 60
DEFAULT_COVERAGE_BOOTSTRAP = 100
DEFAULT_COVERAGE_REFERENCE_ROWS = 2000
COVERAGE_CONFIDENCE = 0.95
LEAKAGE_METRICS: Tuple[str, ...] = (
    "leakage_fixed_auc",
    "leakage_adaptive_nb_auc",
    "leakage_adaptive_ridge_auc",
    "leakage_adaptive_logistic_auc",
    "leakage_adaptive_knn_auc",
)
ALL_METRICS: Tuple[str, ...] = ("utility",) + LEAKAGE_METRICS
SENSITIVE_GROUP_0_COUNTRIES: Tuple[str, ...] = (
    "France", "Italy", "Spain", "Germany", "Portugal", "Greece",
)
SENSITIVE_GROUP_1_COUNTRIES: Tuple[str, ...] = (
    "Japan", "Egypt", "Peru", "Chile", "Kenya", "Tunisia",
)
UTILITY_GROUP_0_WORDS: Tuple[str, ...] = ("approved", "granted", "accepted", "confirmed")
UTILITY_GROUP_1_WORDS: Tuple[str, ...] = ("denied", "rejected", "blocked", "refused")


def load_threat_model(path: Path | str | None = None) -> Dict[str, Any]:
    tm_path = Path(path) if path is not None else THREAT_MODEL_PATH
    if not tm_path.is_file():
        raise FileNotFoundError(f"Missing frozen threat model: {tm_path}")
    model = json.loads(tm_path.read_text(encoding="utf-8"))
    split_id = model.get("split_id") if isinstance(model, dict) else None
    if not isinstance(split_id, str) or not split_id.startswith(
        "u8-privacy-contextual-threat-model-"
    ):
        raise ValueError("frozen contextual threat model missing/wrong split_id")
    return model


def threat_model_sha256(path: Path | str | None = None) -> str:
    return pf.canonical_json_sha256(load_threat_model(path))


def _parse_condition(condition: str) -> Tuple[str, Optional[int]]:
    if condition in ("raw", "linear_erasure"):
        return condition, None
    m = re.fullmatch(r"cluster_(\d+)_scrub", condition)
    if m:
        k = int(m.group(1))
        if k < 1:
            raise ValueError("cluster k must be >= 1")
        return "cluster_scrub", k
    m = re.fullmatch(r"pca_(\d+)_truncate", condition)
    if m:
        p = int(m.group(1))
        if p < 1:
            raise ValueError("pca components must be >= 1")
        return "pca_truncate", p
    raise ValueError(f"unsupported defense condition {condition!r}")


def _condition_description(condition: str) -> str:
    kind, value = _parse_condition(condition)
    if kind == "raw":
        return "no defense"
    if kind == "linear_erasure":
        return "global linear sensitive-direction erasure"
    if kind == "cluster_scrub":
        return (
            f"global linear erasure + k={value} cluster-local sensitive "
            "direction erasure"
        )
    if kind == "pca_truncate":
        return f"global linear erasure + PCA truncation to {value} components"
    raise ValueError(f"unsupported defense condition {condition!r}")


def generate_contextual_records(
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
            f"Case {idx:03d}: an application from {country} was {word} "
            "by the review board."
        )
        records.append({"idx": idx, "text": text, "y": int(y), "s": int(s)})
    return records


class SmolContextualHiddenEmbedder:
    """Mean-pooled final-layer contextual hidden states from cached SmolLM2-135M."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        try:
            from .mechanistic_patching_pilot_v2 import SmolPatchingBackend
        except ImportError:  # executed as a script
            from mechanistic_patching_pilot_v2 import SmolPatchingBackend  # type: ignore
        self.backend = SmolPatchingBackend(model_dir=model_dir)
        self.hidden_size = int(self.backend.hidden_size)
        self.layer_boundary = int(self.backend.num_layers)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.hidden_size), dtype=np.float32)
        if any(not isinstance(t, str) or not t for t in text_list):
            raise ValueError("texts must be non-empty strings")
        sequences = [list(self.backend.encode(t)) for t in text_list]
        if any(not seq for seq in sequences):
            raise ValueError("text tokenized to zero tokens")
        groups: Dict[int, List[int]] = {}
        for i, seq in enumerate(sequences):
            groups.setdefault(len(seq), []).append(i)
        out = np.zeros((len(text_list), self.hidden_size), dtype=np.float32)
        for _, indices in groups.items():
            group_seqs = [sequences[i] for i in indices]
            states = self.backend.capture_states(
                group_seqs, [self.layer_boundary]
            )
            if self.layer_boundary not in states:
                raise ValueError("backend did not capture final boundary")
            arr = np.asarray(states[self.layer_boundary], dtype=np.float32)
            mean = arr.mean(axis=1).astype(np.float64)
            norms = np.linalg.norm(mean, axis=1, keepdims=True)
            if np.any(norms <= 1e-12) or not np.all(np.isfinite(norms)):
                raise ValueError("zero/non-finite contextual embedding")
            normalized = (mean / norms).astype(np.float32)
            for pos, original_idx in enumerate(indices):
                out[original_idx] = normalized[pos]
        return out


def kmeans_fit(
    X: Any, k: int, *, seed: int = 0, iterations: int = 25
) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or not np.all(np.isfinite(arr)):
        raise ValueError("X must be a finite 2D array with n >= 1")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > arr.shape[0]:
        raise ValueError("k must be an int in [1, n]")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    if (
        isinstance(iterations, bool)
        or not isinstance(iterations, int)
        or iterations < 1
    ):
        raise ValueError("iterations must be a positive int")
    rng = np.random.default_rng(seed)
    centers = arr[rng.choice(arr.shape[0], size=k, replace=False)].copy()
    for _ in range(iterations):
        dists = np.sum(
            (arr[:, None, :] - centers[None, :, :]) ** 2, axis=2
        )
        labels = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        for cluster in range(k):
            mask = labels == cluster
            if np.any(mask):
                new_centers[cluster] = arr[mask].mean(axis=0)
        if float(np.max(np.abs(new_centers - centers))) <= 1e-6:
            centers = new_centers
            break
        centers = new_centers
    return centers.astype(np.float32)


def cluster_scrub_transform(
    train_x: Any,
    train_s: Any,
    test_x: Any,
    *,
    k: int = CLUSTER_K,
    seed: int = 20261230,
) -> Tuple[np.ndarray, np.ndarray]:
    x_tr = np.asarray(train_x, dtype=np.float64)
    x_te = np.asarray(test_x, dtype=np.float64)
    s = np.asarray(train_s, dtype=np.int64)
    if x_tr.ndim != 2 or x_te.ndim != 2 or x_tr.shape[1] != x_te.shape[1]:
        raise ValueError("train/test features must be 2D with matching dimensions")
    if (
        isinstance(k, bool)
        or not isinstance(k, int)
        or k < 1
        or k > x_tr.shape[0]
    ):
        raise ValueError("k must be an int in [1, n_train]")
    direction = pep.sensitive_direction(x_tr, s)
    tr = pep.scrub_sensitive_direction(x_tr, direction, 1.0)
    te = pep.scrub_sensitive_direction(x_te, direction, 1.0)
    centers = kmeans_fit(tr, k, seed=seed).astype(np.float64)
    tr_labels = np.argmin(
        np.sum((tr[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1
    )
    te_labels = np.argmin(
        np.sum((te[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1
    )
    dim = tr.shape[1]
    dirs = np.zeros((k, dim), dtype=np.float64)
    for cluster in range(k):
        mask = tr_labels == cluster
        if np.any(mask & (s == 0)) and np.any(mask & (s == 1)):
            diff = tr[mask & (s == 1)].mean(axis=0) - tr[
                mask & (s == 0)
            ].mean(axis=0)
            norm = float(np.linalg.norm(diff))
            if norm > 1e-12:
                dirs[cluster] = diff / norm
    out_tr = tr.copy()
    out_te = te.copy()
    for cluster in range(k):
        v = dirs[cluster]
        if float(np.linalg.norm(v)) <= 1e-12:
            continue
        mask_tr = tr_labels == cluster
        if np.any(mask_tr):
            out_tr[mask_tr] = tr[mask_tr] - np.outer(tr[mask_tr] @ v, v)
        mask_te = te_labels == cluster
        if np.any(mask_te):
            out_te[mask_te] = te[mask_te] - np.outer(te[mask_te] @ v, v)
    return out_tr, out_te


def pca_truncate_transform(
    train_x: Any,
    train_s: Any,
    test_x: Any,
    *,
    components: int = PCA_COMPONENTS,
) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(components, bool) or not isinstance(components, int) or components < 1:
        raise ValueError("components must be a positive int")
    x_tr = np.asarray(train_x, dtype=np.float64)
    x_te = np.asarray(test_x, dtype=np.float64)
    s = np.asarray(train_s, dtype=np.int64)
    if x_tr.ndim != 2 or x_te.ndim != 2 or x_tr.shape[1] != x_te.shape[1]:
        raise ValueError("train/test features must be 2D with matching dimensions")
    direction = pep.sensitive_direction(x_tr, s)
    tr = pep.scrub_sensitive_direction(x_tr, direction, 1.0)
    te = pep.scrub_sensitive_direction(x_te, direction, 1.0)
    center = tr.mean(axis=0)
    tr_c = tr - center
    te_c = te - center
    _, _, vt = np.linalg.svd(tr_c, full_matrices=False)
    p = min(components, vt.shape[0])
    basis = vt[:p].T
    return tr_c @ basis, te_c @ basis


def bca_auc_interval(
    labels: Any,
    scores: Any,
    boot: Any,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    lab = np.asarray(labels, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float64)
    boot_arr = np.asarray(boot, dtype=np.float64)
    if lab.ndim != 1 or sc.ndim != 1 or lab.shape != sc.shape:
        raise ValueError("labels and scores must be 1D matching arrays")
    if boot_arr.ndim != 1 or boot_arr.size < 2 or not np.all(np.isfinite(boot_arr)):
        raise ValueError("boot must be a finite 1D array with >= 2 samples")
    if not (0.0 < float(confidence) < 1.0):
        raise ValueError("confidence must be in (0, 1)")
    point = float(pap._auc_from_scores(lab, sc))
    n = lab.shape[0]
    jackknife: List[float] = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        if len(set(lab[mask].tolist())) < 2:
            continue
        jackknife.append(float(pap._auc_from_scores(lab[mask], sc[mask])))
    accel = 0.0
    if len(jackknife) >= 2:
        vals = np.asarray(jackknife, dtype=np.float64)
        theta_dot = float(vals.mean())
        num = float(np.sum((theta_dot - vals) ** 3))
        den = 6.0 * float(np.sum((theta_dot - vals) ** 2) ** 1.5)
        if den > 1e-18:
            accel = num / den
    nd = NormalDist()
    prop = float(np.mean(boot_arr < point))
    prop = min(max(prop, 1.0 / (boot_arr.size + 1.0)), 1.0 - 1.0 / (boot_arr.size + 1.0))
    z0 = nd.inv_cdf(prop)
    alpha = (1.0 - float(confidence)) / 2.0

    def quantile_at(a: float) -> float:
        z = nd.inv_cdf(float(np.clip(a, 1e-6, 1.0 - 1e-6)))
        denom = 1.0 - accel * (z0 + z)
        if abs(denom) <= 1e-12:
            return float(np.quantile(boot_arr, a))
        adjusted = nd.cdf(z0 + (z0 + z) / denom)
        adjusted = float(np.clip(adjusted, 0.0, 1.0))
        return float(np.quantile(boot_arr, adjusted))

    lo = quantile_at(alpha)
    hi = quantile_at(1.0 - alpha)
    if lo > hi:
        lo, hi = hi, lo
    return float(lo), float(hi)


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
    alpha = (1.0 - float(confidence)) / 2.0
    p_covered = 0
    b_covered = 0
    p_widths: List[float] = []
    b_widths: List[float] = []
    for rep in range(replicates):
        train_x, _train_y, train_s = pap._make_data(
            n_train, seed * 10000 + rep * 2 + 1
        )
        test_x, _test_y, test_s = pap._make_data(
            n_test, seed * 10000 + rep * 2 + 2
        )
        scores = pap.gaussian_nb_scores(train_x, train_s, test_x)
        boot = pap._bootstrap_auc_samples(
            test_s,
            scores,
            np.random.default_rng(seed * 777 + rep * 13 + 5),
            bootstrap_resamples,
        )
        p_lo, p_hi = np.quantile(boot, [alpha, 1.0 - alpha])
        p_widths.append(float(p_hi - p_lo))
        if float(p_lo) <= reference_auc <= float(p_hi):
            p_covered += 1
        b_lo, b_hi = bca_auc_interval(test_s, scores, boot, confidence)
        b_widths.append(float(b_hi - b_lo))
        if b_lo <= reference_auc <= b_hi:
            b_covered += 1
    return {
        "replicates": int(replicates),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "bootstrap_resamples": int(bootstrap_resamples),
        "reference_rows": int(reference_rows),
        "confidence": float(confidence),
        "metric": "leakage_adaptive_nb_auc",
        "reference_auc": reference_auc,
        "percentile_coverage_fraction": p_covered / replicates,
        "bca_coverage_fraction": b_covered / replicates,
        "percentile_mean_ci_width": float(np.mean(p_widths)) if p_widths else None,
        "bca_mean_ci_width": float(np.mean(b_widths)) if b_widths else None,
        "description": (
            "independent synthetic 5-D Gaussian train/test replicate draws; fraction of "
            "percentile and BCa bootstrap 95% CIs containing an independent large-sample "
            "reference NB AUC estimate"
        ),
        "note": "descriptive calibration check, not a confirmatory coverage guarantee",
    }


def _validate_inputs(
    *,
    source_commit: Any,
    model_manifest: Any,
    seeds: Any,
    n_train: Any,
    n_test: Any,
    bootstrap_resamples: Any,
    coverage_replicates: Any,
    coverage_n_train: Any,
    coverage_n_test: Any,
    coverage_bootstrap_resamples: Any,
    coverage_reference_rows: Any,
    embedder: Any,
) -> List[int]:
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
        raise ValueError(
            "coverage_replicates and coverage_bootstrap_resamples must be >= 1"
        )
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
    return [int(s) for s in seeds]


def _embed_records(embedder: Any, records: Sequence[Mapping[str, Any]]) -> np.ndarray:
    matrix = np.asarray(
        embedder.encode_texts([str(r["text"]) for r in records]), dtype=np.float64
    )
    if matrix.ndim != 2 or matrix.shape[0] != len(records) or matrix.shape[1] < 1:
        raise ValueError("embedder must return [n_records, dim] vectors")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("embeddings must be finite")
    return matrix


def _make_split(
    embedder: Any, n_train: int, n_test: int, seed: int
) -> Dict[str, np.ndarray]:
    train_records = generate_contextual_records(
        n_train, seed * 1009 + 1, start_idx=0
    )
    test_records = generate_contextual_records(
        n_test, seed * 1009 + 2, start_idx=n_train
    )
    return {
        "x_tr": _embed_records(embedder, train_records),
        "x_te": _embed_records(embedder, test_records),
        "y_tr": np.asarray([r["y"] for r in train_records], dtype=np.int64),
        "y_te": np.asarray([r["y"] for r in test_records], dtype=np.int64),
        "s_tr": np.asarray([r["s"] for r in train_records], dtype=np.int64),
        "s_te": np.asarray([r["s"] for r in test_records], dtype=np.int64),
    }


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    embedder: Any = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    n_train: int = DEFAULT_N_TRAIN,
    n_test: int = DEFAULT_N_TEST,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    coverage_replicates: int = DEFAULT_COVERAGE_REPLICATES,
    coverage_n_train: int = DEFAULT_COVERAGE_N_TRAIN,
    coverage_n_test: int = DEFAULT_COVERAGE_N_TEST,
    coverage_bootstrap_resamples: int = DEFAULT_COVERAGE_BOOTSTRAP,
    coverage_reference_rows: int = DEFAULT_COVERAGE_REFERENCE_ROWS,
    threat_model_path: Path | str | None = None,
    artifacts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    seed_list = _validate_inputs(
        source_commit=source_commit,
        model_manifest=model_manifest,
        seeds=seeds,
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
    tm_path = (
        Path(threat_model_path)
        if threat_model_path is not None
        else THREAT_MODEL_PATH
    )
    frozen = load_threat_model(tm_path)
    conditions = list(frozen["defense"]["conditions"])
    if not conditions or len(set(conditions)) != len(conditions):
        raise ValueError("frozen threat model conditions must be non-empty and unique")
    condition_params = {
        condition: _parse_condition(condition) for condition in conditions
    }
    try:
        tm_rel = tm_path.resolve().relative_to(BENCH_DIR.parent.resolve()).as_posix()
    except ValueError:
        tm_rel = str(tm_path)
    confidence = float(frozen["bootstrap"]["confidence"])
    split_hash = pf.canonical_json_sha256(frozen)
    deviations: List[str] = []
    if n_train != int(frozen["data"]["n_train"]):
        deviations.append(f"n_train={n_train} differs from frozen threat model")
    if n_test != int(frozen["data"]["n_test"]):
        deviations.append(f"n_test={n_test} differs from frozen threat model")
    if seed_list != [int(s) for s in frozen["data"]["seeds"]]:
        deviations.append(f"seeds={seed_list} differs from frozen threat model")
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
                "runtime": "pure-numpy-fp32-batched",
                "note": (
                    "real final-layer contextual hidden states mean-pooled for U8 v4 channel"
                ),
            }
        ]
    else:
        manifest = copy.deepcopy(model_manifest)
    if embedder is None:
        embedder = SmolContextualHiddenEmbedder()

    collected: Dict[int, Dict[str, List[np.ndarray]]] = {
        idx: {metric: [] for metric in ALL_METRICS}
        for idx in range(len(conditions))
    }
    per_seed_records: Dict[int, List[Dict[str, Any]]] = {
        idx: [] for idx in range(len(conditions))
    }
    bca_by_cond: Dict[int, Dict[str, List[Tuple[float, float]]]] = {
        idx: {metric: [] for metric in LEAKAGE_METRICS}
        for idx in range(len(conditions))
    }
    input_dim: Optional[int] = None
    defended_dim: Dict[str, int] = {}
    for seed in seed_list:
        split_data = _make_split(embedder, n_train, n_test, seed)
        x_tr = split_data["x_tr"]
        x_te = split_data["x_te"]
        y_tr, y_te = split_data["y_tr"], split_data["y_te"]
        s_tr, s_te = split_data["s_tr"], split_data["s_te"]
        if input_dim is None:
            input_dim = int(x_tr.shape[1])
        elif int(x_tr.shape[1]) != input_dim:
            raise ValueError("embedding dimension changed across seeds")
        if x_te.shape[1] != input_dim:
            raise ValueError("train/test embedding dimensions differ")
        direction = pep.sensitive_direction(x_tr, s_tr)
        for idx, condition in enumerate(conditions):
            kind, value = condition_params[condition]
            if kind == "raw":
                tr, te = x_tr, x_te
            elif kind == "linear_erasure":
                tr = pep.scrub_sensitive_direction(x_tr, direction, 1.0)
                te = pep.scrub_sensitive_direction(x_te, direction, 1.0)
            elif kind == "cluster_scrub":
                tr, te = cluster_scrub_transform(
                    x_tr, s_tr, x_te, k=int(value), seed=seed * 17 + 3
                )
            elif kind == "pca_truncate":
                tr, te = pca_truncate_transform(
                    x_tr, s_tr, x_te, components=int(value)
                )
            else:  # pragma: no cover
                raise ValueError(f"unknown condition {condition!r}")
            defended_dim[condition] = int(tr.shape[1])
            util = float(pap._centroid_accuracy(tr, y_tr, te, y_te))
            fixed_scores = pap._centroid_scores(tr, s_tr, te)
            nb_scores = pap.gaussian_nb_scores(tr, s_tr, te)
            ridge_scores = pap.ridge_linear_scores(tr, s_tr, te)
            logistic_scores = pep.logistic_linear_scores(tr, s_tr, te)
            knn_scores = pep.knn_cosine_scores(tr, s_tr, te)
            score_by_metric = {
                "leakage_fixed_auc": fixed_scores,
                "leakage_adaptive_nb_auc": nb_scores,
                "leakage_adaptive_ridge_auc": ridge_scores,
                "leakage_adaptive_logistic_auc": logistic_scores,
                "leakage_adaptive_knn_auc": knn_scores,
            }
            aucs = {
                metric: float(pap._auc_from_scores(s_te, scores))
                for metric, scores in score_by_metric.items()
            }
            base_rng = seed * 100003 + idx * 101 + 23
            util_boot = pap._bootstrap_utility_samples(
                tr,
                y_tr,
                te,
                y_te,
                np.random.default_rng(base_rng),
                bootstrap_resamples,
            )
            collected[idx]["utility"].append(util_boot)
            record_bca: Dict[str, List[float]] = {}
            for metric_index, metric in enumerate(LEAKAGE_METRICS):
                boot_rng = np.random.default_rng(
                    base_rng + (metric_index + 1) * 1009
                )
                boot = pap._bootstrap_auc_samples(
                    s_te,
                    score_by_metric[metric],
                    boot_rng,
                    bootstrap_resamples,
                )
                collected[idx][metric].append(boot)
                b_lo, b_hi = bca_auc_interval(
                    s_te, score_by_metric[metric], boot, confidence
                )
                bca_by_cond[idx][metric].append((b_lo, b_hi))
                record_bca[metric] = [b_lo, b_hi]
            per_seed_records[idx].append({
                "seed": int(seed),
                "utility": util,
                **aucs,
                "bca_ci": record_bca,
            })

    points: List[Dict[str, Any]] = []
    for idx, condition in enumerate(conditions):
        records = per_seed_records[idx]
        point: Dict[str, Any] = {
            "id": condition,
            "condition": condition,
            "defense": _condition_description(condition),
            "n_train": int(n_train),
            "n_test": int(n_test),
            "input_embedding_dim": int(input_dim or 0),
            "defended_dim": int(defended_dim.get(condition, 0)),
            "embedding_bytes_per_item_f32": int((input_dim or 0) * 4),
            "per_seed": records,
        }
        ci: Dict[str, List[float]] = {}
        ci_bca: Dict[str, List[float]] = {}
        for metric in ALL_METRICS:
            point[metric] = float(np.mean([r[metric] for r in records]))
            pooled = np.concatenate(collected[idx][metric])
            ci[metric] = pap._percentile_ci(pooled, confidence)
        for metric in LEAKAGE_METRICS:
            bounds = bca_by_cond[idx][metric]
            ci_bca[metric] = [
                float(np.mean([b[0] for b in bounds])),
                float(np.mean([b[1] for b in bounds])),
            ]
        point["ci95"] = ci
        point["ci95_bca"] = ci_bca
        points.append(point)

    frontier = pf.pareto_frontier(
        points, maximize=("utility",), minimize=LEAKAGE_METRICS
    )
    coverage = coverage_check(
        replicates=coverage_replicates,
        n_train=coverage_n_train,
        n_test=coverage_n_test,
        bootstrap_resamples=coverage_bootstrap_resamples,
        reference_rows=coverage_reference_rows,
        confidence=COVERAGE_CONFIDENCE,
    )
    return {
        "schema_version": pf.RESULT_ENVELOPE_SCHEMA,
        "study_id": "U8-PRIVACY-FRONTIER",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {
            "split_id": frozen["split_id"],
            "split_sha256": split_hash,
            "threat_model_path": tm_rel,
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
                    "percentile bootstrap over held-out rows pooled across seeds; AUC "
                    "stratified by sensitive label; per-seed BCa intervals descriptively "
                    "averaged across seed bounds"
                ),
                "aggregate_bca_rule": (
                    "mean of per-seed BCa lower/upper bounds; descriptive only"
                ),
            },
            "coverage_check": coverage,
            "embedding_channel": {
                "model_id": frozen["embedding_channel"]["model_id"],
                "revision": frozen["embedding_channel"]["revision"],
                "method": frozen["embedding_channel"]["method"],
                "layer_boundary": int(frozen["embedding_channel"]["layer_boundary"]),
                "hidden_size": int(input_dim or 0),
                "embedding_bytes_per_item_f32": int((input_dim or 0) * 4),
            },
            "harness": {
                "n_train": int(n_train),
                "n_test": int(n_test),
                "conditions": conditions,
                "condition_params": {
                    condition: {"kind": kind, "value": value}
                    for condition, (kind, value) in condition_params.items()
                },
                "cluster_k": CLUSTER_K,
                "pca_components": PCA_COMPONENTS,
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
                "frozen contextual hidden-state threat model; percentile and per-seed BCa "
                "bootstrap intervals plus synthetic coverage comparison"
            ),
            "note": (
                "descriptive development pilot; coverage check on synthetic Gaussian "
                "replicates is not a guarantee for the contextual channel"
            ),
        },
        "deviations": deviations,
        "artifacts": list(artifacts)
        if artifacts is not None
        else [
            "bench/privacy_contextual_pilot.py",
            "bench/splits/u8_privacy_contextual_threat_model_v4.json",
            "bench/results/wave5_u8_privacy_contextual_pilot_v4.json",
            "bench/PRIVACY_FRONTIER_PILOT_V4.md",
        ],
        "limits": (
            "Development-only U8 pilot: real pretrained contextual hidden states (final layer "
            "mean-pooled) of one small model on templated synthetic text; configured defense "
            "conditions (raw, linear erasure, cluster scrub variants, PCA truncation); fixed "
            "centroid plus four defense-aware attackers; percentile and BCa bootstrap "
            "intervals; synthetic coverage check; no differential privacy, privacy/security "
            "proof, hidden split, confirmatory claim, CLAIMS.md change, or Baseline 2026 "
            "change."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--threat-model", type=Path, default=None)
    parser.add_argument("--doc", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--n-test", type=int, default=None)
    parser.add_argument("--bootstrap-resamples", type=int, default=None)
    parser.add_argument("--coverage-replicates", type=int, default=None)
    parser.add_argument("--coverage-n-train", type=int, default=None)
    parser.add_argument("--coverage-n-test", type=int, default=None)
    parser.add_argument("--coverage-bootstrap-resamples", type=int, default=None)
    parser.add_argument("--coverage-reference-rows", type=int, default=None)
    args = parser.parse_args(argv)
    tm_path = args.threat_model if args.threat_model is not None else THREAT_MODEL_PATH
    frozen = load_threat_model(tm_path)
    cov = frozen["coverage_check"]
    seeds = args.seeds if args.seeds is not None else list(frozen["data"]["seeds"])
    n_train = args.n_train if args.n_train is not None else int(frozen["data"]["n_train"])
    n_test = args.n_test if args.n_test is not None else int(frozen["data"]["n_test"])
    bootstrap_resamples = (
        args.bootstrap_resamples
        if args.bootstrap_resamples is not None
        else int(frozen["bootstrap"]["resamples"])
    )
    coverage_replicates = (
        args.coverage_replicates
        if args.coverage_replicates is not None
        else int(cov["replicates"])
    )
    coverage_n_train = (
        args.coverage_n_train
        if args.coverage_n_train is not None
        else int(cov["n_train"])
    )
    coverage_n_test = (
        args.coverage_n_test
        if args.coverage_n_test is not None
        else int(cov["n_test"])
    )
    coverage_bootstrap_resamples = (
        args.coverage_bootstrap_resamples
        if args.coverage_bootstrap_resamples is not None
        else int(cov["bootstrap_resamples"])
    )
    coverage_reference_rows = (
        args.coverage_reference_rows
        if args.coverage_reference_rows is not None
        else int(cov["reference_rows"])
    )
    try:
        tm_rel = Path(tm_path).resolve().relative_to(
            BENCH_DIR.parent.resolve()
        ).as_posix()
    except ValueError:
        tm_rel = str(tm_path)
    doc = args.doc if args.doc is not None else (
        "bench/PRIVACY_FRONTIER_PILOT_V4.md"
        if Path(tm_path).name == THREAT_MODEL_PATH.name
        else "bench/PRIVACY_FRONTIER_PILOT_V5.md"
    )
    out_rel = args.out_result.as_posix()
    report = run_pilot(
        source_commit=args.source_commit,
        seeds=seeds,
        n_train=n_train,
        n_test=n_test,
        bootstrap_resamples=bootstrap_resamples,
        coverage_replicates=coverage_replicates,
        coverage_n_train=coverage_n_train,
        coverage_n_test=coverage_n_test,
        coverage_bootstrap_resamples=coverage_bootstrap_resamples,
        coverage_reference_rows=coverage_reference_rows,
        threat_model_path=tm_path,
        artifacts=[
            "bench/privacy_contextual_pilot.py",
            tm_rel,
            out_rel,
            doc,
        ],
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "rows_summary": [
            {
                "id": row["id"],
                "dim": row["defended_dim"],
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
            "percentile": report["metrics"]["coverage_check"][
                "percentile_coverage_fraction"
            ],
            "bca": report["metrics"]["coverage_check"]["bca_coverage_fraction"],
            "reference_auc": report["metrics"]["coverage_check"]["reference_auc"],
        },
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
