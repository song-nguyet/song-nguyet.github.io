#!/usr/bin/env python3
"""U8 v7 real-embedding defense sweep + interval-validation pilot (development-only).

Uses cached HuggingFaceTB/SmolLM2-135M mean-pooled token embeddings on templated text
(576-D, L2-normalized) for two linked audits:
1. defense sweep over raw, linear erasure, cluster scrub k=4/8/12/16, and PCA-16 truncation
   with fixed centroid + Gaussian NB/ridge/logistic/cosine-kNN attackers;
2. interval coverage validation on the raw real-embedding channel using an independent
   large-sample reference NB AUC, comparing percentile, BCa, and sigma=0.25 smoothed bootstrap
   (sigma transferred from U8 v6 synthetic calibration) over independent replicate datasets.

Development-only; frozen threat model
`bench/splits/u8_privacy_embedding_calibration_threat_model_v7.json`; no privacy/security
proof, hidden split, or confirmatory claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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
    from . import privacy_calibration_pilot as pcal
    from . import privacy_contextual_pilot as pcp
    from . import privacy_embedding_pilot as pep
    from . import privacy_frontier as pf
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import privacy_adaptive_pilot as pap  # type: ignore
    import privacy_calibration_pilot as pcal  # type: ignore
    import privacy_contextual_pilot as pcp  # type: ignore
    import privacy_embedding_pilot as pep  # type: ignore
    import privacy_frontier as pf  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u8-privacy-embedding-calibration-v7"
THREAT_MODEL_PATH = (
    BENCH_DIR / "splits" / "u8_privacy_embedding_calibration_threat_model_v7.json"
)
CONDITIONS: Tuple[str, ...] = (
    "raw",
    "linear_erasure",
    "cluster_4_scrub",
    "cluster_8_scrub",
    "cluster_12_scrub",
    "cluster_16_scrub",
    "pca_16_truncate",
)
DEFAULT_DEFENSE_N_TRAIN = 180
DEFAULT_DEFENSE_N_TEST = 90
DEFAULT_DEFENSE_SEEDS: Tuple[int, ...] = (7, 11, 13)
DEFAULT_DEFENSE_BOOTSTRAP = 100
DEFAULT_VAL_REFERENCE_ROWS = 2000
DEFAULT_VAL_REFERENCE_SEED = 20261231
DEFAULT_VAL_REPLICATES = 100
DEFAULT_VAL_N_TRAIN = 120
DEFAULT_VAL_N_TEST = 60
DEFAULT_VAL_BOOTSTRAP = 100
DEFAULT_VAL_SIGMA = 0.25
DEFAULT_VAL_TARGET = 0.95
CONFIDENCE = 0.95
LEAKAGE_METRICS: Tuple[str, ...] = (
    "leakage_fixed_auc",
    "leakage_adaptive_nb_auc",
    "leakage_adaptive_ridge_auc",
    "leakage_adaptive_logistic_auc",
    "leakage_adaptive_knn_auc",
)
ALL_METRICS: Tuple[str, ...] = ("utility",) + LEAKAGE_METRICS
INTERVAL_METHODS: Tuple[str, ...] = (
    "percentile",
    "bca",
    "smoothed_percentile",
)


def load_threat_model(path: Path | str | None = None) -> Dict[str, Any]:
    tm_path = Path(path) if path is not None else THREAT_MODEL_PATH
    if not tm_path.is_file():
        raise FileNotFoundError(f"Missing frozen threat model: {tm_path}")
    model = json.loads(tm_path.read_text(encoding="utf-8"))
    if not isinstance(model, dict) or model.get("split_id") != SPLIT_ID:
        raise ValueError("frozen embedding calibration threat model wrong split_id")
    return model


def threat_model_sha256(path: Path | str | None = None) -> str:
    return pf.canonical_json_sha256(load_threat_model(path))


class CachedTokenEmbedder:
    """Wrap SmolTokenEmbedder with an in-memory row cache for repeated templated texts."""

    def __init__(self, base: Any = None) -> None:
        if base is None:
            try:
                from .lifelong_memory_adversarial_pilot import SmolTokenEmbedder
            except ImportError:  # executed as a script
                from lifelong_memory_adversarial_pilot import SmolTokenEmbedder  # type: ignore
            base = SmolTokenEmbedder()
        self.base = base
        self.hidden_size = int(getattr(base, "hidden_size", 576))
        self._rows: Dict[int, np.ndarray] = {}

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.hidden_size), dtype=np.float32)
        out = np.zeros((len(text_list), self.hidden_size), dtype=np.float32)
        for i, text in enumerate(text_list):
            if not isinstance(text, str) or not text:
                raise ValueError("texts must be non-empty strings")
            ids = [int(t) for t in self.base.encode_ids(text)]
            if not ids:
                raise ValueError("text tokenized to zero tokens")
            missing = sorted({tid for tid in ids if tid not in self._rows})
            if missing:
                rows = np.asarray(self.base._embed_ids(missing), dtype=np.float32)
                if rows.shape != (len(missing), self.hidden_size):
                    raise ValueError("unexpected embedding row shape")
                for tid, row in zip(missing, rows):
                    self._rows[int(tid)] = row.copy()
            mean = np.mean(
                np.stack([self._rows[int(tid)] for tid in ids], axis=0), axis=0
            ).astype(np.float64)
            norm = float(np.linalg.norm(mean))
            if not np.isfinite(norm) or norm <= 1e-12:
                raise ValueError("zero/non-finite embedding")
            out[i] = (mean / norm).astype(np.float32)
        return out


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
    train_records = pcp.generate_contextual_records(
        n_train, seed * 1009 + 1, start_idx=0
    )
    test_records = pcp.generate_contextual_records(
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


def _validate_inputs(
    *,
    source_commit: Any,
    model_manifest: Any,
    embedder: Any,
    defense_n_train: Any,
    defense_n_test: Any,
    defense_seeds: Any,
    defense_bootstrap_resamples: Any,
    conditions: Any,
    val_reference_rows: Any,
    val_replicates: Any,
    val_n_train: Any,
    val_n_test: Any,
    val_bootstrap_resamples: Any,
    val_sigma: Any,
    val_target_coverage: Any,
) -> Tuple[List[int], List[str]]:
    if not isinstance(source_commit, str) or not HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if model_manifest is not None and (
        not model_manifest or not isinstance(model_manifest, (dict, list))
    ):
        raise ValueError("model_manifest must be a non-empty object or list")
    if embedder is not None and not callable(getattr(embedder, "encode_texts", None)):
        raise ValueError("embedder must provide encode_texts")
    for name, value in (
        ("defense_n_train", defense_n_train),
        ("defense_n_test", defense_n_test),
        ("val_n_train", val_n_train),
        ("val_n_test", val_n_test),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 8
            or value % 2 != 0
        ):
            raise ValueError(f"{name} must be an even int >= 8")
    if (
        not isinstance(defense_seeds, (list, tuple))
        or not defense_seeds
        or any(
            isinstance(s, bool) or not isinstance(s, int) for s in defense_seeds
        )
        or len(set(int(s) for s in defense_seeds)) != len(defense_seeds)
    ):
        raise ValueError("defense_seeds must be a non-empty list of unique ints")
    for name, value in (
        ("defense_bootstrap_resamples", defense_bootstrap_resamples),
        ("val_replicates", val_replicates),
        ("val_bootstrap_resamples", val_bootstrap_resamples),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive int")
    if (
        isinstance(val_reference_rows, bool)
        or not isinstance(val_reference_rows, int)
        or val_reference_rows < 8
        or val_reference_rows % 2 != 0
    ):
        raise ValueError("val_reference_rows must be an even int >= 8")
    if not isinstance(conditions, (list, tuple)) or not conditions:
        raise ValueError("conditions must be non-empty")
    cond_list = [str(c) for c in conditions]
    if len(set(cond_list)) != len(cond_list):
        raise ValueError("conditions must be unique")
    for condition in cond_list:
        pcp._parse_condition(condition)
    if isinstance(val_sigma, bool) or not isinstance(val_sigma, (int, float)):
        raise ValueError("val_sigma must be a finite number")
    sigma = float(val_sigma)
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError("val_sigma must be non-negative finite")
    if (
        isinstance(val_target_coverage, bool)
        or not isinstance(val_target_coverage, (int, float))
        or not math.isfinite(float(val_target_coverage))
        or not (0.0 < float(val_target_coverage) < 1.0)
    ):
        raise ValueError("val_target_coverage must be in (0, 1)")
    return [int(s) for s in defense_seeds], cond_list


def _defense_sweep(
    embedder: Any,
    *,
    n_train: int,
    n_test: int,
    seeds: Sequence[int],
    bootstrap_resamples: int,
    conditions: Sequence[str],
) -> Dict[str, Any]:
    collected: Dict[int, Dict[str, List[np.ndarray]]] = {
        idx: {metric: [] for metric in ALL_METRICS}
        for idx in range(len(conditions))
    }
    per_seed_records: Dict[int, List[Dict[str, Any]]] = {
        idx: [] for idx in range(len(conditions))
    }
    input_dim: Optional[int] = None
    defended_dim: Dict[str, int] = {}
    condition_params = {c: pcp._parse_condition(c) for c in conditions}
    for seed in seeds:
        split = _make_split(embedder, n_train, n_test, seed)
        x_tr, x_te = split["x_tr"], split["x_te"]
        y_tr, y_te = split["y_tr"], split["y_te"]
        s_tr, s_te = split["s_tr"], split["s_te"]
        if input_dim is None:
            input_dim = int(x_tr.shape[1])
        elif int(x_tr.shape[1]) != input_dim:
            raise ValueError("embedding dim changed across seeds")
        direction = pep.sensitive_direction(x_tr, s_tr)
        for idx, condition in enumerate(conditions):
            kind, value = condition_params[condition]
            if kind == "raw":
                tr, te = x_tr, x_te
            elif kind == "linear_erasure":
                tr = pep.scrub_sensitive_direction(x_tr, direction, 1.0)
                te = pep.scrub_sensitive_direction(x_te, direction, 1.0)
            elif kind == "cluster_scrub":
                tr, te = pcp.cluster_scrub_transform(
                    x_tr, s_tr, x_te, k=int(value), seed=seed * 17 + 3
                )
            elif kind == "pca_truncate":
                tr, te = pcp.pca_truncate_transform(
                    x_tr, s_tr, x_te, components=int(value)
                )
            else:  # pragma: no cover
                raise ValueError(f"unsupported condition {condition!r}")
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
            for metric_index, metric in enumerate(LEAKAGE_METRICS):
                boot = pap._bootstrap_auc_samples(
                    s_te,
                    score_by_metric[metric],
                    np.random.default_rng(base_rng + (metric_index + 1) * 1009),
                    bootstrap_resamples,
                )
                collected[idx][metric].append(boot)
            per_seed_records[idx].append({
                "seed": int(seed),
                "utility": util,
                **aucs,
            })
    points: List[Dict[str, Any]] = []
    for idx, condition in enumerate(conditions):
        records = per_seed_records[idx]
        point: Dict[str, Any] = {
            "id": condition,
            "condition": condition,
            "defense": pcp._condition_description(condition),
            "n_train": int(n_train),
            "n_test": int(n_test),
            "input_embedding_dim": int(input_dim or 0),
            "defended_dim": int(defended_dim.get(condition, 0)),
            "embedding_bytes_per_item_f32": int((input_dim or 0) * 4),
            "per_seed": records,
        }
        ci: Dict[str, List[float]] = {}
        for metric in ALL_METRICS:
            point[metric] = float(np.mean([r[metric] for r in records]))
            pooled = np.concatenate(collected[idx][metric])
            ci[metric] = pap._percentile_ci(pooled, CONFIDENCE)
        point["ci95"] = ci
        points.append(point)
    frontier = pf.pareto_frontier(
        points, maximize=("utility",), minimize=LEAKAGE_METRICS
    )
    return {
        "rows": points,
        "row_count": len(points),
        "frontier": frontier["frontier"],
        "dominated": frontier["dominated"],
        "input_embedding_dim": int(input_dim or 0),
    }


def _interval_validation(
    embedder: Any,
    *,
    reference_rows: int,
    reference_seed: int,
    replicates: int,
    n_train: int,
    n_test: int,
    bootstrap_resamples: int,
    sigma: float,
    target_coverage: float,
) -> Dict[str, Any]:
    ref_split = _make_split(embedder, reference_rows, reference_rows, reference_seed)
    ref_scores = pap.gaussian_nb_scores(
        ref_split["x_tr"], ref_split["s_tr"], ref_split["x_te"]
    )
    reference_auc = float(pap._auc_from_scores(ref_split["s_te"], ref_scores))
    alpha = (1.0 - CONFIDENCE) / 2.0
    covered = {m: 0 for m in INTERVAL_METHODS}
    widths: Dict[str, List[float]] = {m: [] for m in INTERVAL_METHODS}
    for rep in range(replicates):
        split = _make_split(embedder, n_train, n_test, rep + 1)
        scores = pap.gaussian_nb_scores(split["x_tr"], split["s_tr"], split["x_te"])
        base_rng = (rep + 1) * 777 + 5
        regular_boot = pap._bootstrap_auc_samples(
            split["s_te"],
            scores,
            np.random.default_rng(base_rng),
            bootstrap_resamples,
        )
        smoothed_boot = pcal.smoothed_bootstrap_auc_samples(
            split["s_te"],
            scores,
            sigma,
            np.random.default_rng(base_rng + 1),
            bootstrap_resamples,
        )
        intervals = {
            "percentile": tuple(
                float(x) for x in np.quantile(regular_boot, [alpha, 1.0 - alpha])
            ),
            "bca": pcp.bca_auc_interval(
                split["s_te"], scores, regular_boot, CONFIDENCE
            ),
            "smoothed_percentile": tuple(
                float(x)
                for x in np.quantile(smoothed_boot, [alpha, 1.0 - alpha])
            ),
        }
        for method in INTERVAL_METHODS:
            lo, hi = intervals[method]
            widths[method].append(float(hi - lo))
            if lo <= reference_auc <= hi:
                covered[method] += 1
    rows = []
    for method in INTERVAL_METHODS:
        rows.append({
            "method": method,
            "sigma": sigma if method == "smoothed_percentile" else None,
            "coverage": covered[method] / replicates,
            "mean_ci_width": float(np.mean(widths[method]))
            if widths[method]
            else None,
            "replicates": int(replicates),
            "met_target": bool(covered[method] / replicates >= target_coverage),
        })
    return {
        "reference_auc": reference_auc,
        "target_coverage": target_coverage,
        "sigma": sigma,
        "replicates": int(replicates),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "bootstrap_resamples": int(bootstrap_resamples),
        "reference_rows": int(reference_rows),
        "reference_seed": int(reference_seed),
        "rows": rows,
        "metric": "leakage_adaptive_nb_auc on raw real-embedding channel",
    }


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    embedder: Any = None,
    threat_model_path: Path | str | None = None,
    artifacts: Optional[Sequence[str]] = None,
    defense_n_train: Optional[int] = None,
    defense_n_test: Optional[int] = None,
    defense_seeds: Optional[Sequence[int]] = None,
    defense_bootstrap_resamples: Optional[int] = None,
    conditions: Optional[Sequence[str]] = None,
    val_reference_rows: Optional[int] = None,
    val_replicates: Optional[int] = None,
    val_n_train: Optional[int] = None,
    val_n_test: Optional[int] = None,
    val_bootstrap_resamples: Optional[int] = None,
    val_sigma: Optional[float] = None,
    val_target_coverage: Optional[float] = None,
) -> Dict[str, Any]:
    tm_path = (
        Path(threat_model_path)
        if threat_model_path is not None
        else THREAT_MODEL_PATH
    )
    frozen = load_threat_model(tm_path)
    ds = frozen["defense_sweep"]
    iv = frozen["interval_validation"]
    d_train = int(ds["n_train"]) if defense_n_train is None else defense_n_train
    d_test = int(ds["n_test"]) if defense_n_test is None else defense_n_test
    d_seeds = (
        tuple(int(s) for s in ds["seeds"])
        if defense_seeds is None
        else defense_seeds
    )
    d_boot = (
        int(ds["bootstrap"]["resamples"])
        if defense_bootstrap_resamples is None
        else defense_bootstrap_resamples
    )
    cond_in = tuple(ds["conditions"]) if conditions is None else conditions
    v_ref_rows = (
        int(iv["reference_rows"])
        if val_reference_rows is None
        else val_reference_rows
    )
    v_reps = int(iv["replicates"]) if val_replicates is None else val_replicates
    v_train = int(iv["n_train"]) if val_n_train is None else val_n_train
    v_test = int(iv["n_test"]) if val_n_test is None else val_n_test
    v_boot = (
        int(iv["bootstrap_resamples"])
        if val_bootstrap_resamples is None
        else val_bootstrap_resamples
    )
    v_sigma = float(iv["sigma"]) if val_sigma is None else val_sigma
    v_target = (
        float(iv["target_coverage"])
        if val_target_coverage is None
        else val_target_coverage
    )
    d_seed_list, cond_list = _validate_inputs(
        source_commit=source_commit,
        model_manifest=model_manifest,
        embedder=embedder,
        defense_n_train=d_train,
        defense_n_test=d_test,
        defense_seeds=d_seeds,
        defense_bootstrap_resamples=d_boot,
        conditions=cond_in,
        val_reference_rows=v_ref_rows,
        val_replicates=v_reps,
        val_n_train=v_train,
        val_n_test=v_test,
        val_bootstrap_resamples=v_boot,
        val_sigma=v_sigma,
        val_target_coverage=v_target,
    )
    if model_manifest is None:
        manifest: Any = [
            {
                "id": frozen["embedding_channel"]["model_id"],
                "revision": frozen["embedding_channel"]["revision"],
                "runtime": "pure-numpy-bf16-embedding-rows",
                "note": "real mean-pooled token embeddings for U8 v7 channel",
            }
        ]
    else:
        manifest = copy.deepcopy(model_manifest)
    if embedder is None:
        embedder = CachedTokenEmbedder()
    deviations: List[str] = []
    if d_train != int(ds["n_train"]):
        deviations.append("defense_n_train differs from frozen threat model")
    if d_test != int(ds["n_test"]):
        deviations.append("defense_n_test differs from frozen threat model")
    if d_seed_list != [int(s) for s in ds["seeds"]]:
        deviations.append("defense_seeds differs from frozen threat model")
    if d_boot != int(ds["bootstrap"]["resamples"]):
        deviations.append("defense_bootstrap_resamples differs from frozen threat model")
    if cond_list != [str(c) for c in ds["conditions"]]:
        deviations.append("conditions differ from frozen threat model")
    if v_ref_rows != int(iv["reference_rows"]):
        deviations.append("val_reference_rows differs from frozen threat model")
    if v_reps != int(iv["replicates"]):
        deviations.append("val_replicates differs from frozen threat model")
    if v_train != int(iv["n_train"]):
        deviations.append("val_n_train differs from frozen threat model")
    if v_test != int(iv["n_test"]):
        deviations.append("val_n_test differs from frozen threat model")
    if v_boot != int(iv["bootstrap_resamples"]):
        deviations.append("val_bootstrap_resamples differs from frozen threat model")
    if abs(v_sigma - float(iv["sigma"])) > 1e-12:
        deviations.append("val_sigma differs from frozen threat model")
    if abs(v_target - float(iv["target_coverage"])) > 1e-12:
        deviations.append("val_target_coverage differs from frozen threat model")

    defense = _defense_sweep(
        embedder,
        n_train=int(d_train),
        n_test=int(d_test),
        seeds=d_seed_list,
        bootstrap_resamples=int(d_boot),
        conditions=cond_list,
    )
    validation = _interval_validation(
        embedder,
        reference_rows=int(v_ref_rows),
        reference_seed=int(iv["reference_seed"]),
        replicates=int(v_reps),
        n_train=int(v_train),
        n_test=int(v_test),
        bootstrap_resamples=int(v_boot),
        sigma=float(v_sigma),
        target_coverage=float(v_target),
    )
    input_dim = int(defense["input_embedding_dim"])
    try:
        tm_rel = tm_path.resolve().relative_to(BENCH_DIR.parent.resolve()).as_posix()
    except ValueError:
        tm_rel = str(tm_path)
    return {
        "schema_version": pf.RESULT_ENVELOPE_SCHEMA,
        "study_id": "U8-PRIVACY-FRONTIER",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {
            "split_id": SPLIT_ID,
            "split_sha256": pf.canonical_json_sha256(frozen),
            "threat_model_path": tm_rel,
        },
        "model_manifest": manifest,
        "seeds": d_seed_list,
        "metrics": {
            "row_count": int(defense["row_count"]) + len(validation["rows"]),
            "rows": defense["rows"],
            "frontier": defense["frontier"],
            "dominated": defense["dominated"],
            "objectives": frozen["objectives"],
            "interval_validation": validation,
            "embedding_channel": {
                "model_id": frozen["embedding_channel"]["model_id"],
                "revision": frozen["embedding_channel"]["revision"],
                "method": frozen["embedding_channel"]["method"],
                "hidden_size": input_dim,
                "embedding_bytes_per_item_f32": input_dim * 4,
            },
            "harness": {
                "defense_n_train": int(d_train),
                "defense_n_test": int(d_test),
                "defense_conditions": cond_list,
                "defense_bootstrap_resamples": int(d_boot),
                "fixed_attacker": "nearest_centroid",
                "adaptive_attackers": [
                    "gaussian_nb",
                    "ridge_linear",
                    "logistic_linear",
                    "knn_cosine_k5",
                ],
                "interval_validation_methods": list(INTERVAL_METHODS),
                "interval_sigma": float(v_sigma),
                "text_template": frozen["embedding_channel"]["text_template"],
            },
        },
        "uncertainties": {
            "method": (
                "defense sweep uses percentile bootstrap intervals pooled across seeds; "
                "interval validation uses independent replicate draws and a large-sample "
                "reference NB AUC on the raw embedding channel"
            ),
            "note": (
                "descriptive development pilot; sigma=0.25 transferred from v6 synthetic "
                "calibration; coverage check not a formal guarantee"
            ),
        },
        "deviations": deviations,
        "artifacts": list(artifacts)
        if artifacts is not None
        else [
            "bench/privacy_embedding_calibration_pilot.py",
            "bench/splits/u8_privacy_embedding_calibration_threat_model_v7.json",
            "bench/results/wave5_u8_privacy_embedding_calibration_pilot_v7.json",
            "bench/PRIVACY_FRONTIER_PILOT_V7.md",
        ],
        "limits": (
            "Development-only U8 pilot: real pretrained mean-pooled SmolLM2 token embeddings "
            "on templated synthetic text; defense sweep over linear/cluster/PCA conditions "
            "plus fixed centroid and four defense-aware attackers; interval validation on raw "
            "embedding channel with large-sample reference and sigma=0.25 smoothed bootstrap; "
            "heuristic smoothing not formal guarantee; no contextual-channel validation, "
            "privacy/security proof, hidden split, confirmatory claim, CLAIMS.md change, or "
            "Baseline 2026 change."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--threat-model", type=Path, default=None)
    parser.add_argument("--doc", default="bench/PRIVACY_FRONTIER_PILOT_V7.md")
    args = parser.parse_args(argv)
    tm_path = args.threat_model if args.threat_model is not None else THREAT_MODEL_PATH
    try:
        tm_rel = Path(tm_path).resolve().relative_to(
            BENCH_DIR.parent.resolve()
        ).as_posix()
    except ValueError:
        tm_rel = str(tm_path)
    report = run_pilot(
        source_commit=args.source_commit,
        threat_model_path=tm_path,
        artifacts=[
            "bench/privacy_embedding_calibration_pilot.py",
            tm_rel,
            args.out_result.as_posix(),
            args.doc,
        ],
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "defense_summary": [
            {
                "id": row["id"],
                "utility": round(row["utility"], 4),
                "nb": round(row["leakage_adaptive_nb_auc"], 4),
                "ridge": round(row["leakage_adaptive_ridge_auc"], 4),
                "knn": round(row["leakage_adaptive_knn_auc"], 4),
            }
            for row in report["metrics"]["rows"]
        ],
        "frontier": [r["id"] for r in report["metrics"]["frontier"]],
        "interval_validation": {
            "reference_auc": report["metrics"]["interval_validation"]["reference_auc"],
            "rows": [
                {
                    "method": row["method"],
                    "sigma": row["sigma"],
                    "coverage": round(row["coverage"], 4),
                    "width": round(row["mean_ci_width"], 4),
                }
                for row in report["metrics"]["interval_validation"]["rows"]
            ],
        },
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
