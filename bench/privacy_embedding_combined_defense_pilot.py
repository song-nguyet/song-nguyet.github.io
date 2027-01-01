#!/usr/bin/env python3
"""U8 v9 combined cluster+PCA defense sweep pilot on real token embeddings (development-only).

Sweeps raw, linear erasure, cluster-8 scrub, PCA-16 truncation, and prespecified combined
cluster_4/8 + PCA_8/12/16 defenses on cached SmolLM2-135M mean token embeddings with fixed
nearest-centroid plus defense-aware NB/ridge/logistic/cosine-kNN attackers.

Development-only; frozen threat model in
`bench/splits/u8_privacy_embedding_combined_defense_threat_model_v9.json`; heuristic defenses,
no privacy/security proof, hidden split, or confirmatory claim.
"""
from __future__ import annotations

import argparse
import copy
import json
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
    from . import privacy_contextual_pilot as pcp
    from . import privacy_embedding_calibration_pilot as pecp
    from . import privacy_embedding_pilot as pep
    from . import privacy_frontier as pf
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import privacy_adaptive_pilot as pap  # type: ignore
    import privacy_contextual_pilot as pcp  # type: ignore
    import privacy_embedding_calibration_pilot as pecp  # type: ignore
    import privacy_embedding_pilot as pep  # type: ignore
    import privacy_frontier as pf  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u8-privacy-embedding-combined-defense-v9"
THREAT_MODEL_PATH = (
    BENCH_DIR
    / "splits"
    / "u8_privacy_embedding_combined_defense_threat_model_v9.json"
)
THREAT_MODEL_V10_PATH = (
    BENCH_DIR
    / "splits"
    / "u8_privacy_contextual_combined_defense_threat_model_v10.json"
)
CONDITIONS: Tuple[str, ...] = (
    "raw",
    "linear_erasure",
    "cluster_8_scrub",
    "pca_16_truncate",
    "cluster_4_pca_8",
    "cluster_4_pca_16",
    "cluster_8_pca_8",
    "cluster_8_pca_12",
    "cluster_8_pca_16",
)
DEFAULT_N_TRAIN = 180
DEFAULT_N_TEST = 90
DEFAULT_SEEDS: Tuple[int, ...] = (7, 11, 13)
DEFAULT_BOOTSTRAP = 100
CONFIDENCE = 0.95
LEAKAGE_METRICS: Tuple[str, ...] = (
    "leakage_fixed_auc",
    "leakage_adaptive_nb_auc",
    "leakage_adaptive_ridge_auc",
    "leakage_adaptive_logistic_auc",
    "leakage_adaptive_knn_auc",
)
ALL_METRICS: Tuple[str, ...] = ("utility",) + LEAKAGE_METRICS


def load_threat_model(path: Path | str | None = None) -> Dict[str, Any]:
    tm_path = Path(path) if path is not None else THREAT_MODEL_PATH
    if not tm_path.is_file():
        raise FileNotFoundError(f"Missing frozen threat model: {tm_path}")
    model = json.loads(tm_path.read_text(encoding="utf-8"))
    if not isinstance(model, dict) or not isinstance(model.get("split_id"), str) or not re.fullmatch(
        r"u8-privacy-(?:embedding|contextual)-combined-defense-v\d+",
        model["split_id"],
    ):
        raise ValueError("frozen combined-defense threat model wrong split_id")
    return model


def threat_model_sha256(path: Path | str | None = None) -> str:
    return pf.canonical_json_sha256(load_threat_model(path))


def parse_condition(condition: str) -> Tuple[str, Optional[int], Optional[int]]:
    if condition in ("raw", "linear_erasure"):
        return condition, None, None
    m = re.fullmatch(r"cluster_(\d+)_scrub", condition)
    if m:
        k = int(m.group(1))
        if k < 1:
            raise ValueError("cluster k must be >= 1")
        return "cluster_scrub", k, None
    m = re.fullmatch(r"pca_(\d+)_truncate", condition)
    if m:
        p = int(m.group(1))
        if p < 1:
            raise ValueError("pca components must be >= 1")
        return "pca_truncate", None, p
    m = re.fullmatch(r"cluster_(\d+)_pca_(\d+)", condition)
    if m:
        k, p = int(m.group(1)), int(m.group(2))
        if k < 1 or p < 1:
            raise ValueError("cluster k and pca components must be >= 1")
        return "cluster_pca", k, p
    raise ValueError(f"unsupported defense condition {condition!r}")


def _pca_only(
    train_x: np.ndarray, test_x: np.ndarray, components: int
) -> Tuple[np.ndarray, np.ndarray]:
    center = train_x.mean(axis=0)
    xc = train_x - center
    tc = test_x - center
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    p = min(int(components), vt.shape[0])
    basis = vt[:p].T
    return xc @ basis, tc @ basis


def cluster_pca_transform(
    train_x: Any,
    train_s: Any,
    test_x: Any,
    *,
    k: int,
    components: int,
    seed: int = 20270101,
) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive int")
    if (
        isinstance(components, bool)
        or not isinstance(components, int)
        or components < 1
    ):
        raise ValueError("components must be a positive int")
    tr, te = pcp.cluster_scrub_transform(train_x, train_s, test_x, k=k, seed=seed)
    return _pca_only(tr, te, components)


def _condition_description(condition: str) -> str:
    kind, k, p = parse_condition(condition)
    if kind == "raw":
        return "no defense"
    if kind == "linear_erasure":
        return "global linear sensitive-direction erasure"
    if kind == "cluster_scrub":
        return (
            f"global linear erasure + k={k} cluster-local sensitive direction erasure"
        )
    if kind == "pca_truncate":
        return f"global linear erasure + PCA truncation to {p} components"
    if kind == "cluster_pca":
        return (
            f"global linear erasure + k={k} cluster-local erasure + PCA truncation "
            f"to {p} components"
        )
    raise ValueError(f"unsupported condition {condition!r}")


def _validate_inputs(
    *,
    source_commit: Any,
    model_manifest: Any,
    embedder: Any,
    n_train: Any,
    n_test: Any,
    seeds: Any,
    bootstrap_resamples: Any,
    conditions: Any,
) -> Tuple[List[int], List[str]]:
    if not isinstance(source_commit, str) or not HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if model_manifest is not None and (
        not model_manifest or not isinstance(model_manifest, (dict, list))
    ):
        raise ValueError("model_manifest must be a non-empty object or list")
    if embedder is not None and not callable(getattr(embedder, "encode_texts", None)):
        raise ValueError("embedder must provide encode_texts")
    for name, value in (("n_train", n_train), ("n_test", n_test)):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 8
            or value % 2 != 0
        ):
            raise ValueError(f"{name} must be an even int >= 8")
    if (
        not isinstance(seeds, (list, tuple))
        or not seeds
        or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds)
        or len(set(int(s) for s in seeds)) != len(seeds)
    ):
        raise ValueError("seeds must be a non-empty list of unique ints")
    if (
        isinstance(bootstrap_resamples, bool)
        or not isinstance(bootstrap_resamples, int)
        or bootstrap_resamples < 1
    ):
        raise ValueError("bootstrap_resamples must be a positive int")
    if not isinstance(conditions, (list, tuple)) or not conditions:
        raise ValueError("conditions must be non-empty")
    cond_list = [str(c) for c in conditions]
    if len(set(cond_list)) != len(cond_list):
        raise ValueError("conditions must be unique")
    for condition in cond_list:
        parse_condition(condition)
    return [int(s) for s in seeds], cond_list


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    embedder: Any = None,
    threat_model_path: Path | str | None = None,
    artifacts: Optional[Sequence[str]] = None,
    n_train: Optional[int] = None,
    n_test: Optional[int] = None,
    seeds: Optional[Sequence[int]] = None,
    bootstrap_resamples: Optional[int] = None,
    conditions: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    tm_path = (
        Path(threat_model_path)
        if threat_model_path is not None
        else THREAT_MODEL_PATH
    )
    frozen = load_threat_model(tm_path)
    cfg = frozen["defense_sweep"]
    r_train = int(cfg["n_train"]) if n_train is None else n_train
    r_test = int(cfg["n_test"]) if n_test is None else n_test
    r_seeds = (
        tuple(int(s) for s in cfg["seeds"]) if seeds is None else seeds
    )
    r_boot = (
        int(cfg["bootstrap"]["resamples"])
        if bootstrap_resamples is None
        else bootstrap_resamples
    )
    r_cond_in = tuple(cfg["conditions"]) if conditions is None else conditions
    seed_list, cond_list = _validate_inputs(
        source_commit=source_commit,
        model_manifest=model_manifest,
        embedder=embedder,
        n_train=r_train,
        n_test=r_test,
        seeds=r_seeds,
        bootstrap_resamples=r_boot,
        conditions=r_cond_in,
    )
    if model_manifest is None:
        manifest: Any = [
            {
                "id": frozen["embedding_channel"]["model_id"],
                "revision": frozen["embedding_channel"]["revision"],
                "runtime": "pure-numpy-bf16-embedding-rows",
                "note": "real mean-pooled token embeddings for U8 v9 defense sweep",
            }
        ]
    else:
        manifest = copy.deepcopy(model_manifest)
    if embedder is None:
        embedder = pecp.CachedTokenEmbedder()
    deviations: List[str] = []
    if r_train != int(cfg["n_train"]):
        deviations.append("n_train differs from frozen threat model")
    if r_test != int(cfg["n_test"]):
        deviations.append("n_test differs from frozen threat model")
    if seed_list != [int(s) for s in cfg["seeds"]]:
        deviations.append("seeds differ from frozen threat model")
    if r_boot != int(cfg["bootstrap"]["resamples"]):
        deviations.append("bootstrap_resamples differs from frozen threat model")
    if cond_list != [str(c) for c in cfg["conditions"]]:
        deviations.append("conditions differ from frozen threat model")

    collected: Dict[int, Dict[str, List[np.ndarray]]] = {
        idx: {metric: [] for metric in ALL_METRICS}
        for idx in range(len(cond_list))
    }
    per_seed_records: Dict[int, List[Dict[str, Any]]] = {
        idx: [] for idx in range(len(cond_list))
    }
    input_dim: Optional[int] = None
    defended_dim: Dict[str, int] = {}
    params = {c: parse_condition(c) for c in cond_list}
    for seed in seed_list:
        split = pecp._make_split(embedder, r_train, r_test, seed)
        x_tr, x_te = split["x_tr"], split["x_te"]
        y_tr, y_te = split["y_tr"], split["y_te"]
        s_tr, s_te = split["s_tr"], split["s_te"]
        if input_dim is None:
            input_dim = int(x_tr.shape[1])
        elif int(x_tr.shape[1]) != input_dim:
            raise ValueError("embedding dim changed across seeds")
        direction = pep.sensitive_direction(x_tr, s_tr)
        for idx, condition in enumerate(cond_list):
            kind, k, p = params[condition]
            if kind == "raw":
                tr, te = x_tr, x_te
            elif kind == "linear_erasure":
                tr = pep.scrub_sensitive_direction(x_tr, direction, 1.0)
                te = pep.scrub_sensitive_direction(x_te, direction, 1.0)
            elif kind == "cluster_scrub":
                tr, te = pcp.cluster_scrub_transform(
                    x_tr, s_tr, x_te, k=int(k), seed=seed * 17 + 3
                )
            elif kind == "pca_truncate":
                tr, te = pcp.pca_truncate_transform(
                    x_tr, s_tr, x_te, components=int(p)
                )
            elif kind == "cluster_pca":
                tr, te = cluster_pca_transform(
                    x_tr,
                    s_tr,
                    x_te,
                    k=int(k),
                    components=int(p),
                    seed=seed * 17 + 3,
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
            collected[idx]["utility"].append(
                pap._bootstrap_utility_samples(
                    tr,
                    y_tr,
                    te,
                    y_te,
                    np.random.default_rng(base_rng),
                    r_boot,
                )
            )
            for metric_index, metric in enumerate(LEAKAGE_METRICS):
                collected[idx][metric].append(
                    pap._bootstrap_auc_samples(
                        s_te,
                        score_by_metric[metric],
                        np.random.default_rng(
                            base_rng + (metric_index + 1) * 1009
                        ),
                        r_boot,
                    )
                )
            per_seed_records[idx].append({
                "seed": int(seed),
                "utility": util,
                **aucs,
            })

    points: List[Dict[str, Any]] = []
    for idx, condition in enumerate(cond_list):
        records = per_seed_records[idx]
        point: Dict[str, Any] = {
            "id": condition,
            "condition": condition,
            "defense": _condition_description(condition),
            "n_train": int(r_train),
            "n_test": int(r_test),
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
            "split_id": frozen["split_id"],
            "split_sha256": pf.canonical_json_sha256(frozen),
            "threat_model_path": tm_rel,
        },
        "model_manifest": manifest,
        "seeds": seed_list,
        "metrics": {
            "row_count": len(points),
            "rows": points,
            "frontier": frontier["frontier"],
            "dominated": frontier["dominated"],
            "objectives": frozen["objectives"],
            "embedding_channel": {
                "model_id": frozen["embedding_channel"]["model_id"],
                "revision": frozen["embedding_channel"]["revision"],
                "method": frozen["embedding_channel"]["method"],
                "hidden_size": int(input_dim or 0),
                "embedding_bytes_per_item_f32": int((input_dim or 0) * 4),
            },
            "harness": {
                "n_train": int(r_train),
                "n_test": int(r_test),
                "conditions": cond_list,
                "bootstrap_resamples": int(r_boot),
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
                "real mean-token-embedding defense sweep; percentile bootstrap over held-out "
                "rows, AUC stratified by sensitive label, pooled across seeds"
            ),
            "note": (
                "combined cluster+PCA conditions are prespecified development hypotheses; "
                "descriptive only, no privacy/security guarantee"
            ),
        },
        "deviations": deviations,
        "artifacts": list(artifacts)
        if artifacts is not None
        else [
            "bench/privacy_embedding_combined_defense_pilot.py",
            "bench/splits/u8_privacy_embedding_combined_defense_threat_model_v9.json",
            "bench/results/wave5_u8_privacy_embedding_combined_defense_v9.json",
            "bench/PRIVACY_FRONTIER_PILOT_V9.md",
        ],
        "limits": (
            "Development-only U8 pilot: real pretrained mean-pooled SmolLM2 token embeddings "
            "on templated synthetic text; prespecified raw, linear erasure, cluster, PCA, and "
            "combined cluster+PCA defenses; fixed centroid plus four defense-aware attackers; "
            "heuristic defenses not differential privacy or formal guarantees; no contextual "
            "channel validation, privacy/security proof, hidden split, confirmatory claim, "
            "CLAIMS.md change, or Baseline 2026 change."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--threat-model", type=Path, default=None)
    parser.add_argument("--channel", choices=("token", "contextual"), default="token")
    parser.add_argument("--doc", default="bench/PRIVACY_FRONTIER_PILOT_V9.md")
    args = parser.parse_args(argv)
    tm_path = args.threat_model if args.threat_model is not None else THREAT_MODEL_PATH
    try:
        tm_rel = Path(tm_path).resolve().relative_to(
            BENCH_DIR.parent.resolve()
        ).as_posix()
    except ValueError:
        tm_rel = str(tm_path)
    embedder = None
    if args.channel == "contextual":
        try:
            from .privacy_contextual_pilot import SmolContextualHiddenEmbedder
        except ImportError:  # executed as a script
            from privacy_contextual_pilot import SmolContextualHiddenEmbedder  # type: ignore
        embedder = SmolContextualHiddenEmbedder()
    report = run_pilot(
        source_commit=args.source_commit,
        embedder=embedder,
        threat_model_path=tm_path,
        artifacts=[
            "bench/privacy_embedding_combined_defense_pilot.py",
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
        "frontier": [r["id"] for r in report["metrics"]["frontier"]],
        "summary": [
            {
                "id": row["id"],
                "dim": row["defended_dim"],
                "utility": round(row["utility"], 4),
                "nb": round(row["leakage_adaptive_nb_auc"], 4),
                "ridge": round(row["leakage_adaptive_ridge_auc"], 4),
                "knn": round(row["leakage_adaptive_knn_auc"], 4),
            }
            for row in report["metrics"]["rows"]
        ],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
