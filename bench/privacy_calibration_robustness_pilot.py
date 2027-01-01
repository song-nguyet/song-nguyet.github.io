#!/usr/bin/env python3
"""U8 v12 calibration robustness pilot across Gaussian distributions (development-only).

Tests channel-specific minimum-halfwidth floor calibration on four synthetic Gaussian
distributions (3/5/8 feature dimensions, label coupling 0.0/0.25), calibrating on seed 20270101
and validating on independent seed 20270102 against large-sample reference NB AUCs.

Development-only; frozen threat model in
`bench/splits/u8_privacy_calibration_robustness_threat_model_v12.json`; heuristic calibration,
no formal guarantee, hidden split, privacy/security proof, or confirmatory claim.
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
    from . import privacy_calibration_pilot as pcal
    from . import privacy_contextual_pilot as pcp
    from . import privacy_embedding_interval_calibration_pilot as peicp
    from . import privacy_frontier as pf
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import privacy_adaptive_pilot as pap  # type: ignore
    import privacy_calibration_pilot as pcal  # type: ignore
    import privacy_contextual_pilot as pcp  # type: ignore
    import privacy_embedding_interval_calibration_pilot as peicp  # type: ignore
    import privacy_frontier as pf  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u8-privacy-calibration-robustness-v12"
THREAT_MODEL_PATH = (
    BENCH_DIR
    / "splits"
    / "u8_privacy_calibration_robustness_threat_model_v12.json"
)
METHODS: Tuple[str, ...] = (
    "percentile",
    "bca",
    "smoothed_percentile",
    "min_halfwidth_percentile",
)
DEFAULT_REFERENCE_ROWS = 2000
DEFAULT_REFERENCE_SEED = 20261231
DEFAULT_CALIBRATION_SEED = 20270101
DEFAULT_VALIDATION_SEED = 20270102
DEFAULT_REPLICATES = 100
DEFAULT_N_TRAIN = 120
DEFAULT_N_TEST = 60
DEFAULT_BOOTSTRAP_RESAMPLES = 100
CONFIDENCE = 0.95
DEFAULT_SIGMA = 0.25
DEFAULT_FLOOR_GRID: Tuple[float, ...] = (
    0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15,
)
DEFAULT_TARGET = 0.95
DEFAULT_TOLERANCE = 0.01


def load_threat_model(path: Path | str | None = None) -> Dict[str, Any]:
    tm_path = Path(path) if path is not None else THREAT_MODEL_PATH
    if not tm_path.is_file():
        raise FileNotFoundError(f"Missing frozen threat model: {tm_path}")
    model = json.loads(tm_path.read_text(encoding="utf-8"))
    if not isinstance(model, dict) or model.get("split_id") != SPLIT_ID:
        raise ValueError("frozen robustness threat model wrong split_id")
    return model


def threat_model_sha256(path: Path | str | None = None) -> str:
    return pf.canonical_json_sha256(load_threat_model(path))


def make_gaussian_data(
    n: int,
    seed: int,
    *,
    feature_dim: int = 5,
    coupling: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 8 or n % 2 != 0:
        raise ValueError("n must be an even int >= 8")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    if (
        isinstance(feature_dim, bool)
        or not isinstance(feature_dim, int)
        or feature_dim < 3
    ):
        raise ValueError("feature_dim must be an int >= 3")
    if isinstance(coupling, bool) or not isinstance(coupling, (int, float)):
        raise ValueError("coupling must be a number in [0, 1]")
    cpl = float(coupling)
    if not math.isfinite(cpl) or not (0.0 <= cpl <= 1.0):
        raise ValueError("coupling must be a number in [0, 1]")
    rng = random.Random(seed)
    labels_y = [0, 1] * (n // 2)
    rng.shuffle(labels_y)
    labels_s: List[int] = []
    for yv in labels_y:
        if rng.random() < cpl:
            labels_s.append(yv)
        else:
            labels_s.append(rng.randint(0, 1))
    if len(set(labels_s)) < 2:
        labels_s[0] = 1 - labels_s[0]
    rows: List[List[float]] = []
    for yv, sv in zip(labels_y, labels_s):
        util = 2.0 * yv + rng.gauss(0.0, 0.6)
        private = 2.0 * sv + 0.35 * yv + rng.gauss(0.0, 0.6)
        shared = 1.1 * yv + rng.gauss(0.0, 0.5)
        extras = [rng.gauss(0.0, 1.0) for _ in range(feature_dim - 3)]
        rows.append([util, private, shared] + extras)
    return (
        np.asarray(rows, dtype=np.float64),
        np.asarray(labels_y, dtype=np.int64),
        np.asarray(labels_s, dtype=np.int64),
    )


def _precompute(
    *,
    feature_dim: int,
    coupling: float,
    base_seed: int,
    replicates: int,
    n_train: int,
    n_test: int,
    bootstrap_resamples: int,
) -> Dict[str, Any]:
    labels_list: List[np.ndarray] = []
    scores_list: List[np.ndarray] = []
    points: List[float] = []
    boots: List[np.ndarray] = []
    for rep in range(replicates):
        tr_x, _tr_y, tr_s = make_gaussian_data(
            n_train,
            base_seed * 10000 + rep * 2 + 1,
            feature_dim=feature_dim,
            coupling=coupling,
        )
        te_x, _te_y, te_s = make_gaussian_data(
            n_test,
            base_seed * 10000 + rep * 2 + 2,
            feature_dim=feature_dim,
            coupling=coupling,
        )
        scores = pap.gaussian_nb_scores(tr_x, tr_s, te_x)
        labels_list.append(te_s)
        scores_list.append(scores)
        points.append(float(pap._auc_from_scores(te_s, scores)))
        boots.append(
            pap._bootstrap_auc_samples(
                te_s,
                scores,
                np.random.default_rng(rep + 12345),
                bootstrap_resamples,
            )
        )
    return {
        "labels": labels_list,
        "scores": scores_list,
        "points": np.asarray(points, dtype=np.float64),
        "boots": boots,
    }


def _intervals(
    data: Mapping[str, Any],
    method: str,
    *,
    sigma: Optional[float] = None,
    floor: Optional[float] = None,
) -> List[Tuple[float, float]]:
    alpha = (1.0 - CONFIDENCE) / 2.0
    intervals: List[Tuple[float, float]] = []
    for rep, (labels, scores, point, boot) in enumerate(
        zip(data["labels"], data["scores"], data["points"], data["boots"])
    ):
        if method == "percentile":
            lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
        elif method == "bca":
            lo, hi = pcp.bca_auc_interval(labels, scores, boot, CONFIDENCE)
        elif method == "smoothed_percentile":
            if sigma is None:
                raise ValueError("smoothed_percentile requires sigma")
            s_boot = pcal.smoothed_bootstrap_auc_samples(
                labels,
                scores,
                float(sigma),
                np.random.default_rng(rep + 12345 + 1),
                int(len(boot)),
            )
            lo, hi = np.quantile(s_boot, [alpha, 1.0 - alpha])
        elif method == "min_halfwidth_percentile":
            if floor is None:
                raise ValueError("min_halfwidth_percentile requires floor")
            lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
            lo, hi = peicp.expand_interval(
                float(point), float(lo), float(hi), float(floor)
            )
        else:  # pragma: no cover
            raise ValueError(f"unknown method {method!r}")
        intervals.append((float(lo), float(hi)))
    return intervals


def _cov(
    intervals: Sequence[Tuple[float, float]], reference_auc: float
) -> Dict[str, Any]:
    covered = 0
    widths: List[float] = []
    for lo, hi in intervals:
        widths.append(float(hi - lo))
        if lo <= reference_auc <= hi:
            covered += 1
    return {
        "coverage": covered / len(intervals) if intervals else 0.0,
        "mean_width": float(np.mean(widths)) if widths else None,
    }


def _validate_inputs(
    *,
    source_commit: Any,
    model_manifest: Any,
    reference_rows: Any,
    replicates: Any,
    n_train: Any,
    n_test: Any,
    bootstrap_resamples: Any,
    floor_grid: Any,
    target_coverage: Any,
    tolerance: Any,
    sigma: Any,
    distributions: Any,
) -> Tuple[List[Mapping[str, Any]], List[float], float, float, float]:
    if not isinstance(source_commit, str) or not HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if model_manifest is not None and (
        not model_manifest or not isinstance(model_manifest, (dict, list))
    ):
        raise ValueError("model_manifest must be a non-empty object or list")
    if (
        isinstance(reference_rows, bool)
        or not isinstance(reference_rows, int)
        or reference_rows < 8
        or reference_rows % 2 != 0
    ):
        raise ValueError("reference_rows must be an even int >= 8")
    for name, value in (("n_train", n_train), ("n_test", n_test)):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 8
            or value % 2 != 0
        ):
            raise ValueError(f"{name} must be an even int >= 8")
    for name, value in (
        ("replicates", replicates),
        ("bootstrap_resamples", bootstrap_resamples),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive int")
    if not isinstance(floor_grid, (list, tuple)) or not floor_grid:
        raise ValueError("floor_grid must be non-empty")
    floors: List[float] = []
    for value in floor_grid:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("floor_grid values must be finite numbers")
        v = float(value)
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError("floor_grid values must be in [0, 1]")
        floors.append(v)
    floors = sorted(set(floors))
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise ValueError("sigma must be a finite number")
    sig = float(sigma)
    if not math.isfinite(sig) or sig < 0.0:
        raise ValueError("sigma must be non-negative finite")
    if (
        isinstance(target_coverage, bool)
        or not isinstance(target_coverage, (int, float))
        or not math.isfinite(float(target_coverage))
        or not (0.0 < float(target_coverage) < 1.0)
    ):
        raise ValueError("target_coverage must be in (0, 1)")
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(float(tolerance))
        or float(tolerance) < 0.0
        or float(tolerance) >= 1.0
    ):
        raise ValueError("tolerance must be in [0, 1)")
    if not isinstance(distributions, (list, tuple)) or not distributions:
        raise ValueError("distributions must be non-empty")
    dist_list: List[Mapping[str, Any]] = []
    ids = set()
    for dist in distributions:
        if not isinstance(dist, Mapping):
            raise ValueError("distribution entries must be mappings")
        dist_id = dist.get("id")
        if not isinstance(dist_id, str) or not dist_id or dist_id in ids:
            raise ValueError("distribution id must be a unique non-empty string")
        ids.add(dist_id)
        make_gaussian_data(
            8,
            1,
            feature_dim=dist.get("feature_dim"),
            coupling=dist.get("coupling"),
        )
        dist_list.append(dist)
    return dist_list, floors, sig, float(target_coverage), float(tolerance)


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    threat_model_path: Path | str | None = None,
    artifacts: Optional[Sequence[str]] = None,
    reference_rows: Optional[int] = None,
    replicates: Optional[int] = None,
    n_train: Optional[int] = None,
    n_test: Optional[int] = None,
    bootstrap_resamples: Optional[int] = None,
    floor_grid: Optional[Sequence[float]] = None,
    target_coverage: Optional[float] = None,
    tolerance: Optional[float] = None,
    sigma: Optional[float] = None,
    distributions: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    tm_path = (
        Path(threat_model_path)
        if threat_model_path is not None
        else THREAT_MODEL_PATH
    )
    frozen = load_threat_model(tm_path)
    ref_cfg = frozen["reference"]
    rep_cfg = frozen["replicates"]
    floor_cfg = frozen["min_halfwidth_percentile"]
    r_rows = int(ref_cfg["rows"]) if reference_rows is None else reference_rows
    r_reps = int(rep_cfg["replicates"]) if replicates is None else replicates
    r_train = int(rep_cfg["n_train"]) if n_train is None else n_train
    r_test = int(rep_cfg["n_test"]) if n_test is None else n_test
    r_boot = (
        int(rep_cfg["bootstrap_resamples"])
        if bootstrap_resamples is None
        else bootstrap_resamples
    )
    r_grid_in = (
        tuple(float(x) for x in floor_cfg["floor_grid"])
        if floor_grid is None
        else floor_grid
    )
    r_target = (
        float(floor_cfg["target_coverage"])
        if target_coverage is None
        else target_coverage
    )
    r_tol = float(floor_cfg["tolerance"]) if tolerance is None else tolerance
    r_sigma = (
        float(frozen["smoothed_bootstrap"]["sigma"]) if sigma is None else sigma
    )
    r_dists_in = (
        tuple(frozen["distributions"]) if distributions is None else distributions
    )
    dist_list, floors, sig, target, tol = _validate_inputs(
        source_commit=source_commit,
        model_manifest=model_manifest,
        reference_rows=r_rows,
        replicates=r_reps,
        n_train=r_train,
        n_test=r_test,
        bootstrap_resamples=r_boot,
        floor_grid=r_grid_in,
        target_coverage=r_target,
        tolerance=r_tol,
        sigma=r_sigma,
        distributions=r_dists_in,
    )
    if model_manifest is None:
        manifest: Any = [
            {
                "id": "synthetic-gaussian-calibration",
                "revision": "v12-dev",
                "note": "synthetic Gaussian calibration robustness benchmark; no neural model",
            }
        ]
    else:
        manifest = copy.deepcopy(model_manifest)
    cal_seed = int(rep_cfg["calibration_seed"])
    val_seed = int(rep_cfg["validation_seed"])
    ref_seed = int(ref_cfg["seed"])
    deviations: List[str] = []
    if r_rows != int(ref_cfg["rows"]):
        deviations.append("reference_rows differs from frozen threat model")
    if r_reps != int(rep_cfg["replicates"]):
        deviations.append("replicates differs from frozen threat model")
    if r_train != int(rep_cfg["n_train"]):
        deviations.append("n_train differs from frozen threat model")
    if r_test != int(rep_cfg["n_test"]):
        deviations.append("n_test differs from frozen threat model")
    if r_boot != int(rep_cfg["bootstrap_resamples"]):
        deviations.append("bootstrap_resamples differs from frozen threat model")
    if floors != sorted(float(x) for x in floor_cfg["floor_grid"]):
        deviations.append("floor_grid differs from frozen threat model")
    if abs(target - float(floor_cfg["target_coverage"])) > 1e-12:
        deviations.append("target_coverage differs from frozen threat model")
    if abs(tol - float(floor_cfg["tolerance"])) > 1e-12:
        deviations.append("tolerance differs from frozen threat model")
    if abs(sig - float(frozen["smoothed_bootstrap"]["sigma"])) > 1e-12:
        deviations.append("sigma differs from frozen threat model")
    if [d["id"] for d in dist_list] != [d["id"] for d in frozen["distributions"]]:
        deviations.append("distributions differ from frozen threat model")

    rows: List[Dict[str, Any]] = []
    dist_info: Dict[str, Any] = {}
    for dist in dist_list:
        dist_id = str(dist["id"])
        dim = int(dist["feature_dim"])
        coupling = float(dist["coupling"])
        ref_tr_x, _ry, ref_tr_s = make_gaussian_data(
            r_rows, ref_seed * 1009 + 701, feature_dim=dim, coupling=coupling
        )
        ref_te_x, _ry2, ref_te_s = make_gaussian_data(
            r_rows, ref_seed * 1009 + 702, feature_dim=dim, coupling=coupling
        )
        reference_auc = float(
            pap._auc_from_scores(
                ref_te_s,
                pap.gaussian_nb_scores(ref_tr_x, ref_tr_s, ref_te_x),
            )
        )
        cal = _precompute(
            feature_dim=dim,
            coupling=coupling,
            base_seed=cal_seed,
            replicates=r_reps,
            n_train=r_train,
            n_test=r_test,
            bootstrap_resamples=r_boot,
        )
        val = _precompute(
            feature_dim=dim,
            coupling=coupling,
            base_seed=val_seed,
            replicates=r_reps,
            n_train=r_train,
            n_test=r_test,
            bootstrap_resamples=r_boot,
        )
        cal_pct = _intervals(cal, "percentile")
        val_pct = _intervals(val, "percentile")
        cal_bca = _intervals(cal, "bca")
        val_bca = _intervals(val, "bca")
        cal_sm = _intervals(cal, "smoothed_percentile", sigma=sig)
        val_sm = _intervals(val, "smoothed_percentile", sigma=sig)
        floor_search: List[Dict[str, Any]] = []
        for floor in floors:
            c_int = [
                peicp.expand_interval(float(pt), float(lo), float(hi), floor)
                for pt, (lo, hi) in zip(cal["points"], cal_pct)
            ]
            stats_c = _cov(c_int, reference_auc)
            floor_search.append({
                "floor": float(floor),
                "calibration_coverage": stats_c["coverage"],
                "calibration_mean_width": stats_c["mean_width"],
            })
        target_eff = max(0.0, target - tol)
        candidates = [
            rec for rec in floor_search if rec["calibration_coverage"] >= target_eff
        ]
        if candidates:
            selected_rec = min(candidates, key=lambda rec: rec["floor"])
            met = True
        else:
            selected_rec = max(
                floor_search,
                key=lambda rec: (
                    rec["calibration_coverage"],
                    -(rec["calibration_mean_width"] or 0.0),
                ),
            )
            met = False
        selected_floor = float(selected_rec["floor"])
        cal_floor = [
            peicp.expand_interval(float(pt), float(lo), float(hi), selected_floor)
            for pt, (lo, hi) in zip(cal["points"], cal_pct)
        ]
        val_floor = [
            peicp.expand_interval(float(pt), float(lo), float(hi), selected_floor)
            for pt, (lo, hi) in zip(val["points"], val_pct)
        ]
        method_data = [
            ("percentile", None, None, _cov(cal_pct, reference_auc), _cov(val_pct, reference_auc)),
            ("bca", None, None, _cov(cal_bca, reference_auc), _cov(val_bca, reference_auc)),
            ("smoothed_percentile", sig, None, _cov(cal_sm, reference_auc), _cov(val_sm, reference_auc)),
            ("min_halfwidth_percentile", None, selected_floor, _cov(cal_floor, reference_auc), _cov(val_floor, reference_auc)),
        ]
        for method, sigma_value, floor_value, cal_stats, val_stats in method_data:
            rows.append({
                "distribution": dist_id,
                "feature_dim": dim,
                "coupling": coupling,
                "method": method,
                "sigma": sigma_value,
                "floor": floor_value,
                "calibration_coverage": float(cal_stats["coverage"]),
                "calibration_mean_width": float(cal_stats["mean_width"]),
                "validation_coverage": float(val_stats["coverage"]),
                "validation_mean_width": float(val_stats["mean_width"]),
                "calibration_met_target": bool(
                    cal_stats["coverage"] >= target - tol
                ),
                "validation_met_target": bool(
                    val_stats["coverage"] >= target
                ),
            })
        dist_info[dist_id] = {
            "feature_dim": dim,
            "coupling": coupling,
            "reference_auc": reference_auc,
            "selected_floor": selected_floor,
            "selection_met_target": bool(met),
            "floor_search": floor_search,
        }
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
        "seeds": [cal_seed, val_seed],
        "metrics": {
            "row_count": len(rows),
            "rows": rows,
            "distributions": dist_info,
            "target_coverage": target,
            "tolerance": tol,
            "sigma": sig,
            "calibration": {
                "replicates": int(r_reps),
                "n_train": int(r_train),
                "n_test": int(r_test),
                "bootstrap_resamples": int(r_boot),
                "reference_rows": int(r_rows),
                "seed": cal_seed,
            },
            "validation": {
                "replicates": int(r_reps),
                "n_train": int(r_train),
                "n_test": int(r_test),
                "bootstrap_resamples": int(r_boot),
                "reference_rows": int(r_rows),
                "seed": val_seed,
            },
            "harness": {
                "interval_methods": list(METHODS),
                "selection_rule": floor_cfg["selection_rule"],
                "smoothed_bootstrap": frozen["smoothed_bootstrap"]["definition"],
                "min_halfwidth_definition": floor_cfg["definition"],
                "metric": ref_cfg["metric"],
                "confidence": CONFIDENCE,
            },
        },
        "uncertainties": {
            "method": (
                "per-distribution channel-specific floor calibration on seed 20270101 and "
                "validation on seed 20270102 against large-sample reference NB AUCs"
            ),
            "note": (
                "synthetic Gaussian benchmark only; minimum-halfwidth correction is heuristic"
            ),
        },
        "deviations": deviations,
        "artifacts": list(artifacts)
        if artifacts is not None
        else [
            "bench/privacy_calibration_robustness_pilot.py",
            "bench/splits/u8_privacy_calibration_robustness_threat_model_v12.json",
            "bench/results/wave5_u8_privacy_calibration_robustness_v12.json",
            "bench/PRIVACY_FRONTIER_PILOT_V12.md",
        ],
        "limits": (
            "Development-only U8 calibration robustness audit across four synthetic Gaussian "
            "distributions (3/5/8 dims, coupling 0.0/0.25): percentile, BCa, smoothed sigma=0.25, "
            "and channel-calibrated minimum-halfwidth percentile interval; heuristic correction "
            "not a formal coverage guarantee; no real embedding/contextual channel at this "
            "step, no privacy/security proof, hidden split, confirmatory claim, CLAIMS.md "
            "change, or Baseline 2026 change."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--threat-model", type=Path, default=None)
    parser.add_argument("--doc", default="bench/PRIVACY_FRONTIER_PILOT_V12.md")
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
            "bench/privacy_calibration_robustness_pilot.py",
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
        "distributions": {
            dist: {
                "reference_auc": round(info["reference_auc"], 4),
                "selected_floor": info["selected_floor"],
            }
            for dist, info in report["metrics"]["distributions"].items()
        },
        "summary": [
            {
                "dist": row["distribution"],
                "method": row["method"],
                "cal": round(row["calibration_coverage"], 4),
                "val": round(row["validation_coverage"], 4),
                "width": round(row["validation_mean_width"], 4),
            }
            for row in report["metrics"]["rows"]
        ],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
