#!/usr/bin/env python3
"""U8 v6 calibration audit pilot: percentile vs BCa vs calibrated smoothed bootstrap.

Audits bootstrap interval coverage on the v2 synthetic 5-D Gaussian attribute-inference
benchmark. Ordinary bootstrap intervals degenerate at AUC=1; a smoothed (jittered) bootstrap adds
independent Gaussian score noise of scale sigma * std(scores) per resample. Sigma is chosen on
one calibration replicate seed and evaluated on an independent validation replicate seed.

Development-only; frozen threat model in
`bench/splits/u8_privacy_calibration_threat_model_v6.json`; synthetic benchmark only, no privacy
or security proof and no confirmatory claim.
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
    from . import privacy_contextual_pilot as pcp
    from . import privacy_frontier as pf
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import privacy_adaptive_pilot as pap  # type: ignore
    import privacy_contextual_pilot as pcp  # type: ignore
    import privacy_frontier as pf  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u8-privacy-calibration-v6"
THREAT_MODEL_PATH = BENCH_DIR / "splits" / "u8_privacy_calibration_threat_model_v6.json"
METHODS: Tuple[str, ...] = ("percentile", "bca", "smoothed_percentile")
DEFAULT_CALIBRATION_REPLICATES = 200
DEFAULT_VALIDATION_REPLICATES = 200
DEFAULT_BOOTSTRAP_RESAMPLES = 100
DEFAULT_REFERENCE_ROWS = 2000
DEFAULT_CALIBRATION_SEED = 20261230
DEFAULT_VALIDATION_SEED = 20261231
DEFAULT_SIGMA_GRID: Tuple[float, ...] = (
    0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
)
DEFAULT_TARGET_COVERAGE = 0.95
CONFIDENCE = 0.95


def load_threat_model(path: Path | str | None = None) -> Dict[str, Any]:
    tm_path = Path(path) if path is not None else THREAT_MODEL_PATH
    if not tm_path.is_file():
        raise FileNotFoundError(f"Missing frozen threat model: {tm_path}")
    model = json.loads(tm_path.read_text(encoding="utf-8"))
    if not isinstance(model, dict) or model.get("split_id") != SPLIT_ID:
        raise ValueError("frozen calibration threat model missing/wrong split_id")
    return model


def threat_model_sha256(path: Path | str | None = None) -> str:
    return pf.canonical_json_sha256(load_threat_model(path))


def smoothed_bootstrap_auc_samples(
    labels: Any,
    scores: Any,
    sigma: float,
    rng: np.random.Generator,
    resamples: int,
) -> np.ndarray:
    lab = np.asarray(labels, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float64)
    if lab.ndim != 1 or sc.ndim != 1 or lab.shape != sc.shape:
        raise ValueError("labels and scores must be 1D matching arrays")
    if not np.all(np.isfinite(sc)):
        raise ValueError("scores must be finite")
    if set(np.unique(lab).tolist()) != {0, 1}:
        raise ValueError("labels must contain classes 0 and 1")
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise ValueError("sigma must be a non-negative finite number")
    sig = float(sigma)
    if not math.isfinite(sig) or sig < 0.0:
        raise ValueError("sigma must be a non-negative finite number")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ValueError("resamples must be a positive int")
    pos = np.flatnonzero(lab == 1)
    neg = np.flatnonzero(lab == 0)
    if pos.size < 1 or neg.size < 1:
        raise ValueError("labels must contain classes 0 and 1")
    sp = sc[rng.choice(pos, size=(resamples, pos.size), replace=True)]
    sn = sc[rng.choice(neg, size=(resamples, neg.size), replace=True)]
    noise_scale = sig * float(np.std(sc))
    if noise_scale > 0.0:
        sp = sp + rng.normal(0.0, noise_scale, size=sp.shape)
        sn = sn + rng.normal(0.0, noise_scale, size=sn.shape)
    wins = np.sum(sp[:, :, None] > sn[:, None, :], axis=(1, 2)).astype(np.float64)
    wins += 0.5 * np.sum(sp[:, :, None] == sn[:, None, :], axis=(1, 2))
    return wins / float(pos.size * neg.size)


def _reference_auc(seed: int, reference_rows: int) -> float:
    ref_train_x, _ref_train_y, ref_train_s = pap._make_data(
        reference_rows, seed * 1009 + 701
    )
    ref_test_x, _ref_test_y, ref_test_s = pap._make_data(
        reference_rows, seed * 1009 + 702
    )
    scores = pap.gaussian_nb_scores(ref_train_x, ref_train_s, ref_test_x)
    return float(pap._auc_from_scores(ref_test_s, scores))


def evaluate_replicates(
    *,
    seed: int,
    replicates: int,
    n_train: int,
    n_test: int,
    bootstrap_resamples: int,
    reference_auc: float,
    method: str,
    sigma: Optional[float] = None,
    confidence: float = CONFIDENCE,
) -> Dict[str, Any]:
    if method not in METHODS:
        raise ValueError(f"unknown interval method {method!r}")
    if method == "smoothed_percentile":
        if sigma is None:
            raise ValueError("smoothed_percentile requires sigma")
    alpha = (1.0 - float(confidence)) / 2.0
    covered = 0
    widths: List[float] = []
    for rep in range(replicates):
        train_x, _train_y, train_s = pap._make_data(
            n_train, seed * 10000 + rep * 2 + 1
        )
        test_x, _test_y, test_s = pap._make_data(
            n_test, seed * 10000 + rep * 2 + 2
        )
        scores = pap.gaussian_nb_scores(train_x, train_s, test_x)
        base_rng = seed * 777 + rep * 13 + 5
        if method == "smoothed_percentile":
            boot = smoothed_bootstrap_auc_samples(
                test_s,
                scores,
                float(sigma),
                np.random.default_rng(base_rng),
                bootstrap_resamples,
            )
        else:
            boot = pap._bootstrap_auc_samples(
                test_s,
                scores,
                np.random.default_rng(base_rng),
                bootstrap_resamples,
            )
        if method == "bca":
            lo, hi = pcp.bca_auc_interval(test_s, scores, boot, confidence)
        else:
            lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
            lo, hi = float(lo), float(hi)
        widths.append(hi - lo)
        if lo <= reference_auc <= hi:
            covered += 1
    return {
        "coverage": covered / replicates,
        "mean_ci_width": float(np.mean(widths)) if widths else None,
        "replicates": int(replicates),
    }


def _validate_inputs(
    *,
    source_commit: Any,
    model_manifest: Any,
    calibration_replicates: Any,
    validation_replicates: Any,
    bootstrap_resamples: Any,
    reference_rows: Any,
    sigma_grid: Any,
    target_coverage: Any,
) -> Tuple[List[float], float]:
    if not isinstance(source_commit, str) or not HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if model_manifest is not None and (
        not model_manifest or not isinstance(model_manifest, (dict, list))
    ):
        raise ValueError("model_manifest must be a non-empty object or list")
    for name, value in (
        ("calibration_replicates", calibration_replicates),
        ("validation_replicates", validation_replicates),
        ("bootstrap_resamples", bootstrap_resamples),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive int")
    if (
        isinstance(reference_rows, bool)
        or not isinstance(reference_rows, int)
        or reference_rows < 8
        or reference_rows % 2 != 0
    ):
        raise ValueError("reference_rows must be an even int >= 8")
    if not isinstance(sigma_grid, (list, tuple)) or not sigma_grid:
        raise ValueError("sigma_grid must be non-empty")
    sigmas: List[float] = []
    for value in sigma_grid:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("sigma_grid values must be finite numbers")
        v = float(value)
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError("sigma_grid values must be positive finite numbers")
        if v in sigmas:
            raise ValueError("sigma_grid values must be unique")
        sigmas.append(v)
    if (
        isinstance(target_coverage, bool)
        or not isinstance(target_coverage, (int, float))
        or not math.isfinite(float(target_coverage))
        or not (0.0 < float(target_coverage) < 1.0)
    ):
        raise ValueError("target_coverage must be in (0, 1)")
    return sorted(sigmas), float(target_coverage)


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    calibration_replicates: Optional[int] = None,
    validation_replicates: Optional[int] = None,
    bootstrap_resamples: Optional[int] = None,
    reference_rows: Optional[int] = None,
    sigma_grid: Optional[Sequence[float]] = None,
    target_coverage: Optional[float] = None,
    threat_model_path: Path | str | None = None,
    artifacts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    tm_path = (
        Path(threat_model_path)
        if threat_model_path is not None
        else THREAT_MODEL_PATH
    )
    frozen = load_threat_model(tm_path)
    cal_cfg = frozen["calibration"]
    val_cfg = frozen["validation"]
    cal_reps = (
        int(cal_cfg["replicates"])
        if calibration_replicates is None
        else calibration_replicates
    )
    val_reps = (
        int(val_cfg["replicates"])
        if validation_replicates is None
        else validation_replicates
    )
    boot_resamples = (
        int(cal_cfg["bootstrap_resamples"])
        if bootstrap_resamples is None
        else bootstrap_resamples
    )
    ref_rows = (
        int(cal_cfg["reference_rows"])
        if reference_rows is None
        else reference_rows
    )
    grid_in = (
        tuple(float(x) for x in frozen["sigma_grid"])
        if sigma_grid is None
        else sigma_grid
    )
    target = (
        float(frozen["target_coverage"])
        if target_coverage is None
        else target_coverage
    )
    sigma_list, target = _validate_inputs(
        source_commit=source_commit,
        model_manifest=model_manifest,
        calibration_replicates=cal_reps,
        validation_replicates=val_reps,
        bootstrap_resamples=boot_resamples,
        reference_rows=ref_rows,
        sigma_grid=grid_in,
        target_coverage=target,
    )
    if model_manifest is None:
        manifest: Any = [
            {
                "id": "synthetic-gaussian-calibration",
                "revision": "v6-dev",
                "note": "v2 synthetic 5-D Gaussian generator; no neural model",
            }
        ]
    else:
        manifest = copy.deepcopy(model_manifest)
    cal_seed = int(cal_cfg["seed"])
    val_seed = int(val_cfg["seed"])
    deviations: List[str] = []
    if cal_reps != int(cal_cfg["replicates"]):
        deviations.append("calibration_replicates differs from frozen threat model")
    if val_reps != int(val_cfg["replicates"]):
        deviations.append("validation_replicates differs from frozen threat model")
    if boot_resamples != int(cal_cfg["bootstrap_resamples"]):
        deviations.append("bootstrap_resamples differs from frozen threat model")
    if ref_rows != int(cal_cfg["reference_rows"]):
        deviations.append("reference_rows differs from frozen threat model")
    if sigma_list != sorted(float(x) for x in frozen["sigma_grid"]):
        deviations.append("sigma_grid differs from frozen threat model")
    if abs(target - float(frozen["target_coverage"])) > 1e-12:
        deviations.append("target_coverage differs from frozen threat model")

    reference_auc = _reference_auc(cal_seed, ref_rows)
    sigma_search: List[Dict[str, Any]] = []
    for sigma in sigma_list:
        result = evaluate_replicates(
            seed=cal_seed,
            replicates=cal_reps,
            n_train=int(cal_cfg["n_train"]),
            n_test=int(cal_cfg["n_test"]),
            bootstrap_resamples=boot_resamples,
            reference_auc=reference_auc,
            method="smoothed_percentile",
            sigma=sigma,
        )
        sigma_search.append({
            "sigma": float(sigma),
            "calibration_coverage": result["coverage"],
            "calibration_mean_width": result["mean_ci_width"],
        })
    candidates = [rec for rec in sigma_search if rec["calibration_coverage"] >= target]
    if candidates:
        selected_rec = min(candidates, key=lambda rec: rec["sigma"])
        selection_met_target = True
    else:
        selected_rec = max(
            sigma_search,
            key=lambda rec: (rec["calibration_coverage"], -rec["calibration_mean_width"]),
        )
        selection_met_target = False
    selected_sigma = float(selected_rec["sigma"])

    rows: List[Dict[str, Any]] = []
    for method in METHODS:
        if method == "smoothed_percentile":
            sigma_value: Optional[float] = selected_sigma
            cal_result = {
                "coverage": selected_rec["calibration_coverage"],
                "mean_ci_width": selected_rec["calibration_mean_width"],
            }
        else:
            sigma_value = None
            cal_result = evaluate_replicates(
                seed=cal_seed,
                replicates=cal_reps,
                n_train=int(cal_cfg["n_train"]),
                n_test=int(cal_cfg["n_test"]),
                bootstrap_resamples=boot_resamples,
                reference_auc=reference_auc,
                method=method,
            )
        val_result = evaluate_replicates(
            seed=val_seed,
            replicates=val_reps,
            n_train=int(val_cfg["n_train"]),
            n_test=int(val_cfg["n_test"]),
            bootstrap_resamples=boot_resamples,
            reference_auc=reference_auc,
            method=method,
            sigma=sigma_value,
        )
        rows.append({
            "method": method,
            "sigma": sigma_value,
            "calibration_coverage": float(cal_result["coverage"]),
            "calibration_mean_width": float(cal_result["mean_ci_width"]),
            "validation_coverage": float(val_result["coverage"]),
            "validation_mean_width": float(val_result["mean_ci_width"]),
            "calibration_met_target": bool(
                cal_result["coverage"] >= target
            ),
            "validation_met_target": bool(
                val_result["coverage"] >= target
            ),
        })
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
            "reference_auc": reference_auc,
            "target_coverage": target,
            "selected_sigma": selected_sigma,
            "selection_met_target": selection_met_target,
            "sigma_search": sigma_search,
            "calibration": {
                "replicates": int(cal_reps),
                "n_train": int(cal_cfg["n_train"]),
                "n_test": int(cal_cfg["n_test"]),
                "bootstrap_resamples": int(boot_resamples),
                "reference_rows": int(ref_rows),
                "seed": cal_seed,
            },
            "validation": {
                "replicates": int(val_reps),
                "n_train": int(val_cfg["n_train"]),
                "n_test": int(val_cfg["n_test"]),
                "bootstrap_resamples": int(boot_resamples),
                "reference_rows": int(ref_rows),
                "seed": val_seed,
            },
            "harness": {
                "benchmark": frozen["benchmark"]["name"],
                "interval_methods": list(METHODS),
                "selection_rule": frozen["selection_rule"],
                "smoothed_bootstrap": frozen["smoothed_bootstrap"]["definition"],
                "metric": frozen["metric"],
                "confidence": CONFIDENCE,
            },
        },
        "uncertainties": {
            "method": (
                "coverage of percentile, BCa, and sigma-calibrated smoothed bootstrap intervals "
                "across independent synthetic Gaussian replicate draws"
            ),
            "note": (
                "smoothed bootstrap is a heuristic boundary-aware interval; validation is on "
                "the synthetic Gaussian benchmark only, not on contextual/embedding channels"
            ),
        },
        "deviations": deviations,
        "artifacts": list(artifacts)
        if artifacts is not None
        else [
            "bench/privacy_calibration_pilot.py",
            "bench/splits/u8_privacy_calibration_threat_model_v6.json",
            "bench/results/wave5_u8_privacy_calibration_audit_v6.json",
            "bench/PRIVACY_FRONTIER_PILOT_V6.md",
        ],
        "limits": (
            "Development-only U8 interval-calibration audit on the synthetic 5-D Gaussian "
            "attribute-inference benchmark: percentile, BCa, and sigma-calibrated smoothed "
            "bootstrap with independent calibration/validation replicate seeds; heuristic "
            "smoothing not a formal coverage guarantee; no real embedding/contextual channel "
            "validation, no privacy/security proof, hidden split, confirmatory claim, "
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
    parser.add_argument("--doc", default="bench/PRIVACY_FRONTIER_PILOT_V5.md")
    parser.add_argument("--calibration-replicates", type=int, default=None)
    parser.add_argument("--validation-replicates", type=int, default=None)
    parser.add_argument("--bootstrap-resamples", type=int, default=None)
    parser.add_argument("--reference-rows", type=int, default=None)
    parser.add_argument("--sigma-grid", type=float, nargs="+", default=None)
    parser.add_argument("--target-coverage", type=float, default=None)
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
        calibration_replicates=args.calibration_replicates,
        validation_replicates=args.validation_replicates,
        bootstrap_resamples=args.bootstrap_resamples,
        reference_rows=args.reference_rows,
        sigma_grid=args.sigma_grid,
        target_coverage=args.target_coverage,
        threat_model_path=tm_path,
        artifacts=[
            "bench/privacy_calibration_pilot.py",
            tm_rel,
            args.out_result.as_posix(),
            "bench/PRIVACY_FRONTIER_PILOT_V6.md",
        ],
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "selected_sigma": report["metrics"]["selected_sigma"],
        "selection_met_target": report["metrics"]["selection_met_target"],
        "summary": [
            {
                "method": row["method"],
                "sigma": row["sigma"],
                "cal_cov": round(row["calibration_coverage"], 4),
                "val_cov": round(row["validation_coverage"], 4),
                "val_width": round(row["validation_mean_width"], 4),
            }
            for row in report["metrics"]["rows"]
        ],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
