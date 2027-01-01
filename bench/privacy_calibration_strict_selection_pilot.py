#!/usr/bin/env python3
"""U8 v14 strict calibration-selection pilot on non-Gaussian distributions (development-only).

Compares the v13 tolerant floor-selection rule (calibration coverage >= target - 0.01) with a
strict rule (calibration coverage >= target) for minimum-halfwidth interval calibration across
Student-t (df=3/5), Laplace, and uniform feature distributions. Motivated by the v13 heavy-tail
negative transfer (Student-t df=3: calibration 0.94 validated at 0.89).

Development-only; frozen threat model in
`bench/splits/u8_privacy_calibration_strict_selection_threat_model_v14.json`; heuristic
correction, not a formal guarantee; no privacy/security proof or confirmatory claim.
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
    from . import privacy_calibration_nongaussian_pilot as pcnp
    from . import privacy_calibration_robustness_pilot as pcrp
    from . import privacy_embedding_interval_calibration_pilot as peicp
    from . import privacy_frontier as pf
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import privacy_adaptive_pilot as pap  # type: ignore
    import privacy_calibration_nongaussian_pilot as pcnp  # type: ignore
    import privacy_calibration_robustness_pilot as pcrp  # type: ignore
    import privacy_embedding_interval_calibration_pilot as peicp  # type: ignore
    import privacy_frontier as pf  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u8-privacy-calibration-strict-selection-v14"
THREAT_MODEL_PATH = (
    BENCH_DIR
    / "splits"
    / "u8_privacy_calibration_strict_selection_threat_model_v14.json"
)
RULE_IDS: Tuple[str, ...] = ("tolerant_0.01", "strict_0.00")
DEFAULT_REFERENCE_ROWS = 2000
DEFAULT_REPLICATES = 100
DEFAULT_N_TRAIN = 120
DEFAULT_N_TEST = 60
DEFAULT_BOOTSTRAP_RESAMPLES = 100
DEFAULT_TARGET = 0.95
DEFAULT_FLOOR_GRID: Tuple[float, ...] = (
    0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2,
)


def load_threat_model(path: Path | str | None = None) -> Dict[str, Any]:
    tm_path = Path(path) if path is not None else THREAT_MODEL_PATH
    if not tm_path.is_file():
        raise FileNotFoundError(f"Missing frozen threat model: {tm_path}")
    model = json.loads(tm_path.read_text(encoding="utf-8"))
    if not isinstance(model, dict) or model.get("split_id") != SPLIT_ID:
        raise ValueError("frozen strict-selection threat model wrong split_id")
    return model


def threat_model_sha256(path: Path | str | None = None) -> str:
    return pf.canonical_json_sha256(load_threat_model(path))


def _select_floor(
    floor_search: Sequence[Mapping[str, Any]],
    target: float,
    tolerance: float,
) -> Tuple[float, bool]:
    threshold = max(0.0, float(target) - float(tolerance))
    candidates = [
        rec for rec in floor_search if rec["calibration_coverage"] >= threshold
    ]
    if candidates:
        rec = min(candidates, key=lambda r: r["floor"])
        return float(rec["floor"]), True
    rec = max(
        floor_search,
        key=lambda r: (r["calibration_coverage"], -(r["calibration_mean_width"] or 0.0)),
    )
    return float(rec["floor"]), False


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
    distributions: Any,
    selection_rules: Any,
) -> Tuple[List[Mapping[str, Any]], List[Mapping[str, Any]], List[float], float]:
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
    if (
        isinstance(target_coverage, bool)
        or not isinstance(target_coverage, (int, float))
        or not math.isfinite(float(target_coverage))
        or not (0.0 < float(target_coverage) < 1.0)
    ):
        raise ValueError("target_coverage must be in (0, 1)")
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
        pcnp.make_distribution_data(
            8,
            1,
            family=str(dist.get("family", "")),
            df=dist.get("df"),
            feature_dim=dist.get("feature_dim"),
            coupling=dist.get("coupling"),
        )
        dist_list.append(dist)
    if not isinstance(selection_rules, (list, tuple)) or not selection_rules:
        raise ValueError("selection_rules must be non-empty")
    rule_list: List[Mapping[str, Any]] = []
    rule_ids = set()
    for rule in selection_rules:
        if not isinstance(rule, Mapping):
            raise ValueError("selection rule entries must be mappings")
        rid = rule.get("id")
        if not isinstance(rid, str) or not rid or rid in rule_ids:
            raise ValueError("selection rule id must be a unique non-empty string")
        rule_ids.add(rid)
        tol = rule.get("tolerance")
        if (
            isinstance(tol, bool)
            or not isinstance(tol, (int, float))
            or not math.isfinite(float(tol))
            or float(tol) < 0.0
            or float(tol) >= 1.0
        ):
            raise ValueError("selection rule tolerance must be in [0, 1)")
        rule_list.append(rule)
    return dist_list, rule_list, floors, float(target_coverage)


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
    distributions: Optional[Sequence[Mapping[str, Any]]] = None,
    selection_rules: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    tm_path = (
        Path(threat_model_path)
        if threat_model_path is not None
        else THREAT_MODEL_PATH
    )
    frozen = load_threat_model(tm_path)
    ref_cfg = frozen["reference"]
    rep_cfg = frozen["replicates"]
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
        tuple(float(x) for x in frozen["floor_grid"])
        if floor_grid is None
        else floor_grid
    )
    r_target = (
        float(frozen["target_coverage"])
        if target_coverage is None
        else target_coverage
    )
    r_dists_in = (
        tuple(frozen["distributions"]) if distributions is None else distributions
    )
    r_rules_in = (
        tuple(frozen["selection_rules"])
        if selection_rules is None
        else selection_rules
    )
    dist_list, rule_list, floors, target = _validate_inputs(
        source_commit=source_commit,
        model_manifest=model_manifest,
        reference_rows=r_rows,
        replicates=r_reps,
        n_train=r_train,
        n_test=r_test,
        bootstrap_resamples=r_boot,
        floor_grid=r_grid_in,
        target_coverage=r_target,
        distributions=r_dists_in,
        selection_rules=r_rules_in,
    )
    if model_manifest is None:
        manifest: Any = [
            {
                "id": "synthetic-nongaussian-calibration",
                "revision": "v14-dev",
                "note": "synthetic non-Gaussian strict-selection calibration benchmark; no neural model",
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
    if floors != sorted(float(x) for x in frozen["floor_grid"]):
        deviations.append("floor_grid differs from frozen threat model")
    if abs(target - float(frozen["target_coverage"])) > 1e-12:
        deviations.append("target_coverage differs from frozen threat model")
    if [d["id"] for d in dist_list] != [d["id"] for d in frozen["distributions"]]:
        deviations.append("distributions differ from frozen threat model")
    if [r["id"] for r in rule_list] != [r["id"] for r in frozen["selection_rules"]]:
        deviations.append("selection_rules differ from frozen threat model")

    rows: List[Dict[str, Any]] = []
    dist_info: Dict[str, Any] = {}
    for dist in dist_list:
        dist_id = str(dist["id"])
        family = str(dist["family"])
        df_val = int(dist.get("df", 1)) if family == "student_t" else 1
        dim = int(dist["feature_dim"])
        coupling = float(dist["coupling"])
        ref_tr_x, _ry, ref_tr_s = pcnp.make_distribution_data(
            r_rows,
            ref_seed * 1009 + 701,
            family=family,
            df=df_val,
            feature_dim=dim,
            coupling=coupling,
        )
        ref_te_x, _ry2, ref_te_s = pcnp.make_distribution_data(
            r_rows,
            ref_seed * 1009 + 702,
            family=family,
            df=df_val,
            feature_dim=dim,
            coupling=coupling,
        )
        reference_auc = float(
            pap._auc_from_scores(
                ref_te_s,
                pap.gaussian_nb_scores(ref_tr_x, ref_tr_s, ref_te_x),
            )
        )
        cal = pcnp._precompute(
            family=family,
            df=df_val,
            feature_dim=dim,
            coupling=coupling,
            base_seed=cal_seed,
            replicates=r_reps,
            n_train=r_train,
            n_test=r_test,
            bootstrap_resamples=r_boot,
        )
        val = pcnp._precompute(
            family=family,
            df=df_val,
            feature_dim=dim,
            coupling=coupling,
            base_seed=val_seed,
            replicates=r_reps,
            n_train=r_train,
            n_test=r_test,
            bootstrap_resamples=r_boot,
        )
        cal_pct = pcrp._intervals(cal, "percentile")
        val_pct = pcrp._intervals(val, "percentile")
        floor_search: List[Dict[str, Any]] = []
        for floor in floors:
            c_int = [
                peicp.expand_interval(float(pt), float(lo), float(hi), floor)
                for pt, (lo, hi) in zip(cal["points"], cal_pct)
            ]
            stats_c = pcrp._cov(c_int, reference_auc)
            floor_search.append({
                "floor": float(floor),
                "calibration_coverage": stats_c["coverage"],
                "calibration_mean_width": stats_c["mean_width"],
            })
        rule_info: Dict[str, Any] = {}
        for rule in rule_list:
            rid = str(rule["id"])
            tol = float(rule["tolerance"])
            selected_floor, met = _select_floor(floor_search, target, tol)
            cal_floor = [
                peicp.expand_interval(float(pt), float(lo), float(hi), selected_floor)
                for pt, (lo, hi) in zip(cal["points"], cal_pct)
            ]
            val_floor = [
                peicp.expand_interval(float(pt), float(lo), float(hi), selected_floor)
                for pt, (lo, hi) in zip(val["points"], val_pct)
            ]
            cal_stats = pcrp._cov(cal_floor, reference_auc)
            val_stats = pcrp._cov(val_floor, reference_auc)
            rows.append({
                "distribution": dist_id,
                "family": family,
                "feature_dim": dim,
                "coupling": coupling,
                "rule": rid,
                "tolerance": tol,
                "selected_floor": selected_floor,
                "calibration_coverage": float(cal_stats["coverage"]),
                "calibration_mean_width": float(cal_stats["mean_width"]),
                "validation_coverage": float(val_stats["coverage"]),
                "validation_mean_width": float(val_stats["mean_width"]),
                "selection_met_threshold": bool(met),
                "validation_met_target": bool(
                    val_stats["coverage"] >= target
                ),
            })
            rule_info[rid] = {
                "tolerance": tol,
                "selected_floor": selected_floor,
                "selection_met_threshold": bool(met),
                "validation_coverage": float(val_stats["coverage"]),
                "validation_mean_width": float(val_stats["mean_width"]),
            }
        dist_info[dist_id] = {
            "family": family,
            "feature_dim": dim,
            "coupling": coupling,
            "reference_auc": reference_auc,
            "rules": rule_info,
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
            "selection_rules": [
                {"id": str(rule["id"]), "tolerance": float(rule["tolerance"])}
                for rule in rule_list
            ],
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
                "min_halfwidth_definition": frozen["min_halfwidth_definition"],
                "metric": ref_cfg["metric"],
                "confidence": float(rep_cfg["confidence"]),
            },
        },
        "uncertainties": {
            "method": (
                "per-distribution comparison of tolerant (0.01) and strict (0.00) floor "
                "selection on non-Gaussian distributions with independent validation seeds"
            ),
            "note": (
                "synthetic non-Gaussian benchmark only; minimum-halfwidth correction is heuristic"
            ),
        },
        "deviations": deviations,
        "artifacts": list(artifacts)
        if artifacts is not None
        else [
            "bench/privacy_calibration_strict_selection_pilot.py",
            "bench/splits/u8_privacy_calibration_strict_selection_threat_model_v14.json",
            "bench/results/wave5_u8_privacy_calibration_strict_selection_v14.json",
            "bench/PRIVACY_FRONTIER_PILOT_V14.md",
        ],
        "limits": (
            "Development-only U8 strict-selection calibration audit on synthetic non-Gaussian "
            "distributions (Student-t df=3/5, Laplace, uniform): compares calibration coverage "
            "thresholds target-0.01 vs target for minimum-halfwidth percentile intervals; "
            "heuristic correction not a formal coverage guarantee; no real "
            "embedding/contextual channel at this step, no privacy/security proof, hidden "
            "split, confirmatory claim, CLAIMS.md change, or Baseline 2026 change."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--threat-model", type=Path, default=None)
    parser.add_argument("--doc", default="bench/PRIVACY_FRONTIER_PILOT_V14.md")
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
            "bench/privacy_calibration_strict_selection_pilot.py",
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
        "summary": [
            {
                "dist": row["distribution"],
                "rule": row["rule"],
                "floor": row["selected_floor"],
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
