#!/usr/bin/env python3
"""U8 v16 pooled two-seed calibration-selection pilot (development-only).

Compares tolerant single-seed (target-0.01), strict single-seed (target), and pooled two-seed
calibration (mean coverage across two independent calibration seeds >= target) for
minimum-halfwidth interval selection across four non-Gaussian synthetic distributions plus the
real mean-token-embedding channel. Validation always uses a separate seed.

Development-only; frozen threat model in
`bench/splits/u8_privacy_calibration_pooled_selection_threat_model_v16.json`; heuristic correction,
not a formal guarantee; no privacy/security proof or confirmatory claim.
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
    from . import privacy_embedding_calibration_pilot as pecp
    from . import privacy_embedding_interval_calibration_pilot as peicp
    from . import privacy_frontier as pf
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import privacy_adaptive_pilot as pap  # type: ignore
    import privacy_calibration_nongaussian_pilot as pcnp  # type: ignore
    import privacy_embedding_calibration_pilot as pecp  # type: ignore
    import privacy_embedding_interval_calibration_pilot as peicp  # type: ignore
    import privacy_frontier as pf  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u8-privacy-calibration-pooled-selection-v16"
THREAT_MODEL_PATH = (
    BENCH_DIR
    / "splits"
    / "u8_privacy_calibration_pooled_selection_threat_model_v16.json"
)
RULE_SOURCES = ("calibration_seed_0", "pooled_two_calibration_seeds")


def load_threat_model(path: Path | str | None = None) -> Dict[str, Any]:
    tm_path = Path(path) if path is not None else THREAT_MODEL_PATH
    if not tm_path.is_file():
        raise FileNotFoundError(f"Missing frozen threat model: {tm_path}")
    model = json.loads(tm_path.read_text(encoding="utf-8"))
    if not isinstance(model, dict) or model.get("split_id") != SPLIT_ID:
        raise ValueError("frozen pooled-selection threat model wrong split_id")
    return model


def threat_model_sha256(path: Path | str | None = None) -> str:
    return pf.canonical_json_sha256(load_threat_model(path))


def _intervals_by_floor(
    data: Mapping[str, Any],
    floors: Sequence[float],
    reference_auc: float,
) -> Dict[float, Dict[str, Any]]:
    pct = peicp._intervals_for_method(data, "percentile", confidence=0.95)
    out: Dict[float, Dict[str, Any]] = {}
    for floor in floors:
        intervals = [
            peicp.expand_interval(float(pt), float(lo), float(hi), float(floor))
            for pt, (lo, hi) in zip(data["points"], pct)
        ]
        out[float(floor)] = peicp._coverage_of(intervals, reference_auc)
    return out


def _select_from_floor_search(
    floor_search: Sequence[Mapping[str, Any]],
    coverage_key: str,
    target: float,
    tolerance: float,
) -> Tuple[float, bool]:
    threshold = max(0.0, float(target) - float(tolerance))
    candidates = [
        rec for rec in floor_search if rec[coverage_key] >= threshold
    ]
    if candidates:
        rec = min(candidates, key=lambda r: float(r["floor"]))
        return float(rec["floor"]), True
    rec = max(
        floor_search,
        key=lambda r: (
            r[coverage_key],
            -(r["pooled_mean_width"] or 0.0),
        ),
    )
    return float(rec["floor"]), False


def _validate_inputs(
    *,
    source_commit: Any,
    model_manifest: Any,
    embedder: Any,
    reference_rows: Any,
    replicates: Any,
    n_train: Any,
    n_test: Any,
    bootstrap_resamples: Any,
    floor_grid: Any,
    target_coverage: Any,
    synthetic_distributions: Any,
    selection_rules: Any,
) -> Tuple[List[Mapping[str, Any]], List[Mapping[str, Any]], List[float], float]:
    if not isinstance(source_commit, str) or not HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if model_manifest is not None and (
        not model_manifest or not isinstance(model_manifest, (dict, list))
    ):
        raise ValueError("model_manifest must be a non-empty object or list")
    if embedder is not None and not callable(getattr(embedder, "encode_texts", None)):
        raise ValueError("embedder must provide encode_texts")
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
    if not isinstance(synthetic_distributions, (list, tuple)) or not synthetic_distributions:
        raise ValueError("synthetic_distributions must be non-empty")
    dists: List[Mapping[str, Any]] = []
    ids = set()
    for dist in synthetic_distributions:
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
        dists.append(dist)
    if not isinstance(selection_rules, (list, tuple)) or not selection_rules:
        raise ValueError("selection_rules must be non-empty")
    rules: List[Mapping[str, Any]] = []
    rule_ids = set()
    for rule in selection_rules:
        if not isinstance(rule, Mapping):
            raise ValueError("selection rule entries must be mappings")
        rid = rule.get("id")
        if not isinstance(rid, str) or not rid or rid in rule_ids:
            raise ValueError("selection rule id must be a unique non-empty string")
        rule_ids.add(rid)
        source = rule.get("source")
        if source not in RULE_SOURCES:
            raise ValueError("selection rule source unsupported")
        tol = rule.get("tolerance")
        if (
            isinstance(tol, bool)
            or not isinstance(tol, (int, float))
            or not math.isfinite(float(tol))
            or float(tol) < 0.0
            or float(tol) >= 1.0
        ):
            raise ValueError("selection rule tolerance must be in [0, 1)")
        rules.append(rule)
    return dists, rules, floors, float(target_coverage)


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    embedder: Any = None,
    threat_model_path: Path | str | None = None,
    artifacts: Optional[Sequence[str]] = None,
    reference_rows: Optional[int] = None,
    replicates: Optional[int] = None,
    n_train: Optional[int] = None,
    n_test: Optional[int] = None,
    bootstrap_resamples: Optional[int] = None,
    floor_grid: Optional[Sequence[float]] = None,
    target_coverage: Optional[float] = None,
    synthetic_distributions: Optional[Sequence[Mapping[str, Any]]] = None,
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
        tuple(frozen["synthetic_distributions"])
        if synthetic_distributions is None
        else synthetic_distributions
    )
    r_rules_in = (
        tuple(frozen["selection_rules"])
        if selection_rules is None
        else selection_rules
    )
    dists, rules, floors, target = _validate_inputs(
        source_commit=source_commit,
        model_manifest=model_manifest,
        embedder=embedder,
        reference_rows=r_rows,
        replicates=r_reps,
        n_train=r_train,
        n_test=r_test,
        bootstrap_resamples=r_boot,
        floor_grid=r_grid_in,
        target_coverage=r_target,
        synthetic_distributions=r_dists_in,
        selection_rules=r_rules_in,
    )
    if model_manifest is None:
        manifest: Any = [
            {
                "id": "mixed-calibration-channels",
                "revision": "v16-dev",
                "note": "synthetic non-Gaussian + SmolLM2 mean token embeddings; calibration primitive only",
            }
        ]
    else:
        manifest = copy.deepcopy(model_manifest)
    if embedder is None:
        embedder = pecp.CachedTokenEmbedder()
    cal_seeds = [int(s) for s in rep_cfg["calibration_seeds"]]
    if len(cal_seeds) != 2:
        raise ValueError("frozen pooled selection requires exactly two calibration seeds")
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
    if [d["id"] for d in dists] != [d["id"] for d in frozen["synthetic_distributions"]]:
        deviations.append("synthetic_distributions differ from frozen threat model")
    if [r["id"] for r in rules] != [r["id"] for r in frozen["selection_rules"]]:
        deviations.append("selection_rules differ from frozen threat model")

    channel_specs: List[Dict[str, Any]] = []
    for dist in dists:
        channel_specs.append({
            "id": str(dist["id"]),
            "type": "synthetic",
            "family": str(dist["family"]),
            "df": int(dist.get("df", 1)) if dist["family"] == "student_t" else 1,
            "feature_dim": int(dist["feature_dim"]),
            "coupling": float(dist["coupling"]),
        })
    emb_cfg = frozen["embedding_channel"]
    channel_specs.append({
        "id": str(emb_cfg["id"]),
        "type": "embedding",
    })

    rows: List[Dict[str, Any]] = []
    channels_info: Dict[str, Any] = {}
    for spec in channel_specs:
        cid = str(spec["id"])
        if spec["type"] == "synthetic":
            fam = str(spec["family"])
            df_v = int(spec["df"])
            dim = int(spec["feature_dim"])
            cpl = float(spec["coupling"])
            rx, _ry, rs = pcnp.make_distribution_data(
                r_rows,
                ref_seed * 1009 + 701,
                family=fam,
                df=df_v,
                feature_dim=dim,
                coupling=cpl,
            )
            tx, _ry2, ts = pcnp.make_distribution_data(
                r_rows,
                ref_seed * 1009 + 702,
                family=fam,
                df=df_v,
                feature_dim=dim,
                coupling=cpl,
            )
            ref_auc = float(
                pap._auc_from_scores(
                    ts, pap.gaussian_nb_scores(rx, rs, tx)
                )
            )
            datasets = [
                pcnp._precompute(
                    family=fam,
                    df=df_v,
                    feature_dim=dim,
                    coupling=cpl,
                    base_seed=seed,
                    replicates=r_reps,
                    n_train=r_train,
                    n_test=r_test,
                    bootstrap_resamples=r_boot,
                )
                for seed in cal_seeds + [val_seed]
            ]
        elif spec["type"] == "embedding":
            ref_split = pecp._make_split(embedder, r_rows, r_rows, ref_seed)
            ref_auc = float(
                pap._auc_from_scores(
                    ref_split["s_te"],
                    pap.gaussian_nb_scores(
                        ref_split["x_tr"], ref_split["s_tr"], ref_split["x_te"]
                    ),
                )
            )
            datasets = [
                peicp._precompute_replicates(
                    embedder,
                    base_seed=seed,
                    replicates=r_reps,
                    n_train=r_train,
                    n_test=r_test,
                    bootstrap_resamples=r_boot,
                )
                for seed in cal_seeds + [val_seed]
            ]
        else:  # pragma: no cover
            raise ValueError("unknown channel type")

        per_floor_seed = [
            _intervals_by_floor(data, floors, ref_auc) for data in datasets
        ]
        cal0, cal1, val_floor = per_floor_seed
        floor_search: List[Dict[str, Any]] = []
        for floor in floors:
            c0 = cal0[floor]
            c1 = cal1[floor]
            pooled_cov = 0.5 * (c0["coverage"] + c1["coverage"])
            pooled_width = 0.5 * (c0["mean_width"] + c1["mean_width"])
            floor_search.append({
                "floor": float(floor),
                "calibration_coverage_0": float(c0["coverage"]),
                "calibration_coverage_1": float(c1["coverage"]),
                "calibration_mean_width_0": float(c0["mean_width"]),
                "pooled_coverage": float(pooled_cov),
                "pooled_mean_width": float(pooled_width),
            })
        channel_rules: Dict[str, Any] = {}
        for rule in rules:
            rid = str(rule["id"])
            tol = float(rule["tolerance"])
            source = str(rule["source"])
            if source == "calibration_seed_0":
                cov_key = "calibration_coverage_0"
                width_key = "calibration_mean_width_0"
            else:
                cov_key = "pooled_coverage"
                width_key = "pooled_mean_width"
            selected_floor, met = _select_from_floor_search(
                floor_search, cov_key, target, tol
            )
            rec = next(
                r for r in floor_search if abs(float(r["floor"]) - selected_floor) < 1e-12
            )
            val_stats = val_floor[selected_floor]
            rows.append({
                "channel": cid,
                "channel_type": spec["type"],
                "rule": rid,
                "tolerance": tol,
                "source": source,
                "selected_floor": selected_floor,
                "calibration_coverage": float(rec[cov_key]),
                "calibration_mean_width": float(rec[width_key]),
                "validation_coverage": float(val_stats["coverage"]),
                "validation_mean_width": float(val_stats["mean_width"]),
                "selection_met_threshold": bool(met),
                "validation_met_target": bool(
                    val_stats["coverage"] >= target
                ),
            })
            channel_rules[rid] = {
                "source": source,
                "tolerance": tol,
                "selected_floor": selected_floor,
                "calibration_coverage": float(rec[cov_key]),
                "validation_coverage": float(val_stats["coverage"]),
                "validation_mean_width": float(val_stats["mean_width"]),
            }
        channels_info[cid] = {
            "type": spec["type"],
            "reference_auc": ref_auc,
            "rules": channel_rules,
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
        "seeds": cal_seeds + [val_seed],
        "metrics": {
            "row_count": len(rows),
            "rows": rows,
            "channels": channels_info,
            "target_coverage": target,
            "selection_rules": [
                {
                    "id": str(rule["id"]),
                    "source": str(rule["source"]),
                    "tolerance": float(rule["tolerance"]),
                }
                for rule in rules
            ],
            "calibration": {
                "seeds": cal_seeds,
                "replicates": int(r_reps),
                "n_train": int(r_train),
                "n_test": int(r_test),
                "bootstrap_resamples": int(r_boot),
                "reference_rows": int(r_rows),
            },
            "validation": {
                "seed": val_seed,
                "replicates": int(r_reps),
                "n_train": int(r_train),
                "n_test": int(r_test),
                "bootstrap_resamples": int(r_boot),
                "reference_rows": int(r_rows),
            },
            "harness": {
                "min_halfwidth_definition": frozen["min_halfwidth_definition"],
                "metric": ref_cfg["metric"],
                "confidence": float(rep_cfg["confidence"]),
            },
        },
        "uncertainties": {
            "method": (
                "per-channel comparison of tolerant single-seed, strict single-seed, and "
                "pooled two-seed floor selection with a separate validation seed"
            ),
            "note": (
                "synthetic non-Gaussian + mean-token-embedding channels only; minimum-halfwidth "
                "correction is heuristic"
            ),
        },
        "deviations": deviations,
        "artifacts": list(artifacts)
        if artifacts is not None
        else [
            "bench/privacy_calibration_pooled_selection_pilot.py",
            "bench/splits/u8_privacy_calibration_pooled_selection_threat_model_v16.json",
            "bench/results/wave5_u8_privacy_calibration_pooled_selection_v16.json",
            "bench/PRIVACY_FRONTIER_PILOT_V16.md",
        ],
        "limits": (
            "Development-only U8 pooled-selection calibration audit across four synthetic "
            "non-Gaussian distributions and the real mean-token-embedding channel: tolerant "
            "single-seed, strict single-seed, and pooled two-seed minimum-halfwidth floor rules "
            "with separate validation seed; heuristic correction not a formal coverage "
            "guarantee; no contextual channel at this step, no privacy/security proof, hidden "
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
    parser.add_argument("--doc", default="bench/PRIVACY_FRONTIER_PILOT_V16.md")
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
            "bench/privacy_calibration_pooled_selection_pilot.py",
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
                "channel": row["channel"],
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
