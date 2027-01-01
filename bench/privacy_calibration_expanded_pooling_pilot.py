#!/usr/bin/env python3
"""U8 v19 expanded calibration-seed pooling pilot (development-only).

Compares pooled-two-seed vs pooled-six-seed minimum-halfwidth floor selection across seven
non-Gaussian synthetic channels plus the real SmolLM2-135M mean-token-embedding channel, with
six independent calibration seeds (20270101, 20270103, 20270111-20270114) and four fresh
validation seeds (20270115-20270118). Tests whether increasing calibration pooling from 2 to 6
seeds fixes the v17/v18 df5 (5-D) residual under-coverage without over-correcting the real
embedding channel.

Development-only; frozen threat model in
`bench/splits/u8_privacy_calibration_expanded_pooling_threat_model_v19.json`; heuristic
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
    from . import privacy_calibration_pooled_selection_pilot as pcps
    from . import privacy_embedding_calibration_pilot as pecp
    from . import privacy_embedding_interval_calibration_pilot as peicp
    from . import privacy_frontier as pf
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import privacy_adaptive_pilot as pap  # type: ignore
    import privacy_calibration_nongaussian_pilot as pcnp  # type: ignore
    import privacy_calibration_pooled_selection_pilot as pcps  # type: ignore
    import privacy_embedding_calibration_pilot as pecp  # type: ignore
    import privacy_embedding_interval_calibration_pilot as peicp  # type: ignore
    import privacy_frontier as pf  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u8-privacy-calibration-expanded-pooling-v19"
THREAT_MODEL_PATH = (
    BENCH_DIR
    / "splits"
    / "u8_privacy_calibration_expanded_pooling_threat_model_v19.json"
)
RULE_SOURCES = ("calibration_seed_0", "pooled_first_two", "pooled_all")
PROTOCOL_KEYS = (
    "reference_rows", "replicates", "n_train", "n_test", "bootstrap_resamples",
)


def load_threat_model(path: Path | str | None = None) -> Dict[str, Any]:
    tm_path = Path(path) if path is not None else THREAT_MODEL_PATH
    if not tm_path.is_file():
        raise FileNotFoundError(f"Missing frozen threat model: {tm_path}")
    model = json.loads(tm_path.read_text(encoding="utf-8"))
    if not isinstance(model, dict) or model.get("split_id") != SPLIT_ID:
        raise ValueError("frozen expanded-pooling threat model wrong split_id")
    return model


def threat_model_sha256(path: Path | str | None = None) -> str:
    return pf.canonical_json_sha256(load_threat_model(path))


def _validate_protocol(protocol: Any, channel_id: str) -> Dict[str, int]:
    if not isinstance(protocol, Mapping):
        raise ValueError(f"{channel_id}: protocol must be a mapping")
    out: Dict[str, int] = {}
    for key in PROTOCOL_KEYS:
        value = protocol.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{channel_id}: protocol {key} must be an int")
        if key in ("reference_rows", "n_train", "n_test"):
            if value < 8 or value % 2 != 0:
                raise ValueError(f"{channel_id}: protocol {key} must be an even int >= 8")
        elif value < 1:
            raise ValueError(f"{channel_id}: protocol {key} must be positive")
        out[key] = int(value)
    return out


def _validate_inputs(
    *,
    source_commit: Any,
    model_manifest: Any,
    embedder: Any,
    channels: Any,
    calibration_seeds: Any,
    validation_seeds: Any,
    floor_grid: Any,
    target_coverage: Any,
    selection_rules: Any,
) -> Tuple[
    List[Mapping[str, Any]], List[Mapping[str, Any]], List[int], List[int], List[float], float
]:
    if not isinstance(source_commit, str) or not HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if model_manifest is not None and (
        not model_manifest or not isinstance(model_manifest, (dict, list))
    ):
        raise ValueError("model_manifest must be a non-empty object or list")
    if embedder is not None and not callable(getattr(embedder, "encode_texts", None)):
        raise ValueError("embedder must provide encode_texts")
    if not isinstance(channels, (list, tuple)) or not channels:
        raise ValueError("channels must be non-empty")
    chan_list: List[Mapping[str, Any]] = []
    ids = set()
    for ch in channels:
        if not isinstance(ch, Mapping):
            raise ValueError("channel entries must be mappings")
        cid = ch.get("id")
        if not isinstance(cid, str) or not cid or cid in ids:
            raise ValueError("channel id must be a unique non-empty string")
        ids.add(cid)
        ctype = ch.get("type")
        if ctype == "synthetic":
            pcnp.make_distribution_data(
                8, 1,
                family=str(ch.get("family", "")),
                df=ch.get("df"),
                feature_dim=ch.get("feature_dim"),
                coupling=ch.get("coupling"),
            )
        elif ctype != "embedding":
            raise ValueError("channel type must be synthetic or embedding")
        _validate_protocol(ch.get("protocol"), cid)
        chan_list.append(ch)

    def _seed_list(value: Any, name: str, minimum: int) -> List[int]:
        if not isinstance(value, (list, tuple)) or len(value) < minimum:
            raise ValueError(f"{name} must be a list of at least {minimum} ints")
        out: List[int] = []
        for seed in value:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError(f"{name} must contain ints")
            out.append(int(seed))
        if len(set(out)) != len(out):
            raise ValueError(f"{name} must be unique")
        return out

    cal_seeds = _seed_list(calibration_seeds, "calibration_seeds", 2)
    val_seeds = _seed_list(validation_seeds, "validation_seeds", 1)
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
        if rule.get("source") not in RULE_SOURCES:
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
    return chan_list, rules, cal_seeds, val_seeds, floors, float(target_coverage)


def _resolve_protocol(
    ch: Mapping[str, Any], overrides: Mapping[str, Optional[int]]
) -> Dict[str, int]:
    base = _validate_protocol(ch.get("protocol"), str(ch["id"]))
    resolved: Dict[str, int] = {}
    for key in PROTOCOL_KEYS:
        value = overrides.get(key)
        if value is None:
            resolved[key] = base[key]
        else:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key} must be an int")
            resolved[key] = int(value)
    return _validate_protocol(resolved, str(ch["id"]))


def _select_floor(
    floor_search: Sequence[Mapping[str, Any]],
    cov_key: str,
    width_key: str,
    target: float,
    tolerance: float,
) -> Tuple[float, bool]:
    threshold = max(0.0, float(target) - float(tolerance))
    candidates = [rec for rec in floor_search if rec[cov_key] >= threshold - 1e-12]
    if candidates:
        rec = min(candidates, key=lambda r: float(r["floor"]))
        return float(rec["floor"]), True
    rec = max(
        floor_search,
        key=lambda r: (r[cov_key], -float(r[width_key])),
    )
    return float(rec["floor"]), False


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
    calibration_seeds: Optional[Sequence[int]] = None,
    validation_seeds: Optional[Sequence[int]] = None,
    floor_grid: Optional[Sequence[float]] = None,
    target_coverage: Optional[float] = None,
    channels: Optional[Sequence[Mapping[str, Any]]] = None,
    selection_rules: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    tm_path = Path(threat_model_path) if threat_model_path is not None else THREAT_MODEL_PATH
    frozen = load_threat_model(tm_path)
    ref_cfg = frozen["reference"]
    rep_cfg = frozen["replicates"]
    r_grid_in = tuple(float(x) for x in frozen["floor_grid"]) if floor_grid is None else floor_grid
    r_target = float(frozen["target_coverage"]) if target_coverage is None else target_coverage
    r_channels_in = tuple(frozen["channels"]) if channels is None else channels
    r_rules_in = tuple(frozen["selection_rules"]) if selection_rules is None else selection_rules
    r_cal_in = tuple(rep_cfg["calibration_seeds"]) if calibration_seeds is None else calibration_seeds
    r_val_in = tuple(rep_cfg["validation_seeds"]) if validation_seeds is None else validation_seeds
    chan_list, rules, cal_seeds, val_seeds, floors, target = _validate_inputs(
        source_commit=source_commit,
        model_manifest=model_manifest,
        embedder=embedder,
        channels=r_channels_in,
        calibration_seeds=r_cal_in,
        validation_seeds=r_val_in,
        floor_grid=r_grid_in,
        target_coverage=r_target,
        selection_rules=r_rules_in,
    )
    overrides = {
        "reference_rows": reference_rows, "replicates": replicates,
        "n_train": n_train, "n_test": n_test, "bootstrap_resamples": bootstrap_resamples,
    }
    frozen_protocols = {
        str(ch["id"]): _validate_protocol(ch.get("protocol"), str(ch["id"]))
        for ch in frozen["channels"]
    }
    resolved_protocols = {
        str(ch["id"]): _resolve_protocol(ch, overrides) for ch in chan_list
    }
    if model_manifest is None:
        manifest: Any = [
            {
                "id": "expanded-pooling-channels",
                "revision": "v19-dev",
                "note": (
                    "non-Gaussian synthetic channels and SmolLM2 mean-token embeddings; "
                    "expanded calibration-seed pooling comparison primitive only"
                ),
            }
        ]
    else:
        manifest = copy.deepcopy(model_manifest)
    ref_seed = int(ref_cfg["seed"])
    deviations: List[str] = []
    if floors != sorted(float(x) for x in frozen["floor_grid"]):
        deviations.append("floor_grid differs from frozen threat model")
    if abs(target - float(frozen["target_coverage"])) > 1e-12:
        deviations.append("target_coverage differs from frozen threat model")
    if [c["id"] for c in chan_list] != [c["id"] for c in frozen["channels"]]:
        deviations.append("channels differ from frozen threat model")
    else:
        for cid, proto in resolved_protocols.items():
            if proto != frozen_protocols.get(cid):
                deviations.append(f"{cid}: protocol differs from frozen threat model")
    if [r["id"] for r in rules] != [r["id"] for r in frozen["selection_rules"]]:
        deviations.append("selection_rules differ from frozen threat model")
    if cal_seeds != [int(s) for s in frozen["replicates"]["calibration_seeds"]]:
        deviations.append("calibration_seeds differ from frozen threat model")
    if val_seeds != [int(s) for s in frozen["replicates"]["validation_seeds"]]:
        deviations.append("validation_seeds differ from frozen threat model")

    rows: List[Dict[str, Any]] = []
    channels_info: Dict[str, Any] = {}
    for ch in chan_list:
        cid = str(ch["id"])
        proto = resolved_protocols[cid]
        r_rows = proto["reference_rows"]
        r_reps = proto["replicates"]
        r_train = proto["n_train"]
        r_test = proto["n_test"]
        r_boot = proto["bootstrap_resamples"]
        ctype = str(ch["type"])
        if ctype == "synthetic":
            fam = str(ch["family"])
            df_v = int(ch.get("df", 1)) if fam == "student_t" else 1
            dim = int(ch["feature_dim"])
            cpl = float(ch["coupling"])
            rx, _ry, rs = pcnp.make_distribution_data(
                r_rows, ref_seed * 1009 + 701, family=fam, df=df_v, feature_dim=dim, coupling=cpl
            )
            tx, _ry2, ts = pcnp.make_distribution_data(
                r_rows, ref_seed * 1009 + 702, family=fam, df=df_v, feature_dim=dim, coupling=cpl
            )
            ref_auc = float(pap._auc_from_scores(ts, pap.gaussian_nb_scores(rx, rs, tx)))
            datasets = [
                pcnp._precompute(
                    family=fam, df=df_v, feature_dim=dim, coupling=cpl,
                    base_seed=seed, replicates=r_reps, n_train=r_train, n_test=r_test,
                    bootstrap_resamples=r_boot,
                )
                for seed in cal_seeds + val_seeds
            ]
            ch_meta: Dict[str, Any] = {
                "type": "synthetic", "family": fam, "df": df_v,
                "feature_dim": dim, "coupling": cpl,
            }
        else:
            ch_embedder = pecp.CachedTokenEmbedder() if embedder is None else embedder
            ref_split = pecp._make_split(ch_embedder, r_rows, r_rows, ref_seed)
            ref_auc = float(
                pap._auc_from_scores(
                    ref_split["s_te"],
                    pap.gaussian_nb_scores(ref_split["x_tr"], ref_split["s_tr"], ref_split["x_te"]),
                )
            )
            datasets = [
                peicp._precompute_replicates(
                    ch_embedder, base_seed=seed, replicates=r_reps, n_train=r_train,
                    n_test=r_test, bootstrap_resamples=r_boot,
                )
                for seed in cal_seeds + val_seeds
            ]
            ch_meta = {
                "type": "embedding", "model_id": ch.get("model_id"),
                "revision": ch.get("revision"), "hidden_size": ch.get("hidden_size"),
            }
        per_floor_seed = [pcps._intervals_by_floor(data, floors, ref_auc) for data in datasets]
        n_cal = len(cal_seeds)
        cal_floors = per_floor_seed[:n_cal]
        val_floors = per_floor_seed[n_cal:]
        floor_search: List[Dict[str, Any]] = []
        for floor in floors:
            covs = [float(cf[floor]["coverage"]) for cf in cal_floors]
            widths = [float(cf[floor]["mean_width"]) for cf in cal_floors]
            floor_search.append({
                "floor": float(floor),
                "calibration_coverages": covs,
                "calibration_widths": widths,
                "calibration_coverage_0": covs[0],
                "calibration_mean_width_0": widths[0],
                "pooled_first_two_coverage": float(np.mean(covs[:2])),
                "pooled_first_two_mean_width": float(np.mean(widths[:2])),
                "pooled_all_coverage": float(np.mean(covs)),
                "pooled_all_mean_width": float(np.mean(widths)),
            })
        channel_rules: Dict[str, Any] = {}
        for rule in rules:
            rid = str(rule["id"])
            tol = float(rule["tolerance"])
            source = str(rule["source"])
            if source == "calibration_seed_0":
                cov_key, width_key = "calibration_coverage_0", "calibration_mean_width_0"
            elif source == "pooled_first_two":
                cov_key, width_key = "pooled_first_two_coverage", "pooled_first_two_mean_width"
            else:
                cov_key, width_key = "pooled_all_coverage", "pooled_all_mean_width"
            selected_floor, met = _select_floor(floor_search, cov_key, width_key, target, tol)
            rec = next(r for r in floor_search if abs(float(r["floor"]) - selected_floor) < 1e-12)
            val_coverages = [float(vf[selected_floor]["coverage"]) for vf in val_floors]
            val_widths = [float(vf[selected_floor]["mean_width"]) for vf in val_floors]
            mean_cov = float(np.mean(val_coverages))
            seeds_met = int(sum(1 for c in val_coverages if c >= target))
            rows.append({
                "channel": cid,
                "channel_type": ctype,
                "rule": rid,
                "tolerance": tol,
                "source": source,
                "selected_floor": selected_floor,
                "calibration_coverage": float(rec[cov_key]),
                "calibration_mean_width": float(rec[width_key]),
                "calibration_seed_count": int(
                    1 if source == "calibration_seed_0"
                    else (2 if source == "pooled_first_two" else n_cal)
                ),
                "validation_seeds": list(val_seeds),
                "validation_coverages": val_coverages,
                "validation_widths": val_widths,
                "validation_mean_coverage": mean_cov,
                "validation_min_coverage": float(np.min(val_coverages)),
                "validation_max_coverage": float(np.max(val_coverages)),
                "validation_mean_width": float(np.mean(val_widths)),
                "validation_seeds_met": seeds_met,
                "validation_seeds_total": len(val_seeds),
                "selection_met_threshold": bool(met),
                "validation_mean_met_target": bool(mean_cov >= target),
                "validation_all_seeds_met_target": bool(seeds_met == len(val_seeds)),
            })
            channel_rules[rid] = {
                "source": source, "tolerance": tol, "selected_floor": selected_floor,
                "calibration_coverage": float(rec[cov_key]),
                "validation_mean_coverage": mean_cov,
                "validation_min_coverage": float(np.min(val_coverages)),
                "validation_max_coverage": float(np.max(val_coverages)),
                "validation_mean_width": float(np.mean(val_widths)),
                "validation_seeds_met": seeds_met,
            }
        ch_meta["reference_auc"] = ref_auc
        ch_meta["protocol"] = dict(proto)
        ch_meta["rules"] = channel_rules
        ch_meta["floor_search"] = floor_search
        channels_info[cid] = ch_meta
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
        "seeds": cal_seeds + val_seeds,
        "metrics": {
            "row_count": len(rows),
            "rows": rows,
            "channels": channels_info,
            "target_coverage": target,
            "validation_seeds": list(val_seeds),
            "calibration_seeds": list(cal_seeds),
            "selection_rules": [
                {"id": str(r["id"]), "source": str(r["source"]), "tolerance": float(r["tolerance"])}
                for r in rules
            ],
            "calibration": {"seeds": cal_seeds, "protocols": resolved_protocols},
            "validation": {"seeds": list(val_seeds), "protocols": resolved_protocols},
            "harness": {
                "min_halfwidth_definition": frozen["min_halfwidth_definition"],
                "metric": ref_cfg["metric"],
                "confidence": float(rep_cfg["confidence"]),
            },
        },
        "uncertainties": {
            "method": (
                "per-channel comparison of tolerant single-seed, strict single-seed, pooled "
                "first-two-seed, and pooled all-six-seed floor selection on four fresh validation "
                "seeds across non-Gaussian synthetic and mean-token-embedding channels"
            ),
            "note": (
                "expanded calibration pooling heuristic; no formal coverage guarantee; fresh "
                "validation seeds disjoint from v18"
            ),
        },
        "deviations": deviations,
        "artifacts": list(artifacts)
        if artifacts is not None
        else [
            "bench/privacy_calibration_expanded_pooling_pilot.py",
            "bench/splits/u8_privacy_calibration_expanded_pooling_threat_model_v19.json",
            "bench/results/wave5_u8_privacy_calibration_expanded_pooling_v19.json",
            "bench/PRIVACY_FRONTIER_PILOT_V19.md",
        ],
        "limits": (
            "Development-only U8 expanded calibration-pooling audit across seven non-Gaussian "
            "synthetic channels and the real SmolLM2-135M mean-token-embedding channel: "
            "single-seed tolerant/strict, pooled-two-seed strict, and pooled-six-seed strict "
            "minimum-halfwidth floor rules scored on four fresh validation seeds; heuristic "
            "correction not a formal coverage guarantee; no contextual channel at this step, "
            "no privacy/security proof, hidden split, confirmatory claim, CLAIMS.md change, or "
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
    parser.add_argument("--doc", default="bench/PRIVACY_FRONTIER_PILOT_V19.md")
    args = parser.parse_args(argv)
    tm_path = args.threat_model if args.threat_model is not None else THREAT_MODEL_PATH
    try:
        tm_rel = Path(tm_path).resolve().relative_to(BENCH_DIR.parent.resolve()).as_posix()
    except ValueError:
        tm_rel = str(tm_path)
    report = run_pilot(
        source_commit=args.source_commit,
        threat_model_path=tm_path,
        artifacts=[
            "bench/privacy_calibration_expanded_pooling_pilot.py",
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
                "val_mean": round(row["validation_mean_coverage"], 4),
                "val_min": round(row["validation_min_coverage"], 4),
                "seeds_met": row["validation_seeds_met"],
                "width": round(row["validation_mean_width"], 4),
            }
            for row in report["metrics"]["rows"]
        ],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
