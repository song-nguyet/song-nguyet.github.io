#!/usr/bin/env python3
"""U1 scaling-law pilot extracted from committed causal relay reports (C16/C17/C23).

Pilot rows come from in-template/v2 summary arms; held-out rows come from OOT summary arms.
`rho` is the validation centered cosine of the fitted map and `observed_delta_sym` is the reported
`delta_sym_mean`. Development-only proxy: cosine is not mutual information and OOT is not a hidden
split; no confirmatory claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import scaling_law as sl
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import scaling_law as sl  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

DEFAULT_MODEL_MANIFEST = [
    {
        "id": "Qwen/Qwen2.5-0.5B",
        "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "hidden_dim": 896,
        "layers": 24,
    },
    {
        "id": "HuggingFaceTB/SmolLM2-135M",
        "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        "hidden_dim": 576,
        "layers": 30,
    },
]

PILOT_SPECS: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("causal_relay_14_report.json", "arm_summary_5seed", "L30_orth", "w_ctx_rev_meta", "", "orth_val_cos_centered"),
    ("causal_relay_14_report.json", "arm_summary_5seed", "L30_ridge", "w_ctx_rev_meta", "", "ridge_val_cos_centered"),
    ("causal_relay_15_report.json", "arm_summary_5seed", "S18_orth", "w_ctx_rev_mid_meta", "S18_to_Q24", "orth_val_cos_centered"),
    ("causal_relay_15_report.json", "arm_summary_5seed", "S18_ridge", "w_ctx_rev_mid_meta", "S18_to_Q24", "ridge_val_cos_centered"),
    ("causal_relay_15_report.json", "arm_summary_5seed", "S24_orth", "w_ctx_rev_mid_meta", "S24_to_Q24", "orth_val_cos_centered"),
    ("causal_relay_15_report.json", "arm_summary_5seed", "S24_ridge", "w_ctx_rev_mid_meta", "S24_to_Q24", "ridge_val_cos_centered"),
    ("causal_relay_16_report.json", "arm_summary_5seed", "Q12_orth", "w_ctx_qs_mid_meta", "Q12_to_S24", "orth_val_cos_centered"),
    ("causal_relay_16_report.json", "arm_summary_5seed", "Q18_orth", "w_ctx_qs_mid_meta", "Q18_to_S24", "orth_val_cos_centered"),
    ("causal_relay_16_report.json", "arm_summary_5seed", "Q12_ridge", "w_ctx_qs_mid_meta", "Q12_to_S24", "ridge_val_cos_centered"),
    ("causal_relay_16_report.json", "arm_summary_5seed", "Q18_ridge", "w_ctx_qs_mid_meta", "Q18_to_S24", "ridge_val_cos_centered"),
    ("causal_relay_22_report.json", "v2_summary_5seed", "S18_orth_Q16", "map_S18_to_Q16_meta", "", "orth_val_cos_centered"),
    ("causal_relay_23_report.json", "v2_summary_5seed", "Q12_ridge_S12", "maps_meta", "Q12_to_S12", "ridge_val_cos_centered"),
    ("causal_relay_23_report.json", "v2_summary_5seed", "Q12_ridge_S18", "maps_meta", "Q12_to_S18", "ridge_val_cos_centered"),
    ("causal_relay_24_report.json", "v2_summary_5seed", "S18_orth_Q14", "maps_meta", "S18_to_Q14", "orth_val_cos_centered"),
    ("causal_relay_24_report.json", "v2_summary_5seed", "S18_orth_Q18", "maps_meta", "S18_to_Q18", "orth_val_cos_centered"),
    ("causal_relay_26_report.json", "v2_summary_5seed", "S18_orth_QI14", "maps_meta", "S18_to_QI14", "orth_val_cos_centered"),
    ("causal_relay_26_report.json", "v2_summary_5seed", "S18_orth_QI16", "maps_meta", "S18_to_QI16", "orth_val_cos_centered"),
    ("causal_relay_26_report.json", "v2_summary_5seed", "S18_orth_QI18", "maps_meta", "S18_to_QI18", "orth_val_cos_centered"),
)
HELDOUT_SPECS: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("causal_relay_17_report.json", "oot_summary_5seed", "Q12_orth", "w_ctx_qs_mid_meta", "Q12_to_S24", "orth_val_cos_centered"),
    ("causal_relay_17_report.json", "oot_summary_5seed", "Q18_orth", "w_ctx_qs_mid_meta", "Q18_to_S24", "orth_val_cos_centered"),
    ("causal_relay_17_report.json", "oot_summary_5seed", "Q12_ridge", "w_ctx_qs_mid_meta", "Q12_to_S24", "ridge_val_cos_centered"),
    ("causal_relay_22_report.json", "oot_summary_5seed", "S18_orth_Q16", "map_S18_to_Q16_meta", "", "orth_val_cos_centered"),
    ("causal_relay_23_report.json", "oot_summary_5seed", "Q12_ridge_S12", "maps_meta", "Q12_to_S12", "ridge_val_cos_centered"),
    ("causal_relay_23_report.json", "oot_summary_5seed", "Q12_ridge_S18", "maps_meta", "Q12_to_S18", "ridge_val_cos_centered"),
    ("causal_relay_24_report.json", "oot_summary_5seed", "S18_orth_Q14", "maps_meta", "S18_to_Q14", "orth_val_cos_centered"),
    ("causal_relay_24_report.json", "oot_summary_5seed", "S18_orth_Q18", "maps_meta", "S18_to_Q18", "orth_val_cos_centered"),
    ("causal_relay_26_report.json", "oot_summary_5seed", "S18_orth_QI14", "maps_meta", "S18_to_QI14", "orth_val_cos_centered"),
    ("causal_relay_26_report.json", "oot_summary_5seed", "S18_orth_QI16", "maps_meta", "S18_to_QI16", "orth_val_cos_centered"),
    ("causal_relay_26_report.json", "oot_summary_5seed", "S18_orth_QI18", "maps_meta", "S18_to_QI18", "orth_val_cos_centered"),
)


def _mean_value(value: Any, where: str) -> float:
    if isinstance(value, Mapping) and "mean" in value:
        raw = value["mean"]
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        raw = value
    else:
        raise ValueError(f"{where} has unsupported delta_sym_mean shape")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{where} mean is not numeric")
    return float(raw)


def _meta_block(report: Mapping[str, Any], meta_name: str, layer_key: str, field: str) -> float:
    design = report.get("design")
    if not isinstance(design, Mapping):
        raise ValueError("report missing design block")
    container = design.get(meta_name)
    if not isinstance(container, Mapping):
        raise ValueError(f"report missing meta container {meta_name!r}")
    if meta_name in ("w_ctx_qs_mid_meta", "w_ctx_rev_mid_meta"):
        layers = container.get("layers")
        if not isinstance(layers, Mapping):
            raise ValueError(f"report missing layers in {meta_name!r}")
        layer = layers.get(layer_key)
    else:
        layer = container if not layer_key else container.get(layer_key)
    if not isinstance(layer, Mapping) or field not in layer:
        raise ValueError(f"report missing {meta_name}.{layer_key}.{field}")
    value = layer[field]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{meta_name}.{layer_key}.{field} is not numeric")
    return float(value)


def _extract_specs(bench_dir: Path, specs: Sequence[Tuple[str, str, str, str, str, str]]) -> List[Dict[str, Any]]:
    reports: Dict[str, Mapping[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    for report_name, summary_key, arm_key, meta_name, layer_key, meta_field in specs:
        if report_name not in reports:
            path = bench_dir / report_name
            if not path.is_file():
                raise ValueError(f"missing report file: {path}")
            try:
                reports[report_name] = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"invalid report JSON {path}: {exc}") from exc
        report = reports[report_name]
        summaries = report.get(summary_key)
        if not isinstance(summaries, Mapping) or arm_key not in summaries:
            raise ValueError(f"{report_name} missing {summary_key}.{arm_key}")
        arm = summaries[arm_key]
        if not isinstance(arm, Mapping) or "delta_sym_mean" not in arm:
            raise ValueError(f"{report_name} arm {arm_key} missing delta_sym_mean")
        rho = _meta_block(report, meta_name, layer_key, meta_field)
        if not (0.0 < rho < 1.0):
            raise ValueError(f"{report_name} {arm_key} rho={rho} outside (0,1)")
        outcome = _mean_value(arm["delta_sym_mean"], f"{report_name}:{summary_key}.{arm_key}")
        rows.append({
            "pair_id": f"{Path(report_name).stem}:{summary_key}.{arm_key}",
            "rho": rho,
            "observed_delta_sym": outcome,
        })
    return rows


def extract_rows(bench_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    bench_path = Path(bench_dir)
    if not bench_path.is_dir():
        raise ValueError(f"bench_dir not found: {bench_path}")
    pilot_rows = _extract_specs(bench_path, PILOT_SPECS)
    heldout_rows = _extract_specs(bench_path, HELDOUT_SPECS)
    return pilot_rows, heldout_rows


def run_pilot(
    bench_dir: Path,
    *,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = (7, 11, 13),
    split_id: str = "u1-scaling-reports-proxy-v1",
) -> Dict[str, Any]:
    pilot_rows, heldout_rows = extract_rows(bench_dir)
    manifest = DEFAULT_MODEL_MANIFEST if model_manifest is None else model_manifest
    report = sl.evaluate_scaling_law(
        pilot_rows,
        heldout_rows,
        split_id=split_id,
        source_commit=source_commit,
        model_manifest=manifest,
        seeds=seeds,
    )
    report["metrics"]["proxy"] = {
        "rho": "validation centered map cosine from committed relay report metadata",
        "observed_delta_sym": "delta_sym_mean from committed report summary arms",
        "pilot_sources": [
            "causal_relay_14_report.json",
            "causal_relay_15_report.json",
            "causal_relay_16_report.json",
            "causal_relay_22_report.json:v2",
            "causal_relay_23_report.json:v2",
            "causal_relay_24_report.json:v2",
            "causal_relay_26_report.json:v2",
        ],
        "heldout_sources": [
            "causal_relay_17_report.json:oot",
            "causal_relay_22_report.json:oot",
            "causal_relay_23_report.json:oot",
            "causal_relay_24_report.json:oot",
            "causal_relay_26_report.json:oot",
        ],
        "note": "C22/C23/C24/C26 map cosine is shared between their v2 pilot and OOT heldout rows; not a sequestered split",
    }
    report["limits"] = (
        "Development-only scaling-law pilot extracted from committed relay reports: rho is validation "
        "map cosine (not MI), outcome is reported delta_sym_mean (internal self-reported), C22/C23/C24/C26 "
        "cosine is shared across v2/OOT rows, OOT is not a hidden split; no confirmatory claim."
    )
    report["artifacts"] = [
        "bench/scaling_law_reports_pilot.py",
        "bench/results/wave5_u1_scaling_reports_proxy_v1.json",
        "bench/SCALING_LAW_REPORTS_PILOT.md",
    ]
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 13])
    args = parser.parse_args(argv)
    report = run_pilot(
        args.reports_dir,
        source_commit=args.source_commit,
        seeds=args.seeds,
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "fitted_scalar": report["metrics"]["fitted_scalar"],
        "mi_mae": report["metrics"]["heldout"]["mi_scalar"]["mae"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
