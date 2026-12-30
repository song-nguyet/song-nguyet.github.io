#!/usr/bin/env python3
"""U1 real-proxy scaling pilot from the U2 geometry-probe neutral result.

Maps each cell's `mean_canonical_correlation` to Gaussian MI proxy `I(rho)` and its orthogonal
validation centered R² to `observed_delta_sym`. First lexicographic half of cells is pilot,
second half is held-out (for the 12 neutral cells: qwen→smol vs smol→qwen). Development-only
alignment proxy; no task utility and no confirmatory claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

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


def load_proxy_rows(geometry_report_path: Path) -> List[Dict[str, Any]]:
    path = Path(geometry_report_path)
    if not path.is_file():
        raise ValueError(f"geometry report not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid geometry report JSON: {exc}") from exc
    if not isinstance(payload, Mapping) or payload.get("study_id") != "U2-GEOMETRY-PROBE":
        raise ValueError("geometry report must have study_id 'U2-GEOMETRY-PROBE'")
    metrics = payload.get("metrics")
    rows = metrics.get("rows") if isinstance(metrics, Mapping) else None
    if not isinstance(rows, list) or len(rows) < 4:
        raise ValueError("geometry report needs at least 4 rows")
    out: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"geometry row {i} must be an object")
        cell_id = row.get("cell_id")
        features = row.get("features")
        outcome = row.get("outcome")
        if not isinstance(cell_id, str) or not cell_id:
            raise ValueError(f"geometry row {i}.cell_id must be a non-empty string")
        if not isinstance(features, Mapping) or "mean_canonical_correlation" not in features:
            raise ValueError(f"geometry row {i} missing features.mean_canonical_correlation")
        rho = features["mean_canonical_correlation"]
        if isinstance(rho, bool) or not isinstance(rho, (int, float)):
            raise ValueError(f"geometry row {i} rho must be numeric")
        rho_f = float(rho)
        if abs(rho_f) >= 1.0:
            rho_f = max(-1.0 + 1e-9, min(1.0 - 1e-9, rho_f))
        if isinstance(outcome, bool) or not isinstance(outcome, (int, float)):
            raise ValueError(f"geometry row {i}.outcome must be numeric")
        out.append({
            "pair_id": cell_id,
            "rho": rho_f,
            "observed_delta_sym": float(outcome),
        })
    return sorted(out, key=lambda r: str(r["pair_id"]))


def run_pilot(
    geometry_report_path: Path,
    *,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = (7, 11, 13),
    split_id: str = "u1-scaling-geometry-proxy-dev-v1",
) -> Dict[str, Any]:
    rows = load_proxy_rows(geometry_report_path)
    split_at = len(rows) // 2
    pilot = rows[:split_at]
    heldout = rows[split_at:]
    if len(pilot) < 2 or len(heldout) < 2:
        raise ValueError("split needs at least 2 pilot rows and 2 heldout rows")
    manifest = DEFAULT_MODEL_MANIFEST if model_manifest is None else model_manifest
    report = sl.evaluate_scaling_law(
        pilot,
        heldout,
        split_id=split_id,
        source_commit=source_commit,
        model_manifest=manifest,
        seeds=seeds,
    )
    report["metrics"]["proxy"] = {
        "rho": "mean_canonical_correlation from geometry probe fit block",
        "observed_delta_sym": "orthogonal-map validation centered R² (alignment proxy, not task utility)",
        "split_rule": "lexicographic first half pilot / second half heldout",
        "pilot_cells": [r["pair_id"] for r in pilot],
        "heldout_cells": [r["pair_id"] for r in heldout],
        "geometry_report": Path(geometry_report_path).name,
    }
    report["limits"] = (
        "Development-only scaling-law real-proxy pilot: rho is a geometry canonical correlation and "
        "observed_delta_sym is orthogonal validation R², not task utility; 12 cells from 2 models, "
        "lexicographic directional split, no hidden split, no confirmatory claim, no physics/security implication."
    )
    report["artifacts"] = [
        "bench/scaling_law_pilot.py",
        "bench/results/wave5_u1_scaling_geometry_proxy_v1.json",
        "bench/SCALING_LAW_PILOT.md",
    ]
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-report", type=Path, required=True)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 13])
    args = parser.parse_args(argv)
    report = run_pilot(
        args.geometry_report,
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
