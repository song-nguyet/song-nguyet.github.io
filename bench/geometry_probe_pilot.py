#!/usr/bin/env python3
"""U2 real-pilot runner: geometry features vs orthogonal validation alignment R² on neutral cells.

Reads per-cell `.npz` files with `fit_source/fit_target/val_source/val_target` (as written by
the Relay Atlas neutral pilot), computes geometry features from the fit block, computes a
development-only outcome = orthogonal-map validation centered R² on the val block, and runs
`geometry_probe.run_geometry_probe`. No task-utility or confirmatory claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import geometry_probe as gp
    from . import relay_atlas_core as core
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import geometry_probe as gp  # type: ignore
    import relay_atlas_core as core  # type: ignore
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


def _validate_array(name: str, value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be 2D with >= 2 rows and >= 1 column, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def load_cells(cells_dir: Path) -> List[Dict[str, Any]]:
    cells_dir = Path(cells_dir)
    if not cells_dir.is_dir():
        raise ValueError(f"cells_dir not found or not a directory: {cells_dir}")
    paths = sorted(cells_dir.glob("*.npz"))
    if not paths:
        raise ValueError(f"no .npz cells found in {cells_dir}")
    cells: List[Dict[str, Any]] = []
    for path in paths:
        try:
            with np.load(path, allow_pickle=False) as data:
                missing = [k for k in ("fit_source", "fit_target", "val_source", "val_target") if k not in data.files]
                if missing:
                    raise ValueError(f"{path.name} missing keys {missing}")
                fit_src = _validate_array(f"{path.name}.fit_source", data["fit_source"])
                fit_tgt = _validate_array(f"{path.name}.fit_target", data["fit_target"])
                val_src = _validate_array(f"{path.name}.val_source", data["val_source"])
                val_tgt = _validate_array(f"{path.name}.val_target", data["val_target"])
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"cannot load {path}: {exc}") from exc
        if fit_src.shape[0] != fit_tgt.shape[0] or val_src.shape[0] != val_tgt.shape[0]:
            raise ValueError(f"{path.name} source/target row mismatch")
        if val_src.shape[1] != fit_src.shape[1] or val_tgt.shape[1] != fit_tgt.shape[1]:
            raise ValueError(f"{path.name} fit/val feature dimension mismatch")
        fit = core.fit_atlas_map("orthogonal", fit_src, fit_tgt)
        align = core.evaluate_alignment(val_src, val_tgt, fit)
        outcome = float(align["r2_centered"])
        if not np.isfinite(outcome):
            raise ValueError(f"{path.name} produced non-finite validation outcome")
        cells.append({
            "cell_id": path.stem,
            "source": fit_src,
            "target": fit_tgt,
            "outcome": outcome,
            "outcome_detail": {
                "map_class": "orthogonal",
                "val_r2_centered": outcome,
                "val_cosine_centered": float(align["cosine_centered"]),
            },
        })
    return cells


def run_pilot(
    cells_dir: Path,
    *,
    split_id: str,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = (7, 11, 13),
) -> Dict[str, Any]:
    manifest = DEFAULT_MODEL_MANIFEST if model_manifest is None else model_manifest
    cells = load_cells(cells_dir)
    report = gp.run_geometry_probe(
        cells,
        split_id=split_id,
        source_commit=source_commit,
        model_manifest=manifest,
        seeds=seeds,
        outcome_key="outcome",
    )
    details = [
        {"cell_id": c["cell_id"], **copy.deepcopy(c.get("outcome_detail", {}))}
        for c in cells
    ]
    report["metrics"]["outcome_details"] = details
    report["metrics"]["outcome_description"] = (
        "orthogonal-map validation centered R² on neutral-corpus activation cells (development alignment proxy, not task utility)"
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells-dir", type=Path, required=True)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--split-id", default="geometry-probe-relay-neutral-dev-v1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 13])
    args = parser.parse_args(argv)
    report = run_pilot(
        args.cells_dir,
        split_id=args.split_id,
        source_commit=args.source_commit,
        seeds=args.seeds,
    )
    digest = write_strict_json(args.out_result, report)
    preds = report["metrics"]["predictions"]
    mv = preds["multivariate_linear"]
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "multivariate_status": mv.get("status", "computed"),
        "multivariate_mae": mv.get("mae"),
        "multivariate_spearman": mv.get("spearman_rho"),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
