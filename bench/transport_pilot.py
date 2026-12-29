#!/usr/bin/env python3
"""U3 real-neutral-cells anchor-free transport pilot.

Loads Relay-Atlas neutral activation cells (`fit_source/fit_target/val_source/val_target`),
projects each side to a common PCA rank (independently per model, no pairing used for PCA),
and compares anchor-free Gaussian OT against paired orthogonal/ridge, random-orthogonal, and raw
maps on the validation block. Development-only alignment proxy; no task-utility/confirmatory claim.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import relay_atlas_core as core
    from . import transport_maps as tm
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import relay_atlas_core as core  # type: ignore
    import transport_maps as tm  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
METHODS = (
    "anchor_free_gaussian_ot",
    "paired_orthogonal",
    "paired_ridge_fixed",
    "random_orthogonal",
    "raw_identity",
)
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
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


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr, dtype="<f8")
    h = hashlib.sha256()
    h.update(f"f64:{a.shape}:".encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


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
        cells.append({
            "cell_id": path.stem,
            "fit_source": fit_src,
            "fit_target": fit_tgt,
            "val_source": val_src,
            "val_target": val_tgt,
        })
    return cells


def _pca_fit_transform(fit: np.ndarray, val: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    mean = fit.mean(axis=0, keepdims=True)
    fit_c = fit - mean
    val_c = val - mean
    _u, _s, vt = np.linalg.svd(fit_c, full_matrices=False)
    components = vt[:k]
    return fit_c @ components.T, val_c @ components.T


def project_cell(cell: Mapping[str, Any], *, max_dim: int = 32) -> Dict[str, Any]:
    if isinstance(max_dim, bool) or not isinstance(max_dim, int) or max_dim < 1:
        raise ValueError("max_dim must be a positive int")
    fit_src = cell["fit_source"]
    fit_tgt = cell["fit_target"]
    val_src = cell["val_source"]
    val_tgt = cell["val_target"]
    ds = int(fit_src.shape[1])
    dt = int(fit_tgt.shape[1])
    k = min(int(max_dim), ds, dt, int(fit_src.shape[0]) - 1)
    if k < 1:
        raise ValueError("cannot project to rank >= 1")
    s_fit, s_val = _pca_fit_transform(fit_src, val_src, k)
    t_fit, t_val = _pca_fit_transform(fit_tgt, val_tgt, k)
    return {
        "rank": k,
        "fit_source": s_fit,
        "val_source": s_val,
        "fit_target": t_fit,
        "val_target": t_val,
    }


def _evaluate_method(projected: Mapping[str, Any], method: str, seed: int) -> Dict[str, Any]:
    s_fit = projected["fit_source"]
    t_fit = projected["fit_target"]
    s_val = projected["val_source"]
    t_val = projected["val_target"]
    if method == "anchor_free_gaussian_ot":
        fit = tm.fit_gaussian_ot_map(s_fit, t_fit)
        metrics = tm.evaluate_map(s_val, t_val, fit)
        r2 = metrics["r2_centered"]
        cos = metrics["cosine_centered"]
    else:
        if method == "paired_orthogonal":
            atlas = core.fit_atlas_map("orthogonal", s_fit, t_fit)
        elif method == "paired_ridge_fixed":
            atlas = core.fit_atlas_map("ridge", s_fit, t_fit, ridge_mult=1.0)
        elif method == "random_orthogonal":
            atlas = core.fit_atlas_map("random_orthogonal", s_fit, t_fit, seed=seed)
        elif method == "raw_identity":
            atlas = core.fit_atlas_map("raw", s_fit, t_fit)
        else:
            raise ValueError(f"unknown method {method!r}")
        metrics = core.evaluate_alignment(s_val, t_val, atlas)
        r2 = metrics["r2_centered"]
        cos = metrics["cosine_centered"]
    return {"n_rows": int(s_val.shape[0]), "r2_centered": float(r2), "cosine_centered": float(cos)}


def run_pilot(
    cells_dir: Path,
    *,
    split_id: str,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = (7, 11, 13),
    max_dim: int = 32,
) -> Dict[str, Any]:
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    manifest = DEFAULT_MODEL_MANIFEST if model_manifest is None else model_manifest
    if not manifest or not isinstance(manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    cells = load_cells(cells_dir)
    rows: List[Dict[str, Any]] = []
    aggregate: Dict[str, Dict[str, Any]] = {}
    split_material: List[Dict[str, Any]] = []
    for cell in cells:
        projected = project_cell(cell, max_dim=max_dim)
        split_material.append({
            "cell_id": cell["cell_id"],
            "rank": projected["rank"],
            "shapes": {
                key: list(cell[key].shape) for key in ("fit_source", "fit_target", "val_source", "val_target")
            },
            "array_sha256": {
                key: _array_sha256(cell[key]) for key in ("fit_source", "fit_target", "val_source", "val_target")
            },
        })
        for seed in seeds:
            for method in METHODS:
                alignment = _evaluate_method(projected, method, int(seed))
                rows.append({
                    "cell_id": cell["cell_id"],
                    "rank": projected["rank"],
                    "seed": int(seed),
                    "method": method,
                    "alignment": alignment,
                })
                agg = aggregate.setdefault(method, {"rows": 0, "r2_sum": 0.0, "cos_sum": 0.0})
                agg["rows"] += 1
                agg["r2_sum"] += alignment["r2_centered"]
                agg["cos_sum"] += alignment["cosine_centered"]
    for method, agg in aggregate.items():
        agg["mean_r2_centered"] = agg["r2_sum"] / agg["rows"]
        agg["mean_cosine_centered"] = agg["cos_sum"] / agg["rows"]
        del agg["r2_sum"]
        del agg["cos_sum"]
    contrast = {}
    if "anchor_free_gaussian_ot" in aggregate and "paired_orthogonal" in aggregate:
        contrast["anchor_free_minus_paired_orthogonal_r2"] = (
            aggregate["anchor_free_gaussian_ot"]["mean_r2_centered"]
            - aggregate["paired_orthogonal"]["mean_r2_centered"]
        )
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "U3-ANCHOR-FREE-TRANSPORT",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {"split_id": split_id, "split_sha256": canonical_json_sha256({"split_id": split_id, "cells": split_material})},
        "model_manifest": copy.deepcopy(manifest),
        "seeds": [int(s) for s in seeds],
        "metrics": {
            "row_count": len(rows),
            "rows": rows,
            "aggregate": aggregate,
            "contrasts": contrast,
            "max_dim": int(max_dim),
            "outcome": "validation centered R²/cosine in independently PCA-projected rank-k coordinates",
        },
        "uncertainties": {
            "method": "point mean alignment over cells/seeds; no confidence interval",
            "note": "development-only alignment proxy; independent PCA ranks differ from full-space maps and no task utility is measured",
        },
        "deviations": [],
        "artifacts": ["bench/transport_pilot.py", "bench/results/transport_pilot_neutral_v1.json", "bench/TRANSPORT_PILOT.md"],
        "limits": (
            "Development-only anchor-free transport pilot on neutral activation cells from 2 models: "
            "PCA projection independently per side, paired validation evaluation only, no cross-tokenizer "
            "text/task claim, no hidden split, and no confirmatory claim."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells-dir", type=Path, required=True)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--split-id", default="transport-pilot-relay-neutral-dev-v1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 13])
    parser.add_argument("--max-dim", type=int, default=32)
    args = parser.parse_args(argv)
    report = run_pilot(
        args.cells_dir,
        split_id=args.split_id,
        source_commit=args.source_commit,
        seeds=args.seeds,
        max_dim=args.max_dim,
    )
    digest = write_strict_json(args.out_result, report)
    agg = report["metrics"]["aggregate"]
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "anchor_free_r2": agg["anchor_free_gaussian_ot"]["mean_r2_centered"],
        "paired_orthogonal_r2": agg["paired_orthogonal"]["mean_r2_centered"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
