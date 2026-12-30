#!/usr/bin/env python3
"""U8 synthetic privacy/utility/detectability defense sweep pilot.

Generates a deterministic synthetic feature channel with separate utility and sensitive signals,
sweeps a scrub strength on the sensitive feature, measures utility and attribute-inference leakage
on held-out rows, computes detector ROC AUC from channel-vs-clean scores, and builds a Pareto
frontier envelope. Development-only; no real model or security/privacy proof.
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
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import privacy_frontier as pf
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import privacy_frontier as pf  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
DEFAULT_STRENGTHS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
DEFAULT_N_TRAIN = 160
DEFAULT_N_TEST = 80


def _centroid_accuracy(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray) -> float:
    mu0 = train_x[train_y == 0].mean(axis=0)
    mu1 = train_x[train_y == 1].mean(axis=0)
    d0 = np.sum((test_x - mu0) ** 2, axis=1)
    d1 = np.sum((test_x - mu1) ** 2, axis=1)
    pred = (d1 < d0).astype(np.int64)
    return float(np.mean(pred == test_y))


def _make_data(n: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    labels_y = [0, 1] * (n // 2)
    labels_s = [0, 1] * (n // 2)
    rng.shuffle(labels_y)
    rng.shuffle(labels_s)
    rows: List[List[float]] = []
    for y, s in zip(labels_y, labels_s):
        util = 2.0 * y + rng.gauss(0.0, 0.5)
        private = 2.0 * s + 0.25 * y + rng.gauss(0.0, 0.5)
        shared = 1.0 * y + rng.gauss(0.0, 0.4)
        noise = rng.gauss(0.0, 1.0)
        rows.append([util, private, shared, noise])
    return np.asarray(rows, dtype=np.float64), np.asarray(labels_y, dtype=np.int64), np.asarray(labels_s, dtype=np.int64)


def _apply_defense(x: np.ndarray, strength: float) -> np.ndarray:
    out = x.copy()
    out[:, 1] = out[:, 1] * (1.0 - strength)
    return out


def _detector_auc(strength: float, n: int, seed: int) -> float:
    rng = random.Random(seed)
    channel = [strength * 1.5 + rng.gauss(0.0, 0.7) for _ in range(n)]
    clean = [rng.gauss(0.0, 0.7) for _ in range(n)]
    return pf.roc_auc(channel, clean)


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any,
    seeds: Sequence[int] = (7,),
    strengths: Sequence[float] = DEFAULT_STRENGTHS,
    n_train: int = DEFAULT_N_TRAIN,
    n_test: int = DEFAULT_N_TEST,
) -> Dict[str, Any]:
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    if isinstance(n_train, bool) or not isinstance(n_train, int) or n_train < 8 or n_train % 2 != 0:
        raise ValueError("n_train must be an even int >= 8")
    if isinstance(n_test, bool) or not isinstance(n_test, int) or n_test < 4 or n_test % 2 != 0:
        raise ValueError("n_test must be an even int >= 4")
    if not isinstance(strengths, (list, tuple)) or not strengths:
        raise ValueError("strengths must be a non-empty sequence")
    strength_list: List[float] = []
    for value in strengths:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("strengths must contain finite numbers")
        v = float(value)
        if not (0.0 <= v <= 1.0):
            raise ValueError("strengths must be in [0, 1]")
        strength_list.append(v)
    base_seed = int(seeds[0])
    train_x, train_y, train_s = _make_data(n_train, base_seed * 1009 + 1)
    test_x, test_y, test_s = _make_data(n_test, base_seed * 1009 + 2)
    points: List[Dict[str, Any]] = []
    for idx, strength in enumerate(strength_list):
        tr = _apply_defense(train_x, strength)
        te = _apply_defense(test_x, strength)
        utility = _centroid_accuracy(tr, train_y, te, test_y)
        leakage = pf.attribute_inference_auc(tr, train_s, te, test_s)
        detectability = _detector_auc(strength, n_test, base_seed * 1009 + 100 + idx)
        points.append({
            "id": f"defense_{strength:.2f}",
            "strength": strength,
            "utility": round(utility, 6),
            "leakage_auc": round(leakage, 6),
            "detectability_auc": round(detectability, 6),
            "bytes": 256,
        })
    report = pf.build_privacy_report(
        points,
        split_id="u8-privacy-synthetic-defense-sweep-v1",
        source_commit=source_commit,
        model_manifest=model_manifest,
        seeds=seeds,
        maximize=("utility",),
        minimize=("leakage_auc", "detectability_auc", "bytes"),
    )
    report["metrics"]["harness"] = {
        "n_train": int(n_train),
        "n_test": int(n_test),
        "feature_dim": 4,
        "feature_layout": ["utility_signal", "private_signal", "shared_utility", "noise"],
        "defense": "multiply private_signal feature by (1 - strength)",
        "attacker": "nearest-centroid attribute inference (leakage_auc)",
        "utility_classifier": "nearest-centroid class accuracy on held-out rows",
        "detector": "synthetic channel-vs-clean score ROC AUC",
        "strengths": strength_list,
        "base_seed": base_seed,
    }
    report["limits"] = (
        "Development-only synthetic privacy/utility/detectability defense sweep: hand-built Gaussian "
        "features and attacker/detector models; no real latent channel, no adaptive adversary, no "
        "privacy/security proof, no hidden split or confirmatory claim."
    )
    report["artifacts"] = [
        "bench/privacy_pilot.py",
        "bench/results/wave5_u8_privacy_defense_sweep_v1.json",
        "bench/PRIVACY_FRONTIER_PILOT.md",
    ]
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--strengths", type=float, nargs="+", default=list(DEFAULT_STRENGTHS))
    parser.add_argument("--n-train", type=int, default=DEFAULT_N_TRAIN)
    parser.add_argument("--n-test", type=int, default=DEFAULT_N_TEST)
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        model_manifest=[{
            "id": "synthetic-privacy-channel",
            "revision": "0.1-dev",
            "note": "hand-built Gaussian feature channel; no pretrained model",
        }],
        seeds=args.seeds,
        strengths=args.strengths,
        n_train=args.n_train,
        n_test=args.n_test,
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "frontier_ids": [row["id"] for row in report["metrics"]["frontier"]],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
