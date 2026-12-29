#!/usr/bin/env python3
"""Run deterministic synthetic development pilots for Wave-5 U1/U4/U5/U6/U7/U8/U9.

U2 and U3 have real-activation pilots; this runner writes development-only Big-Bet envelopes
for the remaining Wave-5 scaffolds so the State of Neuralese report has an artifact per study.
No model is run and no confirmatory claim is created.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import (
        counterfactual_cross_modal as u6,
        latent_distillation as u9,
        latent_economy as u4,
        lifelong_memory as u5,
        mechanistic_probe as u7,
        privacy_frontier as u8,
        scaling_law as u1,
    )
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import counterfactual_cross_modal as u6  # type: ignore
    import latent_distillation as u9  # type: ignore
    import latent_economy as u4  # type: ignore
    import lifelong_memory as u5  # type: ignore
    import mechanistic_probe as u7  # type: ignore
    import privacy_frontier as u8  # type: ignore
    import scaling_law as u1  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SYNTHETIC_MANIFEST = [{
    "id": "wave5-synthetic-development-pilot",
    "revision": "0.1-dev",
    "note": "deterministic synthetic fixtures only; no pretrained model",
}]


def _u1_rows(rhos: Sequence[float]) -> List[Dict[str, Any]]:
    return [
        {
            "pair_id": f"rho-{i}",
            "rho": float(rho),
            "observed_delta_sym": 2.0 * u1.gaussian_mutual_information_bits(rho),
        }
        for i, rho in enumerate(rhos)
    ]


def run_all(*, out_dir: Path, source_commit: str, seeds: Sequence[int] = (7,)) -> Dict[str, str]:
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_list = [int(s) for s in seeds]
    manifest = SYNTHETIC_MANIFEST
    reports: List[tuple[str, str, Dict[str, Any]]] = []

    u1_report = u1.evaluate_scaling_law(
        _u1_rows([0.15, 0.35, 0.55, 0.70]),
        _u1_rows([0.25, 0.45, 0.65]),
        split_id="u1-scaling-synthetic-pilot-v1",
        source_commit=source_commit,
        model_manifest=manifest,
        seeds=seed_list,
    )
    reports.append(("U1-INFORMATION-SCALING", "wave5_u1_scaling_pilot_v1.json", u1_report))

    u4_split = u4.generate_economy_split(seed=20261229, items_per_family=4)
    u4_report = u4.evaluate_economy_split(
        u4_split,
        seeds=seed_list,
        source_commit=source_commit,
        model_manifest=manifest,
    )
    reports.append(("U4-LATENT-ECONOMY", "wave5_u4_latent_economy_pilot_v1.json", u4_report))

    u5_split = u5.generate_lifelong_split(seed=20261229, items_per_family=4)
    u5_report = u5.evaluate_lifelong_split(
        u5_split,
        seeds=seed_list,
        source_commit=source_commit,
        model_manifest=manifest,
    )
    reports.append(("U5-LIFELONG-MEMORY", "wave5_u5_lifelong_memory_pilot_v1.json", u5_report))

    u6_split = u6.generate_counterfactual_split(seed=20261229, items_per_family=4)
    u6_report = u6.evaluate_cross_modal(
        u6_split,
        seeds=seed_list,
        source_commit=source_commit,
        model_manifest=manifest,
    )
    reports.append(("U6-COUNTERFACTUAL-WORLD-MODEL", "wave5_u6_counterfactual_cross_modal_pilot_v1.json", u6_report))

    u7_split = u7.generate_mechanistic_split(seed=20261229)
    u7_report = u7.evaluate_mechanistic_split(
        u7_split,
        split_id=u7_split["split_id"],
        source_commit=source_commit,
        model_manifest=manifest,
        seeds=seed_list,
    )
    reports.append(("U7-MECHANISTIC-PROBE", "wave5_u7_mechanistic_probe_pilot_v1.json", u7_report))

    u8_points = [
        {"id": "raw", "utility": 0.85, "leakage_auc": 0.80, "detectability_auc": 0.70, "bytes": 512},
        {"id": "scrub", "utility": 0.70, "leakage_auc": 0.55, "detectability_auc": 0.50, "bytes": 256},
        {"id": "heavy", "utility": 0.40, "leakage_auc": 0.25, "detectability_auc": 0.30, "bytes": 128},
    ]
    u8_report = u8.build_privacy_report(
        u8_points,
        split_id="u8-privacy-synthetic-pilot-v1",
        source_commit=source_commit,
        model_manifest=manifest,
        seeds=seed_list,
    )
    reports.append(("U8-PRIVACY-FRONTIER", "wave5_u8_privacy_frontier_pilot_v1.json", u8_report))

    u9_split = u9.generate_distillation_split(seed=20261229, items_per_family=4)
    u9_report = u9.evaluate_distillation(
        u9_split,
        seeds=seed_list,
        source_commit=source_commit,
        model_manifest=manifest,
    )
    reports.append(("U9-LATENT-DISTILLATION", "wave5_u9_latent_distillation_pilot_v1.json", u9_report))

    written: Dict[str, str] = {}
    for study_id, filename, payload in reports:
        path = out_dir / filename
        write_strict_json(path, payload)
        written[study_id] = str(path)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=BENCH_DIR / "results")
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    args = parser.parse_args(argv)
    written = run_all(out_dir=args.out_dir, source_commit=args.source_commit, seeds=args.seeds)
    print(json.dumps({"written": written, "count": len(written)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
