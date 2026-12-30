#!/usr/bin/env python3
"""U6 counterfactual cross-modal grid-size CPU feasibility pilot.

Generates deterministic 4x4/5x5/6x6 counterfactual grid tasks and measures actual CPU latency,
peak Python allocations, and verifier success for simulated latent-state BFS vs the coarse
caption baseline and no-sender control. Development-only; no vision/planner model is run.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import counterfactual_cross_modal as cm
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import (
        environment_snapshot,
        measure_peak_python_bytes,
        summarize_latencies_ns,
    )
except ImportError:  # executed as a script
    import counterfactual_cross_modal as cm  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import (  # type: ignore
        environment_snapshot,
        measure_peak_python_bytes,
        summarize_latencies_ns,
    )

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
PILOT_MODES = ("latent_relay", "text_caption", "no_sender")


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def generate_size_tasks(size: int, *, items_per_family: int = 2) -> List[Dict[str, Any]]:
    if isinstance(size, bool) or not isinstance(size, int) or size < 4:
        raise ValueError("size must be an int >= 4")
    if isinstance(items_per_family, bool) or not isinstance(items_per_family, int) or items_per_family < 1:
        raise ValueError("items_per_family must be a positive int")
    tasks: List[Dict[str, Any]] = []
    for family in cm.CM_FAMILIES:
        for idx in range(items_per_family):
            grid = [[0] * size for _ in range(size)]
            key = None
            if family == "occluded_path":
                obstacle = [1, idx % 2]
                grid[obstacle[0]][obstacle[1]] = 1
            elif family == "key_route":
                key = [0, size - 2]
                if idx % 2 == 1:
                    grid[1][1] = 1
            elif family == "detour_choice":
                for obstacle in ([1, 0], [0, 2]):
                    grid[obstacle[0]][obstacle[1]] = 1
            else:  # pragma: no cover
                raise ValueError(f"unknown family {family!r}")
            start = [0, 0]
            goal = [size - 1, size - 1]
            if cm._bfs_path(grid, start, goal, key) is None:
                raise RuntimeError(f"unsolvable grid task {family} size={size}")
            obstacle_count = sum(1 for row in grid for v in row if v == 1)
            caption = (
                f"grid {size}x{size} start=(0,0) goal=({size - 1},{size - 1}) "
                f"obstacles={obstacle_count} key_present={str(key is not None).lower()}"
            )
            tasks.append({
                "id": f"size{size}-{family}-{idx:04d}",
                "family": family,
                "prompt": (
                    f"Counterfactual visual plan size {size} #{idx}. {caption}. Cell 1=obstacle; "
                    "key must be collected if present. Return JSON {\"actions\": [\"D\", ...]}."
                ),
                "caption": caption,
                "spec": {"grid": grid, "start": start, "goal": goal, "key": key},
            })
    return tasks


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any,
    seeds: Sequence[int] = (7,),
    sizes: Sequence[int] = (4, 5, 6),
    repeats: int = 20,
    items_per_family: int = 2,
) -> Dict[str, Any]:
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    if not isinstance(sizes, (list, tuple)) or not sizes or not all(
        isinstance(s, int) and not isinstance(s, bool) and s >= 4 for s in sizes
    ):
        raise ValueError("sizes must be a non-empty sequence of ints >= 4")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive int")
    if isinstance(items_per_family, bool) or not isinstance(items_per_family, int) or items_per_family < 1:
        raise ValueError("items_per_family must be a positive int")
    rows: List[Dict[str, Any]] = []
    split_items: List[str] = []
    for size in sizes:
        tasks = generate_size_tasks(int(size), items_per_family=items_per_family)
        split_items.extend(t["id"] for t in tasks)
        for mode in PILOT_MODES:
            samples_ns: List[int] = []
            successes = 0
            for _ in range(repeats):
                for task in tasks:
                    t0 = time.perf_counter_ns()
                    answer = cm._answer_mode(task, mode)
                    samples_ns.append(time.perf_counter_ns() - t0)
                    if cm.verify_answer(task, answer)["passed"]:
                        successes += 1
            summary = summarize_latencies_ns(samples_ns)
            peak = measure_peak_python_bytes(lambda: [cm._answer_mode(task, mode) for task in tasks])
            rows.append({
                "grid_size": int(size),
                "mode": mode,
                "n_items": len(tasks),
                "repeats": int(repeats),
                "success_rate": successes / (len(tasks) * repeats),
                "median_ms_per_item": statistics.median([s / 1e6 for s in samples_ns]),
                "p95_ms_per_item": summary["p95_ms"],
                "mean_ms_per_item": summary["mean_ms"],
                "peak_python_bytes": int(peak),
            })
    aggregate: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        bucket = aggregate.setdefault(row["mode"], {"success_sum": 0.0, "latency_sum": 0.0, "rows": 0})
        bucket["success_sum"] += row["success_rate"]
        bucket["latency_sum"] += row["median_ms_per_item"]
        bucket["rows"] += 1
    for mode, bucket in aggregate.items():
        bucket["mean_success_rate"] = bucket.pop("success_sum") / bucket["rows"]
        bucket["mean_median_ms_per_item"] = bucket.pop("latency_sum") / bucket["rows"]
    split_id = "u6-counterfactual-grid-size-cpu-pilot-v1"
    split_sha = canonical_json_sha256({"split_id": split_id, "sizes": [int(s) for s in sizes], "item_ids": split_items})
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "U6-COUNTERFACTUAL-WORLD-MODEL",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {"split_id": split_id, "split_sha256": split_sha},
        "model_manifest": copy.deepcopy(model_manifest),
        "seeds": [int(s) for s in seeds],
        "metrics": {
            "row_count": len(rows),
            "rows": rows,
            "aggregate": aggregate,
            "environment": environment_snapshot(),
            "grid_sizes": [int(s) for s in sizes],
            "items_per_family": int(items_per_family),
        },
        "uncertainties": {
            "method": "deterministic synthetic grid tasks; exact verifier; sample median/p95 latency without CI",
            "note": "single-device CPU wall-clock and tracemalloc peaks are noisy; caption baseline ignores obstacle/key positions by construction",
        },
        "deviations": [],
        "artifacts": [
            "bench/counterfactual_pilot.py",
            "bench/results/wave5_u6_counterfactual_cpu_pilot_v1.json",
            "bench/COUNTERFACTUAL_CROSS_MODAL_PILOT.md",
        ],
        "limits": (
            "Development-only CPU feasibility pilot of a synthetic 4x4-6x6 grid harness: exact latent "
            "state BFS vs coarse caption baseline; no pretrained vision encoder/planner, no robotics or "
            "multimodal claim, no hidden split or confirmatory claim; JEPA synthetic track separate."
        ),
        "development_only": True,
        "confirmatory_claim": False,
        "jepa_track_separate": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 5, 6])
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        model_manifest=[{
            "id": "synthetic-grid-state",
            "revision": "0.1-dev",
            "note": "deterministic grid harness; no pretrained encoder/planner",
        }],
        seeds=args.seeds,
        sizes=args.sizes,
        repeats=args.repeats,
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
