#!/usr/bin/env python3
"""DRAFT-MEMORY-OS CPU/phone resource pilot for the Memory OS development scaffold.

Measures wall-clock latency and tracemalloc Python peak memory for the five memory modes on a
deterministic development split, plus a scaling sweep of `MemoryOS.add/repair/query`. Emits a
`neuralese-big-bet-result-v1` envelope. Development-only: pure-Python harness, no model
embeddings, no physical-device energy/RSS claim, and no confirmatory claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import re
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence

BENCH_DIR = Path(__file__).resolve().parent
HUB_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import memory_os as mo
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import memory_os as mo  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
MEMORY_PILOT_SCHEMA = "neuralese.memory-os.cpu-pilot.v1"
DEFAULT_SPLIT_SEED = 20261226
DEFAULT_ITEMS_PER_FAMILY = 16
DEFAULT_REPEATS = 20
DEFAULT_SCALING_EVENTS = (100, 250, 500, 1000)
DEFAULT_SCALING_REPEATS = 3
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")


def summarize_latencies_ns(values_ns: Sequence[int]) -> Dict[str, Any]:
    if not isinstance(values_ns, (list, tuple)) or not values_ns:
        raise ValueError("values_ns must be a non-empty sequence of non-negative ints")
    for value in values_ns:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("latency sample must be a non-negative int")
    ordered = sorted(int(v) for v in values_ns)
    n = len(ordered)
    p95_index = max(0, math.ceil(0.95 * n) - 1)
    return {
        "n": n,
        "median_ms": statistics.median(ordered) / 1_000_000.0,
        "p95_ms": ordered[p95_index] / 1_000_000.0,
        "mean_ms": (sum(ordered) / n) / 1_000_000.0,
        "min_ms": ordered[0] / 1_000_000.0,
        "max_ms": ordered[-1] / 1_000_000.0,
    }


def measure_callable(fn: Callable[[], Any], *, repeats: int = 5) -> Dict[str, Any]:
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive int")
    fn()
    samples: List[int] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        samples.append(time.perf_counter_ns() - t0)
    return summarize_latencies_ns(samples)


def measure_peak_python_bytes(fn: Callable[[], Any]) -> int:
    tracemalloc.start()
    try:
        fn()
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return int(peak)


def _read_proc_status_bytes(key: str) -> int | None:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{key}:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


def _read_memtotal_bytes() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


def environment_snapshot() -> Dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "process_rss_bytes": _read_proc_status_bytes("VmRSS"),
        "system_mem_total_bytes": _read_memtotal_bytes(),
        "timer": "time.perf_counter_ns",
        "memory_metric": "tracemalloc peak Python allocations (not RSS or energy)",
    }


def make_scaling_item(n_events: int) -> Dict[str, Any]:
    if isinstance(n_events, bool) or not isinstance(n_events, int) or n_events < 3:
        raise ValueError("n_events must be an int >= 3")
    events: List[Dict[str, Any]] = []
    for idx in range(n_events - 2):
        events.append({
            "key": f"distractor.{idx}",
            "value": f"value-{idx}",
            "timestamp": idx + 1,
            "session": idx % 8,
            "source": "courier",
        })
    ts = n_events - 1
    events.append({
        "key": "target.key",
        "value": "loser",
        "timestamp": ts,
        "session": 0,
        "source": "courier",
    })
    events.append({
        "key": "target.key",
        "value": "winner",
        "timestamp": ts,
        "session": 0,
        "source": "auditor",
    })
    return {"id": f"scaling-{n_events}", "family": "scaling", "events": events}


def _scaling_run_once(events: Sequence[Mapping[str, Any]]) -> tuple[str | None, int, int]:
    mem = mo.MemoryOS()
    for event in events:
        mem.add(
            event["key"],
            event["value"],
            timestamp=event["timestamp"],
            session=event["session"],
            source=event["source"],
        )
    conflicts = mem.conflicts()
    mem.repair()
    value = mem.query("target.key")
    return value, len(conflicts), mem.stored_bytes()


def scaling_row(n_events: int, *, repeats: int = 3) -> Dict[str, Any]:
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive int")
    events = make_scaling_item(n_events)["events"]
    value, conflicts, stored = _scaling_run_once(events)
    if value != "winner" or conflicts != 1:
        raise RuntimeError("scaling fixture did not resolve to winner with one repaired conflict")
    build_samples: List[int] = []
    repair_samples: List[int] = []
    query_samples: List[int] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        mem = mo.MemoryOS()
        for event in events:
            mem.add(
                event["key"],
                event["value"],
                timestamp=event["timestamp"],
                session=event["session"],
                source=event["source"],
            )
        t1 = time.perf_counter_ns()
        n_conflicts = len(mem.conflicts())
        mem.repair()
        t2 = time.perf_counter_ns()
        got = mem.query("target.key")
        t3 = time.perf_counter_ns()
        if n_conflicts != 1 or got != "winner":
            raise RuntimeError("scaling fixture invariant failed during timed repeat")
        build_samples.append(t1 - t0)
        repair_samples.append(t2 - t1)
        query_samples.append(t3 - t2)
        stored = mem.stored_bytes()
    peak = measure_peak_python_bytes(lambda: _scaling_run_once(events))
    return {
        "n_events": int(n_events),
        "repeats": int(repeats),
        "conflicts_repaired": int(conflicts),
        "stored_bytes": int(stored),
        "build": summarize_latencies_ns(build_samples),
        "repair_path": summarize_latencies_ns(repair_samples),
        "query": summarize_latencies_ns(query_samples),
        "peak_python_bytes": int(peak),
    }


def _validate_modes(modes: Sequence[str]) -> List[str]:
    mode_list = list(modes)
    if not mode_list or any(mode not in mo.MEMORY_MODES for mode in mode_list):
        raise ValueError(f"modes must be a non-empty subset of {mo.MEMORY_MODES}")
    if len(set(mode_list)) != len(mode_list):
        raise ValueError("modes must not contain duplicates")
    return mode_list


def benchmark_modes(
    split: Mapping[str, Any],
    *,
    modes: Sequence[str] = mo.MEMORY_MODES,
    repeats: int = DEFAULT_REPEATS,
    source_priority: Sequence[str] = mo.DEFAULT_SOURCE_PRIORITY,
) -> List[Dict[str, Any]]:
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive int")
    mode_list = _validate_modes(modes)
    items = split.get("items") if isinstance(split, Mapping) else None
    if not isinstance(items, list) or not items:
        raise ValueError("split.items must be a non-empty list")
    rows: List[Dict[str, Any]] = []
    for mode in mode_list:
        samples_ms: List[float] = []
        stored_total = 0
        passed_total = 0
        for _ in range(repeats):
            for item in items:
                t0 = time.perf_counter_ns()
                answer, stored = mo._answer_mode(item, mode, source_priority)
                dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                samples_ms.append(dt_ms)
                stored_total += int(stored)
                if mo.verify_answer(item, answer)["passed"]:
                    passed_total += 1

        def peak_run() -> None:
            for item in items:
                mo._answer_mode(item, mode, source_priority)

        peak = measure_peak_python_bytes(peak_run)
        ordered = sorted(samples_ms)
        n = len(ordered)
        rows.append({
            "mode": mode,
            "n_items": len(items),
            "repeats": int(repeats),
            "n_measurements": n,
            "median_ms_per_item": statistics.median(ordered),
            "p95_ms_per_item": ordered[max(0, math.ceil(0.95 * n) - 1)],
            "mean_ms_per_item": sum(ordered) / n,
            "peak_python_bytes": int(peak),
            "mean_stored_bytes": stored_total / n,
            "observed_success_rate": passed_total / n,
        })
    return rows


def run_pilot(
    *,
    items_per_family: int = DEFAULT_ITEMS_PER_FAMILY,
    repeats: int = DEFAULT_REPEATS,
    scaling_events: Sequence[int] = DEFAULT_SCALING_EVENTS,
    scaling_repeats: int = DEFAULT_SCALING_REPEATS,
    source_commit: str,
    modes: Sequence[str] = mo.MEMORY_MODES,
    split_seed: int = DEFAULT_SPLIT_SEED,
    seeds: Sequence[int] | None = None,
    model_manifest: Any = None,
    split: Mapping[str, Any] | None = None,
    source_priority: Sequence[str] = mo.DEFAULT_SOURCE_PRIORITY,
) -> Dict[str, Any]:
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    mode_list = _validate_modes(modes)
    if isinstance(items_per_family, bool) or not isinstance(items_per_family, int) or items_per_family < 1:
        raise ValueError("items_per_family must be a positive int")
    if isinstance(split_seed, bool) or not isinstance(split_seed, int):
        raise ValueError("split_seed must be an int")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive int")
    if isinstance(scaling_repeats, bool) or not isinstance(scaling_repeats, int) or scaling_repeats < 1:
        raise ValueError("scaling_repeats must be a positive int")
    if not isinstance(scaling_events, (list, tuple)) or not scaling_events:
        raise ValueError("scaling_events must be a non-empty sequence of ints >= 3")
    for n in scaling_events:
        if isinstance(n, bool) or not isinstance(n, int) or n < 3:
            raise ValueError("scaling_events must contain ints >= 3")
    seed_list = list(seeds) if seeds is not None else [int(split_seed)]
    if not seed_list or any(isinstance(s, bool) or not isinstance(s, int) for s in seed_list):
        raise ValueError("seeds must be a non-empty sequence of ints")
    manifest = model_manifest
    if manifest is None:
        manifest = [{
            "id": "memory-os-pure-python",
            "revision": "0.1-dev",
            "runtime": "python-stdlib",
            "python": platform.python_version(),
        }]
    elif not manifest or not isinstance(manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    if split is None:
        split_obj = mo.generate_memory_split(seed=split_seed, items_per_family=items_per_family)
    else:
        if not isinstance(split, Mapping):
            raise ValueError("split must be an object")
        split_obj = dict(split)

    accuracy_env = mo.evaluate_memory_split(
        split_obj,
        modes=mode_list,
        seeds=seed_list,
        source_commit=source_commit,
        model_manifest=manifest,
        source_priority=source_priority,
    )
    resource_modes = benchmark_modes(
        split_obj,
        modes=mode_list,
        repeats=repeats,
        source_priority=source_priority,
    )
    scaling_rows = [scaling_row(int(n), repeats=scaling_repeats) for n in scaling_events]
    accuracy_metrics = copy.deepcopy(accuracy_env["metrics"])
    aggregate = accuracy_metrics.get("aggregate", {})
    for row in resource_modes:
        acc = aggregate.get(row["mode"])
        if isinstance(acc, dict):
            row["accuracy_success_rate"] = acc.get("success_rate")
            row["accuracy_ci95"] = acc.get("ci95")
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "pilot_schema": MEMORY_PILOT_SCHEMA,
        "study_id": "DRAFT-MEMORY-OS",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": copy.deepcopy(accuracy_env["split"]),
        "model_manifest": copy.deepcopy(manifest),
        "seeds": seed_list,
        "metrics": {
            "row_count": int(accuracy_metrics.get("row_count", 0)) + len(resource_modes) + len(scaling_rows),
            "accuracy": accuracy_metrics,
            "resource": {
                "modes": resource_modes,
                "scaling": scaling_rows,
                "environment": environment_snapshot(),
                "timer": "time.perf_counter_ns",
                "memory_metric": "tracemalloc peak Python allocations only (not process RSS or energy)",
            },
        },
        "uncertainties": {
            "method": "Wilson 95% CI per family/mode accuracy row; timing rows report sample median/p95 over repeats without CI",
            "note": "single-device CPU wall-clock and tracemalloc measurements are noisy; do not infer RSS/energy/thermal behavior from tracemalloc",
        },
        "deviations": [],
        "artifacts": [
            "bench/memory_os_pilot.py",
            "bench/results/memory_os_cpu_pilot_v1.json",
            "bench/MEMORY_OS_PILOT.md",
        ],
        "limits": (
            "Development-only pure-Python CPU/phone resource pilot: synthetic split, no neural embeddings or model run, "
            "no physical device RSS/energy/thermal measurement, single device, noisy wall-clock timing, and no "
            "confirmatory claim. Accuracy covers deterministic oracle-style records only."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--items-per-family", type=int, default=DEFAULT_ITEMS_PER_FAMILY)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--scaling-events", type=int, nargs="+", default=list(DEFAULT_SCALING_EVENTS))
    parser.add_argument("--scaling-repeats", type=int, default=DEFAULT_SCALING_REPEATS)
    args = parser.parse_args(argv)
    report = run_pilot(
        items_per_family=args.items_per_family,
        repeats=args.repeats,
        scaling_events=args.scaling_events,
        scaling_repeats=args.scaling_repeats,
        source_commit=args.source_commit,
        split_seed=args.split_seed,
        seeds=args.seeds,
    )
    args.out_result.parent.mkdir(parents=True, exist_ok=True)
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "accuracy_rows": len(report["metrics"]["accuracy"]["rows"]),
        "resource_modes": len(report["metrics"]["resource"]["modes"]),
        "scaling_rows": len(report["metrics"]["resource"]["scaling"]),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
