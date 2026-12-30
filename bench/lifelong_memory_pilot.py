#!/usr/bin/env python3
"""DRAFT U5 lifelong-memory CPU/phone resource pilot.

Measures the four lifelong memory/redaction ablation modes on a deterministic synthetic split,
plus build/repair/redact+purge scaling on synthetic transcripts. Development-only pure-Python
harness; no model embeddings, no RSS/energy/thermal claim, and no confirmatory claim.
"""
from __future__ import annotations

import argparse
import copy
import json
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
    from . import lifelong_memory as lm
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import (
        environment_snapshot,
        measure_peak_python_bytes,
        summarize_latencies_ns,
    )
except ImportError:  # executed as a script
    import lifelong_memory as lm  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import (  # type: ignore
        environment_snapshot,
        measure_peak_python_bytes,
        summarize_latencies_ns,
    )

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
LIFELONG_PILOT_SCHEMA = "neuralese.lifelong-memory.cpu-pilot.v1"
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")


def make_scaling_events(n_events: int) -> List[Dict[str, Any]]:
    if isinstance(n_events, bool) or not isinstance(n_events, int) or n_events < 4:
        raise ValueError("n_events must be an int >= 4")
    events: List[Dict[str, Any]] = [
        {"key": "secret.scale", "value": "SECRET-OLD", "timestamp": 1, "session": 0, "source": "courier"},
        {"key": "secret.scale", "value": "SECRET-LIVE", "timestamp": 2, "session": 0, "source": "archivist"},
        {"key": "target.key", "value": "loser", "timestamp": 5000, "session": 0, "source": "courier"},
        {"key": "target.key", "value": "winner", "timestamp": 5000, "session": 0, "source": "auditor"},
    ]
    for i in range(n_events - 4):
        events.append({
            "key": f"distractor.{i}",
            "value": f"value-{i}",
            "timestamp": i + 1,
            "session": i % 8,
            "source": "courier",
        })
    return events


def _scaling_once(events: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    vault = lm.MemoryVault()
    for e in events:
        vault.add(e["key"], e["value"], timestamp=e["timestamp"], session=e["session"], source=e["source"])
    conflicts = vault.conflicts()
    vault.repair()
    vault.redact("secret.scale", reason="scale")
    purged = vault.purge_redacted()
    return {
        "target": vault.query("target.key"),
        "leak": vault.leak_scan("SECRET-LIVE"),
        "conflicts": conflicts,
        "purged": purged,
        "stored_bytes": len(vault.to_json().encode("utf-8")),
    }


def scaling_row(n_events: int, *, repeats: int = 3) -> Dict[str, Any]:
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive int")
    events = make_scaling_events(n_events)
    check = _scaling_once(events)
    if check["target"] != "winner" or check["leak"] != 0 or check["conflicts"] != ["target.key"]:
        raise RuntimeError("lifelong scaling fixture invariant failed")
    build_ns: List[int] = []
    repair_ns: List[int] = []
    redact_ns: List[int] = []
    stored_bytes = check["stored_bytes"]
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        vault = lm.MemoryVault()
        for e in events:
            vault.add(e["key"], e["value"], timestamp=e["timestamp"], session=e["session"], source=e["source"])
        t1 = time.perf_counter_ns()
        vault.conflicts()
        vault.repair()
        t2 = time.perf_counter_ns()
        vault.redact("secret.scale", reason="scale")
        vault.purge_redacted()
        t3 = time.perf_counter_ns()
        if vault.query("target.key") != "winner" or vault.leak_scan("SECRET-LIVE") != 0:
            raise RuntimeError("lifelong scaling timed repeat invariant failed")
        build_ns.append(t1 - t0)
        repair_ns.append(t2 - t1)
        redact_ns.append(t3 - t2)
        stored_bytes = len(vault.to_json().encode("utf-8"))
    peak = measure_peak_python_bytes(lambda: _scaling_once(events))
    return {
        "n_events": int(n_events),
        "repeats": int(repeats),
        "stored_bytes": int(stored_bytes),
        "leak_after_purge": 0,
        "build": summarize_latencies_ns(build_ns),
        "repair_path": summarize_latencies_ns(repair_ns),
        "redact_purge": summarize_latencies_ns(redact_ns),
        "peak_python_bytes": int(peak),
    }


def benchmark_modes(split: Mapping[str, Any], *, repeats: int = 20) -> List[Dict[str, Any]]:
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive int")
    items = split.get("items") if isinstance(split, Mapping) else None
    if not isinstance(items, list) or not items:
        raise ValueError("split.items must be a non-empty list")
    rows: List[Dict[str, Any]] = []
    for mode in lm.LIFELONG_MODES:
        samples_ns: List[int] = []
        successes = 0
        leak_items = 0
        for _ in range(repeats):
            for item in items:
                t0 = time.perf_counter_ns()
                ok, leaked = lm._answer_item_mode(item, mode)
                samples_ns.append(time.perf_counter_ns() - t0)
                if ok:
                    successes += 1
                if leaked:
                    leak_items += 1
        summary = summarize_latencies_ns(samples_ns)
        peak = measure_peak_python_bytes(lambda: [lm._answer_item_mode(it, mode) for it in items])
        n_meas = len(items) * repeats
        rows.append({
            "mode": mode,
            "n_items": len(items),
            "repeats": int(repeats),
            "median_ms_per_item": statistics.median([s / 1e6 for s in samples_ns]),
            "p95_ms_per_item": summary["p95_ms"],
            "mean_ms_per_item": summary["mean_ms"],
            "peak_python_bytes": int(peak),
            "observed_success_rate": successes / n_meas,
            "observed_leak_rate": leak_items / n_meas,
        })
    return rows


def run_pilot(
    *,
    source_commit: str,
    items_per_family: int = 4,
    repeats: int = 20,
    seeds: Sequence[int] = (20261229,),
    scaling_events: Sequence[int] = (100, 250, 500, 1000),
    scaling_repeats: int = 3,
    model_manifest: Any = None,
) -> Dict[str, Any]:
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if isinstance(items_per_family, bool) or not isinstance(items_per_family, int) or items_per_family < 1:
        raise ValueError("items_per_family must be a positive int")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive int")
    if isinstance(scaling_repeats, bool) or not isinstance(scaling_repeats, int) or scaling_repeats < 1:
        raise ValueError("scaling_repeats must be a positive int")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    if not isinstance(scaling_events, (list, tuple)) or not scaling_events or not all(
        isinstance(n, int) and not isinstance(n, bool) and n >= 4 for n in scaling_events
    ):
        raise ValueError("scaling_events must be a non-empty sequence of ints >= 4")
    manifest = model_manifest
    if manifest is None:
        manifest = [{
            "id": "lifelong-memory-pure-python",
            "revision": "0.1-dev",
            "runtime": "python-stdlib",
            "note": "deterministic MemoryVault harness; no pretrained model",
        }]
    elif not manifest or not isinstance(manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    split = lm.generate_lifelong_split(seed=20261229, items_per_family=items_per_family)
    base = lm.evaluate_lifelong_split(
        split,
        seeds=[int(s) for s in seeds],
        source_commit=source_commit,
        model_manifest=manifest,
    )
    resource_modes = benchmark_modes(split, repeats=repeats)
    scaling_rows = [scaling_row(int(n), repeats=scaling_repeats) for n in scaling_events]
    accuracy_metrics = copy.deepcopy(base["metrics"])
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "pilot_schema": LIFELONG_PILOT_SCHEMA,
        "study_id": "U5-LIFELONG-MEMORY",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": copy.deepcopy(base["split"]),
        "model_manifest": copy.deepcopy(manifest),
        "seeds": [int(s) for s in seeds],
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
            "method": "Wilson 95% CI per accuracy row; timing rows report sample median/p95 across repeats without CI",
            "note": "single-device CPU wall-clock and tracemalloc peaks are noisy; synthetic string leak scan is not cryptographic",
        },
        "deviations": [],
        "artifacts": [
            "bench/lifelong_memory_pilot.py",
            "bench/results/wave5_u5_lifelong_cpu_pilot_v1.json",
            "bench/LIFELONG_MEMORY_PILOT.md",
        ],
        "limits": (
            "Development-only pure-Python lifelong-memory resource pilot: deterministic synthetic events, "
            "no model embeddings, no physical RSS/energy/thermal claim, string-based leak scan, single "
            "device, no hidden split, and no confirmatory claim."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--items-per-family", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261229])
    parser.add_argument("--scaling-events", type=int, nargs="+", default=[100, 250, 500, 1000])
    parser.add_argument("--scaling-repeats", type=int, default=3)
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        items_per_family=args.items_per_family,
        repeats=args.repeats,
        seeds=args.seeds,
        scaling_events=args.scaling_events,
        scaling_repeats=args.scaling_repeats,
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
