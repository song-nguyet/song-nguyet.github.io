#!/usr/bin/env python3
"""Synthetic transport-contract pilot for DRAFT-BENCH-AGENT (stdlib only).

This exercises sender/receiver slot plumbing and controls with deterministic synthetic
fragments. It is not a model run, not a C15 splice, and not a protocol measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

try:
    from . import agent_harness as ah
    from . import agent_transport as at
    from .big_bets.validate_result import validate_result
except ImportError:  # script mode
    import agent_harness as ah
    import agent_transport as at
    from big_bets.validate_result import validate_result

SPLIT_ID = "bench-agent-synthetic-fragment-sum-v1"
DEFAULT_OUT = BENCH_DIR / "results" / "bench_agent_transport_contract_v1.json"
VALUES = ((1, 2, 4), (2, 3, 5), (1, 4, 6), (3, 5, 7), (2, 6, 8), (4, 5, 9))
CONDITIONS = (
    "text_relay_equivalent_synthetic",
    "latent_k1",
    "latent_bus_k3_exact",
    "latent_bus_k3_lossy_mean",
    "repeated_k1",
    "random_slots",
    "slot_shuffle",
    "no_sender",
)
DEVIATIONS = [
    "synthetic_transport_only",
    "no_real_model_splice",
    "contract_scaffold_not_protocol_measurement",
]
_VALUE_RE = re.compile(r"value=(-?\d+)")


def synthetic_split() -> Dict[str, Any]:
    items = []
    for idx, values in enumerate(VALUES):
        fragments = [
            {"id": f"syn-{idx}-frag-{j}", "text": f"value={value}"}
            for j, value in enumerate(values)
        ]
        items.append({
            "id": f"syn-{idx}",
            "fragments": fragments,
            "query": "sum all fragment values; return JSON {\"value\": total}",
            "answer": sum(values),
        })
    return {
        "schema": "bench-agent.synthetic-transport-split.v1",
        "split_id": SPLIT_ID,
        "version": "0.1-synthetic",
        "status": "synthetic_transport_only",
        "items": items,
    }


def synthetic_split_hash() -> str:
    raw = json.dumps(synthetic_split(), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _split_slot_bytes(slot_bytes: bytes) -> list[list[float]]:
    if len(slot_bytes) % at.SLOT_BYTES != 0:
        raise ValueError("wire bytes must be a multiple of slot size")
    return [
        at.decode_slot(slot_bytes[offset:offset + at.SLOT_BYTES])
        for offset in range(0, len(slot_bytes), at.SLOT_BYTES)
    ]


class SyntheticSender:
    """Prompt-only synthetic sender: consumes one fragment text, never task spec/answer."""

    def encode_fragment(self, fragment_text: str, fragment_index: int, seed: int = 0) -> list[float]:
        match = _VALUE_RE.search(str(fragment_text))
        if not match:
            raise ValueError("fragment text must contain value=<integer>")
        return [float(int(match.group(1))), float(fragment_index), float(seed), 1.0]


class ExactSyntheticReceiver:
    """Synthetic receiver: decodes only query + concatenated slot bytes."""

    def decode_answer(self, query: str, slot_bytes: bytes) -> Dict[str, Any]:
        if not str(query).startswith("sum"):
            raise ValueError("unsupported synthetic query")
        rows = _split_slot_bytes(slot_bytes)
        return {"value": int(round(sum(row[0] for row in rows)))}


class LossySyntheticReceiver:
    """Deliberately lossy synthetic receiver: mean of slot first coordinates."""

    def decode_answer(self, query: str, slot_bytes: bytes) -> Dict[str, Any]:
        if not str(query).startswith("sum"):
            raise ValueError("unsupported synthetic query")
        rows = _split_slot_bytes(slot_bytes)
        if not rows:
            return {"value": 0}
        return {"value": int(round(sum(row[0] for row in rows) / len(rows)))}


def _text_sum(item: Mapping[str, Any]) -> int:
    total = 0
    for fragment in item["fragments"]:
        match = _VALUE_RE.search(str(fragment["text"]))
        if not match:
            raise ValueError("fragment text must contain value=<integer>")
        total += int(match.group(1))
    return total


def _usage(condition: str, items: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    if condition == "text_relay_equivalent_synthetic":
        per_item = [sum(len(str(fragment["text"]).encode("utf-8")) for fragment in item["fragments"]) for item in items]
        mean_bytes = int(round(sum(per_item) / len(per_item))) if per_item else 0
        return at.latent_usage("text_relay", payload_budget_bytes=mean_bytes)
    if condition == "latent_k1":
        return at.latent_usage("latent_k1")
    if condition == "no_sender":
        return at.latent_usage("no_sender")
    return at.latent_usage("latent_bus_k3")


def _run_condition(condition: str, item: Mapping[str, Any], seed: int) -> Dict[str, Any]:
    sender = SyntheticSender()
    exact = ExactSyntheticReceiver()
    query = str(item["query"])
    fragments = list(item["fragments"])
    if condition == "text_relay_equivalent_synthetic":
        return {"value": _text_sum(item)}
    if condition == "latent_k1":
        slot = sender.encode_fragment(str(fragments[0]["text"]), 0, seed)
        return exact.decode_answer(query, at.encode_slot(slot))
    slots = [
        sender.encode_fragment(str(fragment["text"]), idx, seed)
        for idx, fragment in enumerate(fragments)
    ]
    if condition == "latent_bus_k3_exact":
        return exact.decode_answer(query, at.encode_slots(slots))
    if condition == "latent_bus_k3_lossy_mean":
        return LossySyntheticReceiver().decode_answer(query, at.encode_slots(slots))
    if condition == "repeated_k1":
        repeated = at.repeated_k1_slots(slots, 3)
        return exact.decode_answer(query, at.encode_slots(repeated))
    if condition == "random_slots":
        random_slots = at.random_slots(3, seed=seed)
        return exact.decode_answer(query, at.encode_slots(random_slots))
    if condition == "slot_shuffle":
        shuffled = at.shuffle_slots(slots, seed=seed)
        return exact.decode_answer(query, at.encode_slots(shuffled))
    if condition == "no_sender":
        return exact.decode_answer(query, b"")
    raise ValueError(f"unknown synthetic condition {condition!r}")


def build_report(*, source_commit: str, seeds: Sequence[int] = (0,)) -> Dict[str, Any]:
    split = synthetic_split()
    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")
    rows = []
    aggregate: Dict[str, Dict[str, Any]] = {}
    for condition in CONDITIONS:
        usage = _usage(condition, split["items"])
        for seed in seed_list:
            successes = 0
            for item in split["items"]:
                answer = _run_condition(condition, item, seed)
                if answer == {"value": int(item["answer"])}:
                    successes += 1
            n = len(split["items"])
            row = {
                "family": "synthetic_fragment_sum",
                "mode": condition,
                "seed": seed,
                "n_items": n,
                "successes": successes,
                "success_rate": successes / n,
                "ci95": ah.wilson_ci95(successes, n),
                "mean_usage": {key: float(value) for key, value in usage.items()},
                "budget_failures": 0,
            }
            rows.append(row)
            agg = aggregate.setdefault(condition, {"successes": 0, "n": 0, "budget_failures": 0})
            agg["successes"] += successes
            agg["n"] += n
    for agg in aggregate.values():
        agg["success_rate"] = agg["successes"] / agg["n"]
        agg["ci95"] = ah.wilson_ci95(agg["successes"], agg["n"])
    report = {
        "schema_version": ah.RESULT_ENVELOPE_SCHEMA,
        "study_id": "DRAFT-BENCH-AGENT",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {"split_id": SPLIT_ID, "split_sha256": synthetic_split_hash()},
        "model_manifest": {
            "id": "synthetic-transport-contract",
            "revision": "scaffold-only",
            "runtime": "stdlib-synthetic",
        },
        "seeds": seed_list,
        "metrics": {
            "row_count": len(rows),
            "rows": rows,
            "aggregate": aggregate,
        },
        "uncertainties": {
            "method": "deterministic synthetic sender/receiver over 6 fragment-sum items per condition; Wilson 95% CI",
            "note": "contract scaffold only; synthetic slots, not a model or protocol measurement",
        },
        "deviations": list(DEVIATIONS),
        "artifacts": [
            "bench/agent_transport.py",
            "bench/agent_transport_pilot.py",
        ],
        "limits": (
            "Development-only synthetic transport scaffold: not a model run, not a protocol measurement, "
            "not a latent-bus result, no real splice, no hidden split, and no confirmatory claim."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }
    errors = validate_result(report)
    if errors:
        raise ValueError(f"invalid synthetic transport report: {errors}")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    report = build_report(source_commit=args.source_commit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(json.dumps({"out": str(args.out), "aggregate": report["metrics"]["aggregate"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
