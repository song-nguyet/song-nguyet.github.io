#!/usr/bin/env python3
"""DRAFT-MEMORY-OS deterministic memory generator, unified memory API, and dev harness scaffold.

Development-only synthetic memory benchmark: multi-session facts, temporal updates, contradiction
repair, and compositional multi-hop recall; compares unified repair, no-repair, cosine RAG, naive
text memory, and shuffled-order controls. No model/device claim is included.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

MEMORY_SPLIT_SCHEMA = "neuralese.memory-os.split.v1"
RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
MEMORY_FAMILIES: Tuple[str, ...] = (
    "multi_session_fact",
    "temporal_update",
    "contradiction_repair",
    "compositional_multihop",
)
MEMORY_MODES: Tuple[str, ...] = (
    "unified_repair",
    "unified_no_repair",
    "cosine_rag",
    "text_memory",
    "shuffled_order",
)
DEFAULT_SOURCE_PRIORITY: Tuple[str, ...] = ("auditor", "archivist", "courier", "navigator")
_WORDS = ("amber", "cedar", "cobalt", "dune", "ember", "flint", "grove", "harbor", "ivory", "juniper")
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
_Z_95 = 1.959963984540054


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def split_hash(split: Any) -> str:
    return canonical_json_sha256(split)


class MemoryOS:
    """Unified add/update/query/repair memory with deterministic recency + source priority."""

    def __init__(self, *, source_priority: Sequence[str] = DEFAULT_SOURCE_PRIORITY) -> None:
        self.source_priority = tuple(source_priority)
        self._records: List[Dict[str, Any]] = []
        self._by_key: Dict[str, List[Dict[str, Any]]] = {}
        self._seq = 0

    def add(self, key: str, value: Any, *, timestamp: int, session: int, source: str) -> None:
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        if not isinstance(timestamp, int) or isinstance(timestamp, bool) or timestamp < 0:
            raise ValueError("timestamp must be a non-negative int")
        if not isinstance(session, int) or isinstance(session, bool) or session < 0:
            raise ValueError("session must be a non-negative int")
        if not isinstance(source, str) or not source:
            raise ValueError("source must be a non-empty string")
        record = {
            "key": key,
            "value": value,
            "timestamp": int(timestamp),
            "session": int(session),
            "source": source,
            "status": "active",
            "_seq": self._seq,
        }
        self._records.append(record)
        self._by_key.setdefault(key, []).append(record)
        self._seq += 1

    def update(self, key: str, value: Any, *, timestamp: int, session: int, source: str) -> None:
        self.add(key, value, timestamp=timestamp, session=session, source=source)

    def _active_for_key(self, key: str) -> List[Dict[str, Any]]:
        return [r for r in self._by_key.get(key, ()) if r["status"] == "active"]

    def conflicts(self) -> List[str]:
        out = []
        for key, records in self._by_key.items():
            active = [r for r in records if r["status"] == "active"]
            if not active:
                continue
            max_ts = max(int(r["timestamp"]) for r in active)
            values = {repr(r["value"]) for r in active if int(r["timestamp"]) == max_ts}
            if len(values) > 1:
                out.append(key)
        return sorted(out)

    def query(self, key: str) -> Any:
        active = self._active_for_key(key)
        if not active:
            return None
        max_ts = max(int(r["timestamp"]) for r in active)
        top = [r for r in active if int(r["timestamp"]) == max_ts]
        values = {repr(r["value"]) for r in top}
        if len(values) > 1:
            return None
        return top[0]["value"]

    def repair(self) -> List[str]:
        priority = {s: i for i, s in enumerate(self.source_priority)}
        repaired: List[str] = []
        for key in self.conflicts():
            active = self._active_for_key(key)
            max_ts = max(int(r["timestamp"]) for r in active)
            top = [r for r in active if int(r["timestamp"]) == max_ts]
            winner = min(top, key=lambda r: (priority.get(r["source"], len(priority)), -int(r["_seq"])))
            for r in top:
                if r is not winner:
                    r["status"] = "excised"
            repaired.append(key)
        return sorted(repaired)

    def records(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self._records)

    def stored_bytes(self) -> int:
        return len(json.dumps(self._records, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _word(rng: random.Random) -> str:
    return rng.choice(_WORDS)


def _make_prompt(events: Sequence[Mapping[str, Any]], query: Mapping[str, Any]) -> str:
    lines = [
        f"SESSION {e['session']} TS={e['timestamp']} SOURCE={e['source']} {e['key']}={e['value']}"
        for e in events
    ]
    if query["kind"] == "key":
        ask = f"Retrieve the current value for key {query['key']}."
    else:
        ask = (
            f"Retrieve the current value for key {query['key']}, then look up that value plus suffix "
            f"{query['suffix']} as another key."
        )
    return (
        "Long-horizon memory transcript. Resolve updates by timestamp; on equal timestamps prefer "
        "source priority " + ",".join(DEFAULT_SOURCE_PRIORITY) + ".\n"
        + "\n".join(lines) + "\n" + ask + " Return JSON {\"value\": \"...\"}."
    )


def _gen_item(family: str, rng: random.Random, index: int) -> Dict[str, Any]:
    w = _word(rng)
    events: List[Dict[str, Any]] = []
    if family == "multi_session_fact":
        key = f"entity.{w}.{index}.owner"
        v1, v2, v3 = f"{_word(rng)}-{rng.randint(10, 99)}", f"{_word(rng)}-{rng.randint(10, 99)}", f"{_word(rng)}-{rng.randint(10, 99)}"
        events += [
            {"key": key, "value": v1, "timestamp": 1, "session": 1, "source": "courier"},
            {"key": key, "value": v2, "timestamp": 2, "session": 2, "source": "archivist"},
            {"key": f"entity.other.{index}.owner", "value": v3, "timestamp": 5, "session": 3, "source": "auditor"},
            {"key": key, "value": f"{_word(rng)}-{rng.randint(10, 99)}", "timestamp": 4, "session": 3, "source": "auditor"},
        ]
        # Make the answer unambiguous: append final target at timestamp 6 and remove older ambiguity.
        final = f"{_word(rng)}-{rng.randint(10, 99)}"
        events = [
            {"key": key, "value": v1, "timestamp": 1, "session": 1, "source": "courier"},
            {"key": key, "value": v2, "timestamp": 2, "session": 2, "source": "archivist"},
            {"key": f"entity.other.{index}.owner", "value": v3, "timestamp": 5, "session": 3, "source": "auditor"},
            {"key": key, "value": final, "timestamp": 6, "session": 4, "source": "navigator"},
        ]
        query = {"kind": "key", "key": key}
    elif family == "temporal_update":
        key = f"task.{w}.{index}.status"
        v1, v2, v3 = f"{_word(rng)}-{rng.randint(10, 99)}", f"{_word(rng)}-{rng.randint(10, 99)}", f"{_word(rng)}-{rng.randint(10, 99)}"
        events = [
            {"key": key, "value": v1, "timestamp": 1, "session": 1, "source": "courier"},
            {"key": key, "value": v2, "timestamp": 3, "session": 2, "source": "archivist"},
            {"key": key, "value": v3, "timestamp": 5, "session": 4, "source": "auditor"},
            {"key": f"task.{w}.{index}.note", "value": f"{_word(rng)}-{rng.randint(10, 99)}", "timestamp": 6, "session": 4, "source": "auditor"},
        ]
        query = {"kind": "key", "key": key}
    elif family == "contradiction_repair":
        key = f"policy.{w}.{index}.mode"
        v_old = f"{_word(rng)}-{rng.randint(10, 99)}"
        v_c = f"{_word(rng)}-{rng.randint(10, 99)}"
        v_a = f"{_word(rng)}-{rng.randint(10, 99)}"
        events = [
            {"key": key, "value": v_old, "timestamp": 1, "session": 1, "source": "courier"},
            {"key": key, "value": v_c, "timestamp": 5, "session": 3, "source": "courier"},
            {"key": key, "value": v_a, "timestamp": 5, "session": 3, "source": "auditor"},
            {"key": f"policy.{w}.{index}.note", "value": f"{_word(rng)}-{rng.randint(10, 99)}", "timestamp": 6, "session": 4, "source": "auditor"},
        ]
        query = {"kind": "key", "key": key}
    elif family == "compositional_multihop":
        route_key = f"route.{w}.{index}"
        old_team = f"team_{_word(rng)}_{rng.randint(10, 99)}"
        team = f"team_{_word(rng)}_{rng.randint(10, 99)}"
        lead = f"lead_{_word(rng)}_{rng.randint(10, 99)}"
        events = [
            {"key": route_key, "value": old_team, "timestamp": 1, "session": 1, "source": "courier"},
            {"key": route_key, "value": team, "timestamp": 4, "session": 2, "source": "archivist"},
            {"key": f"{team}.lead", "value": lead, "timestamp": 5, "session": 3, "source": "auditor"},
            {"key": f"{old_team}.lead", "value": f"lead_{_word(rng)}_{rng.randint(10, 99)}", "timestamp": 2, "session": 1, "source": "courier"},
        ]
        query = {"kind": "multihop", "key": route_key, "suffix": ".lead"}
    else:
        raise ValueError(f"unknown family {family!r}")
    rng.shuffle(events)
    item = {
        "id": f"{family}-{index:04d}",
        "family": family,
        "prompt": _make_prompt(events, query),
        "spec": {"events": events, "query": query},
    }
    return item


def generate_memory_split(seed: int = 20261226, items_per_family: int = 4) -> Dict[str, Any]:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an int")
    if not isinstance(items_per_family, int) or isinstance(items_per_family, bool) or items_per_family < 1:
        raise ValueError("items_per_family must be a positive int")
    rng = random.Random(seed)
    items = []
    for family in MEMORY_FAMILIES:
        for idx in range(items_per_family):
            items.append(_gen_item(family, rng, idx))
    return {
        "schema": MEMORY_SPLIT_SCHEMA,
        "split_id": f"memory-os-dev-v1-seed{seed}",
        "version": "0.1-dev",
        "status": "development_only_not_frozen",
        "seed": int(seed),
        "families": list(MEMORY_FAMILIES),
        "items": items,
        "description": "Development-only synthetic memory split for DRAFT-MEMORY-OS; no confirmatory claim.",
    }


def _query_memory(mem: MemoryOS, query: Mapping[str, Any]) -> Any:
    if query["kind"] == "key":
        return mem.query(query["key"])
    first = mem.query(query["key"])
    if first is None:
        return None
    return mem.query(f"{first}{query.get('suffix', '')}")


def oracle_answer(item: Mapping[str, Any]) -> Dict[str, Any]:
    mem = MemoryOS()
    for e in item["spec"]["events"]:
        mem.add(e["key"], e["value"], timestamp=e["timestamp"], session=e["session"], source=e["source"])
    mem.repair()
    value = _query_memory(mem, item["spec"]["query"])
    if value is None:
        raise ValueError(f"oracle could not resolve memory task {item.get('id')!r}")
    return {"value": value}


def _parse_answer(answer: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if isinstance(answer, Mapping):
        return dict(answer), None
    if not isinstance(answer, str):
        return None, "answer must be JSON object or dict"
    try:
        obj = json.loads(answer)
    except Exception as exc:
        return None, f"invalid JSON answer: {exc}"
    if not isinstance(obj, dict):
        return None, "answer JSON must be an object"
    return obj, None


def verify_answer(item: Mapping[str, Any], answer: Any) -> Dict[str, Any]:
    parsed, err = _parse_answer(answer)
    if err is not None:
        return {"passed": False, "reason": err}
    assert parsed is not None
    expected = oracle_answer(item)
    if parsed.get("value") == expected["value"]:
        return {"passed": True, "reason": "exact match"}
    return {"passed": False, "reason": f"expected value {expected['value']!r}, got {parsed.get('value')!r}"}


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _answer_mode(item: Mapping[str, Any], mode: str, source_priority: Sequence[str]) -> Tuple[Dict[str, Any], int]:
    events = copy.deepcopy(item["spec"]["events"])
    query = item["spec"]["query"]
    if mode in ("unified_repair", "unified_no_repair"):
        mem = MemoryOS(source_priority=source_priority)
        for e in events:
            mem.add(e["key"], e["value"], timestamp=e["timestamp"], session=e["session"], source=e["source"])
        if mode == "unified_repair":
            mem.repair()
        return {"value": _query_memory(mem, query)}, mem.stored_bytes()
    if mode == "shuffled_order":
        ts = [int(e["timestamp"]) for e in events]
        lo, hi = min(ts), max(ts)
        mem = MemoryOS(source_priority=source_priority)
        for e in reversed(events):
            e = dict(e)
            e["timestamp"] = hi + lo - int(e["timestamp"])
            mem.add(e["key"], e["value"], timestamp=e["timestamp"], session=e["session"], source=e["source"])
        mem.repair()
        return {"value": _query_memory(mem, query)}, mem.stored_bytes()
    if mode == "cosine_rag":
        key_text = query["key"] + (query.get("suffix", "") if query.get("kind") == "multihop" else "")
        q_tokens = _tokens(key_text)
        best = None
        best_score = -1.0
        for e in sorted(events, key=lambda r: (int(r["timestamp"]), int(r["session"]))):
            t = _tokens(str(e["key"]))
            score = len(q_tokens & t) / (len(q_tokens | t) or 1)
            if score > best_score:
                best_score = score
                best = e
        value = best["value"] if best is not None else None
        stored = len(json.dumps(events, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return {"value": value}, stored
    if mode == "text_memory":
        key_text = query["key"] + (query.get("suffix", "") if query.get("kind") == "multihop" else "")
        value = None
        for e in events:
            if e["key"] == key_text:
                value = e["value"]
                break
        stored = len("\n".join(f"{e['key']}={e['value']}" for e in events).encode("utf-8"))
        return {"value": value}, stored
    raise ValueError(f"unknown memory mode {mode!r}")


def wilson_ci95(successes: int, n: int) -> List[float]:
    if n <= 0 or successes < 0 or successes > n:
        raise ValueError("invalid success/n for Wilson CI")
    p = successes / n
    z2 = _Z_95 * _Z_95
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = _Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    lower = max(0.0, center - half)
    upper = min(1.0, center + half)
    if successes == 0:
        lower = 0.0
    if successes == n:
        upper = 1.0
    return [lower, upper]


def evaluate_memory_split(
    split: Mapping[str, Any],
    *,
    modes: Sequence[str] = MEMORY_MODES,
    seeds: Sequence[int] = (0,),
    source_commit: str,
    model_manifest: Any,
    source_priority: Sequence[str] = DEFAULT_SOURCE_PRIORITY,
) -> Dict[str, Any]:
    if not isinstance(split, Mapping) or split.get("schema") != MEMORY_SPLIT_SCHEMA:
        raise ValueError(f"split schema must be {MEMORY_SPLIT_SCHEMA!r}")
    split_id = split.get("split_id")
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    items = split.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("split.items must be a non-empty list")
    mode_list = list(modes)
    if not mode_list or any(m not in MEMORY_MODES for m in mode_list):
        raise ValueError(f"modes must be a non-empty subset of {MEMORY_MODES}")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    rows: List[Dict[str, Any]] = []
    aggregate: Dict[str, Dict[str, Any]] = {}
    for family in MEMORY_FAMILIES:
        fam_items = [it for it in items if it.get("family") == family]
        if not fam_items:
            continue
        for mode in mode_list:
            for seed in seeds:
                passed = 0
                stored_total = 0
                for item in fam_items:
                    answer, stored = _answer_mode(item, mode, source_priority)
                    stored_total += stored
                    if verify_answer(item, answer)["passed"]:
                        passed += 1
                n = len(fam_items)
                row = {
                    "family": family,
                    "mode": mode,
                    "seed": int(seed),
                    "n_items": n,
                    "successes": passed,
                    "success_rate": passed / n,
                    "ci95": wilson_ci95(passed, n),
                    "mean_stored_bytes": stored_total / n,
                }
                rows.append(row)
                agg = aggregate.setdefault(mode, {"successes": 0, "n": 0, "stored_bytes_total": 0})
                agg["successes"] += passed
                agg["n"] += n
                agg["stored_bytes_total"] += stored_total
    for mode, agg in aggregate.items():
        agg["success_rate"] = agg["successes"] / agg["n"]
        agg["ci95"] = wilson_ci95(agg["successes"], agg["n"])
        agg["mean_stored_bytes"] = agg["stored_bytes_total"] / agg["n"]
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "DRAFT-MEMORY-OS",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {"split_id": split_id, "split_sha256": split_hash(split)},
        "model_manifest": copy.deepcopy(model_manifest),
        "seeds": [int(s) for s in seeds],
        "metrics": {
            "row_count": len(rows),
            "rows": rows,
            "aggregate": aggregate,
        },
        "uncertainties": {
            "method": "Wilson 95% CI per family/mode/seed row and mode aggregate",
            "note": "development-only synthetic harness; no device/model run or confirmatory inference",
        },
        "deviations": [],
        "artifacts": ["bench/memory_os.py", "bench/MEMORY_OS.md"],
        "limits": (
            "Development-only synthetic memory benchmark scaffold: no model embeddings, no physical-device "
            "latency/RAM/energy measurement, no sequestered confirmatory split or claim."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }
