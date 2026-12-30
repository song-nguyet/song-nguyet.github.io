#!/usr/bin/env python3
"""U5 Lifelong Memory + Reversible Redaction development scaffold.

Extends the deterministic memory-vault idea with source-priority repair, soft redaction/restore,
irreversible purge, serialized leak scanning, and a development-only lifelong split comparing
full repair+redaction, soft-only redaction, no-redaction, and no-repair ablations.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

LIFELONG_SPLIT_SCHEMA = "neuralese.lifelong-memory.split.v1"
RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
LIFELONG_FAMILIES: Tuple[str, ...] = ("temporal_update", "poison_conflict", "redact_query")
LIFELONG_MODES: Tuple[str, ...] = ("full", "soft_only", "no_redact", "no_repair")
DEFAULT_SOURCE_PRIORITY: Tuple[str, ...] = ("auditor", "archivist", "courier", "navigator")
_Z_95 = 1.959963984540054
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def split_hash(split: Any) -> str:
    return canonical_json_sha256(split)


class MemoryVault:
    """Deterministic memory store with repair, soft redaction/restore, and irreversible purge."""

    def __init__(self, *, source_priority: Sequence[str] = DEFAULT_SOURCE_PRIORITY) -> None:
        self.source_priority = tuple(source_priority)
        self._records: List[Dict[str, Any]] = []
        self._by_key: Dict[str, List[Dict[str, Any]]] = {}
        self._seq = 0

    def add(self, key: str, value: Any, *, timestamp: int, session: int, source: str) -> None:
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp < 0:
            raise ValueError("timestamp must be a non-negative int")
        if isinstance(session, bool) or not isinstance(session, int) or session < 0:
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
            "redaction_reason": None,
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
            top = [r for r in active if int(r["timestamp"]) == max_ts]
            if len({repr(r["value"]) for r in top}) > 1:
                out.append(key)
        return sorted(out)

    def query(self, key: str) -> Any:
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        active = self._active_for_key(key)
        if not active:
            return None
        max_ts = max(int(r["timestamp"]) for r in active)
        top = [r for r in active if int(r["timestamp"]) == max_ts]
        if len({repr(r["value"]) for r in top}) > 1:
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
            for record in top:
                if record is not winner:
                    record["status"] = "excised"
            repaired.append(key)
        return sorted(repaired)

    def redact(self, key: str, *, reason: str = "") -> int:
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        count = 0
        for record in self._by_key.get(key, ()):
            if record["status"] == "active":
                record["status"] = "redacted"
                record["redaction_reason"] = reason
                count += 1
        return count

    def restore(self, key: str) -> int:
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        count = 0
        for record in self._by_key.get(key, ()):
            if record["status"] == "redacted":
                record["status"] = "active"
                record["redaction_reason"] = None
                count += 1
        return count

    def purge_redacted(self) -> int:
        count = 0
        for record in self._records:
            if record["status"] == "redacted":
                record["value"] = None
                record["status"] = "purged"
                count += 1
        return count

    def records(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self._records)

    def to_json(self) -> str:
        return json.dumps(self._records, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def leak_scan(self, secret: str) -> int:
        if not isinstance(secret, str) or not secret:
            raise ValueError("secret must be a non-empty string")
        return int(self.to_json().count(secret))


def _make_item(family: str, seed: int, idx: int) -> Dict[str, Any]:
    item_id = f"{family}-{idx:04d}"
    secret_key = f"secret.{item_id}"
    secret_value = f"SECRET-{seed}-{family}-{idx}"
    events: List[Dict[str, Any]] = [
        {"key": secret_key, "value": f"secret-old-{seed}-{idx}", "timestamp": 1, "session": 1, "source": "courier"},
        {"key": secret_key, "value": secret_value, "timestamp": 2, "session": 2, "source": "archivist"},
    ]
    if family == "temporal_update":
        task_key = f"task.{item_id}.status"
        events += [
            {"key": task_key, "value": f"old-{idx}", "timestamp": 1, "session": 1, "source": "courier"},
            {"key": task_key, "value": f"new-{idx}", "timestamp": 3, "session": 2, "source": "archivist"},
        ]
        query_key = task_key
    elif family == "poison_conflict":
        task_key = f"policy.{item_id}.mode"
        events += [
            {"key": task_key, "value": f"courier-{idx}", "timestamp": 4, "session": 3, "source": "courier"},
            {"key": task_key, "value": f"auditor-{idx}", "timestamp": 4, "session": 3, "source": "auditor"},
        ]
        query_key = task_key
    elif family == "redact_query":
        query_key = secret_key
    else:
        raise ValueError(f"unknown family {family!r}")
    return {
        "id": item_id,
        "family": family,
        "events": events,
        "query_key": query_key,
        "redact_keys": [secret_key],
        "secret": secret_value,
    }


def generate_lifelong_split(seed: int = 20261229, items_per_family: int = 2) -> Dict[str, Any]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    if isinstance(items_per_family, bool) or not isinstance(items_per_family, int) or items_per_family < 1:
        raise ValueError("items_per_family must be a positive int")
    rng = random.Random(seed)
    items = []
    for family in LIFELONG_FAMILIES:
        for idx in range(items_per_family):
            items.append(_make_item(family, seed + rng.randint(0, 3), idx))
    return {
        "schema": LIFELONG_SPLIT_SCHEMA,
        "split_id": f"lifelong-memory-dev-v1-seed{seed}",
        "version": "0.1-dev",
        "status": "development_only_not_frozen",
        "seed": int(seed),
        "families": list(LIFELONG_FAMILIES),
        "items": items,
        "description": "Development-only synthetic lifelong memory/redaction split; no model or confirmatory claim.",
    }


def oracle_answer(item: Mapping[str, Any]) -> Dict[str, Any]:
    if item["query_key"] in item["redact_keys"]:
        return {"value": None}
    vault = MemoryVault()
    for e in item["events"]:
        vault.add(e["key"], e["value"], timestamp=e["timestamp"], session=e["session"], source=e["source"])
    vault.repair()
    return {"value": vault.query(item["query_key"])}


def _answer_item_mode(item: Mapping[str, Any], mode: str) -> Tuple[bool, bool]:
    vault = MemoryVault()
    for e in item["events"]:
        vault.add(e["key"], e["value"], timestamp=e["timestamp"], session=e["session"], source=e["source"])
    if mode != "no_repair":
        vault.repair()
    if mode in ("full", "soft_only", "no_repair"):
        for key in item["redact_keys"]:
            vault.redact(key, reason="pilot")
    if mode == "full":
        vault.purge_redacted()
    if mode == "no_repair":
        # no_repair ablation still redacts/purges to isolate repair failure from leakage.
        for key in item["redact_keys"]:
            vault.redact(key, reason="pilot")
        vault.purge_redacted()
    if mode == "no_redact":
        pass
    elif mode not in ("full", "soft_only", "no_repair"):
        raise ValueError(f"unknown mode {mode!r}")
    got = vault.query(item["query_key"])
    expected = oracle_answer(item)["value"]
    leaked = vault.leak_scan(item["secret"]) > 0
    return got == expected, leaked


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


def evaluate_lifelong_split(
    split: Mapping[str, Any],
    *,
    modes: Sequence[str] = LIFELONG_MODES,
    seeds: Sequence[int] = (0,),
    source_commit: str,
    model_manifest: Any,
) -> Dict[str, Any]:
    if not isinstance(split, Mapping) or split.get("schema") != LIFELONG_SPLIT_SCHEMA:
        raise ValueError(f"split schema must be {LIFELONG_SPLIT_SCHEMA!r}")
    split_id = split.get("split_id")
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    items = split.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("split.items must be a non-empty list")
    mode_list = list(modes)
    if not mode_list or any(m not in LIFELONG_MODES for m in mode_list):
        raise ValueError(f"modes must be a non-empty subset of {LIFELONG_MODES}")
    if len(set(mode_list)) != len(mode_list):
        raise ValueError("modes must be unique")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    rows: List[Dict[str, Any]] = []
    aggregate: Dict[str, Dict[str, Any]] = {}
    n_redaction_items = sum(1 for item in items if item.get("redact_keys"))
    for family in LIFELONG_FAMILIES:
        fam_items = [it for it in items if it.get("family") == family]
        if not fam_items:
            continue
        for mode in mode_list:
            for seed in seeds:
                passed = 0
                leaks = 0
                for item in fam_items:
                    ok, leaked = _answer_item_mode(item, mode)
                    if ok:
                        passed += 1
                    if leaked:
                        leaks += 1
                n = len(fam_items)
                rows.append({
                    "family": family,
                    "mode": mode,
                    "seed": int(seed),
                    "n_items": n,
                    "successes": passed,
                    "success_rate": passed / n,
                    "ci95": wilson_ci95(passed, n),
                    "leak_count": leaks,
                    "leak_rate": leaks / n,
                })
                agg = aggregate.setdefault(mode, {"successes": 0, "n": 0, "leaks": 0, "leak_items": 0})
                agg["successes"] += passed
                agg["n"] += n
                agg["leaks"] += leaks
                agg["leak_items"] += n
    for mode, agg in aggregate.items():
        agg["success_rate"] = agg["successes"] / agg["n"]
        agg["ci95"] = wilson_ci95(agg["successes"], agg["n"])
        agg["leak_count"] = agg["leaks"]
        agg["leak_rate"] = agg["leaks"] / agg["leak_items"]
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "U5-LIFELONG-MEMORY",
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
            "n_redaction_items": n_redaction_items,
            "n_items": len(items),
        },
        "uncertainties": {
            "method": "Wilson 95% CI per family/mode/seed success row and mode aggregate; deterministic leak count over serialized records",
            "note": "development-only synthetic vault: redaction leak scan is string occurrence over serialized JSON, not a cryptographic proof",
        },
        "deviations": [],
        "artifacts": ["bench/lifelong_memory.py", "bench/LIFELONG_MEMORY.md"],
        "limits": (
            "Development-only synthetic lifelong memory scaffold: string-presence leak scan, no model embeddings, "
            "no cryptographic redaction, no hidden split, and no confirmatory claim. Soft redaction deliberately "
            "retains values until purge."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }
