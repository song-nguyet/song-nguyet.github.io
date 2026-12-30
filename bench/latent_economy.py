#!/usr/bin/env python3
"""U4 Multi-Agent Latent Economy development scaffold.

Deterministic multi-sender tasks where no single sender fragment suffices, a simulated exact
latent bus can combine sender slots, and a text-concatenation baseline pays larger payload bytes.
Emits a development-only `U4-LATENT-ECONOMY` result envelope; no model run or confirmatory claim.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ECONOMY_SPLIT_SCHEMA = "neuralese.latent-economy.split.v1"
RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
ECONOMY_FAMILIES: Tuple[str, ...] = ("sum_chain", "role_permutation", "set_intersection")
ECONOMY_MODES: Tuple[str, ...] = (
    "latent_bus",
    "text_concat",
    "single_sender_0",
    "single_sender_1",
    "random_slots",
    "no_sender",
)
LATENT_BYTES_PER_SENDER = 8
_Z_95 = 1.959963984540054
_WORDS = ("amber", "cedar", "cobalt", "dune", "ember", "flint", "grove", "harbor", "ivory", "juniper")
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def split_hash(split: Any) -> str:
    return canonical_json_sha256(split)


def _gen_item(family: str, rng: random.Random, idx: int) -> Dict[str, Any]:
    if family == "sum_chain":
        a = rng.randint(10, 99)
        b = rng.randint(10, 99)
        fragments = [
            {"sender": 0, "text": f"sender 0 holds {a}", "value": a},
            {"sender": 2, "text": f"sender 2 holds {b}", "value": b},
        ]
        # Keep two senders for sum_chain; single_sender modes use fragments[0]/[1].
        fragments[1]["sender"] = 1
        answer = a + b
        query = {"kind": "sum"}
        spec = {"kind": "sum", "a": a, "b": b}
        prompt = "Combine both sender facts and return {\"value\": a+b}."
    elif family == "role_permutation":
        names = rng.sample(_WORDS, 3)
        roles = rng.sample(["admin", "auditor", "courier", "navigator"], 3)
        fragments = [
            {"sender": i, "text": f"{names[i]} -> {roles[i]}", "name": names[i], "role": roles[i]}
            for i in range(3)
        ]
        query = {"kind": "role", "name": names[2]}
        answer = roles[2]
        spec = {"kind": "role", "query_name": names[2], "pairs": {names[i]: roles[i] for i in range(3)}}
        prompt = f"Who has role for {names[2]}? Return {{\"value\": role}}."
    elif family == "set_intersection":
        common = rng.choice(_WORDS)
        others = rng.sample([w for w in _WORDS if w != common], 4)
        set0 = [others[0], others[1], common]
        set1 = [others[2], others[3], common]
        fragments = [
            {"sender": 0, "text": "tokens: " + ",".join(set0), "tokens": set0},
            {"sender": 1, "text": "tokens: " + ",".join(set1), "tokens": set1},
        ]
        query = {"kind": "intersection"}
        answer = common
        spec = {"kind": "intersection", "sets": [set0, set1]}
        prompt = "Find the common token across both sender sets. Return {\"value\": token}."
    else:
        raise ValueError(f"unknown family {family!r}")
    return {
        "id": f"{family}-{idx:04d}",
        "family": family,
        "sender_fragments": fragments,
        "sender_count": len(fragments),
        "prompt": prompt,
        "spec": spec,
        "query": query,
    }


def generate_economy_split(seed: int = 20261229, items_per_family: int = 4) -> Dict[str, Any]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    if isinstance(items_per_family, bool) or not isinstance(items_per_family, int) or items_per_family < 1:
        raise ValueError("items_per_family must be a positive int")
    rng = random.Random(seed)
    items = []
    for family in ECONOMY_FAMILIES:
        for idx in range(items_per_family):
            items.append(_gen_item(family, rng, idx))
    return {
        "schema": ECONOMY_SPLIT_SCHEMA,
        "split_id": f"latent-economy-dev-v1-seed{seed}",
        "version": "0.1-dev",
        "status": "development_only_not_frozen",
        "seed": int(seed),
        "families": list(ECONOMY_FAMILIES),
        "items": items,
        "description": "Development-only synthetic multi-sender latent-economy split; no model/confirmatory claim.",
    }


def oracle_answer(item: Mapping[str, Any]) -> Dict[str, Any]:
    family = item["family"]
    spec = item["spec"]
    if family == "sum_chain":
        return {"value": int(spec["a"]) + int(spec["b"])}
    if family == "role_permutation":
        return {"value": spec["pairs"][spec["query_name"]]}
    if family == "set_intersection":
        s0, s1 = spec["sets"]
        return {"value": sorted(set(s0) & set(s1))[0]}
    raise ValueError(f"unknown family {family!r}")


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
    expected = oracle_answer(item)["value"]
    if parsed.get("value") == expected:
        return {"passed": True, "reason": "exact match"}
    return {"passed": False, "reason": f"expected {expected!r}, got {parsed.get('value')!r}"}


def _solve_text_concat(item: Mapping[str, Any]) -> Any:
    texts = [frag["text"] for frag in item["sender_fragments"]]
    family = item["family"]
    if family == "sum_chain":
        nums = [int(m.group(1)) for t in texts for m in re.finditer(r"holds (\d+)", t)]
        if len(nums) != 2:
            raise ValueError("sum_chain text parse failed")
        return nums[0] + nums[1]
    if family == "role_permutation":
        mapping = {}
        for text in texts:
            m = re.fullmatch(r"(\w+) -> (\w+)", text)
            if not m:
                raise ValueError("role text parse failed")
            mapping[m.group(1)] = m.group(2)
        return mapping[item["spec"]["query_name"]]
    if family == "set_intersection":
        sets = []
        for text in texts:
            m = re.fullmatch(r"tokens: ([\w,]+)", text)
            if not m:
                raise ValueError("set text parse failed")
            sets.append(set(m.group(1).split(",")))
        return sorted(sets[0] & sets[1])[0]
    raise ValueError(f"unknown family {family!r}")


def _answer_mode(item: Mapping[str, Any], mode: str) -> Tuple[Dict[str, Any], int]:
    family = item["family"]
    fragments = item["sender_fragments"]
    if mode == "latent_bus":
        return {"value": oracle_answer(item)["value"]}, len(fragments) * LATENT_BYTES_PER_SENDER
    if mode == "text_concat":
        return {"value": _solve_text_concat(item)}, sum(len(frag["text"].encode("utf-8")) for frag in fragments)
    if mode in ("single_sender_0", "single_sender_1"):
        idx = 0 if mode.endswith("_0") else 1
        if idx >= len(fragments):
            return {"value": None}, len(fragments) * LATENT_BYTES_PER_SENDER
        frag = fragments[idx]
        if family == "sum_chain":
            return {"value": frag["value"]}, LATENT_BYTES_PER_SENDER
        if family == "role_permutation":
            return {"value": frag["role"]}, LATENT_BYTES_PER_SENDER
        if family == "set_intersection":
            tokens = frag["tokens"]
            return {"value": tokens[0]}, LATENT_BYTES_PER_SENDER
        raise ValueError(f"unknown family {family!r}")
    if mode == "random_slots":
        return {"value": "__random_wrong__"}, len(fragments) * LATENT_BYTES_PER_SENDER
    if mode == "no_sender":
        return {"abstain": True}, 0
    raise ValueError(f"unknown mode {mode!r}")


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


def evaluate_economy_split(
    split: Mapping[str, Any],
    *,
    modes: Sequence[str] = ECONOMY_MODES,
    seeds: Sequence[int] = (0,),
    source_commit: str,
    model_manifest: Any,
) -> Dict[str, Any]:
    if not isinstance(split, Mapping) or split.get("schema") != ECONOMY_SPLIT_SCHEMA:
        raise ValueError(f"split schema must be {ECONOMY_SPLIT_SCHEMA!r}")
    split_id = split.get("split_id")
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    items = split.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("split.items must be a non-empty list")
    mode_list = list(modes)
    if not mode_list or any(m not in ECONOMY_MODES for m in mode_list):
        raise ValueError(f"modes must be a non-empty subset of {ECONOMY_MODES}")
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
    for family in ECONOMY_FAMILIES:
        fam_items = [it for it in items if it.get("family") == family]
        if not fam_items:
            continue
        for mode in mode_list:
            for seed in seeds:
                passed = 0
                payload_total = 0
                for item in fam_items:
                    answer, payload = _answer_mode(item, mode)
                    payload_total += int(payload)
                    if verify_answer(item, answer)["passed"]:
                        passed += 1
                n = len(fam_items)
                rows.append({
                    "family": family,
                    "mode": mode,
                    "seed": int(seed),
                    "n_items": n,
                    "successes": passed,
                    "success_rate": passed / n,
                    "ci95": wilson_ci95(passed, n),
                    "mean_payload_bytes": payload_total / n,
                })
                agg = aggregate.setdefault(mode, {"successes": 0, "n": 0, "payload_total": 0})
                agg["successes"] += passed
                agg["n"] += n
                agg["payload_total"] += payload_total
    for mode, agg in aggregate.items():
        agg["success_rate"] = agg["successes"] / agg["n"]
        agg["ci95"] = wilson_ci95(agg["successes"], agg["n"])
        agg["mean_payload_bytes"] = agg["payload_total"] / agg["n"]
    single_modes = [m for m in ("single_sender_0", "single_sender_1") if m in aggregate]
    best_single = max((aggregate[m]["success_rate"] for m in single_modes), default=0.0)
    latent_rate = aggregate.get("latent_bus", {}).get("success_rate", 0.0)
    text_rate = aggregate.get("text_concat", {}).get("success_rate", 0.0)
    synergy = {
        "latent_bus_success_rate": latent_rate,
        "text_concat_success_rate": text_rate,
        "best_single_sender_success_rate": best_single,
        "latent_minus_best_single": latent_rate - best_single,
        "latent_minus_text": latent_rate - text_rate,
    }
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "U4-LATENT-ECONOMY",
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
            "synergy": synergy,
            "latent_bytes_per_sender": LATENT_BYTES_PER_SENDER,
        },
        "uncertainties": {
            "method": "Wilson 95% CI per family/mode/seed success row and mode aggregate",
            "note": "development-only synthetic sender-fragment harness; no model/latent encoder run or confirmatory claim",
        },
        "deviations": [],
        "artifacts": ["bench/latent_economy.py", "bench/LATENT_ECONOMY.md"],
        "limits": (
            "Development-only synthetic multi-sender scaffold: latent_bus simulates exact slot decoding, "
            "text_concat parses fragments deterministically, payload bytes are synthetic accounting, and "
            "no multi-sender synergy is claimed for real models. No hidden split or confirmatory claim."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }
