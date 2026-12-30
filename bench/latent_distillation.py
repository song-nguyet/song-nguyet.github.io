#!/usr/bin/env python3
"""U9 Latent Distillation / Recurrent Latent Reasoning development scaffold.

Deterministic composition tasks with multi-step operation traces: full latent trace succeeds,
shallow one-step latent, input-only final, and no-trace controls fail. Development-only; no model
training, no real latent distillation run, and no confirmatory claim.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

DISTILLATION_SPLIT_SCHEMA = "neuralese.latent-distillation.split.v1"
RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
DISTILLATION_FAMILIES: Tuple[str, ...] = ("deep_chain", "state_toggle", "mixed_hop")
DISTILLATION_MODES: Tuple[str, ...] = ("latent_trace", "shallow_latent", "final_only", "no_trace")
_Z_95 = 1.959963984540054
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def split_hash(split: Any) -> str:
    return canonical_json_sha256(split)


def apply_ops(value: int, ops: Sequence[Sequence[Any]]) -> int:
    x = int(value)
    for op in ops:
        kind = op[0]
        if kind == "add":
            x += int(op[1])
        elif kind == "sub":
            x -= int(op[1])
        elif kind == "mul":
            x *= int(op[1])
        elif kind == "neg":
            x = -x
        else:
            raise ValueError(f"unknown op {kind!r}")
    return int(x)


def _make_item(family: str, rng: random.Random, idx: int) -> Dict[str, Any]:
    x = rng.randint(1, 7)
    if family == "deep_chain":
        ops = [["add", rng.randint(1, 5)], ["mul", rng.randint(2, 3)]]
    elif family == "state_toggle":
        ops = [["mul", rng.randint(2, 3)], ["add", rng.randint(1, 5)]]
    elif family == "mixed_hop":
        ops = [["add", rng.randint(1, 4)], ["mul", rng.randint(2, 3)], ["add", rng.randint(1, 3)]]
    else:
        raise ValueError(f"unknown family {family!r}")
    shallow = apply_ops(x, ops[:1])
    full = apply_ops(x, ops)
    if shallow == full:
        # Ensure the shallow control is genuinely different.
        ops[-1][1] = int(ops[-1][1]) + 1
        full = apply_ops(x, ops)
    return {
        "id": f"{family}-{idx:04d}",
        "family": family,
        "prompt": f"Apply the operation trace {ops} to input {x}. Return JSON {{\"value\": int}}.",
        "spec": {"input": x, "ops": ops},
    }


def generate_distillation_split(seed: int = 20261229, items_per_family: int = 2) -> Dict[str, Any]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    if isinstance(items_per_family, bool) or not isinstance(items_per_family, int) or items_per_family < 1:
        raise ValueError("items_per_family must be a positive int")
    rng = random.Random(seed)
    items = []
    for family in DISTILLATION_FAMILIES:
        for idx in range(items_per_family):
            items.append(_make_item(family, rng, idx))
    return {
        "schema": DISTILLATION_SPLIT_SCHEMA,
        "split_id": f"latent-distillation-dev-v1-seed{seed}",
        "version": "0.1-dev",
        "status": "development_only_not_frozen",
        "seed": int(seed),
        "families": list(DISTILLATION_FAMILIES),
        "items": items,
        "description": "Development-only synthetic latent distillation/recurrent reasoning split; no model claim.",
    }


def oracle_answer(item: Mapping[str, Any]) -> Dict[str, Any]:
    spec = item["spec"]
    return {"value": apply_ops(spec["input"], spec["ops"])}


def _parse_answer(answer: Any) -> Tuple[Optional[Mapping[str, Any]], Optional[str]]:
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


def _answer_mode(item: Mapping[str, Any], mode: str) -> Dict[str, Any]:
    spec = item["spec"]
    if mode == "latent_trace":
        return {"value": apply_ops(spec["input"], spec["ops"])}
    if mode == "shallow_latent":
        return {"value": apply_ops(spec["input"], spec["ops"][:1])}
    if mode == "final_only":
        return {"value": int(spec["input"])}
    if mode == "no_trace":
        return {"abstain": True}
    raise ValueError(f"unknown mode {mode!r}")


def wilson_ci95(successes: int, n: int) -> List[float]:
    p = successes / n
    z2 = _Z_95 * _Z_95
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = _Z_95 * math.sqrt((p * (1 - p) + z2 / (4 * n)) / n) / denom
    lower = max(0.0, center - half)
    upper = min(1.0, center + half)
    if successes == 0:
        lower = 0.0
    if successes == n:
        upper = 1.0
    return [lower, upper]


def evaluate_distillation(
    split: Mapping[str, Any],
    *,
    modes: Sequence[str] = DISTILLATION_MODES,
    seeds: Sequence[int] = (0,),
    source_commit: str,
    model_manifest: Any,
) -> Dict[str, Any]:
    if not isinstance(split, Mapping) or split.get("schema") != DISTILLATION_SPLIT_SCHEMA:
        raise ValueError(f"split schema must be {DISTILLATION_SPLIT_SCHEMA!r}")
    split_id = split.get("split_id")
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    items = split.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("split.items must be a non-empty list")
    mode_list = list(modes)
    if not mode_list or any(m not in DISTILLATION_MODES for m in mode_list):
        raise ValueError(f"modes must be a non-empty subset of {DISTILLATION_MODES}")
    if len(set(mode_list)) != len(mode_list):
        raise ValueError("modes must be unique")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    rows = []
    aggregate = {}
    for family in DISTILLATION_FAMILIES:
        fam_items = [it for it in items if it.get("family") == family]
        if not fam_items:
            continue
        for mode in mode_list:
            for seed in seeds:
                passed = sum(1 for item in fam_items if verify_answer(item, _answer_mode(item, mode))["passed"])
                n = len(fam_items)
                rows.append({
                    "family": family,
                    "mode": mode,
                    "seed": int(seed),
                    "n_items": n,
                    "successes": passed,
                    "success_rate": passed / n,
                    "ci95": wilson_ci95(passed, n),
                })
                agg = aggregate.setdefault(mode, {"successes": 0, "n": 0})
                agg["successes"] += passed
                agg["n"] += n
    for mode, agg in aggregate.items():
        agg["success_rate"] = agg["successes"] / agg["n"]
        agg["ci95"] = wilson_ci95(agg["successes"], agg["n"])
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "U9-LATENT-DISTILLATION",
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
            "method": "Wilson 95% CI per family/mode/seed success row and mode aggregate",
            "note": "development-only synthetic operation-trace harness; no model training or latent teacher run",
        },
        "deviations": [],
        "artifacts": ["bench/latent_distillation.py", "bench/LATENT_DISTILLATION.md"],
        "limits": (
            "Development-only synthetic latent-distillation scaffold: operation traces are deterministic "
            "symbolic controls, not a neural latent distillation claim; no hidden split or confirmatory claim."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }
