#!/usr/bin/env python3
"""DRAFT-BENCH-AGENT deterministic task generator + development harness scaffold.

Four new synthetic task families, deterministic verifiers, mode/budget accounting, and a
`neuralese-big-bet-result-v1` envelope. No model training/downloads or confirmatory claims are
included; backends are pluggable and the harness labels every result development-only.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

AGENT_SPLIT_SCHEMA = "neuralese.bench-agent.split.v1"
RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
FAMILIES: Tuple[str, ...] = (
    "shared_memory_retrieval",
    "tool_role_handoff",
    "plan_repair",
    "conflicting_reconciliation",
)
MODES: Tuple[str, ...] = ("oracle", "text_relay", "latent_k1", "latent_bus_k3", "no_sender")
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
_Z_95 = 1.959963984540054
_ROLES = ("archivist", "courier", "auditor", "navigator")
_WORDS = (
    "amber", "cedar", "cobalt", "dune", "ember", "flint", "grove", "harbor",
    "ivory", "juniper", "kelp", "larch", "mica", "nectar", "opal", "pine",
)
_TOOL_BY_ACTION = {
    "fetch": "sensor_pull",
    "notify": "message_send",
    "audit": "ledger_check",
    "archive": "cold_store",
}
_PLAN_ACTIONS = (
    "load_config", "verify_input", "compile_bundle", "run_checks", "publish_artifact",
)


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    import hashlib
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def split_hash(split: Any) -> str:
    return canonical_json_sha256(split)


def _token(rng: random.Random) -> str:
    return f"{rng.choice(_WORDS)}-{rng.randint(10, 99)}"


def _gen_shared_memory(rng: random.Random, index: int) -> Dict[str, Any]:
    target_role = rng.choice(_ROLES)
    target_slot = rng.randint(1, 3)
    target_item = _token(rng)
    records = [{"role": target_role, "slot": target_slot, "item": target_item, "status": "current"}]
    current_pairs = {(target_role, target_slot)}
    while len(records) < 6:
        role = rng.choice(_ROLES)
        slot = rng.randint(1, 3)
        if (role, slot) in current_pairs or rng.random() < 0.45:
            records.append({"role": role, "slot": slot, "item": _token(rng), "status": "stale"})
        else:
            current_pairs.add((role, slot))
            records.append({"role": role, "slot": slot, "item": _token(rng), "status": "current"})
    rng.shuffle(records)
    lines = [
        f"MEMORY LEDGER {index}: role={r['role']} slot={r['slot']} item={r['item']} status={r['status']}"
        for r in records
    ]
    prompt = (
        "Shared-memory retrieval with distractors. Only records with status=current are valid; "
        "ignore stale records.\n" + "\n".join(lines) + "\n"
        f"Return a JSON object with keys role, slot, item for the current record held by "
        f"{target_role} in slot {target_slot}."
    )
    spec = {
        "target_role": target_role,
        "target_slot": target_slot,
        "records": records,
    }
    return {"id": f"shared_memory_retrieval-{index:04d}", "family": "shared_memory_retrieval",
            "prompt": prompt, "spec": spec}


def _gen_tool_handoff(rng: random.Random, index: int) -> Dict[str, Any]:
    action = rng.choice(list(_TOOL_BY_ACTION))
    receiver = rng.choice(_ROLES)
    sender = rng.choice([r for r in _ROLES if r != receiver])
    target_tool = _TOOL_BY_ACTION[action]
    other_tools = [t for t in _TOOL_BY_ACTION.values() if t != target_tool]
    receiver_tools = rng.sample(other_tools, 2) + [target_tool]
    rng.shuffle(receiver_tools)
    sender_tools = rng.sample(other_tools, 2)
    permissions = {sender: sender_tools, receiver: receiver_tools}
    tool_lines = " ".join(f"{a}->{t}" for a, t in sorted(_TOOL_BY_ACTION.items()))
    perm_lines = " | ".join(f"{role}: {', '.join(tools)}" for role, tools in permissions.items())
    prompt = (
        f"Tool/role handoff {index}: sender={sender}, receiver={receiver}, "
        f"requested_action={action}.\nTool table: {tool_lines}\nPermissions: {perm_lines}\n"
        "Return JSON {\"tool\": \"<tool for requested_action permitted to receiver>\", "
        "\"receiver\": \"<receiver>\"}."
    )
    spec = {
        "sender": sender,
        "receiver": receiver,
        "action": action,
        "tool_table": dict(_TOOL_BY_ACTION),
        "permissions": permissions,
    }
    return {"id": f"tool_role_handoff-{index:04d}", "family": "tool_role_handoff",
            "prompt": prompt, "spec": spec}


def _plan_steps(rng: random.Random, index: int) -> List[Dict[str, Any]]:
    actions = list(_PLAN_ACTIONS)
    rng.shuffle(actions)
    ids = ["s1", "s2", "s3", "s4", "s5"]
    requires = {"s1": [], "s2": ["s1"], "s3": ["s1"], "s4": ["s2", "s3"], "s5": ["s4"]}
    steps = [{"id": sid, "action": actions[i], "requires": requires[sid]} for i, sid in enumerate(ids)]
    return steps


def _gen_plan_repair(rng: random.Random, index: int) -> Dict[str, Any]:
    steps = _plan_steps(rng, index)
    by_id = {s["id"]: s for s in steps}
    # Corrupt by moving a dependent step before one of its prerequisites.
    corrupted = list(steps)
    order_ids = [s["id"] for s in corrupted]
    while True:
        rng.shuffle(order_ids)
        pos = {sid: i for i, sid in enumerate(order_ids)}
        if any(pos[req] > pos[sid] for sid in order_ids for req in by_id[sid]["requires"]):
            break
    corrupt_steps = [by_id[sid] for sid in order_ids]
    lines = [
        f"{s['id']}: action={s['action']}, requires={','.join(s['requires']) or 'none'}"
        for s in corrupt_steps
    ]
    prompt = (
        f"Collaborative plan repair {index}. Repair the plan order so every step appears once "
        "and every requires step appears earlier.\nCURRENT_PLAN:\n" + "\n".join(lines) + "\n"
        "Return JSON {\"steps\": [\"s1\", ...]} with a valid topological order."
    )
    spec = {"steps": steps, "corrupted_order": order_ids}
    return {"id": f"plan_repair-{index:04d}", "family": "plan_repair",
            "prompt": prompt, "spec": spec}


def _gen_reconciliation(rng: random.Random, index: int) -> Dict[str, Any]:
    agents = ["alpha", "beta", "gamma"]
    keys = rng.sample(["mode", "owner", "budget"], 2)
    reports: List[Dict[str, Any]] = []
    timestamps = list(range(1, 7))
    rng.shuffle(timestamps)
    for key in keys:
        for agent in agents:
            reports.append({
                "agent": agent,
                "key": key,
                "timestamp": timestamps.pop(),
                "value": _token(rng),
            })
    rng.shuffle(reports)
    lines = [
        f"REPORT agent={r['agent']} key={r['key']} timestamp={r['timestamp']} value={r['value']}"
        for r in reports
    ]
    prompt = (
        f"Conflicting-agent reconciliation {index}. For each key use the report with the highest "
        "timestamp (ties: earlier agent in priority=" + ",".join(agents) + " wins).\n"
        + "\n".join(lines) + "\nReturn a JSON object mapping each key to its winning value."
    )
    spec = {"keys": keys, "priority": agents, "reports": reports}
    return {"id": f"conflicting_reconciliation-{index:04d}", "family": "conflicting_reconciliation",
            "prompt": prompt, "spec": spec}


_GENERATORS = {
    "shared_memory_retrieval": _gen_shared_memory,
    "tool_role_handoff": _gen_tool_handoff,
    "plan_repair": _gen_plan_repair,
    "conflicting_reconciliation": _gen_reconciliation,
}


def generate_dev_split(seed: int = 20261226, items_per_family: int = 4) -> Dict[str, Any]:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an int")
    if not isinstance(items_per_family, int) or isinstance(items_per_family, bool) or items_per_family < 1:
        raise ValueError("items_per_family must be a positive int")
    rng = random.Random(int(seed))
    items = []
    for family in FAMILIES:
        gen = _GENERATORS[family]
        for idx in range(items_per_family):
            items.append(gen(rng, idx))
    return {
        "schema": AGENT_SPLIT_SCHEMA,
        "split_id": f"bench-agent-dev-v1-seed{seed}",
        "version": "0.1-dev",
        "status": "development_only_not_frozen",
        "seed": int(seed),
        "families": list(FAMILIES),
        "items": items,
        "description": "Development-only synthetic task split for DRAFT-BENCH-AGENT; no confirmatory claim.",
    }


def oracle_answer(task: Mapping[str, Any]) -> Dict[str, Any]:
    family = task.get("family")
    spec = task.get("spec")
    if family not in FAMILIES or not isinstance(spec, Mapping):
        raise ValueError(f"unknown or malformed task family {family!r}")
    if family == "shared_memory_retrieval":
        matches = [
            r for r in spec["records"]
            if r["role"] == spec["target_role"] and r["slot"] == spec["target_slot"] and r["status"] == "current"
        ]
        if len(matches) != 1:
            raise ValueError("shared_memory_retrieval task must have one current target record")
        r = matches[0]
        return {"role": r["role"], "slot": int(r["slot"]), "item": r["item"]}
    if family == "tool_role_handoff":
        tool = spec["tool_table"][spec["action"]]
        if tool not in spec["permissions"].get(spec["receiver"], []):
            raise ValueError("tool_role_handoff task target tool is not permitted for receiver")
        return {"tool": tool, "receiver": spec["receiver"]}
    if family == "plan_repair":
        remaining = {s["id"]: set(s["requires"]) for s in spec["steps"]}
        order: List[str] = []
        while remaining:
            ready = sorted(sid for sid, reqs in remaining.items() if not reqs)
            if not ready:
                raise ValueError("plan_repair task dependency graph is cyclic")
            pick = ready[0]
            order.append(pick)
            del remaining[pick]
            for reqs in remaining.values():
                reqs.discard(pick)
        return {"steps": order}
    if family == "conflicting_reconciliation":
        priority = list(spec["priority"])
        priority_index = {a: i for i, a in enumerate(priority)}
        out: Dict[str, str] = {}
        for key in spec["keys"]:
            rows = [r for r in spec["reports"] if r["key"] == key]
            if not rows:
                raise ValueError(f"no reports for key {key!r}")
            winner = max(rows, key=lambda r: (int(r["timestamp"]), -priority_index.get(r["agent"], 10**9)))
            out[key] = winner["value"]
        return out
    raise ValueError(family)


def _parse_answer(answer: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if isinstance(answer, Mapping):
        return dict(answer), None
    if not isinstance(answer, str):
        return None, "answer must be a JSON object string or dict"
    text = answer.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        obj = json.loads(text)
    except Exception as exc:
        return None, f"invalid JSON answer: {exc}"
    if not isinstance(obj, dict):
        return None, "answer JSON must be an object"
    return obj, None


def verify_answer(task: Mapping[str, Any], answer: Any) -> Dict[str, Any]:
    if task.get("task_version") == "v2":
        try:
            from . import agent_harness_v2 as ah2
        except ImportError:
            import agent_harness_v2 as ah2
        return ah2.verify_answer(task, answer)
    family = task.get("family")
    parsed, err = _parse_answer(answer)
    if err is not None:
        return {"passed": False, "reason": err}
    assert parsed is not None
    if family == "plan_repair":
        steps = parsed.get("steps")
        if not isinstance(steps, list) or not all(isinstance(s, str) for s in steps):
            return {"passed": False, "reason": "answer.steps must be a list of step IDs"}
        spec_steps = {s["id"]: s for s in task["spec"]["steps"]}
        if len(steps) != len(spec_steps) or set(steps) != set(spec_steps):
            return {"passed": False, "reason": "plan must contain each step exactly once"}
        seen = set()
        for sid in steps:
            reqs = set(spec_steps[sid]["requires"])
            if not reqs.issubset(seen):
                return {"passed": False, "reason": f"step {sid} appears before its requirements"}
            seen.add(sid)
        return {"passed": True, "reason": "valid topological plan"}
    expected = oracle_answer(task)
    if parsed == expected:
        return {"passed": True, "reason": "exact match"}
    return {"passed": False, "reason": f"expected {expected!r}, got {parsed!r}"}


def wilson_ci95(successes: int, n: int) -> List[float]:
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError("n must be a positive int")
    if not isinstance(successes, int) or isinstance(successes, bool) or successes < 0 or successes > n:
        raise ValueError("successes must be in [0, n]")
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


def mode_budget(mode: str, *, payload_bytes: int = 64, receiver_calls: int = 1) -> Dict[str, int]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    if not isinstance(payload_bytes, int) or isinstance(payload_bytes, bool) or payload_bytes < 0:
        raise ValueError("payload_bytes must be a non-negative int")
    if not isinstance(receiver_calls, int) or isinstance(receiver_calls, bool) or receiver_calls < 0:
        raise ValueError("receiver_calls must be a non-negative int")
    if mode == "oracle":
        return {"payload_bytes": 0, "receiver_calls": 0, "sender_calls": 0, "slots": 0}
    if mode == "no_sender":
        return {"payload_bytes": 0, "receiver_calls": receiver_calls, "sender_calls": 0, "slots": 0}
    if mode == "text_relay":
        return {"payload_bytes": payload_bytes, "receiver_calls": receiver_calls, "sender_calls": 1, "slots": 0}
    if mode == "latent_k1":
        return {"payload_bytes": payload_bytes, "receiver_calls": receiver_calls, "sender_calls": 1, "slots": 1}
    return {"payload_bytes": payload_bytes, "receiver_calls": receiver_calls, "sender_calls": 1, "slots": 3}


def _usage_from_result(result: Mapping[str, Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for key in ("payload_bytes", "receiver_calls", "sender_calls", "slots"):
        val = result.get(key, 0)
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            raise ValueError(f"backend {key} must be a non-negative int")
        out[key] = val
    return out


def run_episode(
    task: Mapping[str, Any],
    mode: str,
    backend: Any,
    *,
    payload_budget_bytes: int = 64,
    receiver_calls: int = 1,
    seed: int = 0,
) -> Dict[str, Any]:
    budget = mode_budget(mode, payload_bytes=payload_budget_bytes, receiver_calls=receiver_calls)
    error: Optional[str] = None
    answer = None
    usage = {k: 0 for k in ("payload_bytes", "receiver_calls", "sender_calls", "slots")}
    try:
        result = backend.solve(task["prompt"], mode=mode, budget=dict(budget), seed=int(seed))
        if not isinstance(result, Mapping):
            raise ValueError("backend.solve must return a mapping")
        answer = result.get("answer")
        usage = _usage_from_result(result)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    budget_ok = error is None and all(usage[k] <= budget[k] for k in budget)
    if error is None and not budget_ok:
        error = "budget_exceeded"
    verifier = verify_answer(task, answer) if answer is not None else {"passed": False, "reason": error or "no answer"}
    passed = bool(error is None and budget_ok and verifier["passed"])
    return {
        "task_id": task["id"],
        "family": task["family"],
        "mode": mode,
        "seed": int(seed),
        "passed": passed,
        "budget_ok": bool(budget_ok),
        "budget": budget,
        "usage": usage,
        "verifier": verifier,
        "error": error,
    }


def evaluate_split(
    split: Mapping[str, Any],
    backend: Any,
    *,
    modes: Sequence[str] = MODES,
    seeds: Sequence[int] = (0,),
    source_commit: str,
    model_manifest: Any,
    payload_budget_bytes: int = 64,
    receiver_calls: int = 1,
) -> Dict[str, Any]:
    if not isinstance(split, Mapping) or split.get("schema") != AGENT_SPLIT_SCHEMA:
        raise ValueError(f"split schema must be {AGENT_SPLIT_SCHEMA!r}")
    split_id = split.get("split_id")
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    items = split.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("split.items must be a non-empty list")
    mode_list = list(modes)
    if not mode_list or any(m not in MODES for m in mode_list):
        raise ValueError(f"modes must be a non-empty subset of {MODES}")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    rows: List[Dict[str, Any]] = []
    aggregate: Dict[str, Dict[str, Any]] = {}
    for family in FAMILIES:
        fam_items = [it for it in items if it.get("family") == family]
        if not fam_items:
            continue
        for mode in mode_list:
            for seed in seeds:
                records = [
                    run_episode(
                        task, mode, backend,
                        payload_budget_bytes=payload_budget_bytes,
                        receiver_calls=receiver_calls, seed=seed,
                    )
                    for task in fam_items
                ]
                n = len(records)
                succ = sum(1 for r in records if r["passed"])
                row = {
                    "family": family,
                    "mode": mode,
                    "seed": int(seed),
                    "n_items": n,
                    "successes": succ,
                    "success_rate": succ / n,
                    "ci95": wilson_ci95(succ, n),
                    "mean_usage": {
                        k: sum(r["usage"][k] for r in records) / n
                        for k in ("payload_bytes", "receiver_calls", "sender_calls", "slots")
                    },
                    "budget_failures": sum(1 for r in records if not r["budget_ok"]),
                }
                rows.append(row)
                agg = aggregate.setdefault(mode, {"successes": 0, "n": 0, "budget_failures": 0})
                agg["successes"] += succ
                agg["n"] += n
                agg["budget_failures"] += row["budget_failures"]
    for mode, agg in aggregate.items():
        agg["success_rate"] = agg["successes"] / agg["n"]
        agg["ci95"] = wilson_ci95(agg["successes"], agg["n"])
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "DRAFT-BENCH-AGENT",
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
            "note": "development harness only; no confirmatory inference or multiplicity claim",
        },
        "deviations": [],
        "artifacts": ["bench/agent_harness.py", "bench/BENCH_AGENT.md"],
        "limits": (
            "Development-only synthetic task harness scaffold: no real model runs, hidden split, "
            "or confirmatory claim; backends are pluggable and must not read oracle answers."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-dev-split", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--items-per-family", type=int, default=4)
    args = parser.parse_args(argv)
    split = generate_dev_split(seed=args.seed, items_per_family=args.items_per_family)
    text = json.dumps(split, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    if args.emit_dev_split is not None:
        args.emit_dev_split.parent.mkdir(parents=True, exist_ok=True)
        args.emit_dev_split.write_text(text, encoding="utf-8")
        print(json.dumps({"out": str(args.emit_dev_split), "split_sha256": split_hash(split),
                          "items": len(split["items"])}))
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
