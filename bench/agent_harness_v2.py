#!/usr/bin/env python3
"""Harder DRAFT-BENCH-AGENT development tasks v2 with exact deterministic verifiers.

These templates require indirect alias resolution, revision/revocation handling,
timezone-aware timestamps and action-name dependency resolution. Development-only.
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    from . import agent_harness as ah
except ImportError:  # script mode
    import agent_harness as ah

TASK_VERSION = "v2"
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


def _token(rng: random.Random) -> str:
    return f"{rng.choice(_WORDS)}-{rng.randint(10, 99)}"


def _gen_shared_memory(rng: random.Random, index: int) -> Dict[str, Any]:
    target_role = rng.choice(_ROLES)
    target_slot = rng.randint(1, 3)
    target_rev = rng.randint(4, 8)
    target_item = _token(rng)
    records = [
        {"role": target_role, "slot": target_slot, "revision": target_rev,
         "item": target_item, "status": "current"},
        {"role": target_role, "slot": target_slot, "revision": rng.randint(1, target_rev - 1),
         "item": _token(rng), "status": "current"},
        {"role": target_role, "slot": target_slot, "revision": target_rev + rng.randint(1, 2),
         "item": _token(rng), "status": "stale"},
    ]
    for _ in range(3):
        role = rng.choice([r for r in _ROLES if r != target_role] or _ROLES)
        slot = rng.choice([s for s in (1, 2, 3) if s != target_slot] or (1, 2, 3))
        records.append({
            "role": role, "slot": slot, "revision": rng.randint(1, 6),
            "item": _token(rng), "status": rng.choice(["current", "stale"]),
        })
    rng.shuffle(records)
    request = f"Q{index}-{rng.randint(100, 999)}"
    role_alias = f"operator-{index}"
    slot_alias = f"zone-{index}"
    lines = [
        "Shared-memory retrieval v2 with alias and revision distractors. Only records with "
        "status=current are valid; use the highest revision per role/slot; ignore stale or older revisions.",
        f"ALIAS request={request} role_ref={role_alias} slot_ref={slot_alias}",
        f"ROLE {role_alias}={target_role}",
        f"SLOT {slot_alias}={target_slot}",
    ]
    lines.extend(
        f"MEMORY LEDGER {index}: role={r['role']} slot={r['slot']} revision={r['revision']} "
        f"item={r['item']} status={r['status']}"
        for r in records
    )
    lines.append(
        f"Return a JSON object with keys role, slot, item for the current record for request {request}."
    )
    spec = {
        "target_role": target_role,
        "target_slot": target_slot,
        "records": records,
    }
    return {
        "id": f"shared_memory_retrieval-{index:04d}",
        "family": "shared_memory_retrieval",
        "task_version": TASK_VERSION,
        "prompt": "\n".join(lines),
        "spec": spec,
    }


def _gen_tool_handoff(rng: random.Random, index: int) -> Dict[str, Any]:
    action = rng.choice(list(_TOOL_BY_ACTION))
    receiver = rng.choice(_ROLES)
    sender = rng.choice([r for r in _ROLES if r != receiver])
    target_tool = _TOOL_BY_ACTION[action]
    other_tools = [t for t in _TOOL_BY_ACTION.values() if t != target_tool]
    receiver_allowed = [target_tool] + rng.sample(other_tools, 1)
    revoked_tool = rng.choice([t for t in other_tools if t not in receiver_allowed] or other_tools)
    receiver_listed = receiver_allowed + [revoked_tool]
    rng.shuffle(receiver_listed)
    sender_tools = rng.sample(other_tools, 2)
    permissions = {sender: sender_tools, receiver: receiver_allowed}
    revoked = {receiver: [revoked_tool]}
    capability = f"cap-{index}-{rng.randint(100, 999)}"
    tool_lines = ", ".join(f"{a}->{t}" for a, t in sorted(_TOOL_BY_ACTION.items()))
    prompt = (
        f"Tool/role handoff v2. Resolve capability alias and ignore revoked permissions.\n"
        f"CAPABILITY {capability}->action:{action}\n"
        f"HANDOFF request=H{index} sender={sender} receiver={receiver} capability={capability}\n"
        f"TOOL_TABLE {tool_lines}\n"
        f"PERMISSIONS {sender}: {', '.join(sender_tools)}\n"
        f"PERMISSIONS {receiver}: {', '.join(receiver_listed)}\n"
        f"REVOKED {receiver}: {revoked_tool}\n"
        f"Return JSON {{\"tool\": \"<tool for {capability} permitted to receiver>\", "
        f"\"receiver\": \"{receiver}\"}}."
    )
    spec = {
        "sender": sender,
        "receiver": receiver,
        "action": action,
        "tool_table": dict(_TOOL_BY_ACTION),
        "permissions": permissions,
        "revoked": revoked,
    }
    return {
        "id": f"tool_role_handoff-{index:04d}",
        "family": "tool_role_handoff",
        "task_version": TASK_VERSION,
        "prompt": prompt,
        "spec": spec,
    }


def _gen_plan_repair(rng: random.Random, index: int) -> Dict[str, Any]:
    actions = list(_PLAN_ACTIONS)
    rng.shuffle(actions)
    ids = ["s1", "s2", "s3", "s4", "s5"]
    requires_ids = {"s1": [], "s2": ["s1"], "s3": ["s1"], "s4": ["s2", "s3"], "s5": ["s4"]}
    by_id = {
        sid: {"id": sid, "action": actions[i], "requires": list(requires_ids[sid])}
        for i, sid in enumerate(ids)
    }
    action_by_id = {sid: by_id[sid]["action"] for sid in ids}
    steps = [by_id[sid] for sid in ids]
    step_lines = [f"STEP {s['id']} action={s['action']}" for s in steps]
    rng.shuffle(step_lines)
    requires_lines = [
        f"REQUIRES {sid} before_action={action_by_id[req]}"
        for sid in ids
        for req in requires_ids[sid]
    ]
    prompt = (
        f"Collaborative plan repair v2. Resolve requirements by action alias; repair the plan "
        "so every STEP appears once and every required action appears earlier.\n"
        + "\n".join(step_lines + requires_lines)
        + "\nReturn JSON {\"steps\": [\"s1\", ...]} with a valid topological order."
    )
    spec = {"steps": steps}
    return {
        "id": f"plan_repair-{index:04d}",
        "family": "plan_repair",
        "task_version": TASK_VERSION,
        "prompt": prompt,
        "spec": spec,
    }


def _iso_with_offset(base: datetime, offset_hours: int) -> str:
    zone = timezone(timedelta(hours=offset_hours))
    return base.astimezone(zone).replace(microsecond=0).isoformat()


def _gen_reconciliation(rng: random.Random, index: int) -> Dict[str, Any]:
    agents = ["alpha", "beta", "gamma"]
    keys = rng.sample(["mode", "owner", "budget"], 2)
    reports: List[Dict[str, Any]] = []
    for key in keys:
        top_min = rng.randint(30, 60)
        low_min = rng.randint(1, 20)
        tied = rng.sample(agents, 2)
        lower_agent = next(agent for agent in agents if agent not in tied)
        for agent, minute in ((tied[0], top_min), (tied[1], top_min), (lower_agent, low_min)):
            base = datetime(2027, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minute)
            reports.append({
                "agent": agent,
                "key": key,
                "timestamp": _iso_with_offset(base, rng.choice([-5, 0, 5, 7])),
                "value": _token(rng),
                "status": "current",
            })
        superseded = datetime(2027, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=top_min + 120)
        reports.append({
            "agent": rng.choice(agents),
            "key": key,
            "timestamp": _iso_with_offset(superseded, rng.choice([-5, 0, 5, 7])),
            "value": _token(rng),
            "status": "superseded",
        })
    rng.shuffle(reports)
    lines = [
        f"Conflicting-agent reconciliation v2. For each key use the latest valid "
        f"(status=current) timestamp; ignore status=superseded. Timestamps include timezone offsets. "
        f"Ties: earlier agent in priority={','.join(agents)} wins."
    ]
    lines.extend(
        f"REPORT agent={r['agent']} key={r['key']} timestamp={r['timestamp']} "
        f"value={r['value']} status={r['status']}"
        for r in reports
    )
    lines.append("Return a JSON object mapping each key to its winning value.")
    spec = {"keys": keys, "priority": agents, "reports": reports}
    return {
        "id": f"conflicting_reconciliation-{index:04d}",
        "family": "conflicting_reconciliation",
        "task_version": TASK_VERSION,
        "prompt": "\n".join(lines),
        "spec": spec,
    }


_GENERATORS = {
    "shared_memory_retrieval": _gen_shared_memory,
    "tool_role_handoff": _gen_tool_handoff,
    "plan_repair": _gen_plan_repair,
    "conflicting_reconciliation": _gen_reconciliation,
}


def generate_dev_split(seed: int = 20270101, items_per_family: int = 8) -> Dict[str, Any]:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an int")
    if not isinstance(items_per_family, int) or isinstance(items_per_family, bool) or items_per_family < 1:
        raise ValueError("items_per_family must be a positive int")
    rng = random.Random(int(seed))
    items = []
    for family in ah.FAMILIES:
        gen = _GENERATORS[family]
        for idx in range(items_per_family):
            items.append(gen(rng, idx))
    return {
        "schema": ah.AGENT_SPLIT_SCHEMA,
        "split_id": f"bench-agent-dev-v2-seed{seed}",
        "version": "0.2-dev",
        "task_version": TASK_VERSION,
        "status": "development_only_not_frozen",
        "seed": int(seed),
        "families": list(ah.FAMILIES),
        "items": items,
        "description": "Development-only harder synthetic split v2 for DRAFT-BENCH-AGENT; no confirmatory claim.",
    }


def split_hash(split: Any) -> str:
    return ah.split_hash(split)


def oracle_answer(task: Mapping[str, Any]) -> Dict[str, Any]:
    family = task.get("family")
    spec = task.get("spec")
    if family not in _GENERATORS or not isinstance(spec, Mapping):
        raise ValueError(f"unknown or malformed v2 task family {family!r}")
    if family == "shared_memory_retrieval":
        matches = [
            r for r in spec["records"]
            if r["role"] == spec["target_role"]
            and r["slot"] == spec["target_slot"]
            and r["status"] == "current"
        ]
        if not matches:
            raise ValueError("shared_memory_retrieval v2 task has no current target record")
        winner = max(matches, key=lambda r: int(r["revision"]))
        return {"role": winner["role"], "slot": int(winner["slot"]), "item": winner["item"]}
    if family == "tool_role_handoff":
        tool = spec["tool_table"][spec["action"]]
        receiver = spec["receiver"]
        if tool not in spec["permissions"].get(receiver, []) or tool in spec["revoked"].get(receiver, []):
            raise ValueError("tool_role_handoff v2 target tool is not permitted to receiver")
        return {"tool": tool, "receiver": receiver}
    if family == "plan_repair":
        remaining = {s["id"]: set(s["requires"]) for s in spec["steps"]}
        order: List[str] = []
        while remaining:
            ready = sorted(sid for sid, reqs in remaining.items() if not reqs)
            if not ready:
                raise ValueError("plan_repair v2 dependency graph is cyclic")
            pick = ready[0]
            order.append(pick)
            del remaining[pick]
            for reqs in remaining.values():
                reqs.discard(pick)
        return {"steps": order}
    if family == "conflicting_reconciliation":
        priority_index = {a: i for i, a in enumerate(spec["priority"])}
        out: Dict[str, str] = {}
        for key in spec["keys"]:
            rows = [
                r for r in spec["reports"]
                if r["key"] == key and r["status"] == "current"
            ]
            if not rows:
                raise ValueError(f"no current reports for key {key!r}")
            winner = max(
                rows,
                key=lambda r: (
                    datetime.fromisoformat(r["timestamp"]).timestamp(),
                    -priority_index.get(r["agent"], 10**9),
                ),
            )
            out[key] = winner["value"]
        return out
    raise ValueError(family)


def verify_answer(task: Mapping[str, Any], answer: Any) -> Dict[str, Any]:
    parsed, err = ah._parse_answer(answer)
    if err is not None:
        return {"passed": False, "reason": err}
    assert parsed is not None
    family = task.get("family")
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-dev-split", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--items-per-family", type=int, default=8)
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
