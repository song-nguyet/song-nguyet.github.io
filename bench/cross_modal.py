#!/usr/bin/env python3
"""DRAFT-CROSS-MODAL synthetic visual-grid planning generator, baselines, and feasibility audit.

Development-only scaffold: deterministic grids/world states, BFS verifier, simulated exact latent
features vs coarse text-caption baseline and controls; no pretrained vision/planner model is run and
JEPA synthetic tasks remain a separate exploratory track. Not a multimodal/robotics claim.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from collections import deque
from typing import Any, Dict, List, Mapping, Sequence, Tuple

CROSS_MODAL_SPLIT_SCHEMA = "neuralese.cross-modal.split.v1"
RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
FEASIBILITY_AUDIT_SCHEMA = "neuralese.cross-modal.feasibility-audit.v1"
CROSS_MODAL_FAMILIES: Tuple[str, ...] = (
    "grid_planning",
    "spatial_queries",
    "frame_change",
    "composed_plan",
)
CROSS_MODAL_MODES: Tuple[str, ...] = (
    "oracle",
    "latent_relay",
    "text_caption",
    "random_latent",
    "no_sender",
)
_DIRS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_Z_95 = 1.959963984540054


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def split_hash(split: Any) -> str:
    return canonical_json_sha256(split)


def _bfs_path(grid: List[List[int]], start: Sequence[int], goal: Sequence[int], key: Sequence[int] | None = None) -> List[str] | None:
    size = len(grid)
    start_t = (int(start[0]), int(start[1]))
    goal_t = (int(goal[0]), int(goal[1]))
    key_t = (int(key[0]), int(key[1])) if key is not None else None
    start_state = (start_t[0], start_t[1], key_t is not None and start_t == key_t)
    goal_state_ok = lambda s: (s[0], s[1]) == goal_t and (key_t is None or s[2])  # noqa: E731
    q = deque([(start_state, [])])
    seen = {start_state}
    while q:
        state, path = q.popleft()
        if goal_state_ok(state):
            return path
        for action in ("U", "D", "L", "R"):
            dr, dc = _DIRS[action]
            nr, nc = state[0] + dr, state[1] + dc
            if not (0 <= nr < size and 0 <= nc < size):
                continue
            if grid[nr][nc] == 1:
                continue
            has_key = state[2] or (key_t is not None and (nr, nc) == key_t)
            nxt = (nr, nc, has_key)
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, path + [action]))
    return None


def _simulate(grid: List[List[int]], start: Sequence[int], actions: Sequence[str], key: Sequence[int] | None = None) -> Tuple[bool, Tuple[int, int], bool]:
    size = len(grid)
    r, c = int(start[0]), int(start[1])
    has_key = key is not None and (r, c) == (int(key[0]), int(key[1]))
    if grid[r][c] == 1:
        return False, (r, c), has_key
    for action in actions:
        if action not in _DIRS:
            return False, (r, c), has_key
        dr, dc = _DIRS[action]
        r, c = r + dr, c + dc
        if not (0 <= r < size and 0 <= c < size) or grid[r][c] == 1:
            return False, (r, c), has_key
        if key is not None and (r, c) == (int(key[0]), int(key[1])):
            has_key = True
    return True, (r, c), has_key


def _grid_caption(grid: List[List[int]], agent: Sequence[int], goal: Sequence[int], *, key: Sequence[int] | None = None) -> str:
    size = len(grid)
    row_counts = [sum(1 for c in range(size) if grid[r][c] == 1) for r in range(size)]
    col_counts = [sum(1 for r in range(size) if grid[r][c] == 1) for c in range(size)]
    return (
        f"size={size} agent=({agent[0]},{agent[1]}) goal=({goal[0]},{goal[1]}) "
        f"obstacles={sum(row_counts)} row_obstacles={row_counts} col_obstacles={col_counts} "
        f"key_present={str(key is not None).lower()}"
    )


def _free_cells(grid: List[List[int]]) -> List[Tuple[int, int]]:
    return [(r, c) for r in range(len(grid)) for c in range(len(grid)) if grid[r][c] == 0]


def _random_grid(rng: random.Random, *, need_key: bool) -> Tuple[List[List[int]], Tuple[int, int], Tuple[int, int], Tuple[int, int] | None, Tuple[int, int] | None]:
    size = 5
    for _ in range(500):
        grid = [[0] * size for _ in range(size)]
        cells = _free_cells(grid)
        rng.shuffle(cells)
        agent = cells[0]
        goal = cells[1]
        key = cells[2] if need_key else None
        n_obs = rng.randint(2, 4)
        obstacles = cells[3:3 + n_obs]
        for r, c in obstacles:
            grid[r][c] = 1
        grid[goal[0]][goal[1]] = 2
        if key is not None:
            grid[key[0]][key[1]] = 3
        if _bfs_path(grid, agent, goal, key if need_key else None) is None:
            continue
        if need_key:
            no_key = _bfs_path(grid, agent, goal)
            if no_key is None:
                continue
            # Ensure naive no-key shortest path does not accidentally collect the key.
            ok, end, has = _simulate(grid, agent, no_key, key)
            if not ok or end != tuple(goal) or has:
                continue
        return grid, agent, goal, key, None
    raise RuntimeError("failed to generate a valid visual grid")


def _caption_only_answer(family: str, spec: Mapping[str, Any], query: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    """Parse the coarse caption string only (no access to exact grid/key/obstacle positions)."""
    caption = spec["caption"]
    if family in ("grid_planning", "composed_plan"):
        m = re.search(r"agent=\((\d+),(\d+)\) goal=\((\d+),(\d+)\)", caption)
        assert m
        ar, ac, gr, gc = [int(x) for x in m.groups()]
        actions: List[str] = []
        while ar != gr:
            actions.append("D" if gr > ar else "U")
            ar += 1 if gr > ar else -1
        while ac != gc:
            actions.append("R" if gc > ac else "L")
            ac += 1 if gc > ac else -1
        return {"actions": actions}
    if family == "spatial_queries":
        q = query if query is not None else spec["query"]
        if q["kind"] == "row_obstacles":
            m = re.search(r"row_obstacles=\[([0-9, ]+)\]", caption)
            assert m
            counts = [int(x.strip()) for x in m.group(1).split(",")]
            return {"value": counts[int(q["row"])]}
        if q["kind"] == "col_obstacles":
            m = re.search(r"col_obstacles=\[([0-9, ]+)\]", caption)
            assert m
            counts = [int(x.strip()) for x in m.group(1).split(",")]
            return {"value": counts[int(q["col"])]}
        m = re.search(r"agent=\((\d+),(\d+)\) goal=\((\d+),(\d+)\)", caption)
        assert m
        ar, ac, gr, gc = [int(x) for x in m.groups()]
        rel = "above" if ar < gr else "below" if ar > gr else "same"
        return {"value": rel}
    if family == "frame_change":
        m = re.search(r"agent0=\((\d+),(\d+)\) agent1=\((\d+),(\d+)\)", caption)
        assert m
        r0, c0, r1, c1 = [int(x) for x in m.groups()]
        return {"dr": r1 - r0, "dc": c1 - c0}
    raise ValueError(f"unknown family {family!r}")


def _make_task(family: str, rng: random.Random, index: int) -> Dict[str, Any]:
    size = 5
    if family == "grid_planning":
        grid, agent, goal, _key, _ = _random_grid(rng, need_key=False)
        caption = _grid_caption(grid, agent, goal)
        prompt = (
            f"Visual grid planning {index}. {caption}. Cell 1=obstacle, 2=goal. Return JSON "
            "{\"actions\": [\"R\", ...]} taking the agent to the goal without hitting obstacles."
        )
        spec = {"grid": grid, "agent": list(agent), "goal": list(goal), "caption": caption}
    elif family == "spatial_queries":
        grid, agent, goal, _key, _ = _random_grid(rng, need_key=False)
        caption = _grid_caption(grid, agent, goal)
        kind = rng.choice(["row_obstacles", "col_obstacles", "agent_relation"])
        if kind == "row_obstacles":
            query = {"kind": kind, "row": rng.randrange(size)}
            qtext = f"How many obstacles are in row {query['row']}? Return JSON {{\"value\": <int>}}."
        elif kind == "col_obstacles":
            query = {"kind": kind, "col": rng.randrange(size)}
            qtext = f"How many obstacles are in column {query['col']}? Return JSON {{\"value\": <int>}}."
        else:
            query = {"kind": kind}
            qtext = "Is the agent above, below, or at the same row as the goal? Return JSON {\"value\": \"above|below|same\"}."
        prompt = f"Spatial query {index}. {caption}. {qtext}"
        spec = {"grid": grid, "agent": list(agent), "goal": list(goal), "caption": caption, "query": query}
    elif family == "frame_change":
        grid, agent0, _goal, _key, _ = _random_grid(rng, need_key=False)
        agent1 = None
        for r, c in _free_cells(grid):
            if (r, c) != agent0 and abs(r - agent0[0]) + abs(c - agent0[1]) == 1:
                agent1 = (r, c)
                break
        if agent1 is None:
            agent1 = (0, 0)
        caption = _grid_caption(grid, agent0, _goal) + f" agent0=({agent0[0]},{agent0[1]}) agent1=({agent1[0]},{agent1[1]})"
        prompt = (
            f"Multi-frame change {index}. {caption}. Return JSON {{\"dr\": agent1_row-agent0_row, "
            "\"dc\": agent1_col-agent0_col}."
        )
        spec = {"grid": grid, "agent0": list(agent0), "agent1": list(agent1), "caption": caption}
    elif family == "composed_plan":
        grid, agent, goal, key, _ = _random_grid(rng, need_key=True)
        caption = _grid_caption(grid, agent, goal, key=key)
        prompt = (
            f"Composed visual plan {index}. {caption}. Cell 1=obstacle, 2=goal, 3=key. Return JSON "
            "{\"actions\": [\"R\", ...]} moving to the goal; collect the key before finishing."
        )
        spec = {"grid": grid, "agent": list(agent), "goal": list(goal), "key": list(key), "caption": caption}
    else:
        raise ValueError(f"unknown family {family!r}")
    return {"id": f"{family}-{index:04d}", "family": family, "prompt": prompt, "spec": spec}


def generate_cross_modal_split(seed: int = 20261226, items_per_family: int = 2) -> Dict[str, Any]:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an int")
    if not isinstance(items_per_family, int) or isinstance(items_per_family, bool) or items_per_family < 1:
        raise ValueError("items_per_family must be a positive int")
    rng = random.Random(seed)
    items = []
    for family in CROSS_MODAL_FAMILIES:
        for idx in range(items_per_family):
            items.append(_make_task(family, rng, idx))
    return {
        "schema": CROSS_MODAL_SPLIT_SCHEMA,
        "split_id": f"cross-modal-dev-v1-seed{seed}",
        "version": "0.1-dev",
        "status": "development_only_not_frozen",
        "seed": int(seed),
        "families": list(CROSS_MODAL_FAMILIES),
        "items": items,
        "description": "Development-only synthetic visual-planning split for DRAFT-CROSS-MODAL; JEPA track separate; no confirmatory claim.",
    }


def oracle_answer(task: Mapping[str, Any]) -> Dict[str, Any]:
    family = task["family"]
    spec = task["spec"]
    if family == "grid_planning":
        actions = _bfs_path(spec["grid"], spec["agent"], spec["goal"])
        if actions is None:
            raise ValueError("no path in grid_planning task")
        return {"actions": actions}
    if family == "composed_plan":
        actions = _bfs_path(spec["grid"], spec["agent"], spec["goal"], key=spec["key"])
        if actions is None:
            raise ValueError("no path in composed_plan task")
        return {"actions": actions}
    if family == "spatial_queries":
        q = spec["query"]
        grid = spec["grid"]
        if q["kind"] == "row_obstacles":
            return {"value": sum(1 for v in grid[int(q["row"])] if v == 1)}
        if q["kind"] == "col_obstacles":
            return {"value": sum(1 for r in grid if r[int(q["col"])] == 1)}
        if q["kind"] == "agent_relation":
            ar, gr = int(spec["agent"][0]), int(spec["goal"][0])
            return {"value": "above" if ar < gr else "below" if ar > gr else "same"}
        raise ValueError(f"unknown spatial query {q['kind']!r}")
    if family == "frame_change":
        a0, a1 = spec["agent0"], spec["agent1"]
        return {"dr": int(a1[0]) - int(a0[0]), "dc": int(a1[1]) - int(a0[1])}
    raise ValueError(f"unknown family {family!r}")


def plan_from_features(task: Mapping[str, Any]) -> Dict[str, Any]:
    """Simulated exact latent feature planner (oracle state features); no model claim."""
    return copy.deepcopy(oracle_answer(task))


def _parse_answer(answer: Any) -> Tuple[Dict[str, Any] | None, str | None]:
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


def verify_answer(task: Mapping[str, Any], answer: Any) -> Dict[str, Any]:
    parsed, err = _parse_answer(answer)
    if err is not None:
        return {"passed": False, "reason": err}
    assert parsed is not None
    family = task["family"]
    spec = task["spec"]
    oracle = oracle_answer(task)
    if family in ("grid_planning", "composed_plan"):
        actions = parsed.get("actions")
        if not isinstance(actions, list) or not all(isinstance(a, str) for a in actions):
            return {"passed": False, "reason": "answer.actions must be a list of direction strings"}
        key = spec.get("key") if family == "composed_plan" else None
        ok, end, has_key = _simulate(spec["grid"], spec["agent"], actions, key)
        if not ok:
            return {"passed": False, "reason": "plan left bounds or hit an obstacle"}
        if end != tuple(spec["goal"]):
            return {"passed": False, "reason": "plan did not end at goal"}
        if key is not None and not has_key:
            return {"passed": False, "reason": "plan did not collect the key"}
        if len(actions) > len(oracle["actions"]):
            return {"passed": False, "reason": "plan is longer than shortest verified plan"}
        return {"passed": True, "reason": "valid shortest-equivalent plan"}
    if family == "spatial_queries":
        if parsed.get("value") == oracle["value"]:
            return {"passed": True, "reason": "exact match"}
        return {"passed": False, "reason": f"expected {oracle['value']!r}, got {parsed.get('value')!r}"}
    if family == "frame_change":
        if parsed.get("dr") == oracle["dr"] and parsed.get("dc") == oracle["dc"]:
            return {"passed": True, "reason": "exact match"}
        return {"passed": False, "reason": f"expected {oracle!r}, got {parsed!r}"}
    return {"passed": False, "reason": "unknown family"}


def _answer_mode(task: Mapping[str, Any], mode: str) -> Dict[str, Any]:
    if mode == "oracle":
        return oracle_answer(task)
    if mode == "latent_relay":
        return plan_from_features(task)
    if mode == "text_caption":
        return _caption_only_answer(task["family"], task["spec"], task["spec"].get("query"))
    if mode == "random_latent":
        family = task["family"]
        if family in ("grid_planning", "composed_plan"):
            return {"actions": ["U"] * 99}
        if family == "spatial_queries":
            return {"value": -999}
        return {"dr": 999, "dc": -999}
    if mode == "no_sender":
        return {"abstain": True}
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


def evaluate_cross_modal_split(
    split: Mapping[str, Any],
    *,
    modes: Sequence[str] = CROSS_MODAL_MODES,
    seeds: Sequence[int] = (0,),
    source_commit: str,
    model_manifest: Any,
    payload_budget_bytes: int = 512,
    planner_calls: int = 1,
) -> Dict[str, Any]:
    if not isinstance(split, Mapping) or split.get("schema") != CROSS_MODAL_SPLIT_SCHEMA:
        raise ValueError(f"split schema must be {CROSS_MODAL_SPLIT_SCHEMA!r}")
    split_id = split.get("split_id")
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    items = split.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("split.items must be a non-empty list")
    mode_list = list(modes)
    if not mode_list or any(m not in CROSS_MODAL_MODES for m in mode_list):
        raise ValueError(f"modes must be a non-empty subset of {CROSS_MODAL_MODES}")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    if not isinstance(payload_budget_bytes, int) or isinstance(payload_budget_bytes, bool) or payload_budget_bytes < 0:
        raise ValueError("payload_budget_bytes must be a non-negative int")
    if not isinstance(planner_calls, int) or isinstance(planner_calls, bool) or planner_calls < 0:
        raise ValueError("planner_calls must be a non-negative int")
    rows: List[Dict[str, Any]] = []
    aggregate: Dict[str, Dict[str, Any]] = {}
    for family in CROSS_MODAL_FAMILIES:
        fam_items = [it for it in items if it.get("family") == family]
        if not fam_items:
            continue
        for mode in mode_list:
            for seed in seeds:
                passed = 0
                usages = []
                for task in fam_items:
                    answer = _answer_mode(task, mode)
                    if verify_answer(task, answer)["passed"]:
                        passed += 1
                    caption_bytes = len(task["spec"]["caption"].encode("utf-8"))
                    if mode == "oracle":
                        usage = {"payload_bytes": 0, "planner_calls": 0}
                    elif mode == "no_sender":
                        usage = {"payload_bytes": 0, "planner_calls": planner_calls}
                    elif mode == "text_caption":
                        usage = {"payload_bytes": min(caption_bytes, payload_budget_bytes), "planner_calls": planner_calls}
                    else:
                        usage = {"payload_bytes": payload_budget_bytes, "planner_calls": planner_calls}
                    usages.append(usage)
                n = len(fam_items)
                row = {
                    "family": family,
                    "mode": mode,
                    "seed": int(seed),
                    "n_items": n,
                    "successes": passed,
                    "success_rate": passed / n,
                    "ci95": wilson_ci95(passed, n),
                    "mean_usage": {
                        k: sum(u[k] for u in usages) / n for k in ("payload_bytes", "planner_calls")
                    },
                }
                rows.append(row)
                agg = aggregate.setdefault(mode, {"successes": 0, "n": 0})
                agg["successes"] += passed
                agg["n"] += n
    for mode, agg in aggregate.items():
        agg["success_rate"] = agg["successes"] / agg["n"]
        agg["ci95"] = wilson_ci95(agg["successes"], agg["n"])
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "DRAFT-CROSS-MODAL",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {"split_id": split_id, "split_sha256": split_hash(split)},
        "model_manifest": copy.deepcopy(model_manifest),
        "seeds": [int(s) for s in seeds],
        "metrics": {"row_count": len(rows), "rows": rows, "aggregate": aggregate},
        "uncertainties": {
            "method": "Wilson 95% CI per family/mode/seed row and mode aggregate",
            "note": "development-only synthetic visual-grid harness; no pretrained encoder/planner run or confirmatory claim",
        },
        "deviations": [],
        "artifacts": ["bench/cross_modal.py", "bench/CROSS_MODAL.md"],
        "limits": (
            "Development-only synthetic visual-grid planning scaffold: latent_relay simulates exact state features, "
            "caption baseline parses coarse text only, no model/robotics/multimodal claim, JEPA synthetic track separate."
        ),
        "development_only": True,
        "confirmatory_claim": False,
        "jepa_synthetic_track_separate": True,
    }


def audit_feasibility(
    candidates: Sequence[Mapping[str, Any]],
    *,
    max_total_bytes: int = 1_500_000_000,
    max_peak_ram_bytes: int = 2_000_000_000,
) -> Dict[str, Any]:
    if not isinstance(candidates, (list, tuple)) or not candidates:
        raise ValueError("candidates must be a non-empty list")
    parsed: List[Dict[str, Any]] = []
    roles: List[str] = []
    for cand in candidates:
        if not isinstance(cand, Mapping):
            raise ValueError("candidate must be an object")
        role = cand.get("role")
        if role not in ("encoder", "planner"):
            raise ValueError(f"candidate.role must be encoder or planner, got {role!r}")
        cid = cand.get("id")
        revision = cand.get("revision")
        sha = cand.get("sha256")
        if not isinstance(cid, str) or not cid:
            raise ValueError("candidate.id must be a non-empty string")
        if not isinstance(revision, str) or not revision:
            raise ValueError("candidate.revision must be a non-empty string")
        if not isinstance(sha, str) or not _HEX64_RE.match(sha):
            raise ValueError("candidate.sha256 must be 64-char lowercase hex")
        for key in ("size_bytes", "peak_ram_bytes"):
            val = cand.get(key)
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise ValueError(f"candidate.{key} must be a positive int")
        for key in ("cpu_feasible", "phone_feasible"):
            if not isinstance(cand.get(key), bool):
                raise ValueError(f"candidate.{key} must be bool")
        roles.append(role)
        parsed.append(copy.deepcopy(dict(cand)))
    if set(roles) != {"encoder", "planner"}:
        raise ValueError("feasibility audit requires exactly one encoder and one planner candidate")
    if len(parsed) != 2:
        raise ValueError("feasibility audit expects one encoder and one planner candidate")
    total_bytes = sum(c["size_bytes"] for c in parsed)
    peak_ram = sum(c["peak_ram_bytes"] for c in parsed)
    rejected: List[Dict[str, Any]] = []
    for c in parsed:
        reasons = []
        if not c["cpu_feasible"]:
            reasons.append("not_cpu_feasible")
        if not c["phone_feasible"]:
            reasons.append("not_phone_feasible")
        if total_bytes > max_total_bytes:
            reasons.append("total_size_over_budget")
        if peak_ram > max_peak_ram_bytes:
            reasons.append("peak_ram_over_budget")
        if reasons:
            rejected.append({"role": c["role"], "id": c["id"], "reasons": reasons})
    eligible = not rejected
    canonical = {"candidates": parsed, "max_total_bytes": max_total_bytes, "max_peak_ram_bytes": max_peak_ram_bytes}
    return {
        "schema": FEASIBILITY_AUDIT_SCHEMA,
        "eligible": eligible,
        "roles": sorted(set(roles)),
        "candidate_manifest": parsed,
        "rejected": rejected,
        "budgets": {"max_total_bytes": max_total_bytes, "max_peak_ram_bytes": max_peak_ram_bytes},
        "audit_sha256": canonical_json_sha256(canonical),
        "development_only": True,
        "confirmatory_claim": False,
        "limits": "Metadata-only feasibility audit: no model download or device run; audit_sha256 binds candidate manifest only.",
    }
