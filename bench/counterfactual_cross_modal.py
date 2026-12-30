#!/usr/bin/env python3
"""U6 Counterfactual Cross-Modal World-Model Relay development scaffold.

Deterministic visual-grid tasks where a coarse text caption (start/goal/counts only) cannot
encode obstacle/key positions, while an exact simulated latent state planner can. Development-only:
no pretrained vision/planner model run, JEPA synthetic track stays separate, no confirmatory claim.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

CROSS_MODAL_SCHEMA = "neuralese.cross-modal-counterfactual.split.v1"
RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
CM_FAMILIES: Tuple[str, ...] = ("occluded_path", "key_route", "detour_choice")
CM_MODES: Tuple[str, ...] = ("oracle_latent", "latent_relay", "text_caption", "no_sender")
_DIRS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
_Z_95 = 1.959963984540054
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def split_hash(split: Any) -> str:
    return canonical_json_sha256(split)


def _bfs_path(grid: List[List[int]], start: Sequence[int], goal: Sequence[int], key: Optional[Sequence[int]]) -> Optional[List[str]]:
    size = len(grid)
    start_t = (int(start[0]), int(start[1]))
    goal_t = (int(goal[0]), int(goal[1]))
    key_t = (int(key[0]), int(key[1])) if key is not None else None
    start_state = (start_t[0], start_t[1], key_t is not None and start_t == key_t)
    q = deque([(start_state, [])])
    seen = {start_state}
    while q:
        state, path = q.popleft()
        if (state[0], state[1]) == goal_t and (key_t is None or state[2]):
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


def _simulate(grid: List[List[int]], start: Sequence[int], actions: Sequence[str], key: Optional[Sequence[int]]) -> Tuple[bool, Tuple[int, int], bool]:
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


def _make_item(family: str, rng: random.Random, idx: int) -> Dict[str, Any]:
    size = 4
    start = [0, 0]
    goal = [3, 3]
    grid = [[0] * size for _ in range(size)]
    key = None
    if family == "occluded_path":
        obstacle = rng.choice([[1, 0], [2, 0]])
        grid[obstacle[0]][obstacle[1]] = 1
    elif family == "key_route":
        key = [0, 2]
        if rng.random() < 0.5:
            grid[1][1] = 1
    elif family == "detour_choice":
        for obstacle in rng.choice([[[1, 0], [0, 2]], [[1, 0], [2, 1]]]):
            grid[obstacle[0]][obstacle[1]] = 1
    else:
        raise ValueError(f"unknown family {family!r}")
    path = _bfs_path(grid, start, goal, key)
    if path is None:
        raise RuntimeError("generated counterfactual task is unsolvable")
    obstacle_count = sum(1 for row in grid for v in row if v == 1)
    caption = (
        f"grid {size}x{size} start=({start[0]},{start[1]}) goal=({goal[0]},{goal[1]}) "
        f"obstacles={obstacle_count} key_present={str(key is not None).lower()}"
    )
    return {
        "id": f"{family}-{idx:04d}",
        "family": family,
        "prompt": (
            f"Counterfactual visual plan {idx}. {caption}. Cell 1=obstacle; key must be collected if present. "
            "Return JSON {\"actions\": [\"D\", ...]} to reach the goal."
        ),
        "caption": caption,
        "spec": {"grid": grid, "start": start, "goal": goal, "key": key},
    }


def generate_counterfactual_split(seed: int = 20261229, items_per_family: int = 2) -> Dict[str, Any]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    if isinstance(items_per_family, bool) or not isinstance(items_per_family, int) or items_per_family < 1:
        raise ValueError("items_per_family must be a positive int")
    rng = random.Random(seed)
    items = []
    for family in CM_FAMILIES:
        for idx in range(items_per_family):
            items.append(_make_item(family, rng, idx))
    return {
        "schema": CROSS_MODAL_SCHEMA,
        "split_id": f"cross-modal-counterfactual-dev-v1-seed{seed}",
        "version": "0.1-dev",
        "status": "development_only_not_frozen",
        "seed": int(seed),
        "families": list(CM_FAMILIES),
        "items": items,
        "description": "Development-only synthetic counterfactual visual-grid split; JEPA track separate; no model claim.",
    }


def oracle_answer(item: Mapping[str, Any]) -> Dict[str, Any]:
    spec = item["spec"]
    path = _bfs_path(spec["grid"], spec["start"], spec["goal"], spec.get("key"))
    if path is None:
        raise ValueError("task has no valid plan")
    return {"actions": path}


def _text_caption_answer(item: Mapping[str, Any]) -> Dict[str, Any]:
    m = re.search(r"start=\((\d+),(\d+)\) goal=\((\d+),(\d+)\)", item["caption"])
    if not m:
        raise ValueError("caption parse failed")
    ar, ac, gr, gc = [int(x) for x in m.groups()]
    actions: List[str] = []
    while ar != gr:
        actions.append("D" if gr > ar else "U")
        ar += 1 if gr > ar else -1
    while ac != gc:
        actions.append("R" if gc > ac else "L")
        ac += 1 if gc > ac else -1
    return {"actions": actions}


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
    actions = parsed.get("actions")
    if not isinstance(actions, list) or not all(isinstance(a, str) for a in actions):
        return {"passed": False, "reason": "answer.actions must be a list of direction strings"}
    spec = item["spec"]
    ok, end, has_key = _simulate(spec["grid"], spec["start"], actions, spec.get("key"))
    if not ok:
        return {"passed": False, "reason": "plan left bounds or hit an obstacle"}
    if end != tuple(spec["goal"]):
        return {"passed": False, "reason": "plan did not end at goal"}
    if spec.get("key") is not None and not has_key:
        return {"passed": False, "reason": "plan did not collect the key"}
    return {"passed": True, "reason": "valid plan"}


def _answer_mode(item: Mapping[str, Any], mode: str) -> Dict[str, Any]:
    if mode in ("oracle_latent", "latent_relay"):
        return oracle_answer(item)
    if mode == "text_caption":
        return _text_caption_answer(item)
    if mode == "no_sender":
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


def evaluate_cross_modal(
    split: Mapping[str, Any],
    *,
    modes: Sequence[str] = CM_MODES,
    seeds: Sequence[int] = (0,),
    source_commit: str,
    model_manifest: Any,
) -> Dict[str, Any]:
    if not isinstance(split, Mapping) or split.get("schema") != CROSS_MODAL_SCHEMA:
        raise ValueError(f"split schema must be {CROSS_MODAL_SCHEMA!r}")
    split_id = split.get("split_id")
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    items = split.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("split.items must be a non-empty list")
    mode_list = list(modes)
    if not mode_list or any(m not in CM_MODES for m in mode_list):
        raise ValueError(f"modes must be a non-empty subset of {CM_MODES}")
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
    for family in CM_FAMILIES:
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
        "study_id": "U6-COUNTERFACTUAL-WORLD-MODEL",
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
            "note": "development-only synthetic grid harness; text_caption uses coarse count-only captions; no pretrained encoder/planner run",
        },
        "deviations": [],
        "artifacts": ["bench/counterfactual_cross_modal.py", "bench/COUNTERFACTUAL_CROSS_MODAL.md"],
        "limits": (
            "Development-only counterfactual visual-grid scaffold: latent_relay simulates exact grid state, "
            "caption baseline ignores positions by construction; no multimodal/robotics claim, JEPA synthetic "
            "track separate, no hidden split or confirmatory claim."
        ),
        "development_only": True,
        "confirmatory_claim": False,
        "jepa_track_separate": True,
    }
