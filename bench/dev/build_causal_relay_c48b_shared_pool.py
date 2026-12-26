#!/usr/bin/env python3
"""Build development-only shared-codebook 2-family pool for CAUSAL-RELAY-28 (C51 / C48b).

Strictly a **development-only diagnostic pilot** (`not_for_confirmatory_evaluation: true`),
NOT a confirmatory freeze of `DRAFT-K4-BUDGET`. Keeps `v0.1`–`v0.3` byte-for-byte untouched.

Isolates the two confounds discovered in C48 (`CAUSAL-RELAY-25`):
  1. Keeps ONLY the two `B0`-solvable families from C48 (`injective_assignment`: 100% bin,
     `set_intersection`: 62.5% bin), excluding the two 50%-chance families (`boolean_circuit`,
     `weighted_route_choice`).
  2. Uses a **shared answer codebook** `('A','B','C','D')` across `development_train`
     (`t0, t1`, 64 pairs / 128 items) and `development_validation` (`t2, t3`, 32 pairs / 64 items)
     while keeping templates, person identifiers, and normalized prompts 100% disjoint.
"""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

DEV_DIR = Path(__file__).resolve().parent
_V03_PATH = DEV_DIR / "build_causal_relay_draft_k4_budget_v0.3.py"
_spec = importlib.util.spec_from_file_location("v03_builder", _V03_PATH)
assert _spec and _spec.loader
v03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v03)

SHARED_CODES = ("A", "B", "C", "D")
SOLVABLE_FAMILIES = ("set_intersection", "injective_assignment")
SEED = 20261226


def _balanced_perms_16(rng: random.Random) -> list[tuple[str, str, str, str]]:
    """Select 16 distinct 4-tuples from S_4 with 4 occurrences of each code per slot."""
    # Exact balanced Latin-derived partition: all 12 ordered (c0, c1) pairs appear once,
    # plus 4 extra (c0, c1) forming a perfect matching {(A,B),(B,C),(C,D),(D,A)} with flipped (c2,c3).
    all_pairs = [(a, b) for a in SHARED_CODES for b in SHARED_CODES if a != b]
    extra_cycle = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")]
    rows = [(a, b, [c for c in SHARED_CODES if c not in (a, b)]) for a, b in all_pairs + extra_cycle]
    assert len(rows) == 16
    # Assign (c2, c3) orderings to equalize c2 count = 4 for every code via exact backtracking.
    rem_c2 = {c: 4 for c in SHARED_CODES}
    used: set[tuple[str, str, str, str]] = set()
    order = list(range(16))
    rng.shuffle(order)
    out: list[tuple[str, str, str, str] | None] = [None] * 16

    def solve(k: int) -> bool:
        if k == 16:
            return True
        idx = order[k]
        a, b, rem = rows[idx]
        opts = [0, 1]
        rng.shuffle(opts)
        for bit in opts:
            c2, c3 = rem[bit], rem[1 - bit]
            tup = (a, b, c2, c3)
            if tup in used or rem_c2[c2] <= 0:
                continue
            used.add(tup)
            rem_c2[c2] -= 1
            out[idx] = tup
            if solve(k + 1):
                return True
            out[idx] = None
            rem_c2[c2] += 1
            used.remove(tup)
        return False

    assert solve(0), "Failed to find balanced 16-tuple schedule"
    return [t for t in out if t is not None]


def _balanced_perms_8(cycle_shift: int, rng: random.Random) -> list[tuple[str, str, str, str]]:
    """Select 8 distinct 4-tuples with 2 occurrences of each code per slot."""
    a, b, c, d = SHARED_CODES
    base = [(a, b), (b, c), (c, d), (d, a)] if cycle_shift == 0 else [(a, c), (c, b), (b, d), (d, a)]
    edges = base + [(y, x) for x, y in base]
    rows = [(x, y, [z for z in SHARED_CODES if z not in (x, y)]) for x, y in edges]
    rem_c2 = {code: 2 for code in SHARED_CODES}
    out: list[tuple[str, str, str, str] | None] = [None] * 8

    def solve(k: int) -> bool:
        if k == 8:
            return True
        x, y, rem = rows[k]
        opts = [0, 1]
        rng.shuffle(opts)
        for bit in opts:
            c2, c3 = rem[bit], rem[1 - bit]
            if rem_c2[c2] <= 0:
                continue
            rem_c2[c2] -= 1
            out[k] = (x, y, c2, c3)
            if solve(k + 1):
                return True
            out[k] = None
            rem_c2[c2] += 1
        return False

    assert solve(0), "Failed to find balanced 8-tuple schedule"
    return [t for t in out if t is not None]


def main() -> int:
    rng = random.Random(SEED)
    tasks: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []

    for fam_i, fam in enumerate(SOLVABLE_FAMILIES):
        # Train: 16 pairs t0 + 16 pairs t1 = 32 pairs (64 items)
        tr_sched = {0: _balanced_perms_16(rng), 1: _balanced_perms_16(rng)}
        # Val: 8 pairs t2 + 8 pairs t3 = 16 pairs (32 items)
        va_sched = {2: _balanced_perms_8(0, rng), 3: _balanced_perms_8(1, rng)}

        local_idx = 0
        for split, sched in (("development_train", tr_sched), ("development_validation", va_sched)):
            for tmpl, tuples in sched.items():
                for codes in tuples:
                    pair_id = f"C48B_{fam_i + 1}_{local_idx:02d}"
                    if fam == "set_intersection":
                        items = v03.set_intersection_pair(pair_id, local_idx, split, tmpl, codes)
                    else:
                        items = v03.assignment_pair(pair_id, local_idx, split, tmpl, codes)
                    v03.check_pair(items)
                    tasks.extend(items)
                    pairs.append({
                        "id": pair_id,
                        "family": fam,
                        "split": split,
                        "template_id": items[0]["template_id"],
                        "item_ids": [items[0]["id"], items[1]["id"]],
                        "answer_codes": sorted({items[0]["target"], items[1]["target"]}),
                        "minimal_edit": items[0]["minimal_edit"],
                    })
                    local_idx += 1

    # Strict invariants
    norm_prompts = [v03.normalize_prompt(it["sender_prompt"]) for it in tasks]
    assert len(set(norm_prompts)) == len(tasks), f"Duplicate normalized prompts: {len(set(norm_prompts))} vs {len(tasks)}"
    tr_items = [t for t in tasks if t["split"] == "development_train"]
    va_items = [t for t in tasks if t["split"] == "development_validation"]
    assert len(tr_items) == 128 and len(va_items) == 64
    for sp, items, expected_each in (("development_train", tr_items, 16), ("development_validation", va_items, 8)):
        for fam in SOLVABLE_FAMILIES:
            cnt = Counter(t["target"] for t in items if t["family"] == fam)
            assert dict(cnt) == {c: expected_each for c in SHARED_CODES}, f"{sp}/{fam}: {cnt}"
            for role in ("A", "B"):
                rc = Counter(t["target"] for t in items if t["family"] == fam and t["pair_role"] == role)
                assert dict(rc) == {c: expected_each // 2 for c in SHARED_CODES}, f"{sp}/{fam}/{role}: {rc}"
    tr_tmpls = {t["template_id"] for t in tr_items}
    va_tmpls = {t["template_id"] for t in va_items}
    assert tr_tmpls.isdisjoint(va_tmpls), (tr_tmpls, va_tmpls)

    # Verify set_intersection uniqueness across train & val (and no prompt matches v0.3!)
    v03_pool = json.loads((DEV_DIR / "causal_relay_draft_k4_budget_pool_v0.3.json").read_text(encoding="utf-8"))
    v03_prompts = {v03.normalize_prompt(t["sender_prompt"]) for t in v03_pool["tasks"]}
    overlap_v03 = len(set(norm_prompts) & v03_prompts)

    payload: dict[str, Any] = {
        "schema": "draft-k4-budget-c48b-shared-dev-pool/1.0",
        "study_id": "CAUSAL-RELAY-28",
        "draft_slug": "DRAFT-K4-BUDGET-DEV-PILOT-C48B",
        "status": "development_only_prototype",
        "confirmatory_partition_generated": False,
        "not_for_confirmatory_evaluation": True,
        "pilot_use": "Isolate disjoint-codebook & unsolvable-family confounds observed in C48 (CAUSAL-RELAY-25). Exposed dev pool only.",
        "seed": SEED,
        "shared_codebook": list(SHARED_CODES),
        "families": list(SOLVABLE_FAMILIES),
        "excluded_50pct_chance_families": ["boolean_circuit", "weighted_route_choice"],
        "split_policy": {
            "development_train_pairs_per_family": 32,
            "development_validation_pairs_per_family": 16,
            "train_templates": sorted(tr_tmpls),
            "validation_templates": sorted(va_tmpls),
            "answer_codebooks": {"development_train": list(SHARED_CODES), "development_validation": list(SHARED_CODES)},
            "target_counts_per_family": {"development_train": {"each_code": 16}, "development_validation": {"each_code": 8}},
            "person_ids_disjoint": {"train": "Nia/Oren/Pia/Quin (00..31)", "val": "Tavi/Uma/Vero/Wren (32..47)"},
            "overlap_with_v03_prompts": overlap_v03,
            "confirmatory_items": 0,
        },
        "n_pairs": len(pairs),
        "n_items": len(tasks),
        "normalized_prompt_unique_count": len(set(norm_prompts)),
        "pairs": pairs,
        "tasks": tasks,
        "generator_sha256": v03.sha256_file(Path(__file__).resolve()),
        "v03_builder_sha256": v03.sha256_file(_V03_PATH),
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    payload["canonical_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    out_path = DEV_DIR / "causal_relay_c48b_shared_pool.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    file_sha = v03.sha256_file(out_path)
    print(f"Wrote {out_path}")
    print(f"  n_pairs={len(pairs)} n_items={len(tasks)} unique={len(set(norm_prompts))} overlap_v03={overlap_v03}")
    print(f"  file_sha256={file_sha}")
    print(f"  canonical_sha256={payload['canonical_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
