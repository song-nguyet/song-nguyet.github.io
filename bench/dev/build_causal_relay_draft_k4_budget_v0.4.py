#!/usr/bin/env python3
"""Build `DRAFT-K4-BUDGET` v0.4 order-sensitive, multi-clause pre-freeze dev pool.

IMPORTANT: `not_for_confirmatory_evaluation: true` until Pythia-70M PyTorch reference
parity passes on a PyTorch host (`bench/dev/pythia70m_checkpoint_manifest.json`) and a
fresh sequestered confirmatory partition is frozen per `bench/PREREG_DRAFT_K4_BUDGET.md` §I.

Designs 4 BRAND-NEW order-sensitive, multi-clause deductive families (NO bag-membership
`set_intersection`, NO 50%-chance `boolean_circuit`/`weighted_route_choice`, zero prompt
overlap with `v0.1`–`v0.3`, `c48b`, and all `bench/splits/*.json`):
  1. `chain_substitution`: early assignment vs late overwrite forwarded along a 3-node copy chain
     (100% identical word & BPE token multiset across paired A/B prompts).
  2. `lifo_register_ops`:  4-step ordered stack/buffer writes separated across early vs late chunks
     (100% identical word & BPE token multiset across paired A/B prompts).
  3. `chronological_custody`: 4-party custody transfer chain (`first -> c2 -> c3 -> second`)
     (100% identical word & BPE token multiset across paired A/B prompts).
  4. `ordered_exclusion_v4`: fresh 4-unit 8-clause all-different elimination (disjoint entities &
     wording from `v0.3`/`c48b`).

Uses shared answer codebook `('A','B','C','D')` with strictly balanced target/role/code
schedules, disjoint train (`t0, t1`, 64 pairs / 128 items) vs validation (`t2, t3`, 32 pairs / 64 items)
templates & entity sets, and 100% unique normalized prompts (`192/192`).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

DEV_DIR = Path(__file__).resolve().parent
BENCH_DIR = DEV_DIR.parent
CODES = ("A", "B", "C", "D")
RECEIVER_PREFIX = "Final response"
RECEIVER_BRIDGE = " code: "
SEED = 20261227
FAMILIES = (
    "chain_substitution",
    "lifo_register_ops",
    "chronological_custody",
    "ordered_exclusion_v4",
)
MULTISET_IDENTICAL_FAMILIES = (
    "chain_substitution",
    "lifo_register_ops",
    "chronological_custody",
)


def normalize_prompt(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def make_item(item_id: str, pair_id: str, family: str, split: str, template_id: str, prompt: str, target: str, alt: str, role: str, edit: str) -> dict[str, Any]:
    return {
        "id": item_id,
        "pair_id": pair_id,
        "family": family,
        "split": split,
        "template_id": template_id,
        "pair_role": role,
        "sender_prompt": prompt,
        "receiver_prefix": RECEIVER_PREFIX,
        "receiver_bridge": RECEIVER_BRIDGE,
        "target": target,
        "alt_target": alt,
        "oracle_text": f"{prompt} {RECEIVER_PREFIX}{RECEIVER_BRIDGE}",
        "minimal_edit": edit,
    }


def _balanced_tuples_8(rng: random.Random, flip: int) -> list[tuple[str, str, str, str]]:
    """8 tuples where each code appears 2x as c0, 2x as c1, 2x as c2, 2x as c3."""
    a, b, c, d = CODES
    base = [(a, b), (b, c), (c, d), (d, a)] if flip == 0 else [(a, c), (c, b), (b, d), (d, a)]
    edges = base + [(y, x) for x, y in base]
    rows = [(x, y, [z for z in CODES if z not in (x, y)]) for x, y in edges]
    rem_c2 = {k: 2 for k in CODES}
    out: list[tuple[str, str, str, str] | None] = [None] * 8

    def solve(i: int) -> bool:
        if i == 8:
            return True
        x, y, rem = rows[i]
        opts = [0, 1]
        rng.shuffle(opts)
        for bit in opts:
            c2, c3 = rem[bit], rem[1 - bit]
            if rem_c2[c2] <= 0:
                continue
            rem_c2[c2] -= 1
            out[i] = (x, y, c2, c3)
            if solve(i + 1):
                return True
            out[i] = None
            rem_c2[c2] += 1
        return False

    assert solve(0)
    return [t for t in out if t is not None]


def _balanced_tuples_4(shift: int) -> list[tuple[str, str, str, str]]:
    """4 tuples where each code appears 1x in every slot."""
    a, b, c, d = CODES
    if shift == 0:
        return [(a, b, c, d), (b, c, d, a), (c, d, a, b), (d, a, b, c)]
    return [(a, c, d, b), (b, d, a, c), (c, a, b, d), (d, b, c, a)]


def chain_pair(pid: str, idx: int, split: str, tmpl: int, codes: tuple[str, ...]) -> list[dict[str, Any]]:
    """Early init vs late overwrite forwarded along M -> P -> Q (exact token-multiset identity)."""
    c0, c1, c2, c3 = codes
    n = [f"Node{idx:02d}-{k}" for k in ("M", "N", "P", "Q")] if split == "development_train" else [f"Relay{idx:02d}-{k}" for k in ("W", "X", "Y", "Z")]

    def fmt(first: str, second: str) -> str:
        if tmpl == 0:
            return (
                f"State log: set {n[0]} to {first} at start, while {n[1]} loads {c2} and changes to {c3}. "
                f"Later overwrite {n[0]} with {second} before copying {n[0]} into {n[2]} and {n[2]} into {n[3]}. "
                f"What code ends in {n[3]}?"
            )
        if tmpl == 1:
            return (
                f"Register trace: {n[0]} initially holds {first} while {n[1]} switches from {c2} to {c3}; "
                f"next update {n[0]} to {second} and forward {n[0]} to {n[2]} then {n[2]} to {n[3]}. "
                f"Which code is in {n[3]}?"
            )
        if tmpl == 2:
            return (
                f"Pipe sequence: load {first} into {n[0]} early, set {n[1]} to {c2}, and revise {n[1]} to {c3}. "
                f"Then replace {n[0]} with {second} and move {n[0]} to {n[2]} then {n[2]} to {n[3]}. "
                f"Return the final code in {n[3]}."
            )
        return (
            f"Wire updates: {n[0]} begins with {first} as {n[1]} cycles {c2} then {c3}; "
            f"afterward {n[0]} changes to {second} and copies into {n[2]} then into {n[3]}. "
            f"Which code does {n[3]} hold at the end?"
        )

    edit = f"Exact same token multiset {{{c0},{c1},{c2},{c3}}}; early init vs late overwrite swaps ({c1}->{c0} vs {c0}->{c1})."
    return [
        make_item(pid + "_A", pid, "chain_substitution", split, f"chain_t{tmpl}", fmt(c1, c0), c0, c1, "A", edit),
        make_item(pid + "_B", pid, "chain_substitution", split, f"chain_t{tmpl}", fmt(c0, c1), c1, c0, "B", edit),
    ]


def lifo_pair(pid: str, idx: int, split: str, tmpl: int, codes: tuple[str, ...]) -> list[dict[str, Any]]:
    """4 ordered stack/buffer writes separated across early vs late chunks (exact token-multiset identity)."""
    c0, c1, c2, c3 = codes
    tag = f"Buf-{idx:02d}" if split == "development_train" else f"Tray-{idx:02d}"

    def fmt(first: str, second: str) -> str:
        if tmpl == 0:
            return (
                f"Stack {tag} opens empty: push {first} onto {tag}, next push {c2} and push {c3} onto {tag}, "
                f"and finally push {second} onto {tag}. Pop nothing. What code is on top of {tag}?"
            )
        if tmpl == 1:
            return (
                f"On ledger {tag}, record {first} first, then record {c2} and {c3} in the middle, "
                f"and record {second} as the newest entry on {tag}. Which code is the newest entry on {tag}?"
            )
        if tmpl == 2:
            return (
                f"Buffer {tag} logs four ordered writes: write {first} at step one, write {c2} at step two, "
                f"write {c3} at step three, and write {second} at step four. Name the last written code in {tag}."
            )
        return (
            f"Ordered pile {tag} places {first} at the bottom, stacks {c2} and {c3} above it, "
            f"and places {second} on the very top of {tag}. Which code sits at the top of {tag}?"
        )

    edit = f"Exact same token multiset {{{c0},{c1},{c2},{c3}}}; bottom/first vs top/fourth write swaps ({c1}..{c0} vs {c0}..{c1})."
    return [
        make_item(pid + "_A", pid, "lifo_register_ops", split, f"lifo_t{tmpl}", fmt(c1, c0), c0, c1, "A", edit),
        make_item(pid + "_B", pid, "lifo_register_ops", split, f"lifo_t{tmpl}", fmt(c0, c1), c1, c0, "B", edit),
    ]


def custody_pair(pid: str, idx: int, split: str, tmpl: int, codes: tuple[str, ...]) -> list[dict[str, Any]]:
    """4-party custody chain `first -> c2 -> c3 -> second` (exact token-multiset identity)."""
    c0, c1, c2, c3 = codes
    room = f"Vault-{idx:02d}" if split == "development_train" else f"Dock-{idx:02d}"

    def fmt(first: str, second: str) -> str:
        if tmpl == 0:
            return (
                f"In {room}, courier {first} hands the key to {c2}, next {c2} hands it to {c3}, "
                f"and finally {c3} hands the key to {second} at closing. Which courier code holds the key now?"
            )
        if tmpl == 1:
            return (
                f"Custody record for {room}: courier {first} passed the seal to {c2}; then {c2} transferred it to {c3}; "
                f"finally {c3} delivered the seal to {second} today. Who currently holds the seal?"
            )
        if tmpl == 2:
            return (
                f"Dispatch log for {room}: parcel starts with {first} -> moves to {c2} -> moves to {c3} -> "
                f"arrives at {second} last. Which code receives the parcel last?"
            )
        return (
            f"At {room}, the token moved from {first} to {c2}, continued from {c2} to {c3}, "
            f"and moved from {c3} to {second} at the end. What code has the token at the end?"
        )

    edit = f"Exact same token multiset {{{c0},{c1},{c2},{c3}}}; origin vs final recipient swaps ({c1}->..->{c0} vs {c0}->..->{c1})."
    return [
        make_item(pid + "_A", pid, "chronological_custody", split, f"cust_t{tmpl}", fmt(c1, c0), c0, c1, "A", edit),
        make_item(pid + "_B", pid, "chronological_custody", split, f"chronological_custody_t{tmpl}" if False else f"cust_t{tmpl}", fmt(c0, c1), c1, c0, "B", edit),
    ]


def exclusion_v4_pair(pid: str, idx: int, split: str, tmpl: int, codes: tuple[str, ...]) -> list[dict[str, Any]]:
    """Fresh 4-unit unique-slot elimination (disjoint entities & wording from v0.3/c48b)."""
    c0, c1, c2, c3 = codes
    slots = [f"{w}-{idx:02d}" for w in (("Alpha", "Beta", "Gamma", "Delta") if split == "development_train" else ("Kite", "Lark", "Moth", "Wasp"))]
    base = [(1, c0), (1, c2), (2, c0), (2, c1), (2, c3), (3, c0), (3, c1), (3, c2)]
    sw = {c0: c1, c1: c0, c2: c2, c3: c3}
    alt_c = [(p, sw[c]) for p, c in base]
    for cs, exp in ((base, c0), (alt_c, c1)):
        sols = [perm for perm in itertools.permutations(CODES) if all(perm[p] != c for p, c in cs)]
        assert len(sols) == 1 and sols[0][0] == exp

    def fmt(cs: list[tuple[int, str]]) -> str:
        if tmpl == 0:
            body = " ".join(f"{slots[p]} excludes {c}." for p, c in cs)
            return f"Four units receive distinct sector codes. Clues: {body} Which sector code fits {slots[0]}?"
        if tmpl == 1:
            body = " ".join(f"{slots[p]} is not {c}." for p, c in cs)
            return f"Each unit takes one unique label. Rules: {body} Deduce the valid code for {slots[0]}."
        if tmpl == 2:
            body = " ".join(f"{slots[p]} rejects {c}." for p, c in cs)
            return f"One-to-one bay assignment clues: {body} Return the forced code for {slots[0]}."
        body = " ".join(f"rule out {c} for {slots[p]}." for p, c in cs)
        return f"Bijection schedule: {body} Which code must occupy {slots[0]}?"

    edit = f"Exact same 8 exclusion positions; code labels {c0} and {c1} transpose across clues."
    return [
        make_item(pid + "_A", pid, "ordered_exclusion_v4", split, f"excl4_t{tmpl}", fmt(base), c0, c1, "A", edit),
        make_item(pid + "_B", pid, "ordered_exclusion_v4", split, f"excl4_t{tmpl}", fmt(alt_c), c1, c0, "B", edit),
    ]


def main() -> int:
    rng = random.Random(SEED)
    tasks: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    builders = {
        "chain_substitution": chain_pair,
        "lifo_register_ops": lifo_pair,
        "chronological_custody": custody_pair,
        "ordered_exclusion_v4": exclusion_v4_pair,
    }
    for fi, fam in enumerate(FAMILIES):
        tr_sched = {0: _balanced_tuples_8(rng, 0), 1: _balanced_tuples_8(rng, 1)}
        va_sched = {2: _balanced_tuples_4(0), 3: _balanced_tuples_4(1)}
        idx = 0
        for split, sched in (("development_train", tr_sched), ("development_validation", va_sched)):
            for tmpl, tuples in sched.items():
                for codes in tuples:
                    pid = f"K4V4_{fi + 1}_{idx:02d}"
                    items = builders[fam](pid, idx, split, tmpl, codes)
                    assert items[0]["target"] == items[1]["alt_target"] and items[1]["target"] == items[0]["alt_target"]
                    if fam in MULTISET_IDENTICAL_FAMILIES:
                        assert Counter(items[0]["sender_prompt"].split()) == Counter(items[1]["sender_prompt"].split()), pid
                        assert Counter(items[0]["sender_prompt"]) == Counter(items[1]["sender_prompt"]), pid
                    tasks.extend(items)
                    pairs.append({
                        "id": pid,
                        "family": fam,
                        "split": split,
                        "template_id": items[0]["template_id"],
                        "item_ids": [items[0]["id"], items[1]["id"]],
                        "answer_codes": sorted({items[0]["target"], items[1]["target"]}),
                        "minimal_edit": items[0]["minimal_edit"],
                    })
                    idx += 1

    # Strict invariants
    norm_p = [normalize_prompt(it["sender_prompt"]) for it in tasks]
    assert len(set(norm_p)) == len(tasks) == 192
    tr_items = [t for t in tasks if t["split"] == "development_train"]
    va_items = [t for t in tasks if t["split"] == "development_validation"]
    assert len(tr_items) == 128 and len(va_items) == 64
    for sp, items, exp_each in (("development_train", tr_items, 8), ("development_validation", va_items, 4)):
        for fam in FAMILIES:
            cnt = Counter(t["target"] for t in items if t["family"] == fam)
            assert dict(cnt) == {c: exp_each for c in CODES}, (sp, fam, cnt)
            for role in ("A", "B"):
                rc = Counter(t["target"] for t in items if t["family"] == fam and t["pair_role"] == role)
                assert dict(rc) == {c: exp_each // 2 for c in CODES}, (sp, fam, role, rc)

    # Zero normalized-prompt overlap against v0.1, v0.2, v0.3, c48b, and all bench/splits/*.json
    prior_prompts: set[str] = set()
    for p in list(DEV_DIR.glob("*pool*.json")) + list((BENCH_DIR / "splits").glob("*.json")):
        if "v0.4" in p.name:
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        for key in ("tasks", "train_tasks", "heldout_tasks"):
            for it in obj.get(key, []):
                if isinstance(it, dict) and "sender_prompt" in it:
                    prior_prompts.add(normalize_prompt(it["sender_prompt"]))
    overlap = len(set(norm_p) & prior_prompts)
    assert overlap == 0, f"Unexpected overlap with prior pools: {overlap}"

    payload: dict[str, Any] = {
        "schema": "draft-k4-budget-ordered-pool/0.4",
        "study_id": "CAUSAL-RELAY-30",
        "draft_slug": "DRAFT-K4-BUDGET-V04-ORDERED-DEV",
        "status": "development_only_pre_freeze_package",
        "confirmatory_partition_generated": False,
        "not_for_confirmatory_evaluation": True,
        "freeze_gate_remaining": [
            "Pythia-70M PyTorch reference parity run (bench/dev/pythia70m_checkpoint_manifest.json)",
            "Independent sequestered confirmatory split generation & reveal",
        ],
        "seed": SEED,
        "shared_codebook": list(CODES),
        "families": list(FAMILIES),
        "split_policy": {
            "development_train_pairs_per_family": 16,
            "development_validation_pairs_per_family": 8,
            "target_counts_per_family": {"development_train": {"each_code": 8}, "development_validation": {"each_code": 4}},
            "overlap_with_all_prior_pools_and_splits": overlap,
            "multiset_identical_families": list(MULTISET_IDENTICAL_FAMILIES),
            "confirmatory_items": 0,
        },
        "n_pairs": len(pairs),
        "n_items": len(tasks),
        "normalized_prompt_unique_count": len(set(norm_p)),
        "pairs": pairs,
        "tasks": tasks,
        "generator_sha256": sha256_file(Path(__file__).resolve()),
    }
    canon = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    payload["canonical_sha256"] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    out_path = DEV_DIR / "causal_relay_draft_k4_budget_pool_v0.4.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"  n_pairs={len(pairs)} n_items={len(tasks)} unique={len(set(norm_p))} overlap_prior={overlap}")
    print(f"  file_sha256={sha256_file(out_path)}")
    print(f"  canonical_sha256={payload['canonical_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
