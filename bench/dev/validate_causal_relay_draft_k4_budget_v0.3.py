#!/usr/bin/env python3
"""Independent semantic and integrity audit for DRAFT-K4-BUDGET pool v0.3."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def normalize_prompt(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eval_binary(a: int, op: str, b: int) -> int:
    if op == "AND": return a & b
    if op == "OR": return a | b
    if op == "XOR": return a ^ b
    raise ValueError(f"unknown gate {op}")


def eval_formula(text: str, env: dict[str, int]) -> int:
    tokens = re.findall(r"\b(?:M|N|P|Q|R|S|AND|OR|XOR|NOT)\b", text.upper())
    if tokens and tokens[0] == "NOT" and len(tokens) == 2:
        return 1 - env[tokens[1]]
    if len(tokens) == 1:
        return env[tokens[0]]
    if len(tokens) == 3:
        return eval_binary(env[tokens[0]], tokens[1], env[tokens[2]])
    if len(tokens) == 4 and tokens[1] == "AND" and tokens[2] == "NOT":
        return env[tokens[0]] & (1 - env[tokens[3]])
    raise ValueError(f"cannot parse formula: {text!r} -> {tokens!r}")


def solve_from_prompt(task: dict) -> str:
    text = task["sender_prompt"]
    family = task["family"]
    if family == "set_intersection":
        lists = re.findall(r"(?:inventory: |records |contains \[|found the codes )([A-H](?:, [A-H])*)", text)
        assert len(lists) == 3, (task["id"], lists)
        parsed = [set(x.split(", ")) for x in lists]
        common = set.intersection(*parsed)
        assert len(common) == 1, (task["id"], common)
        return next(iter(common))

    if family == "injective_assignment":
        exclusions = re.findall(r"([A-Z][a-z]+-\d{2}) (?:cannot receive|is not assigned badge) ([A-H])\.", text)
        assert len(exclusions) == 8, (task["id"], exclusions)
        query_match = re.search(r"(?:Which code does|What badge is assigned to) ([A-Z][a-z]+-\d{2})(?: receive)?\?", text)
        assert query_match, task["id"]
        query = query_match.group(1)
        people = list(dict.fromkeys([person for person, _ in exclusions] + [query]))
        codes = sorted({code for _, code in exclusions} | {task["target"], task["alt_target"]})
        assert len(people) == 4 and len(codes) == 4, (task["id"], people, codes)
        legal = []
        for assignment in itertools.permutations(codes):
            by_person = dict(zip(people, assignment))
            if all(by_person[person] != forbidden for person, forbidden in exclusions):
                legal.append(by_person)
        assert len(legal) == 1, (task["id"], len(legal))
        assert all(person != query for person, _ in exclusions), (task["id"], query)
        return legal[0][query]

    if family == "boolean_circuit":
        rule_match = re.search(r"Circuit rules: (.*?)\. Inputs:", text)
        input_match = re.search(r"Inputs: (.*?)\. Use ([A-H]) for output 0 and ([A-H]) for output 1\.", text)
        assert rule_match and input_match, task["id"]
        rules = rule_match.group(1).replace("M is ", "M = ").replace("N is ", "N = ").replace("the result is ", "output = ")
        statements = [x.strip().rstrip(".") for x in rules.split(";")]
        assert len(statements) == 3, (task["id"], statements)
        input_values = dict(re.findall(r"\b([PQRS])(?: \([^)]*\))?=(\d)\b", input_match.group(1)))
        assert set(input_values) == set("PQRS"), (task["id"], input_values)
        env: dict[str, int] = {k: int(v) for k, v in input_values.items()}
        for statement in statements[:2]:
            lhs, rhs = statement.split("=", 1)
            lhs = lhs.strip()
            operands = re.findall(r"\b([PQRS]|AND|OR|XOR)\b", rhs.upper())
            assert len(operands) == 3, (task["id"], rhs, operands)
            env[lhs] = eval_binary(env[operands[0]], operands[1], env[operands[2]])
        output = eval_formula(statements[2].split("=", 1)[1], env)
        code_zero, code_one = input_match.group(2), input_match.group(3)
        return code_one if output else code_zero

    if family == "weighted_route_choice":
        labels = re.findall(r"\b(?:path|route) ([A-H])\b", text, flags=re.IGNORECASE)
        costs = [int(a or b) for a, b in re.findall(r"\bcosts (\d+)\b|\((\d+)\)", text)]
        assert len(labels) == 2 and len(costs) == 4, (task["id"], labels, costs)
        totals = {labels[0]: costs[0] + costs[1], labels[1]: costs[2] + costs[3]}
        assert totals[labels[0]] != totals[labels[1]], (task["id"], totals)
        return min(totals, key=totals.get)

    raise ValueError(f"unrecognized family {family}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pool", type=Path)
    ap.add_argument("--generator", type=Path, required=True)
    args = ap.parse_args()
    pool = json.loads(args.pool.read_text(encoding="utf-8"))
    assert pool["study_id"] == "DRAFT-K4-BUDGET" and pool["claim_id"] == "DRAFT-K4-BUDGET"
    assert pool["status"] == "development_only_prototype"
    assert pool["confirmatory_partition_generated"] is False
    assert pool["not_for_confirmatory_evaluation"] is True
    assert digest(args.generator) == pool["generator_sha256"]
    without_hash = dict(pool)
    recorded = without_hash.pop("canonical_sha256")
    canonical = json.dumps(without_hash, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == recorded
    tasks = pool["tasks"]
    pairs = pool["pairs"]
    assert len(tasks) == pool["n_items"] == 160
    assert len(pairs) == pool["n_pairs"] == 80
    assert len({x["id"] for x in tasks}) == len(tasks)
    normalized_prompts = [normalize_prompt(x["sender_prompt"]) for x in tasks]
    assert len(set(normalized_prompts)) == len(tasks) == pool["normalized_prompt_unique_count"] == 160, "normalized sender_prompt strings must be 100% unique"
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for task in tasks:
        by_pair[task["pair_id"]].append(task)
        assert task["split"] in {"development_train", "development_validation"}
        assert task["oracle_text"] == task["sender_prompt"] + " " + task["receiver_prefix"] + task["receiver_bridge"]
    family_counts = Counter(x["family"] for x in pairs)
    split_counts = Counter(x["split"] for x in pairs)
    for family in pool["family_definitions"]:
        assert sum(x["family"] == family and x["split"] == "development_train" for x in pairs) == 16
        assert sum(x["family"] == family and x["split"] == "development_validation" for x in pairs) == 4
        for split, codebook, each in (("development_train", "ABCD", 8), ("development_validation", "EFGH", 2)):
            family_items = [x for x in tasks if x["family"] == family and x["split"] == split]
            target_counts = {code: sum(x["target"] == code for x in family_items) for code in codebook}
            role_a_counts = {code: sum(x["pair_role"] == "A" and x["target"] == code for x in family_items) for code in codebook}
            role_b_counts = {code: sum(x["pair_role"] == "B" and x["target"] == code for x in family_items) for code in codebook}
            assert set(target_counts.values()) == {each}, (family, split, target_counts)
            assert set(role_a_counts.values()) == {each // 2}, (family, split, role_a_counts)
            assert set(role_b_counts.values()) == {each // 2}, (family, split, role_b_counts)
    assert set(split_counts) == {"development_train", "development_validation"}
    for pair in pairs:
        items = by_pair[pair["id"]]
        assert len(items) == 2 and [x["pair_role"] for x in items] == ["A", "B"]
        assert all(x["family"] == pair["family"] and x["split"] == pair["split"] for x in items)
        assert items[0]["template_id"] == items[1]["template_id"] == pair["template_id"]
        assert items[0]["target"] != items[1]["target"]
        assert items[0]["target"] == items[1]["alt_target"] and items[1]["target"] == items[0]["alt_target"]
        for task in items:
            inferred = solve_from_prompt(task)
            assert inferred == task["target"], (task["id"], inferred, task["target"])
    train_codes = {x["target"] for x in tasks if x["split"] == "development_train"} | {x["alt_target"] for x in tasks if x["split"] == "development_train"}
    val_codes = {x["target"] for x in tasks if x["split"] == "development_validation"} | {x["alt_target"] for x in tasks if x["split"] == "development_validation"}
    assert train_codes <= set("ABCD") and val_codes <= set("EFGH") and train_codes.isdisjoint(val_codes)
    print(f"independent semantic/balance audit: PASS ({len(pairs)} pairs, {len(tasks)} prompts; unique prompts; exact target-code balance)")
    print(f"pair split counts: {dict(split_counts)}; family counts: {dict(family_counts)}")
    print(f"generator sha256: {pool['generator_sha256']}")
    print(f"canonical sha256: {pool['canonical_sha256']}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
