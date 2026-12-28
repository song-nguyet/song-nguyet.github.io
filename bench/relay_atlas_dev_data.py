#!/usr/bin/env python3
"""Build and screen fresh development data for the Relay Atlas pilot."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

try:
    from .big_bets.contamination import extract_rows, jaccard, normalize, tokens
except ImportError:
    from big_bets.contamination import extract_rows, jaccard, normalize, tokens

SUITE_SCHEMA = "neuralese.relay-atlas.dev-suite.v1"
TASK_FAMILIES = ["compass_turn", "season_cycle", "color_mix", "weekday_next"]
DEFAULT_THRESHOLD = 0.9

_TASKS: dict[str, list[tuple[tuple[str, str], tuple[str, str]]]] = {
    "compass_turn": [
        (
            ("Set the compass to north, then make a quarter-turn clockwise.", "east"),
            ("From a south-facing start, rotate the needle through one clockwise quadrant.", "west"),
        ),
        (
            ("A dial points east. Move one quarter-turn counterclockwise.", "north"),
            ("Begin at west; swing the pointer a single counterclockwise quarter.", "south"),
        ),
        (
            ("One counterclockwise quarter-turn follows a north bearing.", "west"),
            ("Start with east on the dial and rotate one clockwise quarter.", "south"),
        ),
        (
            ("The compass starts at west. Advance a quarter-turn in the clockwise direction.", "north"),
            ("With the needle at south, make one quarter rotation counter to the clock.", "east"),
        ),
    ],
    "season_cycle": [
        (
            ("Take winter as the starting season and move one step forward in the yearly cycle.", "spring"),
            ("After summer, identify the season that immediately follows it.", "autumn"),
        ),
        (
            ("Advance the calendar by one season from autumn.", "winter"),
            ("The cycle begins at spring; name its next seasonal position.", "summer"),
        ),
        (
            ("Move backward once in the cycle, starting from spring.", "winter"),
            ("From autumn, step back one place around the annual sequence.", "summer"),
        ),
        (
            ("The yearly cycle is traversed in reverse from winter by one position.", "autumn"),
            ("Starting at summer, move to the preceding season in the cycle.", "spring"),
        ),
    ],
    "color_mix": [
        (
            ("Combine the pigments red and blue in equal amounts; report the traditional mixed shade.", "violet"),
            ("A painter blends yellow with red. Which standard secondary shade is produced?", "orange"),
        ),
        (
            ("Mix blue pigment with yellow pigment and name the resulting conventional shade.", "green"),
            ("Add white pigment to red, using the basic classroom color-mixing rule.", "pink"),
        ),
        (
            ("A palette contains blue plus red in equal measure. Give the usual mixture name.", "violet"),
            ("The recipe uses yellow together with blue. State its familiar blended color.", "green"),
        ),
        (
            ("For a simple paint exercise, combine red with yellow and name the output.", "orange"),
            ("A small quantity of white is stirred into red paint; identify the resulting shade.", "pink"),
        ),
    ],
    "weekday_next": [
        (
            ("The week is ordered Monday through Sunday. Advance one day from Monday.", "tuesday"),
            ("In the same seven-day cycle, move forward once from Wednesday.", "thursday"),
        ),
        (
            ("What day follows Friday when the week wraps around after Sunday?", "saturday"),
            ("Starting on Sunday, continue the weekly sequence by one day.", "monday"),
        ),
        (
            ("Move one place backward from Monday in a repeating weekly calendar.", "sunday"),
            ("In reverse order, which day comes immediately before Wednesday?", "tuesday"),
        ),
        (
            ("A weekly schedule is read backward. Step once before Friday.", "thursday"),
            ("Go back a single day from Sunday in the repeating seven-day cycle.", "saturday"),
        ),
    ],
}

_RECEIVER_PROMPTS: dict[str, list[str]] = {
    "compass_turn": [
        "Using the sender's compass note, return the final heading. Choose one: north, east, south, west.",
        "Which bearing should the sender's operation produce? Answer exactly one of north / east / south / west.",
        "Read the upstream navigation instruction and state its resulting direction from this set: north, east, south, west.",
        "Give only the terminal compass point encoded by the sender's task; valid labels are north, east, south, west.",
    ],
    "season_cycle": [
        "From the sender's seasonal rule, give the resulting season. Choose: spring, summer, autumn, winter.",
        "Which season is reached by the upstream calendar operation? Reply with one label: winter, spring, summer, autumn.",
        "Use the sender's cycle instruction and return just one of these seasons: autumn; winter; spring; summer.",
        "Name the seasonal position produced by the transmitted rule, selecting from spring / autumn / winter / summer.",
    ],
    "color_mix": [
        "Return the pigment result of the sender's blend. Choose one shade: violet, orange, green, pink.",
        "What color follows from the upstream mixture? Answer exactly one of [pink, green, orange, violet].",
        "Consult the sender's two-pigment recipe and provide a single output: violet / green / pink / orange.",
        "Give only the resulting shade encoded by the mix, selecting among orange; violet; pink; green.",
    ],
    "weekday_next": [
        "From the sender's calendar instruction, return the day reached. Choose one: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday.",
        "Which weekday is indicated by the upstream step? Answer exactly one: Sunday / Monday / Tuesday / Wednesday / Thursday / Friday / Saturday.",
        "Read the weekly-cycle operation and provide its resulting day from this set: Thursday, Saturday, Monday, Sunday, Tuesday, Friday, Wednesday.",
        "Give only the weekday produced by the sender's rule; valid labels are Wednesday, Monday, Saturday, Tuesday, Sunday, Thursday, Friday.",
    ],
}

_ALIGNMENT_WORDS = {
    "times": ["early morning", "midday", "late afternoon", "evening"],
    "people": ["courier", "botanist", "surveyor", "archivist"],
    "objects": ["brass compass", "folded chart", "wooden ruler", "glass vial", "field notebook", "wool scarf", "tin lantern", "stone sample"],
    "places": ["riverside cabin", "north observatory", "old library", "market hall", "coastal station", "garden shed", "rail platform", "map room"],
    "observations": ["the current's direction", "a distant bell", "the cloud cover", "the soil color", "a passing train", "the day's rainfall", "the harbor tide", "a trail marker"],
    "records": ["travel journal", "daily ledger", "maintenance log", "weather book"],
}


def canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _alignment_rows(seed: int) -> dict[str, list[dict[str, str]]]:
    combinations = list(itertools.product(
        _ALIGNMENT_WORDS["times"],
        _ALIGNMENT_WORDS["people"],
        _ALIGNMENT_WORDS["objects"],
        _ALIGNMENT_WORDS["places"],
        _ALIGNMENT_WORDS["observations"],
        _ALIGNMENT_WORDS["records"],
    ))
    rng = random.Random(seed ^ 0xA71A5)
    selected = rng.sample(combinations, 128)
    rows = [
        {
            "id": f"atlas-align-{index:03d}",
            "text": f"At {time}, the {person} placed a {obj} near the {place}, then noted {observation} in a {record}.",
        }
        for index, (time, person, obj, place, observation, record) in enumerate(selected, start=1)
    ]
    return {"fit": rows[:96], "val": rows[96:]}


def build_dev_suite(seed: int = 20261227) -> dict[str, Any]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    items: list[dict[str, str]] = []
    for family in TASK_FAMILIES:
        pairs = _TASKS[family]
        receiver_prompts = _RECEIVER_PROMPTS[family]
        if len(pairs) != 4 or len(receiver_prompts) != 4:
            raise RuntimeError(f"family {family} must declare exactly four scenarios")
        for scenario_index, pair in enumerate(pairs, start=1):
            scenario_id = f"atlas-dev-{family}-{scenario_index:02d}"
            receiver_prompt = receiver_prompts[scenario_index - 1]
            targets = (pair[0][1], pair[1][1])
            if targets[0] == targets[1]:
                raise RuntimeError(f"scenario {scenario_id} needs two distinct targets")
            for variant_index, (sender_prompt, target) in enumerate(pair):
                alternate = targets[1 - variant_index]
                items.append({
                    "id": f"{scenario_id}-{variant_index + 1}",
                    "scenario_id": scenario_id,
                    "family": family,
                    "variant": str(variant_index + 1),
                    "sender_prompt": sender_prompt,
                    "receiver_prompt": receiver_prompt,
                    "target": target,
                    "alternate": alternate,
                })
    return {
        "schema": SUITE_SCHEMA,
        "seed": seed,
        "evidence_class": "development_exploratory",
        "task_families": list(TASK_FAMILIES),
        "alignment": _alignment_rows(seed),
        "items": items,
    }


def _prompt_entries(suite: Mapping[str, Any]) -> tuple[list[dict[str, str]], list[str]]:
    errors: list[str] = []
    items = suite.get("items")
    if not isinstance(items, list):
        return [], ["items must be a list"]
    entries: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            errors.append(f"item {index} must be a mapping")
            continue
        item_id = item.get("id")
        scenario_id = item.get("scenario_id")
        if not isinstance(item_id, str) or not item_id.strip():
            errors.append(f"item {index} has blank item id")
            item_id = f"item-{index}"
        elif item_id in seen_ids:
            errors.append(f"duplicate item id: {item_id}")
        else:
            seen_ids.add(item_id)
        if not isinstance(scenario_id, str) or not scenario_id.strip():
            errors.append(f"item {item_id} has blank scenario id")
            scenario_id = f"scenario-{index}"
        for field in ("sender_prompt", "receiver_prompt"):
            prompt = item.get(field)
            if not isinstance(prompt, str) or not prompt.strip():
                errors.append(f"item {item_id} has blank prompt: {field}")
                continue
            entries.append({
                "item_id": item_id,
                "scenario_id": scenario_id,
                "prompt_type": field,
                "prompt": prompt,
                "normalized": normalize(prompt),
            })
    return entries, errors


def _intentional_pair_duplicate(a: Mapping[str, str], b: Mapping[str, str]) -> bool:
    return (
        a["scenario_id"] == b["scenario_id"]
        and a["prompt_type"] == "receiver_prompt"
        and b["prompt_type"] == "receiver_prompt"
    )


def scan_against_existing(
    suite: Mapping[str, Any],
    splits_dir: Path | str,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    entries, structural_errors = _prompt_entries(suite)
    normalized_entries = [(entry, tokens(entry["prompt"])) for entry in entries]

    in_suite_exact: list[dict[str, str]] = []
    in_suite_near: list[dict[str, Any]] = []
    for first_index, (first, first_tokens) in enumerate(normalized_entries):
        for second, second_tokens in normalized_entries[first_index + 1:]:
            if _intentional_pair_duplicate(first, second):
                continue
            if first["normalized"] == second["normalized"]:
                in_suite_exact.append({
                    "item_a": first["item_id"],
                    "prompt_a": first["prompt_type"],
                    "item_b": second["item_id"],
                    "prompt_b": second["prompt_type"],
                })
            elif len(first_tokens) >= 3 and len(second_tokens) >= 3:
                similarity = jaccard(first_tokens, second_tokens)
                if similarity >= threshold:
                    in_suite_near.append({
                        "item_a": first["item_id"],
                        "prompt_a": first["prompt_type"],
                        "item_b": second["item_id"],
                        "prompt_b": second["prompt_type"],
                        "jaccard": round(similarity, 6),
                    })

    existing_rows: list[dict[str, str]] = []
    existing_files: list[str] = []
    root = Path(splits_dir)
    for path in sorted(root.rglob("*.json")) if root.is_dir() else []:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not read split JSON {path}: {exc}") from exc
        existing_files.append(str(path))
        for split_name, text in extract_rows(payload):
            existing_rows.append({
                "file": str(path),
                "split": split_name,
                "text": text,
                "normalized": normalize(text),
                "tokens": tokens(text),
            })

    exact_matches: list[dict[str, str]] = []
    near_matches: list[dict[str, Any]] = []
    for entry, new_tokens in normalized_entries:
        for old in existing_rows:
            if entry["normalized"] == old["normalized"]:
                exact_matches.append({
                    "item_id": entry["item_id"],
                    "prompt_type": entry["prompt_type"],
                    "split_file": old["file"],
                    "split": old["split"],
                })
            elif len(new_tokens) >= 3 and len(old["tokens"]) >= 3:
                similarity = jaccard(new_tokens, old["tokens"])
                if similarity >= threshold:
                    near_matches.append({
                        "item_id": entry["item_id"],
                        "prompt_type": entry["prompt_type"],
                        "split_file": old["file"],
                        "split": old["split"],
                        "jaccard": round(similarity, 6),
                    })
    return {
        "schema": "neuralese.relay-atlas-contamination-scan.v1",
        "threshold": threshold,
        "existing_files": existing_files,
        "existing_rows": len(existing_rows),
        "new_prompt_count": len(entries),
        "structural_errors": structural_errors,
        "exact_matches": exact_matches,
        "near_matches": near_matches,
        "in_suite_exact_duplicates": in_suite_exact,
        "in_suite_near_matches": in_suite_near,
    }


def assert_clean_suite(suite: Mapping[str, Any], splits_dir: Path | str) -> None:
    report = scan_against_existing(suite, splits_dir)
    failures: list[str] = []
    for key in (
        "structural_errors",
        "exact_matches",
        "near_matches",
        "in_suite_exact_duplicates",
        "in_suite_near_matches",
    ):
        if report[key]:
            failures.append(f"{key}={len(report[key])}")
    if failures:
        raise ValueError("Relay Atlas suite failed contamination gate: " + ", ".join(failures))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--splits-dir", type=Path, default=Path(__file__).resolve().parent / "splits")
    parser.add_argument("--out", type=Path, required=True, help="new suite path; existing files are never overwritten")
    args = parser.parse_args(argv)
    if args.out.exists():
        print(f"error: refusing to overwrite existing suite: {args.out}", file=sys.stderr)
        return 2
    suite = build_dev_suite(args.seed)
    report = scan_against_existing(suite, args.splits_dir)
    try:
        assert_clean_suite(suite, args.splits_dir)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(suite, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(json.dumps({
        "out": str(args.out),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "canonical_sha256": canonical_sha256(suite),
        "item_count": len(suite["items"]),
        "alignment_fit_count": len(suite["alignment"]["fit"]),
        "alignment_val_count": len(suite["alignment"]["val"]),
        "contamination": {
            "existing_files": len(report["existing_files"]),
            "existing_rows": report["existing_rows"],
            "exact_matches": len(report["exact_matches"]),
            "near_matches": len(report["near_matches"]),
            "in_suite_exact_duplicates": len(report["in_suite_exact_duplicates"]),
            "in_suite_near_matches": len(report["in_suite_near_matches"]),
        },
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
