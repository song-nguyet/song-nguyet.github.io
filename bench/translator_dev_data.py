#!/usr/bin/env python3
"""Build and screen a fresh four-family development suite for the translator pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

try:
    from .big_bets.contamination import extract_rows, jaccard, normalize, tokens
except ImportError:
    from big_bets.contamination import extract_rows, jaccard, normalize, tokens

SUITE_SCHEMA = "neuralese.translator-dev-suite.v1"
TASK_FAMILIES = ["month_step", "number_math", "antonym_pair", "rank_step"]
FORBIDDEN_FAMILIES = {"compass_turn", "season_cycle", "color_mix", "weekday_next"}
DEFAULT_SEED = 20261230
DEFAULT_THRESHOLD = 0.9

# Each family declares four scenarios; each scenario holds two sender/receiver/target
# variants whose targets are distinct. Every answer word is single-token in both the
# SmolLM2-135M and Qwen2.5-0.5B cached tokenizers.
_TASKS: dict[str, list[tuple[tuple[str, str, str], tuple[str, str, str]]]] = {
    "month_step": [
        (
            (
                "The calendar page shows January. Advance one month and report the new month.",
                "February",
                "From the sender's single-month calendar move, name the destination month.",
            ),
            (
                "Counting backward one month from October lands on which month?",
                "September",
                "Apply the reported calendar subtraction and answer with the resulting month.",
            ),
        ),
        (
            (
                "Begin at March and move two months ahead in the yearly calendar.",
                "May",
                "The upstream note shifts a month forward twice; give the final month.",
            ),
            (
                "From August, go back four months through the sequence of calendar months.",
                "April",
                "Reverse the stated number of months and return the month reached.",
            ),
        ),
        (
            (
                "A wall planner is turned forward four months starting at June; what month appears?",
                "October",
                "Read the sender's calendar progression and supply its final month name.",
            ),
            (
                "Starting in December, rewind five months and give the month you reach.",
                "July",
                "Which calendar month results from the sender's backward movement?",
            ),
        ),
        (
            (
                "What month lies two steps after November?",
                "January",
                "Follow the sender's two-step month advance and state the month label.",
            ),
            (
                "Three months before September is which calendar month?",
                "June",
                "Compute the sender's three-month retreat and answer with one month.",
            ),
        ),
    ],
    "number_math": [
        (
            (
                "Add six to nine and answer with the word for the total.",
                "fifteen",
                "Evaluate the sender's addition and reply with the number word.",
            ),
            (
                "Take four away from eleven and name the difference in words.",
                "seven",
                "Perform the subtraction described upstream and output its number word.",
            ),
        ),
        (
            (
                "Seventeen minus eight equals which number word?",
                "nine",
                "Resolve the sender's arithmetic expression and state the result as a word.",
            ),
            (
                "Combine three and five, then write the sum as a word.",
                "eight",
                "Give the word form of the answer to the sender's addition question.",
            ),
        ),
        (
            (
                "A basket holds fourteen more plums after five arrive; state the new total in words.",
                "nineteen",
                "Use the sender's quantity increase and spell out the final count.",
            ),
            (
                "Twenty minus thirteen leaves which number word?",
                "seven",
                "Compute the sender's difference and respond with its word name.",
            ),
        ),
        (
            (
                "Double the number six and state the result as a word.",
                "twelve",
                "Form the sender's product and answer using a single number word.",
            ),
            (
                "Subtract two from ten and answer with the resulting number word.",
                "eight",
                "Take the upstream values, apply the subtraction, and name the answer.",
            ),
        ),
    ],
    "antonym_pair": [
        (
            (
                "The thermometer reads hot; provide its direct opposite word.",
                "cold",
                "Supply the antonym requested by the sender as one lowercase adjective.",
            ),
            (
                "If a surface is described as cold, what is the opposing adjective?",
                "hot",
                "Name the word with the reverse meaning of the sender's term.",
            ),
        ),
        (
            (
                "An arrow points up. Which single word expresses the opposite direction?",
                "down",
                "Give the opposite of the sender's orientation word.",
            ),
            (
                "For the direction word down, state the antonym.",
                "up",
                "Return the word that contrasts directly with the sender's label.",
            ),
        ),
        (
            (
                "The sign says left; what is the opposite side word?",
                "right",
                "Read the sender's side label and answer with its contrary term.",
            ),
            (
                "Find the antonym of right in the sentence transmitted by the sender.",
                "left",
                "Which single opposite word matches the sender's prompt?",
            ),
        ),
        (
            (
                "A door is open; name the opposite state word.",
                "closed",
                "Return the contrary state adjective for the sender's door description.",
            ),
            (
                "What word opposes closed when describing a shutter?",
                "open",
                "Give the antonym for the shutter state mentioned upstream.",
            ),
        ),
    ],
    "rank_step": [
        (
            (
                "In the ordered list first through tenth, what comes immediately after third?",
                "fourth",
                "From the sender's ordinal list, answer with the next rank word.",
            ),
            (
                "Which rank sits directly before seventh in the same ordering?",
                "sixth",
                "Name the preceding ordinal position described by the sender.",
            ),
        ),
        (
            (
                "Move one position forward from fifth in the ordinal sequence.",
                "sixth",
                "Return the rank reached by the sender's one-step ordinal advance.",
            ),
            (
                "From ninth, step two ranks backward and identify the ordinal word.",
                "seventh",
                "Apply the sender's backward rank move and state the resulting ordinal.",
            ),
        ),
        (
            (
                "If first is position one, name the position four places later than third.",
                "seventh",
                "Count forward as instructed upstream and reply with the ordinal label.",
            ),
            (
                "Start at eighth and count back three places; which ordinal do you reach?",
                "fifth",
                "Use the sender's ordinal offset and return one ranked position word.",
            ),
        ),
        (
            (
                "What ordinal follows ninth in the standard ranking first to tenth?",
                "tenth",
                "Supply the label that comes after the sender's listed position.",
            ),
            (
                "Two places ahead of first in the ordinal count is which word?",
                "third",
                "Advance the sender's opening rank by two and name the result.",
            ),
        ),
    ],
}


def canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_suite(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if set(TASK_FAMILIES) & FORBIDDEN_FAMILIES:
        raise RuntimeError("translator suite must not reuse Relay Atlas task families")
    items: list[dict[str, str]] = []
    for family in TASK_FAMILIES:
        scenarios = _TASKS[family]
        if len(scenarios) != 4:
            raise RuntimeError(f"family {family} must declare exactly four scenarios")
        for scenario_index, scenario in enumerate(scenarios, start=1):
            if len(scenario) != 2:
                raise RuntimeError(f"scenario {family}-{scenario_index} needs two variants")
            scenario_id = f"translator-dev-{family}-{scenario_index:02d}"
            targets = (scenario[0][1], scenario[1][1])
            if targets[0] == targets[1]:
                raise RuntimeError(f"scenario {scenario_id} needs two distinct targets")
            for variant_index, (sender_prompt, target, receiver_prompt) in enumerate(scenario):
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
        "answer_sets": {
            "month_step": [
                "January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December",
            ],
            "number_math": [
                "zero", "one", "two", "three", "four", "five", "six", "seven",
                "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
                "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
            ],
            "antonym_pair": ["hot", "cold", "up", "down", "left", "right", "open", "closed"],
            "rank_step": ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"],
        },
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


def _existing_rows(
    splits_dir: Path | str,
    atlas_suite: Path | str,
) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    files: list[str] = []

    def add_payload(path: Path, split_prefix: str = "") -> None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not read JSON {path}: {exc}") from exc
        files.append(str(path))
        for split_name, text in extract_rows(payload):
            rows.append({
                "file": str(path),
                "split": f"{split_prefix}{split_name}",
                "text": text,
                "normalized": normalize(text),
                "tokens": tokens(text),
            })

    root = Path(splits_dir)
    for path in sorted(root.rglob("*.json")) if root.is_dir() else []:
        add_payload(path)
    atlas_path = Path(atlas_suite)
    if not atlas_path.is_file():
        raise ValueError(f"atlas suite not found: {atlas_path}")
    add_payload(atlas_path, split_prefix="atlas:")
    return rows, files


def scan_existing(
    suite: Mapping[str, Any],
    splits_dir: Path | str,
    atlas_suite: Path | str,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    entries, structural_errors = _prompt_entries(suite)
    normalized_entries = [(entry, tokens(entry["prompt"])) for entry in entries]

    in_suite_exact: list[dict[str, str]] = []
    in_suite_near: list[dict[str, Any]] = []
    seen_prompts: dict[str, dict[str, str]] = {}
    for entry, entry_tokens in normalized_entries:
        previous = seen_prompts.get(entry["normalized"])
        if previous is not None:
            in_suite_exact.append({
                "item_a": previous["item_id"],
                "prompt_a": previous["prompt_type"],
                "item_b": entry["item_id"],
                "prompt_b": entry["prompt_type"],
            })
            structural_errors.append(
                f"duplicate normalized prompt: {previous['item_id']}:{previous['prompt_type']} "
                f"== {entry['item_id']}:{entry['prompt_type']}"
            )
        else:
            seen_prompts[entry["normalized"]] = entry

    for first_index, (first, first_tokens) in enumerate(normalized_entries):
        for second, second_tokens in normalized_entries[first_index + 1:]:
            if first["normalized"] == second["normalized"]:
                continue
            if len(first_tokens) >= 3 and len(second_tokens) >= 3:
                similarity = jaccard(first_tokens, second_tokens)
                if similarity >= threshold:
                    in_suite_near.append({
                        "item_a": first["item_id"],
                        "prompt_a": first["prompt_type"],
                        "item_b": second["item_id"],
                        "prompt_b": second["prompt_type"],
                        "jaccard": round(similarity, 6),
                    })

    existing_rows, existing_files = _existing_rows(splits_dir, atlas_suite)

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
        "schema": "neuralese.translator-contamination-scan.v1",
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


def assert_clean(
    suite: Mapping[str, Any],
    splits_dir: Path | str,
    atlas_suite: Path | str,
) -> None:
    report = scan_existing(suite, splits_dir, atlas_suite)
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
        raise ValueError("translator suite failed contamination gate: " + ", ".join(failures))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--splits-dir", type=Path, default=Path(__file__).resolve().parent / "splits")
    parser.add_argument(
        "--atlas-suite",
        type=Path,
        default=Path(__file__).resolve().parent / "relay_atlas_dev_suite_v1.json",
    )
    parser.add_argument("--out", type=Path, required=True, help="new suite path; existing files are never overwritten")
    args = parser.parse_args(argv)
    if args.out.exists():
        print(f"error: refusing to overwrite existing suite: {args.out}", file=sys.stderr)
        return 2
    suite = build_suite(args.seed)
    try:
        assert_clean(suite, args.splits_dir, args.atlas_suite)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = scan_existing(suite, args.splits_dir, args.atlas_suite)
    text = json.dumps(suite, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(json.dumps({
        "out": str(args.out),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "canonical_sha256": canonical_sha256(suite),
        "item_count": len(suite["items"]),
        "scenario_count": len({item["scenario_id"] for item in suite["items"]}),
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
