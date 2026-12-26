#!/usr/bin/env python3
"""Offline cross-split exact/near-duplicate contamination screen.

Design: extract text fields from common split JSON shapes, normalize case and
whitespace, then report exact duplicates and token-Jaccard near duplicates
across splits. Screening aid only; match review is required before freezing.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

TEXT_KEYS = ("prompt", "sender_prompt", "text", "question", "input", "content", "item")
TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def tokens(text: str) -> set[str]:
    return set(TOKEN_RE.findall(text.lower()))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _first_text(item: Any) -> str | None:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in TEXT_KEYS:
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value
            if isinstance(value, list) and value and all(isinstance(x, str) for x in value):
                return "\n".join(value)
        # nested common shape: {"prompt": {"text": ...}}
        for value in item.values():
            if isinstance(value, dict):
                nested = _first_text(value)
                if nested:
                    return nested
    return None


def _iter_items(value: Any, split_name: str) -> Iterable[tuple[str, str]]:
    if isinstance(value, list):
        for item in value:
            text = _first_text(item)
            if text and text.strip():
                yield split_name, text
        return
    if isinstance(value, dict):
        # If the dict itself looks like an item, treat it as one row.
        text = _first_text(value)
        if text and value and not any(isinstance(v, list) for v in value.values()):
            yield split_name, text
            return
        for key, child in value.items():
            if isinstance(child, (list, dict)):
                yield from _iter_items(child, key)


def extract_rows(payload: Any) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    if isinstance(payload, dict) and all(
        not isinstance(v, list) for v in payload.values()
    ):
        # flat list under "items"/"tasks"
        for key in ("items", "tasks", "examples", "pairs"):
            if isinstance(payload.get(key), list):
                rows.extend(_iter_items(payload[key], "items"))
                return rows
    if isinstance(payload, dict):
        for key in ("train", "dev", "validation", "test", "items", "tasks", "examples", "pairs"):
            if key in payload:
                rows.extend(_iter_items(payload[key], key))
        for key, child in payload.items():
            if key not in {"train", "dev", "validation", "test", "items", "tasks", "examples", "pairs"} and isinstance(child, (list, dict)):
                rows.extend(_iter_items(child, key))
    else:
        rows.extend(_iter_items(payload, "items"))
    return rows


def scan(payload: Any, threshold: float = 0.9, min_tokens: int = 3) -> dict[str, Any]:
    rows = extract_rows(payload)
    exact: list[dict[str, str]] = []
    near: list[dict[str, Any]] = []
    same_split_duplicates = 0
    seen: dict[str, list[tuple[int, str, str]]] = {}
    for idx, (split, text) in enumerate(rows):
        norm = normalize(text)
        toks = tokens(text)
        for prev_idx, prev_split, prev_text in seen.get(norm, []):
            if prev_split != split:
                exact.append({"split_a": prev_split, "split_b": split, "item_a": prev_idx, "item_b": idx})
            else:
                same_split_duplicates += 1
        seen.setdefault(norm, []).append((idx, split, text))

    # Near duplicates: compare across splits only; exact matches excluded.
    by_split: dict[str, list[tuple[int, str, set[str]]]] = {}
    for idx, (split, text) in enumerate(rows):
        toks = tokens(text)
        if len(toks) >= min_tokens:
            by_split.setdefault(split, []).append((idx, normalize(text), toks))
    splits = sorted(by_split)
    for i, split_a in enumerate(splits):
        for split_b in splits[i + 1 :]:
            for idx_a, norm_a, toks_a in by_split[split_a]:
                for idx_b, norm_b, toks_b in by_split[split_b]:
                    if norm_a == norm_b:
                        continue
                    score = jaccard(toks_a, toks_b)
                    if score >= threshold:
                        near.append({
                            "split_a": split_a,
                            "split_b": split_b,
                            "item_a": idx_a,
                            "item_b": idx_b,
                            "jaccard": round(score, 6),
                        })
    report = {
        "schema": "neuralese-contamination-report-v1",
        "extracted_rows": len(rows),
        "splits": {split: len(items) for split, items in sorted(by_split.items())},
        "threshold": threshold,
        "min_tokens": min_tokens,
        "exact_cross_split": exact,
        "near_cross_split": near,
        "same_split_exact_duplicates": same_split_duplicates,
        "cross_split_count": len(exact) + len(near),
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--min-tokens", type=int, default=3)
    parser.add_argument("--allow-overlap", action="store_true")
    args = parser.parse_args()
    payload = json.loads(args.split.read_text(encoding="utf-8"))
    report = scan(payload, threshold=args.threshold, min_tokens=args.min_tokens)
    text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    if report["cross_split_count"] and not args.allow_overlap:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
