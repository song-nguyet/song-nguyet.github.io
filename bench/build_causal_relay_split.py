#!/usr/bin/env python3
"""Build and freeze `bench/splits/relay_causal_audit_v1.json` for CAUSAL-RELAY-01.

Pure semantic curation + exact bank-key & single-token checks ONLY.
Zero model forward passes, zero embeddings, zero accuracy feedback.
Appends canonical SHA-256 to `bench/splits/SHA256SUMS` without modifying existing entries.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"
SPLITS_DIR = BENCH_DIR / "splits"

def _sibling_repo(env_var: str, name: str, url: str) -> Path:
    raw = os.environ.get(env_var)
    repo = Path(raw).expanduser().resolve() if raw else Path(__file__).resolve().parents[2] / name
    if not repo.is_dir():
        raise FileNotFoundError(
            f"Missing sibling repo '{name}' at {repo}. "
            f"Clone {url} or set {env_var}=/path/to/{name}."
        )
    return repo

JKO_PY = _sibling_repo("NEURALESE_JKO_DIR", "jko-neuralese", "https://github.com/song-nguyet/jko-neuralese.git") / "python"
for p in (BENCH_DIR, JKO_PY):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from causal_relay_stats import (  # noqa: E402
    QUARANTINE_WORDS,
    build_cross_family_donors,
    build_within_family_pairs,
    canonical_json_sha256,
    select_circuit_subset_ids,
    validate_split_object,
    write_strict_json,
)
from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # noqa: E402

PREFIXES = {
    "opposite": "Hot is to cold, and day is to night, so",
    "past": "Go is to went, and see is to saw, so",
    "capital": "Spain is to Madrid, and Italy is to Rome, so",
    "category": "Apple is to fruit, and carrot is to vegetable, so",
}
BRIDGE = " is to"

# Curated relation lists — 100% lexically disjoint across splits, families, and prefix content words.
OPP_TRAIN_UNDIR: List[Tuple[str, str]] = [
    ("fast", "slow"), ("dark", "light"), ("black", "white"), ("true", "false"),
    ("first", "last"), ("early", "late"), ("hard", "soft"), ("love", "hate"),
    ("push", "pull"), ("small", "large"), ("short", "long"), ("strong", "weak"),
]
OPP_HELDOUT_UNDIR: List[Tuple[str, str]] = [
    ("north", "south"), ("east", "west"), ("summer", "winter"), ("rich", "poor"),
    ("input", "output"), ("dead", "alive"), ("full", "empty"), ("wide", "narrow"),
    ("thick", "thin"), ("front", "back"), ("inside", "outside"), ("friend", "enemy"),
]

PAST_TRAIN: List[Tuple[str, str]] = [
    ("make", "made"), ("write", "wrote"), ("take", "took"), ("know", "knew"),
    ("think", "thought"), ("tell", "told"), ("find", "found"), ("feel", "felt"),
    ("bring", "brought"), ("begin", "began"), ("keep", "kept"), ("hold", "held"),
    ("stand", "stood"), ("hear", "heard"), ("meet", "met"), ("speak", "spoke"),
    ("send", "sent"), ("build", "built"), ("break", "broke"), ("grow", "grew"),
    ("draw", "drew"), ("sell", "sold"), ("choose", "chose"), ("lose", "lost"),
]
PAST_HELDOUT: List[Tuple[str, str]] = [
    ("mean", "meant"), ("lead", "led"), ("sleep", "slept"), ("drive", "drove"),
    ("ride", "rode"), ("throw", "threw"), ("catch", "caught"), ("teach", "taught"),
    ("sing", "sang"), ("swim", "swam"), ("wear", "wore"), ("forget", "forgot"),
]

CAP_TRAIN: List[Tuple[str, str]] = [
    ("England", "London"), ("China", "Beijing"), ("Japan", "Tokyo"), ("India", "Delhi"),
    ("Canada", "Ottawa"), ("Egypt", "Cairo"), ("Ireland", "Dublin"), ("Australia", "Canberra"),
    ("Korea", "Seoul"), ("Israel", "Jerusalem"),
]
CAP_HELDOUT: List[Tuple[str, str]] = [
    ("France", "Paris"), ("Germany", "Berlin"), ("Russia", "Moscow"),
    ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Syria", "Damascus"),
]

CAT_TRAIN: List[Tuple[str, str]] = [
    ("gold", "metal"), ("bread", "food"), ("house", "building"),
    ("heart", "organ"), ("rain", "weather"), ("circle", "shape"),
]
CAT_HELDOUT: List[Tuple[str, str]] = [
    ("rose", "flower"), ("chair", "furniture"), ("train", "vehicle"),
    ("horse", "animal"), ("blue", "color"), ("milk", "drink"),
]


def _make_record(item_id: str, fam: str, subj: str, tgt: str) -> dict:
    return {
        "id": item_id,
        "family": fam,
        "premise": PREFIXES[fam],
        "subject": subj,
        "bridge": BRIDGE,
        "target": f" {tgt}",
    }


def build_split() -> dict:
    train_tasks = []
    t_idx = 1
    # Forward then reverse so structure is explicit and deterministic
    for a, b in OPP_TRAIN_UNDIR:
        train_tasks.append(_make_record(f"T{t_idx:02d}", "opposite", a, b)); t_idx += 1
    for a, b in OPP_TRAIN_UNDIR:
        train_tasks.append(_make_record(f"T{t_idx:02d}", "opposite", b, a)); t_idx += 1
    for a, b in PAST_TRAIN:
        train_tasks.append(_make_record(f"T{t_idx:02d}", "past", a, b)); t_idx += 1
    for a, b in CAP_TRAIN:
        train_tasks.append(_make_record(f"T{t_idx:02d}", "capital", a, b)); t_idx += 1
    for a, b in CAT_TRAIN:
        train_tasks.append(_make_record(f"T{t_idx:02d}", "category", a, b)); t_idx += 1

    heldout_tasks = []
    h_idx = 1
    # Forward directions first (H01..H12), reverse directions second (H13..H24),
    # guaranteeing every adjacent pairmate (H01,H02), ... has 4 disjoint words.
    for a, b in OPP_HELDOUT_UNDIR:
        heldout_tasks.append(_make_record(f"H{h_idx:02d}", "opposite", a, b)); h_idx += 1
    for a, b in OPP_HELDOUT_UNDIR:
        heldout_tasks.append(_make_record(f"H{h_idx:02d}", "opposite", b, a)); h_idx += 1
    for a, b in PAST_HELDOUT:
        heldout_tasks.append(_make_record(f"H{h_idx:02d}", "past", a, b)); h_idx += 1
    for a, b in CAP_HELDOUT:
        heldout_tasks.append(_make_record(f"H{h_idx:02d}", "capital", a, b)); h_idx += 1
    for a, b in CAT_HELDOUT:
        heldout_tasks.append(_make_record(f"H{h_idx:02d}", "category", a, b)); h_idx += 1

    partner_map = build_within_family_pairs(heldout_tasks)
    pairs = []
    seen = set()
    for t in sorted(heldout_tasks, key=lambda x: x["id"]):
        aid = t["id"]
        if aid in seen:
            continue
        bid = partner_map[aid]
        pairs.append([aid, bid])
        seen.add(aid)
        seen.add(bid)

    subset_ids = select_circuit_subset_ids(heldout_tasks, seed=20261222)
    cross_map = build_cross_family_donors(heldout_tasks)

    return {
        "schema": 1,
        "split_id": "relay-causal-audit-v1",
        "study_id": "CAUSAL-RELAY-01",
        "frozen_on": "2026-12-23",
        "frozen_before": "committed and hashed before any relay training or held-out evaluation",
        "selection_method": "curated relation lists + exact bank key membership + single-token check only; zero model calls, embeddings, or accuracy feedback",
        "relation_families": {k: {"prefix": v, "bridge": BRIDGE} for k, v in PREFIXES.items()},
        "quarantine_words": sorted(QUARANTINE_WORDS),
        "seeds": [4101, 4102, 4103, 4104, 4105],
        "rng_stream_ids": {"bridge_init": 101, "bg_pretrain_order": 102, "relay_train_order": 103},
        "confirmatory_thresholds_nats": {"H1": 0.20, "H2": 0.25, "H3": 0.10, "H4": 0.05},
        "heldout_pairs": pairs,
        "heldout_circuit_subset_ids": subset_ids,
        "cross_family_exploratory_donors": cross_map,
        "train_tasks": train_tasks,
        "heldout_tasks": heldout_tasks,
    }


def main() -> int:
    tmp = os.environ["TMPDIR"]
    matched = json.loads((Path(tmp) / "cross_family_safetensors_v2" / "matched3_16384.json").read_text(encoding="utf-8"))
    bank_words = {m[0] for m in matched}
    tok = ExactBPETokenizer(str(Path(tmp) / "smollm2_safetensors_cache" / "tokenizer.json"))

    split = build_split()
    summary = validate_split_object(split, bank_words=bank_words, encode_fn=tok.encode)

    out_path = SPLITS_DIR / "relay_causal_audit_v1.json"
    if out_path.exists():
        raise SystemExit(f"Refusing to overwrite existing frozen split {out_path}")
    write_strict_json(out_path, split)
    canon_sha = canonical_json_sha256(json.loads(out_path.read_text(encoding="utf-8")))

    sums_path = SPLITS_DIR / "SHA256SUMS"
    existing = sums_path.read_text(encoding="utf-8").splitlines()
    entry = f"{canon_sha}  {out_path.name}"
    if not any(line.endswith(f"  {out_path.name}") for line in existing):
        sums_path.write_text("\n".join([*existing, entry]) + "\n", encoding="utf-8")

    print(json.dumps({"split_path": str(out_path), "canonical_sha256": canon_sha, **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
