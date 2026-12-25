#!/usr/bin/env python3
"""Build and freeze `relay-contextual-audit-v1` for CAUSAL-RELAY-02.

Tests a REAL 24-layer contextual Qwen2.5-0.5B sender -> 30-layer SmolLM2-135M receiver.
Design guarantees:
- 4 balanced contextual families, 64 train items (32 pairs) and 64 held-out items (32 pairs).
- Every held-out pair is a MINIMAL PAIR with identical receiver prefix/bridge and identical
  last sender token (`.`), so static last-token L0 embedding carries ZERO distinguishing signal!
- Even static anchor-word embedding (`L0_content`) cannot solve `neg_polarity`, `role_binding`,
  or `update_overwrite` because BOTH items in every pair contain the EXACT same content words
  (or same anchor adjective with flipped polarity).
- Strict disjoint content-word split between train and held-out inside every family.
- Single-token target verification against SmolLM2-135M's tokenizer (with leading space `" " + tgt`).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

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

from causal_relay_stats import canonical_json_sha256, write_strict_json  # noqa: E402
from full_30layer_latent_cot_benchmark import ExactBPETokenizer, ensure_cached  # noqa: E402

# 1. neg_polarity: (adj, opp) — disjoint train vs held-out pairs
NEG_POL_TRAIN = [
    ("hot", "cold"), ("big", "small"), ("fast", "slow"), ("bright", "dark"),
    ("happy", "sad"), ("clean", "dirty"), ("rich", "poor"), ("loud", "quiet"),
]
NEG_POL_HELDOUT = [
    ("good", "bad"), ("high", "low"), ("warm", "cool"), ("hard", "soft"),
    ("strong", "weak"), ("young", "old"), ("full", "empty"), ("early", "late"),
]

# 2. role_binding: (name_a, name_b, obj) — disjoint names across train & held-out
ROLE_TRAIN = [
    ("Tom", "Sam", "key"), ("Ben", "Dan", "book"), ("Leo", "Max", "map"), ("Mia", "Paul", "ring"),
    ("Amy", "Kim", "pen"), ("Joe", "Ray", "bag"), ("Eva", "Mark", "cup"), ("Ian", "Eli", "box"),
]
ROLE_HELDOUT = [
    ("Bob", "Ann", "card"), ("Tim", "Sue", "note"), ("Jay", "Kay", "ball"), ("Roy", "Jane", "hat"),
    ("Jon", "Meg", "coin"), ("Lee", "Pat", "bell"), ("John", "Ada", "lamp"), ("Mary", "Kate", "lock"),
]

# 3. update_overwrite: (state_1, state_2) — disjoint state pairs across train & held-out
UPDATE_TRAIN = [
    ("open", "closed"), ("on", "off"), ("dry", "wet"), ("still", "moving"),
    ("free", "busy"), ("safe", "risky"), ("calm", "wild"), ("deep", "flat"),
]
UPDATE_HELDOUT = [
    ("red", "blue"), ("green", "black"), ("gold", "white"), ("silver", "brown"),
    ("sharp", "dull"), ("thick", "thin"), ("wide", "narrow"), ("sweet", "sour"),
]

# 4. context_anchor: (word, opposite) — uses disjoint adjectives from all other families
ANCHOR_TRAIN = [
    ("tall", "short"), ("heavy", "light"), ("north", "south"), ("smooth", "rough"),
    ("easy", "difficult"), ("cheap", "costly"), ("true", "false"), ("brave", "shy"),
]
ANCHOR_HELDOUT = [
    ("long", "brief"), ("wise", "foolish"), ("glad", "sorry"), ("clear", "cloudy"),
    ("east", "west"), ("tight", "loose"), ("polite", "rude"), ("left", "right"),
]

# Use strictly clean single-token-target-friendly pairs if any word splits into >1 BPE token
EXTRA_SINGLE_TOKEN_PAIRS = [
    ("soft", "hard"), ("near", "far"), ("new", "old"), ("raw", "cooked"),
    ("real", "fake"), ("sick", "well"), ("slow", "fast"), ("thin", "thick"),
    ("wild", "tame"), ("dry", "wet"), ("left", "right"), ("up", "down"),
    ("east", "west"), ("north", "south"), ("day", "night"), ("yes", "no"),
]

# Leak-free background prompts (for SVD Orthogonal Procrustes B2 & SSPJ basis U_r)
# Strictly zero content-word overlap with held-out prompts!
BACKGROUND_SUBJECTS = [
    "river", "mountain", "forest", "desert", "island", "ocean", "valley", "bridge",
    "tower", "castle", "village", "market", "garden", "window", "mirror", "ladder",
    "hammer", "needle", "pillow", "blanket", "bottle", "basket", "jacket", "ribbon",
    "candle", "lantern", "rocket", "engine", "camera", "guitar", "pencil", "folder",
    "copper", "marble", "cotton", "rubber", "timber", "carbon", "quartz", "granite",
    "rabbit", "falcon", "turtle", "salmon", "spider", "beetle", "monkey", "donkey",
]
BACKGROUND_TEMPLATES = [
    "Summary: the {w} remained steady.",
    "Report: the {w} moved quickly.",
    "Observation: a {w} stood nearby.",
    "Log: the {w} shifted slightly.",
]


def _verify_one_token(tok: ExactBPETokenizer, word: str, label: str) -> int:
    ids = tok.encode(" " + word)
    if len(ids) != 1:
        raise ValueError(f"Non-single-token target for SmolLM2 ({label}): {word!r} -> {ids}")
    return int(ids[0])


def _make_split(tok: ExactBPETokenizer) -> dict:
    # Check & build train/heldout ensuring every target word is a single BPE token in SmolLM2.
    def pair_id(prefix: str, i: int, side: str) -> str:
        return f"{prefix}{i:02d}{side}"

    train_tasks: List[dict] = []
    heldout_tasks: List[dict] = []
    train_pairs: List[List[str]] = []
    heldout_pairs: List[List[str]] = []
    heldout_words_by_family: Dict[str, set] = {}

    def add_neg_pol(items: List[Tuple[str, str]], split_tag: str, prefix_id: str) -> None:
        out = train_tasks if split_tag == "train" else heldout_tasks
        prs = train_pairs if split_tag == "train" else heldout_pairs
        for i, (adj, opp) in enumerate(items):
            _verify_one_token(tok, adj, f"neg_pol/{split_tag}/{adj}")
            _verify_one_token(tok, opp, f"neg_pol/{split_tag}/{opp}")
            ida, idb = pair_id(prefix_id, i, "A"), pair_id(prefix_id, i, "B")
            out.append({
                "id": ida, "family": "neg_polarity", "split": split_tag, "pair_role": "pos",
                "sender_prompt": f"Note: the weather is very {adj}.",
                "content_anchor": adj,
                "receiver_prefix": "After reading the note",
                "receiver_bridge": ", the weather is",
                "target": adj,
                "alt_target": opp,
                "oracle_text": f"The weather is very {adj}, so the weather is",
            })
            out.append({
                "id": idb, "family": "neg_polarity", "split": split_tag, "pair_role": "neg",
                "sender_prompt": f"Note: the weather is not {adj}.",
                "content_anchor": adj,
                "receiver_prefix": "After reading the note",
                "receiver_bridge": ", the weather is",
                "target": opp,
                "alt_target": adj,
                "oracle_text": f"The weather is not {adj}, so the weather is",
            })
            prs.append([ida, idb])
            if split_tag == "heldout":
                heldout_words_by_family.setdefault("neg_polarity", set()).update({adj.lower(), opp.lower()})

    def add_role(items: List[Tuple[str, str, str]], split_tag: str, prefix_id: str) -> None:
        out = train_tasks if split_tag == "train" else heldout_tasks
        prs = train_pairs if split_tag == "train" else heldout_pairs
        for i, (a, b, obj) in enumerate(items):
            _verify_one_token(tok, a, f"role/{split_tag}/{a}")
            _verify_one_token(tok, b, f"role/{split_tag}/{b}")
            ida, idb = pair_id(prefix_id, i, "A"), pair_id(prefix_id, i, "B")
            out.append({
                "id": ida, "family": "role_binding", "split": split_tag, "pair_role": "fwd",
                "sender_prompt": f"Event: {a} gave the {obj} to {b}.",
                "content_anchor": obj,
                "receiver_prefix": f"Regarding the {obj}",
                "receiver_bridge": ", it now belongs to",
                "target": b,
                "alt_target": a,
                "dual_giver_prefix": f"Regarding the {obj}",
                "dual_giver_bridge": ", the person who gave it was",
                "dual_giver_target": a,
                "oracle_text": f"{a} gave the {obj} to {b}. It now belongs to",
            })
            out.append({
                "id": idb, "family": "role_binding", "split": split_tag, "pair_role": "rev",
                "sender_prompt": f"Event: {b} gave the {obj} to {a}.",
                "content_anchor": obj,
                "receiver_prefix": f"Regarding the {obj}",
                "receiver_bridge": ", it now belongs to",
                "target": a,
                "alt_target": b,
                "dual_giver_prefix": f"Regarding the {obj}",
                "dual_giver_bridge": ", the person who gave it was",
                "dual_giver_target": b,
                "oracle_text": f"{b} gave the {obj} to {a}. It now belongs to",
            })
            prs.append([ida, idb])
            if split_tag == "heldout":
                heldout_words_by_family.setdefault("role_binding", set()).update({a.lower(), b.lower(), obj.lower()})

    def add_update(items: List[Tuple[str, str]], split_tag: str, prefix_id: str) -> None:
        out = train_tasks if split_tag == "train" else heldout_tasks
        prs = train_pairs if split_tag == "train" else heldout_pairs
        for i, (s1, s2) in enumerate(items):
            _verify_one_token(tok, s1, f"update/{split_tag}/{s1}")
            _verify_one_token(tok, s2, f"update/{split_tag}/{s2}")
            ida, idb = pair_id(prefix_id, i, "A"), pair_id(prefix_id, i, "B")
            out.append({
                "id": ida, "family": "update_overwrite", "split": split_tag, "pair_role": "fwd",
                "sender_prompt": f"Status: first it was {s1}, then it became {s2}.",
                "content_anchor": s2,
                "receiver_prefix": "After the update",
                "receiver_bridge": ", in the end it is",
                "target": s2,
                "alt_target": s1,
                "oracle_text": f"First it was {s1}, then it became {s2}. In the end, it is",
            })
            out.append({
                "id": idb, "family": "update_overwrite", "split": split_tag, "pair_role": "rev",
                "sender_prompt": f"Status: first it was {s2}, then it became {s1}.",
                "content_anchor": s1,
                "receiver_prefix": "After the update",
                "receiver_bridge": ", in the end it is",
                "target": s1,
                "alt_target": s2,
                "oracle_text": f"First it was {s2}, then it became {s1}. In the end, it is",
            })
            prs.append([ida, idb])
            if split_tag == "heldout":
                heldout_words_by_family.setdefault("update_overwrite", set()).update({s1.lower(), s2.lower()})

    def add_anchor(items: List[Tuple[str, str]], split_tag: str, prefix_id: str) -> None:
        out = train_tasks if split_tag == "train" else heldout_tasks
        prs = train_pairs if split_tag == "train" else heldout_pairs
        for i, (w1, o1) in enumerate(items):
            _verify_one_token(tok, w1, f"anchor/{split_tag}/{w1}")
            _verify_one_token(tok, o1, f"anchor/{split_tag}/{o1}")
            ida, idb = pair_id(prefix_id, i, "A"), pair_id(prefix_id, i, "B")
            out.append({
                "id": ida, "family": "context_anchor", "split": split_tag, "pair_role": "fwd",
                "sender_prompt": f"Fact: the opposite of {w1}.",
                "content_anchor": w1,
                "receiver_prefix": "From the fact",
                "receiver_bridge": ", the opposite word is",
                "target": o1,
                "alt_target": w1,
                "oracle_text": f"The opposite of {w1} is",
            })
            out.append({
                "id": idb, "family": "context_anchor", "split": split_tag, "pair_role": "rev",
                "sender_prompt": f"Fact: the opposite of {o1}.",
                "content_anchor": o1,
                "receiver_prefix": "From the fact",
                "receiver_bridge": ", the opposite word is",
                "target": w1,
                "alt_target": o1,
                "oracle_text": f"The opposite of {o1} is",
            })
            prs.append([ida, idb])
            if split_tag == "heldout":
                heldout_words_by_family.setdefault("context_anchor", set()).update({w1.lower(), o1.lower()})

    add_neg_pol(NEG_POL_TRAIN, "train", "TN")
    add_neg_pol(NEG_POL_HELDOUT, "heldout", "HN")
    add_role(ROLE_TRAIN, "train", "TR")
    add_role(ROLE_HELDOUT, "heldout", "HR")
    add_update(UPDATE_TRAIN, "train", "TU")
    add_update(UPDATE_HELDOUT, "heldout", "HU")
    add_anchor(ANCHOR_TRAIN, "train", "TA")
    add_anchor(ANCHOR_HELDOUT, "heldout", "HA")

    # Verify zero lexical leak between train and held-out within each family!
    all_train_words = set()
    all_heldout_words = set()
    for t in train_tasks:
        all_train_words.update({t["content_anchor"].lower(), t["target"].lower(), t["alt_target"].lower()})
    for t in heldout_tasks:
        all_heldout_words.update({t["content_anchor"].lower(), t["target"].lower(), t["alt_target"].lower()})
    overlap = all_train_words & all_heldout_words
    if overlap:
        raise AssertionError(f"Lexical overlap between train and held-out: {sorted(overlap)}")

    # Background sentences for leak-free SVD Procrustes & SSPJ basis
    bg_prompts: List[str] = []
    for w in BACKGROUND_SUBJECTS:
        if w.lower() in all_heldout_words or w.lower() in all_train_words:
            raise AssertionError(f"Background word leaks into tasks: {w}")
        for tpl in BACKGROUND_TEMPLATES:
            bg_prompts.append(tpl.format(w=w))

    # Double-check all minimal pairs share identical receiver_prefix, receiver_bridge, and last char "."
    by_id = {t["id"]: t for t in train_tasks + heldout_tasks}
    for a, b in train_pairs + heldout_pairs:
        ta, tb = by_id[a], by_id[b]
        assert ta["receiver_prefix"] == tb["receiver_prefix"], (a, b)
        assert ta["receiver_bridge"] == tb["receiver_bridge"] and len(ta["receiver_bridge"]) > 0, (a, b)
        assert ta["sender_prompt"].endswith(".") and tb["sender_prompt"].endswith("."), (a, b)
        assert ta["target"] != tb["target"], (a, b)

    return {
        "schema": "causal-relay-audit-split/2.0",
        "split_id": "relay-contextual-audit-v2",
        "study_id": "CAUSAL-RELAY-02",
        "frozen_on": "2026-12-23",
        "frozen_before": "any Qwen2.5-0.5B forward pass, relay training, or held-out evaluation",
        "sender_model": "Qwen/Qwen2.5-0.5B@060db6499f32faf8b98477b0a26969ef7d8b9987",
        "receiver_model": "HuggingFaceTB/SmolLM2-135M@93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        "capture_layers": [0, 6, 12, 18, 24],
        "primary_layer": 24,
        "secondary_layer": 18,
        "static_control_layer": 0,
        "seeds": [5101, 5102, 5103, 5104, 5105],
        "rng_stream_ids": {"bridge_init": 101, "bg_order": 102, "relay_order": 103},
        "confirmatory_thresholds_nats": {
            "H1_ctx_delta_sym": 0.20,
            "H2_ctx_vs_static_L0": 0.20,
            "H3_drop_slot": 0.10,
            "H4_vs_B3_top1_margin": 0.0,
        },
        "families": ["neg_polarity", "role_binding", "update_overwrite", "context_anchor"],
        "train_count": len(train_tasks),
        "heldout_count": len(heldout_tasks),
        "background_count": len(bg_prompts),
        "train_tasks": train_tasks,
        "heldout_tasks": heldout_tasks,
        "train_pairs": train_pairs,
        "heldout_pairs": heldout_pairs,
        "background_prompts": bg_prompts,
    }


def main() -> int:
    tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    split = _make_split(tok)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SPLITS_DIR / "relay_contextual_audit_v2.json"
    sha = write_strict_json(out_path, split)
    canon_sha = canonical_json_sha256(split)
    sums_path = SPLITS_DIR / "SHA256SUMS"
    sums_text = sums_path.read_text(encoding="utf-8") if sums_path.exists() else ""
    line = f"{canon_sha}  {out_path.name}"
    if line not in sums_text:
        new_lines = [ln for ln in sums_text.splitlines() if not ln.endswith(f"  {out_path.name}")]
        new_lines.append(line)
        sums_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "split_id": split["split_id"],
        "file_sha256": sha,
        "canonical_sha256": canon_sha,
        "train_count": split["train_count"],
        "heldout_count": split["heldout_count"],
        "background_count": split["background_count"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
