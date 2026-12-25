#!/usr/bin/env python3
"""Build and freeze `relay-oot-paraphrase-v1` — Out-of-Template generalization probe for CAUSAL-RELAY-04.

Tests whether late-layer cross-family model stitching (`Qwen2.5-0.5B L24 -> SmolLM2-135M L24/L28/L30`)
transfers ABSTRACT contextual semantics across UNSEEN syntactic phrasings (never seen in train):
  - `neg_polarity_oot`: contraction/paraphrase ("isn't <adj>" vs "is truly <adj>")
  - `role_binding_oot`: PASSIVE VOICE ("The <obj> was handed to <B> by <A>.") — flips word order vs active!
  - `update_overwrite_oot`: temporal paraphrase ("Initially <s1>, yet ultimately <s2>.")
All content words are strictly disjoint from `relay_contextual_audit_v2` train_tasks!
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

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

# Words strictly disjoint from v2 train_tasks!
NEG_OOT = [("good", "bad"), ("warm", "cool"), ("strong", "weak"), ("young", "old")]
ROLE_OOT = [("Jack", "Lucy", "watch"), ("Nick", "Sara", "letter"), ("Eric", "Lisa", "ticket"), ("Mike", "Anna", "badge")]
UPDATE_OOT = [("red", "blue"), ("sharp", "dull"), ("thick", "thin"), ("wide", "narrow")]


def _chk(tok: ExactBPETokenizer, w: str) -> None:
    ids = tok.encode(" " + w)
    if len(ids) != 1:
        raise ValueError(f"Multi-token word for SmolLM2: {w!r} -> {ids}")


def main() -> int:
    tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    tr_words = {
        t[k].strip().lower()
        for t in v2["train_tasks"]
        for k in ("content_anchor", "target", "alt_target")
    }

    tasks = []
    pairs = []
    for i, (adj, opp) in enumerate(NEG_OOT):
        _chk(tok, adj); _chk(tok, opp)
        assert adj.lower() not in tr_words and opp.lower() not in tr_words
        ida, idb = f"ON{i:02d}A", f"ON{i:02d}B"
        tasks.append({
            "id": ida, "family": "neg_polarity", "oot_type": "paraphrase_intensifier",
            "oracle_text": f"Actually, the soup is truly {adj}, so the soup is",
            "receiver_prefix": "Based on the report", "receiver_bridge": ", the soup is",
            "target": adj, "alt_target": opp,
        })
        tasks.append({
            "id": idb, "family": "neg_polarity", "oot_type": "contraction_negation",
            "oracle_text": f"Actually, the soup is not at all {adj}, so the soup is",
            "receiver_prefix": "Based on the report", "receiver_bridge": ", the soup is",
            "target": opp, "alt_target": adj,
        })
        pairs.append([ida, idb])

    for i, (a, b, obj) in enumerate(ROLE_OOT):
        _chk(tok, a); _chk(tok, b)
        assert a.lower() not in tr_words and b.lower() not in tr_words and obj.lower() not in tr_words
        ida, idb = f"OR{i:02d}A", f"OR{i:02d}B"
        # PASSIVE VOICE: receiver B appears FIRST, giver A appears AFTER "by" — exact opposite linear order from active train!
        tasks.append({
            "id": ida, "family": "role_binding", "oot_type": "passive_voice",
            "oracle_text": f"The {obj} was handed to {b} by {a}. The current owner is",
            "receiver_prefix": f"About the {obj}", "receiver_bridge": ", the owner is",
            "target": b, "alt_target": a,
        })
        tasks.append({
            "id": idb, "family": "role_binding", "oot_type": "passive_voice",
            "oracle_text": f"The {obj} was handed to {a} by {b}. The current owner is",
            "receiver_prefix": f"About the {obj}", "receiver_bridge": ", the owner is",
            "target": a, "alt_target": b,
        })
        pairs.append([ida, idb])

    for i, (s1, s2) in enumerate(UPDATE_OOT):
        _chk(tok, s1); _chk(tok, s2)
        assert s1.lower() not in tr_words and s2.lower() not in tr_words
        ida, idb = f"OU{i:02d}A", f"OU{i:02d}B"
        tasks.append({
            "id": ida, "family": "update_overwrite", "oot_type": "temporal_paraphrase",
            "oracle_text": f"Initially the badge looked {s1}, yet ultimately it looked {s2}. Right now it is",
            "receiver_prefix": "Following the change", "receiver_bridge": ", right now it is",
            "target": s2, "alt_target": s1,
        })
        tasks.append({
            "id": idb, "family": "update_overwrite", "oot_type": "temporal_paraphrase",
            "oracle_text": f"Initially the badge looked {s2}, yet ultimately it looked {s1}. Right now it is",
            "receiver_prefix": "Following the change", "receiver_bridge": ", right now it is",
            "target": s1, "alt_target": s2,
        })
        pairs.append([ida, idb])

    split = {
        "schema": "causal-relay-oot-split/1.0",
        "split_id": "relay-oot-paraphrase-v1",
        "study_id": "CAUSAL-RELAY-04",
        "frozen_on": "2026-12-23",
        "frozen_before": "any Qwen2.5-0.5B extraction, stitcher training, or OOT evaluation",
        "count": len(tasks),
        "pairs": pairs,
        "tasks": tasks,
    }
    out_path = SPLITS_DIR / "relay_oot_paraphrase_v1.json"
    fsha = write_strict_json(out_path, split)
    csha = canonical_json_sha256(split)
    sums_path = SPLITS_DIR / "SHA256SUMS"
    lines = [ln for ln in sums_path.read_text(encoding="utf-8").splitlines() if not ln.endswith(f"  {out_path.name}")]
    lines.append(f"{csha}  {out_path.name}")
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"split_id": split["split_id"], "count": len(tasks), "file_sha256": fsha, "canonical_sha256": csha}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
