#!/usr/bin/env python3
"""U4 held-out LLM text-receiver baseline pilot (development-only, v6).

Completes the U4 v5 gap: runs the real cached SmolLM2-135M as a *text prompt receiver* on the
same held-out task split that the trained 8-byte/sender latent bus was evaluated on, scoring the
two-option readout `logit(" A") − logit(" B")` after the full 30-layer forward pass on the
multiple-choice prompt built by `latent_economy_small_model_pilot`.

Modes: `text_concat` (all sender fragments in the prompt), `single_sender_0`,
`single_sender_1`, `no_sender`. Reports accuracy plus explicit call and byte accounting
(one full-sequence forward pass per item, prompt bytes, sender-fragment bytes, latent payload 0).

Development-only; one 135M model, 20 held-out items/family, A/B position-controlled by
alternating option order; no synergy claim, no hidden split, no confirmatory claim, and no
CLAIMS.md or Baseline 2026 change.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import latent_economy as le
    from . import latent_economy_small_model_pilot as lesmp
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import environment_snapshot
except ImportError:  # executed as a script
    import latent_economy as le  # type: ignore
    import latent_economy_small_model_pilot as lesmp  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
PILOT_SCHEMA = "neuralese.latent-economy.text-baseline-pilot.v6"
STUDY_ID = "U4-LATENT-ECONOMY"
SPLIT_ID = "u4-latent-economy-text-baseline-v6"
HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SMOL_MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
SMOL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
TEST_SPLIT_SEED = 20261231
TEST_ITEMS_PER_FAMILY = 20
MODES: Tuple[str, ...] = (
    "text_concat",
    "single_sender_0",
    "single_sender_1",
    "no_sender",
)


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = (7,),
    items_per_family: int = TEST_ITEMS_PER_FAMILY,
    backend: Any = None,
    artifacts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if not isinstance(source_commit, str) or not HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not seeds or any(
        isinstance(s, bool) or not isinstance(s, int) for s in seeds
    ):
        raise ValueError("seeds must be a non-empty list of ints")
    if model_manifest is not None and (
        not model_manifest or not isinstance(model_manifest, (dict, list))
    ):
        raise ValueError("model_manifest must be a non-empty object or list")
    if isinstance(items_per_family, bool) or not isinstance(items_per_family, int) or items_per_family < 1:
        raise ValueError("items_per_family must be a positive int")
    if backend is None:
        try:
            from .mechanistic_patching_pilot_v2 import SmolPatchingBackend
        except ImportError:  # executed as a script
            from mechanistic_patching_pilot_v2 import SmolPatchingBackend  # type: ignore
        backend = SmolPatchingBackend()
    for name in ("encode", "capture_states", "logit_lens_margin"):
        if not callable(getattr(backend, name, None)):
            raise ValueError(f"backend must provide {name}")
    final_layer = int(
        getattr(backend, "final_layer", getattr(backend, "num_layers", 30))
    )
    hidden_size = int(getattr(backend, "hidden_size", 576))
    a_ids = list(backend.encode(" A"))
    b_ids = list(backend.encode(" B"))
    if len(a_ids) != 1 or len(b_ids) != 1:
        raise ValueError("option tokens ' A' and ' B' must each tokenize to one token")
    a_id, b_id = int(a_ids[0]), int(b_ids[0])

    t0 = time.perf_counter()
    split = le.generate_economy_split(
        seed=TEST_SPLIT_SEED, items_per_family=items_per_family
    )
    items = split["items"]
    rows: List[Dict[str, Any]] = []
    by_family: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for mode in MODES:
        correct = 0
        calls: List[float] = []
        text_bytes: List[float] = []
        frag_bytes: List[float] = []
        prompt_lengths: List[float] = []
        margins: List[float] = []
        predictions: List[Dict[str, Any]] = []
        fam_counts = {
            fam: {"correct": 0, "n": 0} for fam in le.ECONOMY_FAMILIES
        }
        for idx, item in enumerate(items):
            opt_a, opt_b, correct_letter = lesmp.option_pair_for_item(item, idx)
            prompt = lesmp.build_multiple_choice_prompt(item, mode, opt_a, opt_b)
            ids = list(backend.encode(prompt))
            if not ids:
                raise ValueError("prompt tokenized to zero tokens")
            states = backend.capture_states([ids], [final_layer])
            if final_layer not in states:
                raise ValueError("backend did not capture final layer state")
            arr = np.asarray(states[final_layer], dtype=np.float32)
            if arr.ndim != 3 or arr.shape[0] != 1 or arr.shape[2] != hidden_size:
                raise ValueError("unexpected final state shape from backend")
            margin_arr = np.asarray(
                backend.logit_lens_margin(arr, a_id, b_id), dtype=np.float64
            )
            if margin_arr.shape != (1,):
                raise ValueError("logit_lens_margin must return one value per prompt")
            margin = float(margin_arr[0])
            if not np.isfinite(margin):
                raise ValueError("non-finite option margin")
            predicted = "A" if margin > 0.0 else "B"
            if predicted == correct_letter:
                correct += 1
                fam_counts[item["family"]]["correct"] += 1
            fam_counts[item["family"]]["n"] += 1
            fragments = lesmp.fragments_for_text_mode(item, mode)
            calls.append(1.0)
            text_bytes.append(float(len(prompt.encode("utf-8"))))
            frag_bytes.append(
                float(sum(len(str(f["text"]).encode("utf-8")) for f in fragments))
            )
            prompt_lengths.append(float(len(ids)))
            margins.append(margin)
            predictions.append({
                "item_id": item["id"],
                "family": item["family"],
                "predicted": predicted,
                "correct_option": correct_letter,
                "margin": round(margin, 6),
            })
        n = len(items)
        a_count = sum(1 for p in predictions if p["predicted"] == "A")
        rows.append({
            "mode": mode,
            "n_items": n,
            "correct": correct,
            "accuracy": float(correct / n),
            "accuracy_ci95": le.wilson_ci95(correct, n),
            "model_calls_per_item": float(np.mean(calls)),
            "text_prompt_bytes_per_item": float(np.mean(text_bytes)),
            "sender_fragment_bytes_per_item": float(np.mean(frag_bytes)),
            "latent_payload_bytes_per_item": 0.0,
            "prompt_token_length_mean": float(np.mean(prompt_lengths)),
            "predicted_a_rate": float(a_count / n),
            "mean_margin": float(np.mean(margins)),
            "predictions": predictions,
        })
        by_family[mode] = {
            fam: {
                "correct": counts["correct"],
                "n": counts["n"],
                "accuracy": float(counts["correct"] / counts["n"])
                if counts["n"]
                else None,
            }
            for fam, counts in fam_counts.items()
        }

    metrics = {
        "row_count": len(rows),
        "rows": rows,
        "by_family": by_family,
        "readout": {
            "method": (
                "two-option multiple-choice logit lens: margin = logit(' A') - logit(' B') "
                "at the final prompt position after all layers"
            ),
            "option_token_ids": {"A": a_id, "B": b_id},
            "final_layer": final_layer,
            "hidden_size": hidden_size,
        },
        "accounting": {
            "model_call_definition": (
                "one full-sequence forward pass over the multiple-choice text prompt per item"
            ),
            "note": (
                "text-receiver baseline for the U4 v5 trained latent bus; latent payload is 0 "
                "for these modes; prompt bytes include instructions/options"
            ),
        },
        "split": {
            "split_id": split["split_id"],
            "split_seed": TEST_SPLIT_SEED,
            "split_hash": le.split_hash(split),
            "evaluation": "held-out test split (seed 20261231), same as U4 v5",
        },
        "environment": environment_snapshot(),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    if model_manifest is None:
        manifest: Any = [
            {
                "id": SMOL_MODEL_ID,
                "revision": SMOL_REVISION,
                "hidden_size": 576,
                "runtime": "pure-numpy-fp32-batched",
                "note": "LLM text-prompt multiple-choice receiver baseline",
            }
        ]
    else:
        manifest = copy.deepcopy(model_manifest)
    split_payload = {
        "split_id": SPLIT_ID,
        "test_seed": TEST_SPLIT_SEED,
        "items_per_family": int(items_per_family),
        "families": list(le.ECONOMY_FAMILIES),
        "modes": list(MODES),
        "readout": "logit(' A') - logit(' B') at final prompt position",
    }
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "pilot_schema": PILOT_SCHEMA,
        "study_id": STUDY_ID,
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {
            "split_id": SPLIT_ID,
            "split_sha256": le.split_hash(split_payload),
        },
        "model_manifest": manifest,
        "seeds": [int(s) for s in seeds],
        "metrics": metrics,
        "uncertainties": {
            "method": (
                "held-out-seed synthetic multi-sender text prompts scored by the two-option "
                "logit lens of a cached 135M model; option order alternates A/B by item index"
            ),
            "note": (
                "20 items/family (60 total); descriptive accuracy with Wilson CIs; the "
                "correct option letter depends on alternating positions, so the A-rate is "
                "reported as a position-bias diagnostic"
            ),
        },
        "deviations": [],
        "artifacts": list(artifacts)
        if artifacts is not None
        else [
            "bench/latent_economy_text_baseline_pilot.py",
            "bench/results/wave5_u4_latent_economy_text_baseline_v6.json",
            "bench/LATENT_ECONOMY_PILOT_V6.md",
        ],
        "limits": (
            "Development-only U4 LLM text-receiver baseline: one 135M model, held-out synthetic "
            "multi-sender tasks (20 items/family), two-option final-layer readout with "
            "alternating option order, one seed; no trained latent bus in this run, no synergy "
            "claim, no hidden split, no confirmatory claim, and no CLAIMS.md or Baseline 2026 "
            "change."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--items-per-family", type=int, default=TEST_ITEMS_PER_FAMILY)
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        seeds=args.seeds,
        items_per_family=args.items_per_family,
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "summary": [
            {
                "mode": row["mode"],
                "acc": round(row["accuracy"], 4),
                "ci": [round(c, 4) for c in row["accuracy_ci95"]],
                "a_rate": round(row["predicted_a_rate"], 3),
                "prompt_bytes": round(row["text_prompt_bytes_per_item"], 2),
                "tokens": round(row["prompt_token_length_mean"], 1),
            }
            for row in report["metrics"]["rows"]
        ],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
