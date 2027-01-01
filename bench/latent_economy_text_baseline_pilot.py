#!/usr/bin/env python3
"""U4 held-out LLM text-receiver baseline pilot (development-only, v6).

Runs the frozen SmolLM2-135M multiple-choice text prompts (text_concat, single sender 0/1,
no_sender) on the same held-out task split used by the v5 trained latent bus
(`seed=20261231`, 20 items/family = 60 items), so the v5 latent-bus feasibility result can be
compared against an actual LLM text-receiver baseline on identical items.

Development-only; single model, 1 seed, no latent-mode run here, no synergy or hidden-split
claim, no confirmatory claim, and no CLAIMS.md or Baseline 2026 change.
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
    from . import latent_economy_small_model_pilot as les
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import environment_snapshot
except ImportError:  # executed as a script
    import latent_economy as le  # type: ignore
    import latent_economy_small_model_pilot as les  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
PILOT_SCHEMA = "neuralese.latent-economy.text-baseline-pilot.v6"
STUDY_ID = "U4-LATENT-ECONOMY"
SPLIT_ID = "u4-latent-economy-text-baseline-v6"
HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SMOL_MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
SMOL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
TEST_SEED = 20261231
ITEMS_PER_FAMILY = 20
MODES: Tuple[str, ...] = (
    "text_concat",
    "single_sender_0",
    "single_sender_1",
    "no_sender",
)


def _validate_inputs(
    *,
    source_commit: Any,
    model_manifest: Any,
    seeds: Any,
    items_per_family: Any,
    backend: Any,
) -> List[int]:
    if not isinstance(source_commit, str) or not HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if model_manifest is not None and (
        not model_manifest or not isinstance(model_manifest, (dict, list))
    ):
        raise ValueError("model_manifest must be a non-empty object or list")
    if (
        not isinstance(seeds, (list, tuple))
        or not seeds
        or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds)
    ):
        raise ValueError("seeds must be a non-empty list of ints")
    if (
        isinstance(items_per_family, bool)
        or not isinstance(items_per_family, int)
        or items_per_family < 1
    ):
        raise ValueError("items_per_family must be a positive int")
    if backend is not None:
        for name in ("encode", "capture_states", "logit_lens_margin"):
            if not callable(getattr(backend, name, None)):
                raise ValueError(
                    "backend must provide encode, capture_states, and logit_lens_margin"
                )
    return [int(s) for s in seeds]


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = (7,),
    items_per_family: int = ITEMS_PER_FAMILY,
    backend: Any = None,
    artifacts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    seed_list = _validate_inputs(
        source_commit=source_commit,
        model_manifest=model_manifest,
        seeds=seeds,
        items_per_family=items_per_family,
        backend=backend,
    )
    t0 = time.perf_counter()
    if model_manifest is None:
        manifest: Any = [
            {
                "id": SMOL_MODEL_ID,
                "revision": SMOL_REVISION,
                "hidden_size": 576,
                "runtime": "pure-numpy-fp32-batched",
                "note": "frozen 30-layer final-layer multi-choice text-receiver baseline",
            }
        ]
    else:
        manifest = copy.deepcopy(model_manifest)
    if backend is None:
        try:
            from .mechanistic_patching_pilot_v2 import SmolPatchingBackend
        except ImportError:  # executed as a script
            from mechanistic_patching_pilot_v2 import SmolPatchingBackend  # type: ignore
        backend = SmolPatchingBackend()
    for name in ("encode", "capture_states", "logit_lens_margin"):
        if not callable(getattr(backend, name, None)):
            raise ValueError("backend must provide encode, capture_states, logit_lens_margin")
    final_layer = int(
        getattr(backend, "final_layer", getattr(backend, "num_layers", 30))
    )
    hidden_size = int(getattr(backend, "hidden_size", 576))
    a_ids = list(backend.encode(" A"))
    b_ids = list(backend.encode(" B"))
    if len(a_ids) != 1 or len(b_ids) != 1:
        raise ValueError("option tokens ' A' and ' B' must each tokenize to one token")
    a_id, b_id = int(a_ids[0]), int(b_ids[0])

    split = le.generate_economy_split(
        seed=TEST_SEED, items_per_family=items_per_family
    )
    items = split["items"]
    rows: List[Dict[str, Any]] = []
    by_family: Dict[str, Dict[str, Any]] = {}
    for mode in MODES:
        correct = 0
        prompt_bytes: List[int] = []
        frag_bytes: List[int] = []
        margins: List[float] = []
        predictions: List[Dict[str, Any]] = []
        fam_counts = {
            family: {"correct": 0, "n": 0} for family in le.ECONOMY_FAMILIES
        }
        for idx, item in enumerate(items):
            opt_a, opt_b, correct_letter = les.option_pair_for_item(item, idx)
            prompt = les.build_multiple_choice_prompt(item, mode, opt_a, opt_b)
            ids = list(backend.encode(prompt))
            if not ids:
                raise ValueError("prompt tokenized to zero tokens")
            states = backend.capture_states([ids], [final_layer])
            if final_layer not in states:
                raise ValueError("backend did not capture final layer state")
            arr = np.asarray(states[final_layer], dtype=np.float32)
            if (
                arr.ndim != 3
                or arr.shape[0] != 1
                or arr.shape[2] != hidden_size
            ):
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
            margins.append(margin)
            prompt_bytes.append(len(prompt.encode("utf-8")))
            fragments = les.fragments_for_text_mode(item, mode)
            frag_bytes.append(
                sum(len(str(frag["text"]).encode("utf-8")) for frag in fragments)
            )
            predictions.append({
                "item_id": item["id"],
                "family": item["family"],
                "predicted": predicted,
                "correct_option": correct_letter,
                "margin": round(margin, 6),
            })
        n = len(items)
        row = {
            "mode": mode,
            "n_items": n,
            "correct": correct,
            "accuracy": correct / n,
            "accuracy_ci95": le.wilson_ci95(correct, n),
            "model_calls_per_item": 1.0,
            "text_prompt_bytes_per_item": float(np.mean(prompt_bytes)),
            "sender_fragment_bytes_per_item": float(np.mean(frag_bytes)),
            "latent_payload_bytes_per_item": 0.0,
            "mean_margin": float(np.mean(margins)),
            "predictions": predictions,
        }
        rows.append(row)
        by_family[mode] = {
            family: {
                "correct": counts["correct"],
                "n": counts["n"],
                "accuracy": counts["correct"] / counts["n"] if counts["n"] else None,
            }
            for family, counts in fam_counts.items()
        }

    metrics = {
        "row_count": len(rows),
        "rows": rows,
        "by_family": by_family,
        "readout": {
            "method": (
                "final-boundary logit lens after all 30 layers + final RMSNorm + tied "
                "unembedding; margin = logit(' A') - logit(' B'); predict A if margin > 0 else B"
            ),
            "option_token_ids": {"A": a_id, "B": b_id},
            "final_layer": final_layer,
            "hidden_size": hidden_size,
        },
        "accounting": {
            "model_calls_per_item": 1.0,
            "text_prompt_bytes": "UTF-8 bytes of the full multiple-choice prompt per item",
            "sender_fragment_bytes": "UTF-8 bytes of included sender fragments only",
            "latent_payload_bytes": "0 for text modes",
            "cost_matched": False,
            "note": (
                "held-out seed 20261231, 20 items/family (60 items) matching the v5 trained "
                "latent-bus split; no latent mode rerun in this pilot"
            ),
        },
        "split": {
            "test_seed": int(TEST_SEED),
            "items_per_family": int(items_per_family),
        },
        "environment": environment_snapshot(),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    split_payload = {
        "split_id": SPLIT_ID,
        "test_seed": int(TEST_SEED),
        "items_per_family": int(items_per_family),
        "families": list(le.ECONOMY_FAMILIES),
        "modes": list(MODES),
        "readout": "final-layer logit(' A') - logit(' B')",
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
        "seeds": seed_list,
        "metrics": metrics,
        "uncertainties": {
            "method": (
                "deterministic 3-family held-out synthetic multiple-choice tasks evaluated "
                "with frozen SmolLM2-135M final-layer logit-lens A/B readout on the same "
                "seed-20261231 60-item split used by the v5 trained latent bus"
            ),
            "note": (
                "single model, single seed, 60 items; text modes are not latent-bus modes and "
                "not cost-matched; Wilson 95% CIs on accuracy"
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
            "Development-only U4 held-out LLM text-receiver baseline: one 135M model, 60 "
            "synthetic held-out items (20/family, seed 20261231), single seed [7], final-layer "
            "A/B multiple-choice readout, text modes only; no latent mode rerun, no cost-matched "
            "claim, no multi-agent synergy claim, no hidden split, no confirmatory claim, and "
            "no CLAIMS.md or Baseline 2026 change."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--items-per-family", type=int, default=ITEMS_PER_FAMILY)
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
                "accuracy": row["accuracy"],
                "correct": row["correct"],
                "n": row["n_items"],
                "ci95": row["accuracy_ci95"],
                "prompt_bytes": round(row["text_prompt_bytes_per_item"], 2),
                "fragment_bytes": round(row["sender_fragment_bytes_per_item"], 2),
            }
            for row in report["metrics"]["rows"]
        ],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
