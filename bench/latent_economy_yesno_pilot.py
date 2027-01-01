#!/usr/bin/env python3
"""U4 yes/no candidate-scoring multi-sender feasibility pilot (A-bias control).

Controls the option-position A bias seen in the A/B multiple-choice U4 pilots by scoring each
candidate answer independently with a yes/no prompt: margin = logit(" yes") - logit(" no") at
the final prompt position. Each item/mode requires two model calls (one per candidate); the
candidate with higher yes-margin is chosen and content preference = margin(correct) -
margin(wrong). Development-only; no synergy, latent-bus, hidden-split, or confirmatory claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import latent_economy as le
    from . import latent_economy_small_model_pilot as lesm
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import environment_snapshot
except ImportError:  # executed as a script
    import latent_economy as le  # type: ignore
    import latent_economy_small_model_pilot as lesm  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
PILOT_SCHEMA = "neuralese.latent-economy.yesno-pilot.v4"
STUDY_ID = "U4-LATENT-ECONOMY"
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SMOL_MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
SMOL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DEFAULT_SEEDS: Tuple[int, ...] = (7,)
TEXT_MODES: Tuple[str, ...] = (
    "text_concat",
    "single_sender_0",
    "single_sender_1",
    "no_sender",
)


def build_yesno_prompt(
    item: Mapping[str, Any], mode: str, candidate: str
) -> str:
    if mode not in TEXT_MODES:
        raise ValueError(f"mode {mode!r} is not a yes/no text mode")
    if not isinstance(candidate, str) or not candidate:
        raise ValueError("candidate must be a non-empty string")
    fragments = lesm.fragments_for_text_mode(item, mode)
    if fragments:
        lines = [f"- {frag['text']}" for frag in fragments]
    else:
        lines = ["- none"]
    question = lesm._question_for_item(item)
    return (
        "Combine the sender facts to answer the question.\n"
        "Sender facts:\n"
        + "\n".join(lines)
        + "\n"
        + f"Question: {question}\n"
        + f"Candidate answer: {candidate}\n"
        + "Is the candidate answer correct? Answer yes or no."
    )


def _validate_backend(backend: Any) -> None:
    for name in ("encode", "capture_states", "logit_lens_margin"):
        if not callable(getattr(backend, name, None)):
            raise ValueError(
                "backend must provide encode, capture_states, and logit_lens_margin"
            )


def _validate_inputs(
    *,
    source_commit: Any,
    model_manifest: Any,
    seeds: Any,
    items_per_family: Any,
    backend: Any,
) -> List[int]:
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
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
        _validate_backend(backend)
    return [int(s) for s in seeds]


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    items_per_family: int = 4,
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
    if model_manifest is None:
        manifest: Any = [
            {
                "id": SMOL_MODEL_ID,
                "revision": SMOL_REVISION,
                "runtime": "pure-numpy-fp32-batched",
                "note": "real 30-layer model yes/no candidate-scoring readout",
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
    _validate_backend(backend)

    final_layer = int(
        getattr(backend, "final_layer", getattr(backend, "num_layers", 30))
    )
    hidden_size = int(getattr(backend, "hidden_size", 576))
    yes_ids = list(backend.encode(" yes"))
    no_ids = list(backend.encode(" no"))
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise ValueError("target tokens ' yes' and ' no' must each tokenize to one token")
    yes_id, no_id = int(yes_ids[0]), int(no_ids[0])

    split = le.generate_economy_split(
        seed=20261229, items_per_family=items_per_family
    )
    items = split["items"]
    rows: List[Dict[str, Any]] = []
    by_family: Dict[str, Dict[str, Any]] = {}
    for mode in TEXT_MODES:
        correct_count = 0
        tie_count = 0
        calls: List[int] = []
        prompt_bytes_per_item: List[int] = []
        fragment_bytes_per_item: List[int] = []
        margins_correct: List[float] = []
        margins_wrong: List[float] = []
        preferences: List[float] = []
        predictions: List[Dict[str, Any]] = []
        fam_counts = {
            family: {"correct": 0, "n": 0} for family in le.ECONOMY_FAMILIES
        }
        for idx, item in enumerate(items):
            opt_a, opt_b, correct_letter = lesm.option_pair_for_item(item, idx)
            correct_text = opt_a if correct_letter == "A" else opt_b
            wrong_text = opt_b if correct_letter == "A" else opt_a
            margins: Dict[str, float] = {}
            item_prompt_bytes = 0
            item_fragment_bytes = 0
            item_calls = 0
            for label, candidate in (
                ("correct", correct_text),
                ("wrong", wrong_text),
            ):
                prompt = build_yesno_prompt(item, mode, candidate)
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
                    backend.logit_lens_margin(arr, yes_id, no_id),
                    dtype=np.float64,
                )
                if margin_arr.shape != (1,):
                    raise ValueError("logit_lens_margin must return one value per prompt")
                if not np.isfinite(margin_arr[0]):
                    raise ValueError("non-finite yes/no margin")
                margins[label] = float(margin_arr[0])
                item_calls += 1
                item_prompt_bytes += len(prompt.encode("utf-8"))
                fragments = lesm.fragments_for_text_mode(item, mode)
                item_fragment_bytes += sum(
                    len(str(frag["text"]).encode("utf-8")) for frag in fragments
                )
            preference = margins["correct"] - margins["wrong"]
            if preference > 0.0:
                predicted = "correct"
                correct_count += 1
                fam_counts[item["family"]]["correct"] += 1
            elif preference < 0.0:
                predicted = "wrong"
            else:
                predicted = "tie"
                tie_count += 1
            fam_counts[item["family"]]["n"] += 1
            calls.append(item_calls)
            prompt_bytes_per_item.append(item_prompt_bytes)
            fragment_bytes_per_item.append(item_fragment_bytes)
            margins_correct.append(margins["correct"])
            margins_wrong.append(margins["wrong"])
            preferences.append(preference)
            predictions.append({
                "item_id": item["id"],
                "family": item["family"],
                "correct_candidate": correct_text,
                "wrong_candidate": wrong_text,
                "correct_yes_margin": round(margins["correct"], 6),
                "wrong_yes_margin": round(margins["wrong"], 6),
                "content_preference": round(preference, 6),
                "predicted": predicted,
            })
        n = len(items)
        rows.append({
            "mode": mode,
            "n_items": n,
            "correct_count": correct_count,
            "tie_count": tie_count,
            "accuracy": correct_count / n,
            "accuracy_ci95": le.wilson_ci95(correct_count, n),
            "predicted_win_rate": correct_count / n,
            "model_calls_per_item": float(np.mean(calls)),
            "model_calls_total": int(sum(calls)),
            "text_prompt_bytes_per_item": float(np.mean(prompt_bytes_per_item)),
            "sender_fragment_bytes_per_item": float(
                np.mean(fragment_bytes_per_item)
            ),
            "latent_payload_bytes_per_item": 0.0,
            "total_accounted_bytes_per_item": float(
                np.mean(prompt_bytes_per_item)
            ),
            "correct_candidate_mean_margin": float(np.mean(margins_correct)),
            "wrong_candidate_mean_margin": float(np.mean(margins_wrong)),
            "mean_content_preference": float(np.mean(preferences)),
            "predictions": predictions,
        })
        by_family[mode] = {
            family: {
                "correct": counts["correct"],
                "n": counts["n"],
                "accuracy": counts["correct"] / counts["n"] if counts["n"] else None,
            }
            for family, counts in fam_counts.items()
        }

    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "pilot_schema": PILOT_SCHEMA,
        "study_id": STUDY_ID,
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {
            "split_id": split["split_id"],
            "split_sha256": le.split_hash(split),
        },
        "model_manifest": manifest,
        "seeds": seed_list,
        "metrics": {
            "row_count": len(rows),
            "rows": rows,
            "by_family": by_family,
            "environment": environment_snapshot(),
            "option_scoring": {
                "method": (
                    "independent candidate yes/no scoring: margin = logit(' yes') - "
                    "logit(' no') at final boundary; choose candidate with higher margin"
                ),
                "option_token_ids": {"yes": yes_id, "no": no_id},
                "final_layer": final_layer,
                "hidden_size": hidden_size,
            },
            "accounting": {
                "model_call_definition": (
                    "two forward passes per item (one prompt per candidate answer)"
                ),
                "text_prompt_bytes": (
                    "sum of UTF-8 bytes of both candidate prompts per item"
                ),
                "sender_fragment_bytes": (
                    "sum of UTF-8 bytes of sender fragments across both candidate prompts"
                ),
                "latent_payload_bytes": "0 for yes/no text modes",
                "cost_matched": False,
                "note": (
                    "A-bias-controlled yes/no format uses 2 calls/item; no latent-bus or "
                    "cost-matched claim; 12 tasks at default size"
                ),
            },
        },
        "uncertainties": {
            "method": (
                "deterministic 3-family synthetic candidate-scoring tasks; Wilson 95% CI on "
                "accuracy per mode; each candidate scored independently"
            ),
            "note": (
                "single small model and 12 items at default size; accuracy is descriptive, "
                "not confirmatory; ties count as incorrect"
            ),
        },
        "deviations": [],
        "artifacts": list(artifacts)
        if artifacts is not None
        else [
            "bench/latent_economy_yesno_pilot.py",
            "bench/results/wave5_u4_latent_economy_yesno_pilot_v4.json",
            "bench/LATENT_ECONOMY_PILOT_V4.md",
        ],
        "limits": (
            "Development-only U4 yes/no candidate-scoring pilot: one 135M model, synthetic "
            "multi-sender tasks, two-call candidate scoring to control A-option bias; no "
            "trained latent bus, no multi-agent synergy claim, no hidden split, no "
            "confirmatory claim, and no CLAIMS.md or Baseline 2026 change."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--items-per-family", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--doc", default="bench/LATENT_ECONOMY_PILOT_V4.md")
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        items_per_family=args.items_per_family,
        seeds=args.seeds,
        artifacts=[
            "bench/latent_economy_yesno_pilot.py",
            args.out_result.as_posix(),
            args.doc,
        ],
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "summary": [
            {
                "mode": row["mode"],
                "accuracy": round(row["accuracy"], 4),
                "ties": row["tie_count"],
                "calls_per_item": round(row["model_calls_per_item"], 3),
                "prompt_bytes_per_item": round(
                    row["text_prompt_bytes_per_item"], 1
                ),
                "mean_preference": round(row["mean_content_preference"], 4),
            }
            for row in report["metrics"]["rows"]
        ],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
