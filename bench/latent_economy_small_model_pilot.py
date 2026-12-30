#!/usr/bin/env python3
"""U4 real small-model multi-sender feasibility pilot (development-only).

Evaluates the deterministic U4 multi-sender tasks with a real cached small model
(HuggingFaceTB/SmolLM2-135M, pure NumPy) via two-option multiple-choice scoring at the final
layer: logit(" A") - logit(" B") after final RMSNorm and tied unembedding.

Modes:
- text_concat: all sender fragments in one prompt (1 model call/task);
- single_sender_0 / single_sender_1: only one sender fragment (1 call/task);
- no_sender: no fragments (1 call/task);
- latent_mean_hidden: untrained proxy that encodes each sender fragment separately and averages
  the last-layer residual vectors (one call per sender), then applies the same option readout.

Reports accuracy and explicit model-call and byte accounting separately. Modes are not
cost-matched; no trained latent bus, multi-agent synergy claim, hidden split, or confirmatory
claim is produced.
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
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import environment_snapshot
except ImportError:  # executed as a script
    import latent_economy as le  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
PILOT_SCHEMA = "neuralese.latent-economy.small-model-pilot.v2"
STUDY_ID = "U4-LATENT-ECONOMY"
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SMOL_MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
SMOL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DEFAULT_SEEDS: Tuple[int, ...] = (7,)
PILOT_MODES: Tuple[str, ...] = (
    "text_concat",
    "single_sender_0",
    "single_sender_1",
    "no_sender",
    "latent_mean_hidden",
)
_ROLE_VOCAB = ("admin", "auditor", "courier", "navigator")


def _question_for_item(item: Mapping[str, Any]) -> str:
    family = item["family"]
    spec = item["spec"]
    if family == "sum_chain":
        return "What is the sum of the two sender numbers?"
    if family == "role_permutation":
        return f"What is the role of {spec['query_name']}?"
    if family == "set_intersection":
        return "Which token is common to both sender sets?"
    raise ValueError(f"unknown family {family!r}")


def _wrong_answer_for_item(item: Mapping[str, Any]) -> str:
    family = item["family"]
    spec = item["spec"]
    answer = str(le.oracle_answer(item)["value"])
    if family == "sum_chain":
        wrong = str(int(spec["a"]) + int(spec["b"]) + 7)
    elif family == "role_permutation":
        wrong = next(role for role in _ROLE_VOCAB if role != answer)
    elif family == "set_intersection":
        sets = spec["sets"]
        diff = sorted(set(sets[0]) - set(sets[1]))
        if not diff:
            diff = sorted(set(sets[1]) - set(sets[0]))
        if not diff:
            raise ValueError("set_intersection task has no wrong token")
        wrong = str(diff[0])
    else:
        raise ValueError(f"unknown family {family!r}")
    if wrong == answer:
        raise ValueError("distractor equals oracle answer")
    return wrong


def option_pair_for_item(
    item: Mapping[str, Any], item_index: int
) -> Tuple[str, str, str]:
    """Return (option_a_text, option_b_text, correct_letter); index alternates A/B order."""
    if isinstance(item_index, bool) or not isinstance(item_index, int):
        raise ValueError("item_index must be an int")
    answer = str(le.oracle_answer(item)["value"])
    wrong = _wrong_answer_for_item(item)
    if item_index % 2 == 0:
        return answer, wrong, "A"
    return wrong, answer, "B"


def fragments_for_text_mode(
    item: Mapping[str, Any], mode: str
) -> List[Mapping[str, Any]]:
    fragments = list(item["sender_fragments"])
    if mode == "text_concat":
        return fragments
    if mode == "single_sender_0":
        return fragments[:1]
    if mode == "single_sender_1":
        return fragments[1:2]
    if mode == "no_sender":
        return []
    raise ValueError(f"mode {mode!r} is not a text-prompt mode")


def build_multiple_choice_prompt(
    item: Mapping[str, Any], mode: str, option_a: str, option_b: str
) -> str:
    if mode == "latent_mean_hidden" or mode not in PILOT_MODES:
        raise ValueError(f"mode {mode!r} is not a text-prompt mode")
    if not isinstance(option_a, str) or not isinstance(option_b, str):
        raise ValueError("options must be strings")
    fragments = fragments_for_text_mode(item, mode)
    if fragments:
        statement_lines = [f"- {frag['text']}" for frag in fragments]
    else:
        statement_lines = ["- none"]
    question = _question_for_item(item)
    return (
        "Combine the sender facts to answer the question.\n"
        "Sender facts:\n"
        + "\n".join(statement_lines)
        + "\n"
        + f"Question: {question}\n"
        + f"Options: A) {option_a}  B) {option_b}\n"
        + "Answer with one letter, A or B."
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
                "note": "real 30-layer model multiple-choice readout; untrained mean-hidden proxy",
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
    a_ids = list(backend.encode(" A"))
    b_ids = list(backend.encode(" B"))
    if len(a_ids) != 1 or len(b_ids) != 1:
        raise ValueError("option tokens ' A' and ' B' must each tokenize to one token")
    a_id, b_id = int(a_ids[0]), int(b_ids[0])

    split = le.generate_economy_split(
        seed=20261229, items_per_family=items_per_family
    )
    items = split["items"]
    rows: List[Dict[str, Any]] = []
    by_family: Dict[str, Dict[str, Any]] = {}
    for mode in PILOT_MODES:
        correct = 0
        calls: List[int] = []
        text_bytes: List[int] = []
        frag_bytes: List[int] = []
        latent_bytes: List[int] = []
        margins: List[float] = []
        predictions: List[Dict[str, Any]] = []
        fam_counts = {
            family: {"correct": 0, "n": 0} for family in le.ECONOMY_FAMILIES
        }
        for idx, item in enumerate(items):
            opt_a, opt_b, correct_letter = option_pair_for_item(item, idx)
            if mode == "latent_mean_hidden":
                fragments = list(item["sender_fragments"])
                if not fragments:
                    raise ValueError("latent mode requires at least one sender fragment")
                hidden_sum = np.zeros(hidden_size, dtype=np.float32)
                for frag in fragments:
                    ids = list(backend.encode(str(frag["text"])))
                    if not ids:
                        raise ValueError("sender fragment tokenized to zero tokens")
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
                    hidden_sum += arr[0, -1, :]
                mean_hidden = (hidden_sum / len(fragments)).reshape(
                    1, 1, hidden_size
                )
                margin_arr = np.asarray(
                    backend.logit_lens_margin(mean_hidden, a_id, b_id),
                    dtype=np.float64,
                )
                if margin_arr.shape != (1,):
                    raise ValueError("logit_lens_margin must return one value per prompt")
                margin = float(margin_arr[0])
                calls.append(len(fragments))
                text_bytes.append(0)
                frag_bytes.append(0)
                latent_bytes.append(len(fragments) * hidden_size * 4)
            else:
                prompt = build_multiple_choice_prompt(
                    item, mode, opt_a, opt_b
                )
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
                    backend.logit_lens_margin(arr, a_id, b_id),
                    dtype=np.float64,
                )
                if margin_arr.shape != (1,):
                    raise ValueError("logit_lens_margin must return one value per prompt")
                margin = float(margin_arr[0])
                calls.append(1)
                text_bytes.append(len(prompt.encode("utf-8")))
                fragments = fragments_for_text_mode(item, mode)
                frag_bytes.append(
                    sum(len(str(frag["text"]).encode("utf-8")) for frag in fragments)
                )
                latent_bytes.append(0)
            if not np.isfinite(margin):
                raise ValueError("non-finite option margin")
            predicted = "A" if margin > 0.0 else "B"
            if predicted == correct_letter:
                correct += 1
                fam_counts[item["family"]]["correct"] += 1
            fam_counts[item["family"]]["n"] += 1
            margins.append(margin)
            predictions.append({
                "item_id": item["id"],
                "family": item["family"],
                "predicted": predicted,
                "correct_option": correct_letter,
                "margin": round(margin, 6),
            })
        n = len(items)
        total_bytes = [
            float(t + l) for t, l in zip(text_bytes, latent_bytes)
        ]
        rows.append({
            "mode": mode,
            "n_items": n,
            "correct": correct,
            "accuracy": correct / n,
            "accuracy_ci95": le.wilson_ci95(correct, n),
            "model_calls_per_item": float(np.mean(calls)),
            "model_calls_total": int(sum(calls)),
            "text_prompt_bytes_per_item": float(np.mean(text_bytes)),
            "sender_fragment_bytes_per_item": float(np.mean(frag_bytes)),
            "latent_payload_bytes_per_item": float(np.mean(latent_bytes)),
            "total_accounted_bytes_per_item": float(np.mean(total_bytes)),
            "mean_option_margin": float(np.mean(margins)),
            "predicted_A_rate": float(
                np.mean([1.0 if p["predicted"] == "A" else 0.0 for p in predictions])
            ),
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
                    "final-boundary logit-lens margin logit(' A') - logit(' B') after all "
                    "layers, final RMSNorm, and tied unembedding"
                ),
                "option_token_ids": {"A": a_id, "B": b_id},
                "final_layer": final_layer,
                "hidden_size": hidden_size,
            },
            "accounting": {
                "model_call_definition": (
                    "one forward pass over the full text prompt for text modes; one forward pass "
                    "per sender fragment for latent_mean_hidden"
                ),
                "text_prompt_bytes": (
                    "UTF-8 bytes of the full prompt passed to the model (text modes; 0 for latent)"
                ),
                "sender_fragment_bytes": (
                    "UTF-8 bytes of included sender fragment texts only (text modes; 0 for latent)"
                ),
                "latent_payload_bytes": (
                    "sender_count * hidden_size * 4 bytes: raw float32 last-layer residual "
                    "vectors averaged by an untrained mean combiner"
                ),
                "total_accounted_bytes": "text_prompt_bytes + latent_payload_bytes",
                "cost_matched": False,
                "note": (
                    "Modes are not call/byte matched; calls and bytes are reported separately and "
                    "no multi-agent synergy claim is made."
                ),
            },
        },
        "uncertainties": {
            "method": (
                "deterministic 3-family synthetic multiple-choice tasks; Wilson 95% CI on "
                "accuracy per mode; option order alternates A/B by item index"
            ),
            "note": (
                "single small model and 12 items at default size; accuracy is a development "
                "descriptive readout, not a confirmatory estimate"
            ),
        },
        "deviations": [],
        "artifacts": list(artifacts)
        if artifacts is not None
        else [
            "bench/latent_economy_small_model_pilot.py",
            "bench/results/wave5_u4_latent_economy_small_model_pilot_v2.json",
            "bench/LATENT_ECONOMY_PILOT_V2.md",
        ],
        "limits": (
            "Development-only U4 small-model feasibility pilot: one 135M model, synthetic "
            "multi-sender tasks, two-option final-layer logit readout; latent_mean_hidden is an "
            "untrained mean-of-residual proxy, not a trained latent bus; modes are not call/byte "
            "matched; no multi-agent synergy claim, no hidden split, no confirmatory claim, and "
            "no CLAIMS.md or Baseline 2026 change."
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
    parser.add_argument("--model", choices=("smol", "qwen"), default="smol")
    parser.add_argument("--doc", default="bench/LATENT_ECONOMY_PILOT_V2.md")
    args = parser.parse_args(argv)
    backend = None
    manifest = None
    if args.model == "qwen":
        try:
            from .mechanistic_patching_pilot import QwenPatchingBackend
        except ImportError:  # executed as a script
            from mechanistic_patching_pilot import QwenPatchingBackend  # type: ignore
        backend = QwenPatchingBackend()
        manifest = [
            {
                "id": "Qwen/Qwen2.5-0.5B",
                "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
                "runtime": "pure-numpy-bf16-streaming-batched",
                "note": (
                    "real 24-layer model multiple-choice readout; untrained mean-hidden proxy"
                ),
            }
        ]
    report = run_pilot(
        source_commit=args.source_commit,
        model_manifest=manifest,
        items_per_family=args.items_per_family,
        seeds=args.seeds,
        backend=backend,
        artifacts=[
            "bench/latent_economy_small_model_pilot.py",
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
                "calls_per_item": round(row["model_calls_per_item"], 3),
                "text_prompt_bytes_per_item": round(row["text_prompt_bytes_per_item"], 1),
                "sender_fragment_bytes_per_item": round(
                    row["sender_fragment_bytes_per_item"], 1
                ),
                "latent_payload_bytes_per_item": round(
                    row["latent_payload_bytes_per_item"], 1
                ),
            }
            for row in report["metrics"]["rows"]
        ],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
