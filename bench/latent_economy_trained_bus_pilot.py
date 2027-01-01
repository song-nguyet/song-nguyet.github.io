#!/usr/bin/env python3
"""U4 trained/cost-matched latent-bus feasibility pilot (development-only, v5).

Follow-up to the U4 scaffold and real small-model text/yes-no pilots: trains a neural
latent-bus protocol from frozen SmolLM2-135M final-layer mean-pooled contextual hidden states
of sender fragments to a family-specific receiver. Each sender message is a 4-float16 vector
(8 bytes per sender, equal to the scaffold's `LATENT_BYTES_PER_SENDER = 8`), and the receiver is
a small tanh MLP trained on a separate task split; test items come from an independent seed.
Compares the full multi-sender latent bus against single-sender-0, single-sender-1, and
no-sender controls using the same trained receiver, and reports explicit payload/call
accounting.

Development-only; no LLM text-receiver baseline in this run, no multi-agent synergy claim, no
hidden split, no confirmatory claim, and no CLAIMS.md or Baseline 2026 change.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import environment_snapshot
except ImportError:  # executed as a script
    import latent_economy as le  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
PILOT_SCHEMA = "neuralese.latent-economy.trained-bus-pilot.v5"
STUDY_ID = "U4-LATENT-ECONOMY"
SPLIT_ID = "u4-latent-economy-trained-bus-v5"
HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SMOL_MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
SMOL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
TRAIN_SPLIT_SEED = 20261230
TEST_SPLIT_SEED = 20261231
TRAIN_ITEMS_PER_FAMILY = 60
TEST_ITEMS_PER_FAMILY = 20
LATENT_DIM = 4
LATENT_DTYPE = "float16"
LATENT_BYTES_PER_SENDER = 8
RECEIVER_HIDDEN = 32
TRAIN_EPOCHS = 400
LEARNING_RATE = 0.01
MODES: Tuple[str, ...] = (
    "latent_bus",
    "single_sender_0",
    "single_sender_1",
    "no_sender",
)
ROLE_VOCAB: Tuple[str, ...] = ("admin", "auditor", "courier", "navigator")
TOKEN_VOCAB: Tuple[str, ...] = (
    "amber", "cedar", "cobalt", "dune", "ember",
    "flint", "grove", "harbor", "ivory", "juniper",
)


def _softmax(z: np.ndarray) -> np.ndarray:
    m = np.max(z, axis=-1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _build_slot_features(
    item: Mapping[str, Any],
    features: Mapping[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, int]:
    dim = next(iter(features.values())).shape[0]
    slots = np.zeros((3, dim + 3), dtype=np.float64)
    mask = np.zeros(3, dtype=np.float64)
    frags = list(item["sender_fragments"])
    for s, frag in enumerate(frags):
        h = np.asarray(features[str(frag["text"])], dtype=np.float64)
        slots[s, :dim] = h
        slots[s, dim + s] = 1.0
        mask[s] = 1.0
    return slots, mask, len(frags)


def _init_params(rng: np.random.Generator, dim: int, family: str) -> Dict[str, np.ndarray]:
    out_dim = 1 if family == "sum_chain" else (4 if family == "role_permutation" else 10)
    in_enc = dim + 3
    in_dec = 3 * LATENT_DIM
    return {
        "W_e": rng.normal(0.0, 0.5 / math.sqrt(in_enc), (in_enc, LATENT_DIM)),
        "b_e": np.zeros(LATENT_DIM, dtype=np.float64),
        "W1": rng.normal(0.0, 1.0 / math.sqrt(in_dec), (in_dec, RECEIVER_HIDDEN)),
        "b1": np.zeros(RECEIVER_HIDDEN, dtype=np.float64),
        "W2": rng.normal(0.0, 1.0 / math.sqrt(RECEIVER_HIDDEN), (RECEIVER_HIDDEN, out_dim)),
        "b2": np.zeros(out_dim, dtype=np.float64),
    }


def _forward_batch(
    X_slots: np.ndarray,
    masks: np.ndarray,
    params: Mapping[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = (X_slots @ params["W_e"] + params["b_e"]) * masks[:, :, None]
    z_flat = z.reshape(X_slots.shape[0], 3 * LATENT_DIM)
    hidden = np.tanh(z_flat @ params["W1"] + params["b1"])
    out = hidden @ params["W2"] + params["b2"]
    return z_flat, hidden, out


def _family_targets(items: Sequence[Mapping[str, Any]], family: str) -> np.ndarray:
    if family == "sum_chain":
        return np.asarray(
            [(float(le.oracle_answer(it)["value"]) - 100.0) / 100.0 for it in items],
            dtype=np.float64,
        ).reshape(-1, 1)
    if family == "role_permutation":
        return np.asarray(
            [ROLE_VOCAB.index(str(le.oracle_answer(it)["value"])) for it in items],
            dtype=np.int64,
        )
    if family == "set_intersection":
        return np.asarray(
            [TOKEN_VOCAB.index(str(le.oracle_answer(it)["value"])) for it in items],
            dtype=np.int64,
        )
    raise ValueError(f"unknown family {family!r}")


def _train_family(
    family: str,
    items: Sequence[Mapping[str, Any]],
    features: Mapping[str, np.ndarray],
    *,
    epochs: int,
    lr: float,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], List[float]]:
    if not items:
        raise ValueError("training split empty for family")
    dim = next(iter(features.values())).shape[0]
    n = len(items)
    X_slots = np.zeros((n, 3, dim + 3), dtype=np.float64)
    masks = np.zeros((n, 3), dtype=np.float64)
    for i, item in enumerate(items):
        slots, mask, _ = _build_slot_features(item, features)
        X_slots[i] = slots
        masks[i] = mask
    targets = _family_targets(items, family)
    rng = np.random.default_rng(seed)
    params = _init_params(rng, dim, family)
    names = ("W_e", "b_e", "W1", "b1", "W2", "b2")
    m = {k: np.zeros_like(params[k]) for k in names}
    v = {k: np.zeros_like(params[k]) for k in names}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    losses: List[float] = []
    for epoch in range(1, epochs + 1):
        z_flat, hidden, out = _forward_batch(X_slots, masks, params)
        if family == "sum_chain":
            diff = out - targets
            loss = float(np.mean(diff * diff))
            dout = (2.0 / n) * diff
        else:
            probs = _softmax(out)
            idx = np.arange(n)
            loss = float(-np.mean(np.log(np.clip(probs[idx, targets], 1e-12, None))))
            dout = probs.copy()
            dout[idx, targets] -= 1.0
            dout /= n
        dW2 = hidden.T @ dout
        db2 = np.sum(dout, axis=0)
        dhidden = (dout @ params["W2"].T) * (1.0 - hidden * hidden)
        dW1 = z_flat.T @ dhidden
        db1 = np.sum(dhidden, axis=0)
        dz = (dhidden @ params["W1"].T).reshape(n, 3, LATENT_DIM)
        dz = dz * masks[:, :, None]
        dW_e = np.einsum("nsd,nse->de", X_slots, dz)
        db_e = np.sum(dz, axis=(0, 1))
        grads = {
            "W_e": dW_e, "b_e": db_e, "W1": dW1, "b1": db1, "W2": dW2, "b2": db2,
        }
        for name in names:
            m[name] = beta1 * m[name] + (1.0 - beta1) * grads[name]
            v[name] = beta2 * v[name] + (1.0 - beta2) * (grads[name] ** 2)
            m_hat = m[name] / (1.0 - beta1 ** epoch)
            v_hat = v[name] / (1.0 - beta2 ** epoch)
            params[name] = params[name] - lr * m_hat / (np.sqrt(v_hat) + eps)
        losses.append(loss)
    return params, losses


def _active_slots(sender_count: int, mode: str) -> List[int]:
    if mode == "latent_bus":
        return list(range(sender_count))
    if mode == "single_sender_0":
        return [0]
    if mode == "single_sender_1":
        return [1] if sender_count >= 2 else []
    if mode == "no_sender":
        return []
    raise ValueError(f"unknown mode {mode!r}")


def _predict_item(
    params: Mapping[str, np.ndarray],
    item: Mapping[str, Any],
    features: Mapping[str, np.ndarray],
    mode: str,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    dim = next(iter(features.values())).shape[0]
    slots, _mask, sender_count = _build_slot_features(item, features)
    active = _active_slots(sender_count, mode)
    z = np.zeros((3, LATENT_DIM), dtype=np.float64)
    for s in active:
        z[s] = slots[s] @ params["W_e"] + params["b_e"]
    z_q = z.astype(np.float16).astype(np.float64)
    z_flat = z_q.reshape(1, 3 * LATENT_DIM)
    hidden = np.tanh(z_flat @ params["W1"] + params["b1"])
    out = (hidden @ params["W2"] + params["b2"])[0]
    return out, z, active


def _accuracy_stats(correct: int, n: int) -> Dict[str, Any]:
    return {
        "correct": int(correct),
        "n": int(n),
        "accuracy": float(correct / n) if n else None,
        "accuracy_ci95": le.wilson_ci95(int(correct), int(n)) if n else None,
    }


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = (7,),
    embedder: Any = None,
    train_items_per_family: int = TRAIN_ITEMS_PER_FAMILY,
    test_items_per_family: int = TEST_ITEMS_PER_FAMILY,
    train_epochs: int = TRAIN_EPOCHS,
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
    for name, value in (
        ("train_items_per_family", train_items_per_family),
        ("test_items_per_family", test_items_per_family),
        ("train_epochs", train_epochs),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive int")
    if embedder is None:
        try:
            from .privacy_contextual_pilot import SmolContextualHiddenEmbedder
        except ImportError:  # executed as a script
            from privacy_contextual_pilot import SmolContextualHiddenEmbedder  # type: ignore
        embedder = SmolContextualHiddenEmbedder()
    if not callable(getattr(embedder, "encode_texts", None)):
        raise ValueError("embedder must provide encode_texts")
    t0 = time.perf_counter()
    train_split = le.generate_economy_split(
        seed=TRAIN_SPLIT_SEED, items_per_family=train_items_per_family
    )
    test_split = le.generate_economy_split(
        seed=TEST_SPLIT_SEED, items_per_family=test_items_per_family
    )
    all_texts: List[str] = []
    seen = set()
    for split in (train_split, test_split):
        for item in split["items"]:
            for frag in item["sender_fragments"]:
                text = str(frag["text"])
                if text not in seen:
                    seen.add(text)
                    all_texts.append(text)
    raw = np.asarray(embedder.encode_texts(all_texts), dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] != len(all_texts) or raw.shape[1] < 1:
        raise ValueError("embedder must return [n_texts, dim] features")
    if not np.all(np.isfinite(raw)):
        raise ValueError("sender features must be finite")
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("zero sender feature norm")
    raw = raw / norms
    feature_dim = int(raw.shape[1])
    if getattr(embedder, "hidden_size", None) is not None and int(
        embedder.hidden_size
    ) != feature_dim:
        raise ValueError("embedder hidden_size disagrees with returned features")
    features = {text: raw[i] for i, text in enumerate(all_texts)}

    train_by_family = {
        fam: [it for it in train_split["items"] if it["family"] == fam]
        for fam in le.ECONOMY_FAMILIES
    }
    test_by_family = {
        fam: [it for it in test_split["items"] if it["family"] == fam]
        for fam in le.ECONOMY_FAMILIES
    }
    seed_list = [int(s) for s in seeds]
    trained: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {}
    trained_losses: Dict[int, Dict[str, List[float]]] = {}
    training_info: Dict[str, Any] = {}
    for seed in seed_list:
        trained[seed] = {}
        trained_losses[seed] = {}
        for fam_idx, fam in enumerate(le.ECONOMY_FAMILIES):
            params, losses = _train_family(
                fam,
                train_by_family[fam],
                features,
                epochs=train_epochs,
                lr=LEARNING_RATE,
                seed=seed * 10007 + fam_idx * 101,
            )
            trained[seed][fam] = params
            trained_losses[seed][fam] = losses
        training_info[str(seed)] = {}
        for fam in le.ECONOMY_FAMILIES:
            params = trained[seed][fam]
            losses = trained_losses[seed][fam]
            # Training diagnostic on the full latent bus with quantized messages.
            train_correct = 0
            train_sum_err: List[float] = []
            for item in train_by_family[fam]:
                out, _z, _active = _predict_item(
                    params, item, features, "latent_bus"
                )
                if fam == "sum_chain":
                    pred = float(out[0]) * 100.0 + 100.0
                    truth = float(le.oracle_answer(item)["value"])
                    if int(round(pred)) == int(round(truth)):
                        train_correct += 1
                    train_sum_err.append(abs(pred - truth))
                elif fam == "role_permutation":
                    pred_idx = int(np.argmax(out))
                    truth_idx = ROLE_VOCAB.index(
                        str(le.oracle_answer(item)["value"])
                    )
                    if pred_idx == truth_idx:
                        train_correct += 1
                else:
                    pred_idx = int(np.argmax(out))
                    truth_idx = TOKEN_VOCAB.index(
                        str(le.oracle_answer(item)["value"])
                    )
                    if pred_idx == truth_idx:
                        train_correct += 1
            fam_info = {
                "final_loss": float(losses[-1]) if losses else None,
                "initial_loss": float(losses[0]) if losses else None,
                "epochs": int(train_epochs),
                "learning_rate": float(LEARNING_RATE),
                "parameter_count": int(
                    sum(int(np.asarray(v).size) for v in params.values())
                ),
                "train_exact_accuracy": float(
                    train_correct / len(train_by_family[fam])
                ),
            }
            if fam == "sum_chain":
                fam_info["train_sum_mae"] = float(np.mean(train_sum_err))
            training_info[str(seed)][fam] = fam_info

    rows: List[Dict[str, Any]] = []
    mode_summaries: Dict[str, Any] = {}
    for mode in MODES:
        per_family: Dict[str, Any] = {}
        for fam in le.ECONOMY_FAMILIES:
            items = test_by_family[fam]
            n = len(items)
            # Aggregate raw prediction outcomes across seeds.
            seed_exact_accs: List[float] = []
            seed_maes: List[float] = []
            seed_corrs: List[float] = []
            seed_tol5: List[float] = []
            total_correct = 0
            for seed in seed_list:
                params = trained[seed][fam]
                preds: List[float] = []
                truths: List[float] = []
                correct = 0
                for item in items:
                    out, _z, _active = _predict_item(
                        params, item, features, mode
                    )
                    truth_val = le.oracle_answer(item)["value"]
                    if fam == "sum_chain":
                        pred_sum = float(out[0]) * 100.0 + 100.0
                        if int(round(pred_sum)) == int(round(float(truth_val))):
                            correct += 1
                        preds.append(pred_sum)
                        truths.append(float(truth_val))
                    elif fam == "role_permutation":
                        if int(np.argmax(out)) == ROLE_VOCAB.index(str(truth_val)):
                            correct += 1
                    else:
                        if int(np.argmax(out)) == TOKEN_VOCAB.index(str(truth_val)):
                            correct += 1
                total_correct += correct
                seed_exact_accs.append(correct / n)
                if fam == "sum_chain":
                    p_arr = np.asarray(preds, dtype=np.float64)
                    t_arr = np.asarray(truths, dtype=np.float64)
                    err = np.abs(p_arr - t_arr)
                    seed_maes.append(float(np.mean(err)))
                    seed_tol5.append(float(np.mean(err <= 5.0)))
                    if np.std(p_arr) > 1e-12 and np.std(t_arr) > 1e-12:
                        seed_corrs.append(float(np.corrcoef(p_arr, t_arr)[0, 1]))
                    else:
                        seed_corrs.append(0.0)
            avg_acc = float(np.mean(seed_exact_accs))
            fam_result: Dict[str, Any] = {
                "n": n,
                "accuracy": avg_acc,
                "accuracy_ci95": le.wilson_ci95(
                    int(round(avg_acc * n)), n
                ),
                "mean_correct_across_seeds": float(
                    total_correct / len(seed_list)
                ),
            }
            if fam == "sum_chain":
                fam_result["exact_accuracy"] = avg_acc
                fam_result["mae"] = float(np.mean(seed_maes))
                fam_result["correlation"] = float(np.mean(seed_corrs))
                fam_result["tolerance_5_accuracy"] = float(np.mean(seed_tol5))
            per_family[fam] = fam_result
            rows.append({
                "mode": mode,
                "family": fam,
                "n_items": n,
                "accuracy": avg_acc,
                **({"mae": fam_result["mae"], "correlation": fam_result["correlation"]} if fam == "sum_chain" else {}),
            })
        sum_exact = per_family["sum_chain"]["accuracy"]
        role_acc = per_family["role_permutation"]["accuracy"]
        set_acc = per_family["set_intersection"]["accuracy"]
        overall = {
            "n_items": len(test_split["items"]),
            "mean_family_exact_accuracy": float(
                (sum_exact + role_acc + set_acc) / 3.0
            ),
            "sum_exact_accuracy": sum_exact,
            "sum_mae": per_family["sum_chain"]["mae"],
            "sum_correlation": per_family["sum_chain"]["correlation"],
            "role_accuracy": role_acc,
            "set_accuracy": set_acc,
        }
        # Accounting by mode.
        latent_bytes: List[float] = []
        text_fragment_bytes: List[float] = []
        sender_calls: List[float] = []
        for item in test_split["items"]:
            sender_count = len(item["sender_fragments"])
            active = _active_slots(sender_count, mode)
            sender_calls.append(float(len(active)))
            latent_bytes.append(float(len(active)) * float(LATENT_BYTES_PER_SENDER))
            text_fragment_bytes.append(
                float(
                    sum(
                        len(str(item["sender_fragments"][s]["text"]).encode("utf-8"))
                        for s in active
                    )
                )
            )
        avg_latent = float(np.mean(latent_bytes))
        avg_text_frag = float(np.mean(text_fragment_bytes))
        accounting = {
            "encoder_model_calls_per_item": float(np.mean(sender_calls)),
            "receiver_head_calls_per_item": 1.0,
            "latent_bytes_per_sender": int(LATENT_BYTES_PER_SENDER),
            "latent_payload_bytes_per_item": avg_latent,
            "text_fragment_bytes_per_item": avg_text_frag,
            "latent_dtype": LATENT_DTYPE,
            "latent_dim": int(LATENT_DIM),
            "cost_matched": bool(avg_latent <= avg_text_frag + 1e-9),
            "cost_matching_definition": (
                "latent payload fixed at 8 bytes per sender (4 x float16), equal to the "
                "U4 scaffold LATENT_BYTES_PER_SENDER=8; compared against sum of active "
                "sender-fragment UTF-8 bytes per item"
            ),
        }
        mode_summaries[mode] = {
            "overall": overall,
            "per_family": per_family,
            "accounting": accounting,
        }

    metrics = {
        "row_count": len(rows),
        "rows": rows,
        "modes": mode_summaries,
        "latent_budget": {
            "latent_dim": int(LATENT_DIM),
            "latent_dtype": LATENT_DTYPE,
            "latent_bytes_per_sender": int(LATENT_BYTES_PER_SENDER),
            "feature_dim": feature_dim,
            "sender_feature": (
                "frozen final-layer mean-pooled contextual hidden state of each sender "
                "fragment, L2-normalized"
            ),
            "encoder": "per-family linear projection with slot one-hot, output 4-D latent",
            "receiver": "per-family tanh MLP (hidden 32) over 3 x 4-D slots",
            "quantization": "test-time latents cast to float16 (8 bytes/sender)",
        },
        "training": {
            "split_seed": int(TRAIN_SPLIT_SEED),
            "test_split_seed": int(TEST_SPLIT_SEED),
            "train_items_per_family": int(train_items_per_family),
            "test_items_per_family": int(test_items_per_family),
            "train_epochs": int(train_epochs),
            "learning_rate": float(LEARNING_RATE),
            "optimizer": "full-batch Adam (beta1=0.9, beta2=0.999, eps=1e-8)",
            "seeds": training_info,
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
                "runtime": "pure-numpy-fp32-contextual-hidden-states",
                "note": (
                    "frozen final-layer mean-pooled contextual hidden states as sender "
                    "features; trained numpy encoder/receiver latent bus"
                ),
            }
        ]
    else:
        manifest = copy.deepcopy(model_manifest)
    split_payload = {
        "split_id": SPLIT_ID,
        "train_seed": int(TRAIN_SPLIT_SEED),
        "test_seed": int(TEST_SPLIT_SEED),
        "train_items_per_family": int(train_items_per_family),
        "test_items_per_family": int(test_items_per_family),
        "families": list(le.ECONOMY_FAMILIES),
        "modes": list(MODES),
        "latent_budget": {
            "latent_dim": int(LATENT_DIM),
            "latent_dtype": LATENT_DTYPE,
            "bytes_per_sender": int(LATENT_BYTES_PER_SENDER),
        },
        "training": {
            "epochs": int(train_epochs),
            "learning_rate": float(LEARNING_RATE),
            "receiver_hidden": int(RECEIVER_HIDDEN),
            "seeds": list(seed_list),
        },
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
                "held-out-seed synthetic multi-sender tasks; frozen SmolLM2-135M final-layer "
                "mean-pooled contextual sender features; per-family trained linear encoder to "
                "4-D float16 latent slots and tanh MLP receiver; full latent bus compared with "
                "single-sender/no-sender controls using the same trained receiver"
            ),
            "note": (
                "60 train / 20 test items per family; sender features are frozen; test-time "
                "latent messages quantized to float16; no LLM text-receiver baseline in this "
                "run and no multi-agent synergy claim"
            ),
        },
        "deviations": [],
        "artifacts": list(artifacts)
        if artifacts is not None
        else [
            "bench/latent_economy_trained_bus_pilot.py",
            "bench/results/wave5_u4_latent_economy_trained_bus_v5.json",
            "bench/LATENT_ECONOMY_PILOT_V5.md",
        ],
        "limits": (
            "Development-only U4 trained/cost-matched latent-bus feasibility pilot: frozen "
            "SmolLM2-135M contextual hidden states of sender fragments, per-family trained "
            "linear encoder to 4 x float16 (8 bytes/sender) latent messages, per-family tanh "
            "MLP receiver, 60 train / 20 held-out items per family, single seed [7]; latent "
            "payload cost-matched to the U4 scaffold budget (8 bytes/sender) and below measured "
            "text-fragment bytes, but no LLM text-receiver run, no hidden split, no multi-agent "
            "synergy claim, no confirmatory claim, and no CLAIMS.md or Baseline 2026 change."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--train-items-per-family", type=int, default=TRAIN_ITEMS_PER_FAMILY)
    parser.add_argument("--test-items-per-family", type=int, default=TEST_ITEMS_PER_FAMILY)
    parser.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        seeds=args.seeds,
        train_items_per_family=args.train_items_per_family,
        test_items_per_family=args.test_items_per_family,
        train_epochs=args.epochs,
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "overall": {
            mode: summary["overall"]
            for mode, summary in report["metrics"]["modes"].items()
        },
        "accounting": {
            mode: summary["accounting"]
            for mode, summary in report["metrics"]["modes"].items()
        },
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
