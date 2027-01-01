#!/usr/bin/env python3
"""Bench-Agent real SmolLM2 feature slot encoder-decoder pilot on the 16 B contract.

Trains a small linear slot encoder + receiver MLP on frozen cached SmolLM2-135M
mean-pooled fragment hidden states for deterministic synthetic fragment-sum tasks.
Development-only; not Bench-Agent v2 JSON-task or latent-bus superiority evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

try:
    from . import agent_harness as ah
    from . import agent_transport as at
    from .big_bets.validate_result import validate_result
except ImportError:  # script mode
    import agent_harness as ah
    import agent_transport as at
    from big_bets.validate_result import validate_result

SPLIT_ID_PREFIX = "bench-agent-fragment-sum-slot-v1-seed"
TRAIN_SEED = 20261230
TEST_SEED = 20270101
TRAIN_ITEMS = 60
TEST_ITEMS = 40
VALUES = (1, 2, 3, 4, 5)
SUM_MIN = 3
SUM_MAX = 15
N_CLASSES = SUM_MAX - SUM_MIN + 1
LATENT_DIM = 4
RECEIVER_HIDDEN = 32
DEFAULT_EPOCHS = 600
DEFAULT_LR = 0.01
MODES = ("latent_bus_k3", "latent_k1", "repeated_k1", "slot_shuffle", "random_slots", "no_sender")
DEVIATIONS = [
    "synthetic_fragment_sum_contract_only",
    "one_cached_sender_model_smollm2",
    "no_llm_text_receiver_baseline",
    "small_trained_receiver_mlp",
]
SMOL_MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
SMOL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
QWEN_MODEL_ID = "Qwen/Qwen2.5-0.5B"
QWEN_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
QWEN_DEVIATION = "one_cached_sender_model_qwen25_05b"
DEFAULT_OUT = BENCH_DIR / "results" / "bench_agent_slot_encoder_pilot_v1.json"
DEFAULT_QWEN_OUT = BENCH_DIR / "results" / "bench_agent_slot_encoder_qwen_pilot_v1.json"
_FRAGMENT_RE = re.compile(r"fragment (\d+) contributes value=(\d+)")


def split_hash(split: Mapping[str, Any]) -> str:
    raw = json.dumps(split, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def generate_fragment_sum_split(seed: int, items_per_family: int = 60) -> Dict[str, Any]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    if isinstance(items_per_family, bool) or not isinstance(items_per_family, int) or items_per_family < 1:
        raise ValueError("items_per_family must be a positive int")
    rng = random.Random(seed)
    items = []
    for i in range(items_per_family):
        values = [rng.choice(VALUES) for _ in range(3)]
        fragments = [
            {"id": f"frag-{seed}-{i:04d}-{j}", "text": f"fragment {j} contributes value={value}"}
            for j, value in enumerate(values)
        ]
        items.append({
            "id": f"fragment-sum-{seed}-{i:04d}",
            "fragments": fragments,
            "query": "sum all fragment values; return JSON {\"value\": total}",
            "answer": sum(values),
        })
    return {
        "schema": "bench-agent.synthetic-transport-split.v1",
        "split_id": f"{SPLIT_ID_PREFIX}{seed}",
        "version": "0.1-dev",
        "status": "development_only_not_frozen",
        "seed": int(seed),
        "items": items,
    }


class SmolHiddenEmbedder:
    """Lazy cached SmolLM2-135M final-layer mean-pooled fragment hidden-state embedder."""

    hidden_size = 576
    model_id = SMOL_MODEL_ID
    revision = SMOL_REVISION
    runtime = "pure-numpy-fp32-contextual-hidden-states"

    def __init__(self, model_dir: Optional[Path | str] = None) -> None:
        try:
            from .privacy_contextual_pilot import SmolContextualHiddenEmbedder
        except ImportError:
            from privacy_contextual_pilot import SmolContextualHiddenEmbedder
        self._impl = SmolContextualHiddenEmbedder(model_dir=model_dir)
        self.hidden_size = int(self._impl.hidden_size)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        return self._impl.encode_texts(list(texts))


class QwenHiddenEmbedder:
    """Lazy cached Qwen2.5-0.5B final-layer mean-pooled fragment hidden-state embedder."""

    hidden_size = 896
    model_id = QWEN_MODEL_ID
    revision = QWEN_REVISION
    runtime = "pure-numpy-bf16-streaming-contextual-hidden-states"

    def __init__(self, backend: Any = None, model_dir: Optional[Path | str] = None) -> None:
        if backend is None:
            try:
                from .mechanistic_patching_pilot import QwenPatchingBackend
            except ImportError:
                from mechanistic_patching_pilot import QwenPatchingBackend
            backend = QwenPatchingBackend(model_dir=model_dir)
        self._backend = backend
        self.hidden_size = int(backend.hidden_size)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        text_list = [str(text) for text in texts]
        if not text_list:
            return np.zeros((0, self.hidden_size), dtype=np.float64)
        token_lists = [list(self._backend.encode(text)) for text in text_list]
        if any(not seq for seq in token_lists):
            raise ValueError("Qwen tokenizer returned an empty token sequence")
        rows: List[Optional[np.ndarray]] = [None] * len(token_lists)
        groups: Dict[int, List[Tuple[int, List[int]]]] = {}
        for idx, seq in enumerate(token_lists):
            groups.setdefault(len(seq), []).append((idx, seq))
        layer = int(self._backend.num_layers)
        for length, items in sorted(groups.items()):
            sequences = [seq for _, seq in items]
            states = self._backend.capture_states(sequences, [layer])
            if layer not in states:
                raise ValueError(f"Qwen backend did not capture final layer {layer}")
            arr = np.asarray(states[layer], dtype=np.float64)
            if (
                arr.ndim != 3
                or arr.shape[0] != len(sequences)
                or arr.shape[1] != length
                or arr.shape[2] != self.hidden_size
            ):
                raise ValueError("Qwen hidden states have unexpected shape")
            pooled = arr.mean(axis=1)
            if not np.all(np.isfinite(pooled)):
                raise ValueError("Qwen hidden states contain non-finite values")
            for (idx, _seq), row in zip(items, pooled):
                rows[idx] = row
        return np.asarray(rows, dtype=np.float64)


def deviations_for_embedder(embedder: Any) -> List[str]:
    deviations = list(DEVIATIONS)
    if "qwen" in str(getattr(embedder, "model_id", "")).lower():
        deviations = [
            QWEN_DEVIATION if item == "one_cached_sender_model_smollm2" else item
            for item in deviations
        ]
    return deviations


def _extract_feature_map(
    embedder: Any, splits: Sequence[Mapping[str, Any]]
) -> Tuple[Dict[str, np.ndarray], int]:
    if not callable(getattr(embedder, "encode_texts", None)):
        raise ValueError("embedder must provide encode_texts")
    texts: List[str] = []
    seen = set()
    for split in splits:
        for item in split["items"]:
            for fragment in item["fragments"]:
                text = str(fragment["text"])
                if text not in seen:
                    seen.add(text)
                    texts.append(text)
    raw = np.asarray(embedder.encode_texts(texts), dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] != len(texts) or raw.shape[1] < 1:
        raise ValueError("embedder must return [n_texts, dim] features")
    if not np.all(np.isfinite(raw)):
        raise ValueError("embedder features must be finite")
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("embedder returned zero-norm feature")
    raw = raw / norms
    dim = int(raw.shape[1])
    if getattr(embedder, "hidden_size", None) is not None and int(embedder.hidden_size) != dim:
        raise ValueError("embedder hidden_size disagrees with returned features")
    return {text: raw[i] for i, text in enumerate(texts)}, dim


def _slot_inputs(item: Mapping[str, Any], features: Mapping[str, np.ndarray], dim: int) -> Tuple[np.ndarray, np.ndarray]:
    slots = np.zeros((3, dim + 3), dtype=np.float64)
    masks = np.zeros(3, dtype=np.float64)
    for s, fragment in enumerate(item["fragments"][:3]):
        slots[s, :dim] = features[str(fragment["text"])]
        slots[s, dim + s] = 1.0
        masks[s] = 1.0
    return slots, masks


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _init_params(rng: np.random.Generator, feature_dim: int) -> Dict[str, np.ndarray]:
    in_enc = feature_dim + 3
    in_dec = 3 * LATENT_DIM
    return {
        "W_e": rng.normal(0.0, 0.5 / math.sqrt(in_enc), (in_enc, LATENT_DIM)),
        "b_e": np.zeros(LATENT_DIM, dtype=np.float64),
        "W1": rng.normal(0.0, 1.0 / math.sqrt(in_dec), (in_dec, RECEIVER_HIDDEN)),
        "b1": np.zeros(RECEIVER_HIDDEN, dtype=np.float64),
        "W2": rng.normal(0.0, 1.0 / math.sqrt(RECEIVER_HIDDEN), (RECEIVER_HIDDEN, N_CLASSES)),
        "b2": np.zeros(N_CLASSES, dtype=np.float64),
    }


def train_slot_bus(
    train_items: Sequence[Mapping[str, Any]],
    features: Mapping[str, np.ndarray],
    *,
    feature_dim: int,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    seed: int = 7,
) -> Tuple[Dict[str, np.ndarray], List[float]]:
    if not train_items:
        raise ValueError("train_items must be non-empty")
    if epochs < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("epochs must be >=1 and lr must be positive finite")
    n = len(train_items)
    X = np.zeros((n, 3, feature_dim + 3), dtype=np.float64)
    masks = np.zeros((n, 3), dtype=np.float64)
    targets = np.zeros(n, dtype=np.int64)
    for i, item in enumerate(train_items):
        X[i], masks[i] = _slot_inputs(item, features, feature_dim)
        targets[i] = int(item["answer"]) - SUM_MIN
    rng = np.random.default_rng(int(seed))
    params = _init_params(rng, feature_dim)
    names = ("W_e", "b_e", "W1", "b1", "W2", "b2")
    m = {k: np.zeros_like(params[k]) for k in names}
    v = {k: np.zeros_like(params[k]) for k in names}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    losses: List[float] = []
    for epoch in range(1, epochs + 1):
        z = (X @ params["W_e"] + params["b_e"]) * masks[:, :, None]
        z_flat = z.reshape(n, 3 * LATENT_DIM)
        hidden = np.tanh(z_flat @ params["W1"] + params["b1"])
        logits = hidden @ params["W2"] + params["b2"]
        probs = _softmax(logits)
        idx = np.arange(n)
        loss = float(-np.mean(np.log(np.clip(probs[idx, targets], 1e-12, None))))
        dlogits = probs.copy()
        dlogits[idx, targets] -= 1.0
        dlogits /= n
        dW2 = hidden.T @ dlogits
        db2 = np.sum(dlogits, axis=0)
        dhidden = (dlogits @ params["W2"].T) * (1.0 - hidden * hidden)
        dW1 = z_flat.T @ dhidden
        db1 = np.sum(dhidden, axis=0)
        dz = (dhidden @ params["W1"].T).reshape(n, 3, LATENT_DIM) * masks[:, :, None]
        dW_e = np.einsum("nse,nsd->ed", X, dz)
        db_e = np.sum(dz, axis=(0, 1))
        grads = {"W_e": dW_e, "b_e": db_e, "W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
        for name in names:
            m[name] = beta1 * m[name] + (1.0 - beta1) * grads[name]
            v[name] = beta2 * v[name] + (1.0 - beta2) * (grads[name] ** 2)
            m_hat = m[name] / (1.0 - beta1 ** epoch)
            v_hat = v[name] / (1.0 - beta2 ** epoch)
            params[name] = params[name] - lr * m_hat / (np.sqrt(v_hat) + eps)
        losses.append(loss)
    return params, losses


def _usage(mode: str) -> Dict[str, int]:
    if mode == "latent_k1":
        return at.latent_usage("latent_k1")
    if mode == "no_sender":
        return at.latent_usage("no_sender")
    return at.latent_usage("latent_bus_k3")


def _mode_slots(
    raw_slots: Sequence[np.ndarray], mode: str, seed: int, *, item_id: str = ""
) -> List[List[float]]:
    z = [np.asarray(row, dtype=np.float64).tolist() for row in raw_slots]
    if mode == "latent_bus_k3":
        return z[:3]
    if mode == "latent_k1":
        return [z[0]]
    if mode == "repeated_k1":
        return at.repeated_k1_slots([z[0]], 3)
    if mode == "slot_shuffle":
        base = z[:3]
        if all(row == base[0] for row in base):
            return base
        digest = hashlib.sha256(f"{int(seed)}|{item_id}".encode("utf-8")).digest()
        derived = int.from_bytes(digest[:8], "little") % (2**31 - 1)
        for attempt in range(100):
            candidate = at.shuffle_slots(base, seed=derived + attempt)
            if candidate != base:
                return candidate
        return at.shuffle_slots(base, seed=derived + 101)
    if mode == "random_slots":
        return at.random_slots(3, seed=seed)
    if mode == "no_sender":
        return []
    raise ValueError(f"unknown mode {mode!r}")


def _predict_sum(
    params: Mapping[str, np.ndarray],
    item: Mapping[str, Any],
    features: Mapping[str, np.ndarray],
    feature_dim: int,
    mode: str,
    seed: int,
) -> int:
    X, masks = _slot_inputs(item, features, feature_dim)
    z = (X @ params["W_e"] + params["b_e"]) * masks[:, None]
    raw_slots = [z[s] for s in range(3)]
    wire_slots = _mode_slots(raw_slots, mode, seed, item_id=str(item["id"]))
    wire_bytes = at.encode_slots(wire_slots) if wire_slots else b""
    decoded: List[List[float]] = []
    for offset in range(0, len(wire_bytes), at.SLOT_BYTES):
        decoded.append(at.decode_slot(wire_bytes[offset:offset + at.SLOT_BYTES]))
    while len(decoded) < 3:
        decoded.append([0.0] * LATENT_DIM)
    z_flat = np.asarray(decoded[:3], dtype=np.float64).reshape(1, 3 * LATENT_DIM)
    hidden = np.tanh(z_flat @ params["W1"] + params["b1"])
    logits = hidden @ params["W2"] + params["b2"]
    return int(np.argmax(logits[0])) + SUM_MIN


def run_pilot(
    *,
    source_commit: str,
    embedder: Any = None,
    train_seed: int = TRAIN_SEED,
    test_seed: int = TEST_SEED,
    train_items: int = TRAIN_ITEMS,
    test_items: int = TEST_ITEMS,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    seeds: Sequence[int] = (7,),
    artifacts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if not isinstance(source_commit, str) or not re.fullmatch(r"[0-9a-f]{7,40}", source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must contain ints")
    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")
    for name, value in (("train_seed", train_seed), ("test_seed", test_seed)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an int")
    if train_seed == test_seed:
        raise ValueError("train_seed and test_seed must be disjoint")
    for name, value in (("train_items", train_items), ("test_items", test_items), ("epochs", epochs)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive int")
    if embedder is None:
        embedder = SmolHiddenEmbedder()
    train_split = generate_fragment_sum_split(seed=train_seed, items_per_family=train_items)
    test_split = generate_fragment_sum_split(seed=test_seed, items_per_family=test_items)
    features, feature_dim = _extract_feature_map(embedder, (train_split, test_split))
    train_list = list(train_split["items"])
    trained: Dict[int, Dict[str, np.ndarray]] = {}
    training_info: Dict[str, Any] = {}
    for seed in seed_list:
        params, losses = train_slot_bus(
            train_list,
            features,
            feature_dim=feature_dim,
            epochs=epochs,
            lr=lr,
            seed=seed,
        )
        trained[seed] = params
        training_info[str(seed)] = {
            "final_loss": float(losses[-1]),
            "initial_loss": float(losses[0]),
            "epochs": int(epochs),
            "parameter_count": int(sum(int(np.asarray(v).size) for v in params.values())),
        }
    rows = []
    aggregate: Dict[str, Dict[str, Any]] = {}
    mode_summaries: Dict[str, Any] = {}
    for mode in MODES:
        usage = _usage(mode)
        totals = 0
        total_n = 0
        maes: List[float] = []
        corrs: List[float] = []
        seed_accuracies: List[float] = []
        for seed in seed_list:
            successes = 0
            preds: List[float] = []
            truths: List[float] = []
            for item in test_split["items"]:
                pred = _predict_sum(trained[seed], item, features, feature_dim, mode, seed)
                truth = int(item["answer"])
                preds.append(float(pred))
                truths.append(float(truth))
                if pred == truth:
                    successes += 1
            n = len(test_split["items"])
            p_arr = np.asarray(preds, dtype=np.float64)
            t_arr = np.asarray(truths, dtype=np.float64)
            mae = float(np.mean(np.abs(p_arr - t_arr))) if n else None
            corr = (
                float(np.corrcoef(p_arr, t_arr)[0, 1])
                if n and np.std(p_arr) > 1e-12 and np.std(t_arr) > 1e-12
                else 0.0
            )
            rows.append({
                "mode": mode,
                "seed": seed,
                "n_items": n,
                "successes": successes,
                "success_rate": successes / n,
                "mae": mae,
                "correlation": corr,
                "mean_usage": {k: float(v) for k, v in usage.items()},
            })
            totals += successes
            total_n += n
            maes.append(mae if mae is not None else 0.0)
            corrs.append(corr)
            seed_accuracies.append(successes / n)
        agg = aggregate.setdefault(mode, {"successes": totals, "n": total_n, "budget_failures": 0})
        agg["success_rate"] = totals / total_n if total_n else 0.0
        agg["ci95"] = ah.wilson_ci95(totals, total_n) if total_n else [0.0, 0.0]
        mode_summaries[mode] = {
            "n_items": total_n,
            "successes": totals,
            "exact_accuracy": agg["success_rate"],
            "ci95": agg["ci95"],
            "mae": float(np.mean(maes)) if maes else None,
            "correlation": float(np.mean(corrs)) if corrs else None,
            "accounting": {
                "latent_bytes_per_slot": at.SLOT_BYTES,
                "slots_per_item": int(usage["slots"]),
                "latent_payload_bytes_per_item": int(usage["payload_bytes"]),
                "sender_calls_per_item": int(usage["sender_calls"]),
                "receiver_calls_per_item": int(usage["receiver_calls"]),
            },
        }
    manifest = {
        "id": str(getattr(embedder, "model_id", "injected-embedder")),
        "revision": str(getattr(embedder, "revision", "test-only")),
        "hidden_size": int(feature_dim),
        "runtime": str(getattr(embedder, "runtime", "injected-embedder")),
        "note": "frozen mean-pooled fragment hidden features; trained numpy linear encoder + receiver MLP",
    }
    report = {
        "schema_version": ah.RESULT_ENVELOPE_SCHEMA,
        "study_id": "DRAFT-BENCH-AGENT",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {
            "split_id": test_split["split_id"],
            "split_sha256": split_hash(test_split),
        },
        "model_manifest": [manifest],
        "seeds": seed_list,
        "metrics": {
            "row_count": len(rows),
            "rows": rows,
            "aggregate": aggregate,
            "modes": mode_summaries,
            "slot_contract": {
                "slot_values": at.FOCUS_VALUES,
                "slot_bytes": at.SLOT_BYTES,
                "latent_dim": LATENT_DIM,
                "dtype": "float32",
                "modes": list(MODES),
            },
            "training": {
                "train_split_id": train_split["split_id"],
                "train_split_sha256": split_hash(train_split),
                "test_split_id": test_split["split_id"],
                "test_split_sha256": split_hash(test_split),
                "train_seed": int(train_seed),
                "test_seed": int(test_seed),
                "train_items": int(train_items),
                "test_items": int(test_items),
                "epochs": int(epochs),
                "learning_rate": float(lr),
                "seeds": training_info,
            },
        },
        "uncertainties": {
            "method": "Wilson 95% CI on held-out exact accuracy per mode; MAE and Pearson correlation for regression diagnostics",
            "note": "single small training seed(s) on a synthetic fragment-sum contract; no confirmatory inference",
        },
        "deviations": deviations_for_embedder(embedder),
        "artifacts": list(artifacts) if artifacts is not None else [
            "bench/agent_slot_encoder_pilot.py",
            "bench/agent_transport.py",
            "bench/results/bench_agent_slot_encoder_qwen_pilot_v1.json"
            if "qwen" in str(getattr(embedder, "model_id", "")).lower()
            else "bench/results/bench_agent_slot_encoder_pilot_v1.json",
        ],
        "limits": (
            "Development-only synthetic fragment-sum contract pilot: not Bench-Agent v2 JSON tasks, "
            "not a latent-bus superiority claim, no LLM text receiver baseline, no hidden split, "
            "and no confirmatory claim."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }
    errors = validate_result(report)
    if errors:
        raise ValueError(f"invalid slot encoder report: {errors}")
    return report


def build_report(*, source_commit: str, **kwargs: Any) -> Dict[str, Any]:
    return run_pilot(source_commit=source_commit, **kwargs)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--sender-model", choices=("smol", "qwen"), default="smol")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--train-items", type=int, default=TRAIN_ITEMS)
    parser.add_argument("--test-items", type=int, default=TEST_ITEMS)
    parser.add_argument("--seeds", default="7")
    args = parser.parse_args(argv)
    seeds = tuple(int(part) for part in args.seeds.split(",") if part.strip())
    out = args.out if args.out is not None else (
        DEFAULT_QWEN_OUT if args.sender_model == "qwen" else DEFAULT_OUT
    )
    if args.sender_model == "qwen" and out.resolve() == DEFAULT_OUT.resolve():
        print("refusing to overwrite the protected Smol report with Qwen output", file=sys.stderr)
        return 2
    embedder = QwenHiddenEmbedder() if args.sender_model == "qwen" else None
    report = run_pilot(
        source_commit=args.source_commit,
        embedder=embedder,
        epochs=args.epochs,
        train_items=args.train_items,
        test_items=args.test_items,
        seeds=seeds,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(out)
    print(json.dumps({"out": str(out), "aggregate": report["metrics"]["aggregate"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
