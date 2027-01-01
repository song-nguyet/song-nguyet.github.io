#!/usr/bin/env python3
"""U7 SAE-baseline component-localization pilot (development-only, v9).

Adds the missing SAE baseline to the U7 mechanistic probe series. Trains a top-k sparse
autoencoder (Adam, NumPy) on last-token residuals captured at a chosen boundary (default Qwen2.5-0.5B
layer 18, trained on clean+corrupt prompts from the 16 training facts), then — mirroring v6's
neuron scan — selects the top features by train-split clean−corrupt activation delta projected
onto the train-fit centroid probe direction, patches each selected feature's test-split
activation delta back into the corrupt last-token residual, and continues to the final readout.

Development-only; small synthetic-corpus SAE; no feature-level or circuit claim, no hidden split,
no confirmatory claim, and no CLAIMS.md or Baseline 2026 change.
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
    from . import mechanistic_patching_pilot as mpp
    from . import mechanistic_patching_pilot_v2 as mpp2
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import environment_snapshot
except ImportError:  # executed as a script
    import mechanistic_patching_pilot as mpp  # type: ignore
    import mechanistic_patching_pilot_v2 as mpp2  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot  # type: ignore

HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u7-mechanistic-sae-qwen-l18-v9"
DEFAULT_LAYERS: Tuple[int, ...] = (18,)
DEFAULT_SAE_DICT_MULTIPLIER = 1
DEFAULT_SAE_TOP_K = 16
DEFAULT_SAE_EPOCHS = 200
DEFAULT_SAE_LR = 1e-3
DEFAULT_SAE_TOP_FEATURES = 16
FULL_MODES: Tuple[str, ...] = ("full_patch", "probe_direction_patch", "no_patch")
DEFAULT_MODEL_MANIFEST = [
    {
        "id": "Qwen/Qwen2.5-0.5B",
        "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "hidden_dim": 896,
        "final_layer": 24,
        "runtime": "pure-numpy-bf16-streaming-batched",
        "note": (
            "layer-18 last-token residual capture; top-k SAE trained on clean+corrupt train "
            "prompts; SAE-feature activation-patch scan"
        ),
    }
]


def _validate_facts(
    train: Sequence[Tuple[str, str]], test: Sequence[Tuple[str, str]]
) -> Tuple[Tuple[Tuple[str, str], ...], Tuple[Tuple[str, str], ...]]:
    train_t = tuple((str(c), str(k)) for c, k in train)
    test_t = tuple((str(c), str(k)) for c, k in test)
    if len(train_t) < 2 or len(test_t) < 2:
        raise ValueError("train_facts and test_facts must each contain at least 2 facts")
    train_countries = {c for c, _ in train_t}
    test_countries = {c for c, _ in test_t}
    if len(train_countries) != len(train_t) or len(test_countries) != len(test_t):
        raise ValueError("countries within a split must be unique")
    if train_countries & test_countries:
        raise ValueError("train and test countries must be disjoint")
    capitals = [k for _, k in train_t + test_t]
    if len(set(capitals)) != len(capitals):
        raise ValueError("capital strings must be unique across the split")
    return train_t, test_t


def train_topk_sae(
    x: np.ndarray,
    *,
    dict_size: int,
    top_k: int,
    epochs: int,
    lr: float,
    seed: int,
) -> Dict[str, Any]:
    """Train a top-k sparse autoencoder with Adam on [n, d] features."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError("sae input must be a [n>=2, d] array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("sae input must be finite")
    n, d = arr.shape
    if isinstance(dict_size, bool) or not isinstance(dict_size, int) or dict_size < top_k:
        raise ValueError("dict_size must be an int >= top_k")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive int")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive int")
    if not isinstance(lr, (int, float)) or not np.isfinite(float(lr)) or float(lr) <= 0:
        raise ValueError("lr must be a positive finite number")
    rng = np.random.default_rng(int(seed))
    We = rng.normal(0.0, 1.0 / np.sqrt(d), (d, dict_size)).astype(np.float32)
    be = np.zeros(dict_size, dtype=np.float32)
    Wd = rng.normal(0.0, 1.0 / np.sqrt(dict_size), (dict_size, d)).astype(np.float32)
    bd = np.zeros(d, dtype=np.float32)
    params = [We, be, Wd, bd]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    rows = np.arange(n)[:, None]
    losses: List[float] = []
    for epoch in range(1, epochs + 1):
        pre = arr @ We + be
        if top_k >= dict_size:
            idx = np.argsort(-pre, axis=1, kind="stable")
        else:
            idx = np.argpartition(-pre, top_k, axis=1)[:, :top_k]
        acts = np.zeros_like(pre)
        acts[rows, idx] = np.maximum(pre[rows, idx], 0.0)
        recon = acts @ Wd + bd
        diff = recon - arr
        losses.append(float(np.mean(diff * diff)))
        drec = (2.0 / n) * diff
        dWd = acts.T @ drec
        dbd = drec.sum(axis=0)
        dacts = drec @ Wd.T
        dpre = np.zeros_like(pre)
        dpre[rows, idx] = dacts[rows, idx]
        dWe = arr.T @ dpre
        dbe = dpre.sum(axis=0)
        grads = [dWe, dbe, dWd, dbd]
        for i in range(4):
            m[i] = beta1 * m[i] + (1.0 - beta1) * grads[i]
            v[i] = beta2 * v[i] + (1.0 - beta2) * (grads[i] ** 2)
            m_hat = m[i] / (1.0 - beta1 ** epoch)
            v_hat = v[i] / (1.0 - beta2 ** epoch)
            params[i] -= float(lr) * m_hat / (np.sqrt(v_hat) + eps)
        We, be, Wd, bd = params
    We, be, Wd, bd = params

    def encode(features: np.ndarray) -> np.ndarray:
        feats = np.asarray(features, dtype=np.float32)
        pre = feats @ We + be
        if top_k >= dict_size:
            idx = np.argsort(-pre, axis=1, kind="stable")
        else:
            idx = np.argpartition(-pre, top_k, axis=1)[:, :top_k]
        acts = np.zeros_like(pre)
        r = np.arange(feats.shape[0])[:, None]
        acts[r, idx] = np.maximum(pre[r, idx], 0.0)
        return acts

    return {
        "encode": encode,
        "We": We,
        "be": be,
        "Wd": Wd,
        "bd": bd,
        "losses": losses,
        "reconstruction_mse_final": losses[-1] if losses else None,
        "reconstruction_mse_initial": losses[0] if losses else None,
        "active_features_mean": None,
        "dict_size": int(dict_size),
        "top_k": int(top_k),
        "epochs": int(epochs),
        "learning_rate": float(lr),
        "seed": int(seed),
    }


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = (7,),
    backend: Any = None,
    layers: Sequence[int] = DEFAULT_LAYERS,
    train_facts: Optional[Sequence[Tuple[str, str]]] = None,
    test_facts: Optional[Sequence[Tuple[str, str]]] = None,
    sae_dict_size: Optional[int] = None,
    sae_top_k: int = DEFAULT_SAE_TOP_K,
    sae_epochs: int = DEFAULT_SAE_EPOCHS,
    sae_lr: float = DEFAULT_SAE_LR,
    sae_top_features: int = DEFAULT_SAE_TOP_FEATURES,
    artifacts: Optional[Sequence[str]] = None,
    split_id: str = SPLIT_ID,
) -> Dict[str, Any]:
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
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
    train, test = _validate_facts(
        mpp2.TRAIN_FACTS if train_facts is None else train_facts,
        mpp2.TEST_FACTS if test_facts is None else test_facts,
    )
    if backend is None:
        backend = mpp.QwenPatchingBackend()
    for name in ("encode", "capture_states", "continue_margin"):
        if not callable(getattr(backend, name, None)):
            raise ValueError(f"backend must provide {name}")
    num_layers = getattr(backend, "num_layers", None)
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
        raise ValueError("backend must expose a positive int num_layers")
    final_layer = int(num_layers)
    if not layers:
        raise ValueError("layers must be non-empty")
    layer_list: List[int] = []
    for layer in layers:
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise ValueError("layers must be ints")
        if layer < 0 or layer >= final_layer:
            raise ValueError("layer must be in [0, num_layers)")
        layer_list.append(int(layer))
    if len(set(layer_list)) != len(layer_list):
        raise ValueError("layers must be unique")
    layer_list = sorted(layer_list)
    if isinstance(sae_top_k, bool) or not isinstance(sae_top_k, int) or sae_top_k < 1:
        raise ValueError("sae_top_k must be a positive int")
    if isinstance(sae_epochs, bool) or not isinstance(sae_epochs, int) or sae_epochs < 1:
        raise ValueError("sae_epochs must be a positive int")
    if (
        isinstance(sae_top_features, bool)
        or not isinstance(sae_top_features, int)
        or sae_top_features < 1
    ):
        raise ValueError("sae_top_features must be a positive int")
    if sae_dict_size is not None and (
        isinstance(sae_dict_size, bool)
        or not isinstance(sae_dict_size, int)
        or sae_dict_size < 1
    ):
        raise ValueError("sae_dict_size must be a positive int")

    t0 = time.perf_counter()
    yes_ids = list(backend.encode(" yes"))
    no_ids = list(backend.encode(" no"))
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise ValueError("target tokens ' yes' and ' no' must each tokenize to one token")
    yes_id, no_id = int(yes_ids[0]), int(no_ids[0])

    prompts: List[str] = []
    train_clean_idx: List[int] = []
    train_corrupt_idx: List[int] = []
    test_clean_idx: List[int] = []
    test_corrupt_idx: List[int] = []
    test_pair_ids: List[str] = []
    for i, (country, capital) in enumerate(train):
        wrong_capital = train[(i + 1) % len(train)][1]
        if wrong_capital == capital:
            raise ValueError("train corrupt capital equals clean capital")
        train_clean_idx.append(len(prompts))
        prompts.append(mpp.build_prompt(country, capital))
        train_corrupt_idx.append(len(prompts))
        prompts.append(mpp.build_prompt(country, wrong_capital))
    for i, (country, capital) in enumerate(test):
        wrong_capital = test[(i + 1) % len(test)][1]
        if wrong_capital == capital:
            raise ValueError("test corrupt capital equals clean capital")
        test_pair_ids.append(f"{country}->{capital}/vs-{wrong_capital}")
        test_clean_idx.append(len(prompts))
        prompts.append(mpp.build_prompt(country, capital))
        test_corrupt_idx.append(len(prompts))
        prompts.append(mpp.build_prompt(country, wrong_capital))
    sequences = [list(backend.encode(prompt)) for prompt in prompts]
    if any(not seq for seq in sequences):
        raise ValueError("prompt tokenized to zero tokens")
    lengths = {len(seq) for seq in sequences}
    if len(lengths) != 1:
        raise ValueError("all prompts must share one positive token length")
    prompt_len = lengths.pop()
    states = backend.capture_states(sequences, layer_list)
    n_pairs = len(test_pair_ids)
    dim = int(np.asarray(states[layer_list[0]][0]).shape[1])

    base_layer = layer_list[0]
    clean_states = np.asarray(states[base_layer], dtype=np.float32)[test_clean_idx]
    corrupt_states = np.asarray(states[base_layer], dtype=np.float32)[test_corrupt_idx]
    clean_ref = np.asarray(
        backend.continue_margin(base_layer, clean_states, yes_id, no_id),
        dtype=np.float64,
    )
    ref_corrupt = np.asarray(
        backend.continue_margin(base_layer, corrupt_states, yes_id, no_id),
        dtype=np.float64,
    )
    if clean_ref.shape != (n_pairs,) or not np.all(np.isfinite(clean_ref)):
        raise ValueError("backend continue_margin returned invalid clean reference")
    if ref_corrupt.shape != (n_pairs,) or not np.all(np.isfinite(ref_corrupt)):
        raise ValueError("backend continue_margin returned invalid corrupt reference")
    seed_int = int(seeds[0])

    rows: List[Dict[str, Any]] = []
    items: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    probe_by_layer: Dict[str, Dict[str, Any]] = {}
    sae_info: Dict[str, Any] = {}
    summary_by_layer: Dict[str, Dict[str, Any]] = {}

    for layer in layer_list:
        state = np.asarray(states[layer], dtype=np.float64)
        if state.ndim != 3 or state.shape[2] != dim:
            raise ValueError("boundary state has unexpected shape")
        clean_train_last = state[train_clean_idx][:, -1, :]
        corrupt_train_last = state[train_corrupt_idx][:, -1, :]
        direction, midpoint = mpp.fit_centroid_probe(
            clean_train_last, corrupt_train_last
        )
        clean_test_last = state[test_clean_idx][:, -1, :]
        corrupt_test_last = state[test_corrupt_idx][:, -1, :]
        probe_by_layer[str(layer)] = {
            "train_accuracy": mpp.probe_accuracy(
                clean_train_last, corrupt_train_last, direction, midpoint
            ),
            "test_accuracy": mpp.probe_accuracy(
                clean_test_last, corrupt_test_last, direction, midpoint
            ),
            "direction_norm": float(np.linalg.norm(direction)),
        }
        dict_size = (
            int(sae_dict_size)
            if sae_dict_size is not None
            else int(dim) * DEFAULT_SAE_DICT_MULTIPLIER
        )
        sae_train_states = np.concatenate(
            [
                np.asarray(states[layer], dtype=np.float32)[train_clean_idx],
                np.asarray(states[layer], dtype=np.float32)[train_corrupt_idx],
            ],
            axis=0,
        ).reshape(-1, dim)
        sae = train_topk_sae(
            sae_train_states,
            dict_size=dict_size,
            top_k=int(sae_top_k),
            epochs=int(sae_epochs),
            lr=float(sae_lr),
            seed=int(seeds[0]),
        )
        encode = sae["encode"]
        clean_train_acts = encode(clean_train_last)
        corrupt_train_acts = encode(corrupt_train_last)
        clean_test_acts = encode(clean_test_last)
        corrupt_test_acts = encode(corrupt_test_last)
        Wd = sae["Wd"]
        feature_dirs = Wd.T
        norms = np.linalg.norm(feature_dirs, axis=0)
        unit_dirs = feature_dirs / np.maximum(norms, 1e-12)[None, :]
        train_act_diff = clean_train_acts - corrupt_train_acts
        proj = unit_dirs.T @ np.asarray(direction, dtype=np.float64)
        selection_scores = (train_act_diff * proj[None, :]).mean(axis=0)
        order = np.argsort(-np.abs(selection_scores), kind="stable")
        top_n = min(int(sae_top_features), dict_size)
        selected = [int(f) for f in order[:top_n]]
        gaps = clean_ref - ref_corrupt
        valid_gap = np.abs(gaps) > 1e-9

        base_batch = np.asarray(state[test_corrupt_idx], dtype=np.float32).copy()

        def continue_from_last(last_hidden: np.ndarray) -> np.ndarray:
            seq = base_batch.copy()
            seq[:, -1, :] = np.asarray(last_hidden, dtype=np.float32)
            return np.asarray(
                backend.continue_margin(layer, seq, yes_id, no_id), dtype=np.float64
            )

        mode_margins: Dict[str, np.ndarray] = {
            "no_patch": np.asarray(ref_corrupt, dtype=np.float64),
        }
        # Full and probe-direction patches recomputed from the raw boundary states.
        dir_raw, mid_raw = mpp.fit_centroid_probe(
            clean_train_last, corrupt_train_last
        )
        clean_test_raw = clean_test_last
        full_seq = base_batch.copy()
        full_seq[:, -1, :] = clean_test_raw.astype(np.float32)
        mode_margins["full_patch"] = np.asarray(
            backend.continue_margin(layer, full_seq, yes_id, no_id),
            dtype=np.float64,
        )
        probe_seq = base_batch.copy()
        delta = clean_test_raw - corrupt_test_last
        projection = np.sum(delta * dir_raw[None, :], axis=1, keepdims=True)
        probe_seq[:, -1, :] = (
            corrupt_test_last + projection * dir_raw[None, :]
        ).astype(np.float32)
        mode_margins["probe_direction_patch"] = np.asarray(
            backend.continue_margin(layer, probe_seq, yes_id, no_id),
            dtype=np.float64,
        )
        random_dirs = mpp.random_unit_directions(
            n_pairs, dim, seed_int * 100003 + layer * 17
        )
        random_seq = base_batch.copy()
        projection_random = np.sum(delta * random_dirs, axis=1, keepdims=True)
        random_seq[:, -1, :] = (
            corrupt_test_last + projection_random * random_dirs
        ).astype(np.float32)
        mode_margins["random_direction_patch"] = np.asarray(
            backend.continue_margin(layer, random_seq, yes_id, no_id),
            dtype=np.float64,
        )
        for rank, feature_idx in enumerate(selected):
            delta_act = (
                clean_test_acts[:, feature_idx] - corrupt_test_acts[:, feature_idx]
            )
            delta_vec = delta_act[:, None] * Wd[feature_idx][None, :]
            mode_margins[f"sae_feature_{rank:02d}"] = continue_from_last(
                corrupt_test_last + delta_vec
            )

        for pair_idx, pair_id in enumerate(test_pair_ids):
            items[(layer, seed_int, pair_idx)] = {
                "layer": layer,
                "seed": seed_int,
                "pair_id": pair_id,
                "clean_margin": float(clean_ref[pair_idx]),
                "corrupt_margin": float(ref_corrupt[pair_idx]),
                "margins": {},
            }
        for mode, margins in mode_margins.items():
            if margins.shape != (n_pairs,) or not np.all(np.isfinite(margins)):
                raise ValueError("patched margins invalid")
            d = margins - ref_corrupt
            recovery = d[valid_gap] / gaps[valid_gap] if np.any(valid_gap) else np.array([])
            component_type = (
                "sae_feature" if mode.startswith("sae_feature") else
                ("layer" if mode in ("full_patch", "probe_direction_patch") else "none")
            )
            feature_idx = (
                selected[int(mode.split("_")[-1])]
                if mode.startswith("sae_feature")
                else None
            )
            rows.append({
                "layer": layer,
                "mode": mode,
                "component_type": component_type,
                "feature_index": feature_idx,
                "seed": seed_int,
                "n_pairs": n_pairs,
                "mean_margin": float(np.mean(margins)),
                "mean_delta_vs_corrupt": float(np.mean(d)),
                "positive_delta_pairs": int(np.sum(d > 0.0)),
                "mean_recovery_fraction": (
                    float(np.mean(recovery)) if recovery.size > 0 else None
                ),
                "selection_score": (
                    float(selection_scores[feature_idx])
                    if feature_idx is not None
                    else None
                ),
            })
            for pair_idx in range(n_pairs):
                items[(layer, seed_int, pair_idx)]["margins"][mode] = float(
                    margins[pair_idx]
                )
        sae_info[str(layer)] = {
            "dict_size": int(sae["dict_size"]),
            "top_k": int(sae["top_k"]),
            "epochs": int(sae["epochs"]),
            "learning_rate": float(sae["learning_rate"]),
            "reconstruction_mse_initial": sae["reconstruction_mse_initial"],
            "reconstruction_mse_train": sae["reconstruction_mse_final"],
            "sae_train_token_count": int(sae_train_states.shape[0]),
            "train_activation_l0_mean": float(
                np.mean(np.sum(clean_train_acts > 0, axis=1))
            ),
            "selected_features": selected,
            "selection_scores": [
                float(selection_scores[f]) for f in selected
            ],
            "selected_feature_train_act_delta": [
                float(train_act_diff[:, f].mean()) for f in selected
            ],
            "clean_train_last_norm_mean": float(
                np.mean(np.linalg.norm(clean_train_last, axis=1))
            ),
        }
        gap_mean = float(np.mean(gaps))

        def _delta(mode_name: str) -> float:
            for r in rows:
                if r["layer"] == layer and r["mode"] == mode_name:
                    return float(r["mean_delta_vs_corrupt"])
            return 0.0

        def _ratio(v: float) -> Optional[float]:
            return float(v / gap_mean) if abs(gap_mean) > 1e-9 else None

        best_sae_delta = max(
            (_delta(f"sae_feature_{r:02d}") for r in range(len(selected))),
            default=0.0,
        )
        best_sae_mode = max(
            (
                (rows_i["mean_delta_vs_corrupt"], rows_i["mode"])
                for rows_i in rows
                if rows_i["layer"] == layer and rows_i["mode"].startswith("sae_feature_")
            ),
            default=(0.0, None),
        )
        summary_by_layer[str(layer)] = {
            "full_delta": _delta("full_patch"),
            "probe_direction_delta": _delta("probe_direction_patch"),
            "no_patch_delta": _delta("no_patch"),
            "full_delta_over_gap": _ratio(_delta("full_patch")),
            "probe_direction_delta_over_gap": _ratio(_delta("probe_direction_patch")),
            "reference_mean_gap": gap_mean,
            "sae_best_feature_delta": best_sae_delta,
            "sae_best_feature_mode": best_sae_mode[1],
            "sae_best_feature_delta_over_gap": _ratio(best_sae_delta),
            "sae_positive_feature_count": int(
                sum(
                    1
                    for rows_i in rows
                    if rows_i["layer"] == layer
                    and rows_i["mode"].startswith("sae_feature_")
                    and rows_i["mean_delta_vs_corrupt"] > 0.0
                )
            ),
            "sae_selected_feature_count": len(selected),
            "probe_train_accuracy": probe_by_layer[str(layer)]["train_accuracy"],
            "probe_test_accuracy": probe_by_layer[str(layer)]["test_accuracy"],
            "sae_reconstruction_mse_train": sae["reconstruction_mse_final"],
        }

    metrics = {
        "row_count": len(rows),
        "rows": rows,
        "items": [items[key] for key in sorted(items)],
        "reference": {
            "clean_mean_margin": float(np.mean(clean_ref)),
            "corrupt_mean_margin": float(np.mean(ref_corrupt)),
            "mean_margin_gap": float(np.mean(clean_ref - ref_corrupt)),
        },
        "probe_by_layer": probe_by_layer,
        "sae_diagnostics": {
            "by_layer": sae_info,
            "selected_features": sae_info[str(layer_list[-1])]["selected_features"],
            "selection_scores": sae_info[str(layer_list[-1])]["selection_scores"],
            "reconstruction_mse_train": sae_info[str(layer_list[-1])][
                "reconstruction_mse_train"
            ],
            "dict_size": sae_info[str(layer_list[-1])]["dict_size"],
            "top_k": sae_info[str(layer_list[-1])]["top_k"],
            "epochs": sae_info[str(layer_list[-1])]["epochs"],
        },
        "sae_top_features": int(sae_top_features),
        "summary_by_layer": summary_by_layer,
        "component_layer_index": int(layer_list[0]),
        "layers": layer_list,
        "seeds": [int(s) for s in seeds],
        "n_train_pairs": len(train_clean_idx),
        "n_test_pairs": n_pairs,
        "prompt_token_length": prompt_len,
        "target_token_ids": {"yes": yes_id, "no": no_id},
        "final_layer": final_layer,
        "hidden_size": dim,
        "layer_boundary_definition": (
            "boundary L is the residual stream before transformer layer L "
            f"(component localization at layer indices {layer_list}; continuation through "
            "layers L+1..final-1; final boundary is the residual before final RMSNorm)"
        ),
        "environment": environment_snapshot(),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    manifest = copy.deepcopy(
        DEFAULT_MODEL_MANIFEST if model_manifest is None else model_manifest
    )
    split_payload = {
        "split_id": split_id,
        "prompt_template": mpp.PROMPT_TEMPLATE,
        "train_facts": [{"country": c, "capital": k} for c, k in train],
        "test_facts": [{"country": c, "capital": k} for c, k in test],
        "target_yes": " yes",
        "target_no": " no",
        "layers": layer_list,
        "sae": {
            "dict_size": sae_dict_size,
            "top_k": int(sae_top_k),
            "epochs": int(sae_epochs),
            "learning_rate": float(sae_lr),
            "top_features": int(sae_top_features),
            "training_data": "last-token residuals of clean+corrupt train prompts",
        },
    }
    return mpp.build_result_envelope(
        metrics,
        source_commit=source_commit,
        model_manifest=manifest,
        seeds=seeds,
        artifacts=list(artifacts)
        if artifacts is not None
        else [
            "bench/mechanistic_sae_pilot.py",
            "bench/results/wave5_u7_mechanistic_sae_qwen_l18_v9.json",
            "bench/MECHANISTIC_PROBE_PILOT_V9.md",
        ],
        split_payload=split_payload,
        uncertainties={
            "method": (
                "top-k SAE (Adam, 200 epochs) trained on clean+corrupt last-token residuals at "
                "Qwen2.5-0.5B layer 18; SAE features selected by train-split clean-corrupt "
                "activation delta projected onto the centroid probe direction; test-split "
                "activation-delta patching into the corrupt last-token residual with final "
                "readout continuation"
            ),
            "note": (
                "small synthetic prompt corpus (32 train prompts) for the SAE; per-feature "
                "directional patch only; single seed; no feature-naming or circuit claim"
            ),
        },
        deviations=[],
        limits=(
            "Development-only U7 SAE-baseline pilot on Qwen2.5-0.5B layer 18: 16 train / 12 "
            "held-out country-capital facts, 12-token prompts, top-k SAE trained on 32 "
            "last-token residuals, top-16 selected features patched individually at the "
            "corrupt last-token residual; single seed, no confidence interval, no feature "
            "interpretation, no multi-layer/SAE sweep, no mechanistic/circuit claim, no hidden "
            "split, no confirmatory claim, and no CLAIMS.md or Baseline 2026 change."
        ),
    )



def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--sae-dict-size", type=int, default=None)
    parser.add_argument("--sae-top-k", type=int, default=DEFAULT_SAE_TOP_K)
    parser.add_argument("--sae-epochs", type=int, default=DEFAULT_SAE_EPOCHS)
    parser.add_argument("--sae-top-features", type=int, default=DEFAULT_SAE_TOP_FEATURES)
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        seeds=args.seeds,
        sae_dict_size=args.sae_dict_size,
        sae_top_k=args.sae_top_k,
        sae_epochs=args.sae_epochs,
        sae_top_features=args.sae_top_features,
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "reference": report["metrics"]["reference"],
        "summary_by_layer": report["metrics"]["summary_by_layer"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
