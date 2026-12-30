#!/usr/bin/env python3
"""U7 earlier-layer (layer 18) attention-head/MLP component localization pilot on Qwen2.5-0.5B.

Extends the v3 last-layer component pilot to a non-final positive layer (layer index 18 by
default). At the last prompt token, replaces each of the 14 attention-head output slices, the MLP
output, all attention-head outputs, the full residual, or the train-fit centroid probe direction
at boundary 18, then continues the patched sequence through layers 19–23 and reads out the final
`logit(" yes") - logit(" no")` margin.

Development-only diagnostic: no SAE baseline, no causal-circuit claim, no hidden split, no
confirmatory claim, and no CLAIMS.md or Baseline 2026 change.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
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
    from . import mechanistic_component_pilot_v3 as mcp3
    from . import mechanistic_patching_pilot as mpp
    from . import qwen25_streaming as qs
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import environment_snapshot
except ImportError:  # executed as a script
    import mechanistic_component_pilot_v3 as mcp3  # type: ignore
    import mechanistic_patching_pilot as mpp  # type: ignore
    import qwen25_streaming as qs  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u7-mechanistic-component-layer18-dev-v4"
DEFAULT_COMPONENT_LAYER = 18
DEFAULT_MODEL_MANIFEST = [
    {
        "id": "Qwen/Qwen2.5-0.5B",
        "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "hidden_dim": 896,
        "layers": 24,
        "runtime": "pure-numpy-bf16-streaming-batched",
    }
]


def _validate_backend(backend: Any) -> None:
    for name in (
        "encode",
        "capture_states",
        "logit_lens_margin",
        "load_layer_weights",
    ):
        if not callable(getattr(backend, name, None)):
            raise ValueError(
                "backend must provide encode, capture_states, logit_lens_margin, "
                "and load_layer_weights"
            )
    for attr in (
        "hidden_size",
        "num_heads",
        "num_kv_heads",
        "head_dim",
        "eps",
        "num_layers",
    ):
        if not hasattr(backend, attr):
            raise ValueError(f"backend missing attribute {attr}")


def _mlp_activations(
    post_attn: np.ndarray, lw: Mapping[str, np.ndarray], eps: float
) -> np.ndarray:
    arr = np.asarray(post_attn, dtype=np.float32)
    mn = qs.rmsnorm(arr, lw["post_norm"], eps)
    gate = mn @ lw["gate"].T
    silu = gate / (np.float32(1.0) + np.exp(-np.clip(gate, -20.0, 20.0)))
    up = mn @ lw["up"].T
    return silu * up


def analyze_layer_components(
    states: Mapping[int, np.ndarray],
    *,
    clean_indices: Sequence[int],
    corrupt_indices: Sequence[int],
    pair_ids: Sequence[str],
    backend: Any,
    layer_index: int,
    yes_id: int,
    no_id: int,
    probe_direction: np.ndarray,
    mlp_group_count: Optional[int] = None,
    selection_clean_indices: Optional[Sequence[int]] = None,
    selection_corrupt_indices: Optional[Sequence[int]] = None,
    neuron_scan_top_k: Optional[int] = None,
) -> Dict[str, Any]:
    num_layers = int(backend.num_layers)
    if layer_index < 0 or layer_index >= num_layers:
        raise ValueError("layer_index out of range")
    for boundary in (layer_index, layer_index + 1, num_layers):
        if boundary not in states:
            raise ValueError(f"states missing boundary layer {boundary}")
    clean_idx = [int(i) for i in clean_indices]
    corrupt_idx = [int(i) for i in corrupt_indices]
    if len(clean_idx) != len(corrupt_idx) or len(clean_idx) != len(pair_ids):
        raise ValueError("clean/corrupt/pair_id lengths must match")
    if not clean_idx:
        raise ValueError("at least one test pair is required")

    hidden = int(backend.hidden_size)
    num_heads = int(backend.num_heads)
    num_kv_heads = int(backend.num_kv_heads)
    head_dim = int(backend.head_dim)
    eps = float(backend.eps)
    if num_heads * head_dim != hidden:
        raise ValueError("num_heads * head_dim must equal hidden_size")
    cos = np.asarray(backend.cos, dtype=np.float32)
    sin = np.asarray(backend.sin, dtype=np.float32)
    lw_target = backend.load_layer_weights(layer_index)

    h_before = np.asarray(states[layer_index], dtype=np.float32)
    h_after_ref = np.asarray(states[layer_index + 1], dtype=np.float32)
    final_ref = np.asarray(states[num_layers], dtype=np.float32)
    if h_before.ndim != 3 or h_before.shape[2] != hidden:
        raise ValueError("boundary state has unexpected shape")
    if corr := (h_before.shape[1] < 1):
        raise ValueError("empty sequence")

    comp = mcp3.attention_components(
        h_before,
        lw_target,
        cos,
        sin,
        num_heads,
        num_kv_heads,
        head_dim,
        eps,
    )
    mismatch = float(np.max(np.abs(comp["post_layer"] - h_after_ref)))

    pairs = len(clean_idx)

    def readout(hidden_batch: np.ndarray) -> np.ndarray:
        arr = np.asarray(hidden_batch, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != hidden:
            raise ValueError("readout hidden batch has unexpected shape")
        n_rows = arr.shape[0]
        margins = np.asarray(
            backend.logit_lens_margin(arr, yes_id, no_id), dtype=np.float64
        )
        if margins.shape != (n_rows,):
            raise ValueError("logit_lens_margin must return one margin per input")
        if not np.all(np.isfinite(margins)):
            raise ValueError("non-finite margin")
        return margins

    clean_margins = readout(final_ref[clean_idx])
    corrupt_margins = readout(final_ref[corrupt_idx])

    corrupt_input = h_before[corrupt_idx]
    clean_last_hidden = h_before[clean_idx, -1, :]

    full_input = corrupt_input.copy()
    full_input[:, -1, :] = clean_last_hidden
    comp_full = mcp3.attention_components(
        full_input, lw_target, cos, sin, num_heads, num_kv_heads, head_dim, eps
    )
    full_last = comp_full["post_layer"][:, -1, :]

    probe_input = mpp.patch_last_token(
        corrupt_input,
        clean_last_hidden,
        "probe_direction_patch",
        directions=np.asarray(probe_direction, dtype=np.float64),
    )
    comp_probe = mcp3.attention_components(
        probe_input, lw_target, cos, sin, num_heads, num_kv_heads, head_dim, eps
    )
    probe_last = comp_probe["post_layer"][:, -1, :]

    clean_attn_last = comp["attn_flat"][clean_idx, -1, :].reshape(
        pairs, num_heads, head_dim
    )
    corrupt_attn_last = comp["attn_flat"][corrupt_idx, -1, :].reshape(
        pairs, num_heads, head_dim
    )
    attn_diff = clean_attn_last - corrupt_attn_last
    o_t = np.asarray(lw_target["o"], dtype=np.float32).T.reshape(
        num_heads, head_dim, hidden
    )
    delta_heads = np.einsum("phd,hdg->phg", attn_diff, o_t)

    corrupt_post_attn_last = comp["post_attn"][corrupt_idx, -1, :]
    clean_mlp_last = comp["mlp_out"][clean_idx, -1, :]

    post_attn_heads = corrupt_post_attn_last[:, None, :] + delta_heads
    flat_heads = post_attn_heads.reshape(pairs * num_heads, hidden)
    mlp_heads = mcp3.apply_last_layer_mlp(flat_heads, lw_target, eps)
    head_last = (flat_heads + mlp_heads).reshape(pairs, num_heads, hidden)

    post_attn_all = corrupt_post_attn_last + delta_heads.sum(axis=1)
    all_last = post_attn_all + mcp3.apply_last_layer_mlp(
        post_attn_all, lw_target, eps
    )
    mlp_last = corrupt_post_attn_last + clean_mlp_last

    if mlp_group_count is not None:
        if (
            isinstance(mlp_group_count, bool)
            or not isinstance(mlp_group_count, int)
            or mlp_group_count < 1
        ):
            raise ValueError("mlp_group_count must be a positive int when provided")
        inter_dim = int(lw_target["gate"].shape[0])
        if mlp_group_count > inter_dim:
            raise ValueError("mlp_group_count must not exceed MLP intermediate dim")
    if neuron_scan_top_k is not None:
        if (
            isinstance(neuron_scan_top_k, bool)
            or not isinstance(neuron_scan_top_k, int)
            or neuron_scan_top_k < 1
        ):
            raise ValueError("neuron_scan_top_k must be a positive int when provided")
        inter_dim = int(lw_target["gate"].shape[0])
        if neuron_scan_top_k > inter_dim:
            raise ValueError("neuron_scan_top_k must not exceed MLP intermediate dim")
    variants: List[Dict[str, Any]] = [
        {"mode": "full_patch", "component_type": "layer", "head_index": None, "group_index": None, "last": full_last},
        {"mode": "probe_direction_patch", "component_type": "layer", "head_index": None, "group_index": None, "last": probe_last},
        {"mode": "attn_all_heads", "component_type": "all_heads", "head_index": None, "group_index": None, "last": all_last},
        {"mode": "mlp", "component_type": "mlp", "head_index": None, "group_index": None, "last": mlp_last},
    ]
    for head in range(num_heads):
        variants.append({
            "mode": f"attn_head_{head:02d}",
            "component_type": "attn_head",
            "head_index": head,
            "group_index": None,
            "last": head_last[:, head, :],
        })
    if mlp_group_count is not None:
        clean_post_attn_last = comp["post_attn"][clean_idx, -1, :]
        clean_act = _mlp_activations(clean_post_attn_last, lw_target, eps)
        corrupt_act = _mlp_activations(corrupt_post_attn_last, lw_target, eps)
        act_diff = clean_act - corrupt_act
        corrupt_post_layer_last = comp["post_layer"][corrupt_idx, -1, :]
        down = np.asarray(lw_target["down"], dtype=np.float32)
        inter_dim = int(lw_target["gate"].shape[0])
        groups = np.array_split(np.arange(inter_dim), int(mlp_group_count))
        for group_idx, indices in enumerate(groups):
            delta = act_diff[:, indices] @ down[:, indices].T
            variants.append({
                "mode": f"mlp_group_{group_idx:02d}",
                "component_type": "mlp_group",
                "head_index": None,
                "group_index": group_idx,
                "neuron_index": None,
                "selection_score": None,
                "last": corrupt_post_layer_last + delta,
            })
    if neuron_scan_top_k is not None:
        sel_clean = (
            [int(i) for i in selection_clean_indices]
            if selection_clean_indices is not None
            else clean_idx
        )
        sel_corrupt = (
            [int(i) for i in selection_corrupt_indices]
            if selection_corrupt_indices is not None
            else corrupt_idx
        )
        if len(sel_clean) != len(sel_corrupt) or not sel_clean:
            raise ValueError("selection indices must be non-empty and equal length")
        sel_clean_act = _mlp_activations(
            comp["post_attn"][sel_clean, -1, :], lw_target, eps
        )
        sel_corrupt_act = _mlp_activations(
            comp["post_attn"][sel_corrupt, -1, :], lw_target, eps
        )
        sel_act_diff = sel_clean_act - sel_corrupt_act
        down = np.asarray(lw_target["down"], dtype=np.float32)
        direction = np.asarray(probe_direction, dtype=np.float32)
        neuron_proj = down.T @ direction
        selection_vector = (sel_act_diff * neuron_proj[None, :]).mean(axis=0)
        order = np.argsort(-np.abs(selection_vector), kind="stable")
        selected = order[: int(neuron_scan_top_k)]
        clean_post_attn_last = comp["post_attn"][clean_idx, -1, :]
        test_act_diff = _mlp_activations(
            clean_post_attn_last, lw_target, eps
        ) - _mlp_activations(corrupt_post_attn_last, lw_target, eps)
        corrupt_post_layer_last = comp["post_layer"][corrupt_idx, -1, :]
        for rank, neuron_idx in enumerate(selected):
            neuron_i = int(neuron_idx)
            delta = (
                test_act_diff[:, neuron_i][:, None]
                * down[:, neuron_i][None, :]
            )
            variants.append({
                "mode": f"mlp_neuron_{rank:02d}",
                "component_type": "mlp_neuron",
                "head_index": None,
                "group_index": None,
                "neuron_index": neuron_i,
                "selection_score": float(selection_vector[neuron_i]),
                "last": corrupt_post_layer_last + delta,
            })

    corrupt_post_layer_seq = comp["post_layer"][corrupt_idx]
    v_count = len(variants)
    seq_len = corrupt_post_layer_seq.shape[1]
    flat_variants = np.empty((v_count * pairs, seq_len, hidden), dtype=np.float32)
    for v_idx, variant in enumerate(variants):
        block = corrupt_post_layer_seq.copy()
        block[:, -1, :] = np.asarray(variant["last"], dtype=np.float32)
        flat_variants[v_idx * pairs : (v_idx + 1) * pairs] = block

    flat = flat_variants
    for l_idx in range(layer_index + 1, num_layers):
        lw = backend.load_layer_weights(l_idx)
        flat = mpp._layer_forward_batch(
            flat,
            lw,
            cos,
            sin,
            num_heads,
            num_kv_heads,
            head_dim,
            eps,
        )
        del lw
    variant_margins = readout(flat).reshape(v_count, pairs)

    rows: List[Dict[str, Any]] = []

    def add_row(
        mode: str,
        component_type: str,
        head_index: Optional[int],
        margins: np.ndarray,
        group_index: Optional[int] = None,
        neuron_index: Optional[int] = None,
        selection_score: Optional[float] = None,
    ) -> None:
        deltas = np.asarray(margins, dtype=np.float64) - corrupt_margins
        rows.append({
            "mode": mode,
            "component_type": component_type,
            "head_index": head_index,
            "group_index": group_index,
            "neuron_index": neuron_index,
            "selection_score": selection_score,
            "layer": int(layer_index),
            "n_pairs": pairs,
            "mean_margin": float(np.mean(margins)),
            "mean_delta_vs_corrupt": float(np.mean(deltas)),
            "positive_delta_pairs": int(np.sum(deltas > 0.0)),
            "per_pair_deltas": [float(x) for x in deltas],
        })

    add_row("no_patch", "none", None, corrupt_margins)
    for v_idx, variant in enumerate(variants):
        add_row(
            str(variant["mode"]),
            str(variant["component_type"]),
            variant["head_index"],
            variant_margins[v_idx],
            group_index=variant["group_index"],
            neuron_index=variant.get("neuron_index"),
            selection_score=variant.get("selection_score"),
        )

    test_pairs: List[Dict[str, Any]] = []
    for i, pair_id in enumerate(pair_ids):
        test_pairs.append({
            "pair_id": str(pair_id),
            "clean_margin": float(clean_margins[i]),
            "corrupt_margin": float(corrupt_margins[i]),
            "mean_margin_gap": float(clean_margins[i] - corrupt_margins[i]),
            "full_patch_margin": float(variant_margins[0, i]),
            "full_patch_delta": float(variant_margins[0, i] - corrupt_margins[i]),
            "probe_patch_margin": float(variant_margins[1, i]),
            "probe_patch_delta": float(variant_margins[1, i] - corrupt_margins[i]),
        })

    return {
        "rows": rows,
        "row_count": len(rows),
        "test_pairs": test_pairs,
        "reference": {
            "clean_mean_margin": float(np.mean(clean_margins)),
            "corrupt_mean_margin": float(np.mean(corrupt_margins)),
            "mean_margin_gap": float(np.mean(clean_margins - corrupt_margins)),
        },
        "component_layer_index": int(layer_index),
        "mlp_group_count": int(mlp_group_count or 0),
        "neuron_scan_top_k": int(neuron_scan_top_k or 0),
        "continuation_layers": list(range(layer_index + 1, num_layers)),
        "num_heads": num_heads,
        "head_dim": head_dim,
        "hidden_size": hidden,
        "component_reconstruction_max_abs_diff": mismatch,
    }


class QwenLayerComponentBackend:
    """Wrapper over QwenPatchingBackend exposing arbitrary layer weights."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        self.inner = mpp.QwenPatchingBackend(model_dir=model_dir)
        self.num_layers = int(self.inner.num_layers)
        self.hidden_size = int(self.inner.hidden_size)
        self.num_heads = int(self.inner.num_heads)
        self.num_kv_heads = int(self.inner.num_kv_heads)
        self.head_dim = int(self.inner.head_dim)
        self.eps = float(self.inner.eps)
        self.cos = self.inner._cos
        self.sin = self.inner._sin

    def encode(self, text: str) -> List[int]:
        return self.inner.encode(text)

    def capture_states(
        self, sequences: Sequence[Sequence[int]], boundary_layers: Sequence[int]
    ) -> Dict[int, np.ndarray]:
        return self.inner.capture_states(sequences, boundary_layers)

    def logit_lens_margin(
        self, hidden_batch: np.ndarray, yes_id: int, no_id: int
    ) -> np.ndarray:
        return self.inner.logit_lens_margin(hidden_batch, yes_id, no_id)

    def load_layer_weights(self, layer_index: int) -> Dict[str, np.ndarray]:
        idx = int(layer_index)
        if idx < 0 or idx >= self.num_layers:
            raise ValueError("layer_index out of range")
        return qs._load_qwen_layer(
            self.inner._hdr,
            self.inner._base_offset,
            self.inner._raw_mm,
            idx,
        )


def _default_facts() -> Tuple[
    Tuple[Tuple[str, str], ...], Tuple[Tuple[str, str], ...]
]:
    try:
        from . import mechanistic_patching_pilot_v2 as mpp2
    except ImportError:  # executed as a script
        import mechanistic_patching_pilot_v2 as mpp2  # type: ignore
    return tuple(mpp2.TRAIN_FACTS), tuple(mpp2.TEST_FACTS)


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = (7,),
    backend: Any = None,
    model_dir: Path | str | None = None,
    train_facts: Optional[Sequence[Tuple[str, str]]] = None,
    test_facts: Optional[Sequence[Tuple[str, str]]] = None,
    layer_index: Optional[int] = None,
    mlp_group_count: Optional[int] = None,
    neuron_scan_top_k: Optional[int] = None,
    artifacts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not seeds or any(
        isinstance(s, bool) or not isinstance(s, int) for s in seeds
    ):
        raise ValueError("seeds must be a non-empty list of ints")
    if model_manifest is not None and (
        not model_manifest or not isinstance(model_manifest, (dict, list))
    ):
        raise ValueError("model_manifest must be a non-empty object or list")
    default_train, default_test = _default_facts()
    train = tuple(train_facts) if train_facts is not None else default_train
    test = tuple(test_facts) if test_facts is not None else default_test
    mcp3._validate_facts(train, test)
    if backend is None:
        backend = QwenLayerComponentBackend(model_dir=model_dir)
    _validate_backend(backend)
    if layer_index is None:
        layer_index = DEFAULT_COMPONENT_LAYER
    if isinstance(layer_index, bool) or not isinstance(layer_index, int):
        raise ValueError("layer_index must be an int")
    if layer_index < 0 or layer_index >= int(backend.num_layers):
        raise ValueError("layer_index must be in [0, num_layers)")
    if mlp_group_count is not None and (
        isinstance(mlp_group_count, bool)
        or not isinstance(mlp_group_count, int)
        or mlp_group_count < 1
    ):
        raise ValueError("mlp_group_count must be a positive int when provided")
    if neuron_scan_top_k is not None and (
        isinstance(neuron_scan_top_k, bool)
        or not isinstance(neuron_scan_top_k, int)
        or neuron_scan_top_k < 1
    ):
        raise ValueError("neuron_scan_top_k must be a positive int when provided")

    t0 = time.perf_counter()
    yes_ids = list(backend.encode(" yes"))
    no_ids = list(backend.encode(" no"))
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise ValueError("target tokens ' yes' and ' no' must each tokenize to one token")

    prompts: List[str] = []
    train_clean_idx: List[int] = []
    train_corrupt_idx: List[int] = []
    test_clean_idx: List[int] = []
    test_corrupt_idx: List[int] = []
    pair_ids: List[str] = []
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
        pair_ids.append(f"{country}->{capital}/vs-{wrong_capital}")
        test_clean_idx.append(len(prompts))
        prompts.append(mpp.build_prompt(country, capital))
        test_corrupt_idx.append(len(prompts))
        prompts.append(mpp.build_prompt(country, wrong_capital))

    sequences = [list(backend.encode(prompt)) for prompt in prompts]
    lengths = {len(seq) for seq in sequences}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError(
            f"all prompts must share one positive token length, got {sorted(lengths)}"
        )
    num_layers = int(backend.num_layers)
    boundaries = sorted({layer_index, layer_index + 1, num_layers})
    states = backend.capture_states(sequences, boundaries)
    for boundary in boundaries:
        if boundary not in states:
            raise ValueError(f"backend did not capture boundary {boundary}")

    h_layer = np.asarray(states[layer_index], dtype=np.float32)
    train_clean_states = h_layer[train_clean_idx, -1, :]
    train_corrupt_states = h_layer[train_corrupt_idx, -1, :]
    test_clean_states = h_layer[test_clean_idx, -1, :]
    test_corrupt_states = h_layer[test_corrupt_idx, -1, :]
    direction, midpoint = mpp.fit_centroid_probe(
        train_clean_states, train_corrupt_states
    )
    probe = {
        "layer": int(layer_index),
        "train_accuracy": mpp.probe_accuracy(
            train_clean_states, train_corrupt_states, direction, midpoint
        ),
        "test_accuracy": mpp.probe_accuracy(
            test_clean_states, test_corrupt_states, direction, midpoint
        ),
        "direction_norm": float(np.linalg.norm(direction)),
    }
    analysis = analyze_layer_components(
        states,
        clean_indices=test_clean_idx,
        corrupt_indices=test_corrupt_idx,
        pair_ids=pair_ids,
        backend=backend,
        layer_index=layer_index,
        yes_id=int(yes_ids[0]),
        no_id=int(no_ids[0]),
        probe_direction=direction,
        mlp_group_count=mlp_group_count,
        selection_clean_indices=train_clean_idx,
        selection_corrupt_indices=train_corrupt_idx,
        neuron_scan_top_k=neuron_scan_top_k,
    )
    metrics: Dict[str, Any] = dict(analysis)
    metrics.update({
        "probe": probe,
        "layers": [int(layer_index)],
        "seeds": [int(s) for s in seeds],
        "n_train_pairs": len(train_clean_idx),
        "n_test_pairs": len(test_clean_idx),
        "prompt_token_length": lengths.pop(),
        "target_token_ids": {"yes": int(yes_ids[0]), "no": int(no_ids[0])},
        "layer_boundary_definition": (
            "boundary L is the residual stream before transformer layer L "
            f"(component localization at layer index {layer_index}; continuation through "
            f"layers {layer_index + 1}..{num_layers - 1}; final boundary {num_layers} before "
            "final RMSNorm)"
        ),
        "environment": environment_snapshot(),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    })
    manifest = copy.deepcopy(
        DEFAULT_MODEL_MANIFEST if model_manifest is None else model_manifest
    )
    split_payload = {
        "split_id": SPLIT_ID,
        "prompt_template": mpp.PROMPT_TEMPLATE,
        "train_facts": [{"country": c, "capital": k} for c, k in train],
        "test_facts": [{"country": c, "capital": k} for c, k in test],
        "target_yes": " yes",
        "target_no": " no",
        "component_layer_index": int(layer_index),
        "components": "attn_heads,mlp,all_heads,full_residual,probe_direction",
    }
    return mpp.build_result_envelope(
        metrics,
        source_commit=source_commit,
        model_manifest=manifest,
        seeds=seeds,
        artifacts=list(artifacts)
        if artifacts is not None
        else [
            "bench/mechanistic_component_pilot_v4.py",
            "bench/results/wave5_u7_mechanistic_component_layer18_pilot_v4.json",
            "bench/MECHANISTIC_PROBE_PILOT_V4.md",
        ],
        split_payload=split_payload,
        uncertainties={
            "method": (
                "deterministic true/false prompts; layer-18 last-token component activation "
                "patching followed by continuation layers 19–23; train-fit centroid probe "
                "direction; descriptive single seed without confidence intervals"
            ),
            "note": (
                "16 train / 12 held-out facts, one model, one template, one non-final layer "
                "component scan; negative/weak component results are reportable; no SAE baseline"
            ),
        },
        deviations=[],
        limits=(
            "Development-only U7 layer-18 component localization pilot on Qwen2.5-0.5B: "
            "last prompt-token per-head attention/MLP patches at layer index 18 with "
            "continuation through layers 19–23, full-residual and centroid probe-direction "
            "controls, 16 train / 12 held-out country-capital facts, one template, one seed; "
            "no SAE baseline, no causal-circuit claim, no neuron-level or multi-layer scan "
            "beyond layer 18, no confidence interval, no hidden split, no confirmatory claim, "
            "and no CLAIMS.md or Baseline 2026 change."
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--layer", type=int, default=DEFAULT_COMPONENT_LAYER)
    parser.add_argument("--mlp-groups", type=int, default=None)
    parser.add_argument("--neuron-top-k", type=int, default=None)
    parser.add_argument("--doc", default="bench/MECHANISTIC_PROBE_PILOT_V4.md")
    parser.add_argument("--model-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        seeds=args.seeds,
        layer_index=args.layer,
        model_dir=args.model_dir,
        mlp_group_count=args.mlp_groups,
        neuron_scan_top_k=args.neuron_top_k,
        artifacts=[
            "bench/mechanistic_component_pilot_v4.py",
            args.out_result.as_posix(),
            args.doc,
        ],
    )
    digest = write_strict_json(args.out_result, report)
    summary_rows = sorted(
        report["metrics"]["rows"],
        key=lambda row: row["mean_delta_vs_corrupt"],
        reverse=True,
    )
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "reference": report["metrics"]["reference"],
        "probe": report["metrics"]["probe"],
        "top_components": [
            {
                "mode": row["mode"],
                "mean_margin": round(row["mean_margin"], 4),
                "mean_delta": round(row["mean_delta_vs_corrupt"], 4),
                "positive_pairs": row["positive_delta_pairs"],
            }
            for row in summary_rows[:7]
        ],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
