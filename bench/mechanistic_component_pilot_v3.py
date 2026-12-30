#!/usr/bin/env python3
"""U7 final-layer attention-head/MLP component localization pilot on Qwen2.5-0.5B.

Development-only follow-up to the U7 v2 layer-boundary pilot. At the last transformer layer
(layer index 23, boundary 23 before that layer, boundary 24 after all 24 layers) this pilot
captures clean/corrupt last-token per-head attention outputs and MLP outputs, then patches each
head slice, the MLP output, all-attention-head outputs, the full last-token residual, or the
train-fit centroid probe direction on held-out true/false country-capital prompts.

No SAE baseline, no head-level causal-circuit claim, no hidden split, no confirmatory claim, and
no changes to CLAIMS.md or Baseline 2026.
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
    from . import mechanistic_patching_pilot as mpp
    from . import qwen25_streaming as qs
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import environment_snapshot
except ImportError:  # executed as a script
    import mechanistic_patching_pilot as mpp  # type: ignore
    import qwen25_streaming as qs  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u7-mechanistic-component-localization-dev-v3"
DEFAULT_MODEL_MANIFEST = [
    {
        "id": "Qwen/Qwen2.5-0.5B",
        "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "hidden_dim": 896,
        "layers": 24,
        "runtime": "pure-numpy-bf16-streaming-batched",
    }
]


def attention_components(
    h: np.ndarray,
    lw: Mapping[str, np.ndarray],
    cos: np.ndarray,
    sin: np.ndarray,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> Dict[str, np.ndarray]:
    """Compute Qwen/Llama layer components matching mpp._layer_forward_batch exactly."""
    if h.ndim != 3:
        raise ValueError("hidden states must have shape [batch, seq, hidden]")
    batch, seq_len, hidden = h.shape
    kv_groups = num_heads // num_kv_heads
    scale = np.float32(1.0 / math.sqrt(head_dim))
    xn = qs.rmsnorm(h, lw["in_norm"], eps)
    q = xn @ lw["q"].T + lw["qb"]
    k = xn @ lw["k"].T + lw["kb"]
    v = xn @ lw["v"].T + lw["vb"]

    q = q.reshape(batch, seq_len, num_heads, head_dim)
    k = k.reshape(batch, seq_len, num_kv_heads, head_dim)
    v = v.reshape(batch, seq_len, num_kv_heads, head_dim)

    c = cos[:seq_len][None, :, None, :]
    s = sin[:seq_len][None, :, None, :]
    q = q * c + qs.rotate_half(q) * s
    k = k * c + qs.rotate_half(k) * s

    k = np.repeat(k, kv_groups, axis=2)
    v = np.repeat(v, kv_groups, axis=2)

    qt = np.transpose(q, (0, 2, 1, 3))
    kt = np.transpose(k, (0, 2, 3, 1))
    vt = np.transpose(v, (0, 2, 1, 3))

    causal = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)
    scores = (qt @ kt) * scale + causal[None, None, :, :]
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    ctx = probs @ vt
    attn_flat = np.transpose(ctx, (0, 2, 1, 3)).reshape(
        batch, seq_len, num_heads * head_dim
    )
    post_attn = h + attn_flat @ lw["o"].T

    mn = qs.rmsnorm(post_attn, lw["post_norm"], eps)
    gate = mn @ lw["gate"].T
    silu = gate / (np.float32(1.0) + np.exp(-np.clip(gate, -20.0, 20.0)))
    up = mn @ lw["up"].T
    mlp_out = (silu * up) @ lw["down"].T
    return {
        "attn_flat": attn_flat,
        "post_attn": post_attn,
        "mlp_out": mlp_out,
        "post_layer": post_attn + mlp_out,
    }


def apply_last_layer_mlp(
    post_attn: np.ndarray, lw: Mapping[str, np.ndarray], eps: float
) -> np.ndarray:
    """Apply the last-layer MLP to 2-D last-token post-attention hidden states."""
    arr = np.asarray(post_attn, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != int(lw["post_norm"].shape[0]):
        raise ValueError("post_attn must have shape [n, hidden_size]")
    mn = qs.rmsnorm(arr, lw["post_norm"], eps)
    gate = mn @ lw["gate"].T
    silu = gate / (np.float32(1.0) + np.exp(-np.clip(gate, -20.0, 20.0)))
    up = mn @ lw["up"].T
    return (silu * up) @ lw["down"].T


def _validate_backend(backend: Any) -> None:
    for name in (
        "encode",
        "capture_states",
        "continue_margin",
        "logit_lens_margin",
        "load_last_layer_weights",
    ):
        if not callable(getattr(backend, name, None)):
            raise ValueError(
                "backend must provide encode, capture_states, continue_margin, "
                "logit_lens_margin, and load_last_layer_weights"
            )
    for attr in ("hidden_size", "num_heads", "num_kv_heads", "head_dim", "eps"):
        if not hasattr(backend, attr):
            raise ValueError(f"backend missing attribute {attr}")


def _validate_facts(
    train_facts: Sequence[Tuple[str, str]], test_facts: Sequence[Tuple[str, str]]
) -> None:
    if len(train_facts) < 2 or len(test_facts) < 2:
        raise ValueError("train_facts and test_facts must each contain at least 2 facts")
    train_countries = {str(c) for c, _ in train_facts}
    test_countries = {str(c) for c, _ in test_facts}
    if len(train_countries) != len(train_facts) or len(test_countries) != len(test_facts):
        raise ValueError("countries within a split must be unique")
    if train_countries & test_countries:
        raise ValueError("train and test countries must be disjoint")
    capitals = [str(k) for _, k in list(train_facts) + list(test_facts)]
    if len(set(capitals)) != len(capitals):
        raise ValueError("capital strings must be unique across the split")


def analyze_component_patches(
    states: Mapping[int, np.ndarray],
    *,
    clean_indices: Sequence[int],
    corrupt_indices: Sequence[int],
    pair_ids: Sequence[str],
    backend: Any,
    layer_index: int,
    yes_id: int,
    no_id: int,
    probe_direction: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Patch last-token layer components and return aggregate and per-pair margins."""
    if_layers = [int(layer_index), int(layer_index) + 1]
    for layer in if_layers:
        if layer not in states:
            raise ValueError(f"states missing boundary layer {layer}")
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
    lw = backend.load_last_layer_weights()
    cos = np.asarray(backend.cos, dtype=np.float32)
    sin = np.asarray(backend.sin, dtype=np.float32)

    h_before = np.asarray(states[int(layer_index)], dtype=np.float32)
    h_after_ref = np.asarray(states[int(layer_index) + 1], dtype=np.float32)
    if h_before.ndim != 3 or h_before.shape[2] != hidden:
        raise ValueError("boundary state has unexpected shape")
    comp = attention_components(
        h_before, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps
    )
    mismatch = float(np.max(np.abs(comp["post_layer"] - h_after_ref)))

    pairs = len(clean_idx)
    corrupt_post_attn_last = comp["post_attn"][corrupt_idx, -1, :]
    clean_post_attn_last = comp["post_attn"][clean_idx, -1, :]
    clean_mlp_last = comp["mlp_out"][clean_idx, -1, :]
    corrupt_post_layer_last = comp["post_layer"][corrupt_idx, -1, :]
    clean_post_layer_last = comp["post_layer"][clean_idx, -1, :]

    def readout(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != hidden or arr.shape[0] < 1:
            raise ValueError("readout input must have shape [n, hidden]")
        n_rows = arr.shape[0]
        margins = np.asarray(
            backend.logit_lens_margin(arr.reshape(n_rows, 1, hidden), yes_id, no_id),
            dtype=np.float64,
        )
        if margins.shape != (n_rows,):
            raise ValueError("logit_lens_margin must return one margin per input")
        if not np.all(np.isfinite(margins)):
            raise ValueError("non-finite margin")
        return margins

    corrupt_margins = readout(corrupt_post_layer_last)
    clean_margins = readout(clean_post_layer_last)

    corrupt_hidden_states = h_before[corrupt_idx]
    clean_last_hidden = h_before[clean_idx, -1, :]

    full_states = corrupt_hidden_states.copy()
    full_states[:, -1, :] = clean_last_hidden
    full_margins = np.asarray(
        backend.continue_margin(int(layer_index), full_states, yes_id, no_id),
        dtype=np.float64,
    )
    if full_margins.shape != (pairs,):
        raise ValueError("continue_margin must return one margin per pair")

    probe_margins: Optional[np.ndarray] = None
    if probe_direction is not None:
        probe_states = mpp.patch_last_token(
            corrupt_hidden_states,
            clean_last_hidden,
            "probe_direction_patch",
            directions=np.asarray(probe_direction, dtype=np.float64),
        )
        probe_margins = np.asarray(
            backend.continue_margin(
                int(layer_index), probe_states, yes_id, no_id
            ),
            dtype=np.float64,
        )
        if probe_margins.shape != (pairs,):
            raise ValueError("continue_margin must return one margin per pair")

    clean_attn_last = comp["attn_flat"][clean_idx, -1, :].reshape(
        pairs, num_heads, head_dim
    )
    corrupt_attn_last = comp["attn_flat"][corrupt_idx, -1, :].reshape(
        pairs, num_heads, head_dim
    )
    attn_diff = clean_attn_last - corrupt_attn_last
    o_t = np.asarray(lw["o"], dtype=np.float32).T.reshape(
        num_heads, head_dim, hidden
    )
    delta_heads = np.einsum("phd,hdg->phg", attn_diff, o_t)

    post_attn_heads = corrupt_post_attn_last[:, None, :] + delta_heads
    flat_heads = post_attn_heads.reshape(pairs * num_heads, hidden)
    mlp_heads = apply_last_layer_mlp(flat_heads, lw, eps)
    head_margins = readout(flat_heads + mlp_heads).reshape(pairs, num_heads)

    post_attn_all = corrupt_post_attn_last + delta_heads.sum(axis=1)
    all_margins = readout(
        post_attn_all + apply_last_layer_mlp(post_attn_all, lw, eps)
    )
    mlp_margins = readout(corrupt_post_attn_last + clean_mlp_last)

    rows: List[Dict[str, Any]] = []

    def add_row(
        mode: str,
        component_type: str,
        head_index: Optional[int],
        margins: np.ndarray,
    ) -> None:
        deltas = np.asarray(margins, dtype=np.float64) - corrupt_margins
        rows.append({
            "mode": mode,
            "component_type": component_type,
            "head_index": head_index,
            "layer": int(layer_index),
            "n_pairs": pairs,
            "mean_margin": float(np.mean(margins)),
            "mean_delta_vs_corrupt": float(np.mean(deltas)),
            "positive_delta_pairs": int(np.sum(deltas > 0.0)),
            "per_pair_deltas": [float(x) for x in deltas],
        })

    add_row("no_patch", "none", None, corrupt_margins)
    add_row("full_patch", "layer", None, full_margins)
    if probe_margins is not None:
        add_row("probe_direction_patch", "layer", None, probe_margins)
    add_row("attn_all_heads", "all_heads", None, all_margins)
    add_row("mlp", "mlp", None, mlp_margins)
    for head in range(num_heads):
        add_row(
            f"attn_head_{head:02d}",
            "attn_head",
            head,
            head_margins[:, head],
        )

    test_pairs: List[Dict[str, Any]] = []
    for i, pair_id in enumerate(pair_ids):
        entry: Dict[str, Any] = {
            "pair_id": str(pair_id),
            "clean_margin": float(clean_margins[i]),
            "corrupt_margin": float(corrupt_margins[i]),
            "mean_margin_gap": float(clean_margins[i] - corrupt_margins[i]),
            "full_patch_margin": float(full_margins[i]),
            "full_patch_delta": float(full_margins[i] - corrupt_margins[i]),
        }
        if probe_margins is not None:
            entry["probe_patch_margin"] = float(probe_margins[i])
            entry["probe_patch_delta"] = float(
                probe_margins[i] - corrupt_margins[i]
            )
        test_pairs.append(entry)

    return {
        "rows": rows,
        "row_count": len(rows),
        "test_pairs": test_pairs,
        "reference": {
            "clean_mean_margin": float(np.mean(clean_margins)),
            "corrupt_mean_margin": float(np.mean(corrupt_margins)),
            "mean_margin_gap": float(
                np.mean(clean_margins - corrupt_margins)
            ),
        },
        "component_layer_index": int(layer_index),
        "num_heads": num_heads,
        "head_dim": head_dim,
        "hidden_size": hidden,
        "component_reconstruction_max_abs_diff": mismatch,
    }


class QwenComponentBackend:
    """Wrapper over QwenPatchingBackend exposing last-layer weights/geometry."""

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
        self.last_layer_index = self.num_layers - 1
        self._last_layer_weights: Optional[Dict[str, np.ndarray]] = None

    def encode(self, text: str) -> List[int]:
        return self.inner.encode(text)

    def capture_states(
        self, sequences: Sequence[Sequence[int]], boundary_layers: Sequence[int]
    ) -> Dict[int, np.ndarray]:
        return self.inner.capture_states(sequences, boundary_layers)

    def continue_margin(
        self,
        boundary_layer: int,
        hidden_batch: np.ndarray,
        yes_id: int,
        no_id: int,
    ) -> np.ndarray:
        return self.inner.continue_margin(
            boundary_layer, hidden_batch, yes_id, no_id
        )

    def logit_lens_margin(
        self, hidden_batch: np.ndarray, yes_id: int, no_id: int
    ) -> np.ndarray:
        return self.inner.logit_lens_margin(hidden_batch, yes_id, no_id)

    def load_last_layer_weights(self) -> Dict[str, np.ndarray]:
        if self._last_layer_weights is None:
            self._last_layer_weights = qs._load_qwen_layer(
                self.inner._hdr,
                self.inner._base_offset,
                self.inner._raw_mm,
                self.last_layer_index,
            )
        return self._last_layer_weights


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
    _validate_facts(train, test)
    if backend is None:
        backend = QwenComponentBackend(model_dir=model_dir)
    _validate_backend(backend)
    if layer_index is None:
        if not hasattr(backend, "last_layer_index"):
            raise ValueError("backend missing last_layer_index")
        layer_index = int(backend.last_layer_index)
    if isinstance(layer_index, bool) or not isinstance(layer_index, int):
        raise ValueError("layer_index must be an int")
    if layer_index < 0:
        raise ValueError("layer_index must be >= 0")
    final_boundary = layer_index + 1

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
    states = backend.capture_states(sequences, [layer_index, final_boundary])
    for boundary in (layer_index, final_boundary):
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
    analysis = analyze_component_patches(
        states,
        clean_indices=test_clean_idx,
        corrupt_indices=test_corrupt_idx,
        pair_ids=pair_ids,
        backend=backend,
        layer_index=layer_index,
        yes_id=int(yes_ids[0]),
        no_id=int(no_ids[0]),
        probe_direction=direction,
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
            f"(component localization at last layer index {layer_index}; post-layer boundary "
            f"{final_boundary} before final RMSNorm)"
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
        artifacts=[
            "bench/mechanistic_component_pilot_v3.py",
            "bench/results/wave5_u7_mechanistic_component_pilot_v3.json",
            "bench/MECHANISTIC_PROBE_PILOT_V3.md",
        ],
        split_payload=split_payload,
        uncertainties={
            "method": (
                "deterministic true/false prompts; last-layer (layer index 23 on Qwen) "
                "component activation patching at the last prompt token; train-fit centroid "
                "probe direction; descriptive single seed without confidence intervals"
            ),
            "note": (
                "16 train / 12 held-out facts, one model, one template, last-layer component "
                "patches only; negative/weak component results are reportable; no SAE baseline"
            ),
        },
        deviations=[],
        limits=(
            "Development-only U7 final-layer component localization pilot on Qwen2.5-0.5B: "
            "last prompt-token per-head attention/MLP patches at layer index 23, full-residual "
            "and centroid probe-direction controls, 16 train / 12 held-out country-capital "
            "facts, one template, one seed; no SAE baseline, no attention-head/MLP causal "
            "circuit claim, no fine-grained multi-layer localization, no confidence interval, "
            "no hidden split, no confirmatory claim, and no CLAIMS.md or Baseline 2026 change."
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--model-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        seeds=args.seeds,
        model_dir=args.model_dir,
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
