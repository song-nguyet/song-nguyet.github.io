#!/usr/bin/env python3
"""Expanded U7 real-model activation-patching feasibility pilot (two model families).

Development-only diagnostic extending the Qwen2.5-0.5B U7 pilot to a second model family
(SmolLM2-135M, 30 layers) and a larger fixed held-out split (12 country-capital facts) with
tokenizer-compatible single-token capitals and equal prompt length within each model.

At chosen layer boundaries the last-token residual of a false prompt is patched with a signal
from the true prompt (full vector, train-fit centroid linear-head direction, random direction,
or no patch). Adds a direct logit-lens readout baseline at each boundary. No SAE baseline, no
head-level localization claim, no confirmatory claim, and no changes to CLAIMS.md or Baseline 2026.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import mechanistic_patching_pilot as mpp
    from . import qwen25_streaming as qs
    from .causal_relay_stats import canonical_json_sha256, write_strict_json
    from .memory_os_pilot import environment_snapshot
except ImportError:  # executed as a script
    import mechanistic_patching_pilot as mpp  # type: ignore
    import qwen25_streaming as qs  # type: ignore
    from causal_relay_stats import canonical_json_sha256, write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot  # type: ignore

SPLIT_ID = "u7-mechanistic-patching-real-expanded-v2"
TMP_ROOT = Path(os.environ.get("TMPDIR") or "/data/user/0/ai.antigem/files/usr/tmp")
DEFAULT_SMOL_MODEL_DIR = TMP_ROOT / "smollm2_safetensors_cache"

# 16 train / 12 test tokenizer-compatible facts (prompt length 12 and single-token capitals in
# both Qwen2.5-0.5B and SmolLM2-135M). Five of six v1 held-out facts remain held out; Turkey
# is excluded because its SmolLM2 prompt is 13 tokens while the rest of the split is 12.
TRAIN_FACTS: Tuple[Tuple[str, str], ...] = (
    ("France", "Paris"),
    ("Japan", "Tokyo"),
    ("Italy", "Rome"),
    ("Spain", "Madrid"),
    ("Germany", "Berlin"),
    ("Greece", "Athens"),
    ("Norway", "Oslo"),
    ("Poland", "Warsaw"),
    ("Sweden", "Stockholm"),
    ("Austria", "Vienna"),
    ("Belgium", "Brussels"),
    ("Switzerland", "Bern"),
    ("Netherlands", "Amsterdam"),
    ("Hungary", "Budapest"),
    ("Canada", "Ottawa"),
    ("China", "Beijing"),
)
TEST_FACTS: Tuple[Tuple[str, str], ...] = (
    ("Portugal", "Lisbon"),
    ("Ireland", "Dublin"),
    ("Finland", "Helsinki"),
    ("Denmark", "Copenhagen"),
    ("Egypt", "Cairo"),
    ("Bulgaria", "Sofia"),
    ("Luxembourg", "Luxembourg"),
    ("Tunisia", "Tunis"),
    ("Kenya", "Nairobi"),
    ("Chile", "Santiago"),
    ("Peru", "Lima"),
    ("Jamaica", "Kingston"),
)

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "qwen25-05b": {
        "id": "Qwen/Qwen2.5-0.5B",
        "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "hidden_dim": 896,
        "final_layer": 24,
        "layers": (6, 12, 18, 23),
        "runtime": "pure-numpy-bf16-streaming-batched",
        "default_dir": mpp.DEFAULT_MODEL_DIR,
    },
    "smollm2-135m": {
        "id": "HuggingFaceTB/SmolLM2-135M",
        "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        "hidden_dim": 576,
        "final_layer": 30,
        "layers": (8, 15, 23, 29),
        "runtime": "pure-numpy-fp32-batched",
        "default_dir": DEFAULT_SMOL_MODEL_DIR,
    },
}
DEFAULT_MODEL_KEYS: Tuple[str, ...] = ("qwen25-05b", "smollm2-135m")


def build_prompt(country: str, stated_capital: str) -> str:
    return mpp.build_prompt(country, stated_capital)


def _split_payload_for(
    model_keys: Sequence[str],
    specs: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    return {
        "split_id": SPLIT_ID,
        "prompt_template": mpp.PROMPT_TEMPLATE,
        "train_facts": [{"country": c, "capital": k} for c, k in TRAIN_FACTS],
        "test_facts": [{"country": c, "capital": k} for c, k in TEST_FACTS],
        "target_yes": " yes",
        "target_no": " no",
        "model_layers": {
            key: [int(layer) for layer in specs[key]["layers"]] for key in model_keys
        },
        "final_layers": {key: int(specs[key]["final_layer"]) for key in model_keys},
    }


def pilot_split_payload() -> Dict[str, Any]:
    return _split_payload_for(DEFAULT_MODEL_KEYS, MODEL_SPECS)


def pilot_split_sha256() -> str:
    return canonical_json_sha256(pilot_split_payload())


def _model_manifest(
    model_keys: Sequence[str], specs: Mapping[str, Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    manifest = []
    for key in model_keys:
        spec = specs[key]
        manifest.append({
            "key": key,
            "id": spec["id"],
            "revision": spec["revision"],
            "hidden_dim": int(spec["hidden_dim"]),
            "layers": int(spec["final_layer"]),
            "runtime": spec["runtime"],
        })
    return manifest


def summarize_model_layer(
    rows: Sequence[Mapping[str, Any]],
    *,
    probe_by_layer: Mapping[str, Mapping[str, Any]],
    layers: Sequence[int],
    reference: Mapping[str, Any],
    logit_lens_by_layer: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    gap = float(reference.get("mean_margin_gap", 0.0))
    out: Dict[str, Dict[str, Any]] = {}
    for layer in layers:
        layer_int = int(layer)
        deltas: Dict[str, Optional[float]] = {}
        for mode in ("full_patch", "probe_direction_patch", "random_direction_patch", "no_patch"):
            vals = [
                float(row["mean_delta_vs_corrupt"])
                for row in rows
                if int(row["layer"]) == layer_int and row["mode"] == mode
            ]
            deltas[mode] = float(np.mean(vals)) if vals else None
        probe = probe_by_layer.get(str(layer_int), {})
        lens = (
            logit_lens_by_layer.get(str(layer_int), {})
            if logit_lens_by_layer is not None
            else {}
        )

        def ratio(value: Optional[float]) -> Optional[float]:
            if value is None or abs(gap) <= 1e-12:
                return None
            return value / gap

        lens_gap = None
        if "clean_mean_margin" in lens and "corrupt_mean_margin" in lens:
            lens_gap = float(lens["clean_mean_margin"]) - float(lens["corrupt_mean_margin"])
        out[str(layer_int)] = {
            "full_delta": deltas["full_patch"],
            "probe_direction_delta": deltas["probe_direction_patch"],
            "random_direction_delta": deltas["random_direction_patch"],
            "no_patch_delta": deltas["no_patch"],
            "full_delta_over_gap": ratio(deltas["full_patch"]),
            "probe_direction_delta_over_gap": ratio(deltas["probe_direction_patch"]),
            "random_direction_delta_over_gap": ratio(deltas["random_direction_patch"]),
            "probe_train_accuracy": probe.get("train_accuracy"),
            "probe_test_accuracy": probe.get("test_accuracy"),
            "logit_lens_clean_margin": lens.get("clean_mean_margin"),
            "logit_lens_corrupt_margin": lens.get("corrupt_mean_margin"),
            "logit_lens_gap_at_boundary": lens_gap,
        }
    return out


def _validate_facts(
    train_facts: Sequence[Tuple[str, str]],
    test_facts: Sequence[Tuple[str, str]],
) -> None:
    if len(train_facts) < 2 or len(test_facts) < 2:
        raise ValueError("train_facts and test_facts must each contain at least 2 facts")
    train_countries = {c for c, _ in train_facts}
    test_countries = {c for c, _ in test_facts}
    if len(train_countries) != len(train_facts) or len(test_countries) != len(test_facts):
        raise ValueError("countries within a split must be unique")
    if train_countries & test_countries:
        raise ValueError("train and test countries must be disjoint")
    capitals = [k for _, k in list(train_facts) + list(test_facts)]
    if len(set(capitals)) != len(capitals):
        raise ValueError("capital strings must be unique across the expanded split")


def _run_model_pilot(
    model_key: str,
    backend: Any,
    *,
    train_facts: Sequence[Tuple[str, str]],
    test_facts: Sequence[Tuple[str, str]],
    layers: Sequence[int],
    final_layer: int,
    seeds: Sequence[int],
) -> Dict[str, Any]:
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
    test_pair_ids: List[str] = []
    for i, (country, capital) in enumerate(train_facts):
        wrong_capital = train_facts[(i + 1) % len(train_facts)][1]
        if wrong_capital == capital:
            raise ValueError("train corrupt capital equals clean capital")
        train_clean_idx.append(len(prompts))
        prompts.append(build_prompt(country, capital))
        train_corrupt_idx.append(len(prompts))
        prompts.append(build_prompt(country, wrong_capital))
    for i, (country, capital) in enumerate(test_facts):
        wrong_capital = test_facts[(i + 1) % len(test_facts)][1]
        if wrong_capital == capital:
            raise ValueError("test corrupt capital equals clean capital")
        test_pair_ids.append(f"{country}->{capital}/vs-{wrong_capital}")
        test_clean_idx.append(len(prompts))
        prompts.append(build_prompt(country, capital))
        test_corrupt_idx.append(len(prompts))
        prompts.append(build_prompt(country, wrong_capital))

    sequences = [list(backend.encode(prompt)) for prompt in prompts]
    lengths = {len(seq) for seq in sequences}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError(
            f"{model_key}: all prompts must share one positive token length, got {sorted(lengths)}"
        )
    boundary_layers = sorted(set(int(layer) for layer in layers) | {int(final_layer)})
    states = backend.capture_states(sequences, boundary_layers)

    logit_lens_by_layer: Dict[str, Dict[str, float]] = {}
    for layer in layers:
        state = np.asarray(states[int(layer)])
        clean_lens = np.asarray(
            backend.logit_lens_margin(state[test_clean_idx], yes_ids[0], no_ids[0]),
            dtype=np.float64,
        )
        corrupt_lens = np.asarray(
            backend.logit_lens_margin(state[test_corrupt_idx], yes_ids[0], no_ids[0]),
            dtype=np.float64,
        )
        if clean_lens.shape != (len(test_facts),) or corrupt_lens.shape != (len(test_facts),):
            raise ValueError("logit_lens_margin must return one margin per prompt")
        if not (np.all(np.isfinite(clean_lens)) and np.all(np.isfinite(corrupt_lens))):
            raise ValueError("non-finite logit-lens margins")
        logit_lens_by_layer[str(int(layer))] = {
            "clean_mean_margin": float(np.mean(clean_lens)),
            "corrupt_mean_margin": float(np.mean(corrupt_lens)),
            "mean_margin_gap": float(np.mean(clean_lens - corrupt_lens)),
        }

    def continue_margin(layer: int, hidden: np.ndarray) -> np.ndarray:
        return backend.continue_margin(layer, hidden, yes_ids[0], no_ids[0])

    metrics = mpp.analyze_patching(
        states,
        train_clean_indices=train_clean_idx,
        train_corrupt_indices=train_corrupt_idx,
        test_clean_indices=test_clean_idx,
        test_corrupt_indices=test_corrupt_idx,
        test_pair_ids=test_pair_ids,
        continue_margin=continue_margin,
        layers=layers,
        seeds=seeds,
        final_layer=final_layer,
    )
    metrics["logit_lens_by_layer"] = logit_lens_by_layer
    metrics["summary_by_layer"] = summarize_model_layer(
        metrics["rows"],
        probe_by_layer=metrics["probe_by_layer"],
        layers=layers,
        reference=metrics["reference"],
        logit_lens_by_layer=logit_lens_by_layer,
    )
    metrics["runtime_seconds"] = round(time.perf_counter() - t0, 3)
    metrics["prompt_token_length"] = lengths.pop()
    metrics["target_token_ids"] = {"yes": int(yes_ids[0]), "no": int(no_ids[0])}
    metrics["final_layer"] = int(final_layer)
    metrics["layers"] = [int(layer) for layer in layers]
    metrics["n_train_facts"] = len(train_facts)
    metrics["n_test_facts"] = len(test_facts)
    return metrics


def build_v2_envelope(
    metrics: Mapping[str, Any],
    *,
    source_commit: str,
    model_manifest: Any,
    seeds: Sequence[int],
    artifacts: Sequence[str],
    split_payload: Optional[Mapping[str, Any]] = None,
    deviations: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    payload = dict(split_payload) if split_payload is not None else pilot_split_payload()
    default_limits = (
        "Development-only expanded U7 feasibility pilot on two models (Qwen2.5-0.5B and "
        "SmolLM2-135M): 16 train / 12 tokenizer-compatible held-out country-capital facts, one "
        "prompt template, one seed, last-token boundary patching with a centroid linear-head "
        "direction versus random-direction/full/no-patch controls plus a direct logit-lens "
        "readout baseline. No SAE baseline, no fine-grained head/MLP localization, no confidence "
        "interval, no hidden split, no general circuit or mechanistic-interpretability claim, and "
        "no confirmatory claim."
    )
    default_uncertainties = {
        "method": (
            "deterministic true/false country-capital prompts; model-specific boundary layers; "
            "last-token activation patching; train-fit centroid linear-head direction; "
            "deterministic random unit directions; direct final-norm/unembedding logit-lens "
            "baseline at each boundary; single seed and descriptive summaries without confidence "
            "intervals"
        ),
        "note": (
            "12 held-out facts per model across two model families; negative/weak layers and "
            "models are reportable; no SAE baseline or hidden split"
        ),
    }
    default_deviations = [
        "v2 expands the v1 Qwen-only pilot to a second family (SmolLM2-135M) and 12 held-out facts.",
        "Facts were filtered to equal prompt length 12 and single-token capitals in both tokenizers; "
        "v1 held-out Turkey is excluded because SmolLM2 tokenizes its prompt to 13 tokens.",
        "Boundary layers are model-specific: Qwen (6,12,18,23) before final layer 24 and "
        "SmolLM2 (8,15,23,29) before final layer 30.",
    ]
    return mpp.build_result_envelope(
        metrics,
        source_commit=source_commit,
        model_manifest=model_manifest,
        seeds=seeds,
        artifacts=artifacts,
        split_payload=payload,
        uncertainties=default_uncertainties,
        deviations=list(deviations) if deviations is not None else default_deviations,
        limits=default_limits,
    )


def _smol_layer_forward_batch(
    h: np.ndarray,
    lw: Mapping[str, np.ndarray],
    cos: np.ndarray,
    sin: np.ndarray,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> np.ndarray:
    """Batched SmolLM2 decoder layer (no Q/K/V bias, RMSNorm before attn/MLP)."""
    if h.ndim != 3:
        raise ValueError("batched hidden states must have shape [batch, seq, dim]")
    batch, seq_len, hidden = h.shape
    kv_groups = num_heads // num_kv_heads
    scale = np.float32(1.0 / np.sqrt(float(head_dim)))
    xn = qs.rmsnorm(h, lw["in_norm"], eps)
    q = (xn @ lw["q"].T).reshape(batch, seq_len, num_heads, head_dim)
    k = (xn @ lw["k"].T).reshape(batch, seq_len, num_kv_heads, head_dim)
    v = (xn @ lw["v"].T).reshape(batch, seq_len, num_kv_heads, head_dim)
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
    attn_flat = np.transpose(ctx, (0, 2, 1, 3)).reshape(batch, seq_len, hidden)
    h = h + attn_flat @ lw["o"].T

    mn = qs.rmsnorm(h, lw["post_norm"], eps)
    gate = mn @ lw["gate"].T
    silu = gate / (np.float32(1.0) + np.exp(-np.clip(gate, -20.0, 20.0)))
    up = mn @ lw["up"].T
    return h + (silu * up) @ lw["down"].T


class SmolPatchingBackend:
    """Pure-numpy SmolLM2-135M backend with batched boundary capture and continuation."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_SMOL_MODEL_DIR
        st_path = self.model_dir / "model.safetensors"
        tok_path = self.model_dir / "tokenizer.json"
        for path in (st_path, tok_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing SmolLM2-135M file: {path}")
        jko_py = mpp._sibling_jko_path() / "python"
        if str(jko_py) not in sys.path:
            sys.path.insert(0, str(jko_py))
        from full_30layer_latent_cot_benchmark import (  # type: ignore
            ExactBPETokenizer,
            SmolLM2Full30LayerEngine,
        )

        self.tokenizer = ExactBPETokenizer(str(tok_path))
        engine = SmolLM2Full30LayerEngine(str(st_path))
        self.num_layers = int(engine.num_layers)
        self.hidden_size = int(engine.hidden_size)
        self.num_heads = int(engine.num_heads)
        self.num_kv_heads = int(engine.num_kv_heads)
        self.head_dim = int(engine.head_dim)
        self.eps = float(engine.eps)
        self._layers = engine.layers
        self._embed = engine.embed_tokens
        self._final_norm = engine.final_norm
        self._cos = engine.cos_cache
        self._sin = engine.sin_cache

    def encode(self, text: str) -> List[int]:
        return list(self.tokenizer.encode(text))

    def _embed_sequences(self, sequences: Sequence[Sequence[int]]) -> np.ndarray:
        if not sequences:
            raise ValueError("sequences must be non-empty")
        lengths = {len(seq) for seq in sequences}
        if len(lengths) != 1 or 0 in lengths:
            raise ValueError("all sequences must share the same positive token length")
        ids = np.asarray(sequences, dtype=np.int64)
        return self._embed[ids].astype(np.float32, copy=True)

    def capture_states(
        self, sequences: Sequence[Sequence[int]], boundary_layers: Sequence[int]
    ) -> Dict[int, np.ndarray]:
        layers = [int(layer) for layer in boundary_layers]
        if any(layer < 0 or layer > self.num_layers for layer in layers):
            raise ValueError(f"boundary layers must be in [0, {self.num_layers}]")
        wanted = set(layers)
        h = self._embed_sequences(sequences)
        captured: Dict[int, np.ndarray] = {}
        if 0 in wanted:
            captured[0] = h.copy()
        for l_idx, lw in enumerate(self._layers):
            h = _smol_layer_forward_batch(
                h,
                lw,
                self._cos,
                self._sin,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.eps,
            )
            boundary = l_idx + 1
            if boundary in wanted:
                captured[boundary] = h.copy()
        return captured

    def _readout_margin(self, hidden_last: np.ndarray, yes_id: int, no_id: int) -> np.ndarray:
        hidden = np.asarray(hidden_last, dtype=np.float32)
        last = qs.rmsnorm(hidden, self._final_norm, self.eps)
        embed_rows = self._embed[[int(yes_id), int(no_id)]]
        logits = last @ embed_rows.T
        return (logits[:, 0] - logits[:, 1]).astype(np.float64)

    def continue_margin(
        self,
        boundary_layer: int,
        hidden_batch: np.ndarray,
        yes_id: int,
        no_id: int,
    ) -> np.ndarray:
        layer_idx = int(boundary_layer)
        if layer_idx < 0 or layer_idx > self.num_layers:
            raise ValueError(f"boundary_layer must be in [0, {self.num_layers}]")
        h = np.asarray(hidden_batch, dtype=np.float32)
        if h.ndim != 3 or h.shape[2] != self.hidden_size:
            raise ValueError("hidden_batch must have shape [batch, seq, hidden_size]")
        if h.shape[1] > self._cos.shape[0]:
            raise ValueError("sequence exceeds precomputed RoPE length")
        h = h.copy()
        for l_idx in range(layer_idx, self.num_layers):
            h = _smol_layer_forward_batch(
                h,
                self._layers[l_idx],
                self._cos,
                self._sin,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.eps,
            )
        return self._readout_margin(h[:, -1, :], yes_id, no_id)

    def logit_lens_margin(
        self, hidden_batch: np.ndarray, yes_id: int, no_id: int
    ) -> np.ndarray:
        h = np.asarray(hidden_batch, dtype=np.float32)
        if h.ndim != 3 or h.shape[2] != self.hidden_size:
            raise ValueError("hidden_batch must have shape [batch, seq, hidden_size]")
        return self._readout_margin(h[:, -1, :], yes_id, no_id)


def _default_backend_factory(model_key: str) -> Any:
    if model_key == "qwen25-05b":
        return mpp.QwenPatchingBackend(model_dir=MODEL_SPECS[model_key]["default_dir"])
    if model_key == "smollm2-135m":
        return SmolPatchingBackend(model_dir=MODEL_SPECS[model_key]["default_dir"])
    raise ValueError(f"unknown model key: {model_key!r}")


def run_pilot(
    *,
    source_commit: str,
    seeds: Sequence[int] = (7,),
    model_keys: Sequence[str] = DEFAULT_MODEL_KEYS,
    backend_factory: Optional[Callable[[str], Any]] = None,
    train_facts: Sequence[Tuple[str, str]] = TRAIN_FACTS,
    test_facts: Sequence[Tuple[str, str]] = TEST_FACTS,
    model_specs: Optional[Mapping[str, Mapping[str, Any]]] = None,
    artifacts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if not isinstance(source_commit, str) or not mpp.HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not seeds or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    specs = dict(MODEL_SPECS if model_specs is None else model_specs)
    keys = list(model_keys)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("model_keys must be a non-empty list of unique keys")
    for key in keys:
        if key not in specs:
            raise ValueError(f"unknown model key: {key!r}")
    _validate_facts(train_facts, test_facts)

    t0 = time.perf_counter()
    models_metrics: Dict[str, Any] = {}
    summary_by_model_layer: Dict[str, Any] = {}
    manifest = _model_manifest(keys, specs)
    for key in keys:
        spec = specs[key]
        layers = [int(layer) for layer in spec["layers"]]
        final_layer = int(spec["final_layer"])
        if not layers or len(set(layers)) != len(layers):
            raise ValueError(f"{key}: layers must be non-empty and unique")
        if any(layer < 0 or layer >= final_layer for layer in layers):
            raise ValueError(f"{key}: layers must be in [0, {final_layer})")
        backend = backend_factory(key) if backend_factory is not None else _default_backend_factory(key)
        try:
            model_metrics = _run_model_pilot(
                key,
                backend,
                train_facts=train_facts,
                test_facts=test_facts,
                layers=layers,
                final_layer=final_layer,
                seeds=seeds,
            )
        finally:
            del backend
            gc.collect()
        model_metrics["model_id"] = spec["id"]
        model_metrics["revision"] = spec["revision"]
        metrics_summary = model_metrics.pop("summary_by_layer")
        models_metrics[key] = model_metrics
        summary_by_model_layer[key] = metrics_summary

    row_count = sum(int(m["row_count"]) for m in models_metrics.values())
    metrics = {
        "row_count": row_count,
        "n_models": len(keys),
        "n_train_facts": len(train_facts),
        "n_test_facts": len(test_facts),
        "models": models_metrics,
        "summary_by_model_layer": summary_by_model_layer,
        "environment": environment_snapshot(),
        "runtime_seconds_total": round(time.perf_counter() - t0, 3),
        "layer_boundary_definition": (
            "boundary L is the residual stream before transformer layer L "
            "(0=embedding; Qwen final=24, SmolLM2 final=30 before final RMSNorm)"
        ),
    }
    split_payload = _split_payload_for(keys, specs)
    artifact_list = list(artifacts) if artifacts is not None else [
        "bench/mechanistic_patching_pilot_v2.py",
        "bench/results/wave5_u7_mechanistic_patching_pilot_v2.json",
        "bench/MECHANISTIC_PROBE_PILOT_V2.md",
    ]
    return build_v2_envelope(
        metrics,
        source_commit=source_commit,
        model_manifest=manifest,
        seeds=seeds,
        artifacts=artifact_list,
        split_payload=split_payload,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_SPECS),
        default=list(DEFAULT_MODEL_KEYS),
    )
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        seeds=args.seeds,
        model_keys=args.models,
    )
    digest = write_strict_json(args.out_result, report)
    summary = {
        key: {
            "reference": model["reference"],
            "summary_by_layer": report["metrics"]["summary_by_model_layer"][key],
            "runtime_seconds": model["runtime_seconds"],
            "prompt_token_length": model["prompt_token_length"],
        }
        for key, model in report["metrics"]["models"].items()
    }
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "summary": summary,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
