#!/usr/bin/env python3
"""U7 Pythia-70M boundary-patching feasibility pilot (development-only, v8).

Third-family follow-up to the Qwen/SmolLM2 boundary-patching pilots and the v7 Pythia-70M
readout-only check. Runs the pinned EleutherAI/pythia-70m pure-numpy engine on the same
16 train / 12 held-out country-capital facts (variable 12–15-token prompts), capturing full
sequences at every requested boundary before the 6 GPT-NeoX layers, then patches the last
prompt token of each corrupt prompt with the clean last-token state (full vector, train-fit
centroid probe direction, deterministic random direction, or no patch) and continues to the
output head. Adds a direct final-norm/unembedding logit-lens readout at each boundary.

Development-only; no SAE baseline, no head/MLP localization, no confidence interval, no hidden
split, no circuit/mechanistic claim, no confirmatory claim, and no CLAIMS.md/Baseline 2026 change.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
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
    from . import mechanistic_pythia_readout_pilot as mprp
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import environment_snapshot
except ImportError:  # executed as a script
    import mechanistic_patching_pilot as mpp  # type: ignore
    import mechanistic_pythia_readout_pilot as mprp  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot  # type: ignore

HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u7-pythia70m-boundary-patching-v8"
TMP_ROOT = Path(os.environ.get("TMPDIR") or "/data/user/0/ai.antigem/files/usr/tmp")
DEFAULT_PYTHIA_DIR = mprp.DEFAULT_PYTHIA_DIR
PYTHIA_REVISION = mprp.PYTHIA_REVISION
PYTHIA_MODEL_SHA = mprp.PYTHIA_MODEL_SHA
DEFAULT_LAYERS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
DEFAULT_MODEL_MANIFEST = [
    {
        "id": "EleutherAI/pythia-70m",
        "revision": PYTHIA_REVISION,
        "hidden_dim": 512,
        "layers": 6,
        "runtime": "pure-numpy-gpt-neox-fp32",
        "checkpoint_sha256": PYTHIA_MODEL_SHA,
        "note": "boundary patching at last prompt token across boundaries 1..6; variable 12-15 token prompts",
    }
]
TRAIN_FACTS: Tuple[Tuple[str, str], ...] = tuple(mprp.SMOL_FACTS_TRAIN)
TEST_FACTS: Tuple[Tuple[str, str], ...] = tuple(mprp.SMOL_FACTS_TEST)


def _load_pythia_module() -> Any:
    candidates = [
        TMP_ROOT / "gpt_neox_streaming.py",
        mpp._sibling_jko_path() / "python" / "gpt_neox_streaming.py",
    ]
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location(
                "gpt_neox_streaming", path
            )
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if hasattr(module, "Pythia70MEngine"):
                return module
    raise FileNotFoundError(
        "gpt_neox_streaming.py with Pythia70MEngine not found in TMPDIR or sibling repo"
    )


class PythiaPatchingBackend:
    """Pinned Pythia-70M backend with full-sequence capture and boundary continuation."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        self._readout = mprp.PythiaReadoutBackend(model_dir=model_dir)
        self.tokenizer = self._readout.tokenizer
        self.engine = self._readout.engine
        self.num_layers = int(self.engine.num_layers)
        self.hidden_size = int(self.engine.hidden_size)
        self.num_heads = int(self.engine.num_heads)
        self.head_dim = int(self.engine.head_dim)
        self.rotary_dim = int(self.engine.rotary_dim)
        self.eps = float(self.engine.layer_norm_eps)
        self._mod = _load_pythia_module()
        self._causal_cache: Dict[int, np.ndarray] = {}

    def encode(self, text: str) -> List[int]:
        return list(self.tokenizer.encode(text))

    def _layer_forward(
        self, h: np.ndarray, lw: Mapping[str, np.ndarray]
    ) -> np.ndarray:
        if not self.engine.parallel_residual:
            raise ValueError("Pythia backend assumes parallel residual blocks")
        seq_len = h.shape[0]
        mod = self._mod
        cos = self.engine.cos[:seq_len]
        sin = self.engine.sin[:seq_len]
        causal = self._causal_cache.get(seq_len)
        if causal is None:
            causal = np.triu(
                np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1
            )
            self._causal_cache[seq_len] = causal
        x = mod._layer_norm(h, lw["in_w"], lw["in_b"], self.eps)
        qkv = x @ lw["qkv_w"].T + lw["qkv_b"]
        qkv = qkv.reshape(seq_len, self.num_heads, 3, self.head_dim)
        q = np.transpose(qkv[:, :, 0, :], (1, 0, 2))
        k = np.transpose(qkv[:, :, 1, :], (1, 0, 2))
        v = np.transpose(qkv[:, :, 2, :], (1, 0, 2))
        q = mod._apply_partial_rope(q, cos, sin, self.rotary_dim)
        k = mod._apply_partial_rope(k, cos, sin, self.rotary_dim)
        scale = np.float32(1.0 / math.sqrt(self.head_dim))
        scores = (q @ np.transpose(k, (0, 2, 1))) * scale
        scores = scores + causal[None, :, :]
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        context = np.transpose(probs @ v, (1, 0, 2)).reshape(
            seq_len, self.hidden_size
        )
        attn = self.engine._linear(context, lw["attn_w"], lw["attn_b"])
        mlp_in = mod._layer_norm(h, lw["post_w"], lw["post_b"], self.eps)
        mlp_hidden = mod._gelu_exact_approx(
            self.engine._linear(mlp_in, lw["mlp_in_w"], lw["mlp_in_b"])
        )
        mlp = self.engine._linear(mlp_hidden, lw["mlp_out_w"], lw["mlp_out_b"])
        return h + attn + mlp

    def capture_full_sequences(
        self, sequences: Sequence[Sequence[int]], boundary_layers: Sequence[int]
    ) -> Dict[int, List[np.ndarray]]:
        taps = [int(layer) for layer in boundary_layers]
        for layer in taps:
            if layer < 0 or layer > self.num_layers:
                raise ValueError("boundary layer out of range")
        wanted = set(taps)
        out: Dict[int, List[np.ndarray]] = {layer: [] for layer in taps}
        for seq in sequences:
            ids = np.asarray(seq, dtype=np.int64)
            if ids.ndim != 1 or ids.size == 0:
                raise ValueError("sequence must be non-empty one-dimensional")
            h = self.engine.embed[ids].astype(np.float32, copy=True)
            if 0 in wanted:
                out[0].append(h.copy())
            for layer_idx, lw in enumerate(self.engine.layers):
                h = self._layer_forward(h, lw)
                tap = layer_idx + 1
                if tap in wanted:
                    out[tap].append(h.copy())
        return out

    def _final_margin(self, last_hidden: np.ndarray, yes_id: int, no_id: int) -> float:
        final = self._mod._layer_norm(
            last_hidden,
            self.engine.final_norm_w,
            self.engine.final_norm_b,
            self.eps,
        )
        logits = final @ self.engine.embed_out.T
        margin = float(logits[int(yes_id)] - logits[int(no_id)])
        if not np.isfinite(margin):
            raise ValueError("non-finite logit margin")
        return margin

    def continue_margin(
        self,
        layer: int,
        sequence_hidden: np.ndarray,
        yes_id: int,
        no_id: int,
    ) -> float:
        layer_i = int(layer)
        if layer_i < 0 or layer_i > self.num_layers:
            raise ValueError("boundary layer out of range")
        arr = np.asarray(sequence_hidden, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != self.hidden_size:
            raise ValueError("sequence_hidden must have shape [seq, hidden_size]")
        h = arr.copy()
        for layer_idx in range(layer_i, self.num_layers):
            h = self._layer_forward(h, self.engine.layers[layer_idx])
        return self._final_margin(h[-1], yes_id, no_id)

    def logit_lens_margin(
        self, layer: int, last_hidden: np.ndarray, yes_id: int, no_id: int
    ) -> float:
        layer_i = int(layer)
        if layer_i < 0 or layer_i > self.num_layers:
            raise ValueError("boundary layer out of range")
        arr = np.asarray(last_hidden, dtype=np.float32)
        if arr.shape != (self.hidden_size,):
            raise ValueError("last_hidden must have shape [hidden_size]")
        return self._final_margin(arr, yes_id, no_id)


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


def _patch_last_token(
    sequence_hidden: np.ndarray,
    clean_last: np.ndarray,
    mode: str,
    direction: Optional[np.ndarray] = None,
) -> np.ndarray:
    out = np.asarray(sequence_hidden, dtype=np.float32).copy()
    if mode == "no_patch":
        return out
    if mode == "full_patch":
        out[-1] = np.asarray(clean_last, dtype=np.float32)
        return out
    if direction is None:
        raise ValueError(f"{mode} requires a direction")
    d = np.asarray(direction, dtype=np.float64)
    if d.shape != (out.shape[1],) or abs(float(np.linalg.norm(d)) - 1.0) > 1e-6:
        raise ValueError("direction must be a unit vector matching hidden size")
    base = out[-1].astype(np.float64)
    delta = np.asarray(clean_last, dtype=np.float64) - base
    projection = float(np.dot(delta, d))
    out[-1] = (base + projection * d).astype(np.float32)
    return out


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = (7,),
    backend: Any = None,
    model_dir: Path | str | None = None,
    layers: Sequence[int] = DEFAULT_LAYERS,
    train_facts: Optional[Sequence[Tuple[str, str]]] = None,
    test_facts: Optional[Sequence[Tuple[str, str]]] = None,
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
    train, test = _validate_facts(
        TRAIN_FACTS if train_facts is None else train_facts,
        TEST_FACTS if test_facts is None else test_facts,
    )
    if backend is None:
        backend = PythiaPatchingBackend(model_dir=model_dir)
    for name in (
        "encode",
        "capture_full_sequences",
        "continue_margin",
        "logit_lens_margin",
    ):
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
        if layer < 0 or layer > final_layer:
            raise ValueError("layer must be in [0, num_layers]")
        layer_list.append(int(layer))
    if len(set(layer_list)) != len(layer_list):
        raise ValueError("layers must be unique")
    layer_list = sorted(layer_list)
    if final_layer not in layer_list:
        raise ValueError("layers must include final_layer = num_layers")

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
    lengths = [len(seq) for seq in sequences]

    states = backend.capture_full_sequences(sequences, layer_list)
    for layer in layer_list:
        if layer not in states or len(states[layer]) != len(sequences):
            raise ValueError(f"backend capture missing layer {layer}")

    clean_ref = np.asarray(
        [
            backend.continue_margin(
                final_layer,
                states[final_layer][idx],
                yes_id,
                no_id,
            )
            for idx in test_clean_idx
        ],
        dtype=np.float64,
    )
    corrupt_ref = np.asarray(
        [
            backend.continue_margin(
                final_layer,
                states[final_layer][idx],
                yes_id,
                no_id,
            )
            for idx in test_corrupt_idx
        ],
        dtype=np.float64,
    )
    if not (
        np.all(np.isfinite(clean_ref)) and np.all(np.isfinite(corrupt_ref))
    ):
        raise ValueError("non-finite reference margins")
    gaps = clean_ref - corrupt_ref
    valid_gap = np.abs(gaps) > 1e-9
    n_pairs = len(test_pair_ids)
    dim = int(np.asarray(states[layer_list[0]][0]).shape[1])

    rows: List[Dict[str, Any]] = []
    items: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    probe_by_layer: Dict[str, Dict[str, Any]] = {}
    logit_lens_by_layer: Dict[str, Dict[str, float]] = {}
    summary_by_layer: Dict[str, Dict[str, Any]] = {}

    for layer in layer_list:
        clean_train_last = np.stack(
            [np.asarray(states[layer][idx][-1], dtype=np.float64) for idx in train_clean_idx]
        )
        corrupt_train_last = np.stack(
            [np.asarray(states[layer][idx][-1], dtype=np.float64) for idx in train_corrupt_idx]
        )
        direction, midpoint = mpp.fit_centroid_probe(
            clean_train_last, corrupt_train_last
        )
        clean_test_last = np.stack(
            [np.asarray(states[layer][idx][-1], dtype=np.float64) for idx in test_clean_idx]
        )
        corrupt_test_last = np.stack(
            [np.asarray(states[layer][idx][-1], dtype=np.float64) for idx in test_corrupt_idx]
        )
        probe_by_layer[str(layer)] = {
            "train_accuracy": mpp.probe_accuracy(
                clean_train_last, corrupt_train_last, direction, midpoint
            ),
            "test_accuracy": mpp.probe_accuracy(
                clean_test_last, corrupt_test_last, direction, midpoint
            ),
            "direction_norm": float(np.linalg.norm(direction)),
        }
        clean_lens = np.asarray(
            [
                backend.logit_lens_margin(
                    layer, states[layer][idx][-1], yes_id, no_id
                )
                for idx in test_clean_idx
            ],
            dtype=np.float64,
        )
        corrupt_lens = np.asarray(
            [
                backend.logit_lens_margin(
                    layer, states[layer][idx][-1], yes_id, no_id
                )
                for idx in test_corrupt_idx
            ],
            dtype=np.float64,
        )
        if not (
            np.all(np.isfinite(clean_lens))
            and np.all(np.isfinite(corrupt_lens))
        ):
            raise ValueError("non-finite logit-lens margins")
        logit_lens_by_layer[str(layer)] = {
            "clean_mean_margin": float(np.mean(clean_lens)),
            "corrupt_mean_margin": float(np.mean(corrupt_lens)),
            "mean_margin_gap": float(np.mean(clean_lens - corrupt_lens)),
        }

        layer_rows: List[Dict[str, Any]] = []
        for seed in seeds:
            seed_int = int(seed)
            random_dirs = mpp.random_unit_directions(
                n_pairs, dim, seed_int * 100003 + layer * 17
            )
            for pair_idx, pair_id in enumerate(test_pair_ids):
                items[(layer, seed_int, pair_idx)] = {
                    "layer": layer,
                    "seed": seed_int,
                    "pair_id": pair_id,
                    "clean_margin": float(clean_ref[pair_idx]),
                    "corrupt_margin": float(corrupt_ref[pair_idx]),
                    "margins": {},
                }
            for mode in mpp.MODES:
                if mode == "no_patch":
                    margins = corrupt_ref.copy()
                else:
                    patched_margins: List[float] = []
                    for pair_idx in range(n_pairs):
                        base_seq = states[layer][test_corrupt_idx[pair_idx]]
                        clean_last = states[layer][test_clean_idx[pair_idx]][-1]
                        direction_arg: Optional[np.ndarray]
                        if mode == "full_patch":
                            direction_arg = None
                        elif mode == "probe_direction_patch":
                            direction_arg = direction
                        else:
                            direction_arg = random_dirs[pair_idx]
                        patched = _patch_last_token(
                            base_seq, clean_last, mode, direction_arg
                        )
                        patched_margins.append(
                            float(
                                backend.continue_margin(
                                    layer, patched, yes_id, no_id
                                )
                            )
                        )
                    margins = np.asarray(patched_margins, dtype=np.float64)
                if margins.shape != (n_pairs,) or not np.all(np.isfinite(margins)):
                    raise ValueError("continue_margin returned invalid patched margins")
                delta = margins - corrupt_ref
                recovery = (
                    delta[valid_gap] / gaps[valid_gap]
                    if np.any(valid_gap)
                    else np.array([])
                )
                row = {
                    "layer": layer,
                    "mode": mode,
                    "seed": seed_int,
                    "n_pairs": n_pairs,
                    "mean_margin": float(np.mean(margins)),
                    "mean_delta_vs_corrupt": float(np.mean(delta)),
                    "mean_recovery_fraction": (
                        float(np.mean(recovery)) if recovery.size > 0 else None
                    ),
                }
                rows.append(row)
                layer_rows.append(row)
                for pair_idx in range(n_pairs):
                    items[(layer, seed_int, pair_idx)]["margins"][mode] = float(
                        margins[pair_idx]
                    )

        def _mean_delta(mode_name: str) -> float:
            vals = [
                r["mean_delta_vs_corrupt"]
                for r in layer_rows
                if r["mode"] == mode_name
            ]
            return float(np.mean(vals)) if vals else 0.0

        ref = {
            "clean_mean_margin": float(np.mean(clean_ref)),
            "corrupt_mean_margin": float(np.mean(corrupt_ref)),
            "mean_margin_gap": float(np.mean(gaps)),
        }
        gap_mean = ref["mean_margin_gap"]

        def _ratio(v: float) -> Optional[float]:
            return float(v / gap_mean) if abs(gap_mean) > 1e-9 else None

        summary_by_layer[str(layer)] = {
            "full_delta": _mean_delta("full_patch"),
            "probe_direction_delta": _mean_delta("probe_direction_patch"),
            "random_direction_delta": _mean_delta("random_direction_patch"),
            "no_patch_delta": _mean_delta("no_patch"),
            "full_delta_over_gap": _ratio(_mean_delta("full_patch")),
            "probe_direction_delta_over_gap": _ratio(
                _mean_delta("probe_direction_patch")
            ),
            "random_direction_delta_over_gap": _ratio(
                _mean_delta("random_direction_patch")
            ),
            "probe_train_accuracy": probe_by_layer[str(layer)]["train_accuracy"],
            "probe_test_accuracy": probe_by_layer[str(layer)]["test_accuracy"],
            "logit_lens_clean_margin": logit_lens_by_layer[str(layer)][
                "clean_mean_margin"
            ],
            "logit_lens_corrupt_margin": logit_lens_by_layer[str(layer)][
                "corrupt_mean_margin"
            ],
            "logit_lens_gap_at_boundary": logit_lens_by_layer[str(layer)][
                "mean_margin_gap"
            ],
        }

    metrics = {
        "row_count": len(rows),
        "rows": rows,
        "items": [items[key] for key in sorted(items)],
        "reference": {
            "clean_mean_margin": float(np.mean(clean_ref)),
            "corrupt_mean_margin": float(np.mean(corrupt_ref)),
            "mean_margin_gap": float(np.mean(gaps)),
        },
        "probe_by_layer": probe_by_layer,
        "logit_lens_by_layer": logit_lens_by_layer,
        "summary_by_layer": summary_by_layer,
        "layers": layer_list,
        "seeds": [int(s) for s in seeds],
        "n_train_pairs": len(train_clean_idx),
        "n_test_pairs": n_pairs,
        "prompt_token_length_min": int(min(lengths)),
        "prompt_token_length_max": int(max(lengths)),
        "target_token_ids": {"yes": yes_id, "no": no_id},
        "final_layer": final_layer,
        "num_layers": final_layer,
        "hidden_size": dim,
        "layer_boundary_definition": (
            "boundary L is the residual stream before transformer layer L "
            "(after layers 0..L-1); boundary 0 is the input embedding, boundary 6 is "
            "the residual before final LayerNorm and untied output head"
        ),
        "environment": environment_snapshot(),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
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
        "layers": layer_list,
        "final_layer": final_layer,
        "readout": "direct final-token logit(' yes') - logit(' no')",
    }
    return mpp.build_result_envelope(
        metrics,
        source_commit=source_commit,
        model_manifest=manifest,
        seeds=seeds,
        artifacts=list(artifacts)
        if artifacts is not None
        else [
            "bench/mechanistic_pythia_patching_pilot.py",
            "bench/results/wave5_u7_mechanistic_pythia70m_patching_pilot_v8.json",
            "bench/MECHANISTIC_PROBE_PILOT_V8.md",
        ],
        split_payload=split_payload,
        uncertainties={
            "method": (
                "deterministic true/false country-capital prompts on pinned Pythia-70M; "
                "last-token boundary patching at boundaries 1..6 with train-fit centroid "
                "probe direction vs deterministic random direction/full/no-patch controls; "
                "direct final-norm logit-lens baseline; single seed, descriptive pilot "
                "without confidence intervals"
            ),
            "note": (
                "third-family boundary-patching feasibility check with variable 12-15 token "
                "prompts and a weak v7 readout gap; no SAE baseline or head/neuron localization"
            ),
        },
        deviations=[],
        limits=(
            "Development-only U7 third-family boundary-patching feasibility pilot on Pythia-70M "
            "(GPT-NeoX 6 layers, 512-D, 8 heads): 16 train / 12 held-out country-capital facts, "
            "variable 12-15 token prompts, last-token boundary patching at boundaries 1..6, "
            "train-fit centroid probe direction vs random-direction/full/no-patch controls plus "
            "logit-lens baseline; single seed, no confidence interval, no SAE baseline, no "
            "head/MLP/neuron localization, no mechanistic/circuit claim, no hidden split, no "
            "confirmatory claim, and no CLAIMS.md or Baseline 2026 change."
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
