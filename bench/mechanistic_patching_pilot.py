#!/usr/bin/env python3
"""U7 real-model activation-patching feasibility pilot on Qwen2.5-0.5B.

Development-only diagnostic: true/false country-capital prompts are run through the pinned
Qwen2.5-0.5B BF16 weights using a pure-numpy streaming runtime. At selected layer boundaries the
last-token residual is patched from the true prompt into the false prompt, comparing full,
centroid-probe-direction, random-direction, and no-patch controls via the logit margin
`logit(" yes") - logit(" no")`. No confirmatory claim; no SAE baseline or general circuit claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import qwen25_streaming as qs
    from .causal_relay_stats import canonical_json_sha256, write_strict_json
    from .memory_os_pilot import environment_snapshot
except ImportError:  # executed as a script
    import qwen25_streaming as qs  # type: ignore
    from causal_relay_stats import canonical_json_sha256, write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u7-mechanistic-patching-real-dev-v1"
PROMPT_TEMPLATE = "Is the capital of {country} {stated_capital}? Answer yes or no."
PATCH_LAYERS = (6, 12, 18, 23)
MODES = ("full_patch", "probe_direction_patch", "random_direction_patch", "no_patch")
TRAIN_FACTS: Tuple[Tuple[str, str], ...] = (
    ("France", "Paris"),
    ("Japan", "Tokyo"),
    ("Italy", "Rome"),
    ("Spain", "Madrid"),
    ("Germany", "Berlin"),
    ("Greece", "Athens"),
    ("Norway", "Oslo"),
    ("Poland", "Warsaw"),
)
TEST_FACTS: Tuple[Tuple[str, str], ...] = (
    ("Portugal", "Lisbon"),
    ("Ireland", "Dublin"),
    ("Finland", "Helsinki"),
    ("Denmark", "Copenhagen"),
    ("Egypt", "Cairo"),
    ("Turkey", "Ankara"),
)
DEFAULT_MODEL_MANIFEST = [
    {
        "id": "Qwen/Qwen2.5-0.5B",
        "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "hidden_dim": 896,
        "layers": 24,
        "runtime": "pure-numpy-bf16-streaming-batched",
    }
]
TMP_ROOT = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
DEFAULT_MODEL_DIR = TMP_ROOT / "qwen25_05b_safetensors_cache"


def build_prompt(country: str, stated_capital: str) -> str:
    return PROMPT_TEMPLATE.format(country=country, stated_capital=stated_capital)


def pilot_split_payload(layers: Sequence[int] = PATCH_LAYERS) -> Dict[str, Any]:
    return {
        "split_id": SPLIT_ID,
        "prompt_template": PROMPT_TEMPLATE,
        "train_facts": [{"country": c, "capital": k} for c, k in TRAIN_FACTS],
        "test_facts": [{"country": c, "capital": k} for c, k in TEST_FACTS],
        "target_yes": " yes",
        "target_no": " no",
        "layers": [int(layer) for layer in layers],
    }


def pilot_split_sha256(layers: Sequence[int] = PATCH_LAYERS) -> str:
    return canonical_json_sha256(pilot_split_payload(layers))


def fit_centroid_probe(clean_states: np.ndarray, corrupt_states: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    clean = np.asarray(clean_states, dtype=np.float64)
    corrupt = np.asarray(corrupt_states, dtype=np.float64)
    if clean.ndim != 2 or corrupt.ndim != 2:
        raise ValueError("clean_states and corrupt_states must be 2D arrays")
    if clean.shape != corrupt.shape:
        raise ValueError("clean_states and corrupt_states must have the same shape")
    if clean.shape[0] == 0 or clean.shape[1] == 0:
        raise ValueError("clean_states and corrupt_states must be non-empty")
    mean_clean = clean.mean(axis=0)
    mean_corrupt = corrupt.mean(axis=0)
    direction = mean_clean - mean_corrupt
    norm = float(np.linalg.norm(direction))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("clean and corrupt centroids coincide; probe direction is undefined")
    midpoint = 0.5 * (mean_clean + mean_corrupt)
    return direction / norm, midpoint


def probe_accuracy(
    clean_states: np.ndarray,
    corrupt_states: np.ndarray,
    direction: np.ndarray,
    midpoint: np.ndarray,
) -> float:
    clean = np.asarray(clean_states, dtype=np.float64)
    corrupt = np.asarray(corrupt_states, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    midpoint = np.asarray(midpoint, dtype=np.float64)
    if clean.ndim != 2 or corrupt.ndim != 2 or clean.shape[1] != direction.shape[0]:
        raise ValueError("state and direction shapes are incompatible")
    if direction.ndim != 1 or midpoint.shape != direction.shape:
        raise ValueError("direction and midpoint must be vectors of matching length")
    clean_scores = (clean - midpoint) @ direction
    corrupt_scores = (corrupt - midpoint) @ direction
    return float(0.5 * (np.mean(clean_scores > 0.0) + np.mean(corrupt_scores < 0.0)))


def random_unit_directions(count: int, dim: int, seed: int) -> np.ndarray:
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive int")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError("dim must be a positive int")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(count, dim)).astype(np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("generated zero-norm random direction")
    return vectors / norms


def patch_last_token(
    states: np.ndarray,
    clean_last: np.ndarray,
    mode: str,
    directions: Optional[np.ndarray] = None,
) -> np.ndarray:
    arr = np.asarray(states)
    cleanup = np.asarray(clean_last, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError("states must have shape [batch, seq, dim]")
    batch, seq_len, dim = arr.shape
    if seq_len < 1:
        raise ValueError("states must contain at least one token")
    if cleanup.shape != (batch, dim):
        raise ValueError("clean_last must have shape [batch, dim]")
    if mode not in MODES:
        raise ValueError(f"unknown patch mode {mode!r}")
    out = arr.astype(np.float64, copy=True)
    if mode == "no_patch":
        return out
    if mode == "full_patch":
        out[:, -1, :] = cleanup
        return out
    if directions is None:
        raise ValueError(f"{mode} requires directions")
    direction = np.asarray(directions, dtype=np.float64)
    if direction.ndim == 1:
        if direction.shape != (dim,):
            raise ValueError("direction vector has wrong dimension")
        direction = np.broadcast_to(direction[None, :], (batch, dim)).copy()
    elif direction.shape != (batch, dim):
        raise ValueError("directions must have shape [dim] or [batch, dim]")
    norms = np.linalg.norm(direction, axis=1)
    if np.any(np.abs(norms - 1.0) > 1e-6):
        raise ValueError("directions must be unit vectors")
    base = out[:, -1, :]
    delta = cleanup - base
    projection = np.sum(delta * direction, axis=1, keepdims=True)
    out[:, -1, :] = base + projection * direction
    return out


def _layer_forward_batch(
    h: np.ndarray,
    lw: Mapping[str, np.ndarray],
    cos: np.ndarray,
    sin: np.ndarray,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> np.ndarray:
    """Batched Llama/Qwen2 decoder layer matching qwen25_streaming._layer_forward_single."""
    if h.ndim != 3:
        raise ValueError("batched hidden states must have shape [batch, seq, dim]")
    batch, seq_len, _ = h.shape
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
    attn_flat = np.transpose(ctx, (0, 2, 1, 3)).reshape(batch, seq_len, num_heads * head_dim)
    h = h + attn_flat @ lw["o"].T

    mn = qs.rmsnorm(h, lw["post_norm"], eps)
    gate = mn @ lw["gate"].T
    silu = gate / (np.float32(1.0) + np.exp(-np.clip(gate, -20.0, 20.0)))
    up = mn @ lw["up"].T
    return h + (silu * up) @ lw["down"].T


def analyze_patching(
    boundary_states: Mapping[int, np.ndarray],
    *,
    train_clean_indices: Sequence[int],
    train_corrupt_indices: Sequence[int],
    test_clean_indices: Sequence[int],
    test_corrupt_indices: Sequence[int],
    test_pair_ids: Sequence[str],
    continue_margin: Callable[[int, np.ndarray], np.ndarray],
    layers: Sequence[int] = PATCH_LAYERS,
    seeds: Sequence[int] = (7,),
    final_layer: int = 24,
) -> Dict[str, Any]:
    if not layers:
        raise ValueError("layers must be non-empty")
    if isinstance(final_layer, bool) or not isinstance(final_layer, int) or final_layer < 1:
        raise ValueError("final_layer must be a positive integer")
    layer_list = [int(layer) for layer in layers]
    if len(set(layer_list)) != len(layer_list) or any(
        layer < 0 or layer >= final_layer for layer in layer_list
    ):
        raise ValueError(f"layers must be unique integers in [0, {final_layer})")
    if not seeds or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    if final_layer not in boundary_states:
        raise ValueError(f"boundary_states must include layer {final_layer} for final readout")
    train_clean_idx = list(train_clean_indices)
    train_corrupt_idx = list(train_corrupt_indices)
    test_clean_idx = list(test_clean_indices)
    test_corrupt_idx = list(test_corrupt_indices)
    pair_ids = list(test_pair_ids)
    if not (len(train_clean_idx) == len(train_corrupt_idx) and len(train_clean_idx) > 0):
        raise ValueError("train clean/corrupt indices must be non-empty and match")
    if not (len(test_clean_idx) == len(test_corrupt_idx) == len(pair_ids) and len(pair_ids) > 0):
        raise ValueError("test clean/corrupt indices and pair ids must be non-empty and match")
    for layer in layer_list:
        if layer not in boundary_states:
            raise ValueError(f"boundary_states missing layer {layer}")

    clean_ref = np.asarray(
        continue_margin(final_layer, np.asarray(boundary_states[final_layer])[test_clean_idx].copy()),
        dtype=np.float64,
    )
    corrupt_ref = np.asarray(
        continue_margin(final_layer, np.asarray(boundary_states[final_layer])[test_corrupt_idx].copy()),
        dtype=np.float64,
    )
    if clean_ref.shape != (len(pair_ids),) or corrupt_ref.shape != (len(pair_ids),):
        raise ValueError("continue_margin must return one margin per prompt")
    if not (np.all(np.isfinite(clean_ref)) and np.all(np.isfinite(corrupt_ref))):
        raise ValueError("non-finite reference margins")
    gaps = clean_ref - corrupt_ref
    valid_gap = np.abs(gaps) > 1e-9

    rows: List[Dict[str, Any]] = []
    items: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    probe_by_layer: Dict[str, Dict[str, Any]] = {}

    for layer in layer_list:
        states = np.asarray(boundary_states[layer], dtype=np.float64)
        if states.ndim != 3:
            raise ValueError(f"boundary state {layer} must have shape [batch, seq, dim]")
        dim = states.shape[2]
        clean_train = states[train_clean_idx][:, -1, :]
        corrupt_train = states[train_corrupt_idx][:, -1, :]
        direction, midpoint = fit_centroid_probe(clean_train, corrupt_train)
        clean_test_last = states[test_clean_idx][:, -1, :]
        corrupt_test_last = states[test_corrupt_idx][:, -1, :]
        probe_by_layer[str(layer)] = {
            "train_accuracy": probe_accuracy(clean_train, corrupt_train, direction, midpoint),
            "test_accuracy": probe_accuracy(clean_test_last, corrupt_test_last, direction, midpoint),
            "direction_norm": float(np.linalg.norm(direction)),
        }
        base_batch = states[test_corrupt_idx].copy()
        for seed in seeds:
            seed_int = int(seed)
            random_dirs = random_unit_directions(
                len(pair_ids), dim, seed_int * 100003 + layer * 17
            )
            for pair_idx, pair_id in enumerate(pair_ids):
                items[(layer, seed_int, pair_idx)] = {
                    "layer": layer,
                    "seed": seed_int,
                    "pair_id": pair_id,
                    "clean_margin": float(clean_ref[pair_idx]),
                    "corrupt_margin": float(corrupt_ref[pair_idx]),
                    "margins": {},
                }
            for mode in MODES:
                if mode == "no_patch":
                    margins = corrupt_ref.copy()
                elif mode == "full_patch":
                    patched = patch_last_token(base_batch, clean_test_last, mode)
                    margins = np.asarray(continue_margin(layer, patched), dtype=np.float64)
                elif mode == "probe_direction_patch":
                    patched = patch_last_token(base_batch, clean_test_last, mode, direction)
                    margins = np.asarray(continue_margin(layer, patched), dtype=np.float64)
                else:
                    patched = patch_last_token(base_batch, clean_test_last, mode, random_dirs)
                    margins = np.asarray(continue_margin(layer, patched), dtype=np.float64)
                if margins.shape != (len(pair_ids),) or not np.all(np.isfinite(margins)):
                    raise ValueError("continue_margin returned invalid patched margins")
                delta = margins - corrupt_ref
                recovery = delta[valid_gap] / gaps[valid_gap] if np.any(valid_gap) else np.array([])
                rows.append({
                    "layer": layer,
                    "mode": mode,
                    "seed": seed_int,
                    "n_pairs": len(pair_ids),
                    "mean_margin": float(np.mean(margins)),
                    "mean_delta_vs_corrupt": float(np.mean(delta)),
                    "mean_recovery_fraction": (
                        float(np.mean(recovery)) if recovery.size > 0 else None
                    ),
                })
                for pair_idx in range(len(pair_ids)):
                    items[(layer, seed_int, pair_idx)]["margins"][mode] = float(margins[pair_idx])

    return {
        "row_count": len(rows),
        "rows": rows,
        "items": [items[key] for key in sorted(items)],
        "reference": {
            "clean_mean_margin": float(np.mean(clean_ref)),
            "corrupt_mean_margin": float(np.mean(corrupt_ref)),
            "mean_margin_gap": float(np.mean(gaps)),
        },
        "probe_by_layer": probe_by_layer,
        "layers": layer_list,
        "seeds": [int(s) for s in seeds],
        "n_train_pairs": len(train_clean_idx),
        "n_test_pairs": len(pair_ids),
    }


def build_result_envelope(
    metrics: Mapping[str, Any],
    *,
    source_commit: str,
    model_manifest: Any,
    seeds: Sequence[int],
    artifacts: Sequence[str],
    split_payload: Optional[Mapping[str, Any]] = None,
    uncertainties: Optional[Mapping[str, Any]] = None,
    deviations: Optional[Sequence[Any]] = None,
    limits: Optional[str] = None,
) -> Dict[str, Any]:
    if not isinstance(source_commit, str) or not HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    if not seeds or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    if not artifacts:
        raise ValueError("artifacts must be non-empty")
    payload = dict(split_payload) if split_payload is not None else pilot_split_payload()
    split_sha = canonical_json_sha256(payload)
    default_limits = (
        "Development-only real-model activation-patching feasibility pilot on Qwen2.5-0.5B: "
        "8 train / 6 held-out country-capital facts, one prompt template, last-token boundary "
        "patching with a centroid linear probe direction vs random direction/full/no-patch controls; "
        "no SAE baseline, no confidence interval, no hidden split, no general circuit or "
        "interpretability claim, and no confirmatory claim."
    )
    default_uncertainties = {
        "method": (
            "deterministic true/false prompts; boundary activation patching at the last prompt token; "
            "centroid linear probe direction; deterministic random unit directions; single seed, "
            "descriptive pilot without confidence intervals"
        ),
        "note": "small sample (6 held-out pairs) and one model; negative/weak results are reportable",
    }
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "U7-MECHANISTIC-PROBE",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {"split_id": payload["split_id"], "split_sha256": split_sha},
        "model_manifest": copy.deepcopy(model_manifest),
        "seeds": [int(s) for s in seeds],
        "metrics": copy.deepcopy(dict(metrics)),
        "uncertainties": copy.deepcopy(dict(uncertainties or default_uncertainties)),
        "deviations": copy.deepcopy(list(deviations or [])),
        "artifacts": list(artifacts),
        "limits": limits or default_limits,
        "development_only": True,
        "confirmatory_claim": False,
    }


def _sibling_jko_path() -> Path:
    raw = os.environ.get("NEURALESE_JKO_DIR")
    repo = Path(raw).expanduser().resolve() if raw else Path(__file__).resolve().parents[2] / "jko-neuralese"
    if not repo.is_dir():
        raise FileNotFoundError(
            f"Missing sibling repo 'jko-neuralese' at {repo}. Set NEURALESE_JKO_DIR."
        )
    return repo


class QwenPatchingBackend:
    """Pure-numpy Qwen2.5-0.5B streaming backend with boundary continuation."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
        st_path = self.model_dir / "model.safetensors"
        tok_path = self.model_dir / "tokenizer.json"
        cfg_path = self.model_dir / "config.json"
        for path in (st_path, tok_path, cfg_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing Qwen2.5-0.5B file: {path}")
        jko_py = _sibling_jko_path() / "python"
        if str(jko_py) not in sys.path:
            sys.path.insert(0, str(jko_py))
        from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # type: ignore

        self.tokenizer = ExactBPETokenizer(str(tok_path))
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.num_layers = int(cfg["num_hidden_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.eps = float(cfg["rms_norm_eps"])
        self.rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
        self._hdr, self._base_offset, self._raw_mm = qs._load_header(st_path)
        self._emb_meta = self._hdr["model.embed_tokens.weight"]
        self._final_norm = qs.bf16_bytes_to_f32(
            self._raw_mm, self._base_offset, self._hdr["model.norm.weight"]
        )
        self._cos, self._sin = qs._rope_tables(64, self.head_dim, self.rope_theta)

    def encode(self, text: str) -> List[int]:
        return list(self.tokenizer.encode(text))

    def _embed_sequences(self, sequences: Sequence[Sequence[int]]) -> np.ndarray:
        if not sequences:
            raise ValueError("sequences must be non-empty")
        lengths = {len(seq) for seq in sequences}
        if len(lengths) != 1 or 0 in lengths:
            raise ValueError("all sequences must share the same positive token length")
        rows = [
            qs.bf16_rows_to_f32(self._raw_mm, self._base_offset, self._emb_meta, seq)
            for seq in sequences
        ]
        return np.stack(rows, axis=0).astype(np.float32, copy=False)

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
        for l_idx in range(self.num_layers):
            layer = qs._load_qwen_layer(
                self._hdr, self._base_offset, self._raw_mm, l_idx
            )
            h = _layer_forward_batch(
                h,
                layer,
                self._cos,
                self._sin,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.eps,
            )
            del layer
            boundary = l_idx + 1
            if boundary in wanted:
                captured[boundary] = h.copy()
        return captured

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
            layer = qs._load_qwen_layer(
                self._hdr, self._base_offset, self._raw_mm, l_idx
            )
            h = _layer_forward_batch(
                h,
                layer,
                self._cos,
                self._sin,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.eps,
            )
            del layer
        last = qs.rmsnorm(h[:, -1, :], self._final_norm, self.eps)
        embed_rows = qs.bf16_rows_to_f32(
            self._raw_mm, self._base_offset, self._emb_meta, [int(yes_id), int(no_id)]
        )
        logits = last @ embed_rows.T
        return (logits[:, 0] - logits[:, 1]).astype(np.float64)

    def logit_lens_margin(
        self, hidden_batch: np.ndarray, yes_id: int, no_id: int
    ) -> np.ndarray:
        h = np.asarray(hidden_batch, dtype=np.float32)
        if h.ndim != 3 or h.shape[2] != self.hidden_size:
            raise ValueError("hidden_batch must have shape [batch, seq, hidden_size]")
        last = qs.rmsnorm(h[:, -1, :], self._final_norm, self.eps)
        embed_rows = qs.bf16_rows_to_f32(
            self._raw_mm, self._base_offset, self._emb_meta, [int(yes_id), int(no_id)]
        )
        logits = last @ embed_rows.T
        return (logits[:, 0] - logits[:, 1]).astype(np.float64)


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = (7,),
    layers: Sequence[int] = PATCH_LAYERS,
    backend: Any = None,
    model_dir: Path | str | None = None,
    train_facts: Sequence[Tuple[str, str]] = TRAIN_FACTS,
    test_facts: Sequence[Tuple[str, str]] = TEST_FACTS,
) -> Dict[str, Any]:
    if not isinstance(source_commit, str) or not HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not seeds or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    layer_list = [int(layer) for layer in layers]
    if not layer_list or len(set(layer_list)) != len(layer_list):
        raise ValueError("layers must be non-empty and unique")
    if any(layer < 0 or layer >= 24 for layer in layer_list):
        raise ValueError("patching layers must be in [0, 24)")
    if len(train_facts) < 2 or len(test_facts) < 2:
        raise ValueError("train_facts and test_facts must each contain at least 2 facts")
    train_countries = {c for c, _ in train_facts}
    if train_countries & {c for c, _ in test_facts}:
        raise ValueError("train and test countries must be disjoint")
    backend = backend if backend is not None else QwenPatchingBackend(model_dir=model_dir)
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
        train_clean_idx.append(len(prompts))
        prompts.append(build_prompt(country, capital))
        train_corrupt_idx.append(len(prompts))
        prompts.append(build_prompt(country, wrong_capital))
    for i, (country, capital) in enumerate(test_facts):
        wrong_capital = test_facts[(i + 1) % len(test_facts)][1]
        test_pair_ids.append(f"{country}->{capital}/vs-{wrong_capital}")
        test_clean_idx.append(len(prompts))
        prompts.append(build_prompt(country, capital))
        test_corrupt_idx.append(len(prompts))
        prompts.append(build_prompt(country, wrong_capital))
    sequences = [list(backend.encode(prompt)) for prompt in prompts]
    lengths = {len(seq) for seq in sequences}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError(f"all prompts must share one positive token length, got {sorted(lengths)}")
    boundary_layers = sorted(set(layer_list + [24]))
    states = backend.capture_states(sequences, boundary_layers)

    def continue_margin(layer: int, hidden: np.ndarray) -> np.ndarray:
        return backend.continue_margin(layer, hidden, yes_ids[0], no_ids[0])

    metrics = analyze_patching(
        states,
        train_clean_indices=train_clean_idx,
        train_corrupt_indices=train_corrupt_idx,
        test_clean_indices=test_clean_idx,
        test_corrupt_indices=test_corrupt_idx,
        test_pair_ids=test_pair_ids,
        continue_margin=continue_margin,
        layers=layer_list,
        seeds=seeds,
    )
    metrics["environment"] = environment_snapshot()
    metrics["runtime_seconds"] = round(time.perf_counter() - t0, 3)
    metrics["prompt_token_length"] = lengths.pop()
    metrics["target_token_ids"] = {"yes": int(yes_ids[0]), "no": int(no_ids[0])}
    metrics["layer_boundary_definition"] = (
        "boundary L is the residual stream before transformer layer L "
        "(0=embedding, 24=post-layer-23 before final RMSNorm)"
    )
    manifest = copy.deepcopy(DEFAULT_MODEL_MANIFEST if model_manifest is None else model_manifest)
    return build_result_envelope(
        metrics,
        source_commit=source_commit,
        model_manifest=manifest,
        seeds=seeds,
        artifacts=[
            "bench/mechanistic_patching_pilot.py",
            "bench/results/wave5_u7_mechanistic_patching_pilot_v1.json",
            "bench/MECHANISTIC_PROBE_PILOT.md",
        ],
        split_payload=pilot_split_payload(layer_list),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--layers", type=int, nargs="+", default=list(PATCH_LAYERS))
    parser.add_argument("--model-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        seeds=args.seeds,
        layers=args.layers,
        model_dir=args.model_dir,
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "reference": report["metrics"]["reference"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
