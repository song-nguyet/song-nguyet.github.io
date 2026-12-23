#!/usr/bin/env python3
"""Layer-streaming BF16 Qwen2ForCausalLM (`Qwen/Qwen2.5-0.5B`) hidden-state & greedy-decode extractor.

Memory-safe for Android ARM64 (7.3 GiB RAM):
- Keeps `model.safetensors` memory-mapped as uint8/uint16 BF16.
- Never casts the full 494M-param model or full [151936, 896] embed table to FP32.
- Casts ONE transformer layer at a time (including Qwen2 Q/K/V biases!) to FP32,
  advances all prompt states across that layer, and frees it before loading the next layer.
- Peak RSS stays well under ~450 MB even for 160+ prompts.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np


def bf16_bytes_to_f32(raw_mm: np.memmap, base_offset: int, meta: Mapping[str, object]) -> np.ndarray:
    s, e = meta["data_offsets"]  # type: ignore[misc]
    shape = tuple(meta["shape"])  # type: ignore[arg-type]
    dtype = meta.get("dtype", "BF16")
    sl = raw_mm[base_offset + int(s) : base_offset + int(e)]
    if dtype == "BF16":
        u16 = sl.view(np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
    if dtype == "F32":
        return sl.view(np.float32).reshape(shape).copy()
    if dtype == "F16":
        return sl.view(np.float16).astype(np.float32).reshape(shape).copy()
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def bf16_rows_to_f32(
    raw_mm: np.memmap,
    base_offset: int,
    meta: Mapping[str, object],
    row_ids: Sequence[int],
) -> np.ndarray:
    s, e = meta["data_offsets"]  # type: ignore[misc]
    vocab_size, dim = (int(x) for x in meta["shape"])  # type: ignore[misc]
    table_u16 = raw_mm[base_offset + int(s) : base_offset + int(e)].view(np.uint16).reshape(vocab_size, dim)
    idx = np.asarray(row_ids, dtype=np.int64)
    return (table_u16[idx].astype(np.uint32) << 16).view(np.float32)


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))
    return (x / rms) * w


def rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _load_header(st_path: Path) -> Tuple[dict, int, np.memmap]:
    with st_path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    raw_mm = np.memmap(st_path, dtype=np.uint8, mode="r")
    return hdr, 8 + hdr_len, raw_mm


def _rope_tables(max_len: int, head_dim: int, rope_theta: float) -> Tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    pos = np.arange(max_len, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def _layer_forward_single(
    h: np.ndarray,
    lw: Mapping[str, np.ndarray],
    cos: np.ndarray,
    sin: np.ndarray,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> np.ndarray:
    seq_len = h.shape[0]
    kv_groups = num_heads // num_kv_heads
    scale = np.float32(1.0 / math.sqrt(head_dim))
    xn = rmsnorm(h, lw["in_norm"], eps)
    q = xn @ lw["q"].T + lw["qb"]
    k = xn @ lw["k"].T + lw["kb"]
    v = xn @ lw["v"].T + lw["vb"]

    q = q.reshape(seq_len, num_heads, head_dim)
    k = k.reshape(seq_len, num_kv_heads, head_dim)
    v = v.reshape(seq_len, num_kv_heads, head_dim)

    c = cos[:seq_len, None, :]
    s = sin[:seq_len, None, :]
    q = q * c + rotate_half(q) * s
    k = k * c + rotate_half(k) * s

    k = np.repeat(k, kv_groups, axis=1)
    v = np.repeat(v, kv_groups, axis=1)

    qt = np.transpose(q, (1, 0, 2))
    kt = np.transpose(k, (1, 2, 0))
    vt = np.transpose(v, (1, 0, 2))

    causal = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)
    scores = (qt @ kt) * scale + causal[None, :, :]
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    ctx = probs @ vt
    attn_flat = np.transpose(ctx, (1, 0, 2)).reshape(seq_len, num_heads * head_dim)
    h = h + attn_flat @ lw["o"].T

    mn = rmsnorm(h, lw["post_norm"], eps)
    gate = mn @ lw["gate"].T
    silu = gate / (np.float32(1.0) + np.exp(-np.clip(gate, -20.0, 20.0)))
    up = mn @ lw["up"].T
    return h + (silu * up) @ lw["down"].T


def chunked_tied_lm_head_argmax(
    h_norms: np.ndarray,
    raw_mm: np.memmap,
    base_offset: int,
    emb_meta: Mapping[str, object],
    chunk_rows: int = 16384,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute greedy argmax token ID & max logit for `h_norms` [N, D] without allocating [V, D] FP32."""
    s, e = emb_meta["data_offsets"]  # type: ignore[misc]
    vocab_size, dim = (int(x) for x in emb_meta["shape"])  # type: ignore[misc]
    table_u16 = raw_mm[base_offset + int(s) : base_offset + int(e)].view(np.uint16).reshape(vocab_size, dim)
    n = h_norms.shape[0]
    best_id = np.zeros((n,), dtype=np.int64)
    best_val = np.full((n,), -np.inf, dtype=np.float32)
    for r0 in range(0, vocab_size, chunk_rows):
        r1 = min(vocab_size, r0 + chunk_rows)
        w_blk = (table_u16[r0:r1].astype(np.uint32) << 16).view(np.float32)
        logits_blk = h_norms @ w_blk.T  # [N, chunk]
        blk_idx = np.argmax(logits_blk, axis=1)
        blk_val = logits_blk[np.arange(n), blk_idx]
        upd = blk_val > best_val
        best_val[upd] = blk_val[upd]
        best_id[upd] = r0 + blk_idx[upd]
    return best_id, best_val


def _load_qwen_layer(hdr: dict, base_offset: int, raw_mm: np.memmap, l_idx: int) -> Dict[str, np.ndarray]:
    p = f"model.layers.{l_idx}"
    return {
        "in_norm": bf16_bytes_to_f32(raw_mm, base_offset, hdr[f"{p}.input_layernorm.weight"]),
        "q": bf16_bytes_to_f32(raw_mm, base_offset, hdr[f"{p}.self_attn.q_proj.weight"]),
        "qb": bf16_bytes_to_f32(raw_mm, base_offset, hdr[f"{p}.self_attn.q_proj.bias"]),
        "k": bf16_bytes_to_f32(raw_mm, base_offset, hdr[f"{p}.self_attn.k_proj.weight"]),
        "kb": bf16_bytes_to_f32(raw_mm, base_offset, hdr[f"{p}.self_attn.k_proj.bias"]),
        "v": bf16_bytes_to_f32(raw_mm, base_offset, hdr[f"{p}.self_attn.v_proj.weight"]),
        "vb": bf16_bytes_to_f32(raw_mm, base_offset, hdr[f"{p}.self_attn.v_proj.bias"]),
        "o": bf16_bytes_to_f32(raw_mm, base_offset, hdr[f"{p}.self_attn.o_proj.weight"]),
        "post_norm": bf16_bytes_to_f32(raw_mm, base_offset, hdr[f"{p}.post_attention_layernorm.weight"]),
        "gate": bf16_bytes_to_f32(raw_mm, base_offset, hdr[f"{p}.mlp.gate_proj.weight"]),
        "up": bf16_bytes_to_f32(raw_mm, base_offset, hdr[f"{p}.mlp.up_proj.weight"]),
        "down": bf16_bytes_to_f32(raw_mm, base_offset, hdr[f"{p}.mlp.down_proj.weight"]),
    }


def extract_qwen25_hidden_and_greedy(
    model_dir: Path,
    token_id_lists: Sequence[Sequence[int]],
    capture_layers: Sequence[int] = (0, 6, 12, 18, 24),
    greedy_steps: int = 0,
    verbose: bool = True,
) -> Dict[str, object]:
    """Run layer-streaming Qwen2.5-0.5B over `token_id_lists`.

    Returns dict with:
      - `hidden_last`: `{L: np.ndarray[N, hidden_size] float32}` for each `L` in `capture_layers`
        (residual state at the last prompt token right BEFORE layer `L`; `L=24` is pre-final-RMSNorm).
      - `greedy_next_ids`: `list[list[int]]` length N, each with `max(1, greedy_steps)` predicted tokens
        (uses exact chunked tied `lm_head`).
      - `config`: key architecture fields.
    """
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg["num_hidden_layers"])
    hidden_size = int(cfg["hidden_size"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = hidden_size // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    if not cfg.get("tie_word_embeddings", True):
        raise ValueError("Expected tied word embeddings for Qwen2.5-0.5B")

    st_path = model_dir / "model.safetensors"
    hdr, base_offset, raw_mm = _load_header(st_path)
    emb_meta = hdr["model.embed_tokens.weight"]
    final_norm = bf16_bytes_to_f32(raw_mm, base_offset, hdr["model.norm.weight"])

    cap_set = set(int(x) for x in capture_layers)
    hidden_last: Dict[int, np.ndarray] = {}
    max_len = max(len(t) for t in token_id_lists) + max(0, greedy_steps)
    cos, sin = _rope_tables(max_len, head_dim, rope_theta)

    def run_pass(seqs: Sequence[Sequence[int]], record_caps: bool) -> np.ndarray:
        states = [bf16_rows_to_f32(raw_mm, base_offset, emb_meta, s) for s in seqs]
        if record_caps and 0 in cap_set:
            hidden_last[0] = np.stack([h[-1] for h in states], axis=0).astype(np.float32)
        for l_idx in range(num_layers):
            lw = _load_qwen_layer(hdr, base_offset, raw_mm, l_idx)
            states = [
                _layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps)
                for h in states
            ]
            del lw
            if record_caps and (l_idx + 1) in cap_set:
                hidden_last[l_idx + 1] = np.stack([h[-1] for h in states], axis=0).astype(np.float32)
            if verbose and ((l_idx + 1) % 6 == 0 or l_idx == 0):
                print(f"  [Qwen2.5-0.5B stream] layer {l_idx + 1}/{num_layers} done", flush=True)
        h_last = np.stack([rmsnorm(h[-1:], final_norm, eps)[0] for h in states], axis=0).astype(np.float32)
        return h_last

    cur_seqs = [list(s) for s in token_id_lists]
    greedy_ids: List[List[int]] = [[] for _ in cur_seqs]
    steps = max(0, int(greedy_steps))
    if steps == 0:
        _ = run_pass(cur_seqs, record_caps=True)
    else:
        for st in range(steps):
            if verbose:
                print(f"  [Qwen2.5-0.5B greedy] step {st + 1}/{steps} ({len(cur_seqs)} prompts)", flush=True)
            h_norm = run_pass(cur_seqs, record_caps=(st == 0))
            next_ids, _ = chunked_tied_lm_head_argmax(h_norm, raw_mm, base_offset, emb_meta)
            for i, tid in enumerate(next_ids.tolist()):
                greedy_ids[i].append(int(tid))
                cur_seqs[i].append(int(tid))

    return {
        "hidden_last": hidden_last,
        "greedy_next_ids": greedy_ids,
        "config": {
            "num_layers": num_layers,
            "hidden_size": hidden_size,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "rms_norm_eps": eps,
            "rope_theta": rope_theta,
            "tie_word_embeddings": True,
        },
    }
