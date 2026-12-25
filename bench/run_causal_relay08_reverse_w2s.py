#!/usr/bin/env python3
"""CAUSAL-RELAY-08 (C31): Weak-to-strong reverse cross-family latent relay (SmolLM2-135M -> Qwen2.5-0.5B).

Reverses the entire CAUSAL-RELAY-04..07 direction (from 494M->135M to 135M->494M, 3.7x larger receiver)
with ZERO new Hugging Face downloads, testing bidirectional universality on the exact same frozen splits:
  - `relay-contextual-audit-v2` (64 train / 64 held-out minimal pairs)
  - `relay-oot-paraphrase-v1` (24 passive-voice / paraphrase pairs)
  - `relay-neutral-align-v1` (128 neutral sentences, 1,424 fit / 204 val byte-exact pairs, 0 overlap)
  - `W_lex_v5_rev` (3,955 clean shared words, semi-orthogonal `S -> Q` [576, 896], `W W^T = I_576`)

Pre-registered confirmatory hypotheses (evaluated strictly at FIXED endpoint `ep=8`, 5 fresh seeds
`11101..11105`, Holm-adjusted sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 positive seeds,
matching C28 thresholds 0.50/0.50/0.25 and C30 threshold 0.15 without post-hoc tuning):
  - H1: `Delta_sym(L24_rev_wlex_kl) > 0.50 nats`
  - H2: `logP(L24_rev_wlex_kl) - logP(L24_rev_wlex_nosnd) > 0.50 nats`
  - H3: `Delta_sym_OOT(L24_rev_wlex_kl) > 0.25 nats`
  - H4: `logP(L24_rev_hybrid_kl) - logP(L24_rev_wlex_kl) > 0.15 nats`

Exploratory diagnostics (explicitly labeled):
  - Reverse 3x8 zero-shot phase diagram (`SmolLM2 L18/L24/L30 -> Qwen L0,12,16,18,20,22,23,24`)
  - Reverse `R^2` proxy-trap replication (`L24_rev_wctx_ridge_kl` vs `L24_rev_wlex_kl` and `wctx_orth`)
  - Reverse `DualBasis` `Delta_sym` trade-off (`L24_rev_hybrid_kl` vs `L24_rev_wlex_kl`, `+1` `logit_gamma`)
  - 4-layer Qwen2 adaptation depth point (`L20_rev_wlex_kl`, exact GQA + QKV-bias + RoPE backprop)
  - `SmolLM2-135M` tied-`lm_head` sender ceiling, `Qwen2.5-0.5B` `B0` oracle text, and reverse
    `SparseProb_K` Pareto frontier (`K in {1,2,5,16,64}`, `39,234` shared exact byte tokens).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"
SPLITS_DIR = BENCH_DIR / "splits"
ASSETS_DIR = HUB_ROOT / "assets"

def _sibling_repo(env_var: str, name: str, url: str) -> Path:
    raw = os.environ.get(env_var)
    repo = Path(raw).expanduser().resolve() if raw else Path(__file__).resolve().parents[2] / name
    if not repo.is_dir():
        raise FileNotFoundError(
            f"Missing sibling repo '{name}' at {repo}. "
            f"Clone {url} or set {env_var}=/path/to/{name}."
        )
    return repo

JKO_PY = _sibling_repo("NEURALESE_JKO_DIR", "jko-neuralese", "https://github.com/song-nguyet/jko-neuralese.git") / "python"
for p in (BENCH_DIR, JKO_PY):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from causal_relay_stats import (  # noqa: E402
    canonical_json_sha256,
    derive_stream_rng,
    derive_stream_seed,
    evaluate_decision_rule,
    file_sha256,
    holm_adjust,
    sign_flip_pvalue,
    student_t_ci95,
    symmetric_swap_contrast,
    write_strict_json,
)
from full_30layer_latent_cot_benchmark import (  # noqa: E402
    ExactBPETokenizer,
    SmolLM2Full30LayerEngine,
    ensure_cached,
)
from qwen25_streaming import (  # noqa: E402
    _layer_forward_single,
    _load_header,
    _load_qwen_layer,
    _rope_tables,
    bf16_bytes_to_f32,
    bf16_rows_to_f32,
    rmsnorm,
    rotate_half,
)
from run_causal_relay02 import (  # noqa: E402
    EXPECTED_SPLIT_SHA,
    FAMILIES,
    QWEN_DIR,
    TMP_ROOT,
    eval_logits_stats,
    orth_procrustes,
    stratified_bootstrap_ci95_fams,
)
from run_causal_relay03 import BRIDGE_CACHE_DIR, unit_rows  # noqa: E402
from run_causal_relay04_stitching import EXPECTED_OOT_SHA, OOT_FAMILIES, rmsnorm_bwd  # noqa: E402
from run_causal_relay05_l24_lowrank import (  # noqa: E402
    BATCH_SIZE,
    FIXED_EPOCHS,
    GATE_CLAMP,
    KL_BETA,
    LOG_S_CLAMP,
    LORA_LR_END,
    LORA_LR_START,
    LORA_RANK,
    LORA_SCALE,
    LORA_WD,
    LoRAStitcher,
    cosine_lr,
)
from run_causal_relay06_residual_stitch import (  # noqa: E402
    EXPECTED_NEUTRAL_SHA,
    QWEN_NEUTRAL_NPZ,
    RIDGE_MULT_GRID,
    ManifoldLoRAStitcher,
    r2_and_cosine,
)
from run_causal_relay07_dualbasis_and_ceiling import DualBasisLoRAStitcher  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402
from train_cross_family_safetensors_bridge import l2_norm  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_08_cache"
CKPT_DIR = TMP_ROOT / "causal_relay_08_ckpt"
SMOLLM_CAPS_NPZ = CACHE_DIR / "smollm2_oracle_caps.npz"
QWEN_RECV_NPZ = CACHE_DIR / "qwen_recv_bounds.npz"
QWEN_B0_NPZ = CACHE_DIR / "qwen_b0_oracle.npz"
SMOLLM_LM_NPZ = CACHE_DIR / "smollm2_lm_head_stats.npz"
SMOLLM_LM_META = CACHE_DIR / "smollm2_lm_head_meta.json"
WCTX_REV_NPZ = CACHE_DIR / "w_ctx_rev_maps.npz"
WCTX_REV_META = CACHE_DIR / "w_ctx_rev_meta.json"
QWEN_EMB_F32_BIN = CACHE_DIR / "qwen_emb_f32.bin"
GRAD_META_JSON = CACHE_DIR / "grad_checks_meta.json"

SEEDS = [11101, 11102, 11103, 11104, 11105]
SRC_LAYERS = (18, 24, 30)
DST_LAYERS = (0, 12, 16, 18, 20, 22, 23, 24)
K_GRID = (1, 2, 5, 16, 64)
THRESHOLDS = {"H1": 0.50, "H2": 0.50, "H3": 0.25, "H4": 0.15}
QWEN_VOCAB = 151936
QWEN_DIM = 896

# (arm_name, dst_layer, kind, zero_sender)
ARM_SPECS: List[Tuple[str, int, str, bool]] = [
    ("L24_rev_wlex_kl", 24, "wlex", False),
    ("L24_rev_wlex_nosnd", 24, "wlex", True),
    ("L24_rev_hybrid_kl", 24, "hybrid", False),
    ("L24_rev_wctx_ridge_kl", 24, "ridge", False),
    ("L24_rev_wctx_orth_kl", 24, "orth", False),
    ("L20_rev_wlex_kl", 20, "wlex", False),
]


def load_qwen_emb_f32_mmap(create_if_missing: bool = False) -> np.memmap:
    """Memory-safe [151936, 896] float32 memmap of Qwen2.5-0.5B tied embeddings (544 MB on disk, ~0 RSS)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    n_bytes = QWEN_VOCAB * QWEN_DIM * 4
    if QWEN_EMB_F32_BIN.exists() and QWEN_EMB_F32_BIN.stat().st_size == n_bytes:
        return np.memmap(QWEN_EMB_F32_BIN, dtype=np.float32, mode="r", shape=(QWEN_VOCAB, QWEN_DIM))
    if not create_if_missing:
        raise FileNotFoundError(f"Missing {QWEN_EMB_F32_BIN}; run --extract first.")
    hdr, base_offset, raw_mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    s, e = emb_meta["data_offsets"]
    V, D = (int(x) for x in emb_meta["shape"])
    assert (V, D) == (QWEN_VOCAB, QWEN_DIM)
    u16 = raw_mm[base_offset + int(s) : base_offset + int(e)].view(np.uint16).reshape(V, D)
    mm_out = np.memmap(QWEN_EMB_F32_BIN, dtype=np.float32, mode="w+", shape=(V, D))
    for r0 in range(0, V, 16384):
        r1 = min(V, r0 + 16384)
        mm_out[r0:r1] = (u16[r0:r1].astype(np.uint32) << 16).view(np.float32)
    mm_out.flush()
    del mm_out
    return np.memmap(QWEN_EMB_F32_BIN, dtype=np.float32, mode="r", shape=(V, D))


def build_leak_free_w_lex_v5_rev(v2: Mapping[str, Any], oot: Mapping[str, Any]) -> Tuple[np.ndarray, int, List[str]]:
    """Strict semi-orthogonal SVD Procrustes S->Q ([576, 896], W W^T = I_576) excluding ALL v2 & OOT words."""
    matched = json.loads((BRIDGE_CACHE_DIR / "matched3_16384.json").read_text(encoding="utf-8"))
    q_all = np.load(BRIDGE_CACHE_DIR / "qwen25_05b_emb_16384.npy").astype(np.float64)
    s_all = np.load(BRIDGE_CACHE_DIR / "smollm2_135m_emb_16384.npy").astype(np.float64)
    excluded = set()
    for t in v2["heldout_tasks"]:
        for k in ("content_anchor", "target", "alt_target"):
            excluded.add(t[k].strip().lower())
    oot_excluded = set()
    for t in oot["tasks"]:
        for k in ("target", "alt_target"):
            w = t[k].strip().lower()
            if w not in excluded:
                oot_excluded.add(w)
            excluded.add(w)
    mwords = {m[0].strip().lower() for m in matched}
    newly_removed = sorted(oot_excluded & mwords)
    clean_rows = [m for m in matched if m[0].strip().lower() not in excluded]
    S = l2_norm(s_all[[m[3] for m in clean_rows]])
    Q = l2_norm(q_all[[m[1] for m in clean_rows]])
    W_rev = orth_procrustes(S, Q)  # [576, 896]
    err_orth = float(np.max(np.abs(W_rev.astype(np.float64) @ W_rev.astype(np.float64).T - np.eye(576))))
    assert err_orth < 1e-4, f"W_rev semi-orthogonality error too large: {err_orth}"
    return W_rev, len(clean_rows), newly_removed


class QwenReceiverEngine:
    """Lightweight Qwen2.5-0.5B receiver holding ONLY tail layers (L20..L23) + final norm + F32 emb memmap."""

    def __init__(self, tail_start: int = 20, emb_f32: Optional[np.memmap] = None) -> None:
        cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
        self.num_layers = int(cfg["num_hidden_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.eps = float(cfg["rms_norm_eps"])
        self.rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
        self.tail_start = int(tail_start)
        hdr, bo, raw_mm = _load_header(QWEN_DIR / "model.safetensors")
        self.final_norm = bf16_bytes_to_f32(raw_mm, bo, hdr["model.norm.weight"])
        self.layers: Dict[int, Dict[str, np.ndarray]] = {}
        for l_idx in range(self.tail_start, self.num_layers):
            self.layers[l_idx] = _load_qwen_layer(hdr, bo, raw_mm, l_idx)
        self.cos_cache, self.sin_cache = _rope_tables(128, self.head_dim, self.rope_theta)
        self.emb_f32 = emb_f32 if emb_f32 is not None else load_qwen_emb_f32_mmap(create_if_missing=False)

    def lm_head_batch_logits(self, hn_batch: np.ndarray, chunk_rows: int = 16384) -> np.ndarray:
        """Exact [B, 151936] logits via chunked memmap matmul."""
        b = hn_batch.shape[0]
        out = np.empty((b, QWEN_VOCAB), dtype=np.float32)
        for r0 in range(0, QWEN_VOCAB, chunk_rows):
            r1 = min(QWEN_VOCAB, r0 + chunk_rows)
            out[:, r0:r1] = hn_batch @ self.emb_f32[r0:r1].T
        return out

    def lm_head_batch_dh(self, d_logits_batch: np.ndarray, chunk_rows: int = 16384) -> np.ndarray:
        """Exact [B, 896] gradient w.r.t. final normalized hidden state."""
        b = d_logits_batch.shape[0]
        dh = np.zeros((b, QWEN_DIM), dtype=np.float32)
        for r0 in range(0, QWEN_VOCAB, chunk_rows):
            r1 = min(QWEN_VOCAB, r0 + chunk_rows)
            dh += d_logits_batch[:, r0:r1] @ self.emb_f32[r0:r1]
        return dh

    def forward_last_batch_from_layer(self, h_list: Sequence[np.ndarray], start_layer: int) -> np.ndarray:
        """Forward from `start_layer` (tail_start..24) returning normalized last-token states [B, 896]."""
        hn_rows = []
        for h_init in h_list:
            h = h_init.astype(np.float32)
            for l_idx in range(start_layer, self.num_layers):
                h = _layer_forward_single(
                    h, self.layers[l_idx], self.cos_cache, self.sin_cache,
                    self.num_heads, self.num_kv_heads, self.head_dim, self.eps,
                )
            hn_rows.append(rmsnorm(h[-1:], self.final_norm, self.eps)[0])
        return np.stack(hn_rows, axis=0).astype(np.float32)

    def partial_fwd_bwd_batch_kl(
        self,
        h_list: Sequence[np.ndarray],
        start_layer: int,
        target_ids: Sequence[int],
        soft_priors: Optional[np.ndarray] = None,
        kl_beta: float = 0.0,
    ) -> Tuple[List[float], List[np.ndarray], List[np.ndarray]]:
        """Exact batched forward + analytical backward for Qwen2 tail (`start_layer`..24) with optional KL anchor."""
        b = len(h_list)
        scale = np.float32(1.0 / math.sqrt(self.head_dim))
        use_kl = (kl_beta > 0.0) and (soft_priors is not None)

        item_caches = []
        h_last_rows = []
        hn_rows = []
        for h_init in h_list:
            h = h_init.astype(np.float32).copy()
            seq_len = h.shape[0]
            causal_mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)
            cos = self.cos_cache[:seq_len, None, :]
            sin = self.sin_cache[:seq_len, None, :]
            lcaches = []
            for l_idx in range(start_layer, self.num_layers):
                lw = self.layers[l_idx]
                xn = rmsnorm(h, lw["in_norm"], self.eps)
                q_raw = (xn @ lw["q"].T + lw["qb"]).reshape(seq_len, self.num_heads, self.head_dim)
                k_raw = (xn @ lw["k"].T + lw["kb"]).reshape(seq_len, self.num_kv_heads, self.head_dim)
                v_raw = (xn @ lw["v"].T + lw["vb"]).reshape(seq_len, self.num_kv_heads, self.head_dim)
                q_rope = q_raw * cos + rotate_half(q_raw) * sin
                k_rope = k_raw * cos + rotate_half(k_raw) * sin
                k_rep = np.repeat(k_rope, self.kv_groups, axis=1)
                v_rep = np.repeat(v_raw, self.kv_groups, axis=1)
                qt = np.transpose(q_rope, (1, 0, 2))
                kt = np.transpose(k_rep, (1, 2, 0))
                vt = np.transpose(v_rep, (1, 0, 2))
                scores = (qt @ kt) * scale + causal_mask[None, :, :]
                scores -= np.max(scores, axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs /= np.sum(probs, axis=-1, keepdims=True)
                ctx = probs @ vt
                attn_flat = np.transpose(ctx, (1, 0, 2)).reshape(seq_len, self.hidden_size)
                h_mid = h + (attn_flat @ lw["o"].T)

                mn = rmsnorm(h_mid, lw["post_norm"], self.eps)
                gate = mn @ lw["gate"].T
                g_clip = np.clip(gate, -40.0, 40.0)
                sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-g_clip))
                silu = gate * sig
                up = mn @ lw["up"].T
                h_out = h_mid + ((silu * up) @ lw["down"].T)
                lcaches.append((l_idx, h, xn, qt, kt, vt, probs, h_mid, mn, gate, sig, silu, up))
                h = h_out
            h_last = h[-1:]
            hn = rmsnorm(h_last, self.final_norm, self.eps)[0]
            h_last_rows.append(h_last)
            hn_rows.append(hn)
            item_caches.append((seq_len, cos, sin, lcaches))

        hn_mat = np.stack(hn_rows, axis=0).astype(np.float32)
        logits_mat = self.lm_head_batch_logits(hn_mat)

        losses: List[float] = []
        lps: List[np.ndarray] = []
        d_logits_mat = np.empty_like(logits_mat)
        for i in range(b):
            tid = int(target_ids[i])
            lp = log_softmax_f64(logits_mat[i])
            p = np.exp(lp).astype(np.float32)
            ce = float(-lp[tid])
            if use_kl:
                assert soft_priors is not None
                p0_f32 = soft_priors[i]
                p0 = p0_f32.astype(np.float64)
                pos = p0 > 1e-30
                kl = float(np.sum(p0[pos] * (np.log(p0[pos]) - lp[pos])))
                losses.append((1.0 - kl_beta) * ce + kl_beta * kl)
                dl = p - np.float32(kl_beta) * p0_f32
                dl[tid] -= np.float32(1.0 - kl_beta)
            else:
                losses.append(ce)
                dl = p.copy()
                dl[tid] -= np.float32(1.0)
            d_logits_mat[i] = dl
            lps.append(lp)

        dh_norm_mat = self.lm_head_batch_dh(d_logits_mat)
        dh_inits: List[np.ndarray] = []
        for i in range(b):
            seq_len, cos, sin, lcaches = item_caches[i]
            dh_last = rmsnorm_bwd(h_last_rows[i], self.final_norm, dh_norm_mat[i : i + 1], self.eps)[0]
            dh = np.zeros((seq_len, self.hidden_size), dtype=np.float32)
            dh[-1] = dh_last
            for l_idx, h_in, _xn, qt, kt, vt, probs, h_mid, _mn, gate, sig, silu, up in reversed(lcaches):
                lw = self.layers[l_idx]
                d_act = dh @ lw["down"]
                d_silu = d_act * up
                d_up = d_act * silu
                d_gate = d_silu * (sig * (np.float32(1.0) + gate * (np.float32(1.0) - sig)))
                d_mn = (d_gate @ lw["gate"]) + (d_up @ lw["up"])
                dh = dh + rmsnorm_bwd(h_mid, lw["post_norm"], d_mn, self.eps)

                d_attn_flat = dh @ lw["o"]
                d_ctx = np.transpose(d_attn_flat.reshape(seq_len, self.num_heads, self.head_dim), (1, 0, 2))
                d_probs = d_ctx @ np.transpose(vt, (0, 2, 1))
                d_vt = np.transpose(probs, (0, 2, 1)) @ d_ctx
                dot_p = np.sum(d_probs * probs, axis=-1, keepdims=True)
                d_scores = probs * (d_probs - dot_p) * scale
                d_qt = d_scores @ np.transpose(kt, (0, 2, 1))
                d_kt = np.transpose(d_scores, (0, 2, 1)) @ qt

                d_q_rope = np.transpose(d_qt, (1, 0, 2))
                d_k_rep = np.transpose(d_kt, (1, 0, 2))  # Exact adjoint verified in C28
                d_v_rep = np.transpose(d_vt, (1, 0, 2))
                d_k_rope = d_k_rep.reshape(seq_len, self.num_kv_heads, self.kv_groups, self.head_dim).sum(axis=2)
                d_v_raw = d_v_rep.reshape(seq_len, self.num_kv_heads, self.kv_groups, self.head_dim).sum(axis=2)

                d_q_raw = d_q_rope * cos - rotate_half(d_q_rope * sin)
                d_k_raw = d_k_rope * cos - rotate_half(d_k_rope * sin)
                d_xn = (
                    d_q_raw.reshape(seq_len, -1) @ lw["q"]
                    + d_k_raw.reshape(seq_len, -1) @ lw["k"]
                    + d_v_raw.reshape(seq_len, -1) @ lw["v"]
                )
                dh = dh + rmsnorm_bwd(h_in, lw["in_norm"], d_xn, self.eps)
            dh_inits.append(dh[-1])
        return losses, lps, dh_inits


def _build_shared_vocab_map(s_tok: ExactBPETokenizer, q_tok: ExactBPETokenizer) -> Tuple[np.ndarray, np.ndarray]:
    """Exact byte-string intersection between SmolLM2 (49,152) and Qwen2.5 (151,936)."""
    q_map: Dict[str, int] = {}
    for j in range(QWEN_VOCAB):
        txt = q_tok.decode_token(j)
        if txt and txt not in q_map:
            q_map[txt] = j
    ss, qq = [], []
    for i in range(len(s_tok.vocab)):
        txt = s_tok.decode_token(i)
        if txt in q_map:
            ss.append(i)
            qq.append(q_map[txt])
    return np.asarray(ss, dtype=np.int64), np.asarray(qq, dtype=np.int64)


def _compute_smollm2_lm_stats(
    s_eng: SmolLM2Full30LayerEngine,
    h_raw: np.ndarray,
    tasks: Sequence[dict],
    pairs: Sequence[Sequence[str]],
    s_tok: ExactBPETokenizer,
    s_to_q_s: np.ndarray,
    s_to_q_q: np.ndarray,
    fams: Sequence[str],
    top_k: int = 64,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    vocab_sz = len(s_tok.vocab)
    shared_mask = np.zeros((vocab_sz,), dtype=bool)
    shared_s_to_q = np.full((vocab_sz,), -1, dtype=np.int64)
    shared_mask[s_to_q_s] = True
    shared_s_to_q[s_to_q_s] = s_to_q_q
    n = len(tasks)
    t_ids = [int(s_tok.encode(" " + t["target"])[0]) for t in tasks]
    a_ids = [int(s_tok.encode(" " + t["alt_target"])[0]) for t in tasks]
    g_top_ids = np.zeros((n, top_k), dtype=np.int64)
    g_top_lp = np.zeros((n, top_k), dtype=np.float32)
    s_top_qids = np.zeros((n, top_k), dtype=np.int64)
    s_top_lp = np.zeros((n, top_k), dtype=np.float32)
    tgt_lp = np.zeros((n,), dtype=np.float64)
    alt_lp = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        hn = s_eng._rmsnorm(h_raw[i : i + 1], s_eng.final_norm, s_eng.eps)[0]
        lg = s_eng.embed_tokens @ hn
        lp = log_softmax_f64(lg)
        tgt_lp[i] = lp[t_ids[i]]
        alt_lp[i] = lp[a_ids[i]]
        idx_g = np.argpartition(-lp, top_k)[:top_k]
        idx_g = idx_g[np.argsort(-lp[idx_g])]
        g_top_ids[i] = idx_g
        g_top_lp[i] = lp[idx_g].astype(np.float32)
        lp_sh = np.where(shared_mask, lp, -1e9)
        idx_s = np.argpartition(-lp_sh, top_k)[:top_k]
        idx_s = idx_s[np.argsort(-lp_sh[idx_s])]
        s_top_qids[i] = shared_s_to_q[idx_s]
        s_top_lp[i] = lp[idx_s].astype(np.float32)

    id_to_idx = {t["id"]: i for i, t in enumerate(tasks)}
    pm = {a: b for a, b in pairs} | {b: a for a, b in pairs}
    t1 = sum(1 for i, tid in enumerate(t_ids) if int(g_top_ids[i, 0]) == tid)
    t5 = sum(1 for i, tid in enumerate(t_ids) if tid in set(g_top_ids[i, :5].tolist()))
    t16 = sum(1 for i, tid in enumerate(t_ids) if tid in set(g_top_ids[i, :16].tolist()))
    t64 = sum(1 for i, tid in enumerate(t_ids) if tid in set(g_top_ids[i, :64].tolist()))
    bin_ok = sum(1 for i in range(n) if tgt_lp[i] > alt_lp[i])
    ds_list = [
        symmetric_swap_contrast(tgt_lp[i], alt_lp[i], tgt_lp[id_to_idx[pm[t["id"]]]], alt_lp[id_to_idx[pm[t["id"]]]])
        for i, t in enumerate(tasks)
    ]
    pf = {}
    for f in fams:
        idxs = [i for i, t in enumerate(tasks) if t["family"] == f]
        pf[f] = {
            "top1_pct": round(100.0 * sum(1 for i in idxs if int(g_top_ids[i, 0]) == t_ids[i]) / len(idxs), 2),
            "top5_pct": round(100.0 * sum(1 for i in idxs if t_ids[i] in set(g_top_ids[i, :5].tolist())) / len(idxs), 2),
            "bin_acc_pct": round(100.0 * sum(1 for i in idxs if tgt_lp[i] > alt_lp[i]) / len(idxs), 2),
            "logp": round(float(np.mean([tgt_lp[i] for i in idxs])), 3),
            "delta_sym": round(float(np.mean([ds_list[i] for i in idxs])), 3),
        }
    meta = {
        "n": n,
        "top1_pct": round(t1 * 100.0 / n, 4),
        "top5_pct": round(t5 * 100.0 / n, 4),
        "top16_pct": round(t16 * 100.0 / n, 4),
        "top64_pct": round(t64 * 100.0 / n, 4),
        "binary_pair_acc_pct": round(bin_ok * 100.0 / n, 4),
        "mean_target_logp": round(float(np.mean(tgt_lp)), 5),
        "mean_delta_sym": round(float(np.mean(ds_list)), 5),
        "per_family": pf,
    }
    arrs = {
        "tgt_lp": tgt_lp.astype(np.float32),
        "alt_lp": alt_lp.astype(np.float32),
        "g_top_ids": g_top_ids,
        "g_top_lp": g_top_lp,
        "s_top_qids": s_top_qids,
        "s_top_lp": s_top_lp,
    }
    return arrs, meta


def _extract_qwen_bounds_streaming(
    seqs: Sequence[Sequence[int]],
    capture_layers: Sequence[int],
    return_final_norm: bool = False,
) -> Tuple[Dict[int, List[np.ndarray]], Optional[np.ndarray]]:
    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg["num_hidden_layers"])
    hidden_size = int(cfg["hidden_size"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = hidden_size // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    hdr, bo, raw_mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    max_len = max(len(s) for s in seqs)
    cos, sin = _rope_tables(max_len, head_dim, rope_theta)
    cap_set = set(capture_layers)
    caps: Dict[int, List[np.ndarray]] = {}
    states = [bf16_rows_to_f32(raw_mm, bo, emb_meta, s) for s in seqs]
    if 0 in cap_set:
        caps[0] = [h.copy() for h in states]
    for l_idx in range(num_layers):
        lw = _load_qwen_layer(hdr, bo, raw_mm, l_idx)
        states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in states]
        del lw
        if (l_idx + 1) in cap_set:
            caps[l_idx + 1] = [h.copy() for h in states]
        if (l_idx + 1) % 8 == 0 or l_idx == 0:
            print(f"    [Qwen recv stream] L{l_idx + 1}/{num_layers}", flush=True)
    h_fn = None
    if return_final_norm:
        fn = bf16_bytes_to_f32(raw_mm, bo, hdr["model.norm.weight"])
        h_fn = np.stack([rmsnorm(h[-1:], fn, eps)[0] for h in states], axis=0).astype(np.float32)
    return caps, h_fn


def _pack_bounds(caps: Mapping[int, List[np.ndarray]], prefix: str) -> Dict[str, np.ndarray]:
    """Pack variable-length sequences cleanly as padded arrays + lengths."""
    out: Dict[str, np.ndarray] = {}
    lens = np.asarray([a.shape[0] for a in next(iter(caps.values()))], dtype=np.int32)
    max_l = int(lens.max())
    d = int(next(iter(caps.values()))[0].shape[1])
    out[f"{prefix}_lens"] = lens
    for ld, lst in caps.items():
        pad = np.zeros((len(lst), max_l, d), dtype=np.float32)
        for i, a in enumerate(lst):
            pad[i, : a.shape[0]] = a
        out[f"{prefix}_L{ld}"] = pad
    return out


def _unpack_bounds(npz: Mapping[str, np.ndarray], prefix: str, layers: Sequence[int]) -> List[Dict[int, np.ndarray]]:
    lens = npz[f"{prefix}_lens"]
    out: List[Dict[int, np.ndarray]] = []
    for i, ln in enumerate(lens.tolist()):
        out.append({ld: npz[f"{prefix}_L{ld}"][i, :ln].astype(np.float32) for ld in layers})
    return out


def cmd_extract() -> int:
    """Phase A: build all caches, reverse neutral alignment maps, and run grad checks (ZERO ho/oot peeking!)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA

    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    s_to_q_s, s_to_q_q = _build_shared_vocab_map(s_tok, q_tok)
    print(f"[1/5] Shared exact-byte vocab: {len(s_to_q_s)} / {len(s_tok.vocab)} SmolLM2 tokens", flush=True)

    # 1. Build temporary F32 memmap for fast exact Qwen lm_head
    print(f"[2/5] Preparing F32 memmap {QWEN_EMB_F32_BIN.name} (544 MB on disk, ~0 heap RSS)...", flush=True)
    emb_f32 = load_qwen_emb_f32_mmap(create_if_missing=True)

    # 2. Extract SmolLM2-135M oracle_text states (L18, L24, L30) + neutral L30 + SmolLM2 lm_head stats
    print("[3/5] Extracting SmolLM2-135M sender oracle states + neutral L30 + lm_head stats...", flush=True)
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    sc_arrs: Dict[str, np.ndarray] = {}
    for tag, tasks in (("tr", v2["train_tasks"]), ("ho", v2["heldout_tasks"]), ("oot", oot["tasks"])):
        by_l: Dict[int, List[np.ndarray]] = {ld: [] for ld in SRC_LAYERS}
        for t in tasks:
            ids = s_tok.encode(t["oracle_text"])
            emb = s_eng.embed_tokens[ids].astype(np.float32)
            _, _, bnds = forward_hooked(s_eng, emb, capture_boundaries=True)
            for ld in SRC_LAYERS:
                by_l[ld].append(bnds[ld][-1])
        for ld in SRC_LAYERS:
            sc_arrs[f"{tag}_L{ld}"] = np.stack(by_l[ld], axis=0).astype(np.float32)
    np.savez(SMOLLM_CAPS_NPZ, **sc_arrs)

    lm_arrs: Dict[str, np.ndarray] = {}
    lm_meta: Dict[str, Any] = {"shared_vocab_count": int(len(s_to_q_s)), "qwen_vocab_size": QWEN_VOCAB, "splits": {}}
    for tag, h_raw, tasks, pairs, fams in (
        ("ho", sc_arrs["ho_L30"], v2["heldout_tasks"], v2["heldout_pairs"], FAMILIES),
        ("oot", sc_arrs["oot_L30"], oot["tasks"], oot["pairs"], OOT_FAMILIES),
    ):
        st_a, st_m = _compute_smollm2_lm_stats(s_eng, h_raw, tasks, pairs, s_tok, s_to_q_s, s_to_q_q, fams)
        for k, v in st_a.items():
            lm_arrs[f"{tag}_{k}"] = v
        lm_meta["splits"][tag] = st_m
    np.savez(SMOLLM_LM_NPZ, **lm_arrs)
    write_strict_json(SMOLLM_LM_META, lm_meta)

    # Neutral corpus SmolLM2 L30 aligned against existing cached Qwen2.5 L24 (`qwen_neutral_L24.npz`)
    S_fit_rows, S_val_rows = [], []
    for r in neu["sentences"]:
        ids = s_tok.encode(r["text"])
        assert len(ids) == r["s_len"], r["id"]
        emb = s_eng.embed_tokens[ids].astype(np.float32)
        _, _, bnds = forward_hooked(s_eng, emb, capture_boundaries=True)
        dst = S_fit_rows if r["split"] == "fit" else S_val_rows
        for _qp, sp in r["aligned_pairs"]:
            dst.append(bnds[30][int(sp)])
    Sf = np.stack(S_fit_rows, axis=0).astype(np.float64)
    Sv = np.stack(S_val_rows, axis=0).astype(np.float64)
    qn = np.load(QWEN_NEUTRAL_NPZ)
    Qf = qn["Q_fit"].astype(np.float64)
    Qv = qn["Q_val"].astype(np.float64)
    assert Sf.shape[0] == Qf.shape[0] and Sv.shape[0] == Qv.shape[0]

    mu_S = Sf.mean(0, keepdims=True)
    mu_Q = Qf.mean(0, keepdims=True)
    Sfc, Svc = Sf - mu_S, Sv - mu_S
    Qfc, Qvc = Qf - mu_Q, Qv - mu_Q
    c_S = float(np.median(np.linalg.norm(Sfc, axis=1)))
    rms_S = float(np.sqrt(np.mean(np.sum(Sfc * Sfc, axis=1))))
    rms_Q = float(np.sqrt(np.mean(np.sum(Qfc * Qfc, axis=1))))
    W_orth_rev = orth_procrustes(Sfc, Qfc)  # [576, 896]
    s_orth = rms_Q / (rms_S + 1e-12)
    r2_orth, cos_orth = r2_and_cosine(Qvc, Svc @ (s_orth * W_orth_rev))
    _, cos_orth_full = r2_and_cosine(Qv, mu_Q + Svc @ (s_orth * W_orth_rev))

    XtX = Sfc.T @ Sfc
    XtY = Sfc.T @ Qfc
    mean_var = float(np.trace(XtX) / Sfc.shape[1])
    I_s = np.eye(Sfc.shape[1], dtype=np.float64)
    best_r2, best_mult, best_W = -1e9, RIDGE_MULT_GRID[0], None
    grid_log = []
    for mult in RIDGE_MULT_GRID:
        W_cand = np.linalg.solve(XtX + (mult * mean_var) * I_s, XtY)
        r2_c, cos_c = r2_and_cosine(Qvc, Svc @ W_cand)
        grid_log.append({"mult": mult, "val_r2_centered": round(r2_c, 5), "val_cos_centered": round(cos_c, 5)})
        if r2_c > best_r2:
            best_r2, best_mult, best_W = r2_c, mult, W_cand
    assert best_W is not None
    r2_ridge, cos_ridge = r2_and_cosine(Qvc, Svc @ best_W)
    _, cos_ridge_full = r2_and_cosine(Qv, mu_Q + Svc @ best_W)
    np.savez(
        WCTX_REV_NPZ,
        mu_S_L30=mu_S[0].astype(np.float32),
        mu_Q_L24=mu_Q[0].astype(np.float32),
        c_S=np.array([c_S], dtype=np.float32),
        rms_S=np.array([rms_S], dtype=np.float32),
        rms_Q=np.array([rms_Q], dtype=np.float32),
        W_orth_rev=(s_orth * W_orth_rev).astype(np.float32),
        W_ridge_rev=best_W.astype(np.float32),
    )
    wctx_meta = {
        "corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "n_fit_pairs": int(Sf.shape[0]),
        "n_val_pairs": int(Sv.shape[0]),
        "c_S_med_norm": round(c_S, 4),
        "rms_S": round(rms_S, 4),
        "rms_Q": round(rms_Q, 4),
        "s_orth": round(s_orth, 4),
        "orth_val_r2_centered": round(r2_orth, 5),
        "orth_val_cos_centered": round(cos_orth, 5),
        "orth_val_cos_with_mean": round(cos_orth_full, 5),
        "ridge_best_mult": best_mult,
        "ridge_val_r2_centered": round(r2_ridge, 5),
        "ridge_val_cos_centered": round(cos_ridge, 5),
        "ridge_val_cos_with_mean": round(cos_ridge_full, 5),
        "ridge_grid": grid_log,
    }
    write_strict_json(WCTX_REV_META, wctx_meta)
    print(
        f"  Neutral rev S_L30->Q_L24: orth R2={r2_orth:+.3f} cos_c={cos_orth:.3f} | "
        f"ridge(m={best_mult}) R2={r2_ridge:+.3f} cos_c={cos_ridge:.3f} cos_m={cos_ridge_full:.3f}",
        flush=True,
    )
    del s_eng

    # 3. Extract Qwen2.5-0.5B receiver prompt boundaries + B0 oracle text final norms (single streaming pass!)
    print("[4/5] Streaming 24L Qwen2.5-0.5B receiver bounds & B0 oracle states...", flush=True)
    recv_all: List[List[int]] = []
    counts = []
    for tasks in (v2["train_tasks"], v2["heldout_tasks"], oot["tasks"]):
        counts.append(len(tasks))
        for t in tasks:
            recv_all.append(q_tok.encode(t["receiver_prefix"] + t["receiver_bridge"]))
    caps_all, _ = _extract_qwen_bounds_streaming(recv_all, DST_LAYERS, return_final_norm=False)
    packed: Dict[str, np.ndarray] = {}
    off = 0
    for tag, cnt in zip(("tr", "ho", "oot"), counts):
        sub = {ld: caps_all[ld][off : off + cnt] for ld in DST_LAYERS}
        packed.update(_pack_bounds(sub, tag))
        off += cnt
    np.savez(QWEN_RECV_NPZ, **packed)
    del caps_all

    # B0 oracle_text final normalized states for ho & oot (never print ho/oot accuracy during extract!)
    b0_seqs = [q_tok.encode(t["oracle_text"]) for t in v2["heldout_tasks"]] + [q_tok.encode(t["oracle_text"]) for t in oot["tasks"]]
    _, b0_hn = _extract_qwen_bounds_streaming(b0_seqs, (), return_final_norm=True)
    assert b0_hn is not None
    n_ho = len(v2["heldout_tasks"])
    np.savez(QWEN_B0_NPZ, ho_hn=b0_hn[:n_ho], oot_hn=b0_hn[n_ho:])

    # 4. Forward parity + finite-difference gradient checks on TR[0] ONLY (zero ho/oot peeking!)
    print("[5/5] Verifying Qwen2.5 partial_fwd_bwd_batch_kl parity & grad checks on tr[0]...", flush=True)
    W_lex_rev, n_clean, newly_rem = build_leak_free_w_lex_v5_rev(v2, oot)
    tr_bnds = _unpack_bounds(packed, "tr", (20, 24))
    q_eng = QwenReceiverEngine(tail_start=20, emb_f32=emb_f32)
    h20 = tr_bnds[0][20]
    h24 = tr_bnds[0][24]
    hn_from_20 = q_eng.forward_last_batch_from_layer([h20], 20)[0]
    hn_from_24 = q_eng.forward_last_batch_from_layer([h24], 24)[0]
    fwd_par = float(np.max(np.abs(hn_from_20 - hn_from_24)))
    print(f"  Fwd parity L20->L24 vs streaming L24: max|diff|={fwd_par:.3e}", flush=True)
    assert fwd_par < 1e-3, f"Qwen fwd parity failed: {fwd_par}"

    tid0 = int(q_tok.encode(" " + v2["train_tasks"][0]["target"])[0])
    grads_meta: Dict[str, Any] = {
        "w_lex_rev_clean_rows": n_clean,
        "w_lex_additional_oot_removed": newly_rem,
        "qwen_fwd_parity_L20_L24": round(fwd_par, 7),
        "checks": {},
    }
    # Check Qwen KL partial bwd at L24 and L20
    for st_l, h_s, eps_fd in ((24, h24, np.float32(0.5)), (20, h20, np.float32(0.25))):
        _, lps0, _ = q_eng.partial_fwd_bwd_batch_kl([h_s], st_l, [tid0])
        p0 = np.exp(lps0[0]).astype(np.float32)[None, :]
        rng = np.random.default_rng(11000 + st_l)
        u = rng.standard_normal(QWEN_DIM).astype(np.float32)
        u /= np.linalg.norm(u)
        hp0 = h_s.copy(); hp0[-1] += np.float32(4.0) * u
        _, _, g_list = q_eng.partial_fwd_bwd_batch_kl([hp0], st_l, [tid0], soft_priors=p0, kl_beta=KL_BETA)
        g_ana = g_list[0]
        hp = hp0.copy(); hp[-1] += eps_fd * u
        hm = hp0.copy(); hm[-1] -= eps_fd * u
        lp_p, _, _ = q_eng.partial_fwd_bwd_batch_kl([hp], st_l, [tid0], soft_priors=p0, kl_beta=KL_BETA)
        lp_m, _, _ = q_eng.partial_fwd_bwd_batch_kl([hm], st_l, [tid0], soft_priors=p0, kl_beta=KL_BETA)
        fd = (lp_p[0] - lp_m[0]) / (2.0 * float(eps_fd))
        an = float(np.dot(g_ana, u))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        grads_meta["checks"][f"qwen_kl_L{st_l}_rel_err"] = round(rel, 6)
        assert rel < 0.01, f"qwen_kl_L{st_l} failed: ana={an:.6f} fd={fd:.6f} rel={rel:.6f}"

    # Prepare tr[0] vectors
    mu_S_tr = sc_arrs["tr_L30"].mean(0, keepdims=True)
    x_lex0 = unit_rows(sc_arrs["tr_L30"] - mu_S_tr)[0]
    x_ctx0 = (sc_arrs["tr_L30"][0] - mu_S[0]).astype(np.float32)
    norm_20 = float(np.median([np.linalg.norm(b[20][-1]) for b in tr_bnds]))
    norm_24 = float(np.median([np.linalg.norm(b[24][-1]) for b in tr_bnds]))
    W_orth_f32 = (s_orth * W_orth_rev).astype(np.float32)
    norm_sc_24 = float(np.median(np.linalg.norm(sc_arrs["tr_L30"] - mu_S, axis=1)))

    # DualBasisLoRAStitcher @ L24
    _, lps0_24, _ = q_eng.partial_fwd_bwd_batch_kl([h24], 24, [tid0])
    p0_24 = np.exp(lps0_24[0]).astype(np.float32)[None, :]
    dnet = DualBasisLoRAStitcher(W_lex_rev, W_orth_f32, norm_dst=norm_24, seed=111)
    rng = np.random.default_rng(112)
    dnet.B = (rng.standard_normal(dnet.B.shape) * 0.05).astype(np.float32)
    hc = h24.copy(); hc[-1], dcache = dnet.forward(x_lex0, x_ctx0, h24[-1])
    _, _, dh = q_eng.partial_fwd_bwd_batch_kl([hc], 24, [tid0], soft_priors=p0_24, kl_beta=KL_BETA)
    dgrads = dnet.backward(dh[0], dcache)
    for pname, eps_p in (("g", 2e-2), ("log_s", 1e-2), ("logit_gamma", 2e-2), ("B", 5e-2), ("A", 5e-2)):
        arr = getattr(dnet, pname)
        dv = (dgrads[pname] / (np.linalg.norm(dgrads[pname]) + 1e-12)).astype(np.float32)
        orig = arr.copy()
        arr[:] = orig + np.float32(eps_p) * dv
        hp = h24.copy(); hp[-1], _ = dnet.forward(x_lex0, x_ctx0, h24[-1])
        lp_p, _, _ = q_eng.partial_fwd_bwd_batch_kl([hp], 24, [tid0], soft_priors=p0_24, kl_beta=KL_BETA)
        arr[:] = orig - np.float32(eps_p) * dv
        hm = h24.copy(); hm[-1], _ = dnet.forward(x_lex0, x_ctx0, h24[-1])
        lp_m, _, _ = q_eng.partial_fwd_bwd_batch_kl([hm], 24, [tid0], soft_priors=p0_24, kl_beta=KL_BETA)
        arr[:] = orig
        fd = (lp_p[0] - lp_m[0]) / (2.0 * eps_p)
        an = float(np.sum(dgrads[pname] * dv))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        grads_meta["checks"][f"hybrid_rev_{pname}_rel_err"] = round(rel, 6)
        assert rel < 0.01, f"hybrid_rev_{pname} failed: ana={an:.6f} fd={fd:.6f} rel={rel:.6f}"

    # LoRAStitcher @ L20 (4 real Qwen2 layers!)
    _, lps0_20, _ = q_eng.partial_fwd_bwd_batch_kl([h20], 20, [tid0])
    p0_20 = np.exp(lps0_20[0]).astype(np.float32)[None, :]
    lnet = LoRAStitcher(W_lex_rev, norm_dst=norm_20, seed=113, rank=LORA_RANK, scale=LORA_SCALE)
    lnet.B = (rng.standard_normal(lnet.B.shape) * 0.05).astype(np.float32)
    hc = h20.copy(); hc[-1], lcache = lnet.forward(x_lex0, h20[-1])
    _, _, dh = q_eng.partial_fwd_bwd_batch_kl([hc], 20, [tid0], soft_priors=p0_20, kl_beta=KL_BETA)
    lgrads = lnet.backward(dh[0], lcache)
    for pname, eps_p in (("g", 2e-2), ("log_s", 1e-2), ("B", 5e-2), ("A", 5e-2)):
        arr = getattr(lnet, pname)
        dv = (lgrads[pname] / (np.linalg.norm(lgrads[pname]) + 1e-12)).astype(np.float32)
        orig = arr.copy()
        arr[:] = orig + np.float32(eps_p) * dv
        hp = h20.copy(); hp[-1], _ = lnet.forward(x_lex0, h20[-1])
        lp_p, _, _ = q_eng.partial_fwd_bwd_batch_kl([hp], 20, [tid0], soft_priors=p0_20, kl_beta=KL_BETA)
        arr[:] = orig - np.float32(eps_p) * dv
        hm = h20.copy(); hm[-1], _ = lnet.forward(x_lex0, h20[-1])
        lp_m, _, _ = q_eng.partial_fwd_bwd_batch_kl([hm], 20, [tid0], soft_priors=p0_20, kl_beta=KL_BETA)
        arr[:] = orig
        fd = (lp_p[0] - lp_m[0]) / (2.0 * eps_p)
        an = float(np.sum(lgrads[pname] * dv))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        grads_meta["checks"][f"L20_lora_rev_{pname}_rel_err"] = round(rel, 6)
        assert rel < 0.01, f"L20_lora_rev_{pname} failed: ana={an:.6f} fd={fd:.6f} rel={rel:.6f}"

    # Timing probe on TR[:8] batch
    t_b = time.perf_counter()
    h_b24 = [tr_bnds[i][24] for i in range(8)]
    tids_b = [int(q_tok.encode(" " + v2["train_tasks"][i]["target"])[0]) for i in range(8)]
    q_eng.partial_fwd_bwd_batch_kl(h_b24, 24, tids_b)
    dt24 = time.perf_counter() - t_b
    t_b = time.perf_counter()
    h_b20 = [tr_bnds[i][20] for i in range(8)]
    q_eng.partial_fwd_bwd_batch_kl(h_b20, 20, tids_b)
    dt20 = time.perf_counter() - t_b
    grads_meta["timing_b8_L24_sec"] = round(dt24, 3)
    grads_meta["timing_b8_L20_sec"] = round(dt20, 3)
    grads_meta["extract_seconds"] = round(time.perf_counter() - t0, 2)
    write_strict_json(GRAD_META_JSON, grads_meta)
    print(f"  ALL {len(grads_meta['checks'])}/11 grad checks PASSED (<0.01): {grads_meta['checks']}", flush=True)
    print(f"  Timing B=8: L24={dt24:.3f}s | L20={dt20:.3f}s | Total extract={grads_meta['extract_seconds']:.1f}s", flush=True)
    return 0


def eval_rev_arm(
    q_eng: QwenReceiverEngine,
    net: Any,
    items: Sequence[dict],
    pm: Mapping[str, str],
    X_lex: np.ndarray,
    X_ctx: np.ndarray,
    bnds: Sequence[Dict[int, np.ndarray]],
    ld: int,
    kind: str,
    zero_s: bool,
) -> Dict[str, Any]:
    id_to_it = {it["id"]: it for it in items}
    xl_map = {it["id"]: (np.zeros_like(X_lex[i]) if zero_s else X_lex[i]) for i, it in enumerate(items)}
    xc_map = {it["id"]: (np.zeros_like(X_ctx[i]) if zero_s else X_ctx[i]) for i, it in enumerate(items)}
    hg_list, hd_list = [], []
    for i, it in enumerate(items):
        iid, pid = it["id"], pm[it["id"]]
        hg = bnds[i][ld].copy()
        hd = bnds[i][ld].copy()
        if kind == "hybrid":
            hg[-1], _ = net.forward(xl_map[iid], xc_map[iid], hg[-1])
            hd[-1], _ = net.forward(xl_map[pid], xc_map[pid], hd[-1])
        else:
            x_g = xc_map[iid] if kind in ("ridge", "orth") else xl_map[iid]
            x_d = xc_map[pid] if kind in ("ridge", "orth") else xl_map[pid]
            hg[-1], _ = net.forward(x_g, hg[-1])
            hd[-1], _ = net.forward(x_d, hd[-1])
        hg_list.append(hg)
        hd_list.append(hd)

    hn_g = q_eng.forward_last_batch_from_layer(hg_list, ld)
    hn_d = q_eng.forward_last_batch_from_layer(hd_list, ld)
    lg_g = q_eng.lm_head_batch_logits(hn_g)
    lg_d = q_eng.lm_head_batch_logits(hn_d)
    lp_g = {it["id"]: log_softmax_f64(lg_g[i]) for i, it in enumerate(items)}
    lp_d = {it["id"]: log_softmax_f64(lg_d[i]) for i, it in enumerate(items)}

    ds, glp = [], []
    pair_ok = sw = 0
    for it in items:
        iid, pid = it["id"], pm[it["id"]]
        yi, yp = it["target_id"], id_to_it[pid]["target_id"]
        ds.append(symmetric_swap_contrast(lp_g[iid][yi], lp_d[iid][yi], lp_g[pid][yp], lp_d[pid][yp]))
        glp.append(float(lp_g[iid][yi]))
        pair_ok += int(lp_g[iid][yi] > lp_g[iid][yp])
        sw += int(int(np.argmax(lp_g[iid])) != int(np.argmax(lp_d[iid])))
    st = eval_logits_stats([lp_g[it["id"]] for it in items], [it["target_id"] for it in items])
    return {
        **st,
        "binary_pair_acc_pct": round(pair_ok * 100.0 / len(items), 4),
        "answer_switch_rate_pct": round(sw * 100.0 / len(items), 4),
        "delta_sym": ds,
        "gold_target_logp": glp,
        "learned_alpha": round(float(1.0 / (1.0 + math.exp(-float(np.clip(net.g[0], -10.0, 10.0))))), 4),
        "learned_gamma": round(float(1.0 / (1.0 + math.exp(-float(np.clip(net.logit_gamma[0], -10.0, 10.0))))), 4) if kind == "hybrid" else 0.0,
    }


def compute_reverse_pareto(
    q_eng: QwenReceiverEngine,
    slm: Mapping[str, np.ndarray],
    items: Sequence[dict],
    pm: Mapping[str, str],
    bnds: Sequence[Dict[int, np.ndarray]],
    dst_norm_24: float,
) -> Dict[str, Any]:
    id_to_idx = {it["id"]: i for i, it in enumerate(items)}
    s_top_qids = slm["s_top_qids"]
    s_top_lp = slm["s_top_lp"]
    hn_recv = q_eng.forward_last_batch_from_layer([b[24] for b in bnds], 24)
    lg_recv = q_eng.lm_head_batch_logits(hn_recv)
    q_recv_p = [np.exp(log_softmax_f64(lg_recv[i])) for i in range(len(items))]

    prob_blend, emb_stitch = {}, {}
    for K in K_GRID:
        # 1. SparseProb_K blend in probability space (0.5 * p_Q_recv + 0.5 * p_S^(K))
        lps_g, lps_d, z_vecs = [], [], []
        for i in range(len(items)):
            ids_k = s_top_qids[i, :K]
            lpk = s_top_lp[i, :K].astype(np.float64)
            lpk -= np.max(lpk)
            pk = np.exp(lpk); pk /= np.sum(pk)
            q_full = np.zeros((QWEN_VOCAB,), dtype=np.float64)
            q_full[ids_k] = pk
            pmix = 0.5 * q_recv_p[i] + 0.5 * q_full
            lps_g.append(np.log(np.maximum(pmix, 1e-30)))
            ev = pk.astype(np.float32) @ np.asarray(q_eng.emb_f32[ids_k], dtype=np.float32)
            z_vecs.append(ev / (np.linalg.norm(ev) + 1e-8))
        for i, it in enumerate(items):
            p_i = id_to_idx[pm[it["id"]]]
            ids_k = s_top_qids[p_i, :K]
            lpk = s_top_lp[p_i, :K].astype(np.float64)
            lpk -= np.max(lpk)
            pk = np.exp(lpk); pk /= np.sum(pk)
            q_full = np.zeros((QWEN_VOCAB,), dtype=np.float64)
            q_full[ids_k] = pk
            pmix = 0.5 * q_recv_p[i] + 0.5 * q_full
            lps_d.append(np.log(np.maximum(pmix, 1e-30)))
        st_b = eval_logits_stats(lps_g, [it["target_id"] for it in items])
        bin_b = sum(1 for i, it in enumerate(items) if lps_g[i][it["target_id"]] > lps_g[i][it["alt_target_id"]])
        ds_b = [
            symmetric_swap_contrast(
                lps_g[i][it["target_id"]], lps_d[i][it["target_id"]],
                lps_g[id_to_idx[pm[it["id"]]]][items[id_to_idx[pm[it["id"]]]]["target_id"]],
                lps_d[id_to_idx[pm[it["id"]]]][items[id_to_idx[pm[it["id"]]]]["target_id"]],
            )
            for i, it in enumerate(items)
        ]
        prob_blend[f"K{K}"] = {
            "K": K, "bytes_compact": 4 + 4 * K,
            **st_b,
            "binary_pair_acc_pct": round(bin_b * 100.0 / len(items), 4),
            "mean_delta_sym": round(float(np.mean(ds_b)), 5),
        }

        # 2. Naive p_S^(K) @ E_Q stitched at Qwen L24
        hg_arr = [np.float32(0.5) * bnds[i][24] + np.float32(0.0) for i in range(len(items))]
        hd_arr = [np.float32(0.5) * bnds[i][24] + np.float32(0.0) for i in range(len(items))]
        for i, it in enumerate(items):
            p_i = id_to_idx[pm[it["id"]]]
            hg_arr[i] = bnds[i][24].copy()
            hd_arr[i] = bnds[i][24].copy()
            hg_arr[i][-1] = np.float32(0.5) * bnds[i][24][-1] + np.float32(0.5 * dst_norm_24) * z_vecs[i]
            hd_arr[i][-1] = np.float32(0.5) * bnds[i][24][-1] + np.float32(0.5 * dst_norm_24) * z_vecs[p_i]
        hn_eg = q_eng.forward_last_batch_from_layer(hg_arr, 24)
        hn_ed = q_eng.forward_last_batch_from_layer(hd_arr, 24)
        lg_eg = q_eng.lm_head_batch_logits(hn_eg)
        lg_ed = q_eng.lm_head_batch_logits(hn_ed)
        el_g = [log_softmax_f64(lg_eg[i]) for i in range(len(items))]
        el_d = [log_softmax_f64(lg_ed[i]) for i in range(len(items))]
        st_e = eval_logits_stats(el_g, [it["target_id"] for it in items])
        bin_e = sum(1 for i, it in enumerate(items) if el_g[i][it["target_id"]] > el_g[i][it["alt_target_id"]])
        ds_e = [
            symmetric_swap_contrast(
                el_g[i][it["target_id"]], el_d[i][it["target_id"]],
                el_g[id_to_idx[pm[it["id"]]]][items[id_to_idx[pm[it["id"]]]]["target_id"]],
                el_d[id_to_idx[pm[it["id"]]]][items[id_to_idx[pm[it["id"]]]]["target_id"]],
            )
            for i, it in enumerate(items)
        ]
        emb_stitch[f"K{K}"] = {
            "K": K, "bytes_compact": 4 + 4 * K,
            **st_e,
            "binary_pair_acc_pct": round(bin_e * 100.0 / len(items), 4),
            "mean_delta_sym": round(float(np.mean(ds_e)), 5),
        }
    return {"sparse_prob_blend": prob_blend, "sparse_embed_stitch_L24": emb_stitch}


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "thresholds": THRESHOLDS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def render_chart_08(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-08 -- WEAK-TO-STRONG REVERSE RELAY (30L SMOLLM2-135M -> 24L QWEN2.5-0.5B)", fill=(238, 244, 255), font=fb(19))
    d.text((28, 42), "64 held-out pairs + 24 OOT passive/paraphrase | 5 seeds 11101..11105 | Fixed ep=8 | 3.7x larger receiver | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: Confirmatory H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 d_sym(L24_wlex) > 0.50", "H1_L24_rev_wlex_dsym", 0.50, rep["hypotheses"]["H1"]["supported"]),
        ("H2 L24_wlex - nosnd > 0.50", "H2_L24_rev_wlex_minus_nosnd", 0.50, rep["hypotheses"]["H2"]["supported"]),
        ("H3 OOT d_sym > 0.25", "H3_L24_rev_wlex_oot_dsym", 0.25, rep["hypotheses"]["H3"]["supported"]),
        ("H4 hyb - wlex logP > 0.15", "H4_L24_rev_hyb_minus_wlex_logp", 0.15, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [0.0, 0.5, 4.5]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(-0.6, min(all_v) - 0.3), max(all_v) + 0.5
    px0, px1 = 278, 728
    mx = lambda v: px0 + (v - xmin) / (xmax - xmin) * (px1 - px0)  # noqa: E731
    d.line([mx(0), 124, mx(0), 392], fill=(95, 118, 160), width=1)
    for i, (lbl, k, thr, ok) in enumerate(rows):
        y = 148 + i * 62
        ci = aggs[k]["seed_t_ci95"]
        col = (52, 211, 153) if ok else (248, 113, 113)
        d.text((42, y - 9), lbl, fill=(224, 232, 248), font=fm)
        d.line([mx(thr), y - 20, mx(thr), y + 20], fill=(251, 191, 36), width=2)
        d.line([mx(ci["low"]), y, mx(ci["high"]), y], fill=col, width=4)
        d.ellipse([mx(ci["mean"]) - 6, y - 6, mx(ci["mean"]) + 6, y + 6], fill=col)
        st = "PASS" if ok else "FAIL"
        txt = f"{ci['mean']:+.3f} [{ci['low']:+.2f}, {ci['high']:+.2f}] ({aggs[k]['positive_seeds']}/5) {st}"
        tx = int(mx(thr)) + 10 if i == 1 else int(mx(ci["high"])) + 12
        d.rectangle([tx - 3, y + 9, tx + len(txt) * 7, y + 24], fill=(12, 19, 36))
        d.text((tx, y + 10), txt, fill=col, font=fms)
    d.text((42, 412), "Yellow tick = pre-registered threshold. Same thresholds as C28 (0.50/0.50/0.25) & C30 (0.15).", fill=(154, 174, 216), font=fms)

    # Panel 2: Reverse 3x8 zero-shot phase diagram (bin acc %)
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Reverse Zero-Shot Phase Diagram (Bin Acc %): S -> Q", fill=(96, 165, 250), font=fb(14))
    pd = rep["zero_shot_phase_diagram_bin_pct"]
    cw, ch = 72, 62
    gx0, gy0 = 868, 148
    for ci, ld in enumerate(DST_LAYERS):
        d.text((gx0 + ci * cw + 18, gy0 - 24), f"D{ld:02d}", fill=(180, 198, 232), font=fms)
    for ri, ls in enumerate(SRC_LAYERS):
        d.text((798, gy0 + ri * ch + 22), f"S L{ls}", fill=(180, 198, 232), font=fms)
        for ci, ld in enumerate(DST_LAYERS):
            val = pd[f"S{ls}_D{ld}"]
            t = max(0.0, min(1.0, (val - 45.0) / 35.0))
            col = (int(22 + 30 * t), int(38 + 160 * t), int(75 + 80 * (1 - t)))
            x0, y0 = gx0 + ci * cw, gy0 + ri * ch
            d.rectangle([x0 + 2, y0 + 2, x0 + cw - 2, y0 + ch - 2], fill=col, outline=(37, 54, 94))
            d.text((x0 + 14, y0 + 22), f"{val:.1f}%", fill=(242, 248, 255), font=fb(12))
    # Add short comparison row: SmolLM2 ceiling & Qwen B0
    sc_ho = rep["smollm2_sender_ceiling"]["splits"]["ho"]
    b0_ho = rep["qwen_b0_oracle"]["ho"]
    d.text((798, 362), f"SmolLM2-135M tied lm_head ceiling (ho): {sc_ho['top1_pct']:.1f}% T1 | {sc_ho['top5_pct']:.1f}% T5 | {sc_ho['binary_pair_acc_pct']:.1f}% bin | logP {sc_ho['mean_target_logp']:+.2f} | d {sc_ho['mean_delta_sym']:+.2f}", fill=(251, 191, 36), font=fms)
    d.text((798, 386), f"Qwen2.5-0.5B B0 oracle text (ho):       {b0_ho['top1_pct']:.1f}% T1 | {b0_ho['top5_pct']:.1f}% T5 | {b0_ho['logp']:+.2f} logP", fill=(52, 211, 153), font=fms)
    d.text((798, 412), f"Neutral rev R2(S_L30->Q_L24): orth={rep['neutral_align_rev']['orth_val_r2_centered']:+.3f}, ridge={rep['neutral_align_rev']['ridge_val_r2_centered']:+.3f}", fill=(154, 174, 216), font=fms)

    # Panel 3: Trained arms comparison (logP vs binary acc / delta_sym)
    d.rounded_rectangle([24, 476, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Trained Reverse Arms (5-Seed Mean, Fixed ep=8)", fill=(251, 191, 36), font=fb(14))
    arms = rep["arm_summary_5seed"]
    arm_order = [
        ("L24_rev_wlex_kl", "L24 wlex (11.8k)"),
        ("L24_rev_hybrid_kl", "L24 hyb  (+1 gam)"),
        ("L24_rev_wctx_orth_kl", "L24 wctx_orth"),
        ("L24_rev_wctx_ridge_kl", "L24 wctx_ridge"),
        ("L20_rev_wlex_kl", "L20 wlex (4L Q2)"),
        ("L24_rev_wlex_nosnd", "L24 nosnd ctrl"),
    ]
    d.text((42, 524), f"{'Arm':<18} {'T1%':>5} {'T5%':>5} {'Bin%':>6} {'logP':>7} {'d_sym':>7} {'OOT_b':>6}", fill=(154, 174, 216), font=fms)
    d.line([42, 542, 738, 542], fill=(45, 62, 102), width=1)
    for i, (ak, albl) in enumerate(arm_order):
        a = arms[ak]
        y = 556 + i * 32
        col = (52, 211, 153) if ak in ("L24_rev_wlex_kl", "L24_rev_hybrid_kl", "L20_rev_wlex_kl") else ((248, 113, 113) if "nosnd" in ak else (224, 232, 248))
        d.text(
            (42, y),
            f"{albl:<18} {a['top1_pct']['mean']:5.1f} {a['top5_pct']['mean']:5.1f} {a['binary_pair_acc_pct']['mean']:6.1f} "
            f"{a['mean_target_logp']['mean']:7.2f} {a['delta_sym_mean']['mean']:+7.3f} {a['oot_pair_acc_pct']['mean']:6.1f}",
            fill=col, font=fms,
        )
    # Bar chart of delta_sym below table
    by0 = 770
    d.text((42, 748), "In-template delta_sym (nats):", fill=(154, 174, 216), font=fms)
    max_d = max(1.0, max(arms[ak]["delta_sym_mean"]["mean"] for ak, _ in arm_order) + 0.25)
    bw = 96
    short_lbls = ("L24_wlex", "L24_hyb", "wctx_orth", "wctx_rdg", "L20_wlex", "nosnd")
    for i, (ak, _albl) in enumerate(arm_order):
        val = arms[ak]["delta_sym_mean"]["mean"]
        x0 = 48 + i * 112
        bh = max(2, int((max(0.0, val) / max_d) * 78))
        col = (52, 211, 153) if val >= 0.50 else ((251, 191, 36) if val > 0.1 else (248, 113, 113))
        d.rectangle([x0, by0 + 82 - bh, x0 + bw, by0 + 82], fill=col)
        d.text((x0 + 18, by0 + 66 - bh), f"{val:+.2f}", fill=(240, 246, 255), font=fms)
        d.text((x0 + 8, by0 + 88), short_lbls[i], fill=(170, 188, 224), font=fms)

    # Panel 4: Reverse SparseProb_K Pareto (bytes vs logP / bin)
    d.rounded_rectangle([780, 476, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Reverse SparseProb_K Pareto (ho=64): logP vs Bin Acc", fill=(192, 132, 252), font=fb(14))
    px0, px1, py0, py1 = 852, 1496, 542, 824
    d.rectangle([px0, py0, px1, py1], outline=(55, 76, 120), width=1)
    sp = rep["pareto_ho"]["sparse_prob_blend"]
    pts_x = [sp[f"K{K}"]["mean_target_logp"] for K in K_GRID] + [arms["L24_rev_wlex_kl"]["mean_target_logp"]["mean"], arms["L24_rev_hybrid_kl"]["mean_target_logp"]["mean"], arms["L20_rev_wlex_kl"]["mean_target_logp"]["mean"]]
    pts_y = [sp[f"K{K}"]["binary_pair_acc_pct"] for K in K_GRID] + [arms["L24_rev_wlex_kl"]["binary_pair_acc_pct"]["mean"], arms["L24_rev_hybrid_kl"]["binary_pair_acc_pct"]["mean"], arms["L20_rev_wlex_kl"]["binary_pair_acc_pct"]["mean"]]
    lx0, lx1 = min(pts_x) - 0.5, max(pts_x) + 0.5
    ly0, ly1 = min(pts_y) - 4.0, max(pts_y) + 4.0
    mxp = lambda v: px0 + (v - lx0) / (lx1 - lx0) * (px1 - px0)  # noqa: E731
    myp = lambda v: py1 - (v - ly0) / (ly1 - ly0) * (py1 - py0)  # noqa: E731
    # Axis ticks
    for tv in (-6.5, -5.5, -4.5, -3.5):
        if lx0 <= tv <= lx1:
            tx = mxp(tv)
            d.line([tx, py1, tx, py1 + 5], fill=(110, 130, 170))
            d.text((tx - 14, py1 + 6), f"{tv:.1f}", fill=(140, 160, 200), font=fms)
    for tv in (65, 70, 75, 80, 85, 90):
        if ly0 <= tv <= ly1:
            ty = myp(tv)
            d.line([px0 - 5, ty, px0, ty], fill=(110, 130, 170))
            d.text((px0 - 34, ty - 6), f"{tv}%", fill=(140, 160, 200), font=fms)
    d.text((px0 + 200, py1 + 22), "Mean target logP (higher / right is better)", fill=(154, 174, 216), font=fms)
    d.text((786, py0 + 100), "Bin%", fill=(154, 174, 216), font=fms)
    # SparseProb line
    line_pts = [(mxp(sp[f"K{K}"]["mean_target_logp"]), myp(sp[f"K{K}"]["binary_pair_acc_pct"])) for K in K_GRID]
    for j in range(len(line_pts) - 1):
        d.line([line_pts[j], line_pts[j + 1]], fill=(96, 165, 250), width=3)
    k_offs = {1: (-10, 9), 2: (-10, 9), 5: (-18, 9), 16: (8, -12), 64: (-12, 9)}
    for (x, y), K in zip(line_pts, K_GRID):
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(96, 165, 250))
        ox, oy = k_offs[K]
        d.text((x + ox, y + oy), f"K{K}", fill=(165, 200, 255), font=fms)
    # Continuous arms
    arm_offs = {
        "L24_rev_wlex_kl": (9, 2),
        "L24_rev_hybrid_kl": (9, -6),
        "L20_rev_wlex_kl": (9, -12),
    }
    for ak, lbl, col in (
        ("L24_rev_wlex_kl", "L24_wlex", (52, 211, 153)),
        ("L24_rev_hybrid_kl", "L24_hyb", (251, 191, 36)),
        ("L20_rev_wlex_kl", "L20_wlex", (192, 132, 252)),
    ):
        xx = mxp(arms[ak]["mean_target_logp"]["mean"])
        yy = myp(arms[ak]["binary_pair_acc_pct"]["mean"])
        ox, oy = arm_offs[ak]
        d.rectangle([xx - 6, yy - 6, xx + 6, yy + 6], fill=col)
        d.text((xx + ox, yy + oy), lbl, fill=col, font=fms)
    # Qwen B0 top-1 & SmolLM2 ceiling note
    d.text((852, py1 + 42), f"Discrete SparseProb K=5 (24B): {sp['K5']['top1_pct']:.1f}% T1, {sp['K5']['top5_pct']:.1f}% T5 | Naive p_S^(K)@E_Q collapses logP to {rep['pareto_ho']['sparse_embed_stitch_L24']['K64']['mean_target_logp']:.1f}", fill=(154, 174, 216), font=fms)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return file_sha256(out_png)


def cmd_run(cleanup_mmap: bool = False) -> int:
    t_start = time.perf_counter()
    sig = compute_run_signature()
    print(f"[CAUSAL-RELAY-08] run_signature={sig} | seeds={SEEDS} | fixed_ep={FIXED_EPOCHS}", flush=True)

    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    for tasks in (v2["train_tasks"], v2["heldout_tasks"], oot["tasks"]):
        for t in tasks:
            t["target_id"] = int(q_tok.encode(" " + t["target"])[0])
            t["alt_target_id"] = int(q_tok.encode(" " + t["alt_target"])[0])

    sc = np.load(SMOLLM_CAPS_NPZ)
    rb = np.load(QWEN_RECV_NPZ)
    wctx = np.load(WCTX_REV_NPZ)
    wctx_meta = json.loads(WCTX_REV_META.read_text(encoding="utf-8"))
    slm = np.load(SMOLLM_LM_NPZ)
    slm_meta = json.loads(SMOLLM_LM_META.read_text(encoding="utf-8"))
    gmeta = json.loads(GRAD_META_JSON.read_text(encoding="utf-8"))
    b0_npz = np.load(QWEN_B0_NPZ)

    W_lex_rev, n_clean, newly_rem = build_leak_free_w_lex_v5_rev(v2, oot)
    W_orth_rev = wctx["W_orth_rev"].astype(np.float32)
    W_ridge_rev = wctx["W_ridge_rev"].astype(np.float32)
    mu_S_neu = wctx["mu_S_L30"].astype(np.float32)
    mu_Q_neu = wctx["mu_Q_L24"].astype(np.float32)
    c_S_neu = float(wctx["c_S"][0])
    rms_Q_neu = float(wctx["rms_Q"][0])
    W_orth_scaled = (W_orth_rev * np.float32(c_S_neu)).astype(np.float32)
    W_ridge_scaled = (W_ridge_rev * np.float32(c_S_neu)).astype(np.float32)

    tr_bnds = _unpack_bounds(rb, "tr", DST_LAYERS)
    ho_bnds = _unpack_bounds(rb, "ho", DST_LAYERS)
    oot_bnds = _unpack_bounds(rb, "oot", DST_LAYERS)

    emb_f32 = load_qwen_emb_f32_mmap(create_if_missing=False)
    q_eng = QwenReceiverEngine(tail_start=20, emb_f32=emb_f32)

    # 1. Qwen2.5-0.5B B0 oracle text (ho & oot)
    b0_res: Dict[str, Any] = {}
    for tag, tasks, hn in (("ho", v2["heldout_tasks"], b0_npz["ho_hn"]), ("oot", oot["tasks"], b0_npz["oot_hn"])):
        lg = q_eng.lm_head_batch_logits(hn.astype(np.float32))
        lps = [log_softmax_f64(lg[i]) for i in range(len(tasks))]
        st = eval_logits_stats(lps, [t["target_id"] for t in tasks])
        b0_res[tag] = {"top1_pct": st["top1_pct"], "top5_pct": st["top5_pct"], "logp": st["mean_target_logp"]}
    print(f"  [Qwen B0 oracle] ho={b0_res['ho']} | oot={b0_res['oot']}", flush=True)

    # 2. Reverse 3x8 zero-shot phase diagram (`S L18/24/30 -> Q L0,12,16,18,20,22,23,24`, bin acc %; fast via full streaming!)
    print("  [Phase Diagram] Computing reverse 3x8 zero-shot bin acc (SmolLM2 -> Qwen2.5)...", flush=True)
    pm_ho = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    pm_oot = {a: b for a, b in oot["pairs"]} | {b: a for a, b in oot["pairs"]}
    id_to_ho = {t["id"]: t for t in v2["heldout_tasks"]}
    id_to_idx_ho = {t["id"]: i for i, t in enumerate(v2["heldout_tasks"])}
    pd_bin: Dict[str, float] = {}
    pd_dsym: Dict[str, float] = {}

    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    hdr, bo, raw_mm = _load_header(QWEN_DIR / "model.safetensors")
    q_layers_stream_cache: Dict[int, Dict[str, np.ndarray]] = {}
    def get_q_layer(li: int) -> Dict[str, np.ndarray]:
        if li >= 20:
            return q_eng.layers[li]
        if li not in q_layers_stream_cache:
            q_layers_stream_cache[li] = _load_qwen_layer(hdr, bo, raw_mm, li)
        return q_layers_stream_cache[li]

    # Precompute unit centered sender features for each src layer
    X_ho_by_s = {}
    for ls in SRC_LAYERS:
        mu_tr = sc[f"tr_L{ls}"].mean(0, keepdims=True)
        X_ho_by_s[ls] = unit_rows(sc[f"ho_L{ls}"] - mu_tr)
    pd_cache_path = CACHE_DIR / "phase_diagram_cache.json"
    dst_norm_map = {ld: float(np.median([np.linalg.norm(b[ld][-1]) for b in tr_bnds])) for ld in DST_LAYERS}
    if pd_cache_path.exists():
        pdc = json.loads(pd_cache_path.read_text(encoding="utf-8"))
        pd_bin, pd_dsym = pdc["pd_bin"], pdc["pd_dsym"]
        print(f"    [ckpt] Loaded {pd_cache_path.name} (S30->D24={pd_bin['S30_D24']:.1f}%, S24->D22={pd_bin['S24_D22']:.1f}%)", flush=True)
    else:
        for ld in DST_LAYERS:
            states_all: List[np.ndarray] = []
            for ls in SRC_LAYERS:
                x_ho = X_ho_by_s[ls]
                nd = np.float32(dst_norm_map[ld])
                for i, it in enumerate(v2["heldout_tasks"]):
                    p_i = id_to_idx_ho[pm_ho[it["id"]]]
                    for vec in (x_ho[i], x_ho[p_i]):
                        u = vec @ W_lex_rev
                        u = u / (np.linalg.norm(u) + 1e-8)
                        h = ho_bnds[i][ld].copy()
                        h[-1] = np.float32(0.5) * h[-1] + np.float32(0.5) * nd * u.astype(np.float32)
                        states_all.append(h)
            for li in range(ld, 24):
                lw = get_q_layer(li)
                states_all = [
                    _layer_forward_single(
                        h, lw, q_eng.cos_cache, q_eng.sin_cache,
                        q_eng.num_heads, q_eng.num_kv_heads, q_eng.head_dim, q_eng.eps,
                    )
                    for h in states_all
                ]
                if li < 20:
                    q_layers_stream_cache.pop(li, None)
            hn_all = np.stack([rmsnorm(h[-1:], q_eng.final_norm, q_eng.eps)[0] for h in states_all], axis=0).astype(np.float32)
            lg_all = q_eng.lm_head_batch_logits(hn_all)
            del states_all
            for s_idx, ls in enumerate(SRC_LAYERS):
                base = s_idx * len(v2["heldout_tasks"]) * 2
                lps_g, lps_d = {}, {}
                for i, it in enumerate(v2["heldout_tasks"]):
                    lps_g[it["id"]] = log_softmax_f64(lg_all[base + 2 * i])
                    lps_d[it["id"]] = log_softmax_f64(lg_all[base + 2 * i + 1])
                bin_ok = sum(1 for it in v2["heldout_tasks"] if lps_g[it["id"]][it["target_id"]] > lps_g[it["id"]][it["alt_target_id"]])
                ds_l = [
                    symmetric_swap_contrast(
                        lps_g[it["id"]][it["target_id"]], lps_d[it["id"]][it["target_id"]],
                        lps_g[pm_ho[it["id"]]][id_to_ho[pm_ho[it["id"]]]["target_id"]],
                        lps_d[pm_ho[it["id"]]][id_to_ho[pm_ho[it["id"]]]["target_id"]],
                    )
                    for it in v2["heldout_tasks"]
                ]
                pd_bin[f"S{ls}_D{ld}"] = round(100.0 * bin_ok / len(v2["heldout_tasks"]), 2)
                pd_dsym[f"S{ls}_D{ld}"] = round(float(np.mean(ds_l)), 4)
            print(f"    D{ld:02d}: S18={pd_bin[f'S18_D{ld}']:.1f}% S24={pd_bin[f'S24_D{ld}']:.1f}% S30={pd_bin[f'S30_D{ld}']:.1f}%", flush=True)
        write_strict_json(pd_cache_path, {"pd_bin": pd_bin, "pd_dsym": pd_dsym})
    q_layers_stream_cache.clear()

    # 3. Reverse SparseProb_K Pareto frontier (ho & oot)
    print("  [Pareto] Computing reverse SparseProb_K & naive p_S^(K)@E_Q at Qwen L24...", flush=True)
    pareto_ho = compute_reverse_pareto(q_eng, {k[3:]: slm[k] for k in slm.files if k.startswith("ho_")}, v2["heldout_tasks"], pm_ho, ho_bnds, dst_norm_map[24])
    pareto_oot = compute_reverse_pareto(q_eng, {k[4:]: slm[k] for k in slm.files if k.startswith("oot_")}, oot["tasks"], pm_oot, oot_bnds, dst_norm_map[24])
    print(f"    SparseProb ho K=5 (24B): {pareto_ho['sparse_prob_blend']['K5']}", flush=True)

    # 4. Prepare lexical & neutral-centered inputs for trained arms
    mu_S_tr = sc["tr_L30"].mean(0, keepdims=True)
    X_lex_tr = unit_rows(sc["tr_L30"] - mu_S_tr)
    X_lex_ho = unit_rows(sc["ho_L30"] - mu_S_tr)
    X_lex_oot = unit_rows(sc["oot_L30"] - mu_S_tr)
    X_ctx_tr = ((sc["tr_L30"] - mu_S_neu[None, :]) / np.float32(c_S_neu)).astype(np.float32)
    X_ctx_ho = ((sc["ho_L30"] - mu_S_neu[None, :]) / np.float32(c_S_neu)).astype(np.float32)
    X_ctx_oot = ((sc["oot_L30"] - mu_S_neu[None, :]) / np.float32(c_S_neu)).astype(np.float32)

    # Precompute KL soft priors for train items at L24 and L20 (once! saves 50% forward passes!)
    priors_by_ld: Dict[int, np.ndarray] = {}
    tids_tr = [t["target_id"] for t in v2["train_tasks"]]
    for ld in (24, 20):
        hn0 = q_eng.forward_last_batch_from_layer([b[ld] for b in tr_bnds], ld)
        lg0 = q_eng.lm_head_batch_logits(hn0)
        priors_by_ld[ld] = np.stack([np.exp(log_softmax_f64(lg0[i])).astype(np.float32) for i in range(len(tids_tr))], axis=0)

    # 5. Train & evaluate 6 arms x 5 fresh seeds (checkpointed per arm/seed!)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    seed_results: Dict[str, List[Dict[str, Any]]] = {a[0]: [] for a in ARM_SPECS}
    for a_idx, (arm_name, ld, kind, zero_s) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        print(f"  [Arm {arm_name}] ld={ld} kind={kind} zero_s={zero_s}", flush=True)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{arm_name}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") == sig:
                    seed_results[arm_name].append(ck["eval"])
                    print(f"    [ckpt] {arm_name} s={sd} logP={ck['eval']['ho']['mean_target_logp']:+.3f} d={float(np.mean(ck['eval']['ho']['delta_sym'])):+.3f}", flush=True)
                    continue
            init_seed = derive_stream_seed(sd, 800 + a_idx)
            if kind == "hybrid":
                net: Any = DualBasisLoRAStitcher(W_lex_rev, W_orth_rev, norm_dst=dst_norm_map[ld], seed=init_seed, rank=LORA_RANK, scale=LORA_SCALE)
            elif kind == "ridge":
                net = ManifoldLoRAStitcher(W_ridge_scaled, mu_Q_neu, norm_scale=rms_Q_neu, seed=init_seed, rank=LORA_RANK, scale=LORA_SCALE)
            elif kind == "orth":
                net = ManifoldLoRAStitcher(W_orth_scaled, mu_Q_neu, norm_scale=rms_Q_neu, seed=init_seed, rank=LORA_RANK, scale=LORA_SCALE)
            else:
                net = LoRAStitcher(W_lex_rev, norm_dst=dst_norm_map[ld], seed=init_seed, rank=LORA_RANK, scale=LORA_SCALE)

            rng = derive_stream_rng(sd, 820 + a_idx)
            n_tr = len(v2["train_tasks"])
            p0_all = priors_by_ld[ld]
            for ep in range(FIXED_EPOCHS):
                lr = cosine_lr(ep, FIXED_EPOCHS, LORA_LR_START, LORA_LR_END)
                order = rng.permutation(n_tr)
                for b0 in range(0, n_tr, BATCH_SIZE):
                    bidx = order[b0 : b0 + BATCH_SIZE]
                    h_batch = []
                    caches = []
                    for idx in bidx.tolist():
                        h_c = tr_bnds[idx][ld].copy()
                        if kind == "hybrid":
                            xl = np.zeros_like(X_lex_tr[idx]) if zero_s else X_lex_tr[idx]
                            xc = np.zeros_like(X_ctx_tr[idx]) if zero_s else X_ctx_tr[idx]
                            h_c[-1], c = net.forward(xl, xc, h_c[-1])
                        else:
                            xv = X_ctx_tr[idx] if kind in ("ridge", "orth") else X_lex_tr[idx]
                            if zero_s:
                                xv = np.zeros_like(xv)
                            h_c[-1], c = net.forward(xv, h_c[-1])
                        h_batch.append(h_c)
                        caches.append(c)
                    _, _, dh_list = q_eng.partial_fwd_bwd_batch_kl(
                        h_batch, ld, [tids_tr[i] for i in bidx.tolist()],
                        soft_priors=p0_all[bidx], kl_beta=KL_BETA,
                    )
                    acc_g: Dict[str, np.ndarray] = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for dh, c in zip(dh_list, caches):
                        gs = net.backward(dh, c)
                        for k in net.names:
                            acc_g[k] += gs[k]
                    inv_b = np.float32(1.0 / len(bidx))
                    for k in net.names:
                        acc_g[k] *= inv_b
                    net.step_adamw(acc_g, lr=lr, wd=LORA_WD)

            ev_ho = eval_rev_arm(q_eng, net, v2["heldout_tasks"], pm_ho, X_lex_ho, X_ctx_ho, ho_bnds, ld, kind, zero_s)
            ev_oot = eval_rev_arm(q_eng, net, oot["tasks"], pm_oot, X_lex_oot, X_ctx_oot, oot_bnds, ld, kind, zero_s)
            rec = {"n_params": net.n_params(), "ho": ev_ho, "oot": ev_oot}
            write_strict_json(ck_path, {"run_signature": sig, "eval": rec})
            seed_results[arm_name].append(rec)
            print(
                f"    s={sd}: T1={ev_ho['top1_pct']:4.1f}% T5={ev_ho['top5_pct']:4.1f}% bin={ev_ho['binary_pair_acc_pct']:5.1f}% "
                f"logP={ev_ho['mean_target_logp']:+6.2f} d={float(np.mean(ev_ho['delta_sym'])):+.3f} "
                f"OOT_b={ev_oot['binary_pair_acc_pct']:5.1f}% gam={ev_ho['learned_gamma']:.3f}",
                flush=True,
            )
        print(f"    [{arm_name}] done in {time.perf_counter() - t_arm:.1f}s", flush=True)

    # 6. Summaries & confirmatory hypotheses H1-H4
    def summ_arm(a_name: str) -> Dict[str, Any]:
        rs = seed_results[a_name]
        return {
            "n_params": rs[0]["n_params"],
            "top1_pct": student_t_ci95([r["ho"]["top1_pct"] for r in rs]),
            "top5_pct": student_t_ci95([r["ho"]["top5_pct"] for r in rs]),
            "mean_target_logp": student_t_ci95([r["ho"]["mean_target_logp"] for r in rs]),
            "binary_pair_acc_pct": student_t_ci95([r["ho"]["binary_pair_acc_pct"] for r in rs]),
            "answer_switch_rate_pct": student_t_ci95([r["ho"]["answer_switch_rate_pct"] for r in rs]),
            "delta_sym_mean": student_t_ci95([float(np.mean(r["ho"]["delta_sym"])) for r in rs]),
            "learned_alpha": student_t_ci95([r["ho"]["learned_alpha"] for r in rs]),
            "learned_gamma": student_t_ci95([r["ho"]["learned_gamma"] for r in rs]),
            "oot_top1_pct": student_t_ci95([r["oot"]["top1_pct"] for r in rs]),
            "oot_top5_pct": student_t_ci95([r["oot"]["top5_pct"] for r in rs]),
            "oot_pair_acc_pct": student_t_ci95([r["oot"]["binary_pair_acc_pct"] for r in rs]),
            "oot_delta_sym_mean": student_t_ci95([float(np.mean(r["oot"]["delta_sym"])) for r in rs]),
        }

    arm_summary = {a[0]: summ_arm(a[0]) for a in ARM_SPECS}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]
    oot_fams = [t["family"] for t in oot["tasks"]]

    def make_contrast(
        mat_fn, fams_list: Sequence[str], f_names: Sequence[str], boot_tag: int, sf_tag: Optional[int] = None
    ) -> Dict[str, Any]:
        mat = np.asarray([mat_fn(si) for si in range(len(SEEDS))], dtype=np.float64)  # [5, N]
        sm = np.mean(mat, axis=1)
        im = np.mean(mat, axis=0)
        out = {
            "seed_means": [float(x) for x in sm],
            "seed_t_ci95": student_t_ci95(sm.tolist()),
            "item_bootstrap_ci95": stratified_bootstrap_ci95_fams(im, fams_list, boot_tag, n_resamples=10000, seed_root=20261224),
            "per_family_means": {
                fn: round(float(np.mean(im[[i for i, f in enumerate(fams_list) if f == fn]])), 6)
                for fn in f_names
            },
            "positive_seeds": int(np.sum(sm > 0.0)),
        }
        if sf_tag is not None:
            out["sign_flip"] = sign_flip_pvalue(im.tolist(), sf_tag, n_draws=20000, seed_root=20261225)
        return out

    aggs: Dict[str, Any] = {
        "H1_L24_rev_wlex_dsym": make_contrast(
            lambda s: seed_results["L24_rev_wlex_kl"][s]["ho"]["delta_sym"], ho_fams, FAMILIES, 800, 80
        ),
        "H2_L24_rev_wlex_minus_nosnd": make_contrast(
            lambda s: np.asarray(seed_results["L24_rev_wlex_kl"][s]["ho"]["gold_target_logp"]) - np.asarray(seed_results["L24_rev_wlex_nosnd"][s]["ho"]["gold_target_logp"]),
            ho_fams, FAMILIES, 801, 81,
        ),
        "H3_L24_rev_wlex_oot_dsym": make_contrast(
            lambda s: seed_results["L24_rev_wlex_kl"][s]["oot"]["delta_sym"], oot_fams, OOT_FAMILIES, 802, 82
        ),
        "H4_L24_rev_hyb_minus_wlex_logp": make_contrast(
            lambda s: np.asarray(seed_results["L24_rev_hybrid_kl"][s]["ho"]["gold_target_logp"]) - np.asarray(seed_results["L24_rev_wlex_kl"][s]["ho"]["gold_target_logp"]),
            ho_fams, FAMILIES, 803, 83,
        ),
        # Exploratory contrasts (not part of Holm family)
        "EXP_L24_rev_hyb_minus_wlex_dsym": make_contrast(
            lambda s: np.asarray(seed_results["L24_rev_hybrid_kl"][s]["ho"]["delta_sym"]) - np.asarray(seed_results["L24_rev_wlex_kl"][s]["ho"]["delta_sym"]),
            ho_fams, FAMILIES, 804,
        ),
        "EXP_L24_rev_ridge_minus_wlex_dsym": make_contrast(
            lambda s: np.asarray(seed_results["L24_rev_wctx_ridge_kl"][s]["ho"]["delta_sym"]) - np.asarray(seed_results["L24_rev_wlex_kl"][s]["ho"]["delta_sym"]),
            ho_fams, FAMILIES, 805,
        ),
        "EXP_L24_rev_ridge_minus_orth_logp": make_contrast(
            lambda s: np.asarray(seed_results["L24_rev_wctx_ridge_kl"][s]["ho"]["gold_target_logp"]) - np.asarray(seed_results["L24_rev_wctx_orth_kl"][s]["ho"]["gold_target_logp"]),
            ho_fams, FAMILIES, 806,
        ),
        "EXP_L20_minus_L24_rev_wlex_dsym": make_contrast(
            lambda s: np.asarray(seed_results["L20_rev_wlex_kl"][s]["ho"]["delta_sym"]) - np.asarray(seed_results["L24_rev_wlex_kl"][s]["ho"]["delta_sym"]),
            ho_fams, FAMILIES, 807,
        ),
        "EXP_L20_minus_L24_rev_wlex_logp": make_contrast(
            lambda s: np.asarray(seed_results["L20_rev_wlex_kl"][s]["ho"]["gold_target_logp"]) - np.asarray(seed_results["L24_rev_wlex_kl"][s]["ho"]["gold_target_logp"]),
            ho_fams, FAMILIES, 808,
        ),
    }

    raw_ps = [
        aggs["H1_L24_rev_wlex_dsym"]["sign_flip"]["p_value"],
        aggs["H2_L24_rev_wlex_minus_nosnd"]["sign_flip"]["p_value"],
        aggs["H3_L24_rev_wlex_oot_dsym"]["sign_flip"]["p_value"],
        aggs["H4_L24_rev_hyb_minus_wlex_logp"]["sign_flip"]["p_value"],
    ]
    holm_ps = holm_adjust(raw_ps)
    h_keys = ("H1_L24_rev_wlex_dsym", "H2_L24_rev_wlex_minus_nosnd", "H3_L24_rev_wlex_oot_dsym", "H4_L24_rev_hyb_minus_wlex_logp")
    h_ids = ("H1", "H2", "H3", "H4")
    hyps: Dict[str, Any] = {}
    for hid, hk, hp in zip(h_ids, h_keys, holm_ps):
        aggs[hk]["holm_p_value"] = hp
        hyps[hid] = evaluate_decision_rule(
            seed_means=aggs[hk]["seed_means"],
            seed_ci=aggs[hk]["seed_t_ci95"],
            boot_ci=aggs[hk]["item_bootstrap_ci95"],
            threshold=THRESHOLDS[hid],
            holm_p=hp,
        )

    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/8.0",
        "study_id": "CAUSAL-RELAY-08",
        "direction": "SmolLM2-135M (30L, 576D) -> Qwen2.5-0.5B (24L, 896D) [weak-to-strong reverse]",
        "run_signature": sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
        "evidence_class": "internal_self_reported",
        "environment": {
            "os": f"{platform.system()} ({platform.release()})",
            "cpu": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "design": {
            "in_template_sha256": EXPECTED_SPLIT_SHA,
            "oot_paraphrase_sha256": EXPECTED_OOT_SHA,
            "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
            "w_lex_rev_clean_rows": n_clean,
            "w_lex_additional_oot_removed": newly_rem,
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "thresholds_nats": THRESHOLDS,
        },
        "gradient_checks": gmeta,
        "neutral_align_rev": wctx_meta,
        "smollm2_sender_ceiling": slm_meta,
        "qwen_b0_oracle": b0_res,
        "zero_shot_phase_diagram_bin_pct": pd_bin,
        "zero_shot_phase_diagram_dsym": pd_dsym,
        "pareto_ho": pareto_ho,
        "pareto_oot": pareto_oot,
        "arm_summary_5seed": arm_summary,
        "aggregates": aggs,
        "hypotheses": hyps,
        "limitations": [
            "Single reversed base-model pair (SmolLM2-135M -> Qwen2.5-0.5B), white-box receiver access, 64 in-template + 24 OOT pairs.",
            "SparseProb_K requires sender vocab decoding + 39,234/49,152 exact byte-string intersection; byte estimates omit framing/compression.",
            "Reverse phase diagram, neutral R^2 proxy-trap replication, DualBasis delta_sym trade-off, L20 depth point, and Pareto curves are exploratory.",
            "Author-run, self-reported; external independent reproductions remain 0.",
        ],
        "artifacts": {
            "command": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay08_reverse_w2s.py --run",
            "report_path": "bench/causal_relay_08_report.json",
            "figure_path": "assets/causal_relay_08_reverse_w2s.png",
        },
    }
    fig_path = ASSETS_DIR / "causal_relay_08_reverse_w2s.png"
    rep["artifacts"]["figure_sha256"] = render_chart_08(rep, fig_path)
    rep_path = BENCH_DIR / "causal_relay_08_report.json"
    write_strict_json(rep_path, rep)
    print(f"\n[DONE] Saved {rep_path} ({file_sha256(rep_path)[:12]}...) and {fig_path} ({rep['artifacts']['figure_sha256'][:12]}...)", flush=True)
    for hid, hk in zip(h_ids, h_keys):
        ci = aggs[hk]["seed_t_ci95"]
        print(f"  {hid} ({hk}): {ci['mean']:+.4f} [{ci['low']:+.4f}, {ci['high']:+.4f}] ({aggs[hk]['positive_seeds']}/5) p_holm={aggs[hk]['holm_p_value']:.4f} -> {'PASS' if hyps[hid]['supported'] else 'FAIL'}", flush=True)
    if cleanup_mmap and QWEN_EMB_F32_BIN.exists():
        QWEN_EMB_F32_BIN.unlink()
        print(f"  Cleaned temp memmap {QWEN_EMB_F32_BIN.name}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--cleanup-mmap", action="store_true")
    args = ap.parse_args()
    if not (args.extract or args.run):
        ap.error("Specify --extract and/or --run")
    if args.extract:
        rc = cmd_extract()
        if rc != 0:
            return rc
    if args.run:
        return cmd_run(cleanup_mmap=args.cleanup_mmap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
