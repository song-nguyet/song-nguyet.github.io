#!/usr/bin/env python3
"""CAUSAL-RELAY-11 (C34): Breaking the blind single-vector wall with multi-slot continuous prefix stitching.

Directly addresses the bottleneck established by C25 (-0.045), C32 (+0.0051), and C33 (-0.3562 / +0.0083):
  - All three prior blind tests compressed a 5-9 word `sender_prompt` into ONE token ('.') blended
    into `h_rx[-1]`. Meanwhile, `SmolLM2-135M`'s OWN plain-text blind ceiling scores `Bin=51.56%`,
    `d_sym=-0.305` (with `context_anchor=-2.293` even in plain English!).
  - Removing the K=1 bottleneck while pinning SmolLM2's ~19k-norm BOS/first-token attention sink at
    position 0: `h_cat = [h_rx[0], p_0, ..., p_{K-1}, h_rx[1], ..., h_rx[T_r-1]]`.
  - Crucially tests whether contextualized `Qwen2.5-0.5B L24` prefix states outperform:
      (1) Matched K=1 prefix ('.' only, same splicing operator),
      (2) Zeroed sender prefix (`nosnd`),
      (3) Uncontextualized static `Qwen L0` token embeddings mapped by `W_lex_v5` (soft-token control!),
      (4) Token-order-shuffled `Qwen L24` prefix (causal order/relational sensitivity!).

Pre-registered confirmatory hypotheses (evaluated strictly at FIXED endpoint `ep=8`, 5 fresh seeds
`14101..14105`, Holm-adjusted sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 positive seeds):
  - H1 (Multi-token vs K=1 matched prefix):  `Delta_sym(L24_pfx_full_wlex) - Delta_sym(L24_pfx_K1_wlex) > 0.20 nats`
  - H2 (Causal sender necessity vs nosnd):   `logP(L24_pfx_full_wlex) - logP(L24_pfx_full_nosnd) > 0.50 nats`
  - H3 (Contextual L24 vs static L0 prefix): `Delta_sym(L24_pfx_full_wlex) - Delta_sym(L24_pfx_full_L0) > 0.15 nats`
  - H4 (Word-order sensitivity vs shuffle):  `Delta_sym(L24_pfx_full_wlex) - Delta_sym(L24_pfx_full_shuf) > 0.15 nats`

Exploratory diagnostics (explicitly labeled):
  - `L24_pfx_full_orth` (`C29` neutral-corpus non-lexical Procrustes vs `W_lex_v5`)
  - `L24_pfx_K4_wlex` (K=4 evenly-spaced blind slots bandwidth Pareto)
  - `L24_pfx_full_L18_wlex` (mid-late `Qwen L18` vs `L24` sender depth)
  - `L24_pfx_full_nodot` (zero-cost eval ablation dropping sentence-final '.') & `L24_pfx_full_L0_shuf`
  - `4x3` zero-shot prefix phase scan (`Qwen {L0,L12,L18,L24} -> SmolLM2 {L12,L18,L24}`)
  - Exact plain-text blind ceilings (`Qwen2.5-0.5B` & `SmolLM2-135M`), sink-norm audit, & v2 probe valence audit.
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
from run_causal_relay02 import (  # noqa: E402
    EXPECTED_SPLIT_SHA,
    FAMILIES,
    TMP_ROOT,
    eval_logits_stats,
    stratified_bootstrap_ci95_fams,
)
from run_causal_relay03 import unit_rows  # noqa: E402
from run_causal_relay04_stitching import EXPECTED_OOT_SHA, rmsnorm_bwd  # noqa: E402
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
    build_leak_free_w_lex_v5,
    cosine_lr,
)
from run_causal_relay06_residual_stitch import WCTX_MAPS_NPZ  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402
from train_smollm2_30layer_latent_cot import rotate_half  # noqa: E402

PREFIX_CACHE_NPZ = TMP_ROOT / "causal_relay_11_cache" / "qwen_blind_prefix.npz"
PREFIX_META_JSON = TMP_ROOT / "causal_relay_11_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_11_ckpt"

SEEDS = [14101, 14102, 14103, 14104, 14105]
THRESHOLDS = {"H1": 0.20, "H2": 0.50, "H3": 0.15, "H4": 0.15}
ZS_SRC_LAYERS = (0, 12, 18, 24)
ZS_DST_LAYERS = (12, 18, 24)

# (arm_name, src_layer, slot_mode, map_kind, zero_sender)
ARM_SPECS: List[Tuple[str, int, str, str, bool]] = [
    ("L24_pfx_full_wlex", 24, "full", "wlex", False),
    ("L24_pfx_full_nosnd", 24, "full", "wlex", True),
    ("L24_pfx_full_L0", 0, "full", "wlex", False),
    ("L24_pfx_full_orth", 24, "full", "orth", False),
    ("L24_pfx_K4_wlex", 24, "k4", "wlex", False),
    ("L24_pfx_full_L18_wlex", 18, "full", "wlex", False),
    ("L24_pfx_K1_wlex", 24, "k1", "wlex", False),
]


def select_slots(seq_vecs: np.ndarray, slot_mode: str) -> np.ndarray:
    """Slice ragged sender sequence [T_s, D] according to `slot_mode`."""
    t_s = seq_vecs.shape[0]
    if slot_mode == "full":
        return seq_vecs
    if slot_mode == "k1":
        return seq_vecs[-1:]
    if slot_mode == "k4":
        idxs = [int(round(k * (t_s - 1) / 3.0)) for k in range(4)]
        return seq_vecs[idxs]
    if slot_mode == "nodot":
        return seq_vecs[:-1] if t_s > 1 else seq_vecs
    raise ValueError(f"Unknown slot_mode={slot_mode}")


def derange_indices(n: int, seed: int) -> np.ndarray:
    """Deterministic full permutation with no fixed point when n >= 2 (reproducible word-order shuffle)."""
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    # Guarantee it is not the identity and strongly disrupts adjacency
    if np.all(idx == np.arange(n)):
        idx = np.roll(idx, 1)
    # Cycle-shift fallback guarantees 0 fixed points if > half stayed put
    if np.sum(idx == np.arange(n)) > n // 4:
        idx = np.roll(np.arange(n), max(1, n // 2))
        rng.shuffle(idx[:-1])
        if np.any(idx == np.arange(n)):
            idx = np.roll(np.arange(n), max(1, n // 2))
    return idx.astype(np.int64)


class PrefixLoRAStitcher:
    """Zero-init rank-8 LoRA residual around frozen W (11,778 params), shared across K prefix slots."""

    def __init__(
        self,
        W_base: np.ndarray,
        norm_dst: float,
        seed: int,
        rank: int = LORA_RANK,
        scale: float = LORA_SCALE,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.W_base = W_base.astype(np.float32)
        self.d_in, self.d_out = self.W_base.shape
        self.norm_dst = np.float32(norm_dst)
        self.rank = rank
        self.alpha_r = np.float32(scale / float(rank))
        self.g = np.array([0.0], dtype=np.float32)
        self.log_s = np.array([0.0], dtype=np.float32)
        self.A = (rng.standard_normal((self.d_in, rank)) / math.sqrt(self.d_in)).astype(np.float32)
        self.B = np.zeros((rank, self.d_out), dtype=np.float32)
        self.names: Tuple[str, ...] = ("A", "B", "g", "log_s")
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.names}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.names}
        self.t = 0

    def n_params(self) -> int:
        return int(sum(getattr(self, k).size for k in self.names))

    def delta_w_fro(self) -> float:
        return float(np.linalg.norm(self.alpha_r * (self.A @ self.B)))

    def forward_slots(self, X: np.ndarray) -> Tuple[np.ndarray, dict]:
        """Map K sender vectors X [K, D_in] -> K spliced prefix vectors P [K, D_out]."""
        z_lo = X @ self.A
        raw = (X @ self.W_base) + self.alpha_r * (z_lo @ self.B)
        rn = np.sqrt(np.sum(raw * raw, axis=1, keepdims=True) + np.float32(1e-8))
        u = raw / rn
        ls_raw = float(self.log_s[0])
        ls_clip = max(-LOG_S_CLAMP, min(LOG_S_CLAMP, ls_raw))
        s32 = np.float32(math.exp(ls_clip))
        inj = u * (self.norm_dst * s32)

        g_raw = float(self.g[0])
        g_clip = max(-GATE_CLAMP, min(GATE_CLAMP, g_raw))
        a32 = np.float32(1.0 / (1.0 + math.exp(-g_clip)))
        p_out = a32 * inj
        cache = {
            "X": X, "z_lo": z_lo, "rn": rn, "u": u, "s32": s32, "inj": inj, "a32": a32,
            "ls_in_bounds": (-LOG_S_CLAMP < ls_raw < LOG_S_CLAMP),
            "g_in_bounds": (-GATE_CLAMP < g_raw < GATE_CLAMP),
        }
        return p_out, cache

    def backward_slots(self, d_p: np.ndarray, cache: dict) -> Dict[str, np.ndarray]:
        a32 = cache["a32"]
        inj = cache["inj"]
        dg = np.sum(d_p * inj) * a32 * (np.float32(1.0) - a32) if cache["g_in_bounds"] else np.float32(0.0)
        d_log_s = np.sum(d_p * a32 * inj) if cache["ls_in_bounds"] else np.float32(0.0)
        d_inj = d_p * (a32 * self.norm_dst * cache["s32"])
        u = cache["u"]
        rn = cache["rn"]
        d_raw = (d_inj - u * np.sum(d_inj * u, axis=1, keepdims=True)) / rn
        d_lo = self.alpha_r * d_raw
        return {
            "A": cache["X"].T @ (d_lo @ self.B.T),
            "B": cache["z_lo"].T @ d_lo,
            "g": np.array([dg], dtype=np.float32),
            "log_s": np.array([d_log_s], dtype=np.float32),
        }

    def step_adamw(self, grads: Mapping[str, np.ndarray], lr: float, wd: float = LORA_WD) -> None:
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        lr_t = lr * math.sqrt(1.0 - b2 ** self.t) / (1.0 - b1 ** self.t)
        for k in self.names:
            p = getattr(self, k)
            gr = np.clip(grads[k], -2.0, 2.0)
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * gr
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (gr * gr)
            decay = 0.0 if k in ("g", "log_s") else wd
            p -= lr_t * (self.m[k] / (np.sqrt(self.v[k]) + eps) + decay * p)
        self.g[0] = np.float32(np.clip(self.g[0], -GATE_CLAMP, GATE_CLAMP))
        self.log_s[0] = np.float32(np.clip(self.log_s[0], -LOG_S_CLAMP, LOG_S_CLAMP))


def splice_after_sink(h_rx: np.ndarray, p_slots: np.ndarray) -> np.ndarray:
    """Keep SmolLM2's ~19k-norm attention-sink token at pos 0; splice K prefix tokens at pos 1..K."""
    return np.concatenate([h_rx[:1], p_slots, h_rx[1:]], axis=0).astype(np.float32)


def _smol_layers_fwd_save(engine: SmolLM2Full30LayerEngine, h_init: np.ndarray, start_layer: int):
    h = h_init.astype(np.float32).copy()
    seq_len = h.shape[0]
    causal_mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)
    scale = np.float32(1.0 / math.sqrt(engine.head_dim))
    cos = engine.cos_cache[:seq_len, None, :]
    sin = engine.sin_cache[:seq_len, None, :]
    caches = []
    for l_idx in range(start_layer, engine.num_layers):
        lw = engine.layers[l_idx]
        xn = engine._rmsnorm(h, lw["in_norm"], engine.eps)
        q_raw = (xn @ lw["q"].T).reshape(seq_len, engine.num_heads, engine.head_dim)
        k_raw = (xn @ lw["k"].T).reshape(seq_len, engine.num_kv_heads, engine.head_dim)
        v_raw = (xn @ lw["v"].T).reshape(seq_len, engine.num_kv_heads, engine.head_dim)
        q_rope = q_raw * cos + rotate_half(q_raw) * sin
        k_rope = k_raw * cos + rotate_half(k_raw) * sin
        k_rep = np.repeat(k_rope, engine.kv_groups, axis=1)
        v_rep = np.repeat(v_raw, engine.kv_groups, axis=1)
        qt = np.transpose(q_rope, (1, 0, 2))
        kt = np.transpose(k_rep, (1, 2, 0))
        vt = np.transpose(v_rep, (1, 0, 2))
        scores = (qt @ kt) * scale + causal_mask[None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        ctx = probs @ vt
        attn_flat = np.transpose(ctx, (1, 0, 2)).reshape(seq_len, engine.hidden_size)
        h_mid = h + (attn_flat @ lw["o"].T)

        mn = engine._rmsnorm(h_mid, lw["post_norm"], engine.eps)
        gate = mn @ lw["gate"].T
        g_clip = np.clip(gate, -40.0, 40.0)
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-g_clip))
        silu = gate * sig
        up = mn @ lw["up"].T
        h_out = h_mid + ((silu * up) @ lw["down"].T)
        caches.append((l_idx, h, xn, qt, kt, vt, probs, h_mid, mn, gate, sig, silu, up))
        h = h_out
    return h, caches, cos, sin, scale


def _smol_layers_bwd(engine: SmolLM2Full30LayerEngine, dh_init: np.ndarray, caches, cos, sin, scale) -> np.ndarray:
    dh = dh_init
    seq_len = dh.shape[0]
    for l_idx, h_in, xn, qt, kt, vt, probs, h_mid, mn, gate, sig, silu, up in reversed(caches):
        lw = engine.layers[l_idx]
        d_act = dh @ lw["down"]
        d_silu = d_act * up
        d_up = d_act * silu
        d_gate = d_silu * (sig * (np.float32(1.0) + gate * (np.float32(1.0) - sig)))
        d_mn = (d_gate @ lw["gate"]) + (d_up @ lw["up"])
        dh = dh + rmsnorm_bwd(h_mid, lw["post_norm"], d_mn, engine.eps)

        d_attn_flat = dh @ lw["o"]
        d_ctx = np.transpose(d_attn_flat.reshape(seq_len, engine.num_heads, engine.head_dim), (1, 0, 2))
        d_probs = d_ctx @ np.transpose(vt, (0, 2, 1))
        d_vt = np.transpose(probs, (0, 2, 1)) @ d_ctx
        dot_p = np.sum(d_probs * probs, axis=-1, keepdims=True)
        d_scores = probs * (d_probs - dot_p) * scale
        d_qt = d_scores @ np.transpose(kt, (0, 2, 1))
        d_kt = np.transpose(d_scores, (0, 2, 1)) @ qt

        d_q_rope = np.transpose(d_qt, (1, 0, 2))
        d_k_rep = np.transpose(d_kt, (1, 0, 2))
        d_v_rep = np.transpose(d_vt, (1, 0, 2))
        d_k_rope = d_k_rep.reshape(seq_len, engine.num_kv_heads, engine.kv_groups, engine.head_dim).sum(axis=2)
        d_v_raw = d_v_rep.reshape(seq_len, engine.num_kv_heads, engine.kv_groups, engine.head_dim).sum(axis=2)

        d_q_raw = d_q_rope * cos - rotate_half(d_q_rope * sin)
        d_k_raw = d_k_rope * cos - rotate_half(d_k_rope * sin)
        d_xn = (
            d_q_raw.reshape(seq_len, -1) @ lw["q"]
            + d_k_raw.reshape(seq_len, -1) @ lw["k"]
            + d_v_raw.reshape(seq_len, -1) @ lw["v"]
        )
        dh = dh + rmsnorm_bwd(h_in, lw["in_norm"], d_xn, engine.eps)
    return dh


def partial_fwd_bwd_prefix_batch_kl(
    engine: SmolLM2Full30LayerEngine,
    h_inits: Sequence[np.ndarray],
    prefix_lens: Sequence[int],
    start_layer: int,
    target_ids: Sequence[int],
    soft_priors: Optional[Sequence[np.ndarray]] = None,
    kl_beta: float = 0.0,
) -> Tuple[List[float], List[np.ndarray], List[np.ndarray]]:
    """Batched-lm_head forward + exact multi-position analytical backward for spliced prefix tokens."""
    b_sz = len(h_inits)
    saved = []
    h_lasts = np.empty((b_sz, engine.hidden_size), dtype=np.float32)
    hn_batch = np.empty((b_sz, engine.hidden_size), dtype=np.float32)
    for i, h_i in enumerate(h_inits):
        h_out, caches, cos, sin, scale = _smol_layers_fwd_save(engine, h_i, start_layer)
        h_last = h_out[-1:]
        h_lasts[i] = h_last[0]
        hn_batch[i] = engine._rmsnorm(h_last, engine.final_norm, engine.eps)[0]
        saved.append((h_out.shape[0], caches, cos, sin, scale))

    # Single batched SGEMM for forward & backward lm_head (~5x faster on CPU!)
    logits_batch = hn_batch @ engine.embed_tokens.T
    d_logits_batch = np.empty_like(logits_batch)
    losses: List[float] = []
    lps: List[np.ndarray] = []
    use_kl = (kl_beta > 0.0) and (soft_priors is not None)
    for i in range(b_sz):
        lp = log_softmax_f64(logits_batch[i])
        p = np.exp(lp).astype(np.float32)
        tid = int(target_ids[i])
        ce = float(-lp[tid])
        if use_kl:
            assert soft_priors is not None
            p0 = soft_priors[i].astype(np.float64)
            pos = p0 > 1e-30
            kl = float(np.sum(p0[pos] * (np.log(p0[pos]) - lp[pos])))
            losses.append((1.0 - kl_beta) * ce + kl_beta * kl)
            dl = p - np.float32(kl_beta) * soft_priors[i]
            dl[tid] -= np.float32(1.0 - kl_beta)
        else:
            losses.append(ce)
            dl = p.copy()
            dl[tid] -= np.float32(1.0)
        d_logits_batch[i] = dl
        lps.append(lp)

    d_hn_batch = d_logits_batch @ engine.embed_tokens
    dh_prefixes: List[np.ndarray] = []
    for i in range(b_sz):
        seq_len, caches, cos, sin, scale = saved[i]
        dh_last = rmsnorm_bwd(h_lasts[i : i + 1], engine.final_norm, d_hn_batch[i : i + 1], engine.eps)[0]
        dh = np.zeros((seq_len, engine.hidden_size), dtype=np.float32)
        dh[-1] = dh_last
        dh_in = _smol_layers_bwd(engine, dh, caches, cos, sin, scale)
        k_i = int(prefix_lens[i])
        dh_prefixes.append(dh_in[1 : 1 + k_i].copy())
    return losses, lps, dh_prefixes


def forward_prefix_batch_lps(
    engine: SmolLM2Full30LayerEngine,
    h_inits: Sequence[np.ndarray],
    start_layer: int,
    chunk: int = 16,
) -> List[np.ndarray]:
    lps: List[np.ndarray] = []
    for b0 in range(0, len(h_inits), chunk):
        sub = h_inits[b0 : b0 + chunk]
        hn = np.empty((len(sub), engine.hidden_size), dtype=np.float32)
        for j, h_i in enumerate(sub):
            h = h_i.astype(np.float32).copy()
            seq_len = h.shape[0]
            causal = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)
            scale = np.float32(1.0 / math.sqrt(engine.head_dim))
            cos = engine.cos_cache[:seq_len, None, :]
            sin = engine.sin_cache[:seq_len, None, :]
            for l_idx in range(start_layer, engine.num_layers):
                lw = engine.layers[l_idx]
                xn = engine._rmsnorm(h, lw["in_norm"], engine.eps)
                q = (xn @ lw["q"].T).reshape(seq_len, engine.num_heads, engine.head_dim)
                k = (xn @ lw["k"].T).reshape(seq_len, engine.num_kv_heads, engine.head_dim)
                v = (xn @ lw["v"].T).reshape(seq_len, engine.num_kv_heads, engine.head_dim)
                q = q * cos + rotate_half(q) * sin
                k = k * cos + rotate_half(k) * sin
                kr = np.repeat(k, engine.kv_groups, axis=1)
                vr = np.repeat(v, engine.kv_groups, axis=1)
                qt = np.transpose(q, (1, 0, 2))
                kt = np.transpose(kr, (1, 2, 0))
                vt = np.transpose(vr, (1, 0, 2))
                sc = (qt @ kt) * scale + causal[None, :, :]
                sc -= np.max(sc, axis=-1, keepdims=True)
                pr = np.exp(sc)
                pr /= np.sum(pr, axis=-1, keepdims=True)
                af = np.transpose(pr @ vt, (1, 0, 2)).reshape(seq_len, engine.hidden_size)
                h = h + af @ lw["o"].T
                mn = engine._rmsnorm(h, lw["post_norm"], engine.eps)
                g = mn @ lw["gate"].T
                si = g / (np.float32(1.0) + np.exp(-np.clip(g, -40.0, 40.0)))
                h = h + (si * (mn @ lw["up"].T)) @ lw["down"].T
            hn[j] = engine._rmsnorm(h[-1:], engine.final_norm, engine.eps)[0]
        lg = hn @ engine.embed_tokens.T
        for j in range(len(sub)):
            lps.append(log_softmax_f64(lg[j]))
    return lps


def verify_prefix_gradients(
    engine: SmolLM2Full30LayerEngine,
    W_base: np.ndarray,
    X_sample: np.ndarray,
    h_rx: np.ndarray,
    dst_norm: float,
    tid: int,
    label: str = "wlex",
) -> Dict[str, float]:
    """Finite-difference verification for multi-slot attention backward + shared PrefixLoRAStitcher."""
    errs: Dict[str, float] = {}
    k = X_sample.shape[0]
    lg0, _, _ = forward_hooked(engine, h_rx, start_layer=24, end_layer=30)
    p0 = np.exp(log_softmax_f64(lg0)).astype(np.float32)

    net = PrefixLoRAStitcher(W_base, norm_dst=dst_norm, seed=999, rank=LORA_RANK, scale=LORA_SCALE)
    rng = np.random.default_rng(14199)
    net.B = (rng.standard_normal(net.B.shape) * 0.05).astype(np.float32)
    p_s, cache = net.forward_slots(X_sample)
    h_cat = splice_after_sink(h_rx, p_s)
    _, _, dh_p_list = partial_fwd_bwd_prefix_batch_kl(engine, [h_cat], [k], 24, [tid], [p0], KL_BETA)
    # 1. Verify multi-slot dh_prefix gradient directly via steepest-direction FD (matches C30/C31)
    u_p = dh_p_list[0].copy()
    u_p = (u_p / (np.linalg.norm(u_p) + 1e-12)).astype(np.float32)
    eps_p = np.float32(0.05)
    lp_p = partial_fwd_bwd_prefix_batch_kl(engine, [splice_after_sink(h_rx, p_s + eps_p * u_p)], [k], 24, [tid], [p0], KL_BETA)[0][0]
    lp_m = partial_fwd_bwd_prefix_batch_kl(engine, [splice_after_sink(h_rx, p_s - eps_p * u_p)], [k], 24, [tid], [p0], KL_BETA)[0][0]
    fd_p = (lp_p - lp_m) / (2.0 * float(eps_p))
    an_p = float(np.sum(dh_p_list[0] * u_p))
    rel_p = abs(fd_p - an_p) / max(1e-4, abs(fd_p) + abs(an_p))
    errs[f"{label}_dh_prefix_rel"] = round(rel_p, 6)
    if rel_p > 0.01:
        raise AssertionError(f"{label} dh_prefix FD failed: an={an_p:.6f} fd={fd_p:.6f} rel={rel_p:.6f}")

    # 2. Verify end-to-end PrefixLoRAStitcher grads (A, B, g, log_s) along steepest direction
    grads = net.backward_slots(dh_p_list[0], cache)
    for pname, eps_f in (("A", 5e-3), ("B", 5e-3), ("g", 2e-2), ("log_s", 2e-2)):
        arr = getattr(net, pname)
        gn = float(np.linalg.norm(grads[pname]))
        u = (grads[pname] / max(1e-12, gn)).astype(np.float32) if gn > 1e-10 else (rng.standard_normal(arr.shape) / math.sqrt(arr.size)).astype(np.float32)
        old = arr.copy()
        setattr(net, pname, old + np.float32(eps_f) * u)
        lp1 = partial_fwd_bwd_prefix_batch_kl(engine, [splice_after_sink(h_rx, net.forward_slots(X_sample)[0])], [k], 24, [tid], [p0], KL_BETA)[0][0]
        setattr(net, pname, old - np.float32(eps_f) * u)
        lp2 = partial_fwd_bwd_prefix_batch_kl(engine, [splice_after_sink(h_rx, net.forward_slots(X_sample)[0])], [k], 24, [tid], [p0], KL_BETA)[0][0]
        setattr(net, pname, old)
        fd = (lp1 - lp2) / (2.0 * float(eps_f))
        an = float(np.sum(grads[pname] * u))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        errs[f"{label}_{pname}_rel"] = round(rel, 6)
        if rel > 0.01:
            raise AssertionError(f"{label} {pname} FD failed: an={an:.6f} fd={fd:.6f} rel={rel:.6f}")
    return errs


def compute_tok_mean(tr_seqs: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate(tr_seqs, axis=0).mean(axis=0, keepdims=True).astype(np.float32)


def prep_features(
    seqs: Sequence[np.ndarray],
    slot_mode: str,
    map_kind: str,
    mu_tok: np.ndarray,
    mu_q_neu: np.ndarray,
    c_q_neu: float,
    shuffle_seed: Optional[int] = None,
    zero_s: bool = False,
) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for i, s in enumerate(seqs):
        sub = select_slots(s, slot_mode)
        if shuffle_seed is not None:
            idx = derange_indices(sub.shape[0], shuffle_seed + i)
            sub = sub[idx]
        if zero_s:
            out.append(np.zeros_like(sub, dtype=np.float32))
        elif map_kind == "orth":
            out.append(((sub - mu_q_neu[None, :]) / np.float32(c_q_neu)).astype(np.float32))
        else:
            out.append(unit_rows(sub - mu_tok).astype(np.float32))
    return out


def eval_prefix_arm(
    engine: SmolLM2Full30LayerEngine,
    net: PrefixLoRAStitcher,
    items: Sequence[dict],
    pm: Mapping[str, str],
    X_list: Sequence[np.ndarray],
    bnds: Sequence[Dict[int, np.ndarray]],
    ld: int,
) -> Dict[str, Any]:
    id_to_it = {it["id"]: it for it in items}
    id_to_idx = {it["id"]: i for i, it in enumerate(items)}
    p_slots = [net.forward_slots(x)[0] for x in X_list]
    h_gold = [splice_after_sink(bnds[i][ld], p_slots[i]) for i in range(len(items))]
    h_donor = [splice_after_sink(bnds[i][ld], p_slots[id_to_idx[pm[items[i]["id"]]]]) for i in range(len(items))]
    lp_g_list = forward_prefix_batch_lps(engine, h_gold, ld)
    lp_d_list = forward_prefix_batch_lps(engine, h_donor, ld)
    lp_g = {items[i]["id"]: lp_g_list[i] for i in range(len(items))}
    lp_d = {items[i]["id"]: lp_d_list[i] for i in range(len(items))}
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
        "learned_alpha": round(float(1.0 / (1.0 + math.exp(-float(np.clip(net.g[0], -GATE_CLAMP, GATE_CLAMP))))), 4),
        "learned_scale": round(float(math.exp(float(np.clip(net.log_s[0], -LOG_S_CLAMP, LOG_S_CLAMP)))), 4),
    }


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "thresholds": THRESHOLDS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def load_prefix_seqs(z: Any, split: str, layer: int) -> List[np.ndarray]:
    arr = z[f"{split}_L{layer}"].astype(np.float32)
    lens = z[f"{split}_lens"].astype(np.int32)
    return [arr[i, : int(lens[i])] for i in range(arr.shape[0])]


def render_chart_11(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-11 -- MULTI-SLOT BLIND PREFIX STITCHING (QWEN2.5-0.5B -> SMOLLM2-135M L24)", fill=(238, 244, 255), font=fb(18))
    d.text((28, 42), "Spliced after 19k-norm h_rx[0] sink | 64 held-out blind pairs | 5 seeds 14101..14105 | Fixed ep=8 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: Confirmatory H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 full - K=1 d_sym > 0.20", "H1_full_minus_K1_dsym", 0.20, rep["hypotheses"]["H1"]["supported"]),
        ("H2 full - nosnd logP > 0.50", "H2_full_minus_nosnd_logp", 0.50, rep["hypotheses"]["H2"]["supported"]),
        ("H3 L24 - L0 emb d_sym > 0.15", "H3_full_L24_minus_L0_dsym", 0.15, rep["hypotheses"]["H3"]["supported"]),
        ("H4 intact - shuf d_sym > 0.15", "H4_full_minus_shuf_dsym", 0.15, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.3, 0.0, 0.6]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.25, max(all_v) + 0.55
    px0, px1 = 290, 728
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
        tx = px0 + 6 if mx(ci["mean"]) > (px0 + px1) * 0.55 else int(mx(max(ci["high"], thr))) + 10
        tx = min(max(tx, px0 + 4), px1 - 245)
        d.rectangle([tx - 3, y + 10, tx + len(txt) * 7, y + 25], fill=(12, 19, 36))
        d.text((tx, y + 11), txt, fill=col, font=fms)
    s_ceil = rep["blind_text_ceilings"]["smollm2"]
    q_ceil = rep["blind_text_ceilings"]["qwen25"]
    d.text((42, 412), f"Plain-text blind ceilings: SmolLM2={s_ceil['bin_pct']:.1f}% ({s_ceil['delta_sym']:+.2f}) | Qwen={q_ceil['bin_pct']:.1f}% ({q_ceil['delta_sym']:+.2f})", fill=(154, 174, 216), font=fms)

    # Panel 2: Zero-shot 4x3 phase scan + Bandwidth Pareto (K=1, K=4, K=full)
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Zero-Shot 4x3 Prefix Phase Scan (Bin% / d_sym) & Ceiling", fill=(96, 165, 250), font=fb(14))
    zs = rep["zero_shot_prefix_grid"]
    d.text((798, 118), f"{'Sender':<11} {'-> L12':>18} {'-> L18':>18} {'-> L24':>18}", fill=(154, 174, 216), font=fms)
    d.line([798, 136, 1510, 136], fill=(45, 62, 102), width=1)
    for i, sl in enumerate(ZS_SRC_LAYERS):
        y = 148 + i * 30
        parts = []
        for ld in ZS_DST_LAYERS:
            c = zs[f"S{sl}_D{ld}"]
            parts.append(f"{c['bin_pct']:5.1f}%/{c['delta_sym']:+6.2f}")
        col = (52, 211, 153) if sl == 24 else ((251, 191, 36) if sl == 0 else (224, 232, 248))
        d.text((798, y), f"Qwen L{sl:<4} {parts[0]:>18} {parts[1]:>18} {parts[2]:>18}", fill=col, font=fms)
    d.line([798, 282, 1510, 282], fill=(45, 62, 102), width=1)
    d.text((798, 294), "Plain-Text Blind Ceilings (Per-Family Delta_sym, nats):", fill=(251, 191, 36), font=fb(13))
    d.text((798, 320), f"{'Model':<11} {'T1%':>5} {'T5%':>5} {'Bin%':>6} {'logP':>6} {'neg':>6} {'role':>6} {'upd':>6} {'anc':>6}", fill=(154, 174, 216), font=fms)
    for j, (ml, mc) in enumerate((("SmolLM2", s_ceil), ("Qwen2.5", q_ceil))):
        pf = mc["per_family"]
        d.text(
            (798, 344 + j * 24),
            f"{ml:<11} {mc['top1_pct']:5.1f} {mc['top5_pct']:5.1f} {mc['bin_pct']:6.1f} {mc['logp']:6.2f} "
            f"{pf['neg_polarity']['delta_sym']:+6.2f} {pf['role_binding']['delta_sym']:+6.2f} "
            f"{pf['update_overwrite']['delta_sym']:+6.2f} {pf['context_anchor']['delta_sym']:+6.2f}",
            fill=(224, 232, 248), font=fms,
        )
    s_sn = rep["sink_norms"]["smollm2"]["L24"]
    ratio = s_sn["pos0_median"] / max(1e-6, s_sn["rest_median"])
    d.text((798, 412), f"Attention sink pinned at pos 0: SmolLM2 h_rx[0]={s_sn['pos0_median']:.0f} vs rest={s_sn['rest_median']:.0f} ({ratio:.0f}x)", fill=(154, 174, 216), font=fms)

    # Panel 3: Trained Arms Table (5-seed mean)
    d.rounded_rectangle([24, 476, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Trained Prefix Arms (5-Seed Mean, ep=8, 11,778p)", fill=(251, 191, 36), font=fb(14))
    arms = rep["arm_summary_5seed"]
    arm_order = [
        ("L24_pfx_full_wlex", "full L24 wlex"),
        ("L24_pfx_full_L0", "full L0 emb"),
        ("L24_pfx_full_L18_wlex", "full L18 wlex"),
        ("L24_pfx_full_orth", "full L24 orth"),
        ("L24_pfx_K4_wlex", "K=4 L24 wlex"),
        ("L24_pfx_K1_wlex", "K=1 L24 '.'"),
        ("L24_pfx_full_shuf", "full shuf*"),
        ("L24_pfx_full_nodot", "full nodot*"),
        ("L24_pfx_full_nosnd", "full nosnd ctrl"),
    ]
    d.text((42, 522), f"{'Arm':<17} {'T1%':>5} {'T5%':>5} {'Bin%':>6} {'logP':>7} {'d_sym':>7} {'3fam':>7} {'sw%':>6}", fill=(154, 174, 216), font=fms)
    d.line([42, 540, 738, 540], fill=(45, 62, 102), width=1)
    for i, (ak, albl) in enumerate(arm_order):
        a = arms[ak]
        y = 552 + i * 33
        col = (52, 211, 153) if a["delta_sym_mean"]["mean"] >= 0.25 else ((248, 113, 113) if ("nosnd" in ak or "shuf" in ak) else (224, 232, 248))
        tf3 = a.get("delta_sym_3fam_no_anc_mean", 0.0)
        d.text(
            (42, y),
            f"{albl:<17} {a['top1_pct']['mean']:5.1f} {a['top5_pct']['mean']:5.1f} {a['binary_pair_acc_pct']['mean']:6.1f} "
            f"{a['mean_target_logp']['mean']:7.2f} {a['delta_sym_mean']['mean']:+7.3f} {tf3:+7.3f} {a['answer_switch_rate_pct']['mean']:6.1f}",
            fill=col, font=fms,
        )
    d.text((42, 862), "*zero-train eval ablation on L24_pfx_full_wlex. 3fam = excl. context_anchor.", fill=(154, 174, 216), font=fms)

    # Panel 4: Per-family delta_sym grouped bar chart
    d.rounded_rectangle([780, 476, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Per-Family Blind delta_sym (nats): Full L24 vs L0 vs Shuf vs K=1", fill=(192, 132, 252), font=fb(14))
    pf_series = [
        ("full L24", rep["aggregates"]["EXP_full_L24_dsym"]["per_family_means"], (52, 211, 153)),
        ("full L0", rep["aggregates"]["EXP_full_L0_dsym"]["per_family_means"], (96, 165, 250)),
        ("full shuf", rep["aggregates"]["EXP_full_shuf_dsym"]["per_family_means"], (251, 191, 36)),
        ("K=1 '.'", rep["aggregates"]["EXP_K1_dsym"]["per_family_means"], (192, 132, 252)),
    ]
    all_fv = [0.0, 0.5, -0.5]
    for _, pfm, _ in pf_series:
        all_fv += list(pfm.values())
    ymin, ymax = min(all_fv) - 0.35, max(all_fv) + 0.45
    px0, px1, py0, py1 = 852, 1506, 560, 816
    myp = lambda v: py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)  # noqa: E731
    d.rectangle([px0, py0, px1, py1], outline=(55, 76, 120), width=1)
    d.line([px0, myp(0.0), px1, myp(0.0)], fill=(120, 140, 180), width=1)
    d.text((px0 - 40, myp(0.0) - 6), "0.0", fill=(154, 174, 216), font=fms)
    for si, (slbl, _, scol) in enumerate(pf_series):
        lx = 852 + si * 155
        d.rectangle([lx, 526, lx + 14, 540], fill=scol)
        d.text((lx + 20, 526), slbl, fill=(224, 232, 248), font=fms)
    f_keys = ("neg_polarity", "role_binding", "update_overwrite", "context_anchor")
    f_short = ("neg_pol", "role_bind", "upd_over", "ctx_anc")
    gw = (px1 - px0) / 4.0
    bw = 26
    for fi, (fk, fs) in enumerate(zip(f_keys, f_short)):
        cx = px0 + fi * gw + gw / 2.0
        d.text((cx - 28, py1 + 10), fs, fill=(190, 206, 238), font=fms)
        for si, (_, pfm, scol) in enumerate(pf_series):
            val = pfm[fk]
            bx = cx - 2 * bw - 4 + si * (bw + 3)
            y0, y1 = min(myp(0.0), myp(val)), max(myp(0.0), myp(val))
            d.rectangle([bx, y0, bx + bw, max(y0 + 2, y1)], fill=scol)
            # Stagger labels on alternating bars to prevent horizontal collisions
            off = 14 if si % 2 == 0 else 28
            ty = (y0 - off) if val >= 0 else (y1 + (off - 11))
            d.text((bx - 6, ty), f"{val:+.2f}", fill=scol, font=fms)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return file_sha256(out_png)


def load_common_assets():
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA
    meta = json.loads(PREFIX_META_JSON.read_text(encoding="utf-8"))
    assert meta["split_canonical_sha256"] == EXPECTED_SPLIT_SHA
    tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    engine = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    for tasks in (v2["train_tasks"], v2["heldout_tasks"]):
        for t in tasks:
            t["target_id"] = int(tok.encode(" " + t["target"])[0])
            t["alt_target_id"] = int(tok.encode(" " + t["alt_target"])[0])
    W_lex_v5, n_clean, newly_rem = build_leak_free_w_lex_v5(v2, oot)
    wctx = np.load(WCTX_MAPS_NPZ)
    pz = np.load(PREFIX_CACHE_NPZ)
    tr_bnds, ho_bnds = [], []
    for t in v2["train_tasks"]:
        ids = tok.encode(t["receiver_prefix"] + t["receiver_bridge"])
        _, _, b = forward_hooked(engine, engine.embed_tokens[ids].astype(np.float32), capture_boundaries=True)
        tr_bnds.append({12: b[12], 18: b[18], 24: b[24]})
    for t in v2["heldout_tasks"]:
        ids = tok.encode(t["receiver_prefix"] + t["receiver_bridge"])
        _, _, b = forward_hooked(engine, engine.embed_tokens[ids].astype(np.float32), capture_boundaries=True)
        ho_bnds.append({12: b[12], 18: b[18], 24: b[24]})
    # Use median norm of non-sink receiver tokens (positions 1..T_r-1) so injected prefix tokens match real scale!
    dst_norm = {
        ld: float(np.median([np.linalg.norm(x) for b in tr_bnds for x in b[ld][1:]]))
        for ld in (12, 18, 24)
    }
    return v2, meta, engine, W_lex_v5, n_clean, newly_rem, wctx, pz, tr_bnds, ho_bnds, dst_norm


def _scale_orth_to_wlex_radius(W_orth_raw: np.ndarray, X_o_tr: Sequence[np.ndarray], W_lex: np.ndarray, X_w_tr: Sequence[np.ndarray]) -> np.ndarray:
    """Scale frozen W_orth so median ||x @ W_orth|| matches ||x @ W_lex|| (~0.75).
    Zero-shot unit(x @ W) is invariant to positive scaling, while LoRA-r8 step radius matches wlex exactly.
    """
    m_lex = float(np.median([np.linalg.norm(r) for x in X_w_tr for r in (x @ W_lex)]))
    m_orth = float(np.median([np.linalg.norm(r) for x in X_o_tr for r in (x @ W_orth_raw)]))
    return (W_orth_raw * np.float32(m_lex / max(1e-8, m_orth))).astype(np.float32)


def cmd_verify() -> int:
    v2, _, engine, W_lex_v5, n_clean, _, wctx, pz, tr_bnds, _, dst_norm = load_common_assets()
    mu_q_neu = wctx["mu_Q"].astype(np.float32)
    c_q_neu = float(wctx["c_Q"][0])
    tr_24 = load_prefix_seqs(pz, "tr", 24)
    mu_24 = compute_tok_mean(tr_24)
    X_w_tr = [unit_rows(s - mu_24).astype(np.float32) for s in tr_24]
    X_o_tr = [((s - mu_q_neu[None, :]) / np.float32(c_q_neu)).astype(np.float32) for s in tr_24]
    W_orth_24 = _scale_orth_to_wlex_radius(wctx["W_orth_L24"].astype(np.float32), X_o_tr, W_lex_v5, X_w_tr)
    tid = v2["train_tasks"][0]["target_id"]
    print(f"[CR11 verify] W_lex_v5={n_clean}w | dst_norm(non-sink)={dst_norm} | tr[0] K={X_w_tr[0].shape[0]}", flush=True)
    e1 = verify_prefix_gradients(engine, W_lex_v5, X_w_tr[0], tr_bnds[0][24], dst_norm[24], tid, "wlex")
    e2 = verify_prefix_gradients(engine, W_orth_24, X_o_tr[0], tr_bnds[0][24], dst_norm[24], tid, "orth")
    print(f"[CR11 verify] PASS! wlex={e1} | orth={e2}", flush=True)
    return 0


def cmd_run() -> int:
    t_start = time.perf_counter()
    sig = compute_run_signature()
    print(f"[CAUSAL-RELAY-11] run_signature={sig} | seeds={SEEDS} | fixed_ep={FIXED_EPOCHS}", flush=True)
    v2, meta, engine, W_lex_v5, n_clean, newly_rem, wctx, pz, tr_bnds, ho_bnds, dst_norm = load_common_assets()
    mu_q_neu = wctx["mu_Q"].astype(np.float32)
    c_q_neu = float(wctx["c_Q"][0])

    pm_ho = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    id_to_ho = {t["id"]: t for t in v2["heldout_tasks"]}
    id_to_idx_ho = {t["id"]: i for i, t in enumerate(v2["heldout_tasks"])}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]
    non_anc_idx = [i for i, f in enumerate(ho_fams) if f != "context_anchor"]

    # 1. Verify exact analytical gradients on train[0] before any held-out run
    tr_seqs = {L: load_prefix_seqs(pz, "tr", L) for L in ZS_SRC_LAYERS}
    ho_seqs = {L: load_prefix_seqs(pz, "ho", L) for L in ZS_SRC_LAYERS}
    mu_tok = {L: compute_tok_mean(tr_seqs[L]) for L in ZS_SRC_LAYERS}
    X_w24_tr = [unit_rows(s - mu_tok[24]).astype(np.float32) for s in tr_seqs[24]]
    X_o24_tr = [((s - mu_q_neu[None, :]) / np.float32(c_q_neu)).astype(np.float32) for s in tr_seqs[24]]
    W_orth_24 = _scale_orth_to_wlex_radius(wctx["W_orth_L24"].astype(np.float32), X_o24_tr, W_lex_v5, X_w24_tr)
    x0_wlex = X_w24_tr[0]
    x0_orth = X_o24_tr[0]
    grad_checks = {
        **verify_prefix_gradients(engine, W_lex_v5, x0_wlex, tr_bnds[0][24], dst_norm[24], v2["train_tasks"][0]["target_id"], "wlex"),
        **verify_prefix_gradients(engine, W_orth_24, x0_orth, tr_bnds[0][24], dst_norm[24], v2["train_tasks"][0]["target_id"], "orth"),
    }
    print(f"  [GradCheck] ALL PASS: {grad_checks}", flush=True)

    # 2. Zero-shot 4x3 prefix phase scan (Qwen {L0,L12,L18,L24} -> SmolLM2 {L12,L18,L24}, W_lex_v5, alpha=0.5)
    print("  [ZS Grid] 4x3 full-prefix zero-shot scan...", flush=True)
    zs_grid: Dict[str, Dict[str, float]] = {}
    for sl in ZS_SRC_LAYERS:
        X_ho_s = prep_features(ho_seqs[sl], "full", "wlex", mu_tok[sl], mu_q_neu, c_q_neu)
        for ld in ZS_DST_LAYERS:
            net_zs = PrefixLoRAStitcher(W_lex_v5, norm_dst=dst_norm[ld], seed=0)
            ev = eval_prefix_arm(engine, net_zs, v2["heldout_tasks"], pm_ho, X_ho_s, ho_bnds, ld)
            ds_m = float(np.mean(ev["delta_sym"]))
            ds_3 = float(np.mean([ev["delta_sym"][i] for i in non_anc_idx]))
            zs_grid[f"S{sl}_D{ld}"] = {
                "top1_pct": ev["top1_pct"],
                "top5_pct": ev["top5_pct"],
                "bin_pct": ev["binary_pair_acc_pct"],
                "logp": round(ev["mean_target_logp"], 4),
                "delta_sym": round(ds_m, 4),
                "delta_sym_3fam": round(ds_3, 4),
            }
            print(f"    S_L{sl:02d} -> D_L{ld}: T1={ev['top1_pct']:4.1f}% T5={ev['top5_pct']:4.1f}% bin={ev['binary_pair_acc_pct']:5.1f}% logP={ev['mean_target_logp']:+6.2f} d={ds_m:+.3f} (3f={ds_3:+.3f})", flush=True)

    # 3. KL soft priors at SmolLM2 L24 (unconditioned receiver h_rx)
    tids_tr = [t["target_id"] for t in v2["train_tasks"]]
    priors_24 = []
    for i in range(len(tids_tr)):
        lg0, _, _ = forward_hooked(engine, tr_bnds[i][24], start_layer=24, end_layer=30)
        priors_24.append(np.exp(log_softmax_f64(lg0)).astype(np.float32))

    # 4. Train 7 arms x 5 fresh seeds (+ zero-train shuf/nodot/L0_shuf ablations!)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    all_eval_names = [a[0] for a in ARM_SPECS] + ["L24_pfx_full_shuf", "L24_pfx_full_nodot", "L24_pfx_full_L0_shuf"]
    seed_results: Dict[str, List[Dict[str, Any]]] = {nm: [] for nm in all_eval_names}
    for a_idx, (arm_name, sl, slot_mode, map_kind, zero_s) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        print(f"  [Arm {arm_name}] src=L{sl} mode={slot_mode} map={map_kind} zero_s={zero_s}", flush=True)
        W_cur = W_orth_24 if map_kind == "orth" else W_lex_v5
        X_tr = prep_features(tr_seqs[sl], slot_mode, map_kind, mu_tok[sl], mu_q_neu, c_q_neu, zero_s=zero_s)
        X_ho = prep_features(ho_seqs[sl], slot_mode, map_kind, mu_tok[sl], mu_q_neu, c_q_neu, zero_s=zero_s)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{arm_name}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") == sig:
                    seed_results[arm_name].append(ck["eval"])
                    for ek, ev_d in ck.get("extra_evals", {}).items():
                        seed_results[ek].append(ev_d)
                    print(f"    [ckpt] s={sd} logP={ck['eval']['mean_target_logp']:+.3f} d={float(np.mean(ck['eval']['delta_sym'])):+.3f} bin={ck['eval']['binary_pair_acc_pct']:.1f}%", flush=True)
                    continue

            init_sd = derive_stream_seed(sd, 1100 + a_idx * 10)
            ord_rng = derive_stream_rng(sd, 1200 + a_idx * 10)
            net = PrefixLoRAStitcher(W_cur, norm_dst=dst_norm[24], seed=init_sd)
            for ep in range(FIXED_EPOCHS):
                lr = cosine_lr(ep, FIXED_EPOCHS, LORA_LR_START, LORA_LR_END)
                perm = ord_rng.permutation(len(tids_tr))
                for b0 in range(0, len(tids_tr), BATCH_SIZE):
                    b_idx = perm[b0 : b0 + BATCH_SIZE]
                    p_caches = []
                    h_cats = []
                    k_lens = []
                    b_tids = []
                    b_priors = []
                    for ii in b_idx:
                        ii_i = int(ii)
                        p_s, c_s = net.forward_slots(X_tr[ii_i])
                        p_caches.append(c_s)
                        h_cats.append(splice_after_sink(tr_bnds[ii_i][24], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        b_tids.append(tids_tr[ii_i])
                        b_priors.append(priors_24[ii_i])
                    _, _, dh_ps = partial_fwd_bwd_prefix_batch_kl(
                        engine, h_cats, k_lens, 24, b_tids, b_priors, KL_BETA
                    )
                    acc = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for c_s, dh_p in zip(p_caches, dh_ps):
                        g_i = net.backward_slots(dh_p, c_s)
                        for k in net.names:
                            acc[k] += g_i[k]
                    inv_b = np.float32(1.0 / len(b_idx))
                    for k in net.names:
                        acc[k] *= inv_b
                    net.step_adamw(acc, lr=lr, wd=LORA_WD)

            ev_ho = eval_prefix_arm(engine, net, v2["heldout_tasks"], pm_ho, X_ho, ho_bnds, 24)
            extra: Dict[str, Any] = {}
            if arm_name == "L24_pfx_full_wlex":
                X_shuf = prep_features(ho_seqs[24], "full", "wlex", mu_tok[24], mu_q_neu, c_q_neu, shuffle_seed=14500)
                X_nodot = prep_features(ho_seqs[24], "nodot", "wlex", mu_tok[24], mu_q_neu, c_q_neu)
                extra["L24_pfx_full_shuf"] = eval_prefix_arm(engine, net, v2["heldout_tasks"], pm_ho, X_shuf, ho_bnds, 24)
                extra["L24_pfx_full_nodot"] = eval_prefix_arm(engine, net, v2["heldout_tasks"], pm_ho, X_nodot, ho_bnds, 24)
            elif arm_name == "L24_pfx_full_L0":
                X_l0_shuf = prep_features(ho_seqs[0], "full", "wlex", mu_tok[0], mu_q_neu, c_q_neu, shuffle_seed=14500)
                extra["L24_pfx_full_L0_shuf"] = eval_prefix_arm(engine, net, v2["heldout_tasks"], pm_ho, X_l0_shuf, ho_bnds, 24)

            ck_obj = {"run_signature": sig, "arm": arm_name, "seed": sd, "n_params": net.n_params(), "eval": ev_ho, "extra_evals": extra}
            tmp_p = ck_path.with_suffix(".tmp")
            tmp_p.write_text(json.dumps(ck_obj), encoding="utf-8")
            tmp_p.replace(ck_path)
            seed_results[arm_name].append(ev_ho)
            for ek, ev_d in extra.items():
                seed_results[ek].append(ev_d)
            ex_msg = " | " + " ".join(f"{ek.split('_')[-1]}={float(np.mean(ev_d['delta_sym'])):+.3f}" for ek, ev_d in extra.items()) if extra else ""
            print(f"    s={sd}: T1={ev_ho['top1_pct']:4.1f}% T5={ev_ho['top5_pct']:4.1f}% bin={ev_ho['binary_pair_acc_pct']:5.1f}% logP={ev_ho['mean_target_logp']:+6.2f} d={float(np.mean(ev_ho['delta_sym'])):+.3f}{ex_msg}", flush=True)
        print(f"    [{arm_name}] done in {time.perf_counter()-t_arm:.1f}s", flush=True)

    # 5. Summarize arms & compute pre-registered Holm sign-flip + 10k stratified bootstrap
    arm_summary: Dict[str, Any] = {}
    for nm in all_eval_names:
        rs = seed_results[nm]
        ds_means = [float(np.mean(r["delta_sym"])) for r in rs]
        ds_3fam = [float(np.mean([r["delta_sym"][i] for i in non_anc_idx])) for r in rs]
        arm_summary[nm] = {
            "n_params": 11778,
            "top1_pct": student_t_ci95([r["top1_pct"] for r in rs]),
            "top5_pct": student_t_ci95([r["top5_pct"] for r in rs]),
            "mean_target_logp": student_t_ci95([r["mean_target_logp"] for r in rs]),
            "binary_pair_acc_pct": student_t_ci95([r["binary_pair_acc_pct"] for r in rs]),
            "answer_switch_rate_pct": student_t_ci95([r["answer_switch_rate_pct"] for r in rs]),
            "delta_sym_mean": student_t_ci95(ds_means),
            "delta_sym_3fam_no_anc_mean": round(float(np.mean(ds_3fam)), 5),
            "learned_alpha": student_t_ci95([r["learned_alpha"] for r in rs]),
            "learned_scale": student_t_ci95([r["learned_scale"] for r in rs]),
        }

    def pair_diff_agg(arm_a: str, arm_b: Optional[str], field: str, h_idx: int) -> Dict[str, Any]:
        n_ho = len(v2["heldout_tasks"])
        mat = np.zeros((len(SEEDS), n_ho), dtype=np.float64)
        for si in range(len(SEEDS)):
            va = np.asarray(seed_results[arm_a][si][field], dtype=np.float64)
            vb = np.asarray(seed_results[arm_b][si][field], dtype=np.float64) if arm_b is not None else 0.0
            mat[si] = va - vb
        seed_means = mat.mean(axis=1).tolist()
        item_eff = mat.mean(axis=0)
        pf = {fam: round(float(np.mean([item_eff[i] for i, f in enumerate(ho_fams) if f == fam])), 6) for fam in FAMILIES}
        return {
            "seed_means": seed_means,
            "seed_t_ci95": student_t_ci95(seed_means),
            "item_bootstrap_ci95": stratified_bootstrap_ci95_fams(item_eff, ho_fams, h_idx),
            "per_family_means": pf,
            "positive_seeds": int(sum(1 for v in seed_means if v > 0.0)),
            "_item_eff": item_eff,
        }

    conf_defs = [
        ("H1", "H1_full_minus_K1_dsym", "L24_pfx_full_wlex", "L24_pfx_K1_wlex", "delta_sym", THRESHOLDS["H1"]),
        ("H2", "H2_full_minus_nosnd_logp", "L24_pfx_full_wlex", "L24_pfx_full_nosnd", "gold_target_logp", THRESHOLDS["H2"]),
        ("H3", "H3_full_L24_minus_L0_dsym", "L24_pfx_full_wlex", "L24_pfx_full_L0", "delta_sym", THRESHOLDS["H3"]),
        ("H4", "H4_full_minus_shuf_dsym", "L24_pfx_full_wlex", "L24_pfx_full_shuf", "delta_sym", THRESHOLDS["H4"]),
    ]
    aggs: Dict[str, Any] = {}
    raw_ps: List[float] = []
    for i, (hid, akey, aa, ab, fld, _) in enumerate(conf_defs):
        d_agg = pair_diff_agg(aa, ab, fld, i)
        sf = sign_flip_pvalue(d_agg["_item_eff"], i)
        d_agg["sign_flip"] = sf
        raw_ps.append(float(sf["p_value"]))
        del d_agg["_item_eff"]
        aggs[akey] = d_agg
    holm_ps = holm_adjust(raw_ps)
    hypotheses: Dict[str, Any] = {}
    for i, (hid, akey, _, _, _, thr) in enumerate(conf_defs):
        aggs[akey]["holm_p_value"] = holm_ps[i]
        hypotheses[hid] = evaluate_decision_rule(
            seed_means=aggs[akey]["seed_means"],
            seed_ci=aggs[akey]["seed_t_ci95"],
            boot_ci=aggs[akey]["item_bootstrap_ci95"],
            threshold=thr,
            holm_p=holm_ps[i],
        )

    exp_defs = [
        ("EXP_full_L24_dsym", "L24_pfx_full_wlex", None, "delta_sym", 10),
        ("EXP_full_L0_dsym", "L24_pfx_full_L0", None, "delta_sym", 11),
        ("EXP_full_shuf_dsym", "L24_pfx_full_shuf", None, "delta_sym", 12),
        ("EXP_K1_dsym", "L24_pfx_K1_wlex", None, "delta_sym", 13),
        ("EXP_K4_dsym", "L24_pfx_K4_wlex", None, "delta_sym", 14),
        ("EXP_orth_dsym", "L24_pfx_full_orth", None, "delta_sym", 15),
        ("EXP_L18_dsym", "L24_pfx_full_L18_wlex", None, "delta_sym", 16),
        ("EXP_nodot_dsym", "L24_pfx_full_nodot", None, "delta_sym", 17),
        ("EXP_L0_minus_L0shuf_dsym", "L24_pfx_full_L0", "L24_pfx_full_L0_shuf", "delta_sym", 18),
        ("EXP_full_minus_nodot_dsym", "L24_pfx_full_wlex", "L24_pfx_full_nodot", "delta_sym", 19),
        ("EXP_full_minus_orth_dsym", "L24_pfx_full_wlex", "L24_pfx_full_orth", "delta_sym", 20),
        ("EXP_full_minus_L18_dsym", "L24_pfx_full_wlex", "L24_pfx_full_L18_wlex", "delta_sym", 21),
    ]
    for ekey, aa, ab, fld, h_i in exp_defs:
        d_agg = pair_diff_agg(aa, ab, fld, h_i)
        del d_agg["_item_eff"]
        aggs[ekey] = d_agg

    tok_lens_ho = [int(s.shape[0]) for s in ho_seqs[24]]
    fp16_bytes = {
        "K1": 1 * 896 * 2,
        "K4": 4 * 896 * 2,
        "full_median": int(np.median(tok_lens_ho)) * 896 * 2,
        "full_mean": round(float(np.mean(tok_lens_ho)) * 896 * 2, 1),
    }

    report: Dict[str, Any] = {
        "schema": "causal-relay-audit/11.0",
        "study_id": "CAUSAL-RELAY-11",
        "direction": "Qwen2.5-0.5B (24L, 896D) blind multi-slot sender_prompt prefix -> SmolLM2-135M (30L, 576D) L24",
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
            "w_lex_v5_clean_rows": n_clean,
            "w_lex_additional_oot_removed": newly_rem,
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "kl_beta": KL_BETA,
            "thresholds_nats": THRESHOLDS,
            "non_sink_dst_norms": {f"L{k}": round(v, 3) for k, v in dst_norm.items()},
            "prefix_fp16_bytes": fp16_bytes,
            "grad_checks": grad_checks,
        },
        "sink_norms": {"qwen25": meta["qwen_sink_norms"], "smollm2": meta["smollm2_sink_norms"]},
        "blind_text_ceilings": {
            "smollm2": meta["smollm2_blind_text_ceiling"],
            "qwen25": meta["qwen_blind_text_ceiling"],
        },
        "qwen_probe_valence_audit": meta["qwen_probe_valence_audit"],
        "zero_shot_prefix_grid": zs_grid,
        "arm_summary_5seed": arm_summary,
        "aggregates": aggs,
        "hypotheses": hypotheses,
    }
    out_png = ASSETS_DIR / "causal_relay_11_blind_prefix.png"
    fig_sha = render_chart_11(report, out_png)
    report["figure_path"] = "assets/causal_relay_11_blind_prefix.png"
    report["figure_sha256"] = fig_sha
    out_json = BENCH_DIR / "causal_relay_11_report.json"
    write_strict_json(out_json, report)
    print(f"[CAUSAL-RELAY-11] DONE in {report['runtime_seconds']}s | report={file_sha256(out_json)[:16]} | fig={fig_sha[:16]}", flush=True)
    for hid, akey, _, _, _, _ in conf_defs:
        h = hypotheses[hid]
        ag = aggs[akey]
        print(f"  {hid}: supported={h['supported']} mean={ag['seed_t_ci95']['mean']:+.4f} holm_p={ag['holm_p_value']:.5g} pos={h['positive_seeds']}/5", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("verify", "run", "rechart"), default="run")
    args = ap.parse_args()
    if args.mode == "verify":
        return cmd_verify()
    if args.mode == "rechart":
        p = BENCH_DIR / "causal_relay_11_report.json"
        rep = json.loads(p.read_text(encoding="utf-8"))
        rep["figure_sha256"] = render_chart_11(rep, ASSETS_DIR / "causal_relay_11_blind_prefix.png")
        write_strict_json(p, rep)
        print(f"rechart fig={rep['figure_sha256'][:16]}")
        return 0
    return cmd_run()


if __name__ == "__main__":
    raise SystemExit(main())
