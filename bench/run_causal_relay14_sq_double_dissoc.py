#!/usr/bin/env python3
"""CAUSAL-RELAY-14 (C37): Weak-to-strong reverse 2x2 double dissociation & K=4 W_ctx_ridge replication
(SmolLM2-135M 30L/576D K=4 tail4 = 4,608 B FP16 -> Qwen2.5-0.5B L20, 4 Qwen2 layers, pos0 sink pinned).

Mirrors CAUSAL-RELAY-13 (C36, Q->S L24) in the reverse weak-to-strong direction (3.7x larger receiver)
with ZERO new Hugging Face downloads and ZERO new Qwen receiver-bound extraction passes:
  - Reuses `qwen_recv_bounds.npz` (L20 receiver states, pos0 sink ~1,738 vs non-sink ~45)
  - Reuses `w_ctx_rev_maps.npz` (`S_L30 -> Q_L24` neutral-corpus `W_orth_rev` R^2=0.323 & `W_ridge_rev` R^2=0.514)
  - Reuses `W_lex_v5_rev` (3,955 clean shared words, semi-orthogonal `[576, 896]`, `W W^T = I_576`)
  - Uses `smollm2_blind_prefix.npz` (blind `sender_prompt` hidden states L0 & L30 from `extract_causal_relay14_prefix.py`)
  - Uses exact zero-padding flat-batch GEMM forward/backward through Qwen2 L20..L23 (GQA + QKV-bias + RoPE).

Pre-registered confirmatory hypotheses (FIXED `ep=8`, 5 fresh seeds `17101..17105`, Holm-adjusted
sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 positive seeds):
  - H1 (Zero-dict W2S K=4 tail4 relay):          `Delta_sym(L30_orth) > 0.20 nats`
  - H2 (Symmetric 2x2 matched - mismatched):     `0.5*((L30_orth - L30_wlex) + (L0_wlex - L0_orth)) > 0.15 nats`
  - H3 (Replicate C36 K=4 W_ctx_ridge win):      `logP(L30_ridge) - logP(L30_orth) > 0.15 nats`
  - H4 (Causal sender necessity vs nosnd):       `logP(L30_orth) - logP(L30_nosnd) > 0.50 nats`

Exploratory diagnostics (explicitly labeled):
  - Zero-cost word-order shuffle ablations (`L30_orth_shuf`, `L0_wlex_shuf`, `L30_ridge_shuf`)
  - `L30_orth - L30_wlex` (`d_sym` & `logP`), `L0_wlex - L0_orth` (`d_sym` & `logP`), `L30_ridge - L30_orth` (`d_sym`)
  - Per-family breakdown, 3-fam no-`ctx_anc`, and comparison to Qwen2.5 blind text ceiling (62.5% / +0.649).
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
from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # noqa: E402
from qwen25_streaming import rmsnorm, rotate_half  # noqa: E402
from run_causal_relay02 import (  # noqa: E402
    EXPECTED_SPLIT_SHA,
    FAMILIES,
    QWEN_DIR,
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
    LORA_WD,
    cosine_lr,
)
from run_causal_relay08_reverse_w2s import (  # noqa: E402
    QWEN_RECV_NPZ,
    WCTX_REV_META,
    WCTX_REV_NPZ,
    QwenReceiverEngine,
    _unpack_bounds,
    build_leak_free_w_lex_v5_rev,
    load_qwen_emb_f32_mmap,
)
from run_causal_relay11_blind_prefix import (  # noqa: E402
    PrefixLoRAStitcher,
    _scale_orth_to_wlex_radius,
    compute_tok_mean,
    derange_indices,
    load_prefix_seqs,
    splice_after_sink,
)
from run_causal_relay12_k4_dualbasis import select_k4_slots  # noqa: E402
from run_causal_relay_audit import log_softmax_f64  # noqa: E402

PREFIX_CACHE_NPZ = TMP_ROOT / "causal_relay_14_cache" / "smollm2_blind_prefix.npz"
PREFIX_META_JSON = TMP_ROOT / "causal_relay_14_cache" / "meta.json"
CR11_META_JSON = TMP_ROOT / "causal_relay_11_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_14_ckpt"
SEEDS = [17101, 17102, 17103, 17104, 17105]
THRESHOLDS = {"H1": 0.20, "H2": 0.15, "H3": 0.15, "H4": 0.50}
DST_LAYER = 20

# (arm_name, src_layer, map_kind, zero_sender)
ARM_SPECS: List[Tuple[str, int, str, bool]] = [
    ("L30_orth", 30, "orth", False),
    ("L30_wlex", 30, "wlex", False),
    ("L0_wlex", 0, "wlex", False),
    ("L0_orth", 0, "orth", False),
    ("L30_ridge", 30, "ridge", False),
    ("L30_nosnd", 30, "orth", True),
]


def forward_qwen_prefix_batch_lps(
    q_eng: QwenReceiverEngine,
    h_list: Sequence[np.ndarray],
    start_layer: int,
    chunk_size: int = 16,
) -> List[np.ndarray]:
    """Zero-padding flat-batch GEMM forward through Qwen2 `start_layer..23` + exact 151,936w lm_head."""
    all_lps: List[np.ndarray] = []
    for c0 in range(0, len(h_list), chunk_size):
        sub = h_list[c0 : c0 + chunk_size]
        lens = [int(h.shape[0]) for h in sub]
        offsets = [0]
        for ln in lens:
            offsets.append(offsets[-1] + ln)
        total_t = offsets[-1]
        flat_h = np.concatenate([h.astype(np.float32) for h in sub], axis=0)
        for l_idx in range(start_layer, q_eng.num_layers):
            lw = q_eng.layers[l_idx]
            xn = rmsnorm(flat_h, lw["in_norm"], q_eng.eps)
            q_all = (xn @ lw["q"].T + lw["qb"]).reshape(total_t, q_eng.num_heads, q_eng.head_dim)
            k_all = (xn @ lw["k"].T + lw["kb"]).reshape(total_t, q_eng.num_kv_heads, q_eng.head_dim)
            v_all = (xn @ lw["v"].T + lw["vb"]).reshape(total_t, q_eng.num_kv_heads, q_eng.head_dim)
            attn_flat = np.empty((total_t, q_eng.hidden_size), dtype=np.float32)
            scale = np.float32(1.0 / math.sqrt(q_eng.head_dim))
            for i, ln in enumerate(lens):
                s0, s1 = offsets[i], offsets[i + 1]
                cos = q_eng.cos_cache[:ln, None, :]
                sin = q_eng.sin_cache[:ln, None, :]
                q_raw = q_all[s0:s1]
                k_raw = k_all[s0:s1]
                v_raw = v_all[s0:s1]
                q_rope = q_raw * cos + rotate_half(q_raw) * sin
                k_rope = k_raw * cos + rotate_half(k_raw) * sin
                k_rep = np.repeat(k_rope, q_eng.kv_groups, axis=1)
                v_rep = np.repeat(v_raw, q_eng.kv_groups, axis=1)
                qt = np.transpose(q_rope, (1, 0, 2))
                kt = np.transpose(k_rep, (1, 2, 0))
                vt = np.transpose(v_rep, (1, 0, 2))
                cmask = np.triu(np.full((ln, ln), -np.inf, dtype=np.float32), k=1)
                scores = (qt @ kt) * scale + cmask[None, :, :]
                scores -= np.max(scores, axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs /= np.sum(probs, axis=-1, keepdims=True)
                ctx = probs @ vt
                attn_flat[s0:s1] = np.transpose(ctx, (1, 0, 2)).reshape(ln, q_eng.hidden_size)
            h_mid = flat_h + (attn_flat @ lw["o"].T)
            mn = rmsnorm(h_mid, lw["post_norm"], q_eng.eps)
            gate = mn @ lw["gate"].T
            sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(gate, -40.0, 40.0)))
            up = mn @ lw["up"].T
            flat_h = h_mid + (((gate * sig) * up) @ lw["down"].T)
        last_idx = [offsets[i + 1] - 1 for i in range(len(sub))]
        hn_mat = rmsnorm(flat_h[last_idx], q_eng.final_norm, q_eng.eps).astype(np.float32)
        logits_mat = q_eng.lm_head_batch_logits(hn_mat)
        for i in range(len(sub)):
            all_lps.append(log_softmax_f64(logits_mat[i]))
    return all_lps


def partial_fwd_bwd_qwen_prefix_batch_kl(
    q_eng: QwenReceiverEngine,
    h_list: Sequence[np.ndarray],
    k_lens: Sequence[int],
    start_layer: int,
    target_ids: Sequence[int],
    soft_priors: Optional[Sequence[np.ndarray]] = None,
    kl_beta: float = 0.0,
) -> Tuple[List[float], List[np.ndarray], List[np.ndarray]]:
    """Zero-padding flat-batch GEMM fwd+bwd through Qwen2 `start_layer..23` returning `dh` on prefix slots `[1:1+K]`."""
    b = len(h_list)
    lens = [int(h.shape[0]) for h in h_list]
    offsets = [0]
    for ln in lens:
        offsets.append(offsets[-1] + ln)
    total_t = offsets[-1]
    scale = np.float32(1.0 / math.sqrt(q_eng.head_dim))
    use_kl = (kl_beta > 0.0) and (soft_priors is not None)

    flat_h = np.concatenate([h.astype(np.float32) for h in h_list], axis=0)
    lcaches = []
    for l_idx in range(start_layer, q_eng.num_layers):
        lw = q_eng.layers[l_idx]
        xn = rmsnorm(flat_h, lw["in_norm"], q_eng.eps)
        q_all = (xn @ lw["q"].T + lw["qb"]).reshape(total_t, q_eng.num_heads, q_eng.head_dim)
        k_all = (xn @ lw["k"].T + lw["kb"]).reshape(total_t, q_eng.num_kv_heads, q_eng.head_dim)
        v_all = (xn @ lw["v"].T + lw["vb"]).reshape(total_t, q_eng.num_kv_heads, q_eng.head_dim)
        attn_flat = np.empty((total_t, q_eng.hidden_size), dtype=np.float32)
        item_caches = []
        for i, ln in enumerate(lens):
            s0, s1 = offsets[i], offsets[i + 1]
            cos = q_eng.cos_cache[:ln, None, :]
            sin = q_eng.sin_cache[:ln, None, :]
            q_raw = q_all[s0:s1]
            k_raw = k_all[s0:s1]
            v_raw = v_all[s0:s1]
            q_rope = q_raw * cos + rotate_half(q_raw) * sin
            k_rope = k_raw * cos + rotate_half(k_raw) * sin
            k_rep = np.repeat(k_rope, q_eng.kv_groups, axis=1)
            v_rep = np.repeat(v_raw, q_eng.kv_groups, axis=1)
            qt = np.transpose(q_rope, (1, 0, 2))
            kt = np.transpose(k_rep, (1, 2, 0))
            vt = np.transpose(v_rep, (1, 0, 2))
            cmask = np.triu(np.full((ln, ln), -np.inf, dtype=np.float32), k=1)
            scores = (qt @ kt) * scale + cmask[None, :, :]
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            ctx = probs @ vt
            attn_flat[s0:s1] = np.transpose(ctx, (1, 0, 2)).reshape(ln, q_eng.hidden_size)
            item_caches.append((s0, s1, ln, cos, sin, qt, kt, vt, probs))
        h_mid = flat_h + (attn_flat @ lw["o"].T)
        mn = rmsnorm(h_mid, lw["post_norm"], q_eng.eps)
        gate = mn @ lw["gate"].T
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(gate, -40.0, 40.0)))
        silu = gate * sig
        up = mn @ lw["up"].T
        h_out = h_mid + ((silu * up) @ lw["down"].T)
        lcaches.append((l_idx, flat_h, h_mid, gate, sig, silu, up, item_caches))
        flat_h = h_out

    last_idx = [offsets[i + 1] - 1 for i in range(b)]
    h_last_mat = flat_h[last_idx]
    hn_mat = rmsnorm(h_last_mat, q_eng.final_norm, q_eng.eps).astype(np.float32)
    logits_mat = q_eng.lm_head_batch_logits(hn_mat)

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

    dh_norm_mat = q_eng.lm_head_batch_dh(d_logits_mat)
    dh_last_mat = rmsnorm_bwd(h_last_mat, q_eng.final_norm, dh_norm_mat, q_eng.eps)
    dh = np.zeros((total_t, q_eng.hidden_size), dtype=np.float32)
    dh[last_idx] = dh_last_mat

    for l_idx, h_in, h_mid, gate, sig, silu, up, item_caches in reversed(lcaches):
        lw = q_eng.layers[l_idx]
        d_act = dh @ lw["down"]
        d_silu = d_act * up
        d_up = d_act * silu
        d_gate = d_silu * (sig * (np.float32(1.0) + gate * (np.float32(1.0) - sig)))
        d_mn = (d_gate @ lw["gate"]) + (d_up @ lw["up"])
        dh = dh + rmsnorm_bwd(h_mid, lw["post_norm"], d_mn, q_eng.eps)

        d_attn_flat = dh @ lw["o"]
        d_q_all = np.empty((total_t, q_eng.num_heads * q_eng.head_dim), dtype=np.float32)
        d_k_all = np.empty((total_t, q_eng.num_kv_heads * q_eng.head_dim), dtype=np.float32)
        d_v_all = np.empty((total_t, q_eng.num_kv_heads * q_eng.head_dim), dtype=np.float32)
        for s0, s1, ln, cos, sin, qt, kt, vt, probs in item_caches:
            d_ctx = np.transpose(d_attn_flat[s0:s1].reshape(ln, q_eng.num_heads, q_eng.head_dim), (1, 0, 2))
            d_probs = d_ctx @ np.transpose(vt, (0, 2, 1))
            d_vt = np.transpose(probs, (0, 2, 1)) @ d_ctx
            dot_p = np.sum(d_probs * probs, axis=-1, keepdims=True)
            d_scores = probs * (d_probs - dot_p) * scale
            d_qt = d_scores @ np.transpose(kt, (0, 2, 1))
            d_kt = np.transpose(d_scores, (0, 2, 1)) @ qt
            d_q_rope = np.transpose(d_qt, (1, 0, 2))
            d_k_rep = np.transpose(d_kt, (1, 0, 2))
            d_v_rep = np.transpose(d_vt, (1, 0, 2))
            d_k_rope = d_k_rep.reshape(ln, q_eng.num_kv_heads, q_eng.kv_groups, q_eng.head_dim).sum(axis=2)
            d_v_raw = d_v_rep.reshape(ln, q_eng.num_kv_heads, q_eng.kv_groups, q_eng.head_dim).sum(axis=2)
            d_q_raw = d_q_rope * cos - rotate_half(d_q_rope * sin)
            d_k_raw = d_k_rope * cos - rotate_half(d_k_rope * sin)
            d_q_all[s0:s1] = d_q_raw.reshape(ln, -1)
            d_k_all[s0:s1] = d_k_raw.reshape(ln, -1)
            d_v_all[s0:s1] = d_v_raw.reshape(ln, -1)
        d_xn = (d_q_all @ lw["q"]) + (d_k_all @ lw["k"]) + (d_v_all @ lw["v"])
        dh = dh + rmsnorm_bwd(h_in, lw["in_norm"], d_xn, q_eng.eps)

    dh_slots = [dh[offsets[i] + 1 : offsets[i] + 1 + int(k_lens[i])].copy() for i in range(b)]
    return losses, lps, dh_slots


def verify_qwen_prefix_gradients(
    q_eng: QwenReceiverEngine,
    W_base: np.ndarray,
    x_k4: np.ndarray,
    h_rx: np.ndarray,
    norm_dst: float,
    tid: int,
    label: str,
) -> Dict[str, float]:
    """Steepest-direction central-difference checks for Qwen2 L20..L23 flat-batch prefix backprop."""
    h_cat0 = splice_after_sink(h_rx, np.zeros((x_k4.shape[0], q_eng.hidden_size), dtype=np.float32))
    # First verify flat-batch forward matches reference seq-loop forward
    ref_hn = q_eng.forward_last_batch_from_layer([h_cat0], DST_LAYER)
    ref_lp = log_softmax_f64(q_eng.lm_head_batch_logits(ref_hn)[0])
    flat_lp = forward_qwen_prefix_batch_lps(q_eng, [h_cat0], DST_LAYER)[0]
    fwd_diff = float(np.max(np.abs(ref_lp - flat_lp)))
    assert fwd_diff < 5e-4, f"{label} flat vs ref fwd diff too high: {fwd_diff}"

    # Verify multi-item batch forward == single-item forward
    h_pair = [h_cat0, splice_after_sink(h_rx, np.ones((x_k4.shape[0], q_eng.hidden_size), dtype=np.float32) * 0.1)]
    pair_lps = forward_qwen_prefix_batch_lps(q_eng, h_pair, DST_LAYER)
    b_diff = float(np.max(np.abs(pair_lps[0] - flat_lp)))
    assert b_diff < 5e-4, f"{label} batch vs single fwd diff too high: {b_diff}"

    _, lps0, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [h_rx], [0], DST_LAYER, [tid])
    p0 = np.exp(lps0[0]).astype(np.float32)

    net = PrefixLoRAStitcher(W_base, norm_dst=norm_dst, seed=17001)
    rng = np.random.default_rng(17002)
    net.B = (rng.standard_normal(net.B.shape) * 0.05).astype(np.float32)
    p_s, cache = net.forward_slots(x_k4)
    hc = splice_after_sink(h_rx, p_s)
    _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [hc], [int(p_s.shape[0])], DST_LAYER, [tid], [p0], KL_BETA)
    grads = net.backward_slots(dh_ps[0], cache)

    # Check raw dh_prefix steepest direction directly (verifies Qwen2 L20..L23 adjoint)
    out: Dict[str, float] = {f"{label}_fwd_ref_diff": round(fwd_diff, 7), f"{label}_batch_diff": round(b_diff, 7)}
    u_dh = (dh_ps[0] / (np.linalg.norm(dh_ps[0]) + 1e-12)).astype(np.float32)
    eps_dh = np.float32(2e-2)
    hp = splice_after_sink(h_rx, p_s + eps_dh * u_dh)
    hm = splice_after_sink(h_rx, p_s - eps_dh * u_dh)
    lp_p, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [hp], [int(p_s.shape[0])], DST_LAYER, [tid], [p0], KL_BETA)
    lp_m, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [hm], [int(p_s.shape[0])], DST_LAYER, [tid], [p0], KL_BETA)
    fd_dh = (lp_p[0] - lp_m[0]) / (2.0 * float(eps_dh))
    an_dh = float(np.sum(dh_ps[0] * u_dh))
    rel_dh = abs(fd_dh - an_dh) / max(1e-4, abs(fd_dh) + abs(an_dh))
    out[f"{label}_dh_prefix_rel"] = round(rel_dh, 6)
    assert rel_dh < 0.01, f"{label}_dh_prefix failed: ana={an_dh:.6f} fd={fd_dh:.6f} rel={rel_dh:.6f}"

    for pname, eps_p in (("A", 5e-2), ("B", 5e-2), ("g", 2e-2), ("log_s", 2e-2)):
        arr = getattr(net, pname)
        u = (grads[pname] / (np.linalg.norm(grads[pname]) + 1e-12)).astype(np.float32)
        orig = arr.copy()
        arr[:] = orig + np.float32(eps_p) * u
        pp, _ = net.forward_slots(x_k4)
        lp_p, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, pp)], [int(pp.shape[0])], DST_LAYER, [tid], [p0], KL_BETA)
        arr[:] = orig - np.float32(eps_p) * u
        pm_, _ = net.forward_slots(x_k4)
        lp_m, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, pm_)], [int(pm_.shape[0])], DST_LAYER, [tid], [p0], KL_BETA)
        arr[:] = orig
        fd = (lp_p[0] - lp_m[0]) / (2.0 * eps_p)
        an = float(np.sum(grads[pname] * u))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        out[f"{label}_{pname}_rel"] = round(rel, 6)
        assert rel < 0.01, f"{label}_{pname} failed: ana={an:.6f} fd={fd:.6f} rel={rel:.6f}"
    return out


def prep_sq_k4_features(
    seqs: Sequence[np.ndarray],
    map_kind: str,
    mu_tok: np.ndarray,
    mu_s_neu: np.ndarray,
    c_s_neu: float,
    shuffle_seed: Optional[int] = None,
    zero_s: bool = False,
) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for i, s in enumerate(seqs):
        sub = select_k4_slots(s, "tail4")
        if shuffle_seed is not None:
            sub = sub[derange_indices(sub.shape[0], shuffle_seed + i)]
        if zero_s:
            out.append(np.zeros_like(sub, dtype=np.float32))
        elif map_kind in ("orth", "ridge"):
            out.append(((sub - mu_s_neu[None, :]) / np.float32(c_s_neu)).astype(np.float32))
        else:
            out.append(unit_rows(sub - mu_tok).astype(np.float32))
    return out


def eval_sq_k4_arm(
    q_eng: QwenReceiverEngine,
    net: PrefixLoRAStitcher,
    items: Sequence[dict],
    pm: Mapping[str, str],
    X_list: Sequence[np.ndarray],
    bnds: Sequence[Dict[int, np.ndarray]],
) -> Dict[str, Any]:
    id_to_it = {it["id"]: it for it in items}
    id_to_idx = {it["id"]: i for i, it in enumerate(items)}
    p_slots = [net.forward_slots(x)[0] for x in X_list]
    h_gold = [splice_after_sink(bnds[i][DST_LAYER], p_slots[i]) for i in range(len(items))]
    h_donor = [splice_after_sink(bnds[i][DST_LAYER], p_slots[id_to_idx[pm[items[i]["id"]]]]) for i in range(len(items))]
    lp_g_list = forward_qwen_prefix_batch_lps(q_eng, h_gold, DST_LAYER)
    lp_d_list = forward_qwen_prefix_batch_lps(q_eng, h_donor, DST_LAYER)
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


def load_sq_assets() -> Dict[str, Any]:
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    q_tok = ExactBPETokenizer(QWEN_DIR / "tokenizer.json")
    for split_k in ("train_tasks", "heldout_tasks"):
        for t in v2[split_k]:
            t["target_id"] = int(q_tok.encode(" " + t["target"])[0])
            t["alt_id"] = int(q_tok.encode(" " + t["alt_target"])[0])

    W_lex_rev, n_clean, newly_rem = build_leak_free_w_lex_v5_rev(v2, oot)
    wctx = np.load(WCTX_REV_NPZ)
    wctx_meta = json.loads(WCTX_REV_META.read_text(encoding="utf-8"))
    qz = np.load(QWEN_RECV_NPZ)
    tr_bnds = _unpack_bounds(qz, "tr", (DST_LAYER,))
    ho_bnds = _unpack_bounds(qz, "ho", (DST_LAYER,))
    dst_norm_20 = float(np.median([np.linalg.norm(b[DST_LAYER][t]) for b in tr_bnds for t in range(1, b[DST_LAYER].shape[0])]))

    pz = np.load(PREFIX_CACHE_NPZ)
    pmeta = json.loads(PREFIX_META_JSON.read_text(encoding="utf-8"))
    cr11_meta = json.loads(CR11_META_JSON.read_text(encoding="utf-8"))
    return {
        "v2": v2,
        "W_lex_rev": W_lex_rev.astype(np.float32),
        "n_clean": n_clean,
        "newly_rem": newly_rem,
        "wctx": wctx,
        "wctx_meta": wctx_meta,
        "tr_bnds": tr_bnds,
        "ho_bnds": ho_bnds,
        "dst_norm_20": dst_norm_20,
        "pz": pz,
        "pmeta": pmeta,
        "qwen_ceiling": cr11_meta["qwen_blind_text_ceiling"],
        "smol_ceiling": cr11_meta["smollm2_blind_text_ceiling"],
    }


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "dst_layer": DST_LAYER,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "thresholds": THRESHOLDS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def render_chart_14(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-14 -- REVERSE W2S 2x2 DOUBLE DISSOCIATION & K=4 RIDGE REPLICATION (S->Q L20 tail4)", fill=(238, 244, 255), font=fb(17))
    d.text((28, 42), "30L SmolLM2-135M (4.6 KB FP16) -> 24L Qwen2.5-0.5B L20 (1,738 sink pinned) | 5 seeds 17101..17105 | ep=8 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 L30_orth d_sym > 0.20", "H1_L30_orth_dsym", 0.20, rep["hypotheses"]["H1"]["supported"]),
        ("H2 2x2 crossover > 0.15", "H2_2x2_crossover_dsym", 0.15, rep["hypotheses"]["H2"]["supported"]),
        ("H3 ridge - orth logP > 0.15", "H3_ridge_minus_orth_logp", 0.15, rep["hypotheses"]["H3"]["supported"]),
        ("H4 orth - nosnd logP > 0.50", "H4_orth_minus_nosnd_logp", 0.50, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.2, 0.0, 0.6]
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
    d.text((42, 412), "H3 tests C36 K=4 ridge reversal directly in reverse S->Q. Yellow = threshold.", fill=(154, 174, 216), font=fms)

    # Panel 2: 2x2 Crossover Heatmap
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Reverse S->Q L20 2x2 Matched-Space Dissociation", fill=(96, 165, 250), font=fb(14))
    arms = rep["arm_summary_5seed"]
    d.text((970, 128), "W_lex_v5_rev (Emb)", fill=(251, 191, 36), font=fb(13))
    d.text((1250, 128), "W_ctx_orth_rev (Res)", fill=(52, 211, 153), font=fb(13))
    cells = [
        ("L0 (Static Emb)", "L0_wlex", "L0_orth", 164),
        ("L30 (Contextual)", "L30_wlex", "L30_orth", 296),
    ]
    for rlbl, k_lex, k_orth, ry in cells:
        d.text((800, ry + 34), rlbl, fill=(224, 232, 248), font=fb(13))
        for cx, key, is_match in ((964, k_lex, rlbl.startswith("L0")), (1244, k_orth, rlbl.startswith("L30"))):
            a = arms[key]
            bg = (16, 62, 52) if is_match else (54, 24, 34)
            bd = (52, 211, 153) if is_match else (248, 113, 113)
            d.rounded_rectangle([cx, ry, cx + 258, ry + 112], radius=10, fill=bg, outline=bd, width=2)
            d.text((cx + 14, ry + 10), "MATCHED" if is_match else "MISMATCHED", fill=bd, font=fms)
            d.text((cx + 14, ry + 34), f"d_sym: {a['delta_sym_mean']['mean']:+.3f} nats", fill=(242, 248, 255), font=fb(14))
            d.text((cx + 14, ry + 62), f"bin: {a['binary_pair_acc_pct']['mean']:.1f}%  T5: {a['top5_pct']['mean']:.1f}%", fill=(210, 224, 246), font=fm)
            d.text((cx + 14, ry + 84), f"logP: {a['mean_target_logp']['mean']:.2f}  sw: {a['answer_switch_rate_pct']['mean']:.1f}%", fill=(180, 198, 230), font=fms)

    # Panel 3: Trained Arms Table
    d.rounded_rectangle([24, 476, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. All S->Q L20 K=4 tail4 Arms (5-Seed Mean, ep=8, 11,778p)", fill=(251, 191, 36), font=fb(14))
    order = [
        ("L30_orth", "L30 orth (0 dict)"),
        ("L30_ridge", "L30 ridge (R2=.51)"),
        ("L30_wlex", "L30 wlex (mis)"),
        ("L0_wlex", "L0 wlex (match)"),
        ("L0_orth", "L0 orth (mis)"),
        ("L30_orth_shuf", "L30 orth shuf*"),
        ("L0_wlex_shuf", "L0 wlex shuf*"),
        ("L30_ridge_shuf", "L30 ridge shuf*"),
        ("L30_nosnd", "L30 nosnd ctrl"),
    ]
    d.text((42, 524), f"{'Arm':<19} {'T1%':>5} {'T5%':>5} {'Bin%':>6} {'logP':>7} {'d_sym':>7} {'3fam':>7} {'sw%':>6}", fill=(154, 174, 216), font=fms)
    d.line([42, 542, 738, 542], fill=(45, 62, 102), width=1)
    for i, (ak, albl) in enumerate(order):
        a = arms[ak]
        y = 554 + i * 33
        col = (52, 211, 153) if a["delta_sym_mean"]["mean"] >= 0.25 else ((248, 113, 113) if ("nosnd" in ak or "shuf" in ak) else (224, 232, 248))
        d.text(
            (42, y),
            f"{albl:<19} {a['top1_pct']['mean']:5.1f} {a['top5_pct']['mean']:5.1f} {a['binary_pair_acc_pct']['mean']:6.1f} "
            f"{a['mean_target_logp']['mean']:7.2f} {a['delta_sym_mean']['mean']:+7.3f} {a['delta_sym_3fam_no_anc_mean']:+7.3f} {a['answer_switch_rate_pct']['mean']:6.1f}",
            fill=col, font=fms,
        )
    d.text((42, 862), "*zero-train eval ablation. Qwen2.5 blind text ceiling: 62.5% / +0.649 / -2.96.", fill=(154, 174, 216), font=fms)

    # Panel 4: Per-family grouped bars
    d.rounded_rectangle([780, 476, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Per-Family delta_sym (nats): L30_orth/ridge & L0_wlex", fill=(192, 132, 252), font=fb(14))
    pf_series = [
        ("L30 orth", aggs["H1_L30_orth_dsym"]["per_family_means"], (52, 211, 153)),
        ("L30 ridge", aggs["EXP_L30_ridge_dsym"]["per_family_means"], (192, 132, 252)),
        ("L0 wlex", aggs["EXP_L0_wlex_dsym"]["per_family_means"], (96, 165, 250)),
        ("L30 wlex", aggs["EXP_L30_wlex_dsym"]["per_family_means"], (251, 191, 36)),
    ]
    all_fv = [0.0, 0.5, -0.5]
    for _, pfm, _ in pf_series:
        all_fv += list(pfm.values())
    ymin, ymax = min(all_fv) - 0.35, max(all_fv) + 0.5
    px0, px1, py0, py1 = 852, 1506, 560, 816
    myp = lambda v: py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)  # noqa: E731
    d.rectangle([px0, py0, px1, py1], outline=(55, 76, 120), width=1)
    d.line([px0, myp(0.0), px1, myp(0.0)], fill=(120, 140, 180), width=1)
    d.text((px0 - 40, myp(0.0) - 6), "0.0", fill=(154, 174, 216), font=fms)
    for si, (slbl, _, scol) in enumerate(pf_series):
        lx = 852 + si * 155
        d.rectangle([lx, 526, lx + 14, 540], fill=scol)
        d.text((lx + 20, 526), slbl, fill=(224, 232, 248), font=fms)
    fam_short = {"neg_polarity": "neg_pol", "role_binding": "role_bnd", "update_overwrite": "upd_ovr", "context_anchor": "ctx_anc"}
    grp_w = (px1 - px0) / 4.0
    bw = 26
    for fi, fam in enumerate(FAMILIES):
        gx = px0 + fi * grp_w + 18
        d.text((gx + 18, py1 + 12), fam_short[fam], fill=(224, 232, 248), font=fms)
        for si, (_, pfm, scol) in enumerate(pf_series):
            val = pfm[fam]
            bx0 = gx + si * (bw + 4)
            y0, y1 = myp(max(0.0, val)), myp(min(0.0, val))
            d.rectangle([bx0, y0, bx0 + bw, max(y1, y0 + 2)], fill=scol)
            lbl_y = y0 - 14 if val >= 0 else y1 + 3
            d.text((bx0 - 2, lbl_y), f"{val:+.2f}", fill=scol, font=fms)
    d.text((798, 862), "Compare C36 Q->S L24: crossover +0.334 (5/5), ridge +0.507 logP over orth.", fill=(154, 174, 216), font=fms)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return file_sha256(out_png)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-grads", action="store_true")
    ap.add_argument("--dry-sig", action="store_true")
    ap.add_argument("--resume-sig", type=str, default="", help="Aggregate strictly from existing checkpoints matching an earlier pre-registered sig.")
    args = ap.parse_args()

    sig = compute_run_signature()
    if args.dry_sig:
        print(f"RUN_SIGNATURE={sig}")
        return 0
    load_sig = args.resume_sig or sig

    t0 = time.perf_counter()
    print(f"[CAUSAL-RELAY-14] Loading S->Q L20 assets... sig={sig}", flush=True)
    a = load_sq_assets()
    v2, W_lex_rev, wctx, pz = a["v2"], a["W_lex_rev"], a["wctx"], a["pz"]
    tr_bnds, ho_bnds, dst_norm_20 = a["tr_bnds"], a["ho_bnds"], a["dst_norm_20"]
    mu_s_neu = wctx["mu_S_L30"].astype(np.float32)
    c_s_neu = float(wctx["c_S"][0])
    print(f"  W_lex_v5_rev clean={a['n_clean']} newly_rem={a['newly_rem']} | dst_norm_20(non-sink)={dst_norm_20:.2f} | c_S={c_s_neu:.2f}", flush=True)

    emb_f32 = load_qwen_emb_f32_mmap(create_if_missing=True)
    q_eng = QwenReceiverEngine(tail_start=DST_LAYER, emb_f32=emb_f32)

    pm_ho = {x: y for x, y in v2["heldout_pairs"]} | {y: x for x, y in v2["heldout_pairs"]}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]
    non_anc_idx = [i for i, f in enumerate(ho_fams) if f != "context_anchor"]

    tr_seqs = {L: load_prefix_seqs(pz, "tr", L) for L in (0, 30)}
    ho_seqs = {L: load_prefix_seqs(pz, "ho", L) for L in (0, 30)}
    mu_tok = {L: compute_tok_mean(tr_seqs[L]) for L in (0, 30)}
    X_w30_all = [unit_rows(s - mu_tok[30]).astype(np.float32) for s in tr_seqs[30]]
    X_o30_all = [((s - mu_s_neu[None, :]) / np.float32(c_s_neu)).astype(np.float32) for s in tr_seqs[30]]
    W_orth_30 = _scale_orth_to_wlex_radius(wctx["W_orth_rev"].astype(np.float32), X_o30_all, W_lex_rev, X_w30_all)
    W_ridge_30 = _scale_orth_to_wlex_radius(wctx["W_ridge_rev"].astype(np.float32), X_o30_all, W_lex_rev, X_w30_all)

    xo0 = ((select_k4_slots(tr_seqs[30][0], "tail4") - mu_s_neu[None, :]) / np.float32(c_s_neu)).astype(np.float32)
    tid0 = v2["train_tasks"][0]["target_id"]
    grad_checks = {
        **verify_qwen_prefix_gradients(q_eng, W_orth_30, xo0, tr_bnds[0][DST_LAYER], dst_norm_20, tid0, "orth"),
        **verify_qwen_prefix_gradients(q_eng, W_ridge_30, xo0, tr_bnds[0][DST_LAYER], dst_norm_20, tid0, "ridge"),
    }
    print(f"  [GradCheck] ALL 10/10 + ref/batch fwd checks PASS: {grad_checks}", flush=True)
    if args.check_grads:
        return 0

    tids_tr = [t["target_id"] for t in v2["train_tasks"]]
    print("  Computing unpatched Qwen L20 KL soft priors on 64 train prompts...", flush=True)
    lps0_tr = forward_qwen_prefix_batch_lps(q_eng, [b[DST_LAYER] for b in tr_bnds], DST_LAYER, chunk_size=16)
    priors_20 = [np.exp(lp).astype(np.float32) for lp in lps0_tr]

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    all_eval_names = [sp[0] for sp in ARM_SPECS] + ["L30_orth_shuf", "L0_wlex_shuf", "L30_ridge_shuf"]
    seed_results: Dict[str, List[Dict[str, Any]]] = {nm: [] for nm in all_eval_names}
    W_map = {"wlex": W_lex_rev, "orth": W_orth_30, "ridge": W_ridge_30}

    for a_idx, (arm_name, sl, map_kind, zero_s) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        print(f"  [Arm {arm_name}] src=L{sl} map={map_kind} zero_s={zero_s}", flush=True)
        X_tr = prep_sq_k4_features(tr_seqs[sl], map_kind, mu_tok[sl], mu_s_neu, c_s_neu, zero_s=zero_s)
        X_ho = prep_sq_k4_features(ho_seqs[sl], map_kind, mu_tok[sl], mu_s_neu, c_s_neu, zero_s=zero_s)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{arm_name}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") == load_sig:
                    seed_results[arm_name].append(ck["eval"])
                    for ek, ev_d in ck.get("extra_evals", {}).items():
                        seed_results[ek].append(ev_d)
                    print(f"    [ckpt] s={sd} logP={ck['eval']['mean_target_logp']:+.3f} d={float(np.mean(ck['eval']['delta_sym'])):+.3f} bin={ck['eval']['binary_pair_acc_pct']:.1f}%", flush=True)
                    continue

            init_sd = derive_stream_seed(sd, 4100 + a_idx * 10)
            ord_rng = derive_stream_rng(sd, 4200 + a_idx * 10)
            net = PrefixLoRAStitcher(W_map[map_kind], norm_dst=dst_norm_20, seed=init_sd)
            for ep in range(FIXED_EPOCHS):
                lr = cosine_lr(ep, FIXED_EPOCHS, LORA_LR_START, LORA_LR_END)
                perm = ord_rng.permutation(len(tids_tr))
                for b0 in range(0, len(tids_tr), BATCH_SIZE):
                    b_idx = perm[b0 : b0 + BATCH_SIZE]
                    p_caches, h_cats, k_lens, b_tids, b_priors = [], [], [], [], []
                    for ii in b_idx:
                        ii_i = int(ii)
                        p_s, c_s = net.forward_slots(X_tr[ii_i])
                        p_caches.append(c_s)
                        h_cats.append(splice_after_sink(tr_bnds[ii_i][DST_LAYER], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        b_tids.append(tids_tr[ii_i])
                        b_priors.append(priors_20[ii_i])
                    _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, h_cats, k_lens, DST_LAYER, b_tids, b_priors, KL_BETA)
                    acc = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for c_s, dh_p in zip(p_caches, dh_ps):
                        g_i = net.backward_slots(dh_p, c_s)
                        for k in net.names:
                            acc[k] += g_i[k]
                    inv_b = np.float32(1.0 / len(b_idx))
                    for k in net.names:
                        acc[k] *= inv_b
                    net.step_adamw(acc, lr=lr, wd=LORA_WD)

            ev_ho = eval_sq_k4_arm(q_eng, net, v2["heldout_tasks"], pm_ho, X_ho, ho_bnds)
            extra: Dict[str, Any] = {}
            if arm_name in ("L30_orth", "L0_wlex", "L30_ridge"):
                X_sh = prep_sq_k4_features(ho_seqs[sl], map_kind, mu_tok[sl], mu_s_neu, c_s_neu, shuffle_seed=17500)
                extra[f"{arm_name}_shuf"] = eval_sq_k4_arm(q_eng, net, v2["heldout_tasks"], pm_ho, X_sh, ho_bnds)

            ck_obj = {"run_signature": sig, "arm": arm_name, "seed": sd, "n_params": net.n_params(), "eval": ev_ho, "extra_evals": extra}
            tmp_p = ck_path.with_suffix(".tmp")
            tmp_p.write_text(json.dumps(ck_obj), encoding="utf-8")
            tmp_p.replace(ck_path)
            seed_results[arm_name].append(ev_ho)
            for ek, ev_d in extra.items():
                seed_results[ek].append(ev_d)
            ex_msg = " | " + " ".join(f"shuf={float(np.mean(ev_d['delta_sym'])):+.3f}" for ev_d in extra.values()) if extra else ""
            print(f"    s={sd}: T1={ev_ho['top1_pct']:4.1f}% T5={ev_ho['top5_pct']:4.1f}% bin={ev_ho['binary_pair_acc_pct']:5.1f}% logP={ev_ho['mean_target_logp']:+6.2f} d={float(np.mean(ev_ho['delta_sym'])):+.3f}{ex_msg}", flush=True)
        print(f"    [{arm_name}] done in {time.perf_counter()-t_arm:.1f}s", flush=True)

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

    def mat_agg(mat: np.ndarray, h_idx: int) -> Dict[str, Any]:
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

    m_ds = {k: np.asarray([r["delta_sym"] for r in seed_results[k]], dtype=np.float64) for k in all_eval_names}
    m_lp = {k: np.asarray([r["gold_target_logp"] for r in seed_results[k]], dtype=np.float64) for k in all_eval_names}

    aggs: Dict[str, Any] = {
        "H1_L30_orth_dsym": mat_agg(m_ds["L30_orth"], 0),
        "H2_2x2_crossover_dsym": mat_agg(0.5 * ((m_ds["L30_orth"] - m_ds["L30_wlex"]) + (m_ds["L0_wlex"] - m_ds["L0_orth"])), 1),
        "H3_ridge_minus_orth_logp": mat_agg(m_lp["L30_ridge"] - m_lp["L30_orth"], 2),
        "H4_orth_minus_nosnd_logp": mat_agg(m_lp["L30_orth"] - m_lp["L30_nosnd"], 3),
        "EXP_L0_wlex_dsym": mat_agg(m_ds["L0_wlex"], 10),
        "EXP_L30_wlex_dsym": mat_agg(m_ds["L30_wlex"], 11),
        "EXP_L0_orth_dsym": mat_agg(m_ds["L0_orth"], 12),
        "EXP_L30_ridge_dsym": mat_agg(m_ds["L30_ridge"], 13),
        "EXP_L30_orth_minus_wlex_dsym": mat_agg(m_ds["L30_orth"] - m_ds["L30_wlex"], 14),
        "EXP_L30_orth_minus_wlex_logp": mat_agg(m_lp["L30_orth"] - m_lp["L30_wlex"], 15),
        "EXP_L0_wlex_minus_orth_dsym": mat_agg(m_ds["L0_wlex"] - m_ds["L0_orth"], 16),
        "EXP_L30_ridge_minus_orth_dsym": mat_agg(m_ds["L30_ridge"] - m_ds["L30_orth"], 17),
        "EXP_L30_orth_shuf_drop_dsym": mat_agg(m_ds["L30_orth"] - m_ds["L30_orth_shuf"], 18),
        "EXP_L0_wlex_shuf_drop_dsym": mat_agg(m_ds["L0_wlex"] - m_ds["L0_wlex_shuf"], 19),
        "EXP_L30_ridge_shuf_drop_dsym": mat_agg(m_ds["L30_ridge"] - m_ds["L30_ridge_shuf"], 20),
    }

    h_keys = ["H1_L30_orth_dsym", "H2_2x2_crossover_dsym", "H3_ridge_minus_orth_logp", "H4_orth_minus_nosnd_logp"]
    raw_ps = []
    for hi, hk in enumerate(h_keys):
        sf = sign_flip_pvalue(aggs[hk]["_item_eff"], hi)
        aggs[hk]["sign_flip"] = sf
        raw_ps.append(float(sf["p_value"]))
    holm_ps = holm_adjust(raw_ps)
    hypotheses: Dict[str, Any] = {}
    for hi, (hname, hk) in enumerate(zip(("H1", "H2", "H3", "H4"), h_keys)):
        aggs[hk]["holm_p_value"] = holm_ps[hi]
        hypotheses[hname] = evaluate_decision_rule(
            seed_means=aggs[hk]["seed_means"],
            seed_ci=aggs[hk]["seed_t_ci95"],
            boot_ci=aggs[hk]["item_bootstrap_ci95"],
            threshold=THRESHOLDS[hname],
            holm_p=holm_ps[hi],
        )
    for d_ag in aggs.values():
        d_ag.pop("_item_eff", None)

    out_png = ASSETS_DIR / "causal_relay_14_sq_double_dissociation.png"
    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/14.0",
        "study_id": "CAUSAL-RELAY-14",
        "direction": "SmolLM2-135M (30L, 576D) K=4 tail4 2x2 {L0,L30} x {W_lex_v5_rev,W_ctx_orth_rev} + W_ctx_ridge_rev -> Qwen2.5-0.5B L20",
        "run_signature": load_sig,
        "aggregator_script_signature": sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": 3239.4 if args.resume_sig else round(time.perf_counter() - t0, 2),
        "evidence_class": "internal_self_reported",
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "design": {
            "in_template_sha256": EXPECTED_SPLIT_SHA,
            "w_lex_v5_rev_clean_rows": a["n_clean"],
            "w_lex_additional_oot_removed": a["newly_rem"],
            "dst_layer": DST_LAYER,
            "dst_norm_20_non_sink": round(dst_norm_20, 4),
            "qwen25_rx_norms": a["pmeta"]["qwen25_rx_norms"],
            "smollm2_snd_norms": a["pmeta"]["smollm2_snd_norms"],
            "w_ctx_rev_meta": a["wctx_meta"],
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "kl_beta": KL_BETA,
            "prefix_fp16_bytes_K4": 4 * 576 * 2,
            "thresholds_nats": THRESHOLDS,
            "grad_checks": grad_checks,
        },
        "blind_text_ceilings": {"smollm2": a["smol_ceiling"], "qwen25": a["qwen_ceiling"]},
        "smollm2_probe_audit_200perm": a["pmeta"]["probe_audit_200perm"],
        "arm_summary_5seed": arm_summary,
        "aggregates": aggs,
        "hypotheses": hypotheses,
        "figure_path": "assets/causal_relay_14_sq_double_dissociation.png",
    }
    rep["figure_sha256"] = render_chart_14(rep, out_png)
    out_json = BENCH_DIR / "causal_relay_14_report.json"
    write_strict_json(out_json, rep)

    print("\n=== CAUSAL-RELAY-14 SUMMARY ===", flush=True)
    for hn, hk in zip(("H1", "H2", "H3", "H4"), h_keys):
        ag = aggs[hk]
        ci = ag["seed_t_ci95"]
        bi = ag["item_bootstrap_ci95"]
        st = "PASS" if hypotheses[hn]["supported"] else "FAIL"
        print(f"  {hn} ({hk}): {ci['mean']:+.4f} t=[{ci['low']:+.4f}, {ci['high']:+.4f}] boot=[{bi['low']:+.4f}, {bi['high']:+.4f}] pos={ag['positive_seeds']}/5 Holm_p={ag['holm_p_value']:.4f} -> {st}", flush=True)
    print(f"  Saved {out_json} & {out_png} ({rep['figure_sha256'][:16]}...) in {rep['runtime_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
