#!/usr/bin/env python3
"""CAUSAL-RELAY-33 (C56): First Causal Stitching INTO `Pythia-70M` (`GPT-NeoX`) Completing
All `6/6` Directed 3-Family Pairs + 6-Fold Leave-One-Directed-Pair-Out (LOPO) Mechanistic
Relay Atlas Law (`{SmolLM2-135M, Qwen2.5-0.5B, Pythia-70M}`).

Part A — First-ever latent stitching INTO a parallel-residual `GPT-NeoX` receiver (`Pythia-70M`,
6L, 512-D, LayerNorm, parallel attn+GELU-MLP, 25% partial RoPE, untied `embed_out`):
  - Exact analytical backward propagation through `Pythia-70M` layers `L{2,4}..L5` verified
    via central finite differences `< 0.01` across all 8 learned arms (`40/40` checks).
  - 8 brand-new prospective cross-family cells (`5` fresh seeds `36101..36105`, zero-dict
    byte-span `relay-neutral-align-v1` maps, train-only `med||XW||=1.0000`, `kl_beta=0.50,
    wd=0.05, lr=0.006->0.001, ep=8`, evaluated on the 31 intact single-token `v2` held-out
    pairs + 12 `OOT` pairs):
      * `Q12_ridge_P4`, `Q12_orth_P4`, `Q12_ridge_P2`, `Q12_orth_P2` (`896 -> 512`, `11,266`p)
      * `S18_ridge_P4`, `S18_orth_P4`, `S18_ridge_P2`, `S18_orth_P2` (`576 -> 512`, `8,706`p)
      * `nosnd_P4`, `nosnd_P2` (`0`p zero-sender controls)

Part B — Complete `3x3` (`6/6` Directed Cross-Family Pairs, `30` Unique 5-Seed Trained Cells)
Leave-One-Directed-Pair-Out (LOPO) Mechanistic Relay Atlas Evaluation:
  - Combines the 22 unique protocol-homogeneous 5-seed trained cells from `S->Q`, `Q->S`,
    `P->Q`, `P->S` (`CR15, CR16, CR21, CR22, CR23, CR24, CR27, CR29`) with the 8 brand-new
    prospective `S->P` and `Q->P` cells (`30` cells total across `6` strictly family-disjoint
    directed folds — zero shared architecture pair across LOPO folds!).
  - Zero-heldout-leakage Mechanistic Law `M_mech` (L2 ridge `lambda=1.0` on standardized
    neutral-corpus + `v2` TRAIN-SPLIT-ONLY `B0_train` priors: `[b0_rx_tr, b0_tx_tr,
    rem_sweet_prox, src_mid_prox, neutral_r2_clip, aniso_ridge_gain]`) vs `DRAFT-RELAY-ATLAS`'s
    linear depth-only predictor `M_atlas_lin` (`[src_frac, dst_frac, layer_offset, dim_ratio,
    is_ridge]`) and constant fold mean `M_const`, plus `34x` zero-shot vs low-rank-adapted SNR
    diagnosis explaining `DRAFT-RELAY-ATLAS`'s negative pilot (`MAE 0.0248 vs 0.0192`).

PARITY DISCLOSURE: `pytorch_reference_parity_verified: false` (no PyTorch locally on Termux;
pinned manifest `bench/dev/pythia70m_checkpoint_manifest.json` + host verifier
`repro/run_pythia70m_parity_cleanroom.sh`).

Pre-registered confirmatory hypotheses (directional `greater`, Holm-adjusted `p < 0.05`):
  - H1 (Prospective Qwen2 -> GPT-NeoX stitching, 31 v2 pairs): `d_sym_v2(Q12_ridge_P4) > +0.20 nats`
  - H2 (Prospective Llama -> GPT-NeoX stitching, 31 v2 pairs): `d_sym_v2(S18_ridge_P4) > +0.15 nats`
  - H3 (Causal sender necessity into GPT-NeoX, 31 v2 pairs):   `logP_v2(Q12_ridge_P4 - nosnd_P4) > +0.50 nats`
  - H4 (6-fold LOPO Mechanistic Atlas beats linear depth-only predictor across 30 3-family cells):
       `MAE_LOPO(M_atlas_lin) - MAE_LOPO(M_mech) > +0.05 nats` (paired 30-cell sign-flip Holm `p < 0.05`)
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
from PIL import Image, ImageDraw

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

import relay_atlas_core as atlas_core  # noqa: E402
from causal_relay_stats import (  # noqa: E402
    canonical_json_sha256,
    derive_stream_rng,
    derive_stream_seed,
    evaluate_decision_rule,
    file_sha256,
    holm_adjust,
    pair_level_summary,
    sign_flip_pvalue,
    student_t_ci95,
    symmetric_swap_contrast,
    write_strict_json,
)
from extract_causal_relay27_pythia import PYTHIA_DIR, PYTHIA_REV  # noqa: E402
from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # noqa: E402
from gpt_neox_streaming import (  # noqa: E402
    Pythia70MEngine,
    _apply_partial_rope,
    _erf_approx,
    _gelu_exact_approx,
    _layer_norm,
    _rotate_half,
)
from run_causal_relay02 import (  # noqa: E402
    EXPECTED_SPLIT_SHA,
    FAMILIES,
    TMP_ROOT,
    stratified_bootstrap_ci95_fams,
)
from run_causal_relay04_stitching import EXPECTED_OOT_SHA, OOT_FAMILIES  # noqa: E402
from run_causal_relay05_l24_lowrank import (  # noqa: E402
    BATCH_SIZE,
    FIXED_EPOCHS,
    KL_BETA,
    LORA_LR_END,
    LORA_LR_START,
    LORA_WD,
    cosine_lr,
)
from run_causal_relay11_blind_prefix import PrefixLoRAStitcher, splice_after_sink  # noqa: E402
from run_causal_relay23_qs_depth_ladder import _load_font, _pair_avg  # noqa: E402
from run_causal_relay29_pythia_smol import _prep_norm  # noqa: E402
from run_causal_relay_audit import log_softmax_f64  # noqa: E402

CR33_NPZ = TMP_ROOT / "causal_relay_33_cache" / "into_pythia70m_maps_and_bounds.npz"
CR33_META = TMP_ROOT / "causal_relay_33_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_33_ckpt"

SEEDS = [36101, 36102, 36103, 36104, 36105]
THRESHOLDS = {"H1": 0.20, "H2": 0.15, "H3": 0.50, "H4": 0.05}
LOPO_RIDGE_LAMBDA = 1.0

# (arm_name, sender_tag, dst_layer, map_class, map_key)
PYTHIA_SPECS: List[Tuple[str, str, int, str, str]] = [
    ("Q12_ridge_P4", "Q12", 4, "ridge", "W_ridge_Q12_to_P4"),
    ("Q12_orth_P4", "Q12", 4, "orth", "W_orth_Q12_to_P4"),
    ("Q12_ridge_P2", "Q12", 2, "ridge", "W_ridge_Q12_to_P2"),
    ("Q12_orth_P2", "Q12", 2, "orth", "W_orth_Q12_to_P2"),
    ("S18_ridge_P4", "S18", 4, "ridge", "W_ridge_S18_to_P4"),
    ("S18_orth_P4", "S18", 4, "orth", "W_orth_S18_to_P4"),
    ("S18_ridge_P2", "S18", 2, "ridge", "W_ridge_S18_to_P2"),
    ("S18_orth_P2", "S18", 2, "orth", "W_orth_S18_to_P2"),
]
ALL_KEYS = tuple(s[0] for s in PYTHIA_SPECS) + ("nosnd_P4", "nosnd_P2")


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "pythia_revision": PYTHIA_REV,
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "kl_beta": KL_BETA,
        "wd": LORA_WD,
        "lr_start": LORA_LR_START,
        "lr_end": LORA_LR_END,
        "thresholds": THRESHOLDS,
        "lopo_ridge_lambda": LOPO_RIDGE_LAMBDA,
        "pythia_specs": PYTHIA_SPECS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


# ================= Exact GPT-NeoX (Pythia-70M) Analytical Partial Forward & Backward =================

def _layernorm_bwd(x: np.ndarray, w: np.ndarray, dy: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    g64 = (dy * w).astype(np.float64)
    mu = np.mean(x64, axis=-1, keepdims=True)
    c = x64 - mu
    var = np.mean(c * c, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + float(eps))
    xhat = c * rstd
    dx = rstd * (g64 - np.mean(g64, axis=-1, keepdims=True) - xhat * np.mean(g64 * xhat, axis=-1, keepdims=True))
    return dx.astype(np.float32)


def _gelu_bwd(x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    inv_sqrt2 = np.float32(1.0 / math.sqrt(2.0))
    inv_sqrt2pi = np.float32(1.0 / math.sqrt(2.0 * math.pi))
    cdf = np.float32(0.5) * (np.float32(1.0) + _erf_approx(x * inv_sqrt2))
    pdf = inv_sqrt2pi * np.exp(np.float32(-0.5) * (x * x))
    return (dy * (cdf + x * pdf)).astype(np.float32)


def _partial_rope_bwd(dy: np.ndarray, cos: np.ndarray, sin: np.ndarray, rotary_dim: int) -> np.ndarray:
    dy_rot = dy[..., :rotary_dim]
    dy_pass = dy[..., rotary_dim:]
    dx_rot = dy_rot * cos[None, :, :] - _rotate_half(dy_rot * sin[None, :, :])
    return np.concatenate((dx_rot, dy_pass), axis=-1).astype(np.float32)


def _pythia_layers_fwd_save(eng: Pythia70MEngine, h_init: np.ndarray, start_layer: int):
    h = h_init.astype(np.float32).copy()
    seq_len = h.shape[0]
    cos = eng.cos[:seq_len]
    sin = eng.sin[:seq_len]
    causal = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)
    scale = np.float32(1.0 / math.sqrt(eng.head_dim))
    caches = []
    for l_idx in range(start_layer, eng.num_layers):
        lw = eng.layers[l_idx]
        x_ln = _layer_norm(h, lw["in_w"], lw["in_b"], eng.layer_norm_eps)
        qkv = (x_ln @ lw["qkv_w"].T + lw["qkv_b"]).reshape(seq_len, eng.num_heads, 3, eng.head_dim)
        q_raw = np.transpose(qkv[:, :, 0, :], (1, 0, 2))
        k_raw = np.transpose(qkv[:, :, 1, :], (1, 0, 2))
        v = np.transpose(qkv[:, :, 2, :], (1, 0, 2))
        q = _apply_partial_rope(q_raw, cos, sin, eng.rotary_dim)
        k = _apply_partial_rope(k_raw, cos, sin, eng.rotary_dim)
        scores = (q @ np.transpose(k, (0, 2, 1))) * scale + causal[None, :, :]
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        ctx = np.transpose(probs @ v, (1, 0, 2)).reshape(seq_len, eng.hidden_size)
        attn = ctx @ lw["attn_w"].T + lw["attn_b"]

        mlp_ln = _layer_norm(h, lw["post_w"], lw["post_b"], eng.layer_norm_eps)
        mlp_pre = mlp_ln @ lw["mlp_in_w"].T + lw["mlp_in_b"]
        mlp_act = _gelu_exact_approx(mlp_pre)
        mlp = mlp_act @ lw["mlp_out_w"].T + lw["mlp_out_b"]
        h_out = h + attn + mlp
        caches.append((l_idx, h, q, k, v, probs, mlp_pre))
        h = h_out
    return h, caches, cos, sin, scale


def _pythia_layers_bwd(eng: Pythia70MEngine, dh_init: np.ndarray, caches, cos, sin, scale) -> np.ndarray:
    dh = dh_init.astype(np.float32)
    seq_len = dh.shape[0]
    for l_idx, h_in, q, k, v, probs, mlp_pre in reversed(caches):
        lw = eng.layers[l_idx]
        # Parallel branch 1: MLP
        d_mlp_act = dh @ lw["mlp_out_w"]
        d_mlp_pre = _gelu_bwd(mlp_pre, d_mlp_act)
        d_mlp_ln = d_mlp_pre @ lw["mlp_in_w"]
        dh_mlp = _layernorm_bwd(h_in, lw["post_w"], d_mlp_ln, eng.layer_norm_eps)

        # Parallel branch 2: Attention
        d_ctx = np.transpose((dh @ lw["attn_w"]).reshape(seq_len, eng.num_heads, eng.head_dim), (1, 0, 2))
        d_probs = d_ctx @ np.transpose(v, (0, 2, 1))
        d_v = np.transpose(probs, (0, 2, 1)) @ d_ctx
        dot_p = np.sum(d_probs * probs, axis=-1, keepdims=True)
        d_scores = probs * (d_probs - dot_p) * scale
        d_q = d_scores @ k
        d_k = np.transpose(d_scores, (0, 2, 1)) @ q

        d_q_raw = _partial_rope_bwd(d_q, cos, sin, eng.rotary_dim)
        d_k_raw = _partial_rope_bwd(d_k, cos, sin, eng.rotary_dim)
        d_qkv = np.stack(
            [
                np.transpose(d_q_raw, (1, 0, 2)),
                np.transpose(d_k_raw, (1, 0, 2)),
                np.transpose(d_v, (1, 0, 2)),
            ],
            axis=2,
        ).reshape(seq_len, 3 * eng.hidden_size)
        d_x_ln = d_qkv @ lw["qkv_w"]
        dh_attn = _layernorm_bwd(h_in, lw["in_w"], d_x_ln, eng.layer_norm_eps)

        dh = dh + dh_attn + dh_mlp
    return dh


def forward_pythia_prefix_batch_lps(
    eng: Pythia70MEngine,
    h_inits: Sequence[np.ndarray],
    start_layer: int,
) -> List[np.ndarray]:
    b_sz = len(h_inits)
    hn_batch = np.empty((b_sz, eng.hidden_size), dtype=np.float32)
    for i, h_i in enumerate(h_inits):
        h_out, _, _, _, _ = _pythia_layers_fwd_save(eng, h_i, start_layer)
        hn_batch[i] = _layer_norm(h_out[-1:], eng.final_norm_w, eng.final_norm_b, eng.layer_norm_eps)[0]
    logits_batch = hn_batch @ eng.embed_out.T
    return [log_softmax_f64(logits_batch[i]) for i in range(b_sz)]


def partial_fwd_bwd_pythia_prefix_batch_kl(
    eng: Pythia70MEngine,
    h_inits: Sequence[np.ndarray],
    prefix_lens: Sequence[int],
    start_layer: int,
    target_ids: Sequence[int],
    soft_priors: Optional[Sequence[np.ndarray]] = None,
    kl_beta: float = 0.0,
) -> Tuple[List[float], List[np.ndarray], List[np.ndarray]]:
    b_sz = len(h_inits)
    saved = []
    h_lasts = np.empty((b_sz, eng.hidden_size), dtype=np.float32)
    hn_batch = np.empty((b_sz, eng.hidden_size), dtype=np.float32)
    for i, h_i in enumerate(h_inits):
        h_out, caches, cos, sin, scale = _pythia_layers_fwd_save(eng, h_i, start_layer)
        h_last = h_out[-1:]
        h_lasts[i] = h_last[0]
        hn_batch[i] = _layer_norm(h_last, eng.final_norm_w, eng.final_norm_b, eng.layer_norm_eps)[0]
        saved.append((h_out.shape[0], caches, cos, sin, scale))

    logits_batch = hn_batch @ eng.embed_out.T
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

    dhn_batch = d_logits_batch @ eng.embed_out
    dh_prefixes: List[np.ndarray] = []
    for i in range(b_sz):
        seq_len, caches, cos, sin, scale = saved[i]
        dh_last = _layernorm_bwd(h_lasts[i : i + 1], eng.final_norm_w, dhn_batch[i : i + 1], eng.layer_norm_eps)[0]
        dh_full = np.zeros((seq_len, eng.hidden_size), dtype=np.float32)
        dh_full[-1] = dh_last
        dh_in = _pythia_layers_bwd(eng, dh_full, caches, cos, sin, scale)
        klen = int(prefix_lens[i])
        dh_prefixes.append(dh_in[1 : 1 + klen].copy())
    return losses, lps, dh_prefixes


def _pythia_loss_f64_gradcheck(
    eng: Pythia70MEngine,
    h_init64: np.ndarray,
    start_layer: int,
    tid: int,
    p0: np.ndarray,
    kl_beta: float,
) -> float:
    """Double-precision forward loss oracle for central finite-difference gradcheck (eliminates 50,304-vocab float32 KL cancellation)."""
    h = h_init64.astype(np.float64)
    seq_len = h.shape[0]
    cos = eng.cos[:seq_len].astype(np.float64)
    sin = eng.sin[:seq_len].astype(np.float64)
    causal = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float64), k=1)
    scale = 1.0 / math.sqrt(eng.head_dim)
    rd = eng.rotary_dim
    for l_idx in range(start_layer, eng.num_layers):
        lw = eng.layers[l_idx]
        mu = h.mean(axis=-1, keepdims=True)
        c = h - mu
        x_ln = c / np.sqrt((c * c).mean(axis=-1, keepdims=True) + eng.layer_norm_eps) * lw["in_w"].astype(np.float64) + lw["in_b"].astype(np.float64)
        qkv = (x_ln @ lw["qkv_w"].astype(np.float64).T + lw["qkv_b"].astype(np.float64)).reshape(seq_len, eng.num_heads, 3, eng.head_dim)
        qr = np.transpose(qkv[:, :, 0, :], (1, 0, 2))
        kr = np.transpose(qkv[:, :, 1, :], (1, 0, 2))
        v = np.transpose(qkv[:, :, 2, :], (1, 0, 2))

        def _rope64(z: np.ndarray) -> np.ndarray:
            zr, zp = z[..., :rd], z[..., rd:]
            zh = np.concatenate((-zr[..., rd // 2 :], zr[..., : rd // 2]), axis=-1)
            return np.concatenate((zr * cos[None, :, :] + zh * sin[None, :, :], zp), axis=-1)

        q, k = _rope64(qr), _rope64(kr)
        sc = (q @ np.transpose(k, (0, 2, 1))) * scale + causal[None, :, :]
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr /= np.sum(pr, axis=-1, keepdims=True)
        ctx = np.transpose(pr @ v, (1, 0, 2)).reshape(seq_len, eng.hidden_size)
        attn = ctx @ lw["attn_w"].astype(np.float64).T + lw["attn_b"].astype(np.float64)

        mu2 = h.mean(axis=-1, keepdims=True)
        c2 = h - mu2
        m_ln = c2 / np.sqrt((c2 * c2).mean(axis=-1, keepdims=True) + eng.layer_norm_eps) * lw["post_w"].astype(np.float64) + lw["post_b"].astype(np.float64)
        mp = m_ln @ lw["mlp_in_w"].astype(np.float64).T + lw["mlp_in_b"].astype(np.float64)
        # Match _gelu_exact_approx polynomial erf in float64
        inv_s2 = 1.0 / math.sqrt(2.0)
        z = mp * inv_s2
        az = np.abs(z)
        t_erf = 1.0 / (1.0 + 0.3275911 * az)
        poly = (((((1.061405429 * t_erf - 1.453152027) * t_erf) + 1.421413741) * t_erf - 0.284496736) * t_erf + 0.254829592) * t_erf
        erf_z = np.sign(z) * (1.0 - poly * np.exp(-(az * az)))
        ma = 0.5 * mp * (1.0 + erf_z)
        mlp = ma @ lw["mlp_out_w"].astype(np.float64).T + lw["mlp_out_b"].astype(np.float64)
        h = h + attn + mlp

    hl = h[-1:]
    mu3 = hl.mean(axis=-1, keepdims=True)
    c3 = hl - mu3
    hn = (c3 / np.sqrt((c3 * c3).mean(axis=-1, keepdims=True) + eng.layer_norm_eps) * eng.final_norm_w.astype(np.float64) + eng.final_norm_b.astype(np.float64))[0]
    logits = hn @ eng.embed_out.astype(np.float64).T
    lp = log_softmax_f64(logits)
    ce = float(-lp[int(tid)])
    p0_64 = p0.astype(np.float64)
    pos = p0_64 > 1e-30
    kl = float(np.sum(p0_64[pos] * (np.log(p0_64[pos]) - lp[pos])))
    return (1.0 - kl_beta) * ce + kl_beta * kl


def verify_pythia_grads_at_layer(
    eng: Pythia70MEngine,
    dst_layer: int,
    label: str,
    net: PrefixLoRAStitcher,
    x_k4: np.ndarray,
    h_rx: np.ndarray,
    tid: int,
    p0: np.ndarray,
) -> Dict[str, float]:
    p_s, cache = net.forward_slots(x_k4)
    klen = int(p_s.shape[0])
    h_sp = splice_after_sink(h_rx, p_s)
    _, _, dh_ps = partial_fwd_bwd_pythia_prefix_batch_kl(eng, [h_sp], [klen], dst_layer, [tid], [p0], KL_BETA)
    grads = net.backward_slots(dh_ps[0], cache)

    h_rx64 = h_rx.astype(np.float64)
    p_s64 = p_s.astype(np.float64)
    x64 = x_k4.astype(np.float64)
    eps_fd = 1e-5

    out: Dict[str, float] = {}
    u_dh = dh_ps[0].astype(np.float64) / (np.linalg.norm(dh_ps[0].astype(np.float64)) + 1e-18)
    lp_p = _pythia_loss_f64_gradcheck(eng, np.concatenate([h_rx64[:1], p_s64 + eps_fd * u_dh, h_rx64[1:]], axis=0), dst_layer, tid, p0, KL_BETA)
    lp_m = _pythia_loss_f64_gradcheck(eng, np.concatenate([h_rx64[:1], p_s64 - eps_fd * u_dh, h_rx64[1:]], axis=0), dst_layer, tid, p0, KL_BETA)
    fd_dh = (lp_p - lp_m) / (2.0 * eps_fd)
    an_dh = float(np.sum(dh_ps[0].astype(np.float64) * u_dh))
    rel_dh = abs(fd_dh - an_dh) / max(1e-4, abs(fd_dh) + abs(an_dh))
    out[f"{label}_dh_prefix_rel"] = round(rel_dh, 6)
    assert rel_dh < 0.01, f"{label}_dh_prefix failed: ana={an_dh:.6f} fd={fd_dh:.6f} rel={rel_dh:.6f}"

    n64 = {
        "W_base": net.W_base.astype(np.float64),
        "A": net.A.astype(np.float64),
        "B": net.B.astype(np.float64),
        "g": net.g.astype(np.float64),
        "log_s": net.log_s.astype(np.float64),
        "alpha_r": float(net.alpha_r),
        "norm_dst": float(net.norm_dst),
    }

    def _fwd_slots64(st: Dict[str, Any]) -> np.ndarray:
        raw = x64 @ st["W_base"] + st["alpha_r"] * ((x64 @ st["A"]) @ st["B"])
        rn = np.sqrt(np.sum(raw * raw, axis=1, keepdims=True) + 1e-8)
        s = math.exp(float(st["log_s"][0]))
        a = 1.0 / (1.0 + math.exp(-float(st["g"][0])))
        return (a * s * st["norm_dst"]) * (raw / rn)

    for pname in ("A", "B", "g", "log_s"):
        g64 = grads[pname].astype(np.float64)
        u = g64 / (np.linalg.norm(g64) + 1e-18)
        orig = n64[pname].copy()
        n64[pname] = orig + eps_fd * u
        pp = _fwd_slots64(n64)
        lp_p = _pythia_loss_f64_gradcheck(eng, np.concatenate([h_rx64[:1], pp, h_rx64[1:]], axis=0), dst_layer, tid, p0, KL_BETA)
        n64[pname] = orig - eps_fd * u
        pm_ = _fwd_slots64(n64)
        lp_m = _pythia_loss_f64_gradcheck(eng, np.concatenate([h_rx64[:1], pm_, h_rx64[1:]], axis=0), dst_layer, tid, p0, KL_BETA)
        n64[pname] = orig
        fd = (lp_p - lp_m) / (2.0 * eps_fd)
        an = float(np.sum(g64 * u))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        out[f"{label}_{pname}_rel"] = round(rel, 6)
        assert rel < 0.01, f"{label}_{pname} failed: ana={an:.6f} fd={fd:.6f} rel={rel:.6f}"
    return out


def eval_pythia_at_layer(
    eng: Pythia70MEngine,
    dst_layer: int,
    p_slots: Sequence[np.ndarray],
    items: Sequence[dict],
    pm: Mapping[str, str],
    bnds: Sequence[Mapping[int, np.ndarray]],
    net: PrefixLoRAStitcher,
) -> Dict[str, Any]:
    id_to_it = {it["id"]: it for it in items}
    id_to_idx = {it["id"]: i for i, it in enumerate(items)}
    h_gold = [splice_after_sink(bnds[i][dst_layer], p_slots[i]) for i in range(len(items))]
    h_donor = [splice_after_sink(bnds[i][dst_layer], p_slots[id_to_idx[pm[items[i]["id"]]]]) for i in range(len(items))]
    lp_g_list = forward_pythia_prefix_batch_lps(eng, h_gold, dst_layer)
    lp_d_list = forward_pythia_prefix_batch_lps(eng, h_donor, dst_layer)
    lp_g = {items[i]["id"]: lp_g_list[i] for i in range(len(items))}
    lp_d = {items[i]["id"]: lp_d_list[i] for i in range(len(items))}

    ds, glp = [], []
    t1 = t5 = pair_ok = sw = 0
    for it in items:
        iid, pid = it["id"], pm[it["id"]]
        yi, yp = int(it["target_id"]), int(id_to_it[pid]["target_id"])
        ai = int(it.get("alt_id", yp))
        lpg_i = lp_g[iid]
        rk = int(np.sum(lpg_i > lpg_i[yi])) + 1
        t1 += int(rk == 1)
        t5 += int(rk <= 5)
        ds.append(symmetric_swap_contrast(lpg_i[yi], lp_d[iid][yi], lp_g[pid][yp], lp_d[pid][yp]))
        glp.append(float(lpg_i[yi]))
        pair_ok += int(lpg_i[yi] > lpg_i[ai])
        sw += int(int(np.argmax(lpg_i)) != int(np.argmax(lp_d[iid])))

    n = float(len(items))
    g_raw = float(net.g[0])
    return {
        "top1_pct": round(100.0 * t1 / n, 4),
        "top5_pct": round(100.0 * t5 / n, 4),
        "mean_target_logp": round(float(np.mean(glp)), 4),
        "binary_pair_acc_pct": round(100.0 * pair_ok / n, 4),
        "answer_switch_rate_pct": round(100.0 * sw / n, 4),
        "delta_sym": [round(float(v), 6) for v in ds],
        "gold_target_logp": [round(float(v), 6) for v in glp],
        "learned_alpha": round(1.0 / (1.0 + float(np.exp(-g_raw))), 5),
        "learned_scale": round(float(np.exp(float(net.log_s[0]))), 5),
    }


def _unpack_pythia_rx(z: Any, prefix: str, depths: Sequence[int]) -> List[Dict[int, np.ndarray]]:
    lens = z[f"{prefix}_rx_lens"]
    out: List[Dict[int, np.ndarray]] = []
    for i in range(int(lens.shape[0])):
        L_len = int(lens[i])
        out.append({dL: z[f"{prefix}_rx_P{dL}"][i, :L_len].astype(np.float32) for dL in depths})
    return out


# ================= Part B: 6-Fold LOPO 3-Family Mechanistic Relay Atlas =================

MODEL_SPECS = {
    "pythia70m": {"layers": 6, "dim": 512},
    "smollm2_135m": {"layers": 30, "dim": 576},
    "qwen25_05b": {"layers": 24, "dim": 896},
}


def _build_3family_30cell_atlas(
    b0_tr_priors: Mapping[str, float],
    c33_meta_maps: Mapping[str, Any],
    new_pythia_v2_sum: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Assemble all 30 protocol-homogeneous 5-seed trained cross-family cells across the 6
    directed pairs of `{pythia70m, smollm2_135m, qwen25_05b}` directly from committed report JSONs
    + C56's newly measured `S->P` and `Q->P` cells (ZERO held-out task labels in features!).
    """
    rep = lambda n: json.loads((BENCH_DIR / f"causal_relay_{n}_report.json").read_text(encoding="utf-8"))  # noqa: E731
    r15, r16, r21, r22, r23, r24, r27, r29 = rep(15), rep(16), rep(21), rep(22), rep(23), rep(24), rep(27), rep(29)

    # (cell_id, src_m, src_L, dst_m, dst_L, map_cls, r2_orth, r2_ridge, obs_dsym, provenance)
    raw_specs: List[Tuple[str, str, int, str, int, str, float, float, float, str]] = [
        # Fold 1: SmolLM2 -> Qwen2.5 (8 unique cells)
        ("S12_orth_Q12", "smollm2_135m", 12, "qwen25_05b", 12, "orth", 0.33628, 0.53848, r21["v2_summary_5seed"]["S12_orth_Q12"]["delta_sym_mean"]["mean"], "CR21"),
        ("S18_orth_Q12", "smollm2_135m", 18, "qwen25_05b", 12, "orth", 0.38130, 0.55533, r22["v2_summary_5seed"]["S18_orth_Q12"]["delta_sym_mean"]["mean"], "CR22"),
        ("S18_orth_Q14", "smollm2_135m", 18, "qwen25_05b", 14, "orth", r24["design"]["neutral_r2"]["Q14_orth"], r24["design"]["neutral_r2"]["Q14_ridge"], r24["v2_summary_5seed"]["S18_orth_Q14"]["delta_sym_mean"]["mean"], "CR24"),
        ("S18_orth_Q16", "smollm2_135m", 18, "qwen25_05b", 16, "orth", r24["design"]["neutral_r2"]["Q16_orth"], r24["design"]["neutral_r2"]["Q16_ridge"], r24["v2_summary_5seed"]["S18_orth_Q16"]["delta_sym_mean"]["mean"], "CR24"),
        ("S18_ridge_Q16", "smollm2_135m", 18, "qwen25_05b", 16, "ridge", r24["design"]["neutral_r2"]["Q16_orth"], r24["design"]["neutral_r2"]["Q16_ridge"], r24["v2_summary_5seed"]["S18_ridge_Q16"]["delta_sym_mean"]["mean"], "CR24"),
        ("S18_orth_Q18", "smollm2_135m", 18, "qwen25_05b", 18, "orth", r24["design"]["neutral_r2"]["Q18_orth"], r24["design"]["neutral_r2"]["Q18_ridge"], r24["v2_summary_5seed"]["S18_orth_Q18"]["delta_sym_mean"]["mean"], "CR24"),
        ("S18_orth_Q20", "smollm2_135m", 18, "qwen25_05b", 20, "orth", 0.01369, 0.41848, r22["v2_summary_5seed"]["S18_orth_Q20"]["delta_sym_mean"]["mean"], "CR22"),
        ("S24_orth_Q20", "smollm2_135m", 24, "qwen25_05b", 20, "orth", 0.20884, 0.49716, r15["arm_summary_5seed"]["S24_orth"]["delta_sym_mean"]["mean"], "CR15"),
        # Fold 2: Qwen2.5 -> SmolLM2 (5 unique cells)
        ("Q12_ridge_S12", "qwen25_05b", 12, "smollm2_135m", 12, "ridge", r23["design"]["maps_meta"]["Q12_to_S12"]["orth_val_r2_centered"], r23["design"]["maps_meta"]["Q12_to_S12"]["ridge_val_r2_centered"], r23["v2_summary_5seed"]["Q12_ridge_S12"]["delta_sym_mean"]["mean"], "CR23"),
        ("Q12_ridge_S18", "qwen25_05b", 12, "smollm2_135m", 18, "ridge", r23["design"]["maps_meta"]["Q12_to_S18"]["orth_val_r2_centered"], r23["design"]["maps_meta"]["Q12_to_S18"]["ridge_val_r2_centered"], r23["v2_summary_5seed"]["Q12_ridge_S18"]["delta_sym_mean"]["mean"], "CR23"),
        ("Q12_ridge_S24", "qwen25_05b", 12, "smollm2_135m", 24, "ridge", r16["design"]["w_ctx_qs_mid_meta"]["layers"]["Q12_to_S24"]["orth_val_r2_centered"], r16["design"]["w_ctx_qs_mid_meta"]["layers"]["Q12_to_S24"]["ridge_val_r2_centered"], r23["v2_summary_5seed"]["Q12_ridge_S24"]["delta_sym_mean"]["mean"], "CR23"),
        ("Q12_orth_S24", "qwen25_05b", 12, "smollm2_135m", 24, "orth", r16["design"]["w_ctx_qs_mid_meta"]["layers"]["Q12_to_S24"]["orth_val_r2_centered"], r16["design"]["w_ctx_qs_mid_meta"]["layers"]["Q12_to_S24"]["ridge_val_r2_centered"], r16["arm_summary_5seed"]["Q12_orth"]["delta_sym_mean"]["mean"], "CR16"),
        ("Q18_orth_S24", "qwen25_05b", 18, "smollm2_135m", 24, "orth", r16["design"]["w_ctx_qs_mid_meta"]["layers"]["Q18_to_S24"]["orth_val_r2_centered"], r16["design"]["w_ctx_qs_mid_meta"]["layers"]["Q18_to_S24"]["ridge_val_r2_centered"], r16["arm_summary_5seed"]["Q18_orth"]["delta_sym_mean"]["mean"], "CR16"),
        # Fold 3: Pythia-70M -> Qwen2.5 (5 unique cells)
        ("P4_orth_Q14", "pythia70m", 4, "qwen25_05b", 14, "orth", r27["design"]["neutral_r2"]["P4_Q14_orth"], r27["design"]["neutral_r2"]["P4_Q14_ridge"], r27["v2_summary_5seed"]["P4_orth_Q14"]["delta_sym_mean"]["mean"], "CR27"),
        ("P4_ridge_Q14", "pythia70m", 4, "qwen25_05b", 14, "ridge", r27["design"]["neutral_r2"]["P4_Q14_orth"], r27["design"]["neutral_r2"]["P4_Q14_ridge"], r27["v2_summary_5seed"]["P4_ridge_Q14"]["delta_sym_mean"]["mean"], "CR27"),
        ("P5_orth_Q14", "pythia70m", 5, "qwen25_05b", 14, "orth", r27["design"]["neutral_r2"]["P5_Q14_orth"], r27["design"]["neutral_r2"]["P5_Q14_ridge"], r27["v2_summary_5seed"]["P5_orth_Q14"]["delta_sym_mean"]["mean"], "CR27"),
        ("P4_orth_Q16", "pythia70m", 4, "qwen25_05b", 16, "orth", r29["design"]["neutral_r2"]["P4_Q16_orth"], r29["design"]["neutral_r2"]["P4_Q16_ridge"], r29["v2_summary_5seed"]["P4_orth_Q16"]["delta_sym_mean"]["mean"], "CR29"),
        ("P4_ridge_Q16", "pythia70m", 4, "qwen25_05b", 16, "ridge", r29["design"]["neutral_r2"]["P4_Q16_orth"], r29["design"]["neutral_r2"]["P4_Q16_ridge"], r29["v2_summary_5seed"]["P4_ridge_Q16"]["delta_sym_mean"]["mean"], "CR29"),
        # Fold 4: Pythia-70M -> SmolLM2 (4 unique cells)
        ("P4_ridge_S18", "pythia70m", 4, "smollm2_135m", 18, "ridge", r29["design"]["neutral_r2"]["P4_S18_orth"], r29["design"]["neutral_r2"]["P4_S18_ridge"], r29["v2_summary_5seed"]["P4_ridge_S18"]["delta_sym_mean"]["mean"], "CR29"),
        ("P4_orth_S24", "pythia70m", 4, "smollm2_135m", 24, "orth", r29["design"]["neutral_r2"]["P4_S24_orth"], r29["design"]["neutral_r2"]["P4_S24_ridge"], r29["v2_summary_5seed"]["P4_orth_S24"]["delta_sym_mean"]["mean"], "CR29"),
        ("P4_ridge_S24", "pythia70m", 4, "smollm2_135m", 24, "ridge", r29["design"]["neutral_r2"]["P4_S24_orth"], r29["design"]["neutral_r2"]["P4_S24_ridge"], r29["v2_summary_5seed"]["P4_ridge_S24"]["delta_sym_mean"]["mean"], "CR29"),
        ("P5_ridge_S24", "pythia70m", 5, "smollm2_135m", 24, "ridge", r29["design"]["neutral_r2"]["P5_S24_orth"], r29["design"]["neutral_r2"]["P5_S24_ridge"], r29["v2_summary_5seed"]["P5_S24_dsym" if False else "P5_ridge_S24"]["delta_sym_mean"]["mean"], "CR29"),
    ]
    # Fold 5 & Fold 6: 8 BRAND-NEW prospective cells (SmolLM2 -> Pythia-70M & Qwen2.5 -> Pythia-70M)
    for arm_nm, s_tag, dL, mcls, _ in PYTHIA_SPECS:
        src_m, sL = ("qwen25_05b", 12) if s_tag == "Q12" else ("smollm2_135m", 18)
        m_info = c33_meta_maps[f"{s_tag}_to_P{dL}"]
        raw_specs.append((
            arm_nm,
            src_m,
            sL,
            "pythia70m",
            dL,
            mcls,
            float(m_info["orth_val_r2_centered"]),
            float(m_info["ridge_val_r2_centered"]),
            float(new_pythia_v2_sum[arm_nm]["delta_sym_mean"]["mean"]),
            "CR33_prospective",
        ))

    cells: List[Dict[str, Any]] = []
    for cid, sm, sL, dm, dL, mcls, r2o, r2r, y_obs, prov in raw_specs:
        Ls, Ds = MODEL_SPECS[sm]["layers"], MODEL_SPECS[sm]["dim"]
        Ld, Dd = MODEL_SPECS[dm]["layers"], MODEL_SPECS[dm]["dim"]
        r_src = float(sL) / float(Ls)
        r_dst = float(dL) / float(Ld)
        r_rem = float(Ld - dL) / float(Ld)
        r2_chosen = r2r if mcls == "ridge" else r2o
        is_ridge = 1.0 if mcls == "ridge" else 0.0
        cells.append({
            "cell_id": cid,
            "direction": f"{sm}->{dm}",
            "provenance": prov,
            "prospective_unseen_at_prereg": prov == "CR33_prospective",
            "src_model": sm,
            "src_layer": sL,
            "dst_model": dm,
            "dst_layer": dL,
            "map_class": mcls,
            "observed_delta_sym": round(float(y_obs), 6),
            "atlas_lin_features": {
                "src_depth_frac": round(r_src, 6),
                "dst_depth_frac": round(r_dst, 6),
                "layer_offset": round(r_dst - r_src, 6),
                "dim_ratio": round(float(Dd) / float(Ds), 6),
                "is_ridge": is_ridge,
            },
            "mech_features": {
                "b0_rx_train_margin": round(float(b0_tr_priors[dm]), 6),
                "b0_tx_train_margin": round(float(b0_tr_priors[sm]), 6),
                "rem_sweet_prox": round(1.0 - abs(r_rem - 0.30) / 0.30, 6),
                "src_mid_prox": round(1.0 - abs(r_src - 0.60) / 0.40, 6),
                "neutral_r2_clipped": round(max(-0.50, min(1.00, float(r2_chosen))), 6),
                "aniso_ridge_gain": round(is_ridge * max(0.0, float(r2r - r2o)), 6),
            },
        })
    assert len(cells) == 30
    return cells


def _run_lopo_evaluation(cells: List[Dict[str, Any]]) -> Dict[str, Any]:
    directions = sorted({c["direction"] for c in cells})
    assert len(directions) == 6
    lin_names = ("src_depth_frac", "dst_depth_frac", "layer_offset", "dim_ratio", "is_ridge")
    mech_names = ("b0_rx_train_margin", "b0_tx_train_margin", "rem_sweet_prox", "src_mid_prox", "neutral_r2_clipped", "aniso_ridge_gain")

    def _fit_predict_std_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray]:
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
        Z_tr = (X_tr - mu) / sd
        Z_te = (X_te - mu) / sd
        D_tr = np.column_stack([np.ones(Z_tr.shape[0], dtype=np.float64), Z_tr])
        D_te = np.column_stack([np.ones(Z_te.shape[0], dtype=np.float64), Z_te])
        pen = np.eye(D_tr.shape[1], dtype=np.float64) * float(lam)
        pen[0, 0] = 0.0
        beta = np.linalg.solve(D_tr.T @ D_tr + pen, D_tr.T @ y_tr)
        return D_te @ beta, beta

    preds_const = np.zeros(len(cells), dtype=np.float64)
    preds_lin = np.zeros(len(cells), dtype=np.float64)
    preds_mech = np.zeros(len(cells), dtype=np.float64)
    y_all = np.asarray([c["observed_delta_sym"] for c in cells], dtype=np.float64)
    X_lin_all = np.asarray([[c["atlas_lin_features"][k] for k in lin_names] for c in cells], dtype=np.float64)
    X_mech_all = np.asarray([[c["mech_features"][k] for k in mech_names] for c in cells], dtype=np.float64)

    fold_summaries: Dict[str, Any] = {}
    for d_hold in directions:
        te_mask = np.asarray([c["direction"] == d_hold for c in cells], dtype=bool)
        tr_mask = ~te_mask
        y_tr, y_te = y_all[tr_mask], y_all[te_mask]
        p_c = np.full(y_te.shape, float(np.mean(y_tr)), dtype=np.float64)
        p_l, _ = _fit_predict_std_ridge(X_lin_all[tr_mask], y_tr, X_lin_all[te_mask], LOPO_RIDGE_LAMBDA)
        p_m, beta_m = _fit_predict_std_ridge(X_mech_all[tr_mask], y_tr, X_mech_all[te_mask], LOPO_RIDGE_LAMBDA)
        preds_const[te_mask] = p_c
        preds_lin[te_mask] = p_l
        preds_mech[te_mask] = p_m
        fold_summaries[d_hold] = {
            "n_test_cells": int(np.sum(te_mask)),
            "mean_observed": round(float(np.mean(y_te)), 5),
            "mean_pred_const": round(float(np.mean(p_c)), 5),
            "mean_pred_atlas_lin": round(float(np.mean(p_l)), 5),
            "mean_pred_mech": round(float(np.mean(p_m)), 5),
            "mae_const": round(float(np.mean(np.abs(p_c - y_te))), 5),
            "mae_atlas_lin": round(float(np.mean(np.abs(p_l - y_te))), 5),
            "mae_mech": round(float(np.mean(np.abs(p_m - y_te))), 5),
            "std_coefficients_mech": {k: round(float(v), 5) for k, v in zip(("intercept",) + mech_names, beta_m)},
        }

    for idx, c in enumerate(cells):
        c["lopo_pred_const"] = round(float(preds_const[idx]), 6)
        c["lopo_pred_atlas_lin"] = round(float(preds_lin[idx]), 6)
        c["lopo_pred_mech"] = round(float(preds_mech[idx]), 6)

    ev_lin = atlas_core.evaluate_prediction(preds_lin.tolist(), y_all.tolist())
    ev_mech = atlas_core.evaluate_prediction(preds_mech.tolist(), y_all.tolist())
    mae_const_lopo = float(np.mean(np.abs(preds_const - y_all)))

    # Prospective-only subset (8 brand-new ->Pythia-70M cells, unseen at preregistration!)
    prosp_mask = np.asarray([c["prospective_unseen_at_prereg"] for c in cells], dtype=bool)
    ev_prosp_lin = atlas_core.evaluate_prediction(preds_lin[prosp_mask].tolist(), y_all[prosp_mask].tolist())
    ev_prosp_mech = atlas_core.evaluate_prediction(preds_mech[prosp_mask].tolist(), y_all[prosp_mask].tolist())
    mae_prosp_const = float(np.mean(np.abs(preds_const[prosp_mask] - y_all[prosp_mask])))

    # Paired 30-cell error reductions
    err_diff_vs_lin = (np.abs(preds_lin - y_all) - np.abs(preds_mech - y_all)).tolist()
    err_diff_vs_const = (np.abs(preds_const - y_all) - np.abs(preds_mech - y_all)).tolist()

    # Bootstrap CI on LOPO MAE reduction & Spearman rho
    rng = np.random.default_rng(20261230)
    n_c = len(cells)
    picks = rng.integers(0, n_c, size=(10_000, n_c))
    boot_diff_lin = np.mean(np.asarray(err_diff_vs_lin, dtype=np.float64)[picks], axis=1)
    boot_diff_const = np.mean(np.asarray(err_diff_vs_const, dtype=np.float64)[picks], axis=1)
    boot_rho_mech = np.asarray([
        atlas_core.evaluate_prediction(preds_mech[p].tolist(), y_all[p].tolist())["spearman_rho"]
        for p in picks[:2000]
    ], dtype=np.float64)

    # Zero-shot vs Low-Rank Stitcher SNR transition audit vs committed relay_atlas_pilot_report.json
    zs_pilot = json.loads((BENCH_DIR / "relay_atlas_pilot_report.json").read_text(encoding="utf-8"))
    zs_geom_rows = [r["observed_delta_sym"] for r in zs_pilot["metrics"]["rows"] if r["map_class"] in ("orthogonal", "ridge")]

    return {
        "n_cells": n_c,
        "n_directed_folds": len(directions),
        "lopo_ridge_lambda": LOPO_RIDGE_LAMBDA,
        "overall_6fold_lopo": {
            "mae_const_lopo": round(mae_const_lopo, 6),
            "mae_atlas_lin": round(float(ev_lin["mae"]), 6),
            "mae_mech": round(float(ev_mech["mae"]), 6),
            "mae_gain_mech_vs_atlas_lin": round(float(np.mean(err_diff_vs_lin)), 6),
            "mae_gain_mech_vs_const": round(float(np.mean(err_diff_vs_const)), 6),
            "spearman_rho_atlas_lin": round(float(ev_lin["spearman_rho"]), 6),
            "spearman_rho_mech": round(float(ev_mech["spearman_rho"]), 6),
            "positive_cells_vs_atlas_lin": int(sum(1 for v in err_diff_vs_lin if v > 0.0)),
            "positive_cells_vs_const": int(sum(1 for v in err_diff_vs_const if v > 0.0)),
            "positive_folds_vs_atlas_lin": int(sum(1 for f in fold_summaries.values() if f["mae_mech"] < f["mae_atlas_lin"])),
            "positive_folds_vs_const": int(sum(1 for f in fold_summaries.values() if f["mae_mech"] < f["mae_const"])),
            "boot95_gain_vs_atlas_lin": {
                "mean": round(float(np.mean(err_diff_vs_lin)), 6),
                "low": round(float(np.percentile(boot_diff_lin, 2.5)), 6),
                "high": round(float(np.percentile(boot_diff_lin, 97.5)), 6),
            },
            "boot95_gain_vs_const": {
                "mean": round(float(np.mean(err_diff_vs_const)), 6),
                "low": round(float(np.percentile(boot_diff_const, 2.5)), 6),
                "high": round(float(np.percentile(boot_diff_const, 97.5)), 6),
            },
            "boot95_spearman_rho_mech": {
                "mean": round(float(ev_mech["spearman_rho"]), 6),
                "low": round(float(np.percentile(boot_rho_mech, 2.5)), 6),
                "high": round(float(np.percentile(boot_rho_mech, 97.5)), 6),
            },
            "sign_flip_p_vs_atlas_lin": float(
                pair_level_summary(
                    [v for v in err_diff_vs_lin for _ in (0, 1)],
                    [i for i in range(len(err_diff_vs_lin)) for _ in (0, 1)],
                    alternative="greater",
                    effect_index=40,
                )["p_value"]
            ),
            "sign_flip_p_vs_const": float(
                pair_level_summary(
                    [v for v in err_diff_vs_const for _ in (0, 1)],
                    [i for i in range(len(err_diff_vs_const)) for _ in (0, 1)],
                    alternative="greater",
                    effect_index=41,
                )["p_value"]
            ),
        },
        "prospective_into_pythia_8cells": {
            "n_cells": int(np.sum(prosp_mask)),
            "mae_const_lopo": round(mae_prosp_const, 6),
            "mae_atlas_lin": round(float(ev_prosp_lin["mae"]), 6),
            "mae_mech": round(float(ev_prosp_mech["mae"]), 6),
            "spearman_rho_atlas_lin": round(float(ev_prosp_lin["spearman_rho"]), 6),
            "spearman_rho_mech": round(float(ev_prosp_mech["spearman_rho"]), 6),
        },
        "zeroshot_vs_adapted_snr_diagnosis": {
            "draft_relay_atlas_0param_max_abs_dsym": round(float(np.max(np.abs(zs_geom_rows))), 6),
            "draft_relay_atlas_0param_sd_dsym": round(float(np.std(zs_geom_rows)), 6),
            "trained_3fam_atlas_max_abs_dsym": round(float(np.max(np.abs(y_all))), 6),
            "trained_3fam_atlas_sd_dsym": round(float(np.std(y_all)), 6),
            "signal_range_amplification_x": round(float(np.max(np.abs(y_all)) / max(1e-8, np.max(np.abs(zs_geom_rows)))), 2),
        },
        "by_fold": fold_summaries,
        "paired_cell_err_diff_vs_atlas_lin": [round(v, 6) for v in err_diff_vs_lin],
        "cells": cells,
    }


def render_chart_33(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: _load_font(s, bold=True)  # noqa: E731
    fm = _load_font(12, bold=False)
    fms = _load_font(11, bold=False)

    d.text((28, 14), "CAUSAL-RELAY-33 (C56) -- REVERSE INTO-PYTHIA-70M (6/6 PAIRS) & 6-FOLD LOPO MECHANISTIC RELAY ATLAS", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "First stitching INTO GPT-NeoX ({Qwen2, Llama}->Pythia L{2,4}, 5 seeds 36101..36105) + 30-cell 3-Family LOPO Law | PyTorch parity: NO | Ext repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (H1-H3 Into-Pythia, H4 6-Fold LOPO)", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    lopo_ov = rep["mechanistic_atlas_lopo"]["overall_6fold_lopo"]
    rows = [
        ("H1 v2 dsym Q12_ridge_P4 > 0.20", aggs["H1_v2_Q12_ridge_P4_dsym"]["seed_t_ci95"], f"{aggs['H1_v2_Q12_ridge_P4_dsym']['positive_seeds']}/5", 0.20, rep["hypotheses"]["H1"]["supported"]),
        ("H2 v2 dsym S18_ridge_P4 > 0.15", aggs["H2_v2_S18_ridge_P4_dsym"]["seed_t_ci95"], f"{aggs['H2_v2_S18_ridge_P4_dsym']['positive_seeds']}/5", 0.15, rep["hypotheses"]["H2"]["supported"]),
        ("H3 v2 logP Q12r_P4 - nosnd > 0.50", aggs["H3_v2_Q12r_P4_minus_nosnd_logp"]["seed_t_ci95"], f"{aggs['H3_v2_Q12r_P4_minus_nosnd_logp']['positive_seeds']}/5", 0.50, rep["hypotheses"]["H3"]["supported"]),
        ("H4 LOPO MAE(lin - mech) > 0.05", lopo_ov["boot95_gain_vs_atlas_lin"], f"{lopo_ov['positive_cells_vs_atlas_lin']}/30c", 0.05, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.3, 0.0, 0.8]
    for _, ci, _, thr, _ in rows:
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.25, max(all_v) + 0.55
    px0, px1 = 304, 728
    mx = lambda v: px0 + (v - xmin) / (xmax - xmin) * (px1 - px0)  # noqa: E731
    d.line([mx(0), 124, mx(0), 392], fill=(95, 118, 160), width=1)
    for i, (lbl, ci, pos_s, thr, ok) in enumerate(rows):
        y = 148 + i * 62
        col = (52, 211, 153) if ok else (248, 113, 113)
        d.text((42, y - 9), lbl, fill=(224, 232, 248), font=fm)
        d.line([mx(thr), y - 20, mx(thr), y + 20], fill=(251, 191, 36), width=2)
        d.line([mx(ci["low"]), y, mx(ci["high"]), y], fill=col, width=4)
        d.ellipse([mx(ci["mean"]) - 6, y - 6, mx(ci["mean"]) + 6, y + 6], fill=col)
        st = "PASS" if ok else "FAIL"
        txt = f"{ci['mean']:+.3f} [{ci['low']:+.2f}, {ci['high']:+.2f}] ({pos_s}) {st}"
        if mx(ci["high"]) > px1 - 245:
            tx = px0 + 4
            ty = y + 12
        else:
            tx = int(mx(max(ci["high"], thr))) + 10
            ty = y - 9
        d.rectangle([tx - 3, ty - 1, tx + len(txt) * 7, ty + 14], fill=(12, 19, 36))
        d.text((tx, ty), txt, fill=col, font=fms)
    d.text((42, 420), "Yellow = pre-reg threshold. Directional Holm p < 0.05 across H1-H4.", fill=(154, 174, 216), font=fms)

    # Panel 2: Prospective Into-Pythia-70M (8 arms) v2 & OOT d_sym
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Prospective Into-Pythia-70M Receiver (8 Arms): v2 & OOT d_sym", fill=(96, 165, 250), font=fb(14))
    v2s, oots = rep["v2_summary_5seed"], rep["oot_summary_5seed"]
    arm_cols = [
        ("Q12_ridge_P4", "QrP4", (52, 211, 153)),
        ("Q12_orth_P4", "QoP4", (251, 191, 36)),
        ("Q12_ridge_P2", "QrP2", (96, 165, 250)),
        ("Q12_orth_P2", "QoP2", (148, 163, 184)),
        ("S18_ridge_P4", "SrP4", (167, 139, 250)),
        ("S18_orth_P4", "SoP4", (244, 114, 182)),
        ("S18_ridge_P2", "SrP2", (56, 189, 248)),
        ("S18_orth_P2", "SoP2", (248, 113, 113)),
    ]
    by0, by1 = 152, 392
    bx0, bx1 = 812, 1516
    vals_p2 = [v2s[a]["delta_sym_mean"]["mean"] for a, _, _ in arm_cols] + [oots[a]["delta_sym_mean"]["mean"] for a, _, _ in arm_cols] + [-0.1, 0.5]
    dmin, dmax = min(vals_p2) - 0.15, max(vals_p2) + 0.25
    my = lambda v: by1 - (v - dmin) / (dmax - dmin) * (by1 - by0)  # noqa: E731
    d.text((bx0, 120), "Solid = v2 (31 intact pairs) | Dim = OOT (12 pairs) | Binary Acc (%) printed below", fill=(195, 212, 240), font=fms)
    d.rectangle([bx0, by0, bx1, by1], outline=(48, 66, 108), width=1)
    d.line([bx0, my(0), bx1, my(0)], fill=(120, 145, 190), width=1)
    for i, (ak, slb, col) in enumerate(arm_cols):
        cx = bx0 + 14 + i * 86
        vd = v2s[ak]["delta_sym_mean"]["mean"]
        od = oots[ak]["delta_sym_mean"]["mean"]
        vb = v2s[ak]["binary_pair_acc_pct"]["mean"]
        dim = tuple(max(40, int(c * 0.62)) for c in col)
        d.rectangle([cx, min(my(0), my(vd)), cx + 30, max(my(0), my(vd))], fill=col)
        d.rectangle([cx + 33, min(my(0), my(od)), cx + 63, max(my(0), my(od))], fill=dim)
        d.text((cx + 8, by1 + 6), slb, fill=(224, 232, 248), font=fms)
        d.text((cx + 4, by1 + 22), f"{vb:.0f}%", fill=col, font=fms)
        ty = max(by0 + 2, min(my(0), my(vd)) - 14) if vd >= 0 else min(by1 - 14, max(my(0), my(vd)) + 2)
        d.text((cx - 1, ty), f"{vd:+.2f}", fill=col, font=fms)

    # Panel 3: 6-Fold LOPO Out-of-Pair Scatter (Predicted vs Observed across 30 3-family cells)
    d.rounded_rectangle([24, 476, 756, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. 6-Fold LOPO Out-of-Pair Prediction (30 Cells, 6 Directed Pairs)", fill=(251, 191, 36), font=fb(14))
    cells = rep["mechanistic_atlas_lopo"]["cells"]
    dir_cols = {
        "smollm2_135m->qwen25_05b": (52, 211, 153),
        "qwen25_05b->smollm2_135m": (96, 165, 250),
        "pythia70m->qwen25_05b": (167, 139, 250),
        "pythia70m->smollm2_135m": (251, 191, 36),
        "smollm2_135m->pythia70m": (244, 114, 182),
        "qwen25_05b->pythia70m": (56, 189, 248),
    }
    dir_short = {
        "smollm2_135m->qwen25_05b": "S->Q",
        "qwen25_05b->smollm2_135m": "Q->S",
        "pythia70m->qwen25_05b": "P->Q",
        "pythia70m->smollm2_135m": "P->S",
        "smollm2_135m->pythia70m": "S->P*",
        "qwen25_05b->pythia70m": "Q->P*",
    }
    for li, (dk, dcol) in enumerate(dir_cols.items()):
        lx = 48 + li * 112
        d.ellipse([lx, 522, lx + 11, 533], fill=dcol)
        d.text((lx + 16, 520), dir_short[dk], fill=(220, 230, 248), font=fms)
    sx0, sx1, sy0, sy1 = 76, 728, 554, 834
    v_lo, v_hi = -0.35, 2.75
    msx = lambda v: sx0 + (max(v_lo, min(v_hi, v)) - v_lo) / (v_hi - v_lo) * (sx1 - sx0)  # noqa: E731
    msy = lambda v: sy1 - (max(v_lo, min(v_hi, v)) - v_lo) / (v_hi - v_lo) * (sy1 - sy0)  # noqa: E731
    d.rectangle([sx0, sy0, sx1, sy1], outline=(48, 66, 108), width=1)
    d.line([msx(v_lo), msy(v_lo), msx(v_hi), msy(v_hi)], fill=(95, 118, 160), width=1)
    for c in cells:
        col = dir_cols[c["direction"]]
        px_m, py_m = msx(c["lopo_pred_mech"]), msy(c["observed_delta_sym"])
        r_pt = 6 if c["prospective_unseen_at_prereg"] else 5
        d.ellipse([px_m - r_pt, py_m - r_pt, px_m + r_pt, py_m + r_pt], fill=col, outline=(240, 248, 255) if c["prospective_unseen_at_prereg"] else None)
    d.text((54, 846), "x = LOPO Predicted d_sym (M_mech, unseen family pair!) | y = Observed 5-seed d_sym (* = new C56 folds)", fill=(165, 185, 225), font=fms)
    d.text((54, 868), f"M_mech LOPO: MAE={lopo_ov['mae_mech']:.3f}, Spearman rho={lopo_ov['spearman_rho_mech']:+.3f} vs M_atlas_lin MAE={lopo_ov['mae_atlas_lin']:.3f}, rho={lopo_ov['spearman_rho_atlas_lin']:+.3f}", fill=(52, 211, 153), font=fms)

    # Panel 4: LOPO Fold Breakdown & SNR Diagnosis Table
    d.rounded_rectangle([780, 476, 1536, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. 6-Fold LOPO Breakdown & Zero-Shot vs Adapted SNR Diagnosis", fill=(192, 132, 252), font=fb(14))
    d.text((798, 520), "Held-Out Pair            N   ObsMean  PredMech  MAE_const MAE_lin  MAE_mech", fill=(154, 174, 216), font=fms)
    d.line([798, 538, 1518, 538], fill=(48, 66, 108), width=1)
    bf = rep["mechanistic_atlas_lopo"]["by_fold"]
    for fi, dk in enumerate(dir_cols):
        f = bf[dk]
        y = 548 + fi * 26
        win = f["mae_mech"] < f["mae_atlas_lin"]
        col = dir_cols[dk]
        ln = (
            f"{dk:<23s} {f['n_test_cells']:2d}   {f['mean_observed']:+6.3f}    {f['mean_pred_mech']:+6.3f}    "
            f"{f['mae_const']:6.3f}   {f['mae_atlas_lin']:6.3f}   {f['mae_mech']:6.3f}{' *' if win else ''}"
        )
        d.text((798, y), ln, fill=col, font=fms)
    d.line([798, 712, 1518, 712], fill=(48, 66, 108), width=1)
    pr8 = rep["mechanistic_atlas_lopo"]["prospective_into_pythia_8cells"]
    snr = rep["mechanistic_atlas_lopo"]["zeroshot_vs_adapted_snr_diagnosis"]
    d.text((798, 724), f"Overall 6-Fold LOPO (30 cells): MAE const={lopo_ov['mae_const_lopo']:.3f} | lin={lopo_ov['mae_atlas_lin']:.3f} | mech={lopo_ov['mae_mech']:.3f}", fill=(52, 211, 153), font=fms)
    d.text((798, 748), f"Prospective ->Pythia (8 unseen cells): MAE const={pr8['mae_const_lopo']:.3f} | lin={pr8['mae_atlas_lin']:.3f} | mech={pr8['mae_mech']:.3f} (rho={pr8['spearman_rho_mech']:+.2f})", fill=(195, 212, 240), font=fms)
    d.text((798, 772), f"Why DRAFT-RELAY-ATLAS (0-param) had rho=-0.160: max|d_sym|={snr['draft_relay_atlas_0param_max_abs_dsym']:.3f} vs", fill=(251, 191, 36), font=fms)
    d.text((798, 794), f"  low-rank adapted max|d_sym|={snr['trained_3fam_atlas_max_abs_dsym']:.3f} ({snr['signal_range_amplification_x']:.1f}x causal SNR amplification!).", fill=(251, 191, 36), font=fms)
    d.text((798, 822), "Zero held-out leakage: M_mech uses ONLY neutral-corpus R^2 + v2 TRAIN B0 + depth.", fill=(195, 212, 240), font=fms)
    d.text((798, 852), "NOTE: Pythia PyTorch parity NOT verified locally on Termux. Ext repro: 0.", fill=(248, 113, 113), font=fms)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return file_sha256(out_png)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-grads", action="store_true")
    ap.add_argument("--resume-sig", default="")
    args = ap.parse_args()
    t0 = time.perf_counter()
    sig = compute_run_signature()
    accept_sigs = {sig} | ({args.resume_sig} if args.resume_sig else set())
    print(f"[CR33] Starting CAUSAL-RELAY-33 Into-Pythia-70M + 6-Fold LOPO 3-Family Atlas (sig={sig}, check_grads={args.check_grads})", flush=True)

    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    c33 = np.load(CR33_NPZ)
    c33_meta = json.loads(CR33_META.read_text(encoding="utf-8"))
    p_tok = ExactBPETokenizer(str(PYTHIA_DIR / "tokenizer.json"))

    tr_tasks = [json.loads(json.dumps(v2["train_tasks"][int(i)])) for i in c33["tr_keep_idxs"]]
    ho_tasks = [json.loads(json.dumps(v2["heldout_tasks"][int(i)])) for i in c33["ho_keep_idxs"]]
    oo_tasks = [json.loads(json.dumps(oot["tasks"][int(i)])) for i in c33["oot_keep_idxs"]]
    for lst in (tr_tasks, ho_tasks, oo_tasks):
        for t in lst:
            ti = p_tok.encode(" " + t["target"])
            ai = p_tok.encode(" " + t["alt_target"])
            assert len(ti) == 1 and len(ai) == 1
            t["target_id"] = int(ti[0])
            t["alt_id"] = int(ai[0])

    ho_ids = {t["id"] for t in ho_tasks}
    pm_v2_full = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    pm_v2 = {k: v for k, v in pm_v2_full.items() if k in ho_ids and v in ho_ids}
    assert len(pm_v2) == len(ho_tasks) == 62
    pm_oot = {a: b for a, b in oot["pairs"]} | {b: a for a, b in oot["pairs"]}
    v2_fams = [t["family"] for t in ho_tasks]
    oot_fams = [t["family"] for t in oo_tasks]
    v2_pids = [tuple(sorted((t["id"], pm_v2[t["id"]]))) for t in ho_tasks]
    oot_pids = [tuple(sorted((t["id"], pm_oot[t["id"]]))) for t in oo_tasks]

    mu_s, c_s = c33["mu_S_L18"].astype(np.float32), float(c33["c_S_L18"][0])
    mu_q, c_q = c33["mu_Q_L12"].astype(np.float32), float(c33["c_Q_L12"][0])
    feats: Dict[str, Dict[str, List[np.ndarray]]] = {"tr": {}, "ho": {}, "oot": {}}
    for sk in ("tr", "ho", "oot"):
        feats[sk]["S18"] = _prep_norm(c33[f"{sk}_S18_tail4"], mu_s, c_s)
        feats[sk]["Q12"] = _prep_norm(c33[f"{sk}_Q12_tail4"], mu_q, c_q)

    tr_rx = _unpack_pythia_rx(c33, "tr", (2, 4))
    ho_rx = _unpack_pythia_rx(c33, "ho", (2, 4))
    oo_rx = _unpack_pythia_rx(c33, "oot", (2, 4))
    dst_norms = {dL: float(np.median([np.linalg.norm(b[dL][t]) for b in tr_rx for t in range(1, b[dL].shape[0])])) for dL in (2, 4)}
    print(f"[CR33] Pythia-70M dst_norms={ {k: round(v, 4) for k, v in dst_norms.items()} }", flush=True)

    w_maps: Dict[str, np.ndarray] = {}
    w_scale_meta: Dict[str, Dict[str, float]] = {}
    for nm, s_tag, dL, _mcls, mkey in PYTHIA_SPECS:
        w_raw = c33[mkey].astype(np.float32)
        X_tr = np.concatenate(feats["tr"][s_tag], axis=0)
        raw_med = float(np.median(np.linalg.norm(X_tr @ w_raw, axis=1)))
        w_sc = (w_raw / np.float32(raw_med + 1e-12)).astype(np.float32)
        sc_med = float(np.median(np.linalg.norm(X_tr @ w_sc, axis=1)))
        w_maps[nm] = w_sc
        w_scale_meta[nm] = {"raw_med_xw_norm": round(raw_med, 4), "scaled_med_xw_norm": round(sc_med, 4)}
        print(f"  [scale] {nm} ({w_sc.shape}): med||XW|| {raw_med:.3f} -> {sc_med:.4f}", flush=True)

    p_eng = Pythia70MEngine(PYTHIA_DIR, max_sequence_length=512, release_mmap=True)
    p0_tr: Dict[int, List[np.ndarray]] = {}
    for dL in (2, 4):
        p0_tr[dL] = [
            np.exp(forward_pythia_prefix_batch_lps(p_eng, [splice_after_sink(tr_rx[i][dL], np.zeros((4, 512), dtype=np.float32))], dL)[0]).astype(np.float32)
            for i in range(len(tr_tasks))
        ]

    grad_checks: Dict[str, float] = {}
    for nm, s_tag, dL, _, _ in PYTHIA_SPECS:
        net_chk = PrefixLoRAStitcher(w_maps[nm], dst_norms[dL], seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        gc_p = verify_pythia_grads_at_layer(p_eng, dL, nm, net_chk, feats["tr"][s_tag][1], tr_rx[1][dL], tr_tasks[1]["target_id"], p0_tr[dL][1])
        grad_checks.update(gc_p)
        print(f"  [grad OK] {nm} ({net_chk.n_params()}p): {gc_p}", flush=True)

    if args.check_grads:
        print(f"[CR33] --check-grads PASSED ({len(grad_checks)}/{len(grad_checks)} checks < 0.01).", flush=True)
        return 0

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    res_v2: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_KEYS}
    res_oot: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_KEYS}

    for dL in (4, 2):
        ns_key = f"nosnd_P{dL}"
        net_z = PrefixLoRAStitcher(w_maps[f"Q12_ridge_P{dL}"], dst_norms[dL], seed=0)
        ev_ns_v2 = eval_pythia_at_layer(p_eng, dL, [np.zeros((4, 512), dtype=np.float32) for _ in ho_tasks], ho_tasks, pm_v2, ho_rx, net=net_z)
        ev_ns_oo = eval_pythia_at_layer(p_eng, dL, [np.zeros((4, 512), dtype=np.float32) for _ in oo_tasks], oo_tasks, pm_oot, oo_rx, net=net_z)
        ev_ns_v2["delta_w_fro"] = 0.0
        ev_ns_oo["delta_w_fro"] = 0.0
        for _ in SEEDS:
            res_v2[ns_key].append(ev_ns_v2)
            res_oot[ns_key].append(ev_ns_oo)

    n_tr = len(tr_tasks)
    tr_tids = [t["target_id"] for t in tr_tasks]
    for a_idx, (nm, s_tag, dL, _, _) in enumerate(PYTHIA_SPECS):
        t_arm = time.perf_counter()
        print(f"  [ARM {nm}] {s_tag} -> Pythia-70M L{dL} ({6 - dL}L left)", flush=True)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") in accept_sigs:
                    res_v2[nm].append(ck["v2"])
                    res_oot[nm].append(ck["oot"])
                    print(f"    s={sd}: [CACHED] v2 d={np.mean(ck['v2']['delta_sym']):+.3f} OOT d={np.mean(ck['oot']['delta_sym']):+.3f}", flush=True)
                    continue

            net = PrefixLoRAStitcher(w_maps[nm], dst_norms[dL], seed=derive_stream_seed(sd, 22100 + a_idx * 10))
            rng_tr = derive_stream_rng(sd, 22200 + a_idx * 10)
            total_steps = FIXED_EPOCHS * ((n_tr + BATCH_SIZE - 1) // BATCH_SIZE)
            step_i = 0
            for _ep in range(FIXED_EPOCHS):
                perm = rng_tr.permutation(n_tr)
                for b0 in range(0, n_tr, BATCH_SIZE):
                    idxs = perm[b0 : b0 + BATCH_SIZE]
                    lr = cosine_lr(step_i, total_steps, LORA_LR_START, LORA_LR_END)
                    step_i += 1
                    caches, h_list, k_lens, btids, bp0 = [], [], [], [], []
                    for idx in idxs:
                        p_s, c_s_l = net.forward_slots(feats["tr"][s_tag][int(idx)])
                        caches.append(c_s_l)
                        h_list.append(splice_after_sink(tr_rx[int(idx)][dL], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        btids.append(tr_tids[int(idx)])
                        bp0.append(p0_tr[dL][int(idx)])
                    _, _, dh_ps = partial_fwd_bwd_pythia_prefix_batch_kl(p_eng, h_list, k_lens, dL, btids, bp0, KL_BETA)
                    acc_g = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for c_s_l, d_p in zip(caches, dh_ps):
                        gs = net.backward_slots(d_p, c_s_l)
                        for k in net.names:
                            acc_g[k] += gs[k]
                    inv_b = np.float32(1.0 / len(idxs))
                    net.step_adamw({k: v * inv_b for k, v in acc_g.items()}, lr=lr, wd=LORA_WD)

            p_ho = [net.forward_slots(x)[0] for x in feats["ho"][s_tag]]
            p_oo = [net.forward_slots(x)[0] for x in feats["oot"][s_tag]]
            ev_v2 = eval_pythia_at_layer(p_eng, dL, p_ho, ho_tasks, pm_v2, ho_rx, net=net)
            ev_oo = eval_pythia_at_layer(p_eng, dL, p_oo, oo_tasks, pm_oot, oo_rx, net=net)
            ev_v2["delta_w_fro"] = round(net.delta_w_fro(), 5)
            ev_oo["delta_w_fro"] = ev_v2["delta_w_fro"]

            tmp_ck = ck_path.with_suffix(".json.tmp")
            write_strict_json(tmp_ck, {"run_signature": sig, "arm": nm, "seed": sd, "v2": ev_v2, "oot": ev_oo})
            tmp_ck.replace(ck_path)
            res_v2[nm].append(ev_v2)
            res_oot[nm].append(ev_oo)
            print(
                f"    s={sd}: v2 T1/T5={ev_v2['top1_pct']:.1f}/{ev_v2['top5_pct']:.1f}% bin={ev_v2['binary_pair_acc_pct']:.1f}% "
                f"logP={ev_v2['mean_target_logp']:+.3f} d_sym={np.mean(ev_v2['delta_sym']):+.3f} | "
                f"OOT bin={ev_oo['binary_pair_acc_pct']:.1f}% d_sym={np.mean(ev_oo['delta_sym']):+.3f}",
                flush=True,
            )
        print(f"  [ARM {nm} done in {time.perf_counter() - t_arm:.1f}s]", flush=True)

    def summarize_arm(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        keys = ("top1_pct", "top5_pct", "mean_target_logp", "binary_pair_acc_pct", "answer_switch_rate_pct", "learned_alpha", "learned_scale", "delta_w_fro")
        out = {k: student_t_ci95([r[k] for r in runs]) for k in keys}
        out["delta_sym_mean"] = student_t_ci95([float(np.mean(r["delta_sym"])) for r in runs])
        return out

    v2_sum = {nm: summarize_arm(res_v2[nm]) for nm in ALL_KEYS}
    oot_sum = {nm: summarize_arm(res_oot[nm]) for nm in ALL_KEYS}

    def pair_effect_stat(per_seed_vals: List[List[float]], pids: List[Any], fams: List[str], fam_order: Tuple[str, ...], idx: int) -> Dict[str, Any]:
        p_by_s, upids, pfams = [], [], []
        for sv in per_seed_vals:
            pv, upids, pfams = _pair_avg(sv, pids, fams)
            p_by_s.append(pv)
        seed_means = [float(np.mean(pv)) for pv in p_by_s]
        pair_bar = np.mean(np.asarray(p_by_s, dtype=np.float64), axis=0).tolist()
        pf = {fm: round(float(np.mean([v for v, f in zip(pair_bar, pfams) if f == fm])), 6) for fm in fam_order}
        pl = pair_level_summary(
            [v for v in pair_bar for _ in (0, 1)],
            [p for p in upids for _ in (0, 1)],
            fams=[f for f in pfams for _ in (0, 1)],
            alternative="greater",
            effect_index=idx,
        )
        return {
            "seed_means": [round(v, 6) for v in seed_means],
            "positive_seeds": int(sum(1 for v in seed_means if v > 0.0)),
            "seed_t_ci95": student_t_ci95(seed_means),
            "item_bootstrap_ci95": stratified_bootstrap_ci95_fams(pair_bar, pfams, effect_index=idx, seed_root=20261230),
            "pair_level": pl,
            "two_sided_sign_flip": sign_flip_pvalue(pair_bar, idx),
            "raw_sign_flip_p": float(pl["p_value"]),
            "per_family_means": pf,
        }

    aggs: Dict[str, Any] = {}
    v2_effects = {
        "H1_v2_Q12_ridge_P4_dsym": [[v for v in r["delta_sym"]] for r in res_v2["Q12_ridge_P4"]],
        "H2_v2_S18_ridge_P4_dsym": [[v for v in r["delta_sym"]] for r in res_v2["S18_ridge_P4"]],
        "H3_v2_Q12r_P4_minus_nosnd_logp": [
            [a - b for a, b in zip(ra["gold_target_logp"], rb["gold_target_logp"])]
            for ra, rb in zip(res_v2["Q12_ridge_P4"], res_v2["nosnd_P4"])
        ],
        "EXP_v2_Q12_P4_ridge_minus_orth_logp": [
            [a - b for a, b in zip(ra["gold_target_logp"], rb["gold_target_logp"])]
            for ra, rb in zip(res_v2["Q12_ridge_P4"], res_v2["Q12_orth_P4"])
        ],
        "EXP_v2_S18_P4_ridge_minus_orth_logp": [
            [a - b for a, b in zip(ra["gold_target_logp"], rb["gold_target_logp"])]
            for ra, rb in zip(res_v2["S18_ridge_P4"], res_v2["S18_orth_P4"])
        ],
        "EXP_v2_Q12r_P4_minus_P2_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_v2["Q12_ridge_P4"], res_v2["Q12_ridge_P2"])
        ],
        "EXP_v2_S18r_P4_minus_P2_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_v2["S18_ridge_P4"], res_v2["S18_ridge_P2"])
        ],
    }
    for ak in ALL_KEYS:
        v2_effects[f"EXP_v2_{ak}_dsym"] = [[v for v in r["delta_sym"]] for r in res_v2[ak]]
    for i, (k, v) in enumerate(v2_effects.items()):
        aggs[k] = pair_effect_stat(v, v2_pids, v2_fams, tuple(FAMILIES), i + 1)

    for i, ak in enumerate(ALL_KEYS):
        aggs[f"EXP_oot_{ak}_dsym"] = pair_effect_stat([[v for v in r["delta_sym"]] for r in res_oot[ak]], oot_pids, oot_fams, tuple(OOT_FAMILIES), 200 + i)

    # Part B: Build 30-cell 3-family atlas & run 6-fold LOPO evaluation
    atlas_cells = _build_3family_30cell_atlas(c33_meta["b0_train_only_margins"], c33_meta["maps"], v2_sum)
    lopo_res = _run_lopo_evaluation(atlas_cells)
    lopo_ov = lopo_res["overall_6fold_lopo"]

    raw_ps = [
        aggs["H1_v2_Q12_ridge_P4_dsym"]["raw_sign_flip_p"],
        aggs["H2_v2_S18_ridge_P4_dsym"]["raw_sign_flip_p"],
        aggs["H3_v2_Q12r_P4_minus_nosnd_logp"]["raw_sign_flip_p"],
        lopo_ov["sign_flip_p_vs_atlas_lin"],
    ]
    holm_ps = holm_adjust(raw_ps)

    hyps: Dict[str, Any] = {}
    for (hid, ek, thr, desc), hp in zip(
        [
            ("H1", "H1_v2_Q12_ridge_P4_dsym", THRESHOLDS["H1"], "v2 d_sym(Q12_ridge_P4) > +0.20 nats (prospective Qwen2 -> GPT-NeoX stitching, 31 pairs)"),
            ("H2", "H2_v2_S18_ridge_P4_dsym", THRESHOLDS["H2"], "v2 d_sym(S18_ridge_P4) > +0.15 nats (prospective Llama -> GPT-NeoX stitching, 31 pairs)"),
            ("H3", "H3_v2_Q12r_P4_minus_nosnd_logp", THRESHOLDS["H3"], "v2 logP(Q12_ridge_P4 - nosnd_P4) > +0.50 nats (causal sender necessity into GPT-NeoX)"),
        ],
        holm_ps[:3],
    ):
        ag = aggs[ek]
        ag["holm_adjusted_p"] = round(float(hp), 6)
        dec = evaluate_decision_rule(
            seed_means=ag["seed_means"],
            seed_ci=ag["seed_t_ci95"],
            boot_ci=ag["pair_level"]["pair_bootstrap_ci95"],
            threshold=thr,
            holm_p=hp,
        )
        hyps[hid] = {"description": desc, "aggregate_key": ek, "holm_p": round(float(hp), 6), **dec}

    # H4 decision rule on 6-fold LOPO (30 cells, 6 folds; >=5/6 folds & boot95_low > 0 & Holm p < 0.05 & gain > 0.05)
    h4_hp = float(holm_ps[3])
    lopo_ov["holm_p_vs_atlas_lin"] = round(h4_hp, 6)
    h4_gain = float(lopo_ov["mae_gain_mech_vs_atlas_lin"])
    h4_failed: List[str] = []
    if not (h4_gain > THRESHOLDS["H4"]):
        h4_failed.append("threshold_met")
    if not (h4_hp < 0.05):
        h4_failed.append("holm_p_lt_0_05")
    if not (float(lopo_ov["boot95_gain_vs_atlas_lin"]["low"]) > 0.0):
        h4_failed.append("bootstrap_ci_above_zero")
    if not (int(lopo_ov["positive_folds_vs_atlas_lin"]) >= 5):
        h4_failed.append("min_5_of_6_positive_folds")
    hyps["H4"] = {
        "description": "6-fold LOPO MAE(M_atlas_lin) - MAE(M_mech) > +0.05 nats across 30 3-family cells (>=5/6 folds, Holm p < 0.05)",
        "mean_effect": round(h4_gain, 6),
        "threshold": THRESHOLDS["H4"],
        "holm_p": round(h4_hp, 6),
        "boot_low": lopo_ov["boot95_gain_vs_atlas_lin"]["low"],
        "positive_folds": lopo_ov["positive_folds_vs_atlas_lin"],
        "total_folds": 6,
        "positive_cells": lopo_ov["positive_cells_vs_atlas_lin"],
        "total_cells": 30,
        "supported": len(h4_failed) == 0,
        "failed_criteria": h4_failed,
    }

    report: Dict[str, Any] = {
        "schema": "causal-relay-33-into-pythia-and-3fam-lopo-atlas-report/v1",
        "study_id": "CAUSAL-RELAY-33",
        "claim_id": "C56",
        "direction": "{Qwen2.5-0.5B L12, SmolLM2-135M L18} -> Pythia-70M (GPT-NeoX) L{2,4} + 6-Fold LOPO 3-Family Mechanistic Relay Atlas (30 cells)",
        "run_signature": sig,
        "resumed_from_signature": args.resume_sig or None,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "measured (internal)",
        "pytorch_reference_parity_verified": False,
        "parity_disclosure": "PyTorch/Transformers/Safetensors absent on Android Termux; pinned manifest at bench/dev/pythia70m_checkpoint_manifest.json and clean-room host verifier at repro/run_pythia70m_parity_cleanroom.sh.",
        "external_independent_reproductions": 0,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "arch": platform.machine(),
        },
        "design": {
            "receiver_repo": "EleutherAI/pythia-70m",
            "receiver_revision": PYTHIA_REV,
            "v2_split_sha256": EXPECTED_SPLIT_SHA,
            "oot_split_sha256": EXPECTED_OOT_SHA,
            "single_token_counts": c33_meta["single_token_counts"],
            "dst_norms_pythia": {str(k): round(v, 4) for k, v in dst_norms.items()},
            "b0_train_only_margins": c33_meta["b0_train_only_margins"],
            "neutral_maps_into_pythia": {
                k: {
                    "orth_val_r2_centered": v["orth_val_r2_centered"],
                    "ridge_val_r2_centered": v["ridge_val_r2_centered"],
                    "ridge_best_mult": v["ridge_best_mult"],
                }
                for k, v in c33_meta["maps"].items()
            },
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "kl_beta": KL_BETA,
            "wd": LORA_WD,
            "lr_start": LORA_LR_START,
            "lr_end": LORA_LR_END,
            "lopo_ridge_lambda": LOPO_RIDGE_LAMBDA,
            "thresholds_nats": THRESHOLDS,
            "w_train_scaling": w_scale_meta,
            "grad_checks": grad_checks,
        },
        "pythia_b0_heldout_ref": c33_meta["pythia_b0_heldout_ref"],
        "v2_summary_5seed": v2_sum,
        "oot_summary_5seed": oot_sum,
        "aggregates": aggs,
        "mechanistic_atlas_lopo": lopo_res,
        "hypotheses": hyps,
    }

    fig_path = ASSETS_DIR / "causal_relay_33_into_pythia_and_lopo_atlas.png"
    fig_sha = render_chart_33(report, fig_path)
    report["figure_path"] = "assets/causal_relay_33_into_pythia_and_lopo_atlas.png"
    report["figure_sha256"] = fig_sha

    rep_path = BENCH_DIR / "causal_relay_33_report.json"
    write_strict_json(rep_path, report)
    print(f"[CR33] Report written -> {rep_path} ({file_sha256(rep_path)[:16]}...)", flush=True)
    for hid in ("H1", "H2", "H3"):
        h = hyps[hid]
        print(f"  {hid}: mean={aggs[h['aggregate_key']]['seed_t_ci95']['mean']:+.4f} holm_p={h['holm_p']:.5f} supported={h['supported']} failed={h['failed_criteria']}", flush=True)
    print(f"  H4: LOPO MAE(lin-mech)={hyps['H4']['mean_effect']:+.4f} rho_mech={lopo_ov['spearman_rho_mech']:+.4f} holm_p={hyps['H4']['holm_p']:.5f} supported={hyps['H4']['supported']} failed={hyps['H4']['failed_criteria']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
