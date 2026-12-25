#!/usr/bin/env python3
"""CAUSAL-RELAY-05: Low-rank KL-anchored cross-family stitching at SmolLM2 L24.

Follows CAUSAL-RELAY-04 (`C27`), where:
  - Zero-shot leak-free `W_lex` (`S L24 -> D L28..L30`) reached 62.5%-71.9% binary acc
    (and 6.25% Top-1 / 10.94% Top-5 at `L24->L28, alpha=0.75`) with 0 gradient steps;
  - The unregularized 893,505-param `ResidualStitcher` (16 ep, 64 rows) overfit at `S_L28`
    (all H1-H4 failed, `logP -10.863`, erasing zero-shot Top-1);
  - Exploratory `S_L24` (6 real SmolLM2 refinement layers) reached `+0.9665 nats` (5/5),
    positive `update_overwrite +0.583`, and `61.67%` OOT passive-voice binary acc, yet still
    collapsed to `logP -9.823` and `0.0%` Top-1, and lacked an `L24_no_sender` causal control.

This strictly pre-registered study tests whether replacing the 893,505-param stitcher at `L24`
with a **zero-initialized rank-8 LoRA residual (`11,778` params, 75.9x smaller)** anchored to
frozen zero-shot `W_lex` via **full-vocab KL regularization (`beta=0.50`) + AdamW decay**
prevents vocabulary collapse while preserving/improving causal contrast and OOT passive transfer.

Leak-free `W_lex_v5`: strict SVD Orthogonal Procrustes excluding ALL `v2` held-out words AND
ALL `oot` target/alt_target words (`3,955` clean shared BPE words; fixes `jack`/`nick` overlap
discovered before running `CAUSAL-RELAY-05`).

Pre-registered confirmatory hypotheses (evaluated strictly at FIXED endpoint `ep=8`, 5 seeds
`8101..8105`, Holm-adjusted sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 seeds > 0):
  - H1: `Delta_sym(L24_lora8_kl) > 0.50 nats`
  - H2: `logP(L24_lora8_kl) - logP(L24_lora8_kl_nosnd) > 0.50 nats`
  - H3: `Delta_sym_OOT(L24_lora8_kl) > 0.25 nats`
  - H4: `logP(L24_lora8_kl) - logP(L24_full_ref) > 0.50 nats`

Depth curve (`L22, L24, L26, L28, L30`), KL ablation (`L24_lora8_kl` vs `L24_lora8_ce`),
2-param scalar calibration (`L24_cal2`), zero-shot references, and epoch trajectories
(`ep in {0, 2, 4, 8}`) are explicitly labeled exploratory diagnostics.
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
    orth_procrustes,
    stratified_bootstrap_ci95_fams,
)
from run_causal_relay03 import BRIDGE_CACHE_DIR, unit_rows  # noqa: E402
from run_causal_relay04_stitching import (  # noqa: E402
    EXPECTED_OOT_SHA,
    OOT_CACHE_NPZ,
    OOT_FAMILIES,
    OOT_META_JSON,
    ORACLE_CACHE_NPZ,
    ResidualStitcher,
    rmsnorm_bwd,
)
from run_causal_relay_audit import forward_hooked, log_softmax_f64, readout_logits  # noqa: E402
from train_cross_family_safetensors_bridge import l2_norm  # noqa: E402
from train_smollm2_30layer_latent_cot import rotate_half  # noqa: E402

SEEDS = [8101, 8102, 8103, 8104, 8105]
FIXED_EPOCHS = 8
EVAL_EPOCHS = (0, 2, 4, 8)
BATCH_SIZE = 8
LORA_RANK = 8
LORA_SCALE = 1.0
LORA_LR_START = 0.006
LORA_LR_END = 0.001
LORA_WD = 0.05
KL_BETA = 0.50
FULL_REF_LR_START = 0.015
FULL_REF_DECAY = 0.88
FULL_REF_WD = 0.01
LOG_S_CLAMP = 0.8
GATE_CLAMP = 6.0
THRESHOLDS = {"H1": 0.50, "H2": 0.50, "H3": 0.25, "H4": 0.50}
CKPT_DIR = TMP_ROOT / "causal_relay_05_ckpt"
DEPTH_LAYERS = (22, 24, 26, 28, 30)

# Primary arm first so partial runs capture confirmatory core earliest.
ARM_SPECS: List[Tuple[str, int, str, float, bool]] = [
    # (arm_name, dst_layer, kind, kl_beta, zero_sender)
    ("L24_lora8_kl", 24, "lora8", KL_BETA, False),
    ("L24_lora8_kl_nosnd", 24, "lora8", KL_BETA, True),
    ("L24_lora8_ce", 24, "lora8", 0.0, False),
    ("L24_cal2", 24, "cal2", 0.0, False),
    ("L24_full_ref", 24, "full", 0.0, False),
    ("L22_lora8_kl", 22, "lora8", KL_BETA, False),
    ("L26_lora8_kl", 26, "lora8", KL_BETA, False),
    ("L28_lora8_kl", 28, "lora8", KL_BETA, False),
    ("L30_lora8_kl", 30, "lora8", KL_BETA, False),
]


def build_leak_free_w_lex_v5(v2: Mapping[str, Any], oot: Mapping[str, Any]) -> Tuple[np.ndarray, int, List[str]]:
    """Strict SVD Orthogonal Procrustes excluding ALL v2 held-out AND ALL OOT target/alt words."""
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
    Q = l2_norm(q_all[[m[1] for m in clean_rows]])
    S = l2_norm(s_all[[m[3] for m in clean_rows]])
    W_lex = orth_procrustes(Q, S)
    return W_lex, len(clean_rows), newly_removed


def partial_fwd_bwd_last_kl(
    engine: SmolLM2Full30LayerEngine,
    h_init: np.ndarray,
    start_layer: int,
    target_id: int,
    soft_prior: Optional[np.ndarray] = None,
    kl_beta: float = 0.0,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact forward + analytical backward for L = (1-beta)*CE(y,p) + beta*KL(p_zs || p).

    Fixes a silent `d_k_rep` transpose bug found during CAUSAL-RELAY-05 pre-registration:
    CAUSAL-RELAY-04's `partial_fwd_bwd_last` applied `(0,2,1)` then `(1,0,2)` to `d_kt`
    (`(H,T,D) -> (D,H,T)`), which silently reshaped to `(T,kv,g,D)` because `T*H*D == D*H*T`.
    The exact adjoint of `kt = transpose(k_rep, (1,2,0))` with `d_kt = d_scores^T @ qt` is
    simply `d_k_rep = np.transpose(d_kt, (1, 0, 2))` (matches float64 FD to ~1e-11).
    """
    use_kl = (kl_beta > 0.0) and (soft_prior is not None)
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

    h_last = h[-1:]
    hn = engine._rmsnorm(h_last, engine.final_norm, engine.eps)[0]
    logits = engine.embed_tokens @ hn
    lp = log_softmax_f64(logits)
    p = np.exp(lp).astype(np.float32)

    ce = float(-lp[target_id])
    if use_kl:
        assert soft_prior is not None
        p0 = soft_prior.astype(np.float64)
        pos = p0 > 1e-30
        kl = float(np.sum(p0[pos] * (np.log(p0[pos]) - lp[pos])))
        loss = (1.0 - kl_beta) * ce + kl_beta * kl
        d_logits = p - np.float32(kl_beta) * soft_prior
        d_logits[target_id] -= np.float32(1.0 - kl_beta)
    else:
        loss = ce
        d_logits = p.copy()
        d_logits[target_id] -= np.float32(1.0)
    dh_norm = d_logits @ engine.embed_tokens
    dh_last = rmsnorm_bwd(h_last, engine.final_norm, dh_norm[None, :], engine.eps)[0]
    dh = np.zeros_like(h)
    dh[-1] = dh_last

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

    return loss, lp, dh[-1]


class LoRAStitcher:
    """Zero-init low-rank residual around frozen W_lex (`cal2` freezes A,B=0 -> 2 params)."""

    def __init__(
        self,
        W_lex: np.ndarray,
        norm_dst: float,
        seed: int,
        rank: int = LORA_RANK,
        scale: float = LORA_SCALE,
        cal_only: bool = False,
        init_gate: float = 0.0,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.W_lex = W_lex.astype(np.float32)
        self.d_in, self.d_out = self.W_lex.shape
        self.norm_dst = np.float32(norm_dst)
        self.rank = rank
        self.alpha_r = np.float32(scale / float(rank))
        self.cal_only = cal_only
        self.g = np.array([init_gate], dtype=np.float32)
        self.log_s = np.array([0.0], dtype=np.float32)
        if cal_only:
            self.names: Tuple[str, ...] = ("g", "log_s")
        else:
            self.A = (rng.standard_normal((self.d_in, rank)) / math.sqrt(self.d_in)).astype(np.float32)
            self.B = np.zeros((rank, self.d_out), dtype=np.float32)
            self.names = ("A", "B", "g", "log_s")
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.names}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.names}
        self.t = 0

    def n_params(self) -> int:
        return int(sum(getattr(self, k).size for k in self.names))

    def delta_w_fro(self) -> float:
        if self.cal_only:
            return 0.0
        dw = self.alpha_r * (self.A @ self.B)
        return float(np.linalg.norm(dw))

    def forward(self, x: np.ndarray, h_dst_orig: np.ndarray) -> Tuple[np.ndarray, dict]:
        if self.cal_only:
            raw = x @ self.W_lex
            z_lo = None
        else:
            z_lo = x @ self.A
            raw = (x @ self.W_lex) + self.alpha_r * (z_lo @ self.B)
        rn = np.sqrt(np.sum(raw * raw) + np.float32(1e-8))
        u = raw / rn
        ls_raw = float(self.log_s[0])
        ls_clip = max(-LOG_S_CLAMP, min(LOG_S_CLAMP, ls_raw))
        s32 = np.float32(math.exp(ls_clip))
        inj = u * (self.norm_dst * s32)

        g_raw = float(self.g[0])
        g_clip = max(-GATE_CLAMP, min(GATE_CLAMP, g_raw))
        a32 = np.float32(1.0 / (1.0 + math.exp(-g_clip)))
        out = (np.float32(1.0) - a32) * h_dst_orig + a32 * inj
        cache = {
            "x": x, "h0": h_dst_orig, "z_lo": z_lo, "raw": raw, "rn": rn, "u": u,
            "s32": s32, "inj": inj, "a32": a32,
            "ls_in_bounds": (-LOG_S_CLAMP < ls_raw < LOG_S_CLAMP),
            "g_in_bounds": (-GATE_CLAMP < g_raw < GATE_CLAMP),
        }
        return out, cache

    def backward(self, d_out: np.ndarray, cache: dict) -> Dict[str, np.ndarray]:
        a32 = cache["a32"]
        inj = cache["inj"]
        h0 = cache["h0"]
        d_alpha = np.sum(d_out * (inj - h0))
        dg = d_alpha * a32 * (np.float32(1.0) - a32) if cache["g_in_bounds"] else np.float32(0.0)
        d_log_s = np.sum(d_out * a32 * inj) if cache["ls_in_bounds"] else np.float32(0.0)
        grads: Dict[str, np.ndarray] = {
            "g": np.array([dg], dtype=np.float32),
            "log_s": np.array([d_log_s], dtype=np.float32),
        }
        if self.cal_only:
            return grads
        d_inj = d_out * a32 * (self.norm_dst * cache["s32"])
        u = cache["u"]
        rn = cache["rn"]
        d_raw = (d_inj - u * np.sum(d_inj * u)) / rn
        d_lo = self.alpha_r * d_raw
        grads["B"] = np.outer(cache["z_lo"], d_lo)
        d_z_lo = d_lo @ self.B.T
        grads["A"] = np.outer(cache["x"], d_z_lo)
        return grads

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


def verify_all_gradients(
    engine: SmolLM2Full30LayerEngine,
    W_lex: np.ndarray,
    x_sample: np.ndarray,
    bnd_dict: Mapping[int, np.ndarray],
    tid: int,
    dst_med_norm: Mapping[int, float],
) -> Dict[str, float]:
    errs: Dict[str, float] = {}
    # 1. Verify KL-regularized partial backprop at L30, L28, L24, L22 (strict < 0.01 tol!)
    for st_l in (30, 28, 24, 22):
        h_s = bnd_dict[st_l]
        _, lp0, _ = partial_fwd_bwd_last_kl(engine, h_s, st_l, tid)
        p0 = np.exp(lp0).astype(np.float32)
        # Perturb h_s slightly so p != p0 (non-trivial KL gradient!)
        rng = np.random.default_rng(5000 + st_l)
        u = rng.standard_normal(engine.hidden_size).astype(np.float32)
        u /= np.linalg.norm(u)
        h_p0 = h_s.copy()
        h_p0[-1] += np.float32(4.0) * u
        _, _, g_ana = partial_fwd_bwd_last_kl(engine, h_p0, st_l, tid, soft_prior=p0, kl_beta=KL_BETA)
        eps_fd = np.float32(0.5 if st_l >= 28 else 0.25)
        hp = h_p0.copy(); hp[-1] += eps_fd * u
        hm = h_p0.copy(); hm[-1] -= eps_fd * u
        lp_p, _, _ = partial_fwd_bwd_last_kl(engine, hp, st_l, tid, soft_prior=p0, kl_beta=KL_BETA)
        lp_m, _, _ = partial_fwd_bwd_last_kl(engine, hm, st_l, tid, soft_prior=p0, kl_beta=KL_BETA)
        fd = (lp_p - lp_m) / (2.0 * float(eps_fd))
        an = float(np.dot(g_ana, u))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        errs[f"kl_L{st_l}_rel_err"] = round(rel, 6)
        if rel > 0.01:
            raise AssertionError(f"KL grad check failed at L{st_l}: ana={an:.6f} fd={fd:.6f} rel={rel:.6f}")

    # 2. Verify end-to-end LoRAStitcher grads (A, B, g, log_s) at L24 with KL beta=0.50
    h24 = bnd_dict[24]
    _, lp0, _ = partial_fwd_bwd_last_kl(engine, h24, 24, tid)
    p0 = np.exp(lp0).astype(np.float32)
    net = LoRAStitcher(W_lex, norm_dst=dst_med_norm[24], seed=999, rank=LORA_RANK, scale=LORA_SCALE)
    rng = np.random.default_rng(7777)
    net.B = (rng.standard_normal(net.B.shape) * 0.05).astype(np.float32)
    hc = h24.copy()
    hc[-1], cache = net.forward(x_sample, h24[-1])
    _, _, dh = partial_fwd_bwd_last_kl(engine, hc, 24, tid, soft_prior=p0, kl_beta=KL_BETA)
    grads = net.backward(dh, cache)

    for pname, eps_p in (("g", 2e-2), ("log_s", 1e-2), ("B", 1e-1), ("A", 1e-1)):
        arr = getattr(net, pname)
        dir_v = rng.standard_normal(arr.shape).astype(np.float32)
        dir_v /= (np.linalg.norm(dir_v) + 1e-12)
        orig = arr.copy()
        arr[:] = orig + np.float32(eps_p) * dir_v
        hp = h24.copy(); hp[-1], _ = net.forward(x_sample, h24[-1])
        lp_p, _, _ = partial_fwd_bwd_last_kl(engine, hp, 24, tid, soft_prior=p0, kl_beta=KL_BETA)
        arr[:] = orig - np.float32(eps_p) * dir_v
        hm = h24.copy(); hm[-1], _ = net.forward(x_sample, h24[-1])
        lp_m, _, _ = partial_fwd_bwd_last_kl(engine, hm, 24, tid, soft_prior=p0, kl_beta=KL_BETA)
        arr[:] = orig
        fd = (lp_p - lp_m) / (2.0 * eps_p)
        an = float(np.sum(grads[pname] * dir_v))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        errs[f"lora_{pname}_rel_err"] = round(rel, 6)
        if rel > 0.01:
            raise AssertionError(f"LoRA grad check failed for {pname}: ana={an:.6f} fd={fd:.6f} rel={rel:.6f}")
    return errs


def eval_any_stitcher(
    engine: SmolLM2Full30LayerEngine,
    stitcher: Any,
    items: Sequence[dict],
    partner_map: Mapping[str, str],
    X_unit: np.ndarray,
    bounds_list: Sequence[Dict[int, np.ndarray]],
    dst_layer: int,
    zero_sender: bool = False,
) -> Dict[str, Any]:
    id_to_item = {it["id"]: it for it in items}
    x_map = {it["id"]: (np.zeros_like(X_unit[i]) if zero_sender else X_unit[i]) for i, it in enumerate(items)}
    lp_g, lp_d = {}, {}
    for i, it in enumerate(items):
        iid, pid = it["id"], partner_map[it["id"]]
        hg = bounds_list[i][dst_layer].copy()
        hd = bounds_list[i][dst_layer].copy()
        hg[-1], _ = stitcher.forward(x_map[iid], hg[-1])
        hd[-1], _ = stitcher.forward(x_map[pid], hd[-1])
        lg_g = readout_logits(engine, hg[-1]) if dst_layer == 30 else forward_hooked(engine, hg, start_layer=dst_layer, end_layer=30)[0]
        lg_d = readout_logits(engine, hd[-1]) if dst_layer == 30 else forward_hooked(engine, hd, start_layer=dst_layer, end_layer=30)[0]
        lp_g[iid] = log_softmax_f64(lg_g)
        lp_d[iid] = log_softmax_f64(lg_d)
    d_sym, g_logp = [], []
    pair_ok = sw = 0
    for it in items:
        iid, pid = it["id"], partner_map[it["id"]]
        yi, yp = it["target_id"], id_to_item[pid]["target_id"]
        d_sym.append(symmetric_swap_contrast(lp_g[iid][yi], lp_d[iid][yi], lp_g[pid][yp], lp_d[pid][yp]))
        g_logp.append(float(lp_g[iid][yi]))
        pair_ok += int(lp_g[iid][yi] > lp_g[iid][yp])
        sw += int(int(np.argmax(lp_g[iid])) != int(np.argmax(lp_d[iid])))
    st = eval_logits_stats([lp_g[it["id"]] for it in items], [it["target_id"] for it in items])
    out: Dict[str, Any] = {
        **st,
        "binary_pair_acc_pct": round(pair_ok * 100.0 / len(items), 4),
        "answer_switch_rate_pct": round(sw * 100.0 / len(items), 4),
        "delta_sym": d_sym,
        "gold_target_logp": g_logp,
        "learned_alpha": round(float(1.0 / (1.0 + math.exp(-float(np.clip(stitcher.g[0], -10.0, 10.0))))), 4),
    }
    if isinstance(stitcher, LoRAStitcher):
        out["learned_scale"] = round(float(math.exp(float(np.clip(stitcher.log_s[0], -LOG_S_CLAMP, LOG_S_CLAMP)))), 4)
        out["delta_w_fro"] = round(stitcher.delta_w_fro(), 5)
    else:
        out["learned_scale"] = 1.0
        out["delta_w_fro"] = None
    return out


def eval_zero_shot_ref(
    engine: SmolLM2Full30LayerEngine,
    W_lex: np.ndarray,
    items: Sequence[dict],
    partner_map: Mapping[str, str],
    X_unit: np.ndarray,
    bounds_list: Sequence[Dict[int, np.ndarray]],
    dst_layer: int,
    norm_dst: float,
    alpha: float = 0.50,
) -> Dict[str, Any]:
    init_g = math.log(alpha / (1.0 - alpha))
    zs = LoRAStitcher(W_lex, norm_dst=norm_dst, seed=0, cal_only=True, init_gate=init_g)
    return eval_any_stitcher(engine, zs, items, partner_map, X_unit, bounds_list, dst_layer, zero_sender=False)


def cosine_lr(ep: int, total_ep: int, lr_start: float, lr_end: float) -> float:
    if total_ep <= 1:
        return lr_start
    u = float(ep) / float(total_ep - 1)
    return lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * u))


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "eval_epochs": list(EVAL_EPOCHS),
        "lora_rank": LORA_RANK,
        "lora_lr": [LORA_LR_START, LORA_LR_END],
        "lora_wd": LORA_WD,
        "kl_beta": KL_BETA,
        "thresholds": THRESHOLDS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def compact_curve_pt(ev_ho: dict, ev_oot: dict, ep: int, train_loss: Optional[float]) -> dict:
    return {
        "ep": ep,
        "train_loss": None if train_loss is None else round(train_loss, 5),
        "ho_top1_pct": ev_ho["top1_pct"],
        "ho_top5_pct": ev_ho["top5_pct"],
        "ho_pair_acc_pct": ev_ho["binary_pair_acc_pct"],
        "ho_logp": ev_ho["mean_target_logp"],
        "ho_delta_sym": round(float(np.mean(ev_ho["delta_sym"])), 5),
        "oot_pair_acc_pct": ev_oot["binary_pair_acc_pct"],
        "oot_delta_sym": round(float(np.mean(ev_oot["delta_sym"])), 5),
        "alpha": ev_ho["learned_alpha"],
        "scale": ev_ho["learned_scale"],
        "delta_w_fro": ev_ho["delta_w_fro"],
    }


def render_chart_05(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-05 -- LOW-RANK KL-ANCHORED STITCHING AT SMOLLM2 L24 (QWEN2.5-0.5B -> SMOLLM2-135M)", fill=(238, 244, 255), font=fb(19))
    d.text((28, 42), "64 held-out pairs + 24 OOT passive/paraphrase pairs | 5 seeds 8101..8105 | Fixed endpoint ep=8 | Leak-free W_lex (3955w) | Internal; external repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: Confirmatory H1-H4 + key exploratory contrasts
    d.rounded_rectangle([24, 70, 770, 462], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses at Fixed ep=8 (nats): Seed-t CI & Boot CI", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 d_sym(L24_lora8_kl) >0.50", "H1_L24_kl_dsym", 0.50, rep["hypotheses"]["H1"]["supported"]),
        ("H2 L24_kl - nosnd      >0.50", "H2_L24_kl_minus_nosnd", 0.50, rep["hypotheses"]["H2"]["supported"]),
        ("H3 OOT passive d_sym   >0.25", "H3_L24_kl_oot_dsym", 0.25, rep["hypotheses"]["H3"]["supported"]),
        ("H4 L24_kl - full_ref   >0.50", "H4_L24_kl_minus_full", 0.50, rep["hypotheses"]["H4"]["supported"]),
        ("Exp L24_kl - L24_ce (logP)", "EXP_KL_minus_CE_logp", None, None),
        ("Exp L24_kl - L24_zs (logP)", "EXP_L24_kl_minus_zs_logp", None, None),
        ("Exp L24_cal2 (2p) d_sym", "EXP_cal2_dsym", None, None),
    ]
    vals = [0.0, 0.6]
    for _, k, thr, _ in rows:
        sc, bc = aggs[k]["seed_t_ci95"], aggs[k]["item_bootstrap_ci95"]
        vals.extend([sc["low"], sc["high"], bc["low"], bc["high"]])
        if thr is not None:
            vals.append(thr)
    vmin, vmax = min(-0.4, min(vals) * 1.12), max(0.8, max(vals) * 1.14)
    x0, x1 = 268, 738
    mx = lambda v: x0 + int((v - vmin) / max(1e-9, vmax - vmin) * (x1 - x0))  # noqa: E731
    d.line([mx(0.0), 116, mx(0.0), 426], fill=(100, 116, 139), width=2)
    for i, (lbl, k, thr, ok) in enumerate(rows):
        y = 140 + i * 42
        sc, bc = aggs[k]["seed_t_ci95"], aggs[k]["item_bootstrap_ci95"]
        col = (148, 163, 184) if ok is None else ((52, 211, 153) if ok else (248, 113, 113))
        d.text((38, y - 7), lbl, fill=(224, 235, 255), font=fms)
        if thr is not None:
            tx = mx(thr)
            d.line([tx, y - 13, tx, y + 13], fill=(251, 191, 36), width=2)
        d.line([mx(sc["low"]), y, mx(sc["high"]), y], fill=col, width=4)
        d.line([mx(bc["low"]), y - 6, mx(bc["low"]), y + 6], fill=(56, 189, 248), width=2)
        d.line([mx(bc["high"]), y - 6, mx(bc["high"]), y + 6], fill=(56, 189, 248), width=2)
        d.ellipse([mx(sc["mean"]) - 5, y - 5, mx(sc["mean"]) + 5, y + 5], fill=col)
        txt = f"{sc['mean']:+.3f} [{sc['low']:+.3f},{sc['high']:+.3f}]"
        tx_lbl = mx(sc["high"]) + 8 if mx(sc["high"]) < 540 else max(x0 + 4, mx(bc["low"]) - 184)
        d.text((tx_lbl, y + 9), txt, fill=(180, 200, 230), font=fms)
    d.text((40, 436), "green=pass  red=fail  grey=exploratory  yellow=threshold  blue ticks=10k boot CI", fill=(143, 165, 212), font=fms)

    # Panel 2: Epoch generalization vs overfitting curve (mean_target_logp & delta_sym)
    d.rounded_rectangle([792, 70, 1536, 462], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((812, 84), "2. Generalization vs Overfitting Trajectory at L24 (ep 0, 2, 4, 8)", fill=(56, 189, 248), font=fb(14))
    curves = rep["epoch_curves_mean"]
    series = [
        ("L24_lora8_kl (11.8k, KL=0.5)", "L24_lora8_kl", (52, 211, 153)),
        ("L24_lora8_ce (11.8k, KL=0.0)", "L24_lora8_ce", (56, 189, 248)),
        ("L24_cal2 (2p, CE)", "L24_cal2", (251, 191, 36)),
        ("L24_full_ref (893k, CE)", "L24_full_ref", (248, 113, 113)),
    ]
    # Left subchart: ho_logp; Right subchart: ho_delta_sym
    def draw_sub(px0: int, px1: int, field: str, title: str, ymin_f: float, ymax_f: float) -> None:
        py0, py1 = 136, 362
        d.text((px0, 114), title, fill=(200, 216, 245), font=fms)
        d.rectangle([px0, py0, px1, py1], outline=(52, 71, 112), width=1)
        map_x = lambda ep: px0 + 18 + int((ep / 8.0) * (px1 - px0 - 36))  # noqa: E731
        map_y = lambda val: py1 - 14 - int((val - ymin_f) / max(1e-9, ymax_f - ymin_f) * (py1 - py0 - 28))  # noqa: E731
        for tick in (ymin_f, 0.5 * (ymin_f + ymax_f), ymax_f):
            ty = map_y(tick)
            d.line([px0, ty, px1, ty], fill=(28, 42, 70), width=1)
            d.text((px0 - 44, ty - 6), f"{tick:+.1f}", fill=(143, 165, 212), font=fms)
        for ep in EVAL_EPOCHS:
            ex = map_x(ep)
            d.text((ex - 4, py1 + 6), f"{ep}", fill=(180, 200, 230), font=fms)
        for _, key, col in series:
            pts = [(map_x(pt["ep"]), map_y(pt[field])) for pt in curves[key]]
            for p_a, p_b in zip(pts, pts[1:]):
                d.line([p_a, p_b], fill=col, width=3)
            for px, py in pts:
                d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)

    all_lp = [pt["ho_logp"] for _, k, _ in series for pt in curves[k]]
    all_ds = [pt["ho_delta_sym"] for _, k, _ in series for pt in curves[k]]
    draw_sub(850, 1164, "ho_logp", "Held-out target logP (nats, higher better)", min(-10.5, min(all_lp) - 0.3), max(-6.5, max(all_lp) + 0.3))
    draw_sub(1224, 1518, "ho_delta_sym", "Held-out Delta_sym (nats)", min(-0.1, min(all_ds) - 0.1), max(1.1, max(all_ds) + 0.15))
    for i, (lbl, _, col) in enumerate(series):
        lx = 812 + (i % 2) * 355
        ly = 398 + (i // 2) * 24
        d.rectangle([lx, ly + 3, lx + 14, ly + 11], fill=col)
        d.text((lx + 22, ly), lbl, fill=(224, 235, 255), font=fms)

    # Panel 3: Controlled arms & zero-shot table (T1, T5, bin, logP, d_sym, OOT)
    d.rounded_rectangle([24, 482, 916, 898], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 496), "3. Controlled Comparison at ep=8 (64 held-out & 24 OOT passive/paraphrase)", fill=(167, 139, 250), font=fb(14))
    am = rep["arm_summary_5seed"]
    zs = rep["zero_shot_refs"]
    hdr = f"{'Arm':<20} {'Par':>6} {'T1%':>5} {'T5%':>5} {'Bin%':>5} {'logP':>6} {'d_sym':>6} {'OOT_B':>5} {'OOT_d':>6}"
    d.text((40, 526), hdr, fill=(143, 165, 212), font=fms)
    t_rows = [
        ("L24_zs (a=0.50)", "0", zs["L24_a050"]["ho"], zs["L24_a050"]["oot"], True),
        ("L28_zs (a=0.75)", "0", zs["L28_a075"]["ho"], zs["L28_a075"]["oot"], True),
        ("L24_cal2", "2", am["L24_cal2"], None, False),
        ("L24_lora8_ce", "11.8k", am["L24_lora8_ce"], None, False),
        ("L24_lora8_kl *", "11.8k", am["L24_lora8_kl"], None, False),
        ("L24_lora8_kl_nosnd", "11.8k", am["L24_lora8_kl_nosnd"], None, False),
        ("L24_full_ref (8ep)", "893k", am["L24_full_ref"], None, False),
        ("L22_lora8_kl", "11.8k", am["L22_lora8_kl"], None, False),
        ("L26_lora8_kl", "11.8k", am["L26_lora8_kl"], None, False),
        ("L28_lora8_kl", "11.8k", am["L28_lora8_kl"], None, False),
        ("L30_lora8_kl", "11.8k", am["L30_lora8_kl"], None, False),
    ]
    for i, (nm, par, a, oot_zs, is_zs) in enumerate(t_rows):
        y = 550 + i * 28
        if is_zs:
            t1, t5, ba, lp, ds = a["top1_pct"], a["top5_pct"], a["binary_pair_acc_pct"], a["mean_target_logp"], float(np.mean(a["delta_sym"]))
            ob, od = oot_zs["binary_pair_acc_pct"], float(np.mean(oot_zs["delta_sym"]))
            col = (148, 163, 184)
        else:
            t1, t5, ba, lp = a["top1_pct"]["mean"], a["top5_pct"]["mean"], a["binary_pair_acc_pct"]["mean"], a["mean_target_logp"]["mean"]
            ds = a["delta_sym_mean"]["mean"]
            ob, od = a["oot_pair_acc_pct"]["mean"], a["oot_delta_sym_mean"]["mean"]
            col = (52, 211, 153) if nm.startswith("L24_lora8_kl *") else ((248, 113, 113) if "nosnd" in nm or "full_ref" in nm else (224, 235, 255))
        line = f"{nm:<20} {par:>6} {t1:5.1f} {t5:5.1f} {ba:5.1f} {lp:+6.2f} {ds:+6.2f} {ob:5.1f} {od:+6.2f}"
        d.text((40, y), line, fill=col, font=fms)
        # Compact binary accuracy bar
        bx0 = 678
        d.rounded_rectangle([bx0, y + 3, bx0 + 180, y + 13], radius=2, fill=(24, 34, 58))
        bw = max(2, int(max(0.0, min(100.0, ba)) * 1.8))
        d.rounded_rectangle([bx0, y + 3, bx0 + bw, y + 13], radius=2, fill=col)
    d.text((40, 868), "* primary preregistered arm | Ref SmolLM2 B0: T1=48.4% T5=78.1% logP=-2.91 | OOT B0: T1=29.2% T5=50.0%", fill=(143, 165, 212), font=fms)

    # Panel 4: Depth Curve across L22..L30 (lora8_kl) + Family Breakdown
    d.rounded_rectangle([938, 482, 1536, 898], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((958, 496), "4. Regularized Depth Curve (L22..L30) & Per-Family Breakdown", fill=(251, 191, 36), font=fb(14))
    d_pts = [(L, am[f"L{L}_lora8_kl"]) for L in DEPTH_LAYERS]
    px0, px1, py0, py1 = 996, 1504, 546, 686
    d.rectangle([px0, py0, px1, py1], outline=(52, 71, 112), width=1)
    max_d = max(0.8, max(v["delta_sym_mean"]["high"] for _, v in d_pts) + 0.15)
    min_d = min(-0.1, min(v["delta_sym_mean"]["low"] for _, v in d_pts) - 0.1)
    yd = lambda v: py1 - 12 - int((v - min_d) / max(1e-9, max_d - min_d) * (py1 - py0 - 24))  # noqa: E731
    d.line([px0, yd(0.0), px1, yd(0.0)], fill=(71, 85, 105), width=1)
    coords = []
    for idx, (L, v) in enumerate(d_pts):
        cx = px0 + 46 + idx * ((px1 - px0 - 92) // (len(d_pts) - 1))
        m_val = v["delta_sym_mean"]["mean"]
        lo_v, hi_v = v["delta_sym_mean"]["low"], v["delta_sym_mean"]["high"]
        cy = yd(m_val)
        d.line([cx, yd(lo_v), cx, yd(hi_v)], fill=(56, 189, 248), width=2)
        coords.append((cx, cy))
        d.text((cx - 12, py1 + 6), f"L{L}", fill=(224, 235, 255), font=fms)
        d.text((cx - 18, max(py0 + 2, cy - 20)), f"{m_val:+.2f}", fill=(52, 211, 153), font=fms)
    for pa, pb in zip(coords, coords[1:]):
        d.line([pa, pb], fill=(52, 211, 153), width=3)
    for cx, cy in coords:
        d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(52, 211, 153))
    d.text((958, 720), "L24_lora8_kl Per-Family Delta_sym (nats):", fill=(56, 189, 248), font=fms)
    pf_ho = aggs["H1_L24_kl_dsym"]["per_family_means"]
    pf_oot = aggs["H3_L24_kl_oot_dsym"]["per_family_means"]
    lines = [
        f"  In-template neg_polarity     : {pf_ho['neg_polarity']:+.3f}",
        f"  In-template role_binding     : {pf_ho['role_binding']:+.3f}",
        f"  In-template update_overwrite : {pf_ho['update_overwrite']:+.3f}",
        f"  In-template context_anchor   : {pf_ho['context_anchor']:+.3f}",
        f"  OOT neg_polarity (paraphr.)  : {pf_oot['neg_polarity']:+.3f}",
        f"  OOT role_binding (passive!)  : {pf_oot['role_binding']:+.3f}",
        f"  OOT update_overwrite (para.) : {pf_oot['update_overwrite']:+.3f}",
    ]
    for i, ln in enumerate(lines):
        d.text((958, 744 + i * 20), ln, fill=(224, 235, 255), font=fms)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG", optimize=True)
    return file_sha256(out_png)


def run_one_arm(
    engine: SmolLM2Full30LayerEngine,
    W_lex: np.ndarray,
    tr_items: Sequence[dict],
    ho_items: Sequence[dict],
    oot_items: Sequence[dict],
    pm_ho: Mapping[str, str],
    pm_oot: Mapping[str, str],
    Xtr_ctr: np.ndarray,
    Xho_ctr: np.ndarray,
    Xoot_ctr: np.ndarray,
    tr_bnds: Sequence[Dict[int, np.ndarray]],
    ho_bnds: Sequence[Dict[int, np.ndarray]],
    oot_bnds: Sequence[Dict[int, np.ndarray]],
    dst_med_norm: Mapping[int, float],
    p_zs_by_layer: Mapping[int, List[np.ndarray]],
    sd: int,
    arm_idx: int,
    arm_spec: Tuple[str, int, str, float, bool],
) -> dict:
    arm_name, ld, kind, kl_beta, zero_s = arm_spec
    t0 = time.perf_counter()
    if kind == "full":
        net: Any = ResidualStitcher(W_lex, hidden_dim=256, norm_dst=dst_med_norm[ld], seed=derive_stream_seed(sd, 300 + arm_idx))
        n_params = int(sum(getattr(net, k).size for k in net.names))
    elif kind == "cal2":
        net = LoRAStitcher(W_lex, norm_dst=dst_med_norm[ld], seed=derive_stream_seed(sd, 300 + arm_idx), cal_only=True)
        n_params = net.n_params()
    else:
        net = LoRAStitcher(W_lex, norm_dst=dst_med_norm[ld], seed=derive_stream_seed(sd, 300 + arm_idx), rank=LORA_RANK, scale=LORA_SCALE, cal_only=False)
        n_params = net.n_params()

    Xtr_in = np.zeros_like(Xtr_ctr) if zero_s else Xtr_ctr
    Xho_in = np.zeros_like(Xho_ctr) if zero_s else Xho_ctr
    Xoot_in = np.zeros_like(Xoot_ctr) if zero_s else Xoot_ctr
    p_zs_list = p_zs_by_layer[ld] if kl_beta > 0.0 else None
    rng = derive_stream_rng(sd, 400 + arm_idx)

    curve: List[dict] = []
    # ep 0 eval (exact init)
    ev_ho0 = eval_any_stitcher(engine, net, ho_items, pm_ho, Xho_in, ho_bnds, ld, zero_sender=zero_s)
    ev_oot0 = eval_any_stitcher(engine, net, oot_items, pm_oot, Xoot_in, oot_bnds, ld, zero_sender=zero_s)
    curve.append(compact_curve_pt(ev_ho0, ev_oot0, 0, None))
    ev_ho, ev_oot = ev_ho0, ev_oot0

    for ep in range(1, FIXED_EPOCHS + 1):
        order = rng.permutation(len(tr_items))
        if kind == "full":
            lr = FULL_REF_LR_START * (FULL_REF_DECAY ** (ep - 1))
            wd = FULL_REF_WD
        else:
            lr = cosine_lr(ep - 1, FIXED_EPOCHS, LORA_LR_START, LORA_LR_END)
            wd = LORA_WD
        loss_sum = 0.0
        for bs in range(0, len(tr_items), BATCH_SIZE):
            b_ids = order[bs : bs + BATCH_SIZE]
            g_acc = {k: np.zeros_like(getattr(net, k)) for k in net.names}
            for idx in b_ids:
                ii = int(idx)
                it = tr_items[ii]
                hb = tr_bnds[ii][ld].copy()
                hb[-1], cache = net.forward(Xtr_in[ii], hb[-1])
                sp = p_zs_list[ii] if p_zs_list is not None else None
                loss_i, _, dh_last = partial_fwd_bwd_last_kl(engine, hb, ld, it["target_id"], soft_prior=sp, kl_beta=kl_beta)
                loss_sum += loss_i
                gi = net.backward(dh_last, cache)
                for k in net.names:
                    g_acc[k] += gi[k] / float(len(b_ids))
            net.step_adamw(g_acc, lr=lr, wd=wd)
        mean_loss = loss_sum / float(len(tr_items))
        if ep in EVAL_EPOCHS:
            ev_ho = eval_any_stitcher(engine, net, ho_items, pm_ho, Xho_in, ho_bnds, ld, zero_sender=zero_s)
            ev_oot = eval_any_stitcher(engine, net, oot_items, pm_oot, Xoot_in, oot_bnds, ld, zero_sender=zero_s)
            curve.append(compact_curve_pt(ev_ho, ev_oot, ep, mean_loss))

    return {
        "seed": sd,
        "arm": arm_name,
        "dst_layer": ld,
        "kind": kind,
        "kl_beta": kl_beta,
        "zero_sender": zero_s,
        "n_params": n_params,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "ho": ev_ho,
        "oot": ev_oot,
        "curve": curve,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CAUSAL-RELAY-05 low-rank KL-anchored L24 stitching study.")
    ap.add_argument("--grad-check-only", action="store_true")
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    sig = compute_run_signature()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Stage 1/5] Loading frozen splits, caches, leak-free W_lex_v5, SmolLM2-135M (sig={sig})...", flush=True)
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    caps = np.load(ORACLE_CACHE_NPZ)
    oot_caps = np.load(OOT_CACHE_NPZ)
    oot_meta = json.loads(OOT_META_JSON.read_text(encoding="utf-8"))
    assert oot_meta.get("split_sha256") == EXPECTED_OOT_SHA

    W_lex, n_lex_rows, oot_removed = build_leak_free_w_lex_v5(v2, oot)
    print(f"  W_lex_v5 clean rows: {n_lex_rows} (additionally removed OOT overlap: {oot_removed})", flush=True)
    tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    engine = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))

    def compile_set(tasks: Sequence[Mapping[str, Any]]) -> List[dict]:
        out = []
        for t in tasks:
            r_ids = tok.encode(t["receiver_prefix"] + t["receiver_bridge"])
            o_ids = tok.encode(t["oracle_text"])
            out.append({
                "id": t["id"], "family": t["family"],
                "target_id": int(tok.encode(" " + t["target"])[0]),
                "alt_target_id": int(tok.encode(" " + t["alt_target"])[0]),
                "recv_emb": engine.embed_tokens[r_ids].astype(np.float32),
                "oracle_emb": engine.embed_tokens[o_ids].astype(np.float32),
            })
        return out

    tr_items = compile_set(v2["train_tasks"])
    ho_items = compile_set(v2["heldout_tasks"])
    oot_items = compile_set(oot["tasks"])
    pm_ho = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    pm_oot = {a: b for a, b in oot["pairs"]} | {b: a for a, b in oot["pairs"]}

    mu24 = caps["tr_L24"].astype(np.float64).mean(0, keepdims=True)
    Xtr_ctr = unit_rows(caps["tr_L24"].astype(np.float64) - mu24)
    Xho_ctr = unit_rows(caps["ho_L24"].astype(np.float64) - mu24)
    Xoot_ctr = unit_rows(oot_caps["oot_L24"].astype(np.float64) - mu24)

    print("[Stage 2/5] Capturing SmolLM2 receiver boundaries & verifying KL + LoRA gradients...", flush=True)
    tr_bnds = [forward_hooked(engine, it["recv_emb"], capture_boundaries=True)[2] for it in tr_items]
    dst_med_norm = {l: float(np.median([np.linalg.norm(b[l][-1]) for b in tr_bnds])) for l in DEPTH_LAYERS}
    grad_errs = verify_all_gradients(engine, W_lex, Xtr_ctr[0], tr_bnds[0], tr_items[0]["target_id"], dst_med_norm)
    print(f"  All KL + LoRA finite-difference gradient checks PASSED: {grad_errs}", flush=True)
    if args.grad_check_only:
        print(json.dumps({"grad_check_only": True, "w_lex_clean_rows": n_lex_rows, "oot_removed": oot_removed, "grad_checks": grad_errs}, indent=2))
        return 0

    ho_bnds = [forward_hooked(engine, it["recv_emb"], capture_boundaries=True)[2] for it in ho_items]
    oot_bnds = [forward_hooked(engine, it["recv_emb"], capture_boundaries=True)[2] for it in oot_items]

    # Precompute frozen zero-shot priors p_zs[i] for KL trust-region arms (alpha=0.50, W_lex_v5)
    p_zs_by_layer: Dict[int, List[np.ndarray]] = {}
    for ld in DEPTH_LAYERS:
        zs_net = LoRAStitcher(W_lex, norm_dst=dst_med_norm[ld], seed=0, cal_only=True, init_gate=0.0)
        priors = []
        for ii in range(len(tr_items)):
            hb = tr_bnds[ii][ld].copy()
            hb[-1], _ = zs_net.forward(Xtr_ctr[ii], hb[-1])
            lg = readout_logits(engine, hb[-1]) if ld == 30 else forward_hooked(engine, hb, start_layer=ld, end_layer=30)[0]
            priors.append(np.exp(log_softmax_f64(lg)).astype(np.float32))
        p_zs_by_layer[ld] = priors

    # Zero-shot references (deterministic, with full delta_sym + OOT!)
    print("[Stage 3/5] Evaluating deterministic zero-shot W_lex_v5 & B0 baselines...", flush=True)
    b0_ho = eval_logits_stats([forward_hooked(engine, it["oracle_emb"])[0] for it in ho_items], [it["target_id"] for it in ho_items])
    b0_oot = eval_logits_stats([forward_hooked(engine, it["oracle_emb"])[0] for it in oot_items], [it["target_id"] for it in oot_items])
    zs_refs: Dict[str, Any] = {}
    for tag, ld, al in (
        ("L22_a050", 22, 0.50),
        ("L24_a050", 24, 0.50),
        ("L26_a050", 26, 0.50),
        ("L28_a050", 28, 0.50),
        ("L28_a075", 28, 0.75),
        ("L30_a050", 30, 0.50),
    ):
        zs_refs[tag] = {
            "dst_layer": ld,
            "alpha": al,
            "ho": eval_zero_shot_ref(engine, W_lex, ho_items, pm_ho, Xho_ctr, ho_bnds, ld, dst_med_norm[ld], alpha=al),
            "oot": eval_zero_shot_ref(engine, W_lex, oot_items, pm_oot, Xoot_ctr, oot_bnds, ld, dst_med_norm[ld], alpha=al),
        }
    print(
        f"  ZS L24(0.50): T1={zs_refs['L24_a050']['ho']['top1_pct']:.1f}% T5={zs_refs['L24_a050']['ho']['top5_pct']:.1f}% "
        f"bin={zs_refs['L24_a050']['ho']['binary_pair_acc_pct']:.1f}% logP={zs_refs['L24_a050']['ho']['mean_target_logp']:+.2f} "
        f"d={np.mean(zs_refs['L24_a050']['ho']['delta_sym']):+.3f} OOT_d={np.mean(zs_refs['L24_a050']['oot']['delta_sym']):+.3f}",
        flush=True,
    )

    # Stage 4: Restart-safe 5-seed x 9-arm training
    if not args.aggregate_only:
        seed_list = [args.only_seed] if args.only_seed is not None else SEEDS
        print(f"[Stage 4/5] Running {len(seed_list)} seeds x {len(ARM_SPECS)} arms (fixed ep={FIXED_EPOCHS}, atomic checkpoints)...", flush=True)
        for sd in seed_list:
            for a_idx, arm_spec in enumerate(ARM_SPECS):
                arm_name = arm_spec[0]
                ckpt_path = CKPT_DIR / f"s{sd}_{arm_name}.json"
                if ckpt_path.exists():
                    existing = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    if existing.get("run_signature") == sig:
                        print(f"  [SKIP cached] s={sd} {arm_name}: bin={existing['ho']['binary_pair_acc_pct']:.1f}% logP={existing['ho']['mean_target_logp']:+.2f} d={np.mean(existing['ho']['delta_sym']):+.3f}", flush=True)
                        continue
                rec = run_one_arm(
                    engine, W_lex, tr_items, ho_items, oot_items, pm_ho, pm_oot,
                    Xtr_ctr, Xho_ctr, Xoot_ctr, tr_bnds, ho_bnds, oot_bnds,
                    dst_med_norm, p_zs_by_layer, sd, a_idx, arm_spec,
                )
                rec["run_signature"] = sig
                write_strict_json(ckpt_path, rec)
                print(
                    f"  s={sd} {arm_name:<19} ({rec['elapsed_seconds']:5.1f}s, {rec['n_params']:>6}p): "
                    f"T1={rec['ho']['top1_pct']:4.1f}% T5={rec['ho']['top5_pct']:4.1f}% "
                    f"bin={rec['ho']['binary_pair_acc_pct']:5.1f}% logP={rec['ho']['mean_target_logp']:+6.2f} "
                    f"d={np.mean(rec['ho']['delta_sym']):+.3f} OOT_d={np.mean(rec['oot']['delta_sym']):+.3f} "
                    f"a={rec['ho']['learned_alpha']:.2f} s={rec['ho']['learned_scale']:.2f}",
                    flush=True,
                )
        if args.only_seed is not None:
            print(f"Completed --only-seed {args.only_seed}.", flush=True)
            return 0

    # Stage 5: Load all 5x9 checkpoints and aggregate
    print("[Stage 5/5] Aggregating 5x9 checkpoints, Holm correction & rendering chart...", flush=True)
    arm_records: Dict[str, List[dict]] = {spec[0]: [] for spec in ARM_SPECS}
    for spec in ARM_SPECS:
        nm = spec[0]
        for sd in SEEDS:
            ckpt_path = CKPT_DIR / f"s{sd}_{nm}.json"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
            rec = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if rec.get("run_signature") != sig:
                raise ValueError(f"Signature mismatch in {ckpt_path}: {rec.get('run_signature')} != {sig}")
            arm_records[nm].append(rec)

    item_fams = [it["family"] for it in ho_items]
    oot_fams = [it["family"] for it in oot_items]
    zs24_ho_lp = zs_refs["L24_a050"]["ho"]["gold_target_logp"]
    zs24_ho_ds = zs_refs["L24_a050"]["ho"]["delta_sym"]

    def pair_diff(a_nm: str, b_nm: str, field: str, split: str = "ho") -> List[List[float]]:
        return [
            [x - y for x, y in zip(r1[split][field], r2[split][field])]
            for r1, r2 in zip(arm_records[a_nm], arm_records[b_nm])
        ]

    eff_specs = {
        "H1_L24_kl_dsym": ([r["ho"]["delta_sym"] for r in arm_records["L24_lora8_kl"]], item_fams, FAMILIES),
        "H2_L24_kl_minus_nosnd": (pair_diff("L24_lora8_kl", "L24_lora8_kl_nosnd", "gold_target_logp"), item_fams, FAMILIES),
        "H3_L24_kl_oot_dsym": ([r["oot"]["delta_sym"] for r in arm_records["L24_lora8_kl"]], oot_fams, OOT_FAMILIES),
        "H4_L24_kl_minus_full": (pair_diff("L24_lora8_kl", "L24_full_ref", "gold_target_logp"), item_fams, FAMILIES),
        "EXP_KL_minus_CE_logp": (pair_diff("L24_lora8_kl", "L24_lora8_ce", "gold_target_logp"), item_fams, FAMILIES),
        "EXP_KL_minus_CE_dsym": (pair_diff("L24_lora8_kl", "L24_lora8_ce", "delta_sym"), item_fams, FAMILIES),
        "EXP_L24_kl_minus_zs_logp": ([[x - y for x, y in zip(r["ho"]["gold_target_logp"], zs24_ho_lp)] for r in arm_records["L24_lora8_kl"]], item_fams, FAMILIES),
        "EXP_L24_kl_minus_zs_dsym": ([[x - y for x, y in zip(r["ho"]["delta_sym"], zs24_ho_ds)] for r in arm_records["L24_lora8_kl"]], item_fams, FAMILIES),
        "EXP_L24_minus_L28_logp": (pair_diff("L24_lora8_kl", "L28_lora8_kl", "gold_target_logp"), item_fams, FAMILIES),
        "EXP_L24_minus_L30_dsym": (pair_diff("L24_lora8_kl", "L30_lora8_kl", "delta_sym"), item_fams, FAMILIES),
        "EXP_cal2_dsym": ([r["ho"]["delta_sym"] for r in arm_records["L24_cal2"]], item_fams, FAMILIES),
        "EXP_ce_dsym": ([r["ho"]["delta_sym"] for r in arm_records["L24_lora8_ce"]], item_fams, FAMILIES),
        "EXP_full_ref_dsym": ([r["ho"]["delta_sym"] for r in arm_records["L24_full_ref"]], item_fams, FAMILIES),
    }
    holm_keys = ["H1_L24_kl_dsym", "H2_L24_kl_minus_nosnd", "H3_L24_kl_oot_dsym", "H4_L24_kl_minus_full"]
    aggregates: Dict[str, Any] = {}
    raw_ps: Dict[str, float] = {}
    for e_idx, (k, (mat, fvec, fnames)) in enumerate(eff_specs.items()):
        s_means = [float(np.mean(row)) for row in mat]
        item_avg = np.mean(np.asarray(mat, dtype=np.float64), axis=0).tolist()
        sci = student_t_ci95(s_means)
        bci = stratified_bootstrap_ci95_fams(item_avg, fvec, effect_index=500 + e_idx, n_resamples=10_000)
        fam_m = {f: round(float(np.mean([v for v, fm in zip(item_avg, fvec) if fm == f])), 6) for f in fnames}
        ent: Dict[str, Any] = {
            "seed_means": s_means, "seed_t_ci95": sci, "item_bootstrap_ci95": bci,
            "per_family_means": fam_m, "positive_seeds": int(sum(1 for x in s_means if x > 0.0)),
        }
        if k in holm_keys:
            sf = sign_flip_pvalue(item_avg, hypothesis_index=50 + holm_keys.index(k), n_draws=20_000)
            ent["sign_flip"] = sf
            raw_ps[k] = sf["p_value"]
        aggregates[k] = ent
    for k, hp in zip(holm_keys, holm_adjust([raw_ps[k] for k in holm_keys])):
        aggregates[k]["holm_p_value"] = float(hp)

    hypotheses = {
        hkey: evaluate_decision_rule(
            aggregates[mk]["seed_means"],
            aggregates[mk]["seed_t_ci95"],
            aggregates[mk]["item_bootstrap_ci95"],
            THRESHOLDS[hkey],
            aggregates[mk]["holm_p_value"],
        )
        for hkey, mk in (
            ("H1", "H1_L24_kl_dsym"),
            ("H2", "H2_L24_kl_minus_nosnd"),
            ("H3", "H3_L24_kl_oot_dsym"),
            ("H4", "H4_L24_kl_minus_full"),
        )
    }

    arm_summary: Dict[str, Any] = {}
    epoch_curves_mean: Dict[str, List[dict]] = {}
    for spec in ARM_SPECS:
        nm = spec[0]
        recs = arm_records[nm]
        arm_summary[nm] = {
            "n_params": recs[0]["n_params"],
            "dst_layer": recs[0]["dst_layer"],
            "kl_beta": recs[0]["kl_beta"],
            "top1_pct": student_t_ci95([r["ho"]["top1_pct"] for r in recs]),
            "top5_pct": student_t_ci95([r["ho"]["top5_pct"] for r in recs]),
            "mean_target_logp": student_t_ci95([r["ho"]["mean_target_logp"] for r in recs]),
            "binary_pair_acc_pct": student_t_ci95([r["ho"]["binary_pair_acc_pct"] for r in recs]),
            "answer_switch_rate_pct": student_t_ci95([r["ho"]["answer_switch_rate_pct"] for r in recs]),
            "delta_sym_mean": student_t_ci95([float(np.mean(r["ho"]["delta_sym"])) for r in recs]),
            "learned_alpha": student_t_ci95([r["ho"]["learned_alpha"] for r in recs]),
            "learned_scale": student_t_ci95([r["ho"]["learned_scale"] for r in recs]),
            "delta_w_fro": None if recs[0]["ho"]["delta_w_fro"] is None else student_t_ci95([r["ho"]["delta_w_fro"] for r in recs]),
            "oot_top1_pct": student_t_ci95([r["oot"]["top1_pct"] for r in recs]),
            "oot_top5_pct": student_t_ci95([r["oot"]["top5_pct"] for r in recs]),
            "oot_pair_acc_pct": student_t_ci95([r["oot"]["binary_pair_acc_pct"] for r in recs]),
            "oot_delta_sym_mean": student_t_ci95([float(np.mean(r["oot"]["delta_sym"])) for r in recs]),
        }
        pts = []
        for idx_ep, ep in enumerate(EVAL_EPOCHS):
            ep_rows = [r["curve"][idx_ep] for r in recs]
            pts.append({
                "ep": ep,
                "ho_top1_pct": round(float(np.mean([p["ho_top1_pct"] for p in ep_rows])), 4),
                "ho_top5_pct": round(float(np.mean([p["ho_top5_pct"] for p in ep_rows])), 4),
                "ho_pair_acc_pct": round(float(np.mean([p["ho_pair_acc_pct"] for p in ep_rows])), 4),
                "ho_logp": round(float(np.mean([p["ho_logp"] for p in ep_rows])), 5),
                "ho_delta_sym": round(float(np.mean([p["ho_delta_sym"] for p in ep_rows])), 5),
                "oot_pair_acc_pct": round(float(np.mean([p["oot_pair_acc_pct"] for p in ep_rows])), 4),
                "oot_delta_sym": round(float(np.mean([p["oot_delta_sym"] for p in ep_rows])), 5),
                "alpha": round(float(np.mean([p["alpha"] for p in ep_rows])), 4),
                "scale": round(float(np.mean([p["scale"] for p in ep_rows])), 4),
            })
        epoch_curves_mean[nm] = pts

    # Strip per-item float arrays from zero_shot_refs before JSON write? Keep summary + delta_sym mean!
    zs_summary = {}
    for tag, obj in zs_refs.items():
        zs_summary[tag] = {
            "dst_layer": obj["dst_layer"],
            "alpha": obj["alpha"],
            "ho": {k: v for k, v in obj["ho"].items() if k not in ("delta_sym", "gold_target_logp")} | {"delta_sym": [round(float(np.mean(obj["ho"]["delta_sym"])), 6)]},
            "oot": {k: v for k, v in obj["oot"].items() if k not in ("delta_sym", "gold_target_logp")} | {"delta_sym": [round(float(np.mean(obj["oot"]["delta_sym"])), 6)]},
        }

    report = {
        "schema": "causal-relay-audit/5.0",
        "study_id": "CAUSAL-RELAY-05",
        "run_signature": sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "internal_self_reported",
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "design": {
            "in_template_sha256": EXPECTED_SPLIT_SHA,
            "oot_paraphrase_sha256": EXPECTED_OOT_SHA,
            "w_lex_clean_rows": n_lex_rows,
            "w_lex_additional_oot_removed": oot_removed,
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "eval_epochs": list(EVAL_EPOCHS),
            "batch_size": BATCH_SIZE,
            "lora_rank": LORA_RANK,
            "lora_scale": LORA_SCALE,
            "lora_lr": [LORA_LR_START, LORA_LR_END],
            "lora_wd": LORA_WD,
            "kl_beta": KL_BETA,
            "thresholds_nats": THRESHOLDS,
        },
        "gradient_checks": grad_errs,
        "dst_median_norms": {str(k): round(v, 4) for k, v in dst_med_norm.items()},
        "oot_meta": oot_meta,
        "reference_baselines": {
            "B0_top1_pct": b0_ho["top1_pct"], "B0_top5_pct": b0_ho["top5_pct"], "B0_logp": b0_ho["mean_target_logp"],
            "B0_oot_top1_pct": b0_oot["top1_pct"], "B0_oot_top5_pct": b0_oot["top5_pct"], "B0_oot_logp": b0_oot["mean_target_logp"],
        },
        "zero_shot_refs": zs_summary,
        "arm_summary_5seed": arm_summary,
        "epoch_curves_mean": epoch_curves_mean,
        "aggregates": aggregates,
        "hypotheses": hypotheses,
        "limitations": [
            "Answer-aligned oracle_text Qwen2.5-0.5B base-model states stitched directly into SmolLM2-135M T-1 residual stream; requires white-box layer access to the receiver.",
            "Single model pair, 64 in-template minimal pairs + 24 out-of-template paraphrase/passive pairs; W_lex_v5 excludes all v2 held-out AND all OOT target/alt_target words (3,955 clean rows; C27 used 3,957 rows that included 'jack' and 'nick').",
            "Erratum disclosed: fixes a silent d_k_rep transpose bug in CAUSAL-RELAY-04's partial_fwd_bwd_last ((0,2,1)+(1,0,2) scrambled (H,T,D)->(D,H,T)); C27 zero-shot phase diagram & S_L30 are unaffected, and C28 asserts strict < 0.01 rel_err across L22-L30 and LoRA params.",
            "Confirmatory H1-H4 evaluate strictly at fixed ep=8 with no early-stopping peeking; epoch curves (ep 0, 2, 4, 8), depth sweep, and KL/cal2 ablations are exploratory diagnostics.",
            "Author-run, self-reported; external independent reproductions remain 0.",
        ],
        "artifacts": {
            "command": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay05_l24_lowrank.py",
            "report_path": "bench/causal_relay_05_report.json",
            "figure_path": "assets/causal_relay_05_l24_lowrank.png",
        },
    }
    fig_path = ASSETS_DIR / "causal_relay_05_l24_lowrank.png"
    report["artifacts"]["figure_sha256"] = render_chart_05(report, fig_path)
    rep_path = BENCH_DIR / "causal_relay_05_report.json"
    rep_sha = write_strict_json(rep_path, report)
    print(json.dumps({
        "done": True,
        "run_signature": sig,
        "runtime_seconds": report["runtime_seconds"],
        "report_sha256": rep_sha,
        "figure_sha256": report["artifacts"]["figure_sha256"],
        "grad_checks": grad_errs,
        "hypotheses": {
            h: {"supported": hypotheses[h]["supported"], "mean": round(aggregates[mk]["seed_t_ci95"]["mean"], 4), "failed": hypotheses[h]["failed_criteria"]}
            for h, mk in (
                ("H1", "H1_L24_kl_dsym"),
                ("H2", "H2_L24_kl_minus_nosnd"),
                ("H3", "H3_L24_kl_oot_dsym"),
                ("H4", "H4_L24_kl_minus_full"),
            )
        },
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
