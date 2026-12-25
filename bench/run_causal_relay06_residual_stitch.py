#!/usr/bin/env python3
"""CAUSAL-RELAY-06: Unsupervised residual-to-residual alignment (`W_ctx`) vs embedding Procrustes (`W_lex`).

Directly tests the core mechanistic question left open by CAUSAL-RELAY-05 (`C28`):
  In C26-C28, `Qwen2.5-0.5B L24` (a deep contextual residual stream) was mapped using `W_lex`
  (a static Layer-0 embedding Procrustes map `E_Q -> E_S`) and injected into SmolLM2's deep
  residual stream (`L24..L30`). That explained why `L30` (tied to `E_S` via `lm_head`) beat
  `L24` on binary contrast (`74.7%` vs `63.4%`), and raised a sharper hypothesis:
    Does aligning `Qwen L24` DIRECTLY to `SmolLM2 L24..L30` residual manifolds (`W_ctx_orth`
    and `W_ctx_ridge`, with mean-shift restoration `mu_S + (h_Q - mu_Q) @ W_ctx`) fitted
    unsupervised on 128 task-agnostic English sentences (`relay-neutral-align-v1`: 1,424 fit /
    204 val byte-exact prefix-aligned pairs, zero overlap with v2/oot words or templates)
    outperform `W_lex_v5` in zero-shot stitching and with `LoRA-r8` adaptation?

Strictly pre-registered confirmatory hypotheses (fixed endpoint `ep=8`, 5 seeds `9101..9105`,
Holm-adjusted sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 positive seeds):
  - H1: `Delta_sym(L24_wctx_ridge_kl) > 0.50 nats`
  - H2: `logP(L24_wctx_ridge_kl) - logP(L24_wctx_ridge_kl_nosnd) > 0.50 nats`
  - H3: `logP(L24_wctx_ridge_kl) - logP(L24_wlex_kl) > 0.25 nats` (W_ctx vs W_lex head-to-head!)
  - H4: `Delta_sym_OOT(L24_wctx_ridge_kl) > 0.30 nats`

Zero-shot phase tables (`W_lex_v5`, `W_ctx_orth`, `W_ctx_ridge`, `alpha in {0.50, 0.75, 1.00}`),
neutral-corpus linear alignment `R^2`/cosine, `L28`/`L30` comparisons, and per-family `context_anchor`
diagnostics are explicitly labeled exploratory.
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
    bf16_rows_to_f32,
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
from run_causal_relay03 import unit_rows  # noqa: E402
from run_causal_relay04_stitching import EXPECTED_OOT_SHA, OOT_CACHE_NPZ, OOT_FAMILIES, OOT_META_JSON, ORACLE_CACHE_NPZ  # noqa: E402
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
    build_leak_free_w_lex_v5,
    cosine_lr,
    partial_fwd_bwd_last_kl,
)
from run_causal_relay_audit import forward_hooked, log_softmax_f64, readout_logits  # noqa: E402

EXPECTED_NEUTRAL_SHA = "884a52a97be06662bb435b9724ca2c59b45a555586ce97a45f4d9979c6fe8ab1"
CACHE_DIR = TMP_ROOT / "causal_relay_06_cache"
QWEN_NEUTRAL_NPZ = CACHE_DIR / "qwen_neutral_L24.npz"
WCTX_MAPS_NPZ = CACHE_DIR / "w_ctx_maps.npz"
WCTX_META_JSON = CACHE_DIR / "w_ctx_meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_06_ckpt"

SEEDS = [9101, 9102, 9103, 9104, 9105]
DST_LAYERS = (24, 26, 28, 30)
RIDGE_MULT_GRID = (0.01, 0.1, 0.5, 1.0, 5.0, 20.0)
THRESHOLDS = {"H1": 0.50, "H2": 0.50, "H3": 0.25, "H4": 0.30}

# (arm_name, dst_layer, align_kind, zero_sender)
ARM_SPECS: List[Tuple[str, int, str, bool]] = [
    ("L24_wctx_ridge_kl", 24, "ridge", False),
    ("L24_wctx_ridge_kl_nosnd", 24, "ridge", True),
    ("L24_wlex_kl", 24, "wlex", False),
    ("L24_wctx_orth_kl", 24, "orth", False),
    ("L28_wctx_ridge_kl", 28, "ridge", False),
    ("L30_wctx_ridge_kl", 30, "ridge", False),
    ("L30_wlex_kl", 30, "wlex", False),
]


def extract_qwen_neutral_l24() -> int:
    """Phase A: memory-safe 24L BF16 streaming extraction of byte-matched Qwen L24 states."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA
    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    seqs = [q_tok.encode(r["text"]) for r in neu["sentences"]]
    for r, sq in zip(neu["sentences"], seqs):
        assert len(sq) == r["q_len"], r["id"]

    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg["num_hidden_layers"])
    hidden_size = int(cfg["hidden_size"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = hidden_size // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))

    hdr, base_offset, raw_mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    max_len = max(len(s) for s in seqs)
    cos, sin = _rope_tables(max_len, head_dim, rope_theta)

    t0 = time.perf_counter()
    print(f"[Phase A] Streaming 24L Qwen2.5-0.5B on {len(seqs)} neutral sentences...", flush=True)
    states = [bf16_rows_to_f32(raw_mm, base_offset, emb_meta, s) for s in seqs]
    for l_idx in range(num_layers):
        lw = _load_qwen_layer(hdr, base_offset, raw_mm, l_idx)
        states = [
            _layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps)
            for h in states
        ]
        del lw
        if (l_idx + 1) % 6 == 0 or l_idx == 0:
            print(f"  layer {l_idx + 1}/{num_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)

    fit_rows, val_rows = [], []
    for st, r in zip(states, neu["sentences"]):
        target = fit_rows if r["split"] == "fit" else val_rows
        for qp, _sp in r["aligned_pairs"]:
            target.append(st[int(qp)])
    Q_fit = np.stack(fit_rows, axis=0).astype(np.float32)
    Q_val = np.stack(val_rows, axis=0).astype(np.float32)
    np.savez(QWEN_NEUTRAL_NPZ, Q_fit=Q_fit, Q_val=Q_val)
    print(f"  Saved {QWEN_NEUTRAL_NPZ}: Q_fit={Q_fit.shape}, Q_val={Q_val.shape} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return 0


def r2_and_cosine(Y_true: np.ndarray, Y_pred: np.ndarray) -> Tuple[float, float]:
    num = float(np.sum((Y_true - Y_pred) ** 2))
    den = float(np.sum((Y_true - Y_true.mean(0, keepdims=True)) ** 2)) + 1e-12
    r2 = 1.0 - num / den
    yt_n = np.linalg.norm(Y_true, axis=1) + 1e-12
    yp_n = np.linalg.norm(Y_pred, axis=1) + 1e-12
    cos = float(np.mean(np.sum(Y_true * Y_pred, axis=1) / (yt_n * yp_n)))
    return r2, cos


def extract_smollm2_and_fit_wctx() -> int:
    """Phase B: extract SmolLM2 L24..L30 on neutral corpus & fit strictly unsupervised W_ctx maps."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA
    qn = np.load(QWEN_NEUTRAL_NPZ)
    Q_fit = qn["Q_fit"].astype(np.float64)
    Q_val = qn["Q_val"].astype(np.float64)
    mu_Q = Q_fit.mean(0, keepdims=True)
    Qfc = Q_fit - mu_Q
    Qvc = Q_val - mu_Q
    c_Q = float(np.median(np.linalg.norm(Qfc, axis=1)))
    rms_Q = float(np.sqrt(np.mean(np.sum(Qfc * Qfc, axis=1))))

    tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    engine = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    t0 = time.perf_counter()
    print(f"[Phase B] Extracting SmolLM2 L24..L30 on {len(neu['sentences'])} neutral sentences...", flush=True)
    S_fit_d: Dict[int, List[np.ndarray]] = {ld: [] for ld in DST_LAYERS}
    S_val_d: Dict[int, List[np.ndarray]] = {ld: [] for ld in DST_LAYERS}
    for idx, r in enumerate(neu["sentences"]):
        ids = tok.encode(r["text"])
        assert len(ids) == r["s_len"], r["id"]
        emb = engine.embed_tokens[ids].astype(np.float32)
        _, _, bnds = forward_hooked(engine, emb, capture_boundaries=True)
        dst_dict = S_fit_d if r["split"] == "fit" else S_val_d
        for _qp, sp in r["aligned_pairs"]:
            for ld in DST_LAYERS:
                dst_dict[ld].append(bnds[ld][int(sp)])
        if (idx + 1) % 32 == 0:
            print(f"  {idx + 1}/{len(neu['sentences'])} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Precompute Qfc^T Qfc once for fast ridge sweep
    d_q = Qfc.shape[1]
    XtX = Qfc.T @ Qfc
    mean_var = float(np.trace(XtX) / d_q)
    I_q = np.eye(d_q, dtype=np.float64)

    arrs: Dict[str, np.ndarray] = {
        "mu_Q": mu_Q[0].astype(np.float32),
        "c_Q": np.array([c_Q], dtype=np.float32),
        "rms_Q": np.array([rms_Q], dtype=np.float32),
    }
    meta: Dict[str, Any] = {
        "corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "n_fit_pairs": int(Q_fit.shape[0]),
        "n_val_pairs": int(Q_val.shape[0]),
        "c_Q_med_norm": round(c_Q, 4),
        "rms_Q": round(rms_Q, 4),
        "layers": {},
    }
    for ld in DST_LAYERS:
        Sf = np.stack(S_fit_d[ld], axis=0).astype(np.float64)
        Sv = np.stack(S_val_d[ld], axis=0).astype(np.float64)
        mu_S = Sf.mean(0, keepdims=True)
        Sfc = Sf - mu_S
        Svc = Sv - mu_S
        rms_S = float(np.sqrt(np.mean(np.sum(Sfc * Sfc, axis=1))))

        # 1. Strict SVD Orthogonal Procrustes (scaled only by neutral fit RMS ratio)
        W_orth = orth_procrustes(Qfc, Sfc)  # [896, 576], W^T W = I_576
        s_orth = rms_S / (rms_Q + 1e-12)
        pred_v_orth = Qvc @ (s_orth * W_orth)
        r2_orth, cos_orth = r2_and_cosine(Svc, pred_v_orth)
        _, cos_orth_full = r2_and_cosine(Sv, mu_S + pred_v_orth)

        # 2. L2 Ridge with lambda chosen strictly on the 204 neutral validation pairs!
        XtY = Qfc.T @ Sfc
        best_r2 = -1e9
        best_mult = RIDGE_MULT_GRID[0]
        best_W = None
        grid_log = []
        for mult in RIDGE_MULT_GRID:
            lam = mult * mean_var
            W_cand = np.linalg.solve(XtX + lam * I_q, XtY)
            r2_c, cos_c = r2_and_cosine(Svc, Qvc @ W_cand)
            grid_log.append({"mult": mult, "val_r2_centered": round(r2_c, 5), "val_cos_centered": round(cos_c, 5)})
            if r2_c > best_r2:
                best_r2 = r2_c
                best_mult = mult
                best_W = W_cand
        assert best_W is not None
        pred_v_ridge = Qvc @ best_W
        r2_ridge, cos_ridge = r2_and_cosine(Svc, pred_v_ridge)
        _, cos_ridge_full = r2_and_cosine(Sv, mu_S + pred_v_ridge)

        arrs[f"mu_S_L{ld}"] = mu_S[0].astype(np.float32)
        arrs[f"rms_S_L{ld}"] = np.array([rms_S], dtype=np.float32)
        arrs[f"W_orth_L{ld}"] = (s_orth * W_orth).astype(np.float32)
        arrs[f"W_ridge_L{ld}"] = best_W.astype(np.float32)
        meta["layers"][str(ld)] = {
            "rms_S": round(rms_S, 4),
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
        print(
            f"  L{ld}: rms_S={rms_S:.1f} | orth R2={r2_orth:+.3f} cos_c={cos_orth:.3f} cos_m={cos_orth_full:.3f} | "
            f"ridge(m={best_mult}) R2={r2_ridge:+.3f} cos_c={cos_ridge:.3f} cos_m={cos_ridge_full:.3f}",
            flush=True,
        )

    np.savez(WCTX_MAPS_NPZ, **arrs)
    write_strict_json(WCTX_META_JSON, meta)
    print(f"Saved {WCTX_MAPS_NPZ} and {WCTX_META_JSON} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return 0


class ManifoldLoRAStitcher:
    """Residual-manifold zero-init LoRA stitcher: inj = mu_S + s * (xc @ W_base + norm_scale*(a/r)*(xc@A)@B)."""

    def __init__(
        self,
        W_base: np.ndarray,
        mu_S: np.ndarray,
        norm_scale: float,
        seed: int,
        rank: int = LORA_RANK,
        scale: float = LORA_SCALE,
        cal_only: bool = False,
        init_gate: float = 0.0,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.W_base = W_base.astype(np.float32)
        self.mu_S = mu_S.astype(np.float32)
        self.d_in, self.d_out = self.W_base.shape
        self.norm_scale = np.float32(norm_scale)
        self.alpha_r = np.float32(scale / float(rank))
        self.eff_lora = np.float32(self.norm_scale * self.alpha_r)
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
        return float(np.linalg.norm(self.alpha_r * (self.A @ self.B)))

    def forward(self, xc: np.ndarray, h_dst_orig: np.ndarray) -> Tuple[np.ndarray, dict]:
        if self.cal_only:
            raw_d = xc @ self.W_base
            z_lo = None
        else:
            z_lo = xc @ self.A
            raw_d = (xc @ self.W_base) + self.eff_lora * (z_lo @ self.B)
        ls_raw = float(self.log_s[0])
        ls_clip = max(-LOG_S_CLAMP, min(LOG_S_CLAMP, ls_raw))
        s32 = np.float32(math.exp(ls_clip))
        inj = self.mu_S + s32 * raw_d

        g_raw = float(self.g[0])
        g_clip = max(-GATE_CLAMP, min(GATE_CLAMP, g_raw))
        a32 = np.float32(1.0 / (1.0 + math.exp(-g_clip)))
        out = (np.float32(1.0) - a32) * h_dst_orig + a32 * inj
        cache = {
            "xc": xc, "h0": h_dst_orig, "z_lo": z_lo, "raw_d": raw_d, "s32": s32,
            "inj": inj, "a32": a32,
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
        d_inj = d_out * a32
        d_log_s = np.sum(d_inj * (cache["s32"] * cache["raw_d"])) if cache["ls_in_bounds"] else np.float32(0.0)
        grads: Dict[str, np.ndarray] = {
            "g": np.array([dg], dtype=np.float32),
            "log_s": np.array([d_log_s], dtype=np.float32),
        }
        if self.cal_only:
            return grads
        d_raw_d = d_inj * cache["s32"]
        d_lo = self.eff_lora * d_raw_d
        grads["B"] = np.outer(cache["z_lo"], d_lo)
        grads["A"] = np.outer(cache["xc"], d_lo @ self.B.T)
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


def verify_manifold_grads(
    engine: SmolLM2Full30LayerEngine,
    W_base: np.ndarray,
    mu_S: np.ndarray,
    rms_S: float,
    xc_sample: np.ndarray,
    h24: np.ndarray,
    tid: int,
) -> Dict[str, float]:
    errs: Dict[str, float] = {}
    _, lp0, _ = partial_fwd_bwd_last_kl(engine, h24, 24, tid)
    p0 = np.exp(lp0).astype(np.float32)
    net = ManifoldLoRAStitcher(W_base, mu_S, norm_scale=rms_S, seed=4242, rank=LORA_RANK, scale=LORA_SCALE)
    rng = np.random.default_rng(6060)
    net.B = (rng.standard_normal(net.B.shape) * 0.05).astype(np.float32)
    hc = h24.copy()
    hc[-1], cache = net.forward(xc_sample, h24[-1])
    _, _, dh = partial_fwd_bwd_last_kl(engine, hc, 24, tid, soft_prior=p0, kl_beta=KL_BETA)
    grads = net.backward(dh, cache)

    for pname, eps_p in (("g", 2e-2), ("log_s", 1e-2), ("B", 5e-2), ("A", 5e-2)):
        arr = getattr(net, pname)
        # Check along steepest gradient direction so signal dominates float32 rounding floor.
        dv = (grads[pname] / (np.linalg.norm(grads[pname]) + 1e-12)).astype(np.float32)
        orig = arr.copy()
        arr[:] = orig + np.float32(eps_p) * dv
        hp = h24.copy(); hp[-1], _ = net.forward(xc_sample, h24[-1])
        lp_p, _, _ = partial_fwd_bwd_last_kl(engine, hp, 24, tid, soft_prior=p0, kl_beta=KL_BETA)
        arr[:] = orig - np.float32(eps_p) * dv
        hm = h24.copy(); hm[-1], _ = net.forward(xc_sample, h24[-1])
        lp_m, _, _ = partial_fwd_bwd_last_kl(engine, hm, 24, tid, soft_prior=p0, kl_beta=KL_BETA)
        arr[:] = orig
        fd = (lp_p - lp_m) / (2.0 * eps_p)
        an = float(np.sum(grads[pname] * dv))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        errs[f"manifold_{pname}_rel_err"] = round(rel, 6)
        if rel > 0.01:
            raise AssertionError(f"ManifoldLoRA grad check failed for {pname}: ana={an:.6f} fd={fd:.6f} rel={rel:.6f}")
    return errs


def eval_stitcher(
    engine: SmolLM2Full30LayerEngine,
    stitcher: Any,
    items: Sequence[dict],
    partner_map: Mapping[str, str],
    X_in: np.ndarray,
    bounds_list: Sequence[Dict[int, np.ndarray]],
    dst_layer: int,
    zero_sender: bool = False,
) -> Dict[str, Any]:
    id_to_item = {it["id"]: it for it in items}
    x_map = {it["id"]: (np.zeros_like(X_in[i]) if zero_sender else X_in[i]) for i, it in enumerate(items)}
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
    return {
        **st,
        "binary_pair_acc_pct": round(pair_ok * 100.0 / len(items), 4),
        "answer_switch_rate_pct": round(sw * 100.0 / len(items), 4),
        "delta_sym": d_sym,
        "gold_target_logp": g_logp,
        "learned_alpha": round(float(1.0 / (1.0 + math.exp(-float(np.clip(stitcher.g[0], -10.0, 10.0))))), 4),
        "learned_scale": round(float(math.exp(float(np.clip(stitcher.log_s[0], -LOG_S_CLAMP, LOG_S_CLAMP)))), 4),
        "delta_w_fro": round(stitcher.delta_w_fro(), 5),
    }


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "lora_rank": LORA_RANK,
        "lora_lr": [LORA_LR_START, LORA_LR_END],
        "lora_wd": LORA_WD,
        "kl_beta": KL_BETA,
        "thresholds": THRESHOLDS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def render_chart_06(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-06 -- UNSUPERVISED RESIDUAL ALIGNMENT (W_ctx) VS EMBEDDING PROCRUSTES (W_lex)", fill=(238, 244, 255), font=fb(19))
    d.text((28, 42), "128 neutral sentences (1424 fit / 204 val pairs, 0 overlap) | 64 held-out + 24 OOT passive | 5 seeds 9101..9105 | ep=8 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: Confirmatory H1-H4 + exploratory W_ctx vs W_lex
    d.rounded_rectangle([24, 70, 770, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses at Fixed ep=8 (nats): Seed-t CI & Boot CI", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 d_sym(L24_wctx_r)   >0.50", "H1_L24_wr_dsym", 0.50, rep["hypotheses"]["H1"]["supported"]),
        ("H2 L24_wr - nosnd      >0.50", "H2_L24_wr_minus_nosnd", 0.50, rep["hypotheses"]["H2"]["supported"]),
        ("H3 L24_wr - L24_wlex   >0.25", "H3_L24_wr_minus_wlex", 0.25, rep["hypotheses"]["H3"]["supported"]),
        ("H4 OOT passive d_sym   >0.30", "H4_L24_wr_oot_dsym", 0.30, rep["hypotheses"]["H4"]["supported"]),
        ("Exp L24_wr - L24_orth (logP)", "EXP_L24_wr_minus_orth_logp", None, None),
        ("Exp L30_wr - L30_wlex (logP)", "EXP_L30_wr_minus_wlex_logp", None, None),
        ("Exp L30_wr - L30_wlex (dsym)", "EXP_L30_wr_minus_wlex_dsym", None, None),
    ]
    vals = [0.0, 0.6]
    for _, k, thr, _ in rows:
        sc, bc = aggs[k]["seed_t_ci95"], aggs[k]["item_bootstrap_ci95"]
        vals.extend([sc["low"], sc["high"], bc["low"], bc["high"]])
        if thr is not None:
            vals.append(thr)
    vmin, vmax = min(-0.6, min(vals) * 1.12), max(0.8, max(vals) * 1.14)
    x0, x1 = 272, 738
    mx = lambda v: x0 + int((v - vmin) / max(1e-9, vmax - vmin) * (x1 - x0))  # noqa: E731
    d.line([mx(0.0), 116, mx(0.0), 420], fill=(100, 116, 139), width=2)
    for i, (lbl, k, thr, ok) in enumerate(rows):
        y = 140 + i * 41
        sc, bc = aggs[k]["seed_t_ci95"], aggs[k]["item_bootstrap_ci95"]
        col = (148, 163, 184) if ok is None else ((52, 211, 153) if ok else (248, 113, 113))
        d.text((38, y - 7), lbl, fill=(224, 235, 255), font=fms)
        if thr is not None:
            d.line([mx(thr), y - 13, mx(thr), y + 13], fill=(251, 191, 36), width=2)
        d.line([mx(sc["low"]), y, mx(sc["high"]), y], fill=col, width=4)
        d.line([mx(bc["low"]), y - 6, mx(bc["low"]), y + 6], fill=(56, 189, 248), width=2)
        d.line([mx(bc["high"]), y - 6, mx(bc["high"]), y + 6], fill=(56, 189, 248), width=2)
        d.ellipse([mx(sc["mean"]) - 5, y - 5, mx(sc["mean"]) + 5, y + 5], fill=col)
        txt = f"{sc['mean']:+.3f} [{sc['low']:+.3f},{sc['high']:+.3f}]"
        tx_lbl = mx(sc["high"]) + 8 if mx(sc["high"]) < 540 else max(x0 + 4, mx(bc["low"]) - 186)
        d.text((tx_lbl, y + 9), txt, fill=(180, 200, 230), font=fms)
    d.text((40, 430), "green=pass  red=fail  grey=exploratory  yellow=threshold  blue ticks=10k boot CI", fill=(143, 165, 212), font=fms)

    # Panel 2: Zero-shot comparison (W_lex vs W_ctx_orth vs W_ctx_ridge at L24..L30)
    d.rounded_rectangle([792, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((812, 84), "2. Zero-Shot Unsupervised Alignment (0 task labels!)", fill=(56, 189, 248), font=fb(14))
    hdr_zs = f"{'Map @ L_dst (a)':<22} {'T1%':>5} {'T5%':>5} {'Bin%':>5} {'logP':>6} {'d_sym':>6} {'OOT_B':>5} {'OOT_d':>6}"
    d.text((812, 118), hdr_zs, fill=(143, 165, 212), font=fms)
    zs = rep["zero_shot_table"]
    zs_keys = [
        ("W_lex  L24 (a=0.50)", "wlex_L24_a050"),
        ("W_lex  L30 (a=0.50)", "wlex_L30_a050"),
        ("W_orth L24 (a=0.50)", "orth_L24_a050"),
        ("W_orth L24 (a=1.00)", "orth_L24_a100"),
        ("W_orth L30 (a=0.50)", "orth_L30_a050"),
        ("W_rdg  L24 (a=0.50)", "ridge_L24_a050"),
        ("W_rdg  L24 (a=1.00)", "ridge_L24_a100"),
        ("W_rdg  L26 (a=0.50)", "ridge_L26_a050"),
        ("W_rdg  L28 (a=0.50)", "ridge_L28_a050"),
        ("W_rdg  L30 (a=0.50)", "ridge_L30_a050"),
        ("W_rdg  L30 (a=1.00)", "ridge_L30_a100"),
    ]
    for i, (lbl, k) in enumerate(zs_keys):
        y = 144 + i * 26
        r = zs[k]
        col = (52, 211, 153) if k.startswith("ridge") else ((56, 189, 248) if k.startswith("orth") else (180, 200, 230))
        ln = f"{lbl:<22} {r['ho_top1_pct']:5.1f} {r['ho_top5_pct']:5.1f} {r['ho_pair_acc_pct']:5.1f} {r['ho_logp']:+6.2f} {r['ho_delta_sym']:+6.2f} {r['oot_pair_acc_pct']:5.1f} {r['oot_delta_sym']:+6.2f}"
        d.text((812, y), ln, fill=col, font=fms)

    # Panel 3: 5-seed trained comparison table
    d.rounded_rectangle([24, 476, 944, 898], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Trained 5-Seed LoRA-r8 Arms at Fixed ep=8 (11,778p, KL=0.50, wd=0.05)", fill=(167, 139, 250), font=fb(14))
    hdr_a = f"{'Arm':<25} {'T1%':>5} {'T5%':>5} {'Bin%':>5} {'logP':>6} {'d_sym':>6} {'OOT_T1':>6} {'OOT_B':>5} {'OOT_d':>6}"
    d.text((40, 524), hdr_a, fill=(143, 165, 212), font=fms)
    am = rep["arm_summary_5seed"]
    arm_order = [
        ("L24_wctx_ridge_kl *", "L24_wctx_ridge_kl"),
        ("L24_wctx_ridge_kl_nosnd", "L24_wctx_ridge_kl_nosnd"),
        ("L24_wlex_kl (C28 ref)", "L24_wlex_kl"),
        ("L24_wctx_orth_kl", "L24_wctx_orth_kl"),
        ("L28_wctx_ridge_kl", "L28_wctx_ridge_kl"),
        ("L30_wctx_ridge_kl", "L30_wctx_ridge_kl"),
        ("L30_wlex_kl (C28 ref)", "L30_wlex_kl"),
    ]
    for i, (lbl, k) in enumerate(arm_order):
        y = 556 + i * 40
        v = am[k]
        col = (52, 211, 153) if i == 0 else ((248, 113, 113) if "nosnd" in k else (224, 235, 255))
        ln = (
            f"{lbl:<25} {v['top1_pct']['mean']:5.1f} {v['top5_pct']['mean']:5.1f} {v['binary_pair_acc_pct']['mean']:5.1f} "
            f"{v['mean_target_logp']['mean']:+6.2f} {v['delta_sym_mean']['mean']:+6.2f} "
            f"{v['oot_top1_pct']['mean']:6.1f} {v['oot_pair_acc_pct']['mean']:5.1f} {v['oot_delta_sym_mean']['mean']:+6.2f}"
        )
        d.text((40, y), ln, fill=col, font=fms)
        bx0 = 696
        d.rounded_rectangle([bx0, y + 3, bx0 + 210, y + 14], radius=2, fill=(24, 34, 58))
        bw = max(2, int(max(0.0, min(100.0, v["binary_pair_acc_pct"]["mean"])) * 2.1))
        d.rounded_rectangle([bx0, y + 3, bx0 + bw, y + 14], radius=2, fill=col)
    d.text((40, 858), "* primary preregistered arm | Ref SmolLM2 B0 oracle text: T1=48.4% T5=78.1% logP=-2.91 | OOT B0: T1=29.2% T5=50.0%", fill=(143, 165, 212), font=fms)

    # Panel 4: Neutral-corpus linear alignment R^2 + per-family breakdown (watching context_anchor!)
    d.rounded_rectangle([966, 476, 1536, 898], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((986, 490), "4. Neutral Alignment R2 & Per-Family d_sym (nats)", fill=(251, 191, 36), font=fb(14))
    wmeta = rep["w_ctx_meta"]["layers"]
    lines = ["Neutral-corpus val (204 pairs, centered):"]
    for ld in DST_LAYERS:
        lm = wmeta[str(ld)]
        lines.append(f"  L{ld}: orth R2={lm['orth_val_r2_centered']:+.3f} cos={lm['orth_val_cos_centered']:.3f} | rdg R2={lm['ridge_val_r2_centered']:+.3f} cos={lm['ridge_val_cos_centered']:.3f}")
    lines.append("")
    pf_wr = aggs["H1_L24_wr_dsym"]["per_family_means"]
    pf_wl = aggs["EXP_L24_wlex_dsym"]["per_family_means"]
    pf_l30 = aggs["EXP_L30_wr_dsym"]["per_family_means"]
    pf_oot = aggs["H4_L24_wr_oot_dsym"]["per_family_means"]
    lines.append("Per-family d_sym (L24_rdg / L24_wlex / L30_rdg):")
    for f in FAMILIES:
        lines.append(f"  {f:<16}: {pf_wr[f]:+.2f} / {pf_wl[f]:+.2f} / {pf_l30[f]:+.2f}")
    lines.append("")
    lines.append("OOT passive/para d_sym (L24_wctx_ridge_kl):")
    for f in OOT_FAMILIES:
        lines.append(f"  {f:<16}: {pf_oot[f]:+.3f}")
    for i, ln in enumerate(lines):
        col = (56, 189, 248) if i in (0, 6, 12) else (224, 235, 255)
        d.text((986, 526 + i * 23), ln, fill=col, font=fms)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG", optimize=True)
    return file_sha256(out_png)


def run_one_arm(
    engine: SmolLM2Full30LayerEngine,
    W_lex: np.ndarray,
    wctx: Mapping[str, np.ndarray],
    tr_items: Sequence[dict],
    ho_items: Sequence[dict],
    oot_items: Sequence[dict],
    pm_ho: Mapping[str, str],
    pm_oot: Mapping[str, str],
    X_wlex: Tuple[np.ndarray, np.ndarray, np.ndarray],
    X_ctx: Tuple[np.ndarray, np.ndarray, np.ndarray],
    tr_bnds: Sequence[Dict[int, np.ndarray]],
    ho_bnds: Sequence[Dict[int, np.ndarray]],
    oot_bnds: Sequence[Dict[int, np.ndarray]],
    dst_med_norm: Mapping[int, float],
    p_zs_map: Mapping[Tuple[int, str], List[np.ndarray]],
    sd: int,
    a_idx: int,
    spec: Tuple[str, int, str, bool],
) -> dict:
    arm_name, ld, akind, zero_s = spec
    t0 = time.perf_counter()
    c_Q = float(wctx["c_Q"][0])
    if akind == "wlex":
        net: Any = LoRAStitcher(W_lex, norm_dst=dst_med_norm[ld], seed=derive_stream_seed(sd, 600 + a_idx), rank=LORA_RANK, scale=LORA_SCALE)
        Xtr, Xho, Xoot = X_wlex
    else:
        W_mat = wctx[f"W_{akind}_L{ld}"] * c_Q
        mu_S = wctx[f"mu_S_L{ld}"]
        rms_S = float(wctx[f"rms_S_L{ld}"][0])
        net = ManifoldLoRAStitcher(W_mat, mu_S, norm_scale=rms_S, seed=derive_stream_seed(sd, 600 + a_idx), rank=LORA_RANK, scale=LORA_SCALE)
        Xtr, Xho, Xoot = X_ctx

    Xtr_in = np.zeros_like(Xtr) if zero_s else Xtr
    Xho_in = np.zeros_like(Xho) if zero_s else Xho
    Xoot_in = np.zeros_like(Xoot) if zero_s else Xoot
    p_zs_list = p_zs_map[(ld, akind)]
    rng = derive_stream_rng(sd, 700 + a_idx)

    for ep in range(FIXED_EPOCHS):
        order = rng.permutation(len(tr_items))
        lr = cosine_lr(ep, FIXED_EPOCHS, LORA_LR_START, LORA_LR_END)
        for bs in range(0, len(tr_items), BATCH_SIZE):
            b_ids = order[bs : bs + BATCH_SIZE]
            g_acc = {k: np.zeros_like(getattr(net, k)) for k in net.names}
            for idx in b_ids:
                ii = int(idx)
                it = tr_items[ii]
                hb = tr_bnds[ii][ld].copy()
                hb[-1], cache = net.forward(Xtr_in[ii], hb[-1])
                _, _, dh_last = partial_fwd_bwd_last_kl(engine, hb, ld, it["target_id"], soft_prior=p_zs_list[ii], kl_beta=KL_BETA)
                gi = net.backward(dh_last, cache)
                for k in net.names:
                    g_acc[k] += gi[k] / float(len(b_ids))
            net.step_adamw(g_acc, lr=lr, wd=LORA_WD)

    ev_ho = eval_stitcher(engine, net, ho_items, pm_ho, Xho_in, ho_bnds, ld, zero_sender=zero_s)
    ev_oot = eval_stitcher(engine, net, oot_items, pm_oot, Xoot_in, oot_bnds, ld, zero_sender=zero_s)
    return {
        "seed": sd, "arm": arm_name, "dst_layer": ld, "align_kind": akind,
        "zero_sender": zero_s, "n_params": net.n_params(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "ho": ev_ho, "oot": ev_oot,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CAUSAL-RELAY-06 residual-to-residual alignment study.")
    ap.add_argument("--extract-qwen-only", action="store_true")
    ap.add_argument("--extract-smollm2-only", action="store_true")
    ap.add_argument("--grad-check-only", action="store_true")
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    if args.extract_qwen_only:
        return extract_qwen_neutral_l24()
    if args.extract_smollm2_only:
        return extract_smollm2_and_fit_wctx()

    t0 = time.perf_counter()
    sig = compute_run_signature()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Stage 1/5] Loading frozen splits, caches, W_lex_v5, W_ctx maps (sig={sig})...", flush=True)
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    caps = np.load(ORACLE_CACHE_NPZ)
    oot_caps = np.load(OOT_CACHE_NPZ)
    oot_meta = json.loads(OOT_META_JSON.read_text(encoding="utf-8"))
    wctx_d = np.load(WCTX_MAPS_NPZ)
    wctx = {k: wctx_d[k] for k in wctx_d.files}
    wctx_meta = json.loads(WCTX_META_JSON.read_text(encoding="utf-8"))
    assert wctx_meta.get("corpus_sha256") == EXPECTED_NEUTRAL_SHA

    W_lex, n_lex_rows, oot_removed = build_leak_free_w_lex_v5(v2, oot)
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

    mu24_tr = caps["tr_L24"].astype(np.float64).mean(0, keepdims=True)
    X_wlex = (
        unit_rows(caps["tr_L24"].astype(np.float64) - mu24_tr),
        unit_rows(caps["ho_L24"].astype(np.float64) - mu24_tr),
        unit_rows(oot_caps["oot_L24"].astype(np.float64) - mu24_tr),
    )
    mu_Q = wctx["mu_Q"].astype(np.float64)[None, :]
    c_Q = float(wctx["c_Q"][0])
    X_ctx = (
        ((caps["tr_L24"].astype(np.float64) - mu_Q) / c_Q).astype(np.float32),
        ((caps["ho_L24"].astype(np.float64) - mu_Q) / c_Q).astype(np.float32),
        ((oot_caps["oot_L24"].astype(np.float64) - mu_Q) / c_Q).astype(np.float32),
    )

    print("[Stage 2/5] Capturing SmolLM2 boundaries & verifying ManifoldLoRA gradients...", flush=True)
    tr_bnds = [forward_hooked(engine, it["recv_emb"], capture_boundaries=True)[2] for it in tr_items]
    dst_med_norm = {l: float(np.median([np.linalg.norm(b[l][-1]) for b in tr_bnds])) for l in DST_LAYERS}
    grad_errs = verify_manifold_grads(
        engine, wctx["W_ridge_L24"] * c_Q, wctx["mu_S_L24"], float(wctx["rms_S_L24"][0]),
        X_ctx[0][0], tr_bnds[0][24], tr_items[0]["target_id"],
    )
    print(f"  ManifoldLoRA grad checks PASSED (<0.01): {grad_errs}", flush=True)
    if args.grad_check_only:
        print(json.dumps({"grad_check_only": True, "grad_checks": grad_errs}, indent=2))
        return 0

    ho_bnds = [forward_hooked(engine, it["recv_emb"], capture_boundaries=True)[2] for it in ho_items]
    oot_bnds = [forward_hooked(engine, it["recv_emb"], capture_boundaries=True)[2] for it in oot_items]

    # Precompute step-0 zero-shot KL priors for every (dst_layer, align_kind) used in ARM_SPECS
    p_zs_map: Dict[Tuple[int, str], List[np.ndarray]] = {}
    for _, ld, akind, _ in ARM_SPECS:
        key = (ld, akind)
        if key in p_zs_map:
            continue
        if akind == "wlex":
            znet: Any = LoRAStitcher(W_lex, norm_dst=dst_med_norm[ld], seed=0, cal_only=True, init_gate=0.0)
            Xin = X_wlex[0]
        else:
            znet = ManifoldLoRAStitcher(wctx[f"W_{akind}_L{ld}"] * c_Q, wctx[f"mu_S_L{ld}"], float(wctx[f"rms_S_L{ld}"][0]), seed=0, cal_only=True, init_gate=0.0)
            Xin = X_ctx[0]
        priors = []
        for ii in range(len(tr_items)):
            hb = tr_bnds[ii][ld].copy()
            hb[-1], _ = znet.forward(Xin[ii], hb[-1])
            lg = readout_logits(engine, hb[-1]) if ld == 30 else forward_hooked(engine, hb, start_layer=ld, end_layer=30)[0]
            priors.append(np.exp(log_softmax_f64(lg)).astype(np.float32))
        p_zs_map[key] = priors

    # Stage 3: Deterministic zero-shot unsupervised comparison table
    print("[Stage 3/5] Computing zero-shot unsupervised alignment table (W_lex vs W_orth vs W_ridge)...", flush=True)
    b0_ho = eval_logits_stats([forward_hooked(engine, it["oracle_emb"])[0] for it in ho_items], [it["target_id"] for it in ho_items])
    b0_oot = eval_logits_stats([forward_hooked(engine, it["oracle_emb"])[0] for it in oot_items], [it["target_id"] for it in oot_items])
    zs_table: Dict[str, Any] = {}
    zs_specs = [
        ("wlex", 24, 0.50), ("wlex", 28, 0.50), ("wlex", 30, 0.50),
        ("orth", 24, 0.50), ("orth", 24, 1.00), ("orth", 28, 0.50), ("orth", 30, 0.50), ("orth", 30, 1.00),
        ("ridge", 24, 0.50), ("ridge", 24, 0.75), ("ridge", 24, 1.00),
        ("ridge", 26, 0.50), ("ridge", 26, 1.00),
        ("ridge", 28, 0.50), ("ridge", 28, 0.75), ("ridge", 28, 1.00),
        ("ridge", 30, 0.50), ("ridge", 30, 0.75), ("ridge", 30, 1.00),
    ]
    for ak, ld, al in zs_specs:
        ig = math.log(al / (1.0 - al)) if al < 1.0 else GATE_CLAMP
        if ak == "wlex":
            zn: Any = LoRAStitcher(W_lex, norm_dst=dst_med_norm[ld], seed=0, cal_only=True, init_gate=ig)
            xh, xo = X_wlex[1], X_wlex[2]
        else:
            zn = ManifoldLoRAStitcher(wctx[f"W_{ak}_L{ld}"] * c_Q, wctx[f"mu_S_L{ld}"], float(wctx[f"rms_S_L{ld}"][0]), seed=0, cal_only=True, init_gate=ig)
            xh, xo = X_ctx[1], X_ctx[2]
        eh = eval_stitcher(engine, zn, ho_items, pm_ho, xh, ho_bnds, ld)
        eo = eval_stitcher(engine, zn, oot_items, pm_oot, xo, oot_bnds, ld)
        tag = f"{ak}_L{ld}_a{int(round(al * 100)):03d}"
        zs_table[tag] = {
            "align": ak, "dst_layer": ld, "alpha": al,
            "ho_top1_pct": eh["top1_pct"], "ho_top5_pct": eh["top5_pct"],
            "ho_pair_acc_pct": eh["binary_pair_acc_pct"], "ho_logp": eh["mean_target_logp"],
            "ho_delta_sym": round(float(np.mean(eh["delta_sym"])), 5),
            "ho_per_family_dsym": {f: round(float(np.mean([v for v, it in zip(eh["delta_sym"], ho_items) if it["family"] == f])), 4) for f in FAMILIES},
            "oot_top1_pct": eo["top1_pct"], "oot_top5_pct": eo["top5_pct"],
            "oot_pair_acc_pct": eo["binary_pair_acc_pct"], "oot_logp": eo["mean_target_logp"],
            "oot_delta_sym": round(float(np.mean(eo["delta_sym"])), 5),
        }
        if al in (0.50, 1.00) and ld in (24, 28, 30):
            print(
                f"  ZS {tag:<14}: T1={eh['top1_pct']:5.1f}% T5={eh['top5_pct']:5.1f}% bin={eh['binary_pair_acc_pct']:5.1f}% "
                f"logP={eh['mean_target_logp']:+6.2f} d={np.mean(eh['delta_sym']):+.3f} OOT_d={np.mean(eo['delta_sym']):+.3f}",
                flush=True,
            )

    # Stage 4: 5-seed x 7-arm controlled matrix
    if not args.aggregate_only:
        seed_list = [args.only_seed] if args.only_seed is not None else SEEDS
        print(f"[Stage 4/5] Running {len(seed_list)} seeds x {len(ARM_SPECS)} arms (fixed ep={FIXED_EPOCHS}, atomic ckpt)...", flush=True)
        for sd in seed_list:
            for a_idx, spec in enumerate(ARM_SPECS):
                nm = spec[0]
                ckpt_path = CKPT_DIR / f"s{sd}_{nm}.json"
                if ckpt_path.exists():
                    ex = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    if ex.get("run_signature") == sig:
                        print(f"  [SKIP] s={sd} {nm}: T1={ex['ho']['top1_pct']:.1f}% logP={ex['ho']['mean_target_logp']:+.2f} d={np.mean(ex['ho']['delta_sym']):+.3f}", flush=True)
                        continue
                rec = run_one_arm(
                    engine, W_lex, wctx, tr_items, ho_items, oot_items, pm_ho, pm_oot,
                    X_wlex, X_ctx, tr_bnds, ho_bnds, oot_bnds, dst_med_norm, p_zs_map, sd, a_idx, spec,
                )
                rec["run_signature"] = sig
                write_strict_json(ckpt_path, rec)
                print(
                    f"  s={sd} {nm:<23} ({rec['elapsed_seconds']:5.1f}s): "
                    f"T1={rec['ho']['top1_pct']:4.1f}% T5={rec['ho']['top5_pct']:4.1f}% "
                    f"bin={rec['ho']['binary_pair_acc_pct']:5.1f}% logP={rec['ho']['mean_target_logp']:+6.2f} "
                    f"d={np.mean(rec['ho']['delta_sym']):+.3f} OOT_T1={rec['oot']['top1_pct']:4.1f}% OOT_d={np.mean(rec['oot']['delta_sym']):+.3f}",
                    flush=True,
                )
        if args.only_seed is not None:
            return 0

    # Stage 5: Aggregate 5x7 checkpoints
    print("[Stage 5/5] Aggregating 5x7 checkpoints, Holm correction & rendering figure...", flush=True)
    arm_records: Dict[str, List[dict]] = {spec[0]: [] for spec in ARM_SPECS}
    for spec in ARM_SPECS:
        nm = spec[0]
        for sd in SEEDS:
            cp = CKPT_DIR / f"s{sd}_{nm}.json"
            if not cp.exists():
                raise FileNotFoundError(cp)
            rec = json.loads(cp.read_text(encoding="utf-8"))
            if rec.get("run_signature") != sig:
                raise ValueError(f"sig mismatch in {cp}")
            arm_records[nm].append(rec)

    item_fams = [it["family"] for it in ho_items]
    oot_fams = [it["family"] for it in oot_items]

    def p_diff(a_nm: str, b_nm: str, field: str, split: str = "ho") -> List[List[float]]:
        return [[x - y for x, y in zip(r1[split][field], r2[split][field])] for r1, r2 in zip(arm_records[a_nm], arm_records[b_nm])]

    eff_specs = {
        "H1_L24_wr_dsym": ([r["ho"]["delta_sym"] for r in arm_records["L24_wctx_ridge_kl"]], item_fams, FAMILIES),
        "H2_L24_wr_minus_nosnd": (p_diff("L24_wctx_ridge_kl", "L24_wctx_ridge_kl_nosnd", "gold_target_logp"), item_fams, FAMILIES),
        "H3_L24_wr_minus_wlex": (p_diff("L24_wctx_ridge_kl", "L24_wlex_kl", "gold_target_logp"), item_fams, FAMILIES),
        "H4_L24_wr_oot_dsym": ([r["oot"]["delta_sym"] for r in arm_records["L24_wctx_ridge_kl"]], oot_fams, OOT_FAMILIES),
        "EXP_L24_wr_minus_orth_logp": (p_diff("L24_wctx_ridge_kl", "L24_wctx_orth_kl", "gold_target_logp"), item_fams, FAMILIES),
        "EXP_L30_wr_minus_wlex_logp": (p_diff("L30_wctx_ridge_kl", "L30_wlex_kl", "gold_target_logp"), item_fams, FAMILIES),
        "EXP_L30_wr_minus_wlex_dsym": (p_diff("L30_wctx_ridge_kl", "L30_wlex_kl", "delta_sym"), item_fams, FAMILIES),
        "EXP_L24_wlex_dsym": ([r["ho"]["delta_sym"] for r in arm_records["L24_wlex_kl"]], item_fams, FAMILIES),
        "EXP_L30_wr_dsym": ([r["ho"]["delta_sym"] for r in arm_records["L30_wctx_ridge_kl"]], item_fams, FAMILIES),
    }
    holm_keys = ["H1_L24_wr_dsym", "H2_L24_wr_minus_nosnd", "H3_L24_wr_minus_wlex", "H4_L24_wr_oot_dsym"]
    aggregates: Dict[str, Any] = {}
    raw_ps: Dict[str, float] = {}
    for e_idx, (k, (mat, fvec, fnames)) in enumerate(eff_specs.items()):
        s_means = [float(np.mean(row)) for row in mat]
        item_avg = np.mean(np.asarray(mat, dtype=np.float64), axis=0).tolist()
        sci = student_t_ci95(s_means)
        bci = stratified_bootstrap_ci95_fams(item_avg, fvec, effect_index=600 + e_idx, n_resamples=10_000)
        fam_m = {f: round(float(np.mean([v for v, fm in zip(item_avg, fvec) if fm == f])), 6) for f in fnames}
        ent: Dict[str, Any] = {
            "seed_means": s_means, "seed_t_ci95": sci, "item_bootstrap_ci95": bci,
            "per_family_means": fam_m, "positive_seeds": int(sum(1 for x in s_means if x > 0.0)),
        }
        if k in holm_keys:
            sf = sign_flip_pvalue(item_avg, hypothesis_index=60 + holm_keys.index(k), n_draws=20_000)
            ent["sign_flip"] = sf
            raw_ps[k] = sf["p_value"]
        aggregates[k] = ent
    for k, hp in zip(holm_keys, holm_adjust([raw_ps[k] for k in holm_keys])):
        aggregates[k]["holm_p_value"] = float(hp)

    hypotheses = {
        hk: evaluate_decision_rule(
            aggregates[mk]["seed_means"], aggregates[mk]["seed_t_ci95"],
            aggregates[mk]["item_bootstrap_ci95"], THRESHOLDS[hk], aggregates[mk]["holm_p_value"],
        )
        for hk, mk in (
            ("H1", "H1_L24_wr_dsym"), ("H2", "H2_L24_wr_minus_nosnd"),
            ("H3", "H3_L24_wr_minus_wlex"), ("H4", "H4_L24_wr_oot_dsym"),
        )
    }
    arm_summary = {}
    for spec in ARM_SPECS:
        nm = spec[0]
        recs = arm_records[nm]
        arm_summary[nm] = {
            "n_params": recs[0]["n_params"], "dst_layer": recs[0]["dst_layer"], "align_kind": recs[0]["align_kind"],
            "top1_pct": student_t_ci95([r["ho"]["top1_pct"] for r in recs]),
            "top5_pct": student_t_ci95([r["ho"]["top5_pct"] for r in recs]),
            "mean_target_logp": student_t_ci95([r["ho"]["mean_target_logp"] for r in recs]),
            "binary_pair_acc_pct": student_t_ci95([r["ho"]["binary_pair_acc_pct"] for r in recs]),
            "answer_switch_rate_pct": student_t_ci95([r["ho"]["answer_switch_rate_pct"] for r in recs]),
            "delta_sym_mean": student_t_ci95([float(np.mean(r["ho"]["delta_sym"])) for r in recs]),
            "learned_alpha": student_t_ci95([r["ho"]["learned_alpha"] for r in recs]),
            "learned_scale": student_t_ci95([r["ho"]["learned_scale"] for r in recs]),
            "oot_top1_pct": student_t_ci95([r["oot"]["top1_pct"] for r in recs]),
            "oot_top5_pct": student_t_ci95([r["oot"]["top5_pct"] for r in recs]),
            "oot_pair_acc_pct": student_t_ci95([r["oot"]["binary_pair_acc_pct"] for r in recs]),
            "oot_delta_sym_mean": student_t_ci95([float(np.mean(r["oot"]["delta_sym"])) for r in recs]),
        }

    report = {
        "schema": "causal-relay-audit/6.0",
        "study_id": "CAUSAL-RELAY-06",
        "run_signature": sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "internal_self_reported",
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "design": {
            "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
            "in_template_sha256": EXPECTED_SPLIT_SHA,
            "oot_paraphrase_sha256": EXPECTED_OOT_SHA,
            "w_lex_clean_rows": n_lex_rows,
            "w_lex_additional_oot_removed": oot_removed,
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "thresholds_nats": THRESHOLDS,
        },
        "gradient_checks": grad_errs,
        "w_ctx_meta": wctx_meta,
        "oot_meta": oot_meta,
        "reference_baselines": {
            "B0_top1_pct": b0_ho["top1_pct"], "B0_top5_pct": b0_ho["top5_pct"], "B0_logp": b0_ho["mean_target_logp"],
            "B0_oot_top1_pct": b0_oot["top1_pct"], "B0_oot_top5_pct": b0_oot["top5_pct"], "B0_oot_logp": b0_oot["mean_target_logp"],
        },
        "zero_shot_table": zs_table,
        "arm_summary_5seed": arm_summary,
        "aggregates": aggregates,
        "hypotheses": hypotheses,
        "limitations": [
            "Unsupervised W_ctx maps fitted on 1,424 byte-matched prefix pairs from 112 neutral English sentences (lambda selected on 204 pairs from 16 held-out neutral sentences; 0 overlap with v2/oot words or templates).",
            "Single model pair (base-model Qwen2.5-0.5B -> SmolLM2-135M), white-box receiver residual-stream access, 64 in-template + 24 OOT pairs.",
            "Zero-shot alignment tables, neutral R^2 metrics, and L28/L30 contrasts are exploratory diagnostics; H1-H4 evaluate strictly at fixed ep=8.",
            "Author-run, self-reported; external independent reproductions remain 0.",
        ],
        "artifacts": {
            "command": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay06_residual_stitch.py",
            "report_path": "bench/causal_relay_06_report.json",
            "figure_path": "assets/causal_relay_06_residual_stitch.png",
        },
    }
    fig_path = ASSETS_DIR / "causal_relay_06_residual_stitch.png"
    report["artifacts"]["figure_sha256"] = render_chart_06(report, fig_path)
    rep_path = BENCH_DIR / "causal_relay_06_report.json"
    rep_sha = write_strict_json(rep_path, report)
    print(json.dumps({
        "done": True, "run_signature": sig, "runtime_seconds": report["runtime_seconds"],
        "report_sha256": rep_sha, "figure_sha256": report["artifacts"]["figure_sha256"],
        "hypotheses": {
            h: {"supported": hypotheses[h]["supported"], "mean": round(aggregates[mk]["seed_t_ci95"]["mean"], 4), "failed": hypotheses[h]["failed_criteria"]}
            for h, mk in (
                ("H1", "H1_L24_wr_dsym"), ("H2", "H2_L24_wr_minus_nosnd"),
                ("H3", "H3_L24_wr_minus_wlex"), ("H4", "H4_L24_wr_oot_dsym"),
            )
        },
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
