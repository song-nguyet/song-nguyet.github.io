#!/usr/bin/env python3
"""CAUSAL-RELAY-12 (C35): K=4 recency-window & dual-basis blind prefix stitching (Q->S).

Follows two surgical discoveries from CAUSAL-RELAY-11 (C34):
  1. Inspecting C34's `K4_even` ([0, 33%, 67%, 100%]) showed it kept family tags + '.' while
     dropping key content tokens ('Bob'/'Ann', 'red'/'blue', 'opposite'/'long') -- explaining
     why `neg_polarity` hit +0.809 (it hit 'very'/'not') while role/upd/ctx_anc stayed flat.
     A task-agnostic causal recency window `K4_tail = [-5:-1]` retains the 4 tokens right
     before '.' with zero regexes or task labels.
  2. In C34, `W_ctx_orth` beat `W_lex_v5` on `logP` (+0.813), `role` (+0.143), and `upd`
     (+0.245), while `W_lex_v5` dominated `neg_polarity` (+0.461 / +0.809 at K=4) -- suggesting
     a +1-param Dual-Basis blend (`11,779` params) can combine both subspaces.

Zero new downloads, zero new Qwen forward passes (reuses `qwen_blind_prefix.npz` from C34,
`W_lex_v5` 3,955w, and `w_ctx_maps.npz` `W_orth_L24` scaled to W_lex output radius).
Pins SmolLM2's ~19k-norm attention sink at pos 0 (`[h_rx[0], p_0..p_3, h_rx[1:]]`).

Pre-registered confirmatory hypotheses (strictly single-variable where compared, FIXED `ep=8`,
5 fresh seeds `15101..15105`, Holm-adjusted sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 > 0):
  - H1 (Positive blind transfer bar):        `Delta_sym(K4_tail_dual_D24) > 0.20 nats`
  - H2 (Causal sender necessity vs nosnd):   `logP(K4_tail_dual_D24) - logP(K4_tail_nosnd_D24) > 0.50 nats`
  - H3 (Pure L24 vs L0 at K4_tail wlex):     `Delta_sym(K4_tail_wlex_D24) - Delta_sym(K4_tail_L0_D24) > 0.15 nats`
  - H4 (Pure K4_tail vs K4_even at wlex):    `Delta_sym(K4_tail_wlex_D24) - Delta_sym(K4_even_wlex_D24) > 0.15 nats`

Exploratory diagnostics (explicitly labeled):
  - `K4_tail_orth_D24`, `dual - wlex`, `dual - orth`, `orth - wlex` (`d_sym` & `logP`)
  - `K4_tail_dual_D18` (2x receiver cross-attention depth: 12L SmolLM2 vs 6L at D24)
  - Zero-cost word-order shuffle ablations (`dual_shuf`, `wlex_shuf`, `L0_shuf`) & `3-fam` no-`ctx_anc`
  - Fresh-seed replication of C34 `K4_even_wlex_D24` (`54.7% bin / +0.124 nats`).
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
from run_causal_relay02 import (  # noqa: E402
    EXPECTED_SPLIT_SHA,
    FAMILIES,
    TMP_ROOT,
    eval_logits_stats,
    stratified_bootstrap_ci95_fams,
)
from run_causal_relay03 import unit_rows  # noqa: E402
from run_causal_relay04_stitching import EXPECTED_OOT_SHA  # noqa: E402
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
    cosine_lr,
)
from run_causal_relay11_blind_prefix import (  # noqa: E402
    PrefixLoRAStitcher,
    _scale_orth_to_wlex_radius,
    compute_tok_mean,
    derange_indices,
    forward_prefix_batch_lps,
    load_common_assets,
    load_prefix_seqs,
    partial_fwd_bwd_prefix_batch_kl,
    splice_after_sink,
)
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402

CKPT_DIR = TMP_ROOT / "causal_relay_12_ckpt"
SEEDS = [15101, 15102, 15103, 15104, 15105]
THRESHOLDS = {"H1": 0.20, "H2": 0.50, "H3": 0.15, "H4": 0.15}
GAMMA_CLAMP = 6.0

# (arm_name, src_layer, dst_layer, slot_mode, map_kind, zero_sender)
ARM_SPECS: List[Tuple[str, int, int, str, str, bool]] = [
    ("K4_tail_dual_D24", 24, 24, "tail4", "dual", False),
    ("K4_tail_wlex_D24", 24, 24, "tail4", "wlex", False),
    ("K4_tail_orth_D24", 24, 24, "tail4", "orth", False),
    ("K4_tail_L0_D24", 0, 24, "tail4", "wlex", False),
    ("K4_even_wlex_D24", 24, 24, "even4", "wlex", False),
    ("K4_tail_dual_D18", 24, 18, "tail4", "dual", False),
    ("K4_tail_nosnd_D24", 24, 24, "tail4", "dual", True),
]


def select_k4_slots(seq_vecs: np.ndarray, slot_mode: str) -> np.ndarray:
    t_s = seq_vecs.shape[0]
    if slot_mode == "even4":
        idxs = [int(round(k * (t_s - 1) / 3.0)) for k in range(4)]
        return seq_vecs[idxs]
    if slot_mode == "tail4":
        if t_s >= 5:
            return seq_vecs[t_s - 5 : t_s - 1]
        # Fallback if a prompt ever had < 5 tokens (v2 min is 7)
        return seq_vecs[max(0, t_s - 4) :]
    raise ValueError(f"Unknown slot_mode={slot_mode}")


class PrefixDualBasisLoRAStitcher:
    """Zero-init rank-8 LoRA + +1 scalar `logit_gamma` blending W_lex_v5 & radius-matched W_ctx_orth (11,779p)."""

    def __init__(
        self,
        W_lex: np.ndarray,
        W_orth: np.ndarray,
        norm_dst: float,
        seed: int,
        rank: int = LORA_RANK,
        scale: float = LORA_SCALE,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.W_lex = W_lex.astype(np.float32)
        self.W_orth = W_orth.astype(np.float32)
        self.d_in, self.d_out = self.W_lex.shape
        self.norm_dst = np.float32(norm_dst)
        self.rank = rank
        self.alpha_r = np.float32(scale / float(rank))
        self.g = np.array([0.0], dtype=np.float32)
        self.log_s = np.array([0.0], dtype=np.float32)
        self.logit_gamma = np.array([0.0], dtype=np.float32)
        self.A = (rng.standard_normal((self.d_in, rank)) / math.sqrt(self.d_in)).astype(np.float32)
        self.B = np.zeros((rank, self.d_out), dtype=np.float32)
        self.names: Tuple[str, ...] = ("A", "B", "g", "log_s", "logit_gamma")
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.names}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.names}
        self.t = 0

    def n_params(self) -> int:
        return int(sum(getattr(self, k).size for k in self.names))

    def forward_slots(self, X_w: np.ndarray, X_o: np.ndarray) -> Tuple[np.ndarray, dict]:
        lg_raw = float(self.logit_gamma[0])
        lg_clip = max(-GAMMA_CLAMP, min(GAMMA_CLAMP, lg_raw))
        gam = np.float32(1.0 / (1.0 + math.exp(-lg_clip)))
        b_lex = X_w @ self.W_lex
        b_orth = X_o @ self.W_orth
        z_lo = X_w @ self.A
        raw = (np.float32(1.0) - gam) * b_lex + gam * b_orth + self.alpha_r * (z_lo @ self.B)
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
            "X_w": X_w, "b_lex": b_lex, "b_orth": b_orth, "z_lo": z_lo,
            "rn": rn, "u": u, "s32": s32, "inj": inj, "a32": a32, "gam": gam,
            "ls_in_bounds": (-LOG_S_CLAMP < ls_raw < LOG_S_CLAMP),
            "g_in_bounds": (-GATE_CLAMP < g_raw < GATE_CLAMP),
            "lg_in_bounds": (-GAMMA_CLAMP < lg_raw < GAMMA_CLAMP),
        }
        return p_out, cache

    def backward_slots(self, d_p: np.ndarray, cache: dict) -> Dict[str, np.ndarray]:
        a32 = cache["a32"]
        inj = cache["inj"]
        gam = cache["gam"]
        dg = np.sum(d_p * inj) * a32 * (np.float32(1.0) - a32) if cache["g_in_bounds"] else np.float32(0.0)
        d_log_s = np.sum(d_p * a32 * inj) if cache["ls_in_bounds"] else np.float32(0.0)
        d_inj = d_p * (a32 * self.norm_dst * cache["s32"])
        u = cache["u"]
        rn = cache["rn"]
        d_raw = (d_inj - u * np.sum(d_inj * u, axis=1, keepdims=True)) / rn
        d_gam = np.sum(d_raw * (cache["b_orth"] - cache["b_lex"]))
        d_lg = d_gam * gam * (np.float32(1.0) - gam) if cache["lg_in_bounds"] else np.float32(0.0)
        d_lo = self.alpha_r * d_raw
        return {
            "A": cache["X_w"].T @ (d_lo @ self.B.T),
            "B": cache["z_lo"].T @ d_lo,
            "g": np.array([dg], dtype=np.float32),
            "log_s": np.array([d_log_s], dtype=np.float32),
            "logit_gamma": np.array([d_lg], dtype=np.float32),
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
            decay = 0.0 if k in ("g", "log_s", "logit_gamma") else wd
            p -= lr_t * (self.m[k] / (np.sqrt(self.v[k]) + eps) + decay * p)
        self.g[0] = np.float32(np.clip(self.g[0], -GATE_CLAMP, GATE_CLAMP))
        self.log_s[0] = np.float32(np.clip(self.log_s[0], -LOG_S_CLAMP, LOG_S_CLAMP))
        self.logit_gamma[0] = np.float32(np.clip(self.logit_gamma[0], -GAMMA_CLAMP, GAMMA_CLAMP))


def verify_dual_gradients(
    engine: Any,
    W_lex: np.ndarray,
    W_orth: np.ndarray,
    X_w: np.ndarray,
    X_o: np.ndarray,
    h_rx: np.ndarray,
    dst_norm: float,
    tid: int,
    ld: int,
) -> Dict[str, float]:
    errs: Dict[str, float] = {}
    k = X_w.shape[0]
    lg0, _, _ = forward_hooked(engine, h_rx, start_layer=ld, end_layer=30)
    p0 = np.exp(log_softmax_f64(lg0)).astype(np.float32)

    net = PrefixDualBasisLoRAStitcher(W_lex, W_orth, norm_dst=dst_norm, seed=999)
    rng = np.random.default_rng(15199)
    net.B = (rng.standard_normal(net.B.shape) * 0.05).astype(np.float32)
    p_s, cache = net.forward_slots(X_w, X_o)
    _, _, dh_p_list = partial_fwd_bwd_prefix_batch_kl(engine, [splice_after_sink(h_rx, p_s)], [k], ld, [tid], [p0], KL_BETA)
    u_p = (dh_p_list[0] / (np.linalg.norm(dh_p_list[0]) + 1e-12)).astype(np.float32)
    eps_p = np.float32(0.05)
    l1 = partial_fwd_bwd_prefix_batch_kl(engine, [splice_after_sink(h_rx, p_s + eps_p * u_p)], [k], ld, [tid], [p0], KL_BETA)[0][0]
    l2 = partial_fwd_bwd_prefix_batch_kl(engine, [splice_after_sink(h_rx, p_s - eps_p * u_p)], [k], ld, [tid], [p0], KL_BETA)[0][0]
    fd_p = (l1 - l2) / (2.0 * float(eps_p))
    an_p = float(np.sum(dh_p_list[0] * u_p))
    rel_p = abs(fd_p - an_p) / max(1e-4, abs(fd_p) + abs(an_p))
    errs[f"D{ld}_dh_prefix_rel"] = round(rel_p, 6)
    if rel_p > 0.01:
        raise AssertionError(f"D{ld} dh_prefix FD failed: an={an_p:.6f} fd={fd_p:.6f} rel={rel_p:.6f}")

    grads = net.backward_slots(dh_p_list[0], cache)
    for pname, eps_f in (("A", 5e-3), ("B", 5e-3), ("g", 2e-2), ("log_s", 2e-2), ("logit_gamma", 1e-2)):
        arr = getattr(net, pname)
        gn = float(np.linalg.norm(grads[pname]))
        u = (grads[pname] / max(1e-12, gn)).astype(np.float32) if gn > 1e-10 else (rng.standard_normal(arr.shape) / math.sqrt(arr.size)).astype(np.float32)
        old = arr.copy()
        setattr(net, pname, old + np.float32(eps_f) * u)
        lp1 = partial_fwd_bwd_prefix_batch_kl(engine, [splice_after_sink(h_rx, net.forward_slots(X_w, X_o)[0])], [k], ld, [tid], [p0], KL_BETA)[0][0]
        setattr(net, pname, old - np.float32(eps_f) * u)
        lp2 = partial_fwd_bwd_prefix_batch_kl(engine, [splice_after_sink(h_rx, net.forward_slots(X_w, X_o)[0])], [k], ld, [tid], [p0], KL_BETA)[0][0]
        setattr(net, pname, old)
        fd = (lp1 - lp2) / (2.0 * float(eps_f))
        an = float(np.sum(grads[pname] * u))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        errs[f"D{ld}_{pname}_rel"] = round(rel, 6)
        if rel > 0.01:
            raise AssertionError(f"D{ld} {pname} FD failed: an={an:.6f} fd={fd:.6f} rel={rel:.6f}")
    return errs


def prep_pair_features(
    seqs: Sequence[np.ndarray],
    slot_mode: str,
    mu_tok: np.ndarray,
    mu_q_neu: np.ndarray,
    c_q_neu: float,
    shuffle_seed: Optional[int] = None,
    zero_s: bool = False,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    xws, xos = [], []
    for i, s in enumerate(seqs):
        sub = select_k4_slots(s, slot_mode)
        if shuffle_seed is not None:
            sub = sub[derange_indices(sub.shape[0], shuffle_seed + i)]
        if zero_s:
            z = np.zeros_like(sub, dtype=np.float32)
            xws.append(z)
            xos.append(z)
        else:
            xws.append(unit_rows(sub - mu_tok).astype(np.float32))
            xos.append(((sub - mu_q_neu[None, :]) / np.float32(c_q_neu)).astype(np.float32))
    return xws, xos


def eval_arm(
    engine: Any,
    net: Any,
    is_dual: bool,
    items: Sequence[dict],
    pm: Mapping[str, str],
    X_w_list: Sequence[np.ndarray],
    X_o_list: Sequence[np.ndarray],
    map_kind: str,
    bnds: Sequence[Dict[int, np.ndarray]],
    ld: int,
) -> Dict[str, Any]:
    id_to_it = {it["id"]: it for it in items}
    id_to_idx = {it["id"]: i for i, it in enumerate(items)}
    if is_dual:
        p_slots = [net.forward_slots(X_w_list[i], X_o_list[i])[0] for i in range(len(items))]
    else:
        xs = X_o_list if map_kind == "orth" else X_w_list
        p_slots = [net.forward_slots(xs[i])[0] for i in range(len(items))]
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
    res: Dict[str, Any] = {
        **st,
        "binary_pair_acc_pct": round(pair_ok * 100.0 / len(items), 4),
        "answer_switch_rate_pct": round(sw * 100.0 / len(items), 4),
        "delta_sym": ds,
        "gold_target_logp": glp,
        "learned_alpha": round(float(1.0 / (1.0 + math.exp(-float(np.clip(net.g[0], -GATE_CLAMP, GATE_CLAMP))))), 4),
        "learned_scale": round(float(math.exp(float(np.clip(net.log_s[0], -LOG_S_CLAMP, LOG_S_CLAMP)))), 4),
    }
    if is_dual:
        res["learned_gamma"] = round(float(1.0 / (1.0 + math.exp(-float(np.clip(net.logit_gamma[0], -GAMMA_CLAMP, GAMMA_CLAMP))))), 4)
    return res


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


def render_chart_12(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-12 -- K=4 RECENCY WINDOW & DUAL-BASIS BLIND PREFIX (QWEN2.5-0.5B -> SMOLLM2-135M)", fill=(238, 244, 255), font=fb(18))
    d.text((28, 42), "tail4=[-5:-1] vs even4 | W_lex_v5 + W_ctx_orth (11,779p) | 64 blind pairs | 5 seeds 15101..15105 | ep=8 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 tail4_dual d_sym > 0.20", "H1_tail_dual_D24_dsym", 0.20, rep["hypotheses"]["H1"]["supported"]),
        ("H2 dual - nosnd logP > 0.50", "H2_tail_dual_minus_nosnd_logp", 0.50, rep["hypotheses"]["H2"]["supported"]),
        ("H3 tail_wlex - L0 > 0.15", "H3_tail_wlex_minus_L0_dsym", 0.15, rep["hypotheses"]["H3"]["supported"]),
        ("H4 tail_wlex - even > 0.15", "H4_tail_minus_even_wlex_dsym", 0.15, rep["hypotheses"]["H4"]["supported"]),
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
    d.text((42, 412), f"Yellow tick = threshold. SmolLM2 blind text ceiling: {s_ceil['bin_pct']:.1f}% bin / {s_ceil['delta_sym']:+.2f} d_sym.", fill=(154, 174, 216), font=fms)

    # Panel 2: Slot selection diagram & key exploratory contrasts
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Token Selection Fix & Key Exploratory Contrasts", fill=(96, 165, 250), font=fb(14))
    slot_lines = [
        ("neg_pol:", "even4=[Note, the, very, .]  | tail4=[weather, is, very, good]"),
        ("role:", "even4=[Event, gave, card, .]| tail4=[the, card, to, Ann]"),
        ("upd_ovr:", "even4=[Status, was, then, .]| tail4=[then, it, became, blue]"),
        ("ctx_anc:", "even4=[Fact, the, of, .]    | tail4=[the, opposite, of, long]"),
    ]
    for i, (fl, txt) in enumerate(slot_lines):
        d.text((798, 118 + i * 24), f"{fl:<9} {txt}", fill=(224, 232, 248), font=fms)
    d.line([798, 224, 1510, 224], fill=(45, 62, 102), width=1)
    ex_rows = [
        ("EXP dual - wlex (d_sym)", "EXP_tail_dual_minus_wlex_dsym"),
        ("EXP dual - orth (d_sym)", "EXP_tail_dual_minus_orth_dsym"),
        ("EXP orth - wlex (logP)", "EXP_tail_orth_minus_wlex_logp"),
        ("EXP D18 - D24 dual (d_sym)", "EXP_D18_minus_D24_dual_dsym"),
        ("EXP dual intact - shuf", "EXP_dual_intact_minus_shuf_dsym"),
        ("EXP wlex intact - shuf", "EXP_wlex_intact_minus_shuf_dsym"),
        ("EXP L0 intact - L0_shuf", "EXP_L0_intact_minus_shuf_dsym"),
    ]
    for i, (elbl, ek) in enumerate(ex_rows):
        eg = aggs[ek]
        ci = eg["seed_t_ci95"]
        col = (52, 211, 153) if ci["low"] > 0 else ((248, 113, 113) if ci["high"] < 0 else (224, 232, 248))
        d.text((798, 240 + i * 25), f"{elbl:<28} {ci['mean']:+7.3f} [{ci['low']:+.2f},{ci['high']:+.2f}] ({eg['positive_seeds']}/5)", fill=col, font=fms)

    # Panel 3: Trained arms table
    d.rounded_rectangle([24, 476, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Trained K=4 Arms (5-Seed Mean, Fixed ep=8, 7.2 KB FP16)", fill=(251, 191, 36), font=fb(14))
    arms = rep["arm_summary_5seed"]
    arm_order = [
        ("K4_tail_dual_D24", "tail4 dual D24"),
        ("K4_tail_wlex_D24", "tail4 wlex D24"),
        ("K4_tail_orth_D24", "tail4 orth D24"),
        ("K4_tail_L0_D24", "tail4 L0 emb"),
        ("K4_even_wlex_D24", "even4 wlex D24"),
        ("K4_tail_dual_D18", "tail4 dual D18"),
        ("K4_tail_dual_shuf", "tail4 dual shuf*"),
        ("K4_tail_wlex_shuf", "tail4 wlex shuf*"),
        ("K4_tail_L0_shuf", "tail4 L0 shuf*"),
        ("K4_tail_nosnd_D24", "tail4 nosnd"),
    ]
    d.text((42, 522), f"{'Arm':<17} {'T1%':>5} {'T5%':>5} {'Bin%':>6} {'logP':>7} {'d_sym':>7} {'3fam':>7} {'sw%':>6}", fill=(154, 174, 216), font=fms)
    d.line([42, 540, 738, 540], fill=(45, 62, 102), width=1)
    for i, (ak, albl) in enumerate(arm_order):
        a = arms[ak]
        y = 550 + i * 30
        col = (52, 211, 153) if a["delta_sym_mean"]["mean"] >= 0.20 else ((248, 113, 113) if ("nosnd" in ak or "shuf" in ak) else (224, 232, 248))
        d.text(
            (42, y),
            f"{albl:<17} {a['top1_pct']['mean']:5.1f} {a['top5_pct']['mean']:5.1f} {a['binary_pair_acc_pct']['mean']:6.1f} "
            f"{a['mean_target_logp']['mean']:7.2f} {a['delta_sym_mean']['mean']:+7.3f} {a['delta_sym_3fam_no_anc_mean']:+7.3f} {a['answer_switch_rate_pct']['mean']:6.1f}",
            fill=col, font=fms,
        )
    gd24 = arms["K4_tail_dual_D24"]["learned_gamma"]["mean"]
    gd18 = arms["K4_tail_dual_D18"]["learned_gamma"]["mean"]
    d.text((42, 862), f"*zero-train eval ablation. Dual gamma: D24={gd24:.3f}, D18={gd18:.3f}.", fill=(154, 174, 216), font=fms)

    # Panel 4: Per-family grouped bars
    d.rounded_rectangle([780, 476, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Per-Family delta_sym (nats): tail4 dual vs wlex vs orth vs even4", fill=(192, 132, 252), font=fb(14))
    pf_series = [
        ("tail dual", aggs["H1_tail_dual_D24_dsym"]["per_family_means"], (52, 211, 153)),
        ("tail wlex", aggs["EXP_tail_wlex_D24_dsym"]["per_family_means"], (96, 165, 250)),
        ("tail orth", aggs["EXP_tail_orth_D24_dsym"]["per_family_means"], (251, 191, 36)),
        ("even wlex", aggs["EXP_even_wlex_D24_dsym"]["per_family_means"], (192, 132, 252)),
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
            off = 14 if si % 2 == 0 else 28
            ty = (y0 - off) if val >= 0 else (y1 + (off - 11))
            d.text((bx - 6, ty), f"{val:+.2f}", fill=scol, font=fms)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return file_sha256(out_png)


def cmd_verify() -> int:
    v2, _, engine, W_lex_v5, n_clean, _, wctx, pz, tr_bnds, _, dst_norm = load_common_assets()
    mu_q_neu = wctx["mu_Q"].astype(np.float32)
    c_q_neu = float(wctx["c_Q"][0])
    tr_24 = load_prefix_seqs(pz, "tr", 24)
    mu_24 = compute_tok_mean(tr_24)
    X_w_tr = [unit_rows(s - mu_24).astype(np.float32) for s in tr_24]
    X_o_tr = [((s - mu_q_neu[None, :]) / np.float32(c_q_neu)).astype(np.float32) for s in tr_24]
    W_orth_24 = _scale_orth_to_wlex_radius(wctx["W_orth_L24"].astype(np.float32), X_o_tr, W_lex_v5, X_w_tr)
    xw0 = unit_rows(select_k4_slots(tr_24[0], "tail4") - mu_24).astype(np.float32)
    xo0 = ((select_k4_slots(tr_24[0], "tail4") - mu_q_neu[None, :]) / np.float32(c_q_neu)).astype(np.float32)
    tid = v2["train_tasks"][0]["target_id"]
    print(f"[CR12 verify] W_lex_v5={n_clean}w | dst_norm={{18:{dst_norm[18]:.1f}, 24:{dst_norm[24]:.1f}}}", flush=True)
    e24 = verify_dual_gradients(engine, W_lex_v5, W_orth_24, xw0, xo0, tr_bnds[0][24], dst_norm[24], tid, 24)
    e18 = verify_dual_gradients(engine, W_lex_v5, W_orth_24, xw0, xo0, tr_bnds[0][18], dst_norm[18], tid, 18)
    print(f"[CR12 verify] ALL PASS! D24={e24} | D18={e18}", flush=True)
    return 0


def cmd_run() -> int:
    t_start = time.perf_counter()
    sig = compute_run_signature()
    print(f"[CAUSAL-RELAY-12] run_signature={sig} | seeds={SEEDS} | fixed_ep={FIXED_EPOCHS}", flush=True)
    v2, meta, engine, W_lex_v5, n_clean, newly_rem, wctx, pz, tr_bnds, ho_bnds, dst_norm = load_common_assets()
    mu_q_neu = wctx["mu_Q"].astype(np.float32)
    c_q_neu = float(wctx["c_Q"][0])
    pm_ho = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]
    non_anc_idx = [i for i, f in enumerate(ho_fams) if f != "context_anchor"]

    tr_seqs = {L: load_prefix_seqs(pz, "tr", L) for L in (0, 24)}
    ho_seqs = {L: load_prefix_seqs(pz, "ho", L) for L in (0, 24)}
    mu_tok = {L: compute_tok_mean(tr_seqs[L]) for L in (0, 24)}
    X_w24_all = [unit_rows(s - mu_tok[24]).astype(np.float32) for s in tr_seqs[24]]
    X_o24_all = [((s - mu_q_neu[None, :]) / np.float32(c_q_neu)).astype(np.float32) for s in tr_seqs[24]]
    W_orth_24 = _scale_orth_to_wlex_radius(wctx["W_orth_L24"].astype(np.float32), X_o24_all, W_lex_v5, X_w24_all)

    xw0 = unit_rows(select_k4_slots(tr_seqs[24][0], "tail4") - mu_tok[24]).astype(np.float32)
    xo0 = ((select_k4_slots(tr_seqs[24][0], "tail4") - mu_q_neu[None, :]) / np.float32(c_q_neu)).astype(np.float32)
    tid0 = v2["train_tasks"][0]["target_id"]
    grad_checks = {
        **verify_dual_gradients(engine, W_lex_v5, W_orth_24, xw0, xo0, tr_bnds[0][24], dst_norm[24], tid0, 24),
        **verify_dual_gradients(engine, W_lex_v5, W_orth_24, xw0, xo0, tr_bnds[0][18], dst_norm[18], tid0, 18),
    }
    print(f"  [GradCheck] 12/12 PASS: {grad_checks}", flush=True)

    # KL soft priors (unconditioned receiver h_rx at D18 & D24)
    tids_tr = [t["target_id"] for t in v2["train_tasks"]]
    priors: Dict[int, List[np.ndarray]] = {18: [], 24: []}
    for ld in (18, 24):
        for i in range(len(tids_tr)):
            lg0, _, _ = forward_hooked(engine, tr_bnds[i][ld], start_layer=ld, end_layer=30)
            priors[ld].append(np.exp(log_softmax_f64(lg0)).astype(np.float32))

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    all_eval_names = [a[0] for a in ARM_SPECS] + ["K4_tail_dual_shuf", "K4_tail_wlex_shuf", "K4_tail_L0_shuf"]
    seed_results: Dict[str, List[Dict[str, Any]]] = {nm: [] for nm in all_eval_names}

    for a_idx, (arm_name, sl, ld, slot_mode, map_kind, zero_s) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        is_dual = map_kind == "dual"
        print(f"  [Arm {arm_name}] src=L{sl} dst=L{ld} slot={slot_mode} map={map_kind} zero_s={zero_s}", flush=True)
        Xw_tr, Xo_tr = prep_pair_features(tr_seqs[sl], slot_mode, mu_tok[sl], mu_q_neu, c_q_neu, zero_s=zero_s)
        Xw_ho, Xo_ho = prep_pair_features(ho_seqs[sl], slot_mode, mu_tok[sl], mu_q_neu, c_q_neu, zero_s=zero_s)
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

            init_sd = derive_stream_seed(sd, 2100 + a_idx * 10)
            ord_rng = derive_stream_rng(sd, 2200 + a_idx * 10)
            if is_dual:
                net: Any = PrefixDualBasisLoRAStitcher(W_lex_v5, W_orth_24, norm_dst=dst_norm[ld], seed=init_sd)
            else:
                W_cur = W_orth_24 if map_kind == "orth" else W_lex_v5
                net = PrefixLoRAStitcher(W_cur, norm_dst=dst_norm[ld], seed=init_sd)
            for ep in range(FIXED_EPOCHS):
                lr = cosine_lr(ep, FIXED_EPOCHS, LORA_LR_START, LORA_LR_END)
                perm = ord_rng.permutation(len(tids_tr))
                for b0 in range(0, len(tids_tr), BATCH_SIZE):
                    b_idx = perm[b0 : b0 + BATCH_SIZE]
                    p_caches, h_cats, k_lens, b_tids, b_priors = [], [], [], [], []
                    for ii in b_idx:
                        ii_i = int(ii)
                        if is_dual:
                            p_s, c_s = net.forward_slots(Xw_tr[ii_i], Xo_tr[ii_i])
                        else:
                            xs = Xo_tr[ii_i] if map_kind == "orth" else Xw_tr[ii_i]
                            p_s, c_s = net.forward_slots(xs)
                        p_caches.append(c_s)
                        h_cats.append(splice_after_sink(tr_bnds[ii_i][ld], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        b_tids.append(tids_tr[ii_i])
                        b_priors.append(priors[ld][ii_i])
                    _, _, dh_ps = partial_fwd_bwd_prefix_batch_kl(
                        engine, h_cats, k_lens, ld, b_tids, b_priors, KL_BETA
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

            ev_ho = eval_arm(engine, net, is_dual, v2["heldout_tasks"], pm_ho, Xw_ho, Xo_ho, map_kind, ho_bnds, ld)
            extra: Dict[str, Any] = {}
            if arm_name in ("K4_tail_dual_D24", "K4_tail_wlex_D24", "K4_tail_L0_D24"):
                Xw_sh, Xo_sh = prep_pair_features(ho_seqs[sl], slot_mode, mu_tok[sl], mu_q_neu, c_q_neu, shuffle_seed=15500)
                sk = arm_name.replace("_D24", "_shuf")
                extra[sk] = eval_arm(engine, net, is_dual, v2["heldout_tasks"], pm_ho, Xw_sh, Xo_sh, map_kind, ho_bnds, ld)

            ck_obj = {"run_signature": sig, "arm": arm_name, "seed": sd, "n_params": net.n_params(), "eval": ev_ho, "extra_evals": extra}
            tmp_p = ck_path.with_suffix(".tmp")
            tmp_p.write_text(json.dumps(ck_obj), encoding="utf-8")
            tmp_p.replace(ck_path)
            seed_results[arm_name].append(ev_ho)
            for ek, ev_d in extra.items():
                seed_results[ek].append(ev_d)
            ex_msg = " | " + " ".join(f"shuf={float(np.mean(ev_d['delta_sym'])):+.3f}" for ev_d in extra.values()) if extra else ""
            gm_msg = f" gam={ev_ho['learned_gamma']:.3f}" if is_dual else ""
            print(f"    s={sd}: T1={ev_ho['top1_pct']:4.1f}% T5={ev_ho['top5_pct']:4.1f}% bin={ev_ho['binary_pair_acc_pct']:5.1f}% logP={ev_ho['mean_target_logp']:+6.2f} d={float(np.mean(ev_ho['delta_sym'])):+.3f}{gm_msg}{ex_msg}", flush=True)
        print(f"    [{arm_name}] done in {time.perf_counter()-t_arm:.1f}s", flush=True)

    # Summarize arms
    arm_summary: Dict[str, Any] = {}
    for nm in all_eval_names:
        rs = seed_results[nm]
        ds_means = [float(np.mean(r["delta_sym"])) for r in rs]
        ds_3fam = [float(np.mean([r["delta_sym"][i] for i in non_anc_idx])) for r in rs]
        s_dict: Dict[str, Any] = {
            "n_params": 11779 if "dual" in nm else 11778,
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
        if "learned_gamma" in rs[0]:
            s_dict["learned_gamma"] = student_t_ci95([r["learned_gamma"] for r in rs])
        arm_summary[nm] = s_dict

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
        ("H1", "H1_tail_dual_D24_dsym", "K4_tail_dual_D24", None, "delta_sym", THRESHOLDS["H1"]),
        ("H2", "H2_tail_dual_minus_nosnd_logp", "K4_tail_dual_D24", "K4_tail_nosnd_D24", "gold_target_logp", THRESHOLDS["H2"]),
        ("H3", "H3_tail_wlex_minus_L0_dsym", "K4_tail_wlex_D24", "K4_tail_L0_D24", "delta_sym", THRESHOLDS["H3"]),
        ("H4", "H4_tail_minus_even_wlex_dsym", "K4_tail_wlex_D24", "K4_even_wlex_D24", "delta_sym", THRESHOLDS["H4"]),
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
        ("EXP_tail_wlex_D24_dsym", "K4_tail_wlex_D24", None, "delta_sym", 10),
        ("EXP_tail_orth_D24_dsym", "K4_tail_orth_D24", None, "delta_sym", 11),
        ("EXP_even_wlex_D24_dsym", "K4_even_wlex_D24", None, "delta_sym", 12),
        ("EXP_tail_dual_minus_wlex_dsym", "K4_tail_dual_D24", "K4_tail_wlex_D24", "delta_sym", 13),
        ("EXP_tail_dual_minus_orth_dsym", "K4_tail_dual_D24", "K4_tail_orth_D24", "delta_sym", 14),
        ("EXP_tail_orth_minus_wlex_logp", "K4_tail_orth_D24", "K4_tail_wlex_D24", "gold_target_logp", 15),
        ("EXP_D18_minus_D24_dual_dsym", "K4_tail_dual_D18", "K4_tail_dual_D24", "delta_sym", 16),
        ("EXP_dual_intact_minus_shuf_dsym", "K4_tail_dual_D24", "K4_tail_dual_shuf", "delta_sym", 17),
        ("EXP_wlex_intact_minus_shuf_dsym", "K4_tail_wlex_D24", "K4_tail_wlex_shuf", "delta_sym", 18),
        ("EXP_L0_intact_minus_shuf_dsym", "K4_tail_L0_D24", "K4_tail_L0_shuf", "delta_sym", 19),
    ]
    for ekey, aa, ab, fld, h_i in exp_defs:
        d_agg = pair_diff_agg(aa, ab, fld, h_i)
        del d_agg["_item_eff"]
        aggs[ekey] = d_agg

    report: Dict[str, Any] = {
        "schema": "causal-relay-audit/12.0",
        "study_id": "CAUSAL-RELAY-12",
        "direction": "Qwen2.5-0.5B (24L, 896D) K=4 recency-window blind prefix (dual-basis) -> SmolLM2-135M (30L, 576D) L18/L24",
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
            "prefix_fp16_bytes_K4": 4 * 896 * 2,
            "thresholds_nats": THRESHOLDS,
            "non_sink_dst_norms": {f"L{k}": round(dst_norm[k], 3) for k in (18, 24)},
            "grad_checks": grad_checks,
        },
        "blind_text_ceilings": {
            "smollm2": meta["smollm2_blind_text_ceiling"],
            "qwen25": meta["qwen_blind_text_ceiling"],
        },
        "arm_summary_5seed": arm_summary,
        "aggregates": aggs,
        "hypotheses": hypotheses,
    }
    out_png = ASSETS_DIR / "causal_relay_12_k4_dualbasis.png"
    fig_sha = render_chart_12(report, out_png)
    report["figure_path"] = "assets/causal_relay_12_k4_dualbasis.png"
    report["figure_sha256"] = fig_sha
    out_json = BENCH_DIR / "causal_relay_12_report.json"
    write_strict_json(out_json, report)
    print(f"[CAUSAL-RELAY-12] DONE in {report['runtime_seconds']}s | report={file_sha256(out_json)[:16]} | fig={fig_sha[:16]}", flush=True)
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
        p = BENCH_DIR / "causal_relay_12_report.json"
        rep = json.loads(p.read_text(encoding="utf-8"))
        rep["figure_sha256"] = render_chart_12(rep, ASSETS_DIR / "causal_relay_12_k4_dualbasis.png")
        write_strict_json(p, rep)
        print(f"rechart fig={rep['figure_sha256'][:16]}")
        return 0
    return cmd_run()


if __name__ == "__main__":
    raise SystemExit(main())
