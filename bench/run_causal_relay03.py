#!/usr/bin/env python3
"""CAUSAL-RELAY-03: Answer-cue contextual relay with mean-centering + leak-free W_lex (K=1 vs K=2).

Follows the honest negative result of CAUSAL-RELAY-02 (`C25`), where raw blind-`.` L24 vectors
(`pair_cos = 0.9781`, 192 unaligned bg sentences) collapsed to `Delta_sym = -0.0453 nats`.

This controlled study tests on the exact same frozen `relay-contextual-audit-v2` split (`9cf08655...`):
  1. Zero-shot causal sweep (`L12, L18, L24`): `oracle_text` last-token state -> center by `mu_tr`
     (train-only, zero held-out leak) -> leak-free `W_lex` (strict SVD Orthogonal Procrustes on
     matched BPE words disjoint from all held-out words) -> 30L `SmolLM2-135M`.
  2. Arm `K1` (5 seeds `6101..6105`, primary): `ResidualSiLUBridge` warm-started from `W_lex`,
     reading 1 centered `oracle_L24` state, trained 8 ep on 64 train items through 30L `SmolLM2-135M`.
  3. Arm `K2` (5 seeds `6101..6105`, secondary): 2 continuous slots `[c(L18), c(L24)]` fed through
     a shared `W_lex`-warmstarted relay to test multi-layer contextual bandwidth vs `K1`.
  4. Fair `B3` text references (`B0` oracle, `B3-Top1` exact Qwen match + slot insert, `B3-Blind4`).

Pre-registered confirmatory hypotheses (Holm-adjusted sign-flip p < 0.05, 10k stratified boot):
  - H1: `Delta_sym(K1) > 0.20 nats`
  - H2: `Delta_sym(K1) - Delta_sym(zero_shot_raw_L24) > 0.20 nats` (paired gain over uncentered raw)
  - H3: `drop_slot(K1) > 0.10 nats` AND co-primary `drop_slot - drop_ctrl > 0`
  - H4: `Delta_sym(K2) - Delta_sym(K1) > 0.05 nats` (honest test of K=2 vs K=1)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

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

JKO_REPO = _sibling_repo("NEURALESE_JKO_DIR", "jko-neuralese", "https://github.com/song-nguyet/jko-neuralese.git")
JKO_PY = JKO_REPO / "python"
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
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402
from train_cross_family_safetensors_bridge import ResidualSiLUBridge, l2_norm  # noqa: E402
from train_qwen_to_smollm2_30layer_relay import CrossFamily30LayerRelay  # noqa: E402
from train_smollm2_30layer_latent_cot import forward_and_backward_30layers  # noqa: E402

ORACLE_CACHE_NPZ = TMP_ROOT / "causal_relay_02_cache" / "qwen_oracle_caps.npz"
CTX_META_JSON = TMP_ROOT / "causal_relay_02_cache" / "qwen_ctx_meta.json"
BRIDGE_CACHE_DIR = TMP_ROOT / "cross_family_safetensors_v2"
SEEDS = [6101, 6102, 6103, 6104, 6105]
THRESHOLDS = {"H1": 0.20, "H2": 0.20, "H3": 0.10, "H4": 0.05}


def build_leak_free_w_lex(split: Mapping[str, Any]) -> Tuple[np.ndarray, int]:
    """Strict SVD Orthogonal Procrustes fitted on matched BPE words disjoint from ALL held-out words."""
    matched = json.loads((BRIDGE_CACHE_DIR / "matched3_16384.json").read_text(encoding="utf-8"))
    q_all = np.load(BRIDGE_CACHE_DIR / "qwen25_05b_emb_16384.npy").astype(np.float64)
    s_all = np.load(BRIDGE_CACHE_DIR / "smollm2_135m_emb_16384.npy").astype(np.float64)
    excluded = set()
    for t in split["heldout_tasks"]:
        for k in ("content_anchor", "target", "alt_target"):
            excluded.add(t[k].strip().lower())
    clean_rows = [m for m in matched if m[0].strip().lower() not in excluded]
    Q = l2_norm(q_all[[m[1] for m in clean_rows]])
    S = l2_norm(s_all[[m[3] for m in clean_rows]])
    W_lex = orth_procrustes(Q, S)  # [896, 576], W^T W = I_576
    return W_lex, len(clean_rows)


def unit_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return (X / n).astype(np.float32)


def eval_zero_shot_layer(
    engine: SmolLM2Full30LayerEngine,
    heldout_items: Sequence[dict],
    partner_map: Mapping[str, str],
    X_ho: np.ndarray,
    mu: np.ndarray,
    W_lex: np.ndarray,
    native_smol_norm: float,
) -> Dict[str, Any]:
    Z = unit_rows((X_ho.astype(np.float64) - mu) @ W_lex.astype(np.float64)) * np.float32(native_smol_norm)
    slots = {it["id"]: Z[i] for i, it in enumerate(heldout_items)}
    id_to_item = {it["id"]: it for it in heldout_items}
    lp_g, lp_d = {}, {}
    for it in heldout_items:
        iid = it["id"]
        pid = partner_map[iid]
        lp_g[iid] = log_softmax_f64(forward_hooked(engine, np.concatenate([it["pfx_emb"], slots[iid][None, :], it["sfx_emb"]], axis=0))[0])
        lp_d[iid] = log_softmax_f64(forward_hooked(engine, np.concatenate([it["pfx_emb"], slots[pid][None, :], it["sfx_emb"]], axis=0))[0])
    d_sym = []
    pair_ok = 0
    sw = 0
    for it in heldout_items:
        iid, pid = it["id"], partner_map[it["id"]]
        yi, yp = it["target_id"], id_to_item[pid]["target_id"]
        d_sym.append(symmetric_swap_contrast(lp_g[iid][yi], lp_d[iid][yi], lp_g[pid][yp], lp_d[pid][yp]))
        pair_ok += int(lp_g[iid][yi] > lp_g[iid][yp])
        sw += int(int(np.argmax(lp_g[iid])) != int(np.argmax(lp_d[iid])))
    st = eval_logits_stats([lp_g[it["id"]] for it in heldout_items], [it["target_id"] for it in heldout_items])
    return {
        **st,
        "delta_sym": d_sym,
        "delta_sym_mean": round(float(np.mean(d_sym)), 6),
        "binary_pair_acc_pct": round(pair_ok * 100.0 / len(heldout_items), 4),
        "answer_switch_rate_pct": round(sw * 100.0 / len(heldout_items), 4),
    }


def train_and_eval_arm(
    engine: SmolLM2Full30LayerEngine,
    W_lex: np.ndarray,
    native_smol_norm: float,
    train_items: Sequence[dict],
    heldout_items: Sequence[dict],
    partner_map: Mapping[str, str],
    X_tr_24: np.ndarray,
    X_ho_24: np.ndarray,
    X_tr_18: np.ndarray,
    X_ho_18: np.ndarray,
    arm: str,
    seed: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    assert arm in ("K1", "K2")
    # Strict train-only centering (zero held-out leakage!)
    X_tr_24u = unit_rows(X_tr_24 - X_tr_24.mean(0, keepdims=True))
    X_ho_24u = unit_rows(X_ho_24 - X_tr_24.mean(0, keepdims=True))
    X_tr_18u = unit_rows(X_tr_18 - X_tr_18.mean(0, keepdims=True))
    X_ho_18u = unit_rows(X_ho_18 - X_tr_18.mean(0, keepdims=True))

    br_seed = derive_stream_seed(seed, 101 if arm == "K1" else 201)
    rng_tr = derive_stream_rng(seed, 103 if arm == "K1" else 203)
    # Warm-start directly with leak-free W_lex (3,900+ disjoint BPE word pairs!)
    bridge = ResidualSiLUBridge(W_lex.astype(np.float64), hidden_dim=256, seed=br_seed)
    relay = CrossFamily30LayerRelay(bridge, base_norm=native_smol_norm)

    epoch_nll: List[float] = []
    for ep in range(8):
        order = rng_tr.permutation(len(train_items))
        lr_ep = 0.020 * (0.86 ** ep)
        ep_losses = []
        for b_start in range(0, len(train_items), 8):
            b_ids = order[b_start : b_start + 8]
            grads_acc = {k: np.zeros_like(getattr(relay, k)) for k in relay.names}
            for idx in b_ids:
                ii = int(idx)
                it = train_items[ii]
                if arm == "K1":
                    c24, r24 = relay.forward(X_tr_24u[ii])
                    seq = np.concatenate([it["pfx_emb"], c24[None, :], it["sfx_emb"]], axis=0)
                    nll_val, _, d_seq = forward_and_backward_30layers(engine, seq, it["target_id"])
                    g_item = relay.grad_single(d_seq[it["s_pos"]], r24)
                else:
                    c18, r18 = relay.forward(X_tr_18u[ii])
                    c24, r24 = relay.forward(X_tr_24u[ii])
                    seq = np.concatenate([it["pfx_emb"], c18[None, :], c24[None, :], it["sfx_emb"]], axis=0)
                    nll_val, _, d_seq = forward_and_backward_30layers(engine, seq, it["target_id"])
                    g18 = relay.grad_single(d_seq[it["s_pos"]], r18)
                    g24 = relay.grad_single(d_seq[it["s_pos"] + 1], r24)
                    g_item = {k: 0.5 * (g18[k] + g24[k]) for k in relay.names}
                ep_losses.append(float(nll_val))
                for k in relay.names:
                    grads_acc[k] += g_item[k] / float(len(b_ids))
            relay.step_adamw(grads_acc, lr=lr_ep)
        epoch_nll.append(round(float(np.mean(ep_losses)), 6))
        if ep in (0, 3, 7):
            print(f"    [seed {seed} {arm}] ep {ep + 1}/8 NLL={epoch_nll[-1]:.3f} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Encode held-out slots
    s24 = {it["id"]: relay.forward(X_ho_24u[i])[0] for i, it in enumerate(heldout_items)}
    s18 = {it["id"]: relay.forward(X_ho_18u[i])[0] for i, it in enumerate(heldout_items)} if arm == "K2" else {}
    id_to_item = {it["id"]: it for it in heldout_items}
    zero_v = np.zeros((engine.hidden_size,), dtype=np.float32)

    def make_seq(it: dict, slot_id: str | None) -> np.ndarray:
        if slot_id is None:
            blk = zero_v[None, :] if arm == "K1" else np.zeros((2, engine.hidden_size), dtype=np.float32)
        elif arm == "K1":
            blk = s24[slot_id][None, :]
        else:
            blk = np.stack([s18[slot_id], s24[slot_id]], axis=0)
        return np.concatenate([it["pfx_emb"], blk, it["sfx_emb"]], axis=0)

    lp_g, lp_d, lp_z = {}, {}, {}
    lp_g_ms, lp_d_ms, lp_g_mc, lp_d_mc = {}, {}, {}, {}
    dual_hits_gv = dual_hits_both = dual_tot = 0

    for it in heldout_items:
        iid, pid = it["id"], partner_map[it["id"]]
        lp_g[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, iid))[0])
        lp_d[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, pid))[0])
        lp_z[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, None))[0])

        s_pos = it["s_pos"]
        n_slot = 1 if arm == "K1" else 2
        seq_len = it["pfx_emb"].shape[0] + n_slot + it["sfx_emb"].shape[0]
        m_slot = {l: [(seq_len - 1, s_pos + off) for off in range(n_slot)] for l in range(30)}
        ctrl_k = [max(0, s_pos // 2) + off for off in range(n_slot) if max(0, s_pos // 2) + off < s_pos]
        if not ctrl_k:
            ctrl_k = [0]
        m_ctrl = {l: [(seq_len - 1, ck) for ck in ctrl_k] for l in range(30)}
        lp_g_ms[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, iid), attn_knockout=m_slot)[0])
        lp_d_ms[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, pid), attn_knockout=m_slot)[0])
        lp_g_mc[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, iid), attn_knockout=m_ctrl)[0])
        lp_d_mc[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, pid), attn_knockout=m_ctrl)[0])

        if it["family"] == "role_binding":
            blk = s24[iid][None, :] if arm == "K1" else np.stack([s18[iid], s24[iid]], axis=0)
            g_seq = np.concatenate([it["dual_giver_pfx"], blk, it["dual_giver_sfx"]], axis=0)
            lp_gv = log_softmax_f64(forward_hooked(engine, g_seq)[0])
            hg = int(lp_gv[it["dual_giver_id"]] > lp_gv[it["target_id"]])
            hr = int(lp_g[iid][it["target_id"]] > lp_g[iid][it["alt_target_id"]])
            dual_hits_gv += hg
            dual_hits_both += int(hg and hr)
            dual_tot += 1

    d_sym, dr_slot, dr_ctrl, spec_diff, g_logp = [], [], [], [], []
    sw = pair_ok = 0
    for it in heldout_items:
        iid, pid = it["id"], partner_map[it["id"]]
        yi, yp = it["target_id"], id_to_item[pid]["target_id"]
        ds = symmetric_swap_contrast(lp_g[iid][yi], lp_d[iid][yi], lp_g[pid][yp], lp_d[pid][yp])
        d_sym.append(ds)
        g_logp.append(float(lp_g[iid][yi]))
        ds_ms = symmetric_swap_contrast(lp_g_ms[iid][yi], lp_d_ms[iid][yi], lp_g_ms[pid][yp], lp_d_ms[pid][yp])
        ds_mc = symmetric_swap_contrast(lp_g_mc[iid][yi], lp_d_mc[iid][yi], lp_g_mc[pid][yp], lp_d_mc[pid][yp])
        dr_slot.append(ds - ds_ms)
        dr_ctrl.append(ds - ds_mc)
        spec_diff.append((ds - ds_ms) - (ds - ds_mc))
        sw += int(int(np.argmax(lp_g[iid])) != int(np.argmax(lp_d[iid])))
        pair_ok += int(lp_g[iid][yi] > lp_g[iid][yp])

    gs = eval_logits_stats([lp_g[it["id"]] for it in heldout_items], [it["target_id"] for it in heldout_items])
    ds_st = eval_logits_stats([lp_d[it["id"]] for it in heldout_items], [it["target_id"] for it in heldout_items])
    zs = eval_logits_stats([lp_z[it["id"]] for it in heldout_items], [it["target_id"] for it in heldout_items])
    return {
        "arm": arm,
        "seed": seed,
        "epoch_nll": epoch_nll,
        "gold_stats": gs,
        "donor_stats": ds_st,
        "zero_stats": zs,
        "binary_pair_acc_pct": round(pair_ok * 100.0 / len(heldout_items), 4),
        "answer_switch_rate_pct": round(sw * 100.0 / len(heldout_items), 4),
        "delta_sym": d_sym,
        "drop_slot": dr_slot,
        "drop_ctrl": dr_ctrl,
        "spec_diff": spec_diff,
        "gold_target_logp": g_logp,
        "dual_role": {
            "count": dual_tot,
            "giver_gt_receiver_pct": round(dual_hits_gv * 100.0 / max(1, dual_tot), 4),
            "both_roles_simultaneous_pct": round(dual_hits_both * 100.0 / max(1, dual_tot), 4),
        },
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def render_chart_03(rep: dict, out_png: Path) -> str:
    W, H = 1480, 860
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    d.text((28, 14), "CAUSAL-RELAY-03 — ANSWER-CUE + CENTERED + W_LEX (K=1 vs K=2, 24L QWEN2.5 -> 30L SMOLLM2)", fill=(238, 244, 255), font=fb(20))
    d.text((28, 42), "Split: relay-contextual-audit-v2 (64 held-out / 32 minimal pairs, 5 seeds 6101..6105) | Compare vs C25 (-0.045 nats) | Internal self-reported; external repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: Confirmatory H1-H4
    d.rounded_rectangle([24, 70, 740, 440], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): Seed-t 95% CI & Boot CI", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 delta_sym(K1) (thr 0.20)", "H1_K1_delta_sym", 0.20, rep["hypotheses"]["H1"]["supported"]),
        ("H2 K1 - raw_L24 (thr 0.20)", "H2_K1_minus_raw_L24", 0.20, rep["hypotheses"]["H2"]["supported"]),
        ("H3 drop_slot(K1) (thr 0.10)", "H3_K1_drop_slot", 0.10, rep["hypotheses"]["H3"]["supported"]),
        ("H3 drop_slot - ctrl (>0)", "H3_K1_spec_diff", 0.0, rep["hypotheses"]["H3"]["co_primary_specificity_ok"]),
        ("H4 K2 - K1 (thr 0.05)", "H4_K2_minus_K1", 0.05, rep["hypotheses"]["H4"]["supported"]),
        ("Exp delta_sym(K2)", "EXP_K2_delta_sym", None, None),
    ]
    vals = [0.0, 0.25]
    for _, k, thr, _ in rows:
        sc, bc = aggs[k]["seed_t_ci95"], aggs[k]["item_bootstrap_ci95"]
        vals.extend([sc["low"], sc["high"], bc["low"], bc["high"]])
        if thr is not None:
            vals.append(thr)
    vmin, vmax = min(-0.3, min(vals) * 1.15), max(0.5, max(vals) * 1.15)
    x0, x1 = 248, 706
    mx_fn = lambda v: x0 + int((v - vmin) / max(1e-9, vmax - vmin) * (x1 - x0))  # noqa: E731
    d.line([mx_fn(0.0), 118, mx_fn(0.0), 406], fill=(100, 116, 139), width=2)
    for i, (lbl, k, thr, ok) in enumerate(rows):
        y = 140 + i * 44
        sc, bc = aggs[k]["seed_t_ci95"], aggs[k]["item_bootstrap_ci95"]
        col = (148, 163, 184) if ok is None else ((52, 211, 153) if ok else (248, 113, 113))
        d.text((38, y - 7), lbl, fill=(224, 235, 255), font=fm)
        if thr is not None:
            tx = mx_fn(thr)
            d.line([tx, y - 14, tx, y + 14], fill=(251, 191, 36), width=2)
        d.line([mx_fn(sc["low"]), y, mx_fn(sc["high"]), y], fill=col, width=4)
        d.line([mx_fn(bc["low"]), y - 7, mx_fn(bc["low"]), y + 7], fill=(56, 189, 248), width=2)
        d.line([mx_fn(bc["high"]), y - 7, mx_fn(bc["high"]), y + 7], fill=(56, 189, 248), width=2)
        d.ellipse([mx_fn(sc["mean"]) - 5, y - 5, mx_fn(sc["mean"]) + 5, y + 5], fill=col)
        txt = f"{sc['mean']:+.3f} [{sc['low']:+.3f},{sc['high']:+.3f}]"
        tx_lbl = mx_fn(sc["high"]) + 8 if mx_fn(sc["high"]) < 520 else max(x0 + 6, mx_fn(bc["low"]) - 180)
        d.text((tx_lbl, y + 10), txt, fill=(180, 200, 230), font=fm)
    d.text((40, 414), "green=pass  red=fail  grey=exploratory  yellow=threshold  blue ticks=boot CI", fill=(143, 165, 212), font=fm)

    # Panel 2: Pair Accuracy & Top-1/Top-5
    d.rounded_rectangle([762, 70, 1456, 440], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((780, 84), "2. Pair Accuracy / Top-1 / Top-5 (64 held-out, %)", fill=(56, 189, 248), font=fb(14))
    zs = rep["zero_shot_wlex"]
    sm = rep["arm_summary_5seed"]
    bs = rep["reference_baselines"]
    bars = [
        ("B0 0-hop oracle text", bs["B0_top1_pct"], bs["B0_top5_pct"], (148, 163, 184)),
        ("C25 blind '.' L24 (ref)", 0.0, 0.94, (248, 113, 113)),
        ("0-shot raw W_lex L24", zs["raw_L24"]["top1_pct"], zs["raw_L24"]["top5_pct"], (251, 191, 36)),
        ("0-shot ctr W_lex L12", zs["ctr_L12"]["top1_pct"], zs["ctr_L12"]["top5_pct"], (14, 165, 233)),
        ("0-shot ctr W_lex L18", zs["ctr_L18"]["top1_pct"], zs["ctr_L18"]["top5_pct"], (167, 139, 250)),
        ("0-shot ctr W_lex L24", zs["ctr_L24"]["top1_pct"], zs["ctr_L24"]["top5_pct"], (56, 189, 248)),
        ("K1 L24 ctr+W_lex (5s)", sm["K1"]["top1_pct"]["mean"], sm["K1"]["top5_pct"]["mean"], (52, 211, 153)),
        ("K2 L18+L24 ctr+W_lex (5s)", sm["K2"]["top1_pct"]["mean"], sm["K2"]["top5_pct"]["mean"], (16, 185, 129)),
    ]
    for i, (lbl, t1, t5, col) in enumerate(bars):
        y = 116 + i * 38
        d.text((780, y), f"{lbl:<26} T1={t1:5.1f}% T5={t5:5.1f}%", fill=(224, 235, 255), font=fm)
        d.rounded_rectangle([1145, y + 2, 1145 + max(2, int(t1 * 2.8)), y + 11], radius=2, fill=col)
        d.rounded_rectangle([1145, y + 13, 1145 + max(2, int(t5 * 2.8)), y + 20], radius=2, fill=(56, 189, 248))

    # Panel 3: Per-family K1 vs K2 vs 0-shot ctr L24 delta_sym
    d.rounded_rectangle([24, 460, 740, 836], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 474), "3. Per-Family Causal Swap: delta_sym (K1 vs K2 vs raw L24, nats)", fill=(167, 139, 250), font=fb(14))
    f_k1 = aggs["H1_K1_delta_sym"]["per_family_means"]
    f_k2 = aggs["EXP_K2_delta_sym"]["per_family_means"]
    f_rw = aggs["REF_raw_L24_delta_sym"]["per_family_means"]
    fmax = max(0.5, max(max(f_k1.values()), max(f_k2.values()), max(f_rw.values()), 0.5) * 1.15)
    for i, fm_name in enumerate(FAMILIES):
        y = 530 + i * 72
        d.text((42, y - 6), fm_name, fill=(224, 235, 255), font=fm)
        for j, (tag, val, col) in enumerate((("K1", f_k1[fm_name], (52, 211, 153)), ("K2", f_k2[fm_name], (167, 139, 250)), ("raw", f_rw[fm_name], (248, 113, 113)))):
            by = y + 12 + j * 16
            bw = max(2, int(max(0.0, val) / fmax * 460))
            d.rounded_rectangle([195, by, 195 + bw, by + 11], radius=2, fill=col)
            d.text((662, by - 2), f"{tag} {val:+.2f}", fill=col, font=fm)

    # Panel 4: Summary table (pair_acc, switch_rate, dual_role, C25 delta)
    d.rounded_rectangle([762, 460, 1456, 836], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((780, 474), "4. Controlled Progression: C25 Blind -> Zero-Shot -> K1/K2 Relay", fill=(251, 191, 36), font=fb(14))
    lines = [
        f"C25 blind '.' L24 (ref) : d_sym = -0.045 nats | pair_acc =  50.3% | T1 =  0.0%",
        f"0-shot raw W_lex L24    : d_sym = {zs['raw_L24']['delta_sym_mean']:+.3f} nats | pair_acc = {zs['raw_L24']['binary_pair_acc_pct']:5.1f}% | T1 = {zs['raw_L24']['top1_pct']:4.1f}%",
        f"0-shot ctr W_lex L12    : d_sym = {zs['ctr_L12']['delta_sym_mean']:+.3f} nats | pair_acc = {zs['ctr_L12']['binary_pair_acc_pct']:5.1f}% | T1 = {zs['ctr_L12']['top1_pct']:4.1f}%",
        f"0-shot ctr W_lex L18    : d_sym = {zs['ctr_L18']['delta_sym_mean']:+.3f} nats | pair_acc = {zs['ctr_L18']['binary_pair_acc_pct']:5.1f}% | T1 = {zs['ctr_L18']['top1_pct']:4.1f}%",
        f"0-shot ctr W_lex L24    : d_sym = {zs['ctr_L24']['delta_sym_mean']:+.3f} nats | pair_acc = {zs['ctr_L24']['binary_pair_acc_pct']:5.1f}% | T1 = {zs['ctr_L24']['top1_pct']:4.1f}%",
        f"K1 L24 ctr+W_lex (5s)   : d_sym = {aggs['H1_K1_delta_sym']['seed_t_ci95']['mean']:+.3f} nats | pair_acc = {sm['K1']['binary_pair_acc_pct']['mean']:5.1f}% | sw = {sm['K1']['answer_switch_rate_pct']['mean']:4.1f}%",
        f"K2 L18+24 ctr+W_lex (5s): d_sym = {aggs['EXP_K2_delta_sym']['seed_t_ci95']['mean']:+.3f} nats | pair_acc = {sm['K2']['binary_pair_acc_pct']['mean']:5.1f}% | sw = {sm['K2']['answer_switch_rate_pct']['mean']:4.1f}%",
        "",
        f"Dual-role (16 items, SAME vector(s)):",
        f"  K1 both roles = {sm['K1']['dual_role_both_pct']['mean']:.1f}% | K2 both roles = {sm['K2']['dual_role_both_pct']['mean']:.1f}%",
        f"Qwen2.5-0.5B base exact match (oracle_text): {bs['qwen_exact_match_pct']:.2f}%",
    ]
    for i, ln in enumerate(lines):
        d.text((782, 522 + i * 27), ln, fill=(224, 235, 255) if i < 7 else (56, 189, 248), font=fm)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG", optimize=True)
    return file_sha256(out_png)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CAUSAL-RELAY-03 answer-cue contextual relay audit")
    p.add_argument("--seed-dir", type=Path, required=True)
    p.add_argument("--only-seed", type=int, default=None)
    p.add_argument("--aggregate-only", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    sp_path = SPLITS_DIR / "relay_contextual_audit_v2.json"
    split = json.loads(sp_path.read_text(encoding="utf-8"))
    canon_sha = canonical_json_sha256(split)
    if canon_sha != EXPECTED_SPLIT_SHA:
        raise RuntimeError(f"Split SHA mismatch: {canon_sha}")
    if not ORACLE_CACHE_NPZ.exists():
        raise FileNotFoundError(f"Missing {ORACLE_CACHE_NPZ}")

    caps = np.load(ORACLE_CACHE_NPZ)
    qmeta = json.loads(CTX_META_JSON.read_text(encoding="utf-8"))
    W_lex, n_lex_rows = build_leak_free_w_lex(split)
    tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    engine = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    native_smol_norm = float(np.median(np.linalg.norm(engine.embed_tokens[:16384].astype(np.float64), axis=1)))

    def compile_items(raw_list: Sequence[Mapping[str, Any]]) -> List[dict]:
        out = []
        for t in raw_list:
            pfx_ids = tok.encode(t["receiver_prefix"])
            sfx_ids = tok.encode(t["receiver_bridge"])
            item = {
                "id": t["id"], "family": t["family"],
                "target_id": int(tok.encode(" " + t["target"])[0]),
                "alt_target_id": int(tok.encode(" " + t["alt_target"])[0]),
                "s_pos": len(pfx_ids),
                "pfx_emb": engine.embed_tokens[pfx_ids].astype(np.float32),
                "sfx_emb": engine.embed_tokens[sfx_ids].astype(np.float32),
                "oracle_emb": engine.embed_tokens[tok.encode(t["oracle_text"])].astype(np.float32),
            }
            if t["family"] == "role_binding":
                item["dual_giver_pfx"] = engine.embed_tokens[tok.encode(t["dual_giver_prefix"])].astype(np.float32)
                item["dual_giver_sfx"] = engine.embed_tokens[tok.encode(t["dual_giver_bridge"])].astype(np.float32)
                item["dual_giver_id"] = int(tok.encode(" " + t["dual_giver_target"])[0])
            out.append(item)
        return out

    train_items = compile_items(split["train_tasks"])
    heldout_items = compile_items(split["heldout_tasks"])
    partner_map: Dict[str, str] = {}
    for a, b in split["heldout_pairs"]:
        partner_map[a] = b
        partner_map[b] = a

    args.seed_dir.mkdir(parents=True, exist_ok=True)
    if args.only_seed is not None:
        sd = int(args.only_seed)
        if sd not in SEEDS:
            raise ValueError(f"Seed {sd} not in {SEEDS}")
        for arm in ("K1", "K2"):
            ck = args.seed_dir / f"seed_{sd}_{arm}.json"
            if ck.exists():
                print(f"[seed {sd} {arm}] loaded existing {ck.name}", flush=True)
                continue
            print(f"[seed {sd} {arm}] training 8 ep (W_lex warmstart, {n_lex_rows} leak-free words)...", flush=True)
            res = train_and_eval_arm(
                engine, W_lex, native_smol_norm, train_items, heldout_items, partner_map,
                caps["tr_L24"], caps["ho_L24"], caps["tr_L18"], caps["ho_L18"], arm, sd,
            )
            tmp = ck.with_suffix(".json.tmp")
            write_strict_json(tmp, res)
            tmp.replace(ck)
            print(
                f"  [seed {sd} {arm}] done ({res['wall_seconds']}s): "
                f"T1={res['gold_stats']['top1_pct']:.1f}% T5={res['gold_stats']['top5_pct']:.1f}% "
                f"d_sym={np.mean(res['delta_sym']):+.3f} KO={np.mean(res['drop_slot']):+.3f} "
                f"pair={res['binary_pair_acc_pct']:.1f}% dual={res['dual_role']['both_roles_simultaneous_pct']:.1f}%",
                flush=True,
            )
        return 0

    if not args.aggregate_only:
        raise ValueError("Pass --only-seed <seed> or --aggregate-only")

    print("[Stage 6] Zero-shot W_lex sweep (raw & centered, L12/L18/L24) + B0 ref...", flush=True)
    b0_lg = [forward_hooked(engine, it["oracle_emb"])[0] for it in heldout_items]
    b0 = eval_logits_stats(b0_lg, [it["target_id"] for it in heldout_items])
    zs_raw_24 = eval_zero_shot_layer(engine, heldout_items, partner_map, caps["ho_L24"], np.zeros((1, 896)), W_lex, native_smol_norm)
    zs_ctr_12 = eval_zero_shot_layer(engine, heldout_items, partner_map, caps["ho_L12"], caps["tr_L12"].astype(np.float64).mean(0, keepdims=True), W_lex, native_smol_norm)
    zs_ctr_18 = eval_zero_shot_layer(engine, heldout_items, partner_map, caps["ho_L18"], caps["tr_L18"].astype(np.float64).mean(0, keepdims=True), W_lex, native_smol_norm)
    zs_ctr_24 = eval_zero_shot_layer(engine, heldout_items, partner_map, caps["ho_L24"], caps["tr_L24"].astype(np.float64).mean(0, keepdims=True), W_lex, native_smol_norm)

    k1_recs = [json.loads((args.seed_dir / f"seed_{sd}_K1.json").read_text(encoding="utf-8")) for sd in SEEDS]
    k2_recs = [json.loads((args.seed_dir / f"seed_{sd}_K2.json").read_text(encoding="utf-8")) for sd in SEEDS]
    item_fams = [it["family"] for it in heldout_items]

    eff_mats = {
        "H1_K1_delta_sym": [r["delta_sym"] for r in k1_recs],
        "H2_K1_minus_raw_L24": [[a - b for a, b in zip(r["delta_sym"], zs_raw_24["delta_sym"])] for r in k1_recs],
        "H3_K1_drop_slot": [r["drop_slot"] for r in k1_recs],
        "H3_K1_drop_ctrl": [r["drop_ctrl"] for r in k1_recs],
        "H3_K1_spec_diff": [r["spec_diff"] for r in k1_recs],
        "H4_K2_minus_K1": [[b - a for a, b in zip(r1["delta_sym"], r2["delta_sym"])] for r1, r2 in zip(k1_recs, k2_recs)],
        "EXP_K2_delta_sym": [r["delta_sym"] for r in k2_recs],
        "EXP_K2_drop_slot": [r["drop_slot"] for r in k2_recs],
        "REF_raw_L24_delta_sym": [zs_raw_24["delta_sym"]] * 5,
    }
    holm_keys = ["H1_K1_delta_sym", "H2_K1_minus_raw_L24", "H3_K1_drop_slot", "H4_K2_minus_K1"]
    aggregates: Dict[str, Any] = {}
    raw_ps: Dict[str, float] = {}
    for e_idx, (k, mat) in enumerate(eff_mats.items()):
        s_means = [float(np.mean(row)) for row in mat]
        item_avg = np.mean(np.asarray(mat, dtype=np.float64), axis=0).tolist()
        sci = student_t_ci95(s_means)
        bci = stratified_bootstrap_ci95_fams(item_avg, item_fams, effect_index=100 + e_idx, n_resamples=10_000)
        fam_means = {f: round(float(np.mean([v for v, fm in zip(item_avg, item_fams) if fm == f])), 6) for f in FAMILIES}
        ent: Dict[str, Any] = {
            "seed_means": s_means, "seed_t_ci95": sci, "item_bootstrap_ci95": bci,
            "per_family_means": fam_means, "positive_seeds": int(sum(1 for x in s_means if x > 0.0)),
        }
        if k in holm_keys:
            sf = sign_flip_pvalue(item_avg, hypothesis_index=20 + holm_keys.index(k), n_draws=20_000)
            ent["sign_flip"] = sf
            raw_ps[k] = sf["p_value"]
        aggregates[k] = ent
    for k, hp in zip(holm_keys, holm_adjust([raw_ps[k] for k in holm_keys])):
        aggregates[k]["holm_p_value"] = float(hp)

    h1 = evaluate_decision_rule(aggregates["H1_K1_delta_sym"]["seed_means"], aggregates["H1_K1_delta_sym"]["seed_t_ci95"], aggregates["H1_K1_delta_sym"]["item_bootstrap_ci95"], THRESHOLDS["H1"], aggregates["H1_K1_delta_sym"]["holm_p_value"])
    h2 = evaluate_decision_rule(aggregates["H2_K1_minus_raw_L24"]["seed_means"], aggregates["H2_K1_minus_raw_L24"]["seed_t_ci95"], aggregates["H2_K1_minus_raw_L24"]["item_bootstrap_ci95"], THRESHOLDS["H2"], aggregates["H2_K1_minus_raw_L24"]["holm_p_value"])
    h3p = evaluate_decision_rule(aggregates["H3_K1_drop_slot"]["seed_means"], aggregates["H3_K1_drop_slot"]["seed_t_ci95"], aggregates["H3_K1_drop_slot"]["item_bootstrap_ci95"], THRESHOLDS["H3"], aggregates["H3_K1_drop_slot"]["holm_p_value"])
    h3_spec_ok = (
        aggregates["H3_K1_spec_diff"]["seed_t_ci95"]["low"] > 0.0
        and aggregates["H3_K1_spec_diff"]["item_bootstrap_ci95"]["low"] > 0.0
        and aggregates["H3_K1_spec_diff"]["positive_seeds"] >= 4
    )
    h3 = {**h3p, "co_primary_specificity_ok": bool(h3_spec_ok), "supported": bool(h3p["supported"] and h3_spec_ok),
          "failed_criteria": list(h3p["failed_criteria"]) + ([] if h3_spec_ok else ["co_primary_slot_specificity_diff"])}
    h4 = evaluate_decision_rule(aggregates["H4_K2_minus_K1"]["seed_means"], aggregates["H4_K2_minus_K1"]["seed_t_ci95"], aggregates["H4_K2_minus_K1"]["item_bootstrap_ci95"], THRESHOLDS["H4"], aggregates["H4_K2_minus_K1"]["holm_p_value"])

    arm_summary = {}
    for nm, recs in (("K1", k1_recs), ("K2", k2_recs)):
        arm_summary[nm] = {
            "top1_pct": student_t_ci95([r["gold_stats"]["top1_pct"] for r in recs]),
            "top5_pct": student_t_ci95([r["gold_stats"]["top5_pct"] for r in recs]),
            "mean_target_logp": student_t_ci95([r["gold_stats"]["mean_target_logp"] for r in recs]),
            "donor_top1_pct": student_t_ci95([r["donor_stats"]["top1_pct"] for r in recs]),
            "zero_top1_pct": student_t_ci95([r["zero_stats"]["top1_pct"] for r in recs]),
            "binary_pair_acc_pct": student_t_ci95([r["binary_pair_acc_pct"] for r in recs]),
            "answer_switch_rate_pct": student_t_ci95([r["answer_switch_rate_pct"] for r in recs]),
            "dual_role_giver_pct": student_t_ci95([r["dual_role"]["giver_gt_receiver_pct"] for r in recs]),
            "dual_role_both_pct": student_t_ci95([r["dual_role"]["both_roles_simultaneous_pct"] for r in recs]),
        }

    def trim_zs(z: dict) -> dict:
        return {k: v for k, v in z.items() if k != "delta_sym"}

    report = {
        "schema": "causal-relay-audit/3.0",
        "study_id": "CAUSAL-RELAY-03",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(sum(float(r["wall_seconds"]) for r in k1_recs + k2_recs), 2),
        "evidence_class": "internal_self_reported",
        "split": {"split_id": split["split_id"], "canonical_sha256": canon_sha, "w_lex_clean_rows": n_lex_rows, "seeds": SEEDS, "thresholds_nats": THRESHOLDS},
        "reference_baselines": {
            "B0_top1_pct": b0["top1_pct"], "B0_top5_pct": b0["top5_pct"], "B0_logp": b0["mean_target_logp"],
            "qwen_exact_match_pct": qmeta["b3_top1_exact_match_pct"],
            "C25_blind_L24_delta_sym_nats": -0.045262,
        },
        "zero_shot_wlex": {
            "raw_L24": trim_zs(zs_raw_24),
            "ctr_L12": trim_zs(zs_ctr_12),
            "ctr_L18": trim_zs(zs_ctr_18),
            "ctr_L24": trim_zs(zs_ctr_24),
        },
        "arm_summary_5seed": arm_summary,
        "aggregates": aggregates,
        "hypotheses": {"H1": h1, "H2": h2, "H3": h3, "H4": h4},
        "limitations": [
            "Sender state is extracted at the answer-cue position (`oracle_text`, same tokens seen by Qwen for B3-Top1), NOT at blind `.` as in C25 — so this tests answer-aligned contextual transport, not blind-summary compression.",
            "Single model pair (Qwen2.5-0.5B base -> SmolLM2-135M), 64 held-out minimal pairs on 4 synthetic template families (train/held-out lexical items disjoint; templates shared).",
            "W_lex is fitted on matched lexical words strictly excluding all held-out content/target/alt words; centering mean mu_tr is computed from train_tasks only (no held-out leak).",
            "Author-run, self-reported; external independent reproductions remain 0.",
        ],
        "artifacts": {"command": "python3 bench/run_causal_relay03.py --seed-dir <dir> ...", "report_path": "bench/causal_relay_03_report.json", "figure_path": "assets/causal_relay_03.png"},
    }
    fig_path = ASSETS_DIR / "causal_relay_03.png"
    report["artifacts"]["figure_sha256"] = render_chart_03(report, fig_path)
    rep_path = BENCH_DIR / "causal_relay_03_report.json"
    rep_sha = write_strict_json(rep_path, report)
    print(json.dumps({
        "done": True,
        "report_sha256": rep_sha,
        "figure_sha256": report["artifacts"]["figure_sha256"],
        "runtime_seconds": report["runtime_seconds"],
        "hypotheses": {
            k: {"supported": report["hypotheses"][k]["supported"], "mean": round(aggregates[mk]["seed_t_ci95"]["mean"], 4), "failed": report["hypotheses"][k]["failed_criteria"]}
            for k, mk in (("H1", "H1_K1_delta_sym"), ("H2", "H2_K1_minus_raw_L24"), ("H3", "H3_K1_drop_slot"), ("H4", "H4_K2_minus_K1"))
        },
        "K1_T1_T5_pair": (round(arm_summary["K1"]["top1_pct"]["mean"], 2), round(arm_summary["K1"]["top5_pct"]["mean"], 2), round(arm_summary["K1"]["binary_pair_acc_pct"]["mean"], 2)),
        "K2_T1_T5_pair": (round(arm_summary["K2"]["top1_pct"]["mean"], 2), round(arm_summary["K2"]["top5_pct"]["mean"], 2), round(arm_summary["K2"]["binary_pair_acc_pct"]["mean"], 2)),
        "zs_ctr_L24_T1_T5_pair": (zs_ctr_24["top1_pct"], zs_ctr_24["top5_pct"], zs_ctr_24["binary_pair_acc_pct"]),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
