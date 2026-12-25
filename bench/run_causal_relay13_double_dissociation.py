#!/usr/bin/env python3
"""CAUSAL-RELAY-13 (C36): Confirmatory 2x2 matched-space double dissociation & 4th R^2 proxy-trap test.

Directly confirms the exploratory double dissociation discovered in CAUSAL-RELAY-12 (C35):
  - At blind `K=4` recency window `tail4 = [-5:-1]` (`7.2 KB` FP16, SmolLM2 sink pinned at pos 0):
      * Matched `L24 + W_ctx_orth` (0 dictionary) hit +0.357 nats / 56.2% bin / -6.81 logP;
      * Matched `L0  + W_lex_v5`   (static emb)   hit +0.344 nats / 57.8% bin / -7.29 logP;
      * Mismatched `L24 + W_lex_v5`               stalled at +0.053 nats / -7.59 logP.
  - This study supplies the MISSING 4th cell (`L0 + W_ctx_orth`), runs `W_ctx_ridge` (`R^2=0.634`)
    as the 4th consecutive R^2 proxy-trap test, and evaluates zero-cost shuffle ablations on
    `L24+orth` and `L0+wlex` -- on 5 brand-new seeds `16101..16105` (`fixed ep=8`, `11,778`p each).

Zero new downloads, zero new Qwen forward passes (reuses `qwen_blind_prefix.npz` & `w_ctx_maps.npz`).

Pre-registered confirmatory hypotheses (FIXED `ep=8`, 5 fresh seeds `16101..16105`, Holm-adjusted
sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 positive seeds):
  - H1 (Direct confirmation of tail4 orth):   `Delta_sym(L24_orth) > 0.20 nats`
  - H2 (2x2 matched - mismatched crossover):  `0.5*((L24_orth - L24_wlex) + (L0_wlex - L0_orth)) > 0.15 nats`
  - H3 (4th R^2 proxy trap on blind tail4):   `logP(L24_orth) - logP(L24_ridge) > 0.15 nats`
  - H4 (Causal sender necessity vs nosnd):    `logP(L24_orth) - logP(L24_nosnd) > 0.50 nats`

Exploratory diagnostics (explicitly labeled):
  - Zero-cost word-order shuffle ablations (`L24_orth_shuf`, `L0_wlex_shuf`, `L24_ridge_shuf`)
  - `L24_orth - L24_wlex` (`d_sym` & `logP`), `L0_wlex - L0_orth` (`d_sym` & `logP`)
  - `L24_orth - L24_ridge` (`d_sym`), per-family double-dissociation profile & 3-fam no-`ctx_anc`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
    verify_prefix_gradients,
)
from run_causal_relay12_k4_dualbasis import select_k4_slots  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402

CKPT_DIR = TMP_ROOT / "causal_relay_13_ckpt"
SEEDS = [16101, 16102, 16103, 16104, 16105]
THRESHOLDS = {"H1": 0.20, "H2": 0.15, "H3": 0.15, "H4": 0.50}

# (arm_name, src_layer, map_kind, zero_sender)
ARM_SPECS: List[Tuple[str, int, str, bool]] = [
    ("L24_orth", 24, "orth", False),
    ("L24_wlex", 24, "wlex", False),
    ("L0_wlex", 0, "wlex", False),
    ("L0_orth", 0, "orth", False),
    ("L24_ridge", 24, "ridge", False),
    ("L24_nosnd", 24, "orth", True),
]


def prep_k4_features(
    seqs: Sequence[np.ndarray],
    map_kind: str,
    mu_tok: np.ndarray,
    mu_q_neu: np.ndarray,
    c_q_neu: float,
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
            out.append(((sub - mu_q_neu[None, :]) / np.float32(c_q_neu)).astype(np.float32))
        else:
            out.append(unit_rows(sub - mu_tok).astype(np.float32))
    return out


def eval_k4_arm(
    engine: Any,
    net: PrefixLoRAStitcher,
    items: Sequence[dict],
    pm: Mapping[str, str],
    X_list: Sequence[np.ndarray],
    bnds: Sequence[Dict[int, np.ndarray]],
) -> Dict[str, Any]:
    id_to_it = {it["id"]: it for it in items}
    id_to_idx = {it["id"]: i for i, it in enumerate(items)}
    p_slots = [net.forward_slots(x)[0] for x in X_list]
    h_gold = [splice_after_sink(bnds[i][24], p_slots[i]) for i in range(len(items))]
    h_donor = [splice_after_sink(bnds[i][24], p_slots[id_to_idx[pm[items[i]["id"]]]]) for i in range(len(items))]
    lp_g_list = forward_prefix_batch_lps(engine, h_gold, 24)
    lp_d_list = forward_prefix_batch_lps(engine, h_donor, 24)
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
        "learned_alpha": round(float(1.0 / (1.0 + __import__("math").exp(-float(np.clip(net.g[0], -GATE_CLAMP, GATE_CLAMP))))), 4),
        "learned_scale": round(float(__import__("math").exp(float(np.clip(net.log_s[0], -LOG_S_CLAMP, LOG_S_CLAMP)))), 4),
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


def render_chart_13(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-13 -- 2x2 MATCHED-SPACE DOUBLE DISSOCIATION & 4TH R^2 PROXY TRAP (Q->S K=4 tail4)", fill=(238, 244, 255), font=fb(17))
    d.text((28, 42), "{L0, L24} x {W_lex_v5, W_ctx_orth} + W_ctx_ridge | 64 blind pairs | 5 fresh seeds 16101..16105 | ep=8 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 L24_orth d_sym > 0.20", "H1_L24_orth_dsym", 0.20, rep["hypotheses"]["H1"]["supported"]),
        ("H2 2x2 crossover > 0.15", "H2_2x2_crossover_dsym", 0.15, rep["hypotheses"]["H2"]["supported"]),
        ("H3 orth - ridge logP > 0.15", "H3_orth_minus_ridge_logp", 0.15, rep["hypotheses"]["H3"]["supported"]),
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
    d.text((42, 412), "H2 = 0.5 * [(L24_orth - L24_wlex) + (L0_wlex - L0_orth)]. Yellow = threshold.", fill=(154, 174, 216), font=fms)

    # Panel 2: 2x2 Crossover Heatmap (delta_sym / bin% / logP)
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Symmetric 2x2 Matched-Space Double Dissociation", fill=(96, 165, 250), font=fb(14))
    arms = rep["arm_summary_5seed"]
    d.text((970, 128), "W_lex_v5 (Embedding)", fill=(251, 191, 36), font=fb(13))
    d.text((1250, 128), "W_ctx_orth (Residual)", fill=(52, 211, 153), font=fb(13))
    cells = [
        ("L0 (Static Emb)", "L0_wlex", "L0_orth", 164),
        ("L24 (Contextual)", "L24_wlex", "L24_orth", 296),
    ]
    for rlbl, k_lex, k_orth, ry in cells:
        d.text((800, ry + 34), rlbl, fill=(224, 232, 248), font=fb(13))
        for cx, key, is_match in ((964, k_lex, rlbl.startswith("L0")), (1244, k_orth, rlbl.startswith("L24"))):
            a = arms[key]
            bg = (16, 62, 52) if is_match else (54, 24, 34)
            bd = (52, 211, 153) if is_match else (248, 113, 113)
            d.rounded_rectangle([cx, ry, cx + 258, ry + 112], radius=10, fill=bg, outline=bd, width=2)
            tag = "MATCHED" if is_match else "MISMATCHED"
            d.text((cx + 14, ry + 10), tag, fill=bd, font=fms)
            d.text((cx + 14, ry + 34), f"d_sym: {a['delta_sym_mean']['mean']:+.3f} nats", fill=(242, 248, 255), font=fb(14))
            d.text((cx + 14, ry + 62), f"bin: {a['binary_pair_acc_pct']['mean']:.1f}%  T5: {a['top5_pct']['mean']:.1f}%", fill=(210, 224, 246), font=fm)
            d.text((cx + 14, ry + 84), f"logP: {a['mean_target_logp']['mean']:.2f}  sw: {a['answer_switch_rate_pct']['mean']:.1f}%", fill=(180, 198, 230), font=fms)

    # Panel 3: Trained Arms Table
    d.rounded_rectangle([24, 476, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. All K=4 tail4 Arms (5-Seed Mean, ep=8, 11,778p)", fill=(251, 191, 36), font=fb(14))
    order = [
        ("L24_orth", "L24 orth (0 dict)"),
        ("L24_ridge", "L24 ridge (R2=.63)"),
        ("L24_wlex", "L24 wlex (mis)"),
        ("L0_wlex", "L0 wlex (match)"),
        ("L0_orth", "L0 orth (mis)"),
        ("L24_orth_shuf", "L24 orth shuf*"),
        ("L0_wlex_shuf", "L0 wlex shuf*"),
        ("L24_ridge_shuf", "L24 ridge shuf*"),
        ("L24_nosnd", "L24 nosnd ctrl"),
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
    d.text((42, 862), "*zero-train eval ablation. SmolLM2 blind text ceiling: 51.6% / -0.305.", fill=(154, 174, 216), font=fms)

    # Panel 4: Per-family grouped bars for the 2x2 arms
    d.rounded_rectangle([780, 476, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Per-Family delta_sym (nats): 2x2 Arms", fill=(192, 132, 252), font=fb(14))
    pf_series = [
        ("L24 orth", aggs["H1_L24_orth_dsym"]["per_family_means"], (52, 211, 153)),
        ("L0 wlex", aggs["EXP_L0_wlex_dsym"]["per_family_means"], (96, 165, 250)),
        ("L24 wlex", aggs["EXP_L24_wlex_dsym"]["per_family_means"], (251, 191, 36)),
        ("L0 orth", aggs["EXP_L0_orth_dsym"]["per_family_means"], (248, 113, 113)),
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
    W_ridge_24 = _scale_orth_to_wlex_radius(wctx["W_ridge_L24"].astype(np.float32), X_o_tr, W_lex_v5, X_w_tr)
    W_orth_24 = _scale_orth_to_wlex_radius(wctx["W_orth_L24"].astype(np.float32), X_o_tr, W_lex_v5, X_w_tr)
    xo0 = ((select_k4_slots(tr_24[0], "tail4") - mu_q_neu[None, :]) / np.float32(c_q_neu)).astype(np.float32)
    tid = v2["train_tasks"][0]["target_id"]
    print(f"[CR13 verify] W_lex_v5={n_clean}w | dst_norm24={dst_norm[24]:.1f}", flush=True)
    eo = verify_prefix_gradients(engine, W_orth_24, xo0, tr_bnds[0][24], dst_norm[24], tid, "orth")
    er = verify_prefix_gradients(engine, W_ridge_24, xo0, tr_bnds[0][24], dst_norm[24], tid, "ridge")
    print(f"[CR13 verify] 10/10 PASS! orth={eo} | ridge={er}", flush=True)
    return 0


def cmd_run() -> int:
    t_start = time.perf_counter()
    sig = compute_run_signature()
    print(f"[CAUSAL-RELAY-13] run_signature={sig} | seeds={SEEDS} | fixed_ep={FIXED_EPOCHS}", flush=True)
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
    W_ridge_24 = _scale_orth_to_wlex_radius(wctx["W_ridge_L24"].astype(np.float32), X_o24_all, W_lex_v5, X_w24_all)

    xo0 = ((select_k4_slots(tr_seqs[24][0], "tail4") - mu_q_neu[None, :]) / np.float32(c_q_neu)).astype(np.float32)
    tid0 = v2["train_tasks"][0]["target_id"]
    grad_checks = {
        **verify_prefix_gradients(engine, W_orth_24, xo0, tr_bnds[0][24], dst_norm[24], tid0, "orth"),
        **verify_prefix_gradients(engine, W_ridge_24, xo0, tr_bnds[0][24], dst_norm[24], tid0, "ridge"),
    }
    print(f"  [GradCheck] 10/10 PASS: {grad_checks}", flush=True)

    tids_tr = [t["target_id"] for t in v2["train_tasks"]]
    priors_24 = []
    for i in range(len(tids_tr)):
        lg0, _, _ = forward_hooked(engine, tr_bnds[i][24], start_layer=24, end_layer=30)
        priors_24.append(np.exp(log_softmax_f64(lg0)).astype(np.float32))

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    all_eval_names = [a[0] for a in ARM_SPECS] + ["L24_orth_shuf", "L0_wlex_shuf", "L24_ridge_shuf"]
    seed_results: Dict[str, List[Dict[str, Any]]] = {nm: [] for nm in all_eval_names}
    W_map = {"wlex": W_lex_v5, "orth": W_orth_24, "ridge": W_ridge_24}

    for a_idx, (arm_name, sl, map_kind, zero_s) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        print(f"  [Arm {arm_name}] src=L{sl} map={map_kind} zero_s={zero_s}", flush=True)
        X_tr = prep_k4_features(tr_seqs[sl], map_kind, mu_tok[sl], mu_q_neu, c_q_neu, zero_s=zero_s)
        X_ho = prep_k4_features(ho_seqs[sl], map_kind, mu_tok[sl], mu_q_neu, c_q_neu, zero_s=zero_s)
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

            init_sd = derive_stream_seed(sd, 3100 + a_idx * 10)
            ord_rng = derive_stream_rng(sd, 3200 + a_idx * 10)
            net = PrefixLoRAStitcher(W_map[map_kind], norm_dst=dst_norm[24], seed=init_sd)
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
                        h_cats.append(splice_after_sink(tr_bnds[ii_i][24], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        b_tids.append(tids_tr[ii_i])
                        b_priors.append(priors_24[ii_i])
                    _, _, dh_ps = partial_fwd_bwd_prefix_batch_kl(engine, h_cats, k_lens, 24, b_tids, b_priors, KL_BETA)
                    acc = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for c_s, dh_p in zip(p_caches, dh_ps):
                        g_i = net.backward_slots(dh_p, c_s)
                        for k in net.names:
                            acc[k] += g_i[k]
                    inv_b = np.float32(1.0 / len(b_idx))
                    for k in net.names:
                        acc[k] *= inv_b
                    net.step_adamw(acc, lr=lr, wd=LORA_WD)

            ev_ho = eval_k4_arm(engine, net, v2["heldout_tasks"], pm_ho, X_ho, ho_bnds)
            extra: Dict[str, Any] = {}
            if arm_name in ("L24_orth", "L0_wlex", "L24_ridge"):
                X_sh = prep_k4_features(ho_seqs[sl], map_kind, mu_tok[sl], mu_q_neu, c_q_neu, shuffle_seed=16500)
                extra[f"{arm_name}_shuf"] = eval_k4_arm(engine, net, v2["heldout_tasks"], pm_ho, X_sh, ho_bnds)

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

    def arm_mat(arm_a: str, arm_b: Optional[str], field: str) -> np.ndarray:
        n_ho = len(v2["heldout_tasks"])
        m = np.zeros((len(SEEDS), n_ho), dtype=np.float64)
        for si in range(len(SEEDS)):
            va = np.asarray(seed_results[arm_a][si][field], dtype=np.float64)
            vb = np.asarray(seed_results[arm_b][si][field], dtype=np.float64) if arm_b is not None else 0.0
            m[si] = va - vb
        return m

    crossover_mat = 0.5 * (arm_mat("L24_orth", "L24_wlex", "delta_sym") + arm_mat("L0_wlex", "L0_orth", "delta_sym"))
    conf_defs = [
        ("H1", "H1_L24_orth_dsym", arm_mat("L24_orth", None, "delta_sym"), THRESHOLDS["H1"]),
        ("H2", "H2_2x2_crossover_dsym", crossover_mat, THRESHOLDS["H2"]),
        ("H3", "H3_orth_minus_ridge_logp", arm_mat("L24_orth", "L24_ridge", "gold_target_logp"), THRESHOLDS["H3"]),
        ("H4", "H4_orth_minus_nosnd_logp", arm_mat("L24_orth", "L24_nosnd", "gold_target_logp"), THRESHOLDS["H4"]),
    ]
    aggs: Dict[str, Any] = {}
    raw_ps: List[float] = []
    for i, (hid, akey, mat, _) in enumerate(conf_defs):
        d_agg = mat_agg(mat, i)
        sf = sign_flip_pvalue(d_agg["_item_eff"], i)
        d_agg["sign_flip"] = sf
        raw_ps.append(float(sf["p_value"]))
        del d_agg["_item_eff"]
        aggs[akey] = d_agg
    holm_ps = holm_adjust(raw_ps)
    hypotheses: Dict[str, Any] = {}
    for i, (hid, akey, _, thr) in enumerate(conf_defs):
        aggs[akey]["holm_p_value"] = holm_ps[i]
        hypotheses[hid] = evaluate_decision_rule(
            seed_means=aggs[akey]["seed_means"],
            seed_ci=aggs[akey]["seed_t_ci95"],
            boot_ci=aggs[akey]["item_bootstrap_ci95"],
            threshold=thr,
            holm_p=holm_ps[i],
        )

    exp_defs = [
        ("EXP_L0_wlex_dsym", arm_mat("L0_wlex", None, "delta_sym"), 10),
        ("EXP_L24_wlex_dsym", arm_mat("L24_wlex", None, "delta_sym"), 11),
        ("EXP_L0_orth_dsym", arm_mat("L0_orth", None, "delta_sym"), 12),
        ("EXP_L24_ridge_dsym", arm_mat("L24_ridge", None, "delta_sym"), 13),
        ("EXP_L24_orth_minus_wlex_dsym", arm_mat("L24_orth", "L24_wlex", "delta_sym"), 14),
        ("EXP_L24_orth_minus_wlex_logp", arm_mat("L24_orth", "L24_wlex", "gold_target_logp"), 15),
        ("EXP_L0_wlex_minus_orth_dsym", arm_mat("L0_wlex", "L0_orth", "delta_sym"), 16),
        ("EXP_L24_orth_minus_ridge_dsym", arm_mat("L24_orth", "L24_ridge", "delta_sym"), 17),
        ("EXP_L24_orth_shuf_drop_dsym", arm_mat("L24_orth", "L24_orth_shuf", "delta_sym"), 18),
        ("EXP_L0_wlex_shuf_drop_dsym", arm_mat("L0_wlex", "L0_wlex_shuf", "delta_sym"), 19),
        ("EXP_L24_ridge_shuf_drop_dsym", arm_mat("L24_ridge", "L24_ridge_shuf", "delta_sym"), 20),
    ]
    for ekey, mat, hi in exp_defs:
        d_agg = mat_agg(mat, hi)
        del d_agg["_item_eff"]
        aggs[ekey] = d_agg

    report: Dict[str, Any] = {
        "schema": "causal-relay-audit/13.0",
        "study_id": "CAUSAL-RELAY-13",
        "direction": "Qwen2.5-0.5B (24L, 896D) K=4 tail4 2x2 {L0,L24} x {W_lex_v5,W_ctx_orth} + W_ctx_ridge -> SmolLM2-135M L24",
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
    out_png = ASSETS_DIR / "causal_relay_13_double_dissociation.png"
    fig_sha = render_chart_13(report, out_png)
    report["figure_path"] = "assets/causal_relay_13_double_dissociation.png"
    report["figure_sha256"] = fig_sha
    out_json = BENCH_DIR / "causal_relay_13_report.json"
    write_strict_json(out_json, report)
    print(f"[CAUSAL-RELAY-13] DONE in {report['runtime_seconds']}s | report={file_sha256(out_json)[:16]} | fig={fig_sha[:16]}", flush=True)
    for hid, akey, _, _ in conf_defs:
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
        p = BENCH_DIR / "causal_relay_13_report.json"
        rep = json.loads(p.read_text(encoding="utf-8"))
        rep["figure_sha256"] = render_chart_13(rep, ASSETS_DIR / "causal_relay_13_double_dissociation.png")
        write_strict_json(p, rep)
        print(f"rechart fig={rep['figure_sha256'][:16]}")
        return 0
    return cmd_run()


if __name__ == "__main__":
    raise SystemExit(main())
