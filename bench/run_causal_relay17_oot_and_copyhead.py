#!/usr/bin/env python3
"""CAUSAL-RELAY-17 (C40): Out-of-template (OOT) blind paraphrase/passive-voice generalization
& `context_anchor` copy-head mechanism audit (`Qwen2.5 L12/L18 -> SmolLM2 L24`, 7.2 KB FP16).

Directly tests whether C39's all-time blind record (`Q12_ridge`: 19.1% T1 / 45.6% T5 / -4.31 logP;
`Q18_orth`: 65.9% bin / +1.383) generalizes to unseen passive-voice & paraphrased sentences
(`relay-oot-paraphrase-v1`, 24 blind items with answer cues stripped, 0 training overlap!):
  - CRITICAL ACID TEST: In v2 active `role_binding`, the owner is LAST; in OOT PASSIVE `role_binding`
    ("The watch was handed to Lucy by Jack." -> Lucy), the owner is FIRST and the giver is LAST!
  - `context_anchor` COPY-HEAD AUDIT: Measures exact `%` of v2 `HA*` items ("Fact: the opposite of long."
    -> brief, alt=long) where the receiver prefers/outputs the literal printed ALT word instead of
    inverting it, comparing `Q12_ridge`, `Q18_orth`, and plain-text SmolLM2.
  - Evaluates zero-train `full` blind sequence vs `tail4` & `OOT` slot-order shuffle ablations.

Pre-registered confirmatory hypotheses (FIXED `ep=8`, 5 fresh seeds `20101..20105`, Holm-adjusted
sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 positive seeds):
  - H1 (Blind OOT generalization, Q12_ridge):          `Delta_sym_OOT(Q12_ridge) > 0.50 nats`
  - H2 (Blind OOT generalization, Q18_orth):           `Delta_sym_OOT(Q18_orth) > 0.50 nats`
  - H3 (Fresh-seed v2 C39 ridge > orth logP):          `logP_v2(Q12_ridge) - logP_v2(Q12_orth) > 0.15 nats`
  - H4 (Causal sender necessity on OOT vs nosnd):      `logP_OOT(Q12_ridge) - logP_OOT(Q12_nosnd) > 0.50 nats`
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
from full_30layer_latent_cot_benchmark import ExactBPETokenizer, ensure_cached  # noqa: E402
from run_causal_relay02 import (  # noqa: E402
    EXPECTED_SPLIT_SHA,
    FAMILIES,
    TMP_ROOT,
    eval_logits_stats,
    stratified_bootstrap_ci95_fams,
)
from run_causal_relay03 import unit_rows  # noqa: E402
from run_causal_relay04_stitching import EXPECTED_OOT_SHA, OOT_FAMILIES  # noqa: E402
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
from run_causal_relay16_qs_midlayers import MID_MAPS_META, MID_MAPS_NPZ, prep_qs_mid_k4_features  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402

OOT_CACHE_NPZ = TMP_ROOT / "causal_relay_17_cache" / "oot_blind_qwen_smol.npz"
OOT_CACHE_META = TMP_ROOT / "causal_relay_17_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_17_ckpt"
SEEDS = [20101, 20102, 20103, 20104, 20105]
THRESHOLDS = {"H1": 0.50, "H2": 0.50, "H3": 0.15, "H4": 0.50}

# (arm_name, src_layer, map_kind, zero_sender)
ARM_SPECS: List[Tuple[str, int, str, bool]] = [
    ("Q12_ridge", 12, "ridge", False),
    ("Q18_orth", 18, "orth", False),
    ("Q12_orth", 12, "orth", False),
    ("Q12_nosnd", 12, "ridge", True),
]


def prep_full_features(seqs: Sequence[np.ndarray], mu_q: np.ndarray, c_q: float, zero_s: bool = False) -> List[np.ndarray]:
    if zero_s:
        return [np.zeros_like(s, dtype=np.float32) for s in seqs]
    return [((s - mu_q[None, :]) / np.float32(c_q)).astype(np.float32) for s in seqs]


def eval_arm_rich(
    engine: Any,
    net: PrefixLoRAStitcher,
    items: Sequence[dict],
    pm: Mapping[str, str],
    X_list: Sequence[np.ndarray],
    bnds_l24: Sequence[np.ndarray],
    track_copy_anc: bool = False,
) -> Dict[str, Any]:
    id_to_it = {it["id"]: it for it in items}
    id_to_idx = {it["id"]: i for i, it in enumerate(items)}
    p_slots = [net.forward_slots(x)[0] for x in X_list]
    h_gold = [splice_after_sink(bnds_l24[i], p_slots[i]) for i in range(len(items))]
    h_donor = [splice_after_sink(bnds_l24[i], p_slots[id_to_idx[pm[items[i]["id"]]]]) for i in range(len(items))]
    lp_g_list = forward_prefix_batch_lps(engine, h_gold, 24)
    lp_d_list = forward_prefix_batch_lps(engine, h_donor, 24)
    lp_g = {items[i]["id"]: lp_g_list[i] for i in range(len(items))}
    lp_d = {items[i]["id"]: lp_d_list[i] for i in range(len(items))}
    ds, glp = [], []
    pair_ok = sw = 0
    anc_alt_gt_tgt = anc_alt_t1 = anc_alt_t5 = anc_tgt_t5 = anc_n = 0
    anc_alt_minus_tgt: List[float] = []
    for it in items:
        iid, pid = it["id"], pm[it["id"]]
        yi, yp = it["target_id"], id_to_it[pid]["target_id"]
        ai = it.get("alt_id", yp)
        ds.append(symmetric_swap_contrast(lp_g[iid][yi], lp_d[iid][yi], lp_g[pid][yp], lp_d[pid][yp]))
        glp.append(float(lp_g[iid][yi]))
        pair_ok += int(lp_g[iid][yi] > lp_g[iid][ai])
        sw += int(int(np.argmax(lp_g[iid])) != int(np.argmax(lp_d[iid])))
        if track_copy_anc and it["family"] == "context_anchor":
            anc_n += 1
            lp_i = lp_g[iid]
            anc_alt_gt_tgt += int(lp_i[ai] > lp_i[yi])
            rk_alt = int(np.sum(lp_i > lp_i[ai])) + 1
            rk_tgt = int(np.sum(lp_i > lp_i[yi])) + 1
            anc_alt_t1 += int(rk_alt == 1)
            anc_alt_t5 += int(rk_alt <= 5)
            anc_tgt_t5 += int(rk_tgt <= 5)
            anc_alt_minus_tgt.append(float(lp_i[ai] - lp_i[yi]))
    st = eval_logits_stats([lp_g[it["id"]] for it in items], [it["target_id"] for it in items])
    out: Dict[str, Any] = {
        **st,
        "binary_pair_acc_pct": round(pair_ok * 100.0 / len(items), 4),
        "answer_switch_rate_pct": round(sw * 100.0 / len(items), 4),
        "delta_sym": ds,
        "gold_target_logp": glp,
        "learned_alpha": round(float(1.0 / (1.0 + math.exp(-float(np.clip(net.g[0], -GATE_CLAMP, GATE_CLAMP))))), 4),
        "learned_scale": round(float(math.exp(float(np.clip(net.log_s[0], -LOG_S_CLAMP, LOG_S_CLAMP)))), 4),
    }
    if track_copy_anc and anc_n > 0:
        out["ctx_anc_copy"] = {
            "n": anc_n,
            "alt_gt_tgt_pct": round(100.0 * anc_alt_gt_tgt / anc_n, 2),
            "alt_top1_pct": round(100.0 * anc_alt_t1 / anc_n, 2),
            "alt_top5_pct": round(100.0 * anc_alt_t5 / anc_n, 2),
            "tgt_top5_pct": round(100.0 * anc_tgt_t5 / anc_n, 2),
            "alt_minus_tgt_logp": round(float(np.mean(anc_alt_minus_tgt)), 4),
        }
    return out


def compute_smollm2_plaintext_ctx_anc_copy(engine: Any, s_tok: Any, ho_tasks: Sequence[dict]) -> Dict[str, Any]:
    anc = [t for t in ho_tasks if t["family"] == "context_anchor"]
    alt_gt = alt_t1 = alt_t5 = tgt_t5 = 0
    diffs = []
    for t in anc:
        full_ids = s_tok.encode(t["sender_prompt"] + " " + t["receiver_prefix"] + t["receiver_bridge"])
        lg, _, _ = forward_hooked(engine, engine.embed_tokens[full_ids].astype(np.float32), capture_boundaries=False)
        lp = log_softmax_f64(lg)
        yi, ai = t["target_id"], t["alt_id"]
        alt_gt += int(lp[ai] > lp[yi])
        alt_t1 += int(int(np.sum(lp > lp[ai])) + 1 == 1)
        alt_t5 += int(int(np.sum(lp > lp[ai])) + 1 <= 5)
        tgt_t5 += int(int(np.sum(lp > lp[yi])) + 1 <= 5)
        diffs.append(float(lp[ai] - lp[yi]))
    n = len(anc)
    return {
        "n": n,
        "alt_gt_tgt_pct": round(100.0 * alt_gt / n, 2),
        "alt_top1_pct": round(100.0 * alt_t1 / n, 2),
        "alt_top5_pct": round(100.0 * alt_t5 / n, 2),
        "tgt_top5_pct": round(100.0 * tgt_t5 / n, 2),
        "alt_minus_tgt_logp": round(float(np.mean(diffs)), 4),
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


def render_chart_17(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-17 -- BLIND OOT GENERALIZATION & CONTEXT_ANCHOR COPY-HEAD AUDIT (Q12/Q18 -> SmolLM2 L24)", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "24 unseen passive/paraphrase OOT items (answer cue stripped, 0 overlap) | 5 seeds 20101..20105 | ep=8 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 OOT Q12_ridge d_sym > 0.50", "H1_OOT_Q12_ridge_dsym", 0.50, rep["hypotheses"]["H1"]["supported"]),
        ("H2 OOT Q18_orth d_sym > 0.50", "H2_OOT_Q18_orth_dsym", 0.50, rep["hypotheses"]["H2"]["supported"]),
        ("H3 v2 Q12 ridge-orth logP > 0.15", "H3_v2_Q12_ridge_minus_orth_logp", 0.15, rep["hypotheses"]["H3"]["supported"]),
        ("H4 OOT ridge-nosnd logP > 0.50", "H4_OOT_Q12_ridge_minus_nosnd_logp", 0.50, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.2, 0.0, 0.8]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.25, max(all_v) + 0.55
    px0, px1 = 300, 728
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
    d.text((42, 412), "Acid test: passive OOT role_binding puts owner FIRST & giver LAST.", fill=(154, 174, 216), font=fms)

    # Panel 2: OOT Per-Family Grouped Bars vs Plain-Text Ceilings
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Blind OOT Per-Family delta_sym (nats): Relays vs Text Ceilings", fill=(96, 165, 250), font=fb(14))
    sc = rep["blind_oot_ceilings"]["smollm2"]["per_family"]
    qc = rep["blind_oot_ceilings"]["qwen25"]["per_family"]
    pf_series = [
        ("Q12 ridge", aggs["H1_OOT_Q12_ridge_dsym"]["per_family_means"], (192, 132, 252)),
        ("Q18 orth", aggs["H2_OOT_Q18_orth_dsym"]["per_family_means"], (52, 211, 153)),
        ("Smol text*", {f: sc[f]["delta_sym"] for f in OOT_FAMILIES}, (251, 191, 36)),
        ("Qwen text*", {f: qc[f]["delta_sym"] for f in OOT_FAMILIES}, (248, 113, 113)),
    ]
    all_fv = [0.0, 0.5, -0.5]
    for _, pfm, _ in pf_series:
        all_fv += list(pfm.values())
    ymin, ymax = min(all_fv) - 0.5, max(all_fv) + 0.65
    px0, px1, py0, py1 = 852, 1506, 156, 392
    myp = lambda v: py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)  # noqa: E731
    d.rectangle([px0, py0, px1, py1], outline=(55, 76, 120), width=1)
    d.line([px0, myp(0.0), px1, myp(0.0)], fill=(120, 140, 180), width=1)
    d.text((px0 - 40, myp(0.0) - 6), "0.0", fill=(154, 174, 216), font=fms)
    for si, (slbl, _, scol) in enumerate(pf_series):
        lx = 852 + si * 155
        d.rectangle([lx, 122, lx + 14, 136], fill=scol)
        d.text((lx + 20, 122), slbl, fill=(224, 232, 248), font=fms)
    flbl = {"neg_polarity": "neg_paraphr", "role_binding": "role_PASSIVE", "update_overwrite": "upd_temporal"}
    grp_w = (px1 - px0) / 3.0
    bw = 36
    for fi, fam in enumerate(OOT_FAMILIES):
        gx = px0 + fi * grp_w + 26
        d.text((gx + 16, py1 + 12), flbl[fam], fill=(224, 232, 248), font=fms)
        for si, (_, pfm, scol) in enumerate(pf_series):
            val = pfm[fam]
            bx0_b = gx + si * (bw + 6)
            y0, y1 = myp(max(0.0, val)), myp(min(0.0, val))
            d.rectangle([bx0_b, y0, bx0_b + bw, max(y1, y0 + 2)], fill=scol)
            lbl_y = y0 - 14 if val >= 0 else y1 + 3
            d.text((bx0_b - 2, lbl_y), f"{val:+.2f}", fill=scol, font=fms)
    d.text((798, 424), "*plain-text blind OOT ceilings (no answer cue).", fill=(154, 174, 216), font=fms)

    # Panel 3: Summary Table (OOT + v2 + full vs tail4)
    d.rounded_rectangle([24, 476, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. OOT & v2 Summary (5-Seed Mean, ep=8, 11,778p)", fill=(251, 191, 36), font=fb(14))
    oa = rep["oot_summary_5seed"]
    va = rep["v2_summary_5seed"]
    rows_t = [
        ("OOT Q12_ridge", oa["Q12_ridge"]),
        ("OOT Q18_orth", oa["Q18_orth"]),
        ("OOT Q12_orth", oa["Q12_orth"]),
        ("OOT Q12_ridge shuf*", oa["Q12_ridge_shuf"]),
        ("OOT Q12_ridge full*", oa["Q12_ridge_full"]),
        ("OOT Q18_orth shuf*", oa["Q18_orth_shuf"]),
        ("OOT Q12_nosnd", oa["Q12_nosnd"]),
        ("v2  Q12_ridge", va["Q12_ridge"]),
        ("v2  Q18_orth", va["Q18_orth"]),
        ("v2  Q12_ridge full*", va["Q12_ridge_full"]),
    ]
    d.text((42, 524), f"{'Split / Arm':<21} {'T1%':>5} {'T5%':>5} {'Bin%':>6} {'logP':>7} {'d_sym':>7} {'sw%':>6}", fill=(154, 174, 216), font=fms)
    d.line([42, 542, 738, 542], fill=(45, 62, 102), width=1)
    for i, (albl, a) in enumerate(rows_t):
        y = 554 + i * 30
        col = (52, 211, 153) if a["delta_sym_mean"]["mean"] >= 0.50 else ((248, 113, 113) if "nosnd" in albl else (224, 232, 248))
        d.text(
            (42, y),
            f"{albl:<21} {a['top1_pct']['mean']:5.1f} {a['top5_pct']['mean']:5.1f} {a['binary_pair_acc_pct']['mean']:6.1f} "
            f"{a['mean_target_logp']['mean']:7.2f} {a['delta_sym_mean']['mean']:+7.3f} {a['answer_switch_rate_pct']['mean']:6.1f}",
            fill=col, font=fms,
        )
    sc_all, qc_all = rep["blind_oot_ceilings"]["smollm2"], rep["blind_oot_ceilings"]["qwen25"]
    d.text((42, 862), f"OOT text: Smol {sc_all['bin_pct']:.1f}%/{sc_all['delta_sym']:+.2f} | Qwen {qc_all['bin_pct']:.1f}%/{qc_all['delta_sym']:+.2f}. *0-train eval.", fill=(154, 174, 216), font=fms)

    # Panel 4: context_anchor Copy-Head Diagnostic
    d.rounded_rectangle([780, 476, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Copy-Head Diagnosis on v2 `context_anchor` (HA00..HA07)", fill=(192, 132, 252), font=fb(14))
    d.text((798, 522), 'Example: "Fact: the opposite of long." -> TGT=brief, ALT=long', fill=(154, 174, 216), font=fms)
    cp = rep["ctx_anc_copy_head_audit"]
    d.text((798, 558), f"{'System':<20} {'ALT>TGT':>8} {'ALT T1':>7} {'ALT T5':>7} {'TGT T5':>7} {'d_logP':>8}", fill=(154, 174, 216), font=fms)
    d.line([798, 576, 1514, 576], fill=(45, 62, 102), width=1)
    c_rows = [
        ("SmolLM2 plain text", cp["smollm2_plain_text"], (251, 191, 36)),
        ("Q12_ridge (tail4)", cp["Q12_ridge_5seed"], (192, 132, 252)),
        ("Q12_ridge (full*)", cp["Q12_ridge_full_5seed"], (96, 165, 250)),
        ("Q18_orth (tail4)", cp["Q18_orth_5seed"], (52, 211, 153)),
        ("Q12_orth (tail4)", cp["Q12_orth_5seed"], (224, 232, 248)),
    ]
    for i, (lbl, m, col) in enumerate(c_rows):
        y = 594 + i * 38
        d.text(
            (798, y),
            f"{lbl:<20} {m['alt_gt_tgt_pct']:7.1f}% {m['alt_top1_pct']:6.1f}% {m['alt_top5_pct']:6.1f}% {m['tgt_top5_pct']:6.1f}% {m['alt_minus_tgt_logp']:+8.2f}",
            fill=col, font=fms,
        )
    d.text((798, 804), "If ALT (printed word) dominates even in plain English text,", fill=(210, 224, 246), font=fms)
    d.text((798, 824), "then negative `ctx_anc` reflects faithful transfer into a", fill=(210, 224, 246), font=fms)
    d.text((798, 844), "copy-head-dominated 135M base receiver, NOT relay noise.", fill=(210, 224, 246), font=fms)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return file_sha256(out_png)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-grads", action="store_true")
    ap.add_argument("--dry-sig", action="store_true")
    ap.add_argument("--resume-sig", type=str, default="")
    args = ap.parse_args()

    sig = compute_run_signature()
    if args.dry_sig:
        print(f"RUN_SIGNATURE={sig}")
        return 0
    load_sig = args.resume_sig or sig

    t0 = time.perf_counter()
    print(f"[CAUSAL-RELAY-17] Loading OOT + v2 assets... sig={sig}", flush=True)
    v2, pmeta, engine, W_lex_v5, _nc, _nr, _wo, pz, tr_bnds, ho_bnds, dst_norm = load_common_assets()
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA
    for t in v2["heldout_tasks"]:
        t["alt_id"] = int(s_tok.encode(" " + t["alt_target"])[0])
    for t in oot["tasks"]:
        t["target_id"] = int(s_tok.encode(" " + t["target"])[0])
        t["alt_id"] = int(s_tok.encode(" " + t["alt_target"])[0])
    oz = np.load(OOT_CACHE_NPZ)
    ometa = json.loads(OOT_CACHE_META.read_text(encoding="utf-8"))
    oot_rx_bnds = [oz["oot_rx_L24"][i, : int(oz["oot_rx_lens"][i])].astype(np.float32) for i in range(len(oot["tasks"]))]
    oot_seqs = {L: [oz[f"oot_L{L}"][i, : int(oz["oot_lens"][i])].astype(np.float32) for i in range(len(oot["tasks"]))] for L in (12, 18)}

    mid = np.load(MID_MAPS_NPZ)
    mid_meta = json.loads(MID_MAPS_META.read_text(encoding="utf-8"))

    pm_ho = {x: y for x, y in v2["heldout_pairs"]} | {y: x for x, y in v2["heldout_pairs"]}
    pm_oot = {x: y for x, y in oot["pairs"]} | {y: x for x, y in oot["pairs"]}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]
    oot_fams = [t["family"] for t in oot["tasks"]]

    tr_seqs = {L: load_prefix_seqs(pz, "tr", L) for L in (12, 18)}
    ho_seqs = {L: load_prefix_seqs(pz, "ho", L) for L in (12, 18)}
    ho_bnds_l24 = [b[24] for b in ho_bnds]

    mu_q: Dict[int, np.ndarray] = {}
    c_q: Dict[int, float] = {}
    W_map: Dict[Tuple[int, str], np.ndarray] = {}
    grad_checks: Dict[str, float] = {}
    tid0 = v2["train_tasks"][0]["target_id"]
    for L in (12, 18):
        mu_q[L] = mid[f"mu_Q_L{L}"].astype(np.float32)
        c_q[L] = float(mid[f"c_Q_L{L}"][0])
        mu_tok_L = compute_tok_mean(tr_seqs[L])
        X_w_all = [unit_rows(s - mu_tok_L).astype(np.float32) for s in tr_seqs[L]]
        X_o_all = [((s - mu_q[L][None, :]) / np.float32(c_q[L])).astype(np.float32) for s in tr_seqs[L]]
        W_map[(L, "orth")] = _scale_orth_to_wlex_radius(mid[f"W_orth_Q{L}"].astype(np.float32), X_o_all, W_lex_v5, X_w_all)
        W_map[(L, "ridge")] = _scale_orth_to_wlex_radius(mid[f"W_ridge_Q{L}"].astype(np.float32), X_o_all, W_lex_v5, X_w_all)
        x0 = ((select_k4_slots(tr_seqs[L][0], "tail4") - mu_q[L][None, :]) / np.float32(c_q[L])).astype(np.float32)
        grad_checks.update(verify_prefix_gradients(engine, W_map[(L, "orth")], x0, tr_bnds[0][24], dst_norm[24], tid0, f"Q{L}_orth"))
        grad_checks.update(verify_prefix_gradients(engine, W_map[(L, "ridge")], x0, tr_bnds[0][24], dst_norm[24], tid0, f"Q{L}_ridge"))
    print(f"  [GradCheck] ALL 20/20 PASS: {grad_checks}", flush=True)
    if args.check_grads:
        return 0

    smol_copy_plain = compute_smollm2_plaintext_ctx_anc_copy(engine, s_tok, v2["heldout_tasks"])
    print(f"  [Plain-text SmolLM2 ctx_anc copy] {smol_copy_plain}", flush=True)

    tids_tr = [t["target_id"] for t in v2["train_tasks"]]
    priors_24 = []
    for i in range(len(tids_tr)):
        lg0, _, _ = forward_hooked(engine, tr_bnds[i][24], start_layer=24, end_layer=30)
        priors_24.append(np.exp(log_softmax_f64(lg0)).astype(np.float32))

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    v2_res: Dict[str, List[Dict[str, Any]]] = {nm: [] for nm in ("Q12_ridge", "Q18_orth", "Q12_orth", "Q12_nosnd", "Q12_ridge_full", "Q18_orth_full")}
    oot_res: Dict[str, List[Dict[str, Any]]] = {nm: [] for nm in ("Q12_ridge", "Q18_orth", "Q12_orth", "Q12_nosnd", "Q12_ridge_shuf", "Q18_orth_shuf", "Q12_ridge_full", "Q18_orth_full")}

    for a_idx, (arm_name, sl, map_kind, zero_s) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        print(f"  [Arm {arm_name}] src=L{sl} map={map_kind} zero_s={zero_s}", flush=True)
        X_tr = prep_qs_mid_k4_features(tr_seqs[sl], mu_q[sl], c_q[sl], zero_s=zero_s)
        X_ho = prep_qs_mid_k4_features(ho_seqs[sl], mu_q[sl], c_q[sl], zero_s=zero_s)
        X_oot = prep_qs_mid_k4_features(oot_seqs[sl], mu_q[sl], c_q[sl], zero_s=zero_s)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{arm_name}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") == load_sig:
                    v2_res[arm_name].append(ck["v2"])
                    oot_res[arm_name].append(ck["oot"])
                    for ek, ev_d in ck.get("v2_extra", {}).items():
                        v2_res[ek].append(ev_d)
                    for ek, ev_d in ck.get("oot_extra", {}).items():
                        oot_res[ek].append(ev_d)
                    print(f"    [ckpt] s={sd} v2_d={float(np.mean(ck['v2']['delta_sym'])):+.3f} oot_d={float(np.mean(ck['oot']['delta_sym'])):+.3f} oot_bin={ck['oot']['binary_pair_acc_pct']:.1f}%", flush=True)
                    continue

            init_sd = derive_stream_seed(sd, 7100 + a_idx * 10)
            ord_rng = derive_stream_rng(sd, 7200 + a_idx * 10)
            net = PrefixLoRAStitcher(W_map[(sl, map_kind)], norm_dst=dst_norm[24], seed=init_sd)
            for ep in range(FIXED_EPOCHS):
                lr = cosine_lr(ep, FIXED_EPOCHS, LORA_LR_START, LORA_LR_END)
                perm = ord_rng.permutation(len(tids_tr))
                for b0 in range(0, len(tids_tr), BATCH_SIZE):
                    b_idx = perm[b0 : b0 + BATCH_SIZE]
                    p_caches, h_cats, k_lens, b_tids, b_priors = [], [], [], [], []
                    for ii in b_idx:
                        ii_i = int(ii)
                        p_s, c_s_obj = net.forward_slots(X_tr[ii_i])
                        p_caches.append(c_s_obj)
                        h_cats.append(splice_after_sink(tr_bnds[ii_i][24], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        b_tids.append(tids_tr[ii_i])
                        b_priors.append(priors_24[ii_i])
                    _, _, dh_ps = partial_fwd_bwd_prefix_batch_kl(engine, h_cats, k_lens, 24, b_tids, b_priors, KL_BETA)
                    acc = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for c_s_obj, dh_p in zip(p_caches, dh_ps):
                        g_i = net.backward_slots(dh_p, c_s_obj)
                        for k in net.names:
                            acc[k] += g_i[k]
                    inv_b = np.float32(1.0 / len(b_idx))
                    for k in net.names:
                        acc[k] *= inv_b
                    net.step_adamw(acc, lr=lr, wd=LORA_WD)

            ev_v2 = eval_arm_rich(engine, net, v2["heldout_tasks"], pm_ho, X_ho, ho_bnds_l24, track_copy_anc=True)
            ev_oot = eval_arm_rich(engine, net, oot["tasks"], pm_oot, X_oot, oot_rx_bnds, track_copy_anc=False)
            v2_ex: Dict[str, Any] = {}
            oot_ex: Dict[str, Any] = {}
            if arm_name in ("Q12_ridge", "Q18_orth"):
                X_oot_sh = prep_qs_mid_k4_features(oot_seqs[sl], mu_q[sl], c_q[sl], shuffle_seed=20500)
                oot_ex[f"{arm_name}_shuf"] = eval_arm_rich(engine, net, oot["tasks"], pm_oot, X_oot_sh, oot_rx_bnds)
                X_ho_full = prep_full_features(ho_seqs[sl], mu_q[sl], c_q[sl])
                X_oot_full = prep_full_features(oot_seqs[sl], mu_q[sl], c_q[sl])
                v2_ex[f"{arm_name}_full"] = eval_arm_rich(engine, net, v2["heldout_tasks"], pm_ho, X_ho_full, ho_bnds_l24, track_copy_anc=True)
                oot_ex[f"{arm_name}_full"] = eval_arm_rich(engine, net, oot["tasks"], pm_oot, X_oot_full, oot_rx_bnds)

            ck_obj = {"run_signature": load_sig, "arm": arm_name, "seed": sd, "n_params": net.n_params(), "v2": ev_v2, "oot": ev_oot, "v2_extra": v2_ex, "oot_extra": oot_ex}
            tmp_p = ck_path.with_suffix(".tmp")
            tmp_p.write_text(json.dumps(ck_obj), encoding="utf-8")
            tmp_p.replace(ck_path)
            v2_res[arm_name].append(ev_v2)
            oot_res[arm_name].append(ev_oot)
            for ek, ev_d in v2_ex.items():
                v2_res[ek].append(ev_d)
            for ek, ev_d in oot_ex.items():
                oot_res[ek].append(ev_d)
            print(f"    s={sd}: v2 T1/T5={ev_v2['top1_pct']:4.1f}/{ev_v2['top5_pct']:4.1f}% logP={ev_v2['mean_target_logp']:+.2f} d={float(np.mean(ev_v2['delta_sym'])):+.3f} | OOT T1/T5={ev_oot['top1_pct']:4.1f}/{ev_oot['top5_pct']:4.1f}% bin={ev_oot['binary_pair_acc_pct']:5.1f}% logP={ev_oot['mean_target_logp']:+.2f} d={float(np.mean(ev_oot['delta_sym'])):+.3f}", flush=True)
        print(f"    [{arm_name}] done in {time.perf_counter()-t_arm:.1f}s", flush=True)

    def summarize(res_map: Mapping[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for nm, rs in res_map.items():
            out[nm] = {
                "n_params": 11778,
                "top1_pct": student_t_ci95([r["top1_pct"] for r in rs]),
                "top5_pct": student_t_ci95([r["top5_pct"] for r in rs]),
                "mean_target_logp": student_t_ci95([r["mean_target_logp"] for r in rs]),
                "binary_pair_acc_pct": student_t_ci95([r["binary_pair_acc_pct"] for r in rs]),
                "answer_switch_rate_pct": student_t_ci95([r["answer_switch_rate_pct"] for r in rs]),
                "delta_sym_mean": student_t_ci95([float(np.mean(r["delta_sym"])) for r in rs]),
                "learned_alpha": student_t_ci95([r["learned_alpha"] for r in rs]),
                "learned_scale": student_t_ci95([r["learned_scale"] for r in rs]),
            }
        return out

    def mean_copy(rs: Sequence[Dict[str, Any]]) -> Dict[str, float]:
        keys = ("alt_gt_tgt_pct", "alt_top1_pct", "alt_top5_pct", "tgt_top5_pct", "alt_minus_tgt_logp")
        return {"n": rs[0]["ctx_anc_copy"]["n"], **{k: round(float(np.mean([r["ctx_anc_copy"][k] for r in rs])), 2) for k in keys}}

    def mat_agg(mat: np.ndarray, fams: Sequence[str], fam_order: Sequence[str], h_idx: int) -> Dict[str, Any]:
        seed_means = mat.mean(axis=1).tolist()
        item_eff = mat.mean(axis=0)
        pf = {fam: round(float(np.mean([item_eff[i] for i, f in enumerate(fams) if f == fam])), 6) for fam in fam_order}
        return {
            "seed_means": seed_means,
            "seed_t_ci95": student_t_ci95(seed_means),
            "item_bootstrap_ci95": stratified_bootstrap_ci95_fams(item_eff, list(fams), h_idx),
            "per_family_means": pf,
            "positive_seeds": int(sum(1 for v in seed_means if v > 0.0)),
            "_item_eff": item_eff,
        }

    om_ds = {k: np.asarray([r["delta_sym"] for r in oot_res[k]], dtype=np.float64) for k in oot_res}
    om_lp = {k: np.asarray([r["gold_target_logp"] for r in oot_res[k]], dtype=np.float64) for k in oot_res}
    vm_ds = {k: np.asarray([r["delta_sym"] for r in v2_res[k]], dtype=np.float64) for k in v2_res}
    vm_lp = {k: np.asarray([r["gold_target_logp"] for r in v2_res[k]], dtype=np.float64) for k in v2_res}

    aggs: Dict[str, Any] = {
        "H1_OOT_Q12_ridge_dsym": mat_agg(om_ds["Q12_ridge"], oot_fams, OOT_FAMILIES, 0),
        "H2_OOT_Q18_orth_dsym": mat_agg(om_ds["Q18_orth"], oot_fams, OOT_FAMILIES, 1),
        "H3_v2_Q12_ridge_minus_orth_logp": mat_agg(vm_lp["Q12_ridge"] - vm_lp["Q12_orth"], ho_fams, FAMILIES, 2),
        "H4_OOT_Q12_ridge_minus_nosnd_logp": mat_agg(om_lp["Q12_ridge"] - om_lp["Q12_nosnd"], oot_fams, OOT_FAMILIES, 3),
        "EXP_OOT_Q12_orth_dsym": mat_agg(om_ds["Q12_orth"], oot_fams, OOT_FAMILIES, 10),
        "EXP_OOT_Q12_ridge_shuf_drop": mat_agg(om_ds["Q12_ridge"] - om_ds["Q12_ridge_shuf"], oot_fams, OOT_FAMILIES, 11),
        "EXP_OOT_Q18_orth_shuf_drop": mat_agg(om_ds["Q18_orth"] - om_ds["Q18_orth_shuf"], oot_fams, OOT_FAMILIES, 12),
        "EXP_OOT_Q12_ridge_full_minus_tail": mat_agg(om_ds["Q12_ridge_full"] - om_ds["Q12_ridge"], oot_fams, OOT_FAMILIES, 13),
        "EXP_OOT_Q18_orth_full_minus_tail": mat_agg(om_ds["Q18_orth_full"] - om_ds["Q18_orth"], oot_fams, OOT_FAMILIES, 14),
        "EXP_v2_Q12_ridge_full_minus_tail": mat_agg(vm_ds["Q12_ridge_full"] - vm_ds["Q12_ridge"], ho_fams, FAMILIES, 15),
        "EXP_v2_Q18_orth_full_minus_tail": mat_agg(vm_ds["Q18_orth_full"] - vm_ds["Q18_orth"], ho_fams, FAMILIES, 16),
    }

    h_keys = ["H1_OOT_Q12_ridge_dsym", "H2_OOT_Q18_orth_dsym", "H3_v2_Q12_ridge_minus_orth_logp", "H4_OOT_Q12_ridge_minus_nosnd_logp"]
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

    out_png = ASSETS_DIR / "causal_relay_17_oot_and_copyhead.png"
    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/17.0",
        "study_id": "CAUSAL-RELAY-17",
        "direction": "Blind OOT generalization (24 passive/paraphrase items) & ctx_anc copy-head audit: Qwen2.5 L12/L18 -> SmolLM2 L24",
        "run_signature": load_sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "internal_self_reported",
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "design": {
            "in_template_sha256": EXPECTED_SPLIT_SHA,
            "oot_split_sha256": EXPECTED_OOT_SHA,
            "w_ctx_qs_mid_meta": mid_meta,
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "kl_beta": KL_BETA,
            "prefix_fp16_bytes_K4": 4 * 896 * 2,
            "thresholds_nats": THRESHOLDS,
            "grad_checks": grad_checks,
        },
        "blind_oot_ceilings": {"smollm2": ometa["smollm2_oot_blind_text_ceiling"], "qwen25": ometa["qwen_oot_blind_text_ceiling"]},
        "ctx_anc_copy_head_audit": {
            "smollm2_plain_text": smol_copy_plain,
            "Q12_ridge_5seed": mean_copy(v2_res["Q12_ridge"]),
            "Q12_ridge_full_5seed": mean_copy(v2_res["Q12_ridge_full"]),
            "Q18_orth_5seed": mean_copy(v2_res["Q18_orth"]),
            "Q12_orth_5seed": mean_copy(v2_res["Q12_orth"]),
        },
        "v2_summary_5seed": summarize(v2_res),
        "oot_summary_5seed": summarize(oot_res),
        "aggregates": aggs,
        "hypotheses": hypotheses,
        "figure_path": "assets/causal_relay_17_oot_and_copyhead.png",
    }
    rep["figure_sha256"] = render_chart_17(rep, out_png)
    out_json = BENCH_DIR / "causal_relay_17_report.json"
    write_strict_json(out_json, rep)

    print("\n=== CAUSAL-RELAY-17 SUMMARY ===", flush=True)
    for hn, hk in zip(("H1", "H2", "H3", "H4"), h_keys):
        ag = aggs[hk]
        ci = ag["seed_t_ci95"]
        bi = ag["item_bootstrap_ci95"]
        st = "PASS" if hypotheses[hn]["supported"] else "FAIL"
        print(f"  {hn} ({hk}): {ci['mean']:+.4f} t=[{ci['low']:+.4f}, {ci['high']:+.4f}] boot=[{bi['low']:+.4f}, {bi['high']:+.4f}] pos={ag['positive_seeds']}/5 Holm_p={ag['holm_p_value']:.4f} -> {st}", flush=True)
    print(f"  OOT per-family Q12_ridge={aggs['H1_OOT_Q12_ridge_dsym']['per_family_means']} | Q18_orth={aggs['H2_OOT_Q18_orth_dsym']['per_family_means']}", flush=True)
    print(f"  Copy-head audit={rep['ctx_anc_copy_head_audit']}", flush=True)
    print(f"  Saved {out_json} & {out_png} ({rep['figure_sha256'][:16]}...) in {rep['runtime_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
