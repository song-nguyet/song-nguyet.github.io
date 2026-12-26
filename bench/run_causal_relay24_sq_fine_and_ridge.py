#!/usr/bin/env python3
"""CAUSAL-RELAY-24 (C47): Fine-grid `SmolLM2-135M L18 -> Qwen2.5-0.5B L{14,16,18}` +
fair scale-matched `W_ridge` vs `W_orth` at `Q16`.

Directly follows up C45 (Q16: v2 33.8/73.8%, OOT 14.2/33.3% / -4.57 logP, yet OOT:pas
flipped to -1.40 -> OOT d_sym +0.081) and C46 (caught raw W_ridge scaling confound):
  * `S18_orth_Q14`:  10L (midpoint Q12..Q16), train-scaled med||XW||=1.0
  * `S18_orth_Q16`:   8L (C45 anchor),         train-scaled med||XW||=1.0
  * `S18_ridge_Q16`:  8L (R^2=0.5790 vs 0.3842), train-scaled med||XW||=1.0 (fixes raw 0.091!)
  * `S18_orth_Q18`:   6L (midpoint Q16..Q20), train-scaled med||XW||=1.0
  * `nosnd_Q16`:      zero-sender control at Q16 (0 training steps)

All maps are strictly zero-dictionary, zero-overlap neutral-corpus maps
(`relay-neutral-align-v1`). Exact `C28/C38/C44/C45/C46` hyperparameters (`lr=0.006->0.001`,
`kl_beta=0.50`, `wd=0.05`, `ep=8`, `11,778` params, `4,608 B` FP16 `K=4 tail4`,
Qwen2.5 pos0 sink pinned) across 5 fresh seeds `27101..27105`.

Pre-registered confirmatory hypotheses (directional `greater`, Holm-adjusted pair-level
exact/MC sign-flip `p < 0.05`, 10k stratified pair bootstrap, >=4/5 positive seeds):
  - H1 (Expansion law at Q16, n=64 / 32 pairs):          `logP_v2(orth_Q16) - logP_v2(ridge_Q16) > 0.25 nats`
  - H2 (Q14 heals Q16's OOT d_sym dip, n=24 / 12 pairs): `d_sym_OOT(orth_Q14) - d_sym_OOT(orth_Q16) > 0.20 nats`
  - H3 (Q18 heals Q16's OOT d_sym dip, n=24 / 12 pairs): `d_sym_OOT(orth_Q18) - d_sym_OOT(orth_Q16) > 0.20 nats`
  - H4 (Causal necessity vs nosnd_Q16, n=64 / 32 pairs): `logP_v2(orth_Q16) - logP_v2(nosnd_Q16) > 2.00 nats`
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
    pair_level_summary,
    sign_flip_pvalue,
    student_t_ci95,
    write_strict_json,
)
from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # noqa: E402
from run_causal_relay02 import (  # noqa: E402
    EXPECTED_SPLIT_SHA,
    FAMILIES,
    QWEN_DIR,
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
from run_causal_relay08_reverse_w2s import (  # noqa: E402
    QWEN_RECV_NPZ,
    QwenReceiverEngine,
    _unpack_bounds,
    load_qwen_emb_f32_mmap,
)
from run_causal_relay11_blind_prefix import PrefixLoRAStitcher, splice_after_sink  # noqa: E402
from run_causal_relay14_sq_double_dissoc import (  # noqa: E402
    forward_qwen_prefix_batch_lps,
    partial_fwd_bwd_qwen_prefix_batch_kl,
)
from run_causal_relay19_depth_restoration import eval_at_layer, verify_arm_grads_at_layer  # noqa: E402
from run_causal_relay21_sq_depth_restoration import CR21_NPZ, prep_s_features, unpack_seq  # noqa: E402
from run_causal_relay22_sq_sweetspot import CR22_MAP_NPZ, CR22_META_JSON, _load_font, _pair_avg  # noqa: E402

CR24_NPZ = TMP_ROOT / "causal_relay_24_cache" / "sq_fine_grid_and_maps.npz"
CR24_META = TMP_ROOT / "causal_relay_24_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_24_ckpt"

SEEDS = [27101, 27102, 27103, 27104, 27105]
THRESHOLDS = {"H1": 0.25, "H2": 0.20, "H3": 0.20, "H4": 2.00}
DEPTHS = (14, 16, 18)

# (arm_name, dst_layer, map_source, map_key)
ARM_SPECS: List[Tuple[str, int, str, str]] = [
    ("S18_orth_Q14", 14, "cr24", "W_orth_S18_to_Q14"),
    ("S18_orth_Q16", 16, "cr22", "W_orth_S18_to_Q16"),
    ("S18_ridge_Q16", 16, "cr22", "W_ridge_S18_to_Q16"),
    ("S18_orth_Q18", 18, "cr24", "W_orth_S18_to_Q18"),
]


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "kl_beta": KL_BETA,
        "wd": LORA_WD,
        "lr_start": LORA_LR_START,
        "lr_end": LORA_LR_END,
        "thresholds": THRESHOLDS,
        "arm_specs": ARM_SPECS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def render_chart_24(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: _load_font(s, bold=True)  # noqa: E731
    fm = _load_font(12, bold=False)
    fms = _load_font(11, bold=False)

    d.text((28, 14), "CAUSAL-RELAY-24 -- FINE-GRID S18 -> Q{14,16,18} & SCALE-MATCHED W_ridge vs W_orth AT Q16", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "Zero-dict | med||XW||=1.0 train-scaled | 4.6 KB FP16 K=4 tail4 | 11,778p | 5 seeds 27101..27105 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 v2 logP orth-ridge Q16 > 0.25", "H1_v2_Q16_orth_minus_ridge_logp", 0.25, rep["hypotheses"]["H1"]["supported"]),
        ("H2 OOT dsym Q14-Q16 > 0.20", "H2_oot_Q14_minus_Q16_dsym", 0.20, rep["hypotheses"]["H2"]["supported"]),
        ("H3 OOT dsym Q18-Q16 > 0.20", "H3_oot_Q18_minus_Q16_dsym", 0.20, rep["hypotheses"]["H3"]["supported"]),
        ("H4 v2 logP Q16-nosnd > 2.00", "H4_v2_Q16_orth_minus_nosnd_logp", 2.00, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.5, 0.0, 2.2]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.35, max(all_v) + 0.65
    px0, px1 = 305, 728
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
    d.text((42, 412), "H1/H4: 32 pairs; H2/H3: 12 exact sym pairs. Yellow = pre-reg thr.", fill=(154, 174, 216), font=fms)

    # Panel 2: Fine-grid Q18 -> Q16 -> Q14 curves (with Q16 ridge marker!)
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Fine-Grid Trade-off: Q18 -> Q16 -> Q14 (+ Q16 ridge*)", fill=(96, 165, 250), font=fb(14))
    v2s, oots, ca = rep["v2_summary_5seed"], rep["oot_summary_5seed"], rep["ctx_anc_copy_head_audit"]
    ord_arms = ("S18_orth_Q18", "S18_orth_Q16", "S18_orth_Q14")
    lx0, lx1, ly0, ly1 = 846, 1148, 154, 386
    rx0, rx1 = 1220, 1502
    d.text((lx0, 118), "Target logP (higher=better)", fill=(200, 215, 240), font=fms)
    d.rectangle([lx0, ly0, lx1, ly1], outline=(48, 66, 108), width=1)
    pmin, pmax = -7.5, -2.0
    mp = lambda v: ly1 - (v - pmin) / (pmax - pmin) * (ly1 - ly0)  # noqa: E731
    for gv in (-7, -6, -5, -4, -3):
        yy = mp(gv)
        d.line([lx0, yy, lx1, yy], fill=(28, 40, 68), width=1)
        d.text((lx0 - 28, yy - 6), f"{gv}", fill=(154, 174, 216), font=fms)
    xs_l = [lx0 + 44, (lx0 + lx1) * 0.5, lx1 - 44]
    for xi, lbl in zip(xs_l, ("Q18\n(6L)", "Q16\n(8L)", "Q14\n(10L)")):
        for li, ln in enumerate(lbl.split("\n")):
            d.text((xi - 14, ly1 + 8 + li * 13), ln, fill=(224, 232, 248), font=fms)
    for lbl, vals, col, dy in (
        ("v2", [v2s[a]["mean_target_logp"]["mean"] for a in ord_arms], (52, 211, 153), -18),
        ("OOT", [oots[a]["mean_target_logp"]["mean"] for a in ord_arms], (251, 191, 36), 8),
    ):
        pts = [(x, mp(v)) for x, v in zip(xs_l, vals)]
        d.line(pts, fill=col, width=3)
        for (px, py), v in zip(pts, vals):
            d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col)
            d.text((px - 18, max(ly0 + 2, min(ly1 - 14, py + dy))), f"{v:.2f}", fill=col, font=fms)
    # Mark ridge Q16
    rv2, root_ = v2s["S18_ridge_Q16"]["mean_target_logp"]["mean"], oots["S18_ridge_Q16"]["mean_target_logp"]["mean"]
    d.rectangle([xs_l[1] - 5, mp(rv2) - 5, xs_l[1] + 5, mp(rv2) + 5], fill=(167, 139, 250))
    d.text((xs_l[1] + 8, mp(rv2) - 6), f"r:{rv2:.2f}", fill=(167, 139, 250), font=fms)
    d.rectangle([xs_l[1] - 5, mp(root_) - 5, xs_l[1] + 5, mp(root_) + 5], fill=(192, 132, 252))
    d.text((xs_l[1] + 8, mp(root_) - 6), f"r:{root_:.2f}", fill=(192, 132, 252), font=fms)

    d.text((rx0, 118), "OOT T5% vs ALT>TGT% (0-100)", fill=(200, 215, 240), font=fms)
    d.rectangle([rx0, ly0, rx1, ly1], outline=(48, 66, 108), width=1)
    mq = lambda pct: ly1 - pct / 100.0 * (ly1 - ly0)  # noqa: E731
    for gv in (0, 25, 50, 75, 100):
        yy = mq(gv)
        d.line([rx0, yy, rx1, yy], fill=(28, 40, 68), width=1)
        d.text((rx0 - 32, yy - 6), f"{gv}%", fill=(154, 174, 216), font=fms)
    xs_r = [rx0 + 42, (rx0 + rx1) * 0.5, rx1 - 42]
    for xi, lbl in zip(xs_r, ("Q18\n(6L)", "Q16\n(8L)", "Q14\n(10L)")):
        for li, ln in enumerate(lbl.split("\n")):
            d.text((xi - 14, ly1 + 8 + li * 13), ln, fill=(224, 232, 248), font=fms)
    for lbl, vals, col, dy in (
        ("ALT>T", [ca[a]["alt_gt_tgt_pct"] for a in ord_arms], (248, 113, 113), -16),
        ("v2Bin", [v2s[a]["binary_pair_acc_pct"]["mean"] for a in ord_arms], (96, 165, 250), 8),
        ("OOT5", [oots[a]["top5_pct"]["mean"] for a in ord_arms], (52, 211, 153), -16),
    ):
        pts = [(x, mq(v)) for x, v in zip(xs_r, vals)]
        d.line(pts, fill=col, width=3)
        for (px, py), v in zip(pts, vals):
            d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col)
            d.text((px - 12, max(ly0 + 2, min(ly1 - 14, py + dy))), f"{v:.0f}", fill=col, font=fms)
    d.text((798, 428), "Square 'r:' = S18_ridge_Q16. Right: red=ALT>T, blue=v2 Bin, green=OOT T5.", fill=(154, 174, 216), font=fms)

    # Panel 3: Per-family delta_sym bar chart across all 4 arms
    d.rounded_rectangle([24, 476, 756, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Per-Family delta_sym (nats): Q18, Q16 orth/ridge, Q14", fill=(167, 139, 250), font=fb(14))
    bar_arms = [
        ("Q18_orth", "S18_orth_Q18", (248, 113, 113)),
        ("Q16_orth", "S18_orth_Q16", (251, 191, 36)),
        ("Q16_ridge", "S18_ridge_Q16", (167, 139, 250)),
        ("Q14_orth", "S18_orth_Q14", (52, 211, 153)),
    ]
    for si, (slbl, _, scol) in enumerate(bar_arms):
        lx = 48 + si * 170
        d.rectangle([lx, 522, lx + 14, 536], fill=scol)
        d.text((lx + 20, 522), slbl, fill=(224, 232, 248), font=fm)
    f_specs = [
        ("v2:neg", "v2", "neg_polarity"),
        ("v2:act", "v2", "role_binding"),
        ("v2:upd", "v2", "update_overwrite"),
        ("v2:anc", "v2", "context_anchor"),
        ("OOT:neg", "oot", "neg_polarity"),
        ("OOT:pas", "oot", "role_binding"),
        ("OOT:upd", "oot", "update_overwrite"),
    ]
    vals_mat = []
    for _, ak, _ in bar_arms:
        vp = aggs[f"EXP_v2_{ak}_dsym"]["per_family_means"]
        op = aggs[f"EXP_oot_{ak}_dsym"]["per_family_means"]
        vals_mat.append([vp[fn] if sp == "v2" else op[fn] for _, sp, fn in f_specs])
    all_fv = [v for row in vals_mat for v in row]
    vmin, vmax = min(-2.5, min(all_fv) - 0.6), max(6.5, max(all_fv) + 0.9)
    by0, by1 = 556, 836
    my = lambda v: by1 - (v - vmin) / (vmax - vmin) * (by1 - by0)  # noqa: E731
    d.rectangle([62, by0, 738, by1], outline=(48, 66, 108), width=1)
    d.line([62, my(0), 738, my(0)], fill=(120, 145, 190), width=1)
    d.text((34, my(0) - 6), "0", fill=(154, 174, 216), font=fms)
    gw = (738 - 62) / len(f_specs)
    bw = 17
    for fi, (fl, _, _) in enumerate(f_specs):
        cx = 62 + fi * gw + gw * 0.5
        d.text((cx - 24, by1 + 10), fl, fill=(224, 232, 248), font=fms)
        for si, (_, _, scol) in enumerate(bar_arms):
            val = vals_mat[si][fi]
            x0 = cx + (si - 2.0) * (bw + 2) + 1
            y0, y1 = min(my(0), my(val)), max(my(0), my(val))
            d.rectangle([x0, y0, x0 + bw, y1], fill=scol)
            if fi in (3, 5) or (fi == 1 and si in (1, 2)):
                ty = y0 - 13 if val >= 0 else y1 + 2
                d.text((x0 - 2, max(by0 + 2, min(by1 - 13, ty))), f"{val:+.1f}", fill=scol, font=fms)

    # Panel 4: Summary table
    d.rounded_rectangle([780, 476, 1536, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. v2 & OOT Summary (5-Seed Mean) | ALT>T, ||dW|| & Neutral R^2", fill=(251, 191, 36), font=fb(14))
    d.text((798, 522), "Arm           v2 T1/T5   Bin   logP  d_sym   OOT T1/T5  Bin   logP  ALT>T ||dW||", fill=(154, 174, 216), font=fms)
    d.line([798, 542, 1516, 542], fill=(48, 66, 108), width=1)
    for ri, (ak, col) in enumerate((
        ("S18_orth_Q14", (52, 211, 153)),
        ("S18_orth_Q16", (251, 191, 36)),
        ("S18_ridge_Q16", (167, 139, 250)),
        ("S18_orth_Q18", (248, 113, 113)),
        ("nosnd_Q16", (148, 163, 184)),
    )):
        y = 556 + ri * 34
        vm, om = v2s[ak], oots[ak]
        alt_s = f"{ca[ak]['alt_gt_tgt_pct']:4.0f}%" if ak in ca else "   --"
        line = (
            f"{ak:<13s} {vm['top1_pct']['mean']:4.1f}/{vm['top5_pct']['mean']:4.1f}  "
            f"{vm['binary_pair_acc_pct']['mean']:4.1f}  {vm['mean_target_logp']['mean']:+5.2f}  "
            f"{vm['delta_sym_mean']['mean']:+5.2f}  {om['top1_pct']['mean']:4.1f}/{om['top5_pct']['mean']:4.1f}  "
            f"{om['binary_pair_acc_pct']['mean']:4.1f}  {om['mean_target_logp']['mean']:+5.2f}  "
            f"{alt_s} {vm['delta_w_fro']['mean']:5.2f}"
        )
        d.text((798, y), line, fill=col, font=fms)
    d.line([798, 734, 1516, 734], fill=(48, 66, 108), width=1)
    d.text((798, 748), "Zero-shot W_base (0 train steps, v2):", fill=(96, 165, 250), font=fms)
    for zi, (ak, zm) in enumerate(rep["zeroshot_v2"].items()):
        d.text(
            (798, 770 + zi * 20),
            f"  {ak:<13s}: T1/T5={zm['top1_pct']:4.1f}/{zm['top5_pct']:4.1f}% bin={zm['binary_pair_acc_pct']:5.1f}% logP={zm['mean_target_logp']:+5.2f} d={float(np.mean(zm['delta_sym'])):+5.2f}",
            fill=(200, 215, 240),
            font=fms,
        )
    r2s = rep["design"]["neutral_r2"]
    d.text((798, 860), f"Neutral R^2 (orth/ridge): Q14 {r2s['Q14_orth']:.3f}/{r2s['Q14_ridge']:.3f} | Q16 {r2s['Q16_orth']:.3f}/{r2s['Q16_ridge']:.3f} | Q18 {r2s['Q18_orth']:.3f}/{r2s['Q18_ridge']:.3f}", fill=(180, 198, 232), font=fms)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return file_sha256(out_png)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-grads", action="store_true")
    ap.add_argument("--resume-sig", default="")
    args = ap.parse_args()

    assert 0.0 <= KL_BETA <= 1.0, f"KL_BETA must lie in [0, 1], got {KL_BETA}"
    t0 = time.perf_counter()
    sig = args.resume_sig or compute_run_signature()
    print(f"[CR24] Starting CAUSAL-RELAY-24 (sig={sig}, check_grads={args.check_grads})", flush=True)

    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    q_tok = ExactBPETokenizer(QWEN_DIR / "tokenizer.json")
    for sk in ("train_tasks", "heldout_tasks"):
        for t in v2[sk]:
            t["target_id"] = int(q_tok.encode(" " + t["target"])[0])
            t["alt_id"] = int(q_tok.encode(" " + t["alt_target"])[0])
    for t in oot["tasks"]:
        t["target_id"] = int(q_tok.encode(" " + t["target"])[0])
        t["alt_id"] = int(q_tok.encode(" " + t["alt_target"])[0])

    c21 = np.load(CR21_NPZ)
    c22 = np.load(CR22_MAP_NPZ)
    c24 = np.load(CR24_NPZ)
    c22_meta = json.loads(CR22_META_JSON.read_text(encoding="utf-8"))
    c24_meta = json.loads(CR24_META.read_text(encoding="utf-8"))
    qz = np.load(QWEN_RECV_NPZ)

    tr_b16_18 = _unpack_bounds(qz, "tr", (16, 18))
    ho_b16_18 = _unpack_bounds(qz, "ho", (16, 18))
    oot_b16_18 = _unpack_bounds(qz, "oot", (16, 18))
    tr_b14 = _unpack_bounds(c24, "tr", (14,))
    ho_b14 = _unpack_bounds(c24, "ho", (14,))
    oot_b14 = _unpack_bounds(c24, "oot", (14,))
    tr_bnds = [{**a, **b} for a, b in zip(tr_b14, tr_b16_18)]
    ho_bnds = [{**a, **b} for a, b in zip(ho_b14, ho_b16_18)]
    oot_bnds = [{**a, **b} for a, b in zip(oot_b14, oot_b16_18)]

    dst_norms = {
        L: float(np.median([np.linalg.norm(b[L][t]) for b in tr_bnds for t in range(1, b[L].shape[0])]))
        for L in DEPTHS
    }
    print(f"[CR24] dst_norms={ {L: round(v, 4) for L, v in dst_norms.items()} }", flush=True)

    q_emb_mm = load_qwen_emb_f32_mmap(create_if_missing=True)
    q_eng = QwenReceiverEngine(tail_start=min(DEPTHS), emb_f32=q_emb_mm)

    tr_seq = unpack_seq(c21["tr_L18"], c21["tr_lens"])
    ho_seq = unpack_seq(c21["ho_L18"], c21["ho_lens"])
    oot_seq = unpack_seq(c21["oot_L18"], c21["oot_lens"])
    mu_s = c21["mu_S_L18"].astype(np.float32)
    c_s = float(c21["c_S_L18"][0])
    feat_tr = prep_s_features(tr_seq, mu_s, c_s)
    feat_ho = prep_s_features(ho_seq, mu_s, c_s)
    feat_oot = prep_s_features(oot_seq, mu_s, c_s)

    # Train-only med||XW|| = 1.0000 scaling across ALL 4 arms (critical for W_ridge_S18->Q16,
    # whose raw norm is 0.091 vs W_orth's 1.044 — matches C46 fix symmetrically!)
    X_tr_all = np.concatenate(feat_tr, axis=0)
    W_map: Dict[str, np.ndarray] = {}
    w_scale_meta: Dict[str, Dict[str, float]] = {}
    for nm, _dL, msrc, mkey in ARM_SPECS:
        mz = c22 if msrc == "cr22" else c24
        W_raw = mz[mkey].astype(np.float32)
        raw_med = float(np.median(np.linalg.norm(X_tr_all @ W_raw, axis=1)))
        W_sc = (W_raw / np.float32(raw_med + 1e-12)).astype(np.float32)
        sc_med = float(np.median(np.linalg.norm(X_tr_all @ W_sc, axis=1)))
        W_map[nm] = W_sc
        w_scale_meta[nm] = {"raw_med_xw_norm": round(raw_med, 4), "scaled_med_xw_norm": round(sc_med, 4), "raw_w_fro": round(float(np.linalg.norm(W_raw)), 4)}
        print(f"  [scale] {nm}: med||XW|| {raw_med:.3f} -> {sc_med:.4f} (||W_raw||_F={np.linalg.norm(W_raw):.2f})", flush=True)

    p0_tr_by_L: Dict[int, List[np.ndarray]] = {}
    for L in DEPTHS:
        p0_list = []
        for i in range(len(v2["train_tasks"])):
            h_z = splice_after_sink(tr_bnds[i][L], np.zeros((4, 896), dtype=np.float32))
            p0_list.append(np.exp(forward_qwen_prefix_batch_lps(q_eng, [h_z], L)[0]).astype(np.float32))
        p0_tr_by_L[L] = p0_list

    # 20/20 steepest-direction gradient checks across all 4 arms (train_idx=1 per C45)
    grad_idx = 1
    grad_checks: Dict[str, float] = {}
    for nm, dL, _msrc, _mkey in ARM_SPECS:
        net_chk = PrefixLoRAStitcher(W_map[nm], dst_norms[dL], seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        gc = verify_arm_grads_at_layer(q_eng, dL, nm, net_chk, feat_tr[grad_idx], tr_bnds[grad_idx][dL], v2["train_tasks"][grad_idx]["target_id"], p0_tr_by_L[dL][grad_idx])
        grad_checks.update(gc)
        print(f"  [grad OK] {nm} ({net_chk.n_params()}p, L{dL}..L23): {gc}", flush=True)

    if args.check_grads:
        print(f"[CR24] --check-grads PASSED ({len(grad_checks)}/{len(grad_checks)} checks < 0.01).", flush=True)
        return 0

    pm_ho = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    pm_oot = {a: b for a, b in oot["pairs"]} | {b: a for a, b in oot["pairs"]}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]
    oot_fams = [t["family"] for t in oot["tasks"]]

    zs_v2: Dict[str, Any] = {}
    for nm, dL, _msrc, _mkey in ARM_SPECS:
        net_0 = PrefixLoRAStitcher(W_map[nm], dst_norms[dL], seed=0)
        p_ho0 = [net_0.forward_slots(x)[0] for x in feat_ho]
        ev0 = eval_at_layer(q_eng, dL, p_ho0, v2["heldout_tasks"], pm_ho, ho_bnds, net=net_0, track_copy_anc=True)
        zs_v2[nm] = ev0
        print(f"  [ZS {nm}] v2 T1/T5={ev0['top1_pct']:4.1f}/{ev0['top5_pct']:4.1f}% bin={ev0['binary_pair_acc_pct']:5.1f}% logP={ev0['mean_target_logp']:+.2f} d={float(np.mean(ev0['delta_sym'])):+.3f}", flush=True)

    net_z = PrefixLoRAStitcher(W_map["S18_orth_Q16"], dst_norms[16], seed=0)
    z_ho = [np.zeros((4, 896), dtype=np.float32) for _ in feat_ho]
    z_oot = [np.zeros((4, 896), dtype=np.float32) for _ in feat_oot]
    ev_nosnd_v2 = eval_at_layer(q_eng, 16, z_ho, v2["heldout_tasks"], pm_ho, ho_bnds, net=net_z, track_copy_anc=False)
    ev_nosnd_oot = eval_at_layer(q_eng, 16, z_oot, oot["tasks"], pm_oot, oot_bnds, net=net_z, track_copy_anc=False)
    ev_nosnd_v2["delta_w_fro"] = 0.0
    ev_nosnd_oot["delta_w_fro"] = 0.0
    print(f"  [nosnd_Q16] v2 logP={ev_nosnd_v2['mean_target_logp']:+.2f} | OOT logP={ev_nosnd_oot['mean_target_logp']:+.2f}", flush=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    all_keys = [a[0] for a in ARM_SPECS] + ["nosnd_Q16"]
    v2_res: Dict[str, List[Dict[str, Any]]] = {k: [] for k in all_keys}
    oot_res: Dict[str, List[Dict[str, Any]]] = {k: [] for k in all_keys}
    for _ in SEEDS:
        v2_res["nosnd_Q16"].append(ev_nosnd_v2)
        oot_res["nosnd_Q16"].append(ev_nosnd_oot)

    n_tr = len(v2["train_tasks"])
    tr_tids = [t["target_id"] for t in v2["train_tasks"]]

    for a_idx, (nm, dL, _msrc, _mkey) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        print(f"  [ARM {nm}] S18->Q{dL} lr={LORA_LR_START}->{LORA_LR_END} kl={KL_BETA} wd={LORA_WD} ep={FIXED_EPOCHS}", flush=True)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") == sig:
                    v2_res[nm].append(ck["v2"])
                    oot_res[nm].append(ck["oot"])
                    print(f"    s={sd}: [CACHED] v2 d={np.mean(ck['v2']['delta_sym']):+.3f} OOT d={np.mean(ck['oot']['delta_sym']):+.3f}", flush=True)
                    continue

            net = PrefixLoRAStitcher(W_map[nm], dst_norms[dL], seed=derive_stream_seed(sd, 14100 + a_idx * 10))
            rng_tr = derive_stream_rng(sd, 14200 + a_idx * 10)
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
                        p_s, c_s = net.forward_slots(feat_tr[int(idx)])
                        caches.append(c_s)
                        h_list.append(splice_after_sink(tr_bnds[int(idx)][dL], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        btids.append(tr_tids[int(idx)])
                        bp0.append(p0_tr_by_L[dL][int(idx)])
                    _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, h_list, k_lens, dL, btids, bp0, KL_BETA)
                    acc_g = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for c_s, d_p in zip(caches, dh_ps):
                        gi = net.backward_slots(d_p, c_s)
                        for k in net.names:
                            acc_g[k] += gi[k]
                    inv_b = np.float32(1.0 / len(idxs))
                    for k in net.names:
                        acc_g[k] *= inv_b
                    net.step_adamw(acc_g, lr, LORA_WD)

            dw = round(net.delta_w_fro(), 5)
            p_ho = [net.forward_slots(x)[0] for x in feat_ho]
            p_oot = [net.forward_slots(x)[0] for x in feat_oot]
            ev_v2 = eval_at_layer(q_eng, dL, p_ho, v2["heldout_tasks"], pm_ho, ho_bnds, net=net, track_copy_anc=True)
            ev_oot = eval_at_layer(q_eng, dL, p_oot, oot["tasks"], pm_oot, oot_bnds, net=net, track_copy_anc=False)
            ev_v2["delta_w_fro"] = dw
            ev_oot["delta_w_fro"] = dw

            ck_obj = {"run_signature": sig, "arm": nm, "seed": sd, "n_params": net.n_params(), "v2": ev_v2, "oot": ev_oot}
            tmp_p = ck_path.with_suffix(".tmp")
            tmp_p.write_text(json.dumps(ck_obj), encoding="utf-8")
            tmp_p.replace(ck_path)
            v2_res[nm].append(ev_v2)
            oot_res[nm].append(ev_oot)
            print(
                f"    s={sd}: v2 T1/T5={ev_v2['top1_pct']:4.1f}/{ev_v2['top5_pct']:4.1f}% bin={ev_v2['binary_pair_acc_pct']:5.1f}% "
                f"logP={ev_v2['mean_target_logp']:+.2f} d={float(np.mean(ev_v2['delta_sym'])):+.3f} ALT>T={ev_v2['ctx_anc_copy']['alt_gt_tgt_pct']:.0f}% | "
                f"OOT T1/T5={ev_oot['top1_pct']:4.1f}/{ev_oot['top5_pct']:4.1f}% bin={ev_oot['binary_pair_acc_pct']:5.1f}% "
                f"logP={ev_oot['mean_target_logp']:+.2f} d={float(np.mean(ev_oot['delta_sym'])):+.3f} ||dW||={dw:.3f}",
                flush=True,
            )
        print(f"    [{nm}] done in {time.perf_counter()-t_arm:.1f}s", flush=True)

    def summarize(res_map: Mapping[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for nm in all_keys:
            rs = res_map[nm]
            out[nm] = {
                "n_params": 0 if nm == "nosnd_Q16" else 11778,
                "top1_pct": student_t_ci95([r["top1_pct"] for r in rs]),
                "top5_pct": student_t_ci95([r["top5_pct"] for r in rs]),
                "mean_target_logp": student_t_ci95([r["mean_target_logp"] for r in rs]),
                "binary_pair_acc_pct": student_t_ci95([r["binary_pair_acc_pct"] for r in rs]),
                "answer_switch_rate_pct": student_t_ci95([r["answer_switch_rate_pct"] for r in rs]),
                "delta_sym_mean": student_t_ci95([float(np.mean(r["delta_sym"])) for r in rs]),
                "learned_alpha": student_t_ci95([r["learned_alpha"] for r in rs]),
                "learned_scale": student_t_ci95([r["learned_scale"] for r in rs]),
                "delta_w_fro": student_t_ci95([r["delta_w_fro"] for r in rs]),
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

    vm_ds = {k: np.asarray([r["delta_sym"] for r in v2_res[k]], dtype=np.float64) for k in all_keys}
    vm_lp = {k: np.asarray([r["gold_target_logp"] for r in v2_res[k]], dtype=np.float64) for k in all_keys}
    om_ds = {k: np.asarray([r["delta_sym"] for r in oot_res[k]], dtype=np.float64) for k in all_keys}
    om_lp = {k: np.asarray([r["gold_target_logp"] for r in oot_res[k]], dtype=np.float64) for k in all_keys}
    anc_idx = [i for i, f in enumerate(ho_fams) if f == "context_anchor"]
    anc_fams = ["context_anchor"] * len(anc_idx)

    aggs: Dict[str, Any] = {
        "H1_v2_Q16_orth_minus_ridge_logp": mat_agg(vm_lp["S18_orth_Q16"] - vm_lp["S18_ridge_Q16"], ho_fams, FAMILIES, 0),
        "H2_oot_Q14_minus_Q16_dsym": mat_agg(om_ds["S18_orth_Q14"] - om_ds["S18_orth_Q16"], oot_fams, OOT_FAMILIES, 1),
        "H3_oot_Q18_minus_Q16_dsym": mat_agg(om_ds["S18_orth_Q18"] - om_ds["S18_orth_Q16"], oot_fams, OOT_FAMILIES, 2),
        "H4_v2_Q16_orth_minus_nosnd_logp": mat_agg(vm_lp["S18_orth_Q16"] - vm_lp["nosnd_Q16"], ho_fams, FAMILIES, 3),
        "EXP_v2_Q16_orth_minus_ridge_dsym": mat_agg(vm_ds["S18_orth_Q16"] - vm_ds["S18_ridge_Q16"], ho_fams, FAMILIES, 10),
        "EXP_oot_Q16_orth_minus_ridge_logp": mat_agg(om_lp["S18_orth_Q16"] - om_lp["S18_ridge_Q16"], oot_fams, OOT_FAMILIES, 11),
        "EXP_oot_Q16_orth_minus_ridge_dsym": mat_agg(om_ds["S18_orth_Q16"] - om_ds["S18_ridge_Q16"], oot_fams, OOT_FAMILIES, 12),
        "EXP_oot_Q14_minus_Q16_logp": mat_agg(om_lp["S18_orth_Q14"] - om_lp["S18_orth_Q16"], oot_fams, OOT_FAMILIES, 13),
        "EXP_oot_Q18_minus_Q16_logp": mat_agg(om_lp["S18_orth_Q18"] - om_lp["S18_orth_Q16"], oot_fams, OOT_FAMILIES, 14),
        "EXP_v2_Q14_minus_Q16_logp": mat_agg(vm_lp["S18_orth_Q14"] - vm_lp["S18_orth_Q16"], ho_fams, FAMILIES, 15),
        "EXP_v2_Q18_minus_Q16_logp": mat_agg(vm_lp["S18_orth_Q18"] - vm_lp["S18_orth_Q16"], ho_fams, FAMILIES, 16),
        "EXP_ctx_anc_Q14_minus_Q18_dsym": mat_agg((vm_ds["S18_orth_Q14"] - vm_ds["S18_orth_Q18"])[:, anc_idx], anc_fams, ["context_anchor"], 17),
    }
    for hi_o, ak in enumerate(("S18_orth_Q14", "S18_orth_Q16", "S18_ridge_Q16", "S18_orth_Q18")):
        aggs[f"EXP_v2_{ak}_dsym"] = mat_agg(vm_ds[ak], ho_fams, FAMILIES, 30 + hi_o)
        aggs[f"EXP_oot_{ak}_dsym"] = mat_agg(om_ds[ak], oot_fams, OOT_FAMILIES, 40 + hi_o)

    ho_pair_ids = [tuple(sorted((t["id"], pm_ho[t["id"]]))) for t in v2["heldout_tasks"]]
    oot_pair_ids = [tuple(sorted((t["id"], pm_oot[t["id"]]))) for t in oot["tasks"]]
    pair_specs = {
        "H1_v2_Q16_orth_minus_ridge_logp": (False, ho_pair_ids, ho_fams),
        "H2_oot_Q14_minus_Q16_dsym": (True, oot_pair_ids, oot_fams),
        "H3_oot_Q18_minus_Q16_dsym": (True, oot_pair_ids, oot_fams),
        "H4_v2_Q16_orth_minus_nosnd_logp": (False, ho_pair_ids, ho_fams),
    }
    h_keys = [
        "H1_v2_Q16_orth_minus_ridge_logp",
        "H2_oot_Q14_minus_Q16_dsym",
        "H3_oot_Q18_minus_Q16_dsym",
        "H4_v2_Q16_orth_minus_nosnd_logp",
    ]
    raw_ps = []
    pair_raw_ps = []
    for hi, hk in enumerate(h_keys):
        item_eff = aggs[hk]["_item_eff"]
        sf = sign_flip_pvalue(item_eff, hi)
        aggs[hk]["sign_flip"] = sf
        raw_ps.append(float(sf["p_value"]))
        is_sym, pids, pfams = pair_specs[hk]
        if is_sym:
            pl = pair_level_summary(item_eff, pids, fams=pfams, alternative="greater", effect_index=hi)
        else:
            pvals, upids, upfams = _pair_avg(item_eff, pids, pfams)
            pl = pair_level_summary(
                [v for v in pvals for _ in (0, 1)],
                [p for p in upids for _ in (0, 1)],
                fams=[f for f in upfams for _ in (0, 1)],
                alternative="greater",
                effect_index=hi,
            )
            assert pl["n_pairs"] == len(pvals)
        aggs[hk]["pair_level"] = pl
        pair_raw_ps.append(float(pl["p_value"]))

    holm_ps = holm_adjust(raw_ps)
    pair_holm_ps = holm_adjust(pair_raw_ps)
    hypotheses: Dict[str, Any] = {}
    for hi, (hname, hk) in enumerate(zip(("H1", "H2", "H3", "H4"), h_keys)):
        aggs[hk]["holm_p_value"] = holm_ps[hi]
        aggs[hk]["pair_level_holm_p_value"] = pair_holm_ps[hi]
        hypotheses[hname] = evaluate_decision_rule(
            seed_means=aggs[hk]["seed_means"],
            seed_ci=aggs[hk]["seed_t_ci95"],
            boot_ci=aggs[hk]["pair_level"]["pair_bootstrap_ci95"],
            threshold=THRESHOLDS[hname],
            holm_p=pair_holm_ps[hi],
        )
    for d_ag in aggs.values():
        d_ag.pop("_item_eff", None)

    out_png = ASSETS_DIR / "causal_relay_24_sq_fine_and_ridge.png"
    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/24.0",
        "study_id": "CAUSAL-RELAY-24",
        "direction": "Fine-grid SmolLM2 L18 -> Qwen2.5 L{14,16,18} + scale-matched W_ridge vs W_orth at Q16",
        "run_signature": sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "internal_self_reported",
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "design": {
            "in_template_sha256": EXPECTED_SPLIT_SHA,
            "oot_split_sha256": EXPECTED_OOT_SHA,
            "depths": list(DEPTHS),
            "dst_norms": {str(L): round(v, 4) for L, v in dst_norms.items()},
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "kl_beta": KL_BETA,
            "wd": LORA_WD,
            "lr_start": LORA_LR_START,
            "lr_end": LORA_LR_END,
            "prefix_fp16_bytes_K4_S": 4 * 576 * 2,
            "thresholds_nats": THRESHOLDS,
            "neutral_r2": {
                "Q14_orth": round(float(c24_meta["maps"]["S18_to_Q14"]["orth_val_r2_centered"]), 5),
                "Q14_ridge": round(float(c24_meta["maps"]["S18_to_Q14"]["ridge_val_r2_centered"]), 5),
                "Q16_orth": round(float(c22_meta["map_S18_to_Q16"]["orth_val_r2_centered"]), 5),
                "Q16_ridge": round(float(c22_meta["map_S18_to_Q16"]["ridge_val_r2_centered"]), 5),
                "Q18_orth": round(float(c24_meta["maps"]["S18_to_Q18"]["orth_val_r2_centered"]), 5),
                "Q18_ridge": round(float(c24_meta["maps"]["S18_to_Q18"]["ridge_val_r2_centered"]), 5),
            },
            "w_train_scaling": w_scale_meta,
            "maps_meta": c24_meta["maps"],
            "grad_checks": grad_checks,
        },
        "ctx_anc_copy_head_audit": {ak: mean_copy(v2_res[ak]) for ak in ("S18_orth_Q14", "S18_orth_Q16", "S18_ridge_Q16", "S18_orth_Q18")},
        "zeroshot_v2": zs_v2,
        "v2_summary_5seed": summarize(v2_res),
        "oot_summary_5seed": summarize(oot_res),
        "aggregates": aggs,
        "hypotheses": hypotheses,
        "figure_path": "assets/causal_relay_24_sq_fine_and_ridge.png",
    }
    out_json = BENCH_DIR / "causal_relay_24_report.json"
    write_strict_json(out_json, rep)
    fig_sha: str | None = None
    try:
        fig_sha = render_chart_24(rep, out_png)
        rep["figure_sha256"] = fig_sha
        write_strict_json(out_json, rep)
    except Exception as exc:  # pragma: no cover - defensive fallback
        print(f"[CR24] WARNING: chart rendering failed ({exc}); report JSON already saved.", flush=True)

    print(f"\n[CR24] DONE in {rep['runtime_seconds']:.1f}s -> {out_json}", flush=True)
    for hname, hk in zip(("H1", "H2", "H3", "H4"), h_keys):
        a = aggs[hk]
        ci = a["seed_t_ci95"]
        h = hypotheses[hname]
        print(
            f"  {hname} ({hk}): {ci['mean']:+.4f} t=[{ci['low']:+.4f},{ci['high']:+.4f}] "
            f"({a['positive_seeds']}/5, pair Holm p={a['pair_level_holm_p_value']:.5f}, legacy item Holm p={a['holm_p_value']:.5f}) -> {'PASS' if h['supported'] else 'FAIL'} {h['failed_criteria']}",
            flush=True,
        )
    print(f"  figure_sha256={fig_sha}", flush=True)
    print(f"  report_sha256={file_sha256(out_json)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
