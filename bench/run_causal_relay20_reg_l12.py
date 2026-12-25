#!/usr/bin/env python3
"""CAUSAL-RELAY-20 (C43): Regularized L12 depth restoration — can strong KL/WD or 2-param
calibration keep C42's copy-head cure (ALT>TGT ~26%, ctx_anc > 0) while rescuing OOT generation
from 3.3% T1 / 10.8% T5 / -5.94 logP?

Follow-up to CAUSAL-RELAY-19 (C42):
  - At Qwen2.5 L12 (12L, skip 0), C42 cured copy-head bias (ALT>TGT 100.0% -> 26.25%,
    ctx_anc -3.860 -> +0.919, v2 bin 62.5% -> 82.2%, OOT neg_pol -0.112 -> +0.324),
    yet 14,338p x ep=8 (kl_beta=0.50, wd=0.05, lr=0.006->0.001) overfit 64 v2 rows and
    collapsed unseen OOT generation to 3.33% T1 / 10.83% T5 / -5.940 logP.
  - Here, sender AND receiver are FIXED at `Qwen2.5 L12 K=4 tail4 (I_896) -> Qwen2.5 L12`
    (zero new HF downloads, zero new extractions). Only regularization/capacity varies:
      * `L12_base` (14,338p, ep=8, kl_beta=0.50, wd=0.05, lr=0.006->0.001) -- exact C42 control
        (also snapshots free `L12_base_ep2` and `L12_base_ep4` inside the same loop!)
      * `L12_kl2`  (14,338p, ep=8, kl_beta=0.85, wd=0.20, lr=0.004->0.0005) -- strong KL + WD + gentler LR
        (FIXED 2026-12-25: prior commit 540d07a sig=f6ae738958d3accd mistakenly set kl_beta=2.00 inside
         convex blend `(1-kl_beta)*CE + kl_beta*KL`, inverting CE to `-1.0*CE + 2.0*KL`, and used
         lr=0.02->0.002 which was 3.3x/2.0x higher than L12_base. Do NOT reuse sig=f6ae738958d3accd ckpts.)
        (also snapshots free `L12_kl2_ep4`!)
      * `L12_cal2` (2p: gate g + log_s only, LoRA A/B frozen at 0, ep=8, kl_beta=0.50, lr=0.006->0.001)
      * `nosnd_L12` (zero-sender control, 0 training steps)

Pre-registered confirmatory hypotheses (5 fresh seeds `23101..23105`, Holm-adjusted pair-level
exact/MC sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 positive seeds; legacy item-level
stats also emitted for reference):
  - H1 (L12_kl2 rescues OOT logP, n=24 items / 12 pairs):     `logP_OOT(L12_kl2) - logP_OOT(L12_base) > 1.50 nats`
  - H2 (L12_kl2 rescues OOT d_sym, n=24 items / 12 pairs):    `d_sym_OOT(L12_kl2) - d_sym_OOT(L12_base) > 0.25 nats`
  - H3 (L12_kl2 keeps ctx_anc cured, n=16 items / 8 pairs):   `d_sym_anc(L12_kl2) > 0.20 nats`
  - H4 (2-param L12_cal2 rescues OOT logP, n=24 / 12 pairs):  `logP_OOT(L12_cal2) - logP_OOT(L12_base) > 1.50 nats`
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
from run_causal_relay11_blind_prefix import (  # noqa: E402
    GATE_CLAMP,
    LOG_S_CLAMP,
    PREFIX_CACHE_NPZ,
    PrefixLoRAStitcher,
    load_prefix_seqs,
    splice_after_sink,
)
from run_causal_relay14_sq_double_dissoc import (  # noqa: E402
    forward_qwen_prefix_batch_lps,
    partial_fwd_bwd_qwen_prefix_batch_kl,
)
from run_causal_relay18_2hop_and_samefamily import _load_font  # noqa: E402
from run_causal_relay19_depth_restoration import (  # noqa: E402
    CR18_NPZ,
    CR17_OOT_NPZ,
    eval_at_layer,
    prep_q12_features,
)

CKPT_DIR = TMP_ROOT / "causal_relay_20_ckpt"
DST_LAYER = 12
SEEDS = [23101, 23102, 23103, 23104, 23105]
THRESHOLDS = {"H1": 1.50, "H2": 0.25, "H3": 0.20, "H4": 1.50}

# (arm_name, kl_beta, wd, lr_start, lr_end, freeze_lora, snap_epochs)
# NOTE: partial_fwd_bwd_qwen_prefix_batch_kl uses convex blend (1 - kl_beta)*CE + kl_beta*KL,
# so kl_beta MUST lie in [0.0, 1.0]. L12_kl2 uses 0.85 (0.15*CE + 0.85*KL) and gentler LR
# (0.004 -> 0.0005 vs L12_base 0.006 -> 0.001).
ARM_CONFIGS: List[Dict[str, Any]] = [
    {"name": "L12_base", "kl_beta": KL_BETA, "wd": LORA_WD, "lr_start": LORA_LR_START, "lr_end": LORA_LR_END, "freeze_lora": False, "n_params": 14338, "snap_epochs": [2, 4]},
    {"name": "L12_kl2", "kl_beta": 0.85, "wd": 0.20, "lr_start": 0.004, "lr_end": 0.0005, "freeze_lora": False, "n_params": 14338, "snap_epochs": [4]},
    {"name": "L12_cal2", "kl_beta": KL_BETA, "wd": 0.0, "lr_start": LORA_LR_START, "lr_end": LORA_LR_END, "freeze_lora": True, "n_params": 2, "snap_epochs": []},
]
ALL_EVAL_KEYS = ["L12_base", "L12_base_ep2", "L12_base_ep4", "L12_kl2", "L12_kl2_ep4", "L12_cal2", "nosnd_L12"]


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "dst_layer": DST_LAYER,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "thresholds": THRESHOLDS,
        "arm_configs": ARM_CONFIGS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def render_chart_20(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: _load_font(s, bold=True)  # noqa: E731
    fm = _load_font(12, bold=False)
    fms = _load_font(11, bold=False)

    d.text((28, 14), "CAUSAL-RELAY-20 -- REGULARIZED L12: KEEPING COPY-HEAD CURE WHILE RESCUING OOT GENERATION", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "Fixed: Qwen2.5 L12 K=4 tail4 (I_896) -> Qwen2.5 L12 (12L, skip 0) | 5 seeds 23101..23105 | ep=8 (+free ep2/ep4 snaps) | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 OOT logP kl2-base > 1.50", "H1_oot_kl2_minus_base_logp", 1.50, rep["hypotheses"]["H1"]["supported"]),
        ("H2 OOT dsym kl2-base > 0.25", "H2_oot_kl2_minus_base_dsym", 0.25, rep["hypotheses"]["H2"]["supported"]),
        ("H3 v2 anc_dsym kl2   > 0.20", "H3_v2_kl2_ctx_anc_dsym", 0.20, rep["hypotheses"]["H3"]["supported"]),
        ("H4 OOT logP cal2-base > 1.50", "H4_oot_cal2_minus_base_logp", 1.50, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.5, 0.0, 2.0]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.35, max(all_v) + 0.65
    px0, px1 = 295, 728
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
    d.text((42, 412), "H1/H2/H4 test n=24 OOT items; H3 tests n=16 ctx_anc. Yellow = threshold.", fill=(154, 174, 216), font=fms)

    # Panel 2: Pareto scatter — ALT>TGT (lower=better copy-head cure) vs OOT T5% (higher=better gen)
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Copy-Head Cure vs OOT Generalization (ALT>TGT vs OOT T5%)", fill=(96, 165, 250), font=fb(14))
    sx0, sx1, sy0, sy1 = 852, 1488, 136, 386
    d.rectangle([sx0, sy0, sx1, sy1], outline=(48, 66, 108), width=1)
    for xv in (0, 25, 50, 75, 100):
        xx = sx0 + xv / 100.0 * (sx1 - sx0)
        d.line([xx, sy0, xx, sy1], fill=(28, 40, 68), width=1)
        d.text((xx - 12, sy1 + 6), f"{xv}%", fill=(154, 174, 216), font=fms)
    for yv in (0, 25, 50, 75, 100):
        yy = sy1 - yv / 100.0 * (sy1 - sy0)
        d.line([sx0, yy, sx1, yy], fill=(28, 40, 68), width=1)
        d.text((sx0 - 38, yy - 6), f"{yv}%", fill=(154, 174, 216), font=fms)
    # Ideal zone highlight: low ALT>TGT (<=40%) and high OOT T5 (>=60%)
    d.rectangle([sx0, sy0, sx0 + 0.40 * (sx1 - sx0), sy1 - 0.60 * (sy1 - sy0)], outline=(52, 211, 153), width=1)
    d.text((sx0 + 8, sy0 + 6), "IDEAL: cured + OOT", fill=(52, 211, 153), font=fms)
    ca = rep["ctx_anc_copy_head_audit"]
    oots = rep["oot_summary_5seed"]
    pts_spec = [
        ("base_ep8", ca["L12_base"]["alt_gt_tgt_pct"], oots["L12_base"]["top5_pct"]["mean"], (248, 113, 113), (-24, -20)),
        ("base_ep4", ca["L12_base_ep4"]["alt_gt_tgt_pct"], oots["L12_base_ep4"]["top5_pct"]["mean"], (251, 146, 60), (10, -8)),
        ("base_ep2", ca["L12_base_ep2"]["alt_gt_tgt_pct"], oots["L12_base_ep2"]["top5_pct"]["mean"], (251, 191, 36), (10, -14)),
        ("kl2_ep4", ca["L12_kl2_ep4"]["alt_gt_tgt_pct"], oots["L12_kl2_ep4"]["top5_pct"]["mean"], (125, 211, 252), (-22, -40)),
        ("kl2_ep8", ca["L12_kl2"]["alt_gt_tgt_pct"], oots["L12_kl2"]["top5_pct"]["mean"], (52, 211, 153), (-22, -24)),
        ("cal2_2p", ca["L12_cal2"]["alt_gt_tgt_pct"], oots["L12_cal2"]["top5_pct"]["mean"], (167, 139, 250), (-58, -14)),
        ("C42 L16*", 66.25, 75.83, (148, 163, 184), (-20, 8)),
        ("C42 L20*", 100.0, 66.67, (148, 163, 184), (-64, 8)),
    ]
    for lbl, ax, oy, col, (ox_t, oy_t) in pts_spec:
        px = sx0 + ax / 100.0 * (sx1 - sx0)
        py = sy1 - oy / 100.0 * (sy1 - sy0)
        r_p = 7 if not lbl.startswith("C42") else 5
        d.ellipse([px - r_p, py - r_p, px + r_p, py + r_p], fill=col)
        tx = max(sx0 + 2, min(sx1 - 68, px + ox_t))
        ty = max(sy0 + 2, min(sy1 - 14, py + oy_t))
        d.text((tx, ty), lbl, fill=col, font=fms)
    d.text((995, sy1 + 26), "context_anchor ALT>TGT % (lower = copy-head cured)", fill=(224, 232, 248), font=fms)
    d.text((798, 434), "*Grey reference dots = C42 same_L16 & same_L20 5-seed means (different seeds).", fill=(154, 174, 216), font=fms)

    # Panel 3: Per-family delta_sym bar chart (L12_base, L12_base_ep2, L12_kl2, L12_cal2)
    d.rounded_rectangle([24, 476, 756, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Per-Family delta_sym (nats): Regularization & 2p Control", fill=(167, 139, 250), font=fb(14))
    bar_arms = [
        ("base_ep8", "L12_base", (248, 113, 113)),
        ("base_ep2", "L12_base_ep2", (251, 191, 36)),
        ("kl2_ep8", "L12_kl2", (52, 211, 153)),
        ("cal2_2p", "L12_cal2", (167, 139, 250)),
    ]
    for si, (slbl, _, scol) in enumerate(bar_arms):
        lx = 48 + si * 165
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
    vmin, vmax = min(-2.5, min(all_fv) - 0.6), max(10.0, max(all_fv) + 1.0)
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
            if fi == 3 or (fi in (1, 2) and si in (0, 2)) or (fi == 5 and si in (0, 2)):
                ty = y0 - 13 if val >= 0 else y1 + 2
                d.text((x0 - 2, max(by0 + 2, min(by1 - 13, ty))), f"{val:+.1f}", fill=scol, font=fms)

    # Panel 4: Summary table (v2 + OOT + ALT>TGT + ||dW||_F)
    d.rounded_rectangle([780, 476, 1536, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. v2 & OOT Summary (5-Seed Mean) | ALT>TGT & ||dW||_F", fill=(251, 191, 36), font=fb(14))
    d.text((798, 522), "Arm           v2 T1/T5   Bin   logP   OOT T1/T5   Bin   logP  ALT>T ||dW||", fill=(154, 174, 216), font=fms)
    d.line([798, 542, 1516, 542], fill=(48, 66, 108), width=1)
    v2s = rep["v2_summary_5seed"]
    trows = [
        ("L12_base", (248, 113, 113)),
        ("L12_base_ep4", (251, 146, 60)),
        ("L12_base_ep2", (251, 191, 36)),
        ("L12_kl2", (52, 211, 153)),
        ("L12_kl2_ep4", (125, 211, 252)),
        ("L12_cal2", (167, 139, 250)),
        ("nosnd_L12", (148, 163, 184)),
    ]
    for ri, (ak, col) in enumerate(trows):
        y = 556 + ri * 34
        vm, om = v2s[ak], oots[ak]
        alt_s = f"{ca[ak]['alt_gt_tgt_pct']:4.0f}%" if ak in ca else "   --"
        dw_s = f"{vm['delta_w_fro']['mean']:5.2f}" if "delta_w_fro" in vm else "   --"
        line = (
            f"{ak:<13s} {vm['top1_pct']['mean']:4.1f}/{vm['top5_pct']['mean']:4.1f}  "
            f"{vm['binary_pair_acc_pct']['mean']:4.1f}  {vm['mean_target_logp']['mean']:+5.2f}  "
            f"{om['top1_pct']['mean']:4.1f}/{om['top5_pct']['mean']:4.1f}  "
            f"{om['binary_pair_acc_pct']['mean']:4.1f}  {om['mean_target_logp']['mean']:+5.2f}  "
            f"{alt_s} {dw_s}"
        )
        d.text((798, y), line, fill=col, font=fms)
    d.line([798, 804, 1516, 804], fill=(48, 66, 108), width=1)
    d.text((798, 818), "C42 ref L16: v2 57.8/87.8%, -1.97 | OOT 45.0/75.8%, -2.93 | ALT>T 66%", fill=(180, 198, 232), font=fms)
    d.text((798, 840), "C42 ref L12: v2 59.1/83.8%, -2.28 | OOT  3.3/10.8%, -5.94 | ALT>T 26%", fill=(180, 198, 232), font=fms)
    d.text((798, 864), "All arms pin Qwen2.5 pos0 sink (~1,736). Full 151,936w lm_head.", fill=(154, 174, 216), font=fms)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return file_sha256(out_png)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-grads", action="store_true")
    ap.add_argument("--resume-sig", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    sig = args.resume_sig or compute_run_signature()
    print(f"[CR20] Starting CAUSAL-RELAY-20 (sig={sig}, check_grads={args.check_grads})", flush=True)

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

    cr18 = np.load(CR18_NPZ)
    mu_q12 = cr18["mu_Q_L12"].astype(np.float32)
    c_q12 = float(cr18["c_Q_L12"][0])

    pz = np.load(PREFIX_CACHE_NPZ)
    oz = np.load(CR17_OOT_NPZ)
    qz = np.load(QWEN_RECV_NPZ)

    tr_q12 = load_prefix_seqs(pz, "tr", 12)
    ho_q12 = load_prefix_seqs(pz, "ho", 12)
    oot_q12 = [oz["oot_L12"][i, : int(oz["oot_lens"][i])].astype(np.float32) for i in range(int(oz["oot_lens"].shape[0]))]

    tr_bnds = _unpack_bounds(qz, "tr", (DST_LAYER,))
    ho_bnds = _unpack_bounds(qz, "ho", (DST_LAYER,))
    oot_bnds = _unpack_bounds(qz, "oot", (DST_LAYER,))
    dst_norm = float(np.median([np.linalg.norm(b[DST_LAYER][t]) for b in tr_bnds for t in range(1, b[DST_LAYER].shape[0])]))
    print(f"[CR20] dst_norm(L{DST_LAYER})={dst_norm:.4f}", flush=True)

    q_emb_mm = load_qwen_emb_f32_mmap(create_if_missing=True)
    q_eng = QwenReceiverEngine(tail_start=DST_LAYER, emb_f32=q_emb_mm)

    X_tr = prep_q12_features(tr_q12, mu_q12, c_q12)
    X_ho = prep_q12_features(ho_q12, mu_q12, c_q12)
    X_oot = prep_q12_features(oot_q12, mu_q12, c_q12)
    X_ho_z = prep_q12_features(ho_q12, mu_q12, c_q12, zero_s=True)
    X_oot_z = prep_q12_features(oot_q12, mu_q12, c_q12, zero_s=True)

    p0_tr: List[np.ndarray] = []
    for i in range(len(v2["train_tasks"])):
        h_z = splice_after_sink(tr_bnds[i][DST_LAYER], np.zeros((4, 896), dtype=np.float32))
        p0_tr.append(np.exp(forward_qwen_prefix_batch_lps(q_eng, [h_z], DST_LAYER)[0]).astype(np.float32))

    # Gradient checks (KL=0.50 and KL=2.00 + cal2 g/log_s!)
    I_896 = np.eye(896, dtype=np.float32)
    grad_checks: Dict[str, float] = {}
    for chk_lbl, chk_beta in (("kl05", KL_BETA), ("kl20", 2.00)):
        net_chk = PrefixLoRAStitcher(I_896, dst_norm, seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        # Re-use exact KL check inline for non-default beta
        p_s, cache = net_chk.forward_slots(X_tr[0])
        h_sp = splice_after_sink(tr_bnds[0][DST_LAYER], p_s)
        tid0 = v2["train_tasks"][0]["target_id"]
        _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [h_sp], [int(p_s.shape[0])], DST_LAYER, [tid0], [p0_tr[0]], chk_beta)
        grads = net_chk.backward_slots(dh_ps[0], cache)
        u_dh = (dh_ps[0] / (np.linalg.norm(dh_ps[0]) + 1e-12)).astype(np.float32)
        eps_dh = np.float32(2e-2)
        lp_p, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(tr_bnds[0][DST_LAYER], p_s + eps_dh * u_dh)], [4], DST_LAYER, [tid0], [p0_tr[0]], chk_beta)
        lp_m, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(tr_bnds[0][DST_LAYER], p_s - eps_dh * u_dh)], [4], DST_LAYER, [tid0], [p0_tr[0]], chk_beta)
        fd_dh = (lp_p[0] - lp_m[0]) / (2.0 * float(eps_dh))
        an_dh = float(np.sum(dh_ps[0] * u_dh))
        rel_dh = abs(fd_dh - an_dh) / max(1e-4, abs(fd_dh) + abs(an_dh))
        grad_checks[f"{chk_lbl}_dh_prefix_rel"] = round(rel_dh, 6)
        assert rel_dh < 0.01, f"{chk_lbl}_dh failed: {rel_dh}"
        for pname, eps_p in (("A", 5e-2), ("B", 5e-2), ("g", 2e-2), ("log_s", 2e-2)):
            arr = getattr(net_chk, pname)
            u = (grads[pname] / (np.linalg.norm(grads[pname]) + 1e-12)).astype(np.float32)
            orig = arr.copy()
            arr[:] = orig + np.float32(eps_p) * u
            pp, _ = net_chk.forward_slots(X_tr[0])
            lp_p, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(tr_bnds[0][DST_LAYER], pp)], [4], DST_LAYER, [tid0], [p0_tr[0]], chk_beta)
            arr[:] = orig - np.float32(eps_p) * u
            pm_, _ = net_chk.forward_slots(X_tr[0])
            lp_m, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(tr_bnds[0][DST_LAYER], pm_)], [4], DST_LAYER, [tid0], [p0_tr[0]], chk_beta)
            arr[:] = orig
            fd = (lp_p[0] - lp_m[0]) / (2.0 * eps_p)
            an = float(np.sum(grads[pname] * u))
            rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
            grad_checks[f"{chk_lbl}_{pname}_rel"] = round(rel, 6)
            assert rel < 0.01, f"{chk_lbl}_{pname} failed: {rel}"
        print(f"  [grad OK] {chk_lbl} (beta={chk_beta}): { {k: v for k, v in grad_checks.items() if k.startswith(chk_lbl)} }", flush=True)

    if args.check_grads:
        print(f"[CR20] --check-grads PASSED ({len(grad_checks)}/{len(grad_checks)} checks < 0.01).", flush=True)
        return 0

    pm_ho = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    pm_oot = {a: b for a, b in oot["pairs"]} | {b: a for a, b in oot["pairs"]}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]
    oot_fams = [t["family"] for t in oot["tasks"]]

    # Zero-sender baseline (exact 0-step eval, deterministic across seeds)
    net_z = PrefixLoRAStitcher(I_896, dst_norm, seed=0)
    ev_nosnd_v2 = eval_at_layer(q_eng, DST_LAYER, [net_z.forward_slots(x)[0] for x in X_ho_z], v2["heldout_tasks"], pm_ho, ho_bnds, net=net_z, track_copy_anc=False)
    ev_nosnd_oot = eval_at_layer(q_eng, DST_LAYER, [net_z.forward_slots(x)[0] for x in X_oot_z], oot["tasks"], pm_oot, oot_bnds, net=net_z, track_copy_anc=False)
    ev_nosnd_v2["delta_w_fro"] = 0.0
    ev_nosnd_oot["delta_w_fro"] = 0.0
    print(f"  [nosnd_L12] v2 logP={ev_nosnd_v2['mean_target_logp']:+.2f} | OOT logP={ev_nosnd_oot['mean_target_logp']:+.2f}", flush=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    v2_res: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_EVAL_KEYS}
    oot_res: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_EVAL_KEYS}
    for _ in SEEDS:
        v2_res["nosnd_L12"].append(ev_nosnd_v2)
        oot_res["nosnd_L12"].append(ev_nosnd_oot)

    n_tr = len(v2["train_tasks"])
    tr_tids = [t["target_id"] for t in v2["train_tasks"]]

    for a_idx, cfg in enumerate(ARM_CONFIGS):
        nm = cfg["name"]
        kl_b = float(cfg["kl_beta"])
        if not (0.0 <= kl_b <= 1.0):
            raise ValueError(
                f"Arm {nm!r} has kl_beta={kl_b}; partial_fwd_bwd_qwen_prefix_batch_kl "
                "uses convex blend (1 - kl_beta)*CE + kl_beta*KL and requires kl_beta in [0, 1]."
            )
        wd_a = float(cfg["wd"])
        lr0, lr1 = float(cfg["lr_start"]), float(cfg["lr_end"])
        freeze_lora = bool(cfg["freeze_lora"])
        snap_eps = set(int(e) for e in cfg["snap_epochs"])
        t_arm = time.perf_counter()
        print(f"  [ARM {nm}] params={cfg['n_params']} kl={kl_b} wd={wd_a} lr={lr0}->{lr1} freeze_lora={freeze_lora} snaps={sorted(snap_eps)}", flush=True)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") == sig:
                    for ek, ev_pair in ck["evals"].items():
                        v2_res[ek].append(ev_pair["v2"])
                        oot_res[ek].append(ev_pair["oot"])
                    print(
                        f"    s={sd}: [CACHED] v2 d={np.mean(ck['evals'][nm]['v2']['delta_sym']):+.3f} "
                        f"OOT T5={ck['evals'][nm]['oot']['top5_pct']:.1f}% logP={ck['evals'][nm]['oot']['mean_target_logp']:+.2f}",
                        flush=True,
                    )
                    continue

            net = PrefixLoRAStitcher(I_896, dst_norm, seed=derive_stream_seed(sd, 10100 + a_idx * 10))
            rng_tr = derive_stream_rng(sd, 10200 + a_idx * 10)
            total_steps = FIXED_EPOCHS * ((n_tr + BATCH_SIZE - 1) // BATCH_SIZE)
            step_i = 0
            evals_sd: Dict[str, Dict[str, Any]] = {}

            for ep_i in range(1, FIXED_EPOCHS + 1):
                perm = rng_tr.permutation(n_tr)
                for b0 in range(0, n_tr, BATCH_SIZE):
                    idxs = perm[b0 : b0 + BATCH_SIZE]
                    lr = cosine_lr(step_i, total_steps, lr0, lr1)
                    step_i += 1
                    caches, h_list, k_lens, btids, bp0 = [], [], [], [], []
                    for idx in idxs:
                        p_s, c_s = net.forward_slots(X_tr[int(idx)])
                        caches.append(c_s)
                        h_list.append(splice_after_sink(tr_bnds[int(idx)][DST_LAYER], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        btids.append(tr_tids[int(idx)])
                        bp0.append(p0_tr[int(idx)])
                    _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, h_list, k_lens, DST_LAYER, btids, bp0, kl_b)
                    acc_g = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for c_s, d_p in zip(caches, dh_ps):
                        gi = net.backward_slots(d_p, c_s)
                        for k in net.names:
                            acc_g[k] += gi[k]
                    inv_b = np.float32(1.0 / len(idxs))
                    for k in net.names:
                        acc_g[k] *= inv_b
                    if freeze_lora:
                        acc_g["A"].fill(0.0)
                        acc_g["B"].fill(0.0)
                        # Explicitly keep A and B untouched (strictly 2 trainable parameters)
                        net.t += 1
                        b1, b2, eps = 0.9, 0.999, 1e-8
                        lr_t = lr * math.sqrt(1.0 - b2 ** net.t) / (1.0 - b1 ** net.t)
                        for k in ("g", "log_s"):
                            p_arr = getattr(net, k)
                            gr = np.clip(acc_g[k], -2.0, 2.0)
                            net.m[k] = b1 * net.m[k] + (1.0 - b1) * gr
                            net.v[k] = b2 * net.v[k] + (1.0 - b2) * (gr * gr)
                            p_arr -= np.float32(lr_t) * (net.m[k] / (np.sqrt(net.v[k]) + np.float32(eps)))
                        net.g[0] = np.float32(np.clip(net.g[0], -GATE_CLAMP, GATE_CLAMP))
                        net.log_s[0] = np.float32(np.clip(net.log_s[0], -LOG_S_CLAMP, LOG_S_CLAMP))
                    else:
                        net.step_adamw(acc_g, lr, wd_a)

                if ep_i in snap_eps or ep_i == FIXED_EPOCHS:
                    ek = nm if ep_i == FIXED_EPOCHS else f"{nm}_ep{ep_i}"
                    dw = round(net.delta_w_fro(), 5)
                    p_ho = [net.forward_slots(x)[0] for x in X_ho]
                    p_oot = [net.forward_slots(x)[0] for x in X_oot]
                    ev_v2 = eval_at_layer(q_eng, DST_LAYER, p_ho, v2["heldout_tasks"], pm_ho, ho_bnds, net=net, track_copy_anc=True)
                    ev_oot = eval_at_layer(q_eng, DST_LAYER, p_oot, oot["tasks"], pm_oot, oot_bnds, net=net, track_copy_anc=False)
                    ev_v2["delta_w_fro"] = dw
                    ev_oot["delta_w_fro"] = dw
                    evals_sd[ek] = {"v2": ev_v2, "oot": ev_oot}
                    if ek != nm:
                        print(
                            f"      snap {ek} s={sd}: v2 T1/T5={ev_v2['top1_pct']:4.1f}/{ev_v2['top5_pct']:4.1f}% "
                            f"ALT>T={ev_v2['ctx_anc_copy']['alt_gt_tgt_pct']:.0f}% | "
                            f"OOT T1/T5={ev_oot['top1_pct']:4.1f}/{ev_oot['top5_pct']:4.1f}% logP={ev_oot['mean_target_logp']:+.2f} ||dW||={dw:.3f}",
                            flush=True,
                        )

            ck_obj = {"run_signature": sig, "arm": nm, "seed": sd, "n_params": cfg["n_params"], "evals": evals_sd}
            tmp_p = ck_path.with_suffix(".tmp")
            tmp_p.write_text(json.dumps(ck_obj), encoding="utf-8")
            tmp_p.replace(ck_path)
            for ek, ev_pair in evals_sd.items():
                v2_res[ek].append(ev_pair["v2"])
                oot_res[ek].append(ev_pair["oot"])
            ev_v2 = evals_sd[nm]["v2"]
            ev_oot = evals_sd[nm]["oot"]
            print(
                f"    s={sd}: v2 T1/T5={ev_v2['top1_pct']:4.1f}/{ev_v2['top5_pct']:4.1f}% bin={ev_v2['binary_pair_acc_pct']:5.1f}% "
                f"logP={ev_v2['mean_target_logp']:+.2f} d={float(np.mean(ev_v2['delta_sym'])):+.3f} ALT>T={ev_v2['ctx_anc_copy']['alt_gt_tgt_pct']:.0f}% | "
                f"OOT T1/T5={ev_oot['top1_pct']:4.1f}/{ev_oot['top5_pct']:4.1f}% bin={ev_oot['binary_pair_acc_pct']:5.1f}% "
                f"logP={ev_oot['mean_target_logp']:+.2f} d={float(np.mean(ev_oot['delta_sym'])):+.3f} ||dW||={ev_v2['delta_w_fro']:.3f}",
                flush=True,
            )
        print(f"    [{nm}] done in {time.perf_counter()-t_arm:.1f}s", flush=True)

    param_map = {
        "L12_base": 14338, "L12_base_ep2": 14338, "L12_base_ep4": 14338,
        "L12_kl2": 14338, "L12_kl2_ep4": 14338, "L12_cal2": 2, "nosnd_L12": 0,
    }

    def summarize(res_map: Mapping[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for nm in ALL_EVAL_KEYS:
            rs = res_map[nm]
            out[nm] = {
                "n_params": param_map[nm],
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

    vm_ds = {k: np.asarray([r["delta_sym"] for r in v2_res[k]], dtype=np.float64) for k in ALL_EVAL_KEYS}
    vm_lp = {k: np.asarray([r["gold_target_logp"] for r in v2_res[k]], dtype=np.float64) for k in ALL_EVAL_KEYS}
    om_ds = {k: np.asarray([r["delta_sym"] for r in oot_res[k]], dtype=np.float64) for k in ALL_EVAL_KEYS}
    om_lp = {k: np.asarray([r["gold_target_logp"] for r in oot_res[k]], dtype=np.float64) for k in ALL_EVAL_KEYS}

    anc_idx = [i for i, f in enumerate(ho_fams) if f == "context_anchor"]
    anc_fams = ["context_anchor"] * len(anc_idx)

    aggs: Dict[str, Any] = {
        "H1_oot_kl2_minus_base_logp": mat_agg(om_lp["L12_kl2"] - om_lp["L12_base"], oot_fams, OOT_FAMILIES, 0),
        "H2_oot_kl2_minus_base_dsym": mat_agg(om_ds["L12_kl2"] - om_ds["L12_base"], oot_fams, OOT_FAMILIES, 1),
        "H3_v2_kl2_ctx_anc_dsym": mat_agg(vm_ds["L12_kl2"][:, anc_idx], anc_fams, ["context_anchor"], 2),
        "H4_oot_cal2_minus_base_logp": mat_agg(om_lp["L12_cal2"] - om_lp["L12_base"], oot_fams, OOT_FAMILIES, 3),
        "EXP_oot_base_ep2_minus_base_logp": mat_agg(om_lp["L12_base_ep2"] - om_lp["L12_base"], oot_fams, OOT_FAMILIES, 10),
        "EXP_oot_cal2_minus_base_dsym": mat_agg(om_ds["L12_cal2"] - om_ds["L12_base"], oot_fams, OOT_FAMILIES, 11),
        "EXP_v2_kl2_minus_nosnd_logp": mat_agg(vm_lp["L12_kl2"] - vm_lp["nosnd_L12"], ho_fams, FAMILIES, 12),
    }
    for hi_o, ak in enumerate(("L12_base", "L12_base_ep2", "L12_base_ep4", "L12_kl2", "L12_kl2_ep4", "L12_cal2")):
        aggs[f"EXP_v2_{ak}_dsym"] = mat_agg(vm_ds[ak], ho_fams, FAMILIES, 20 + hi_o)
        aggs[f"EXP_oot_{ak}_dsym"] = mat_agg(om_ds[ak], oot_fams, OOT_FAMILIES, 40 + hi_o)

    ho_pair_ids = [tuple(sorted((t["id"], pm_ho[t["id"]]))) for t in v2["heldout_tasks"]]
    oot_pair_ids = [tuple(sorted((t["id"], pm_oot[t["id"]]))) for t in oot["tasks"]]
    anc_pair_ids = [ho_pair_ids[i] for i in anc_idx]

    def _pair_avg(vals: Sequence[float], pids: Sequence[Any], fams: Sequence[Any]) -> Tuple[List[float], List[Any], List[Any]]:
        buckets: Dict[Any, List[float]] = {}
        fam_map: Dict[Any, Any] = {}
        for v, pid, fm in zip(vals, pids, fams):
            buckets.setdefault(pid, []).append(float(v))
            fam_map[pid] = fm
        upids = list(buckets.keys())
        return [float(np.mean(buckets[p])) for p in upids], upids, [fam_map[p] for p in upids]

    pair_specs = {
        "H1_oot_kl2_minus_base_logp": (False, oot_pair_ids, oot_fams),
        "H2_oot_kl2_minus_base_dsym": (True, oot_pair_ids, oot_fams),
        "H3_v2_kl2_ctx_anc_dsym": (True, anc_pair_ids, anc_fams),
        "H4_oot_cal2_minus_base_logp": (False, oot_pair_ids, oot_fams),
    }

    h_keys = [
        "H1_oot_kl2_minus_base_logp",
        "H2_oot_kl2_minus_base_dsym",
        "H3_v2_kl2_ctx_anc_dsym",
        "H4_oot_cal2_minus_base_logp",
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
            # pair_level_summary enforces 2 equal members per pair_id; H1/H4 are
            # non-symmetric logP contrasts, so duplicate each pair average.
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

    out_png = ASSETS_DIR / "causal_relay_20_reg_l12.png"
    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/20.0",
        "study_id": "CAUSAL-RELAY-20",
        "direction": "Regularized depth restoration: Qwen2.5 L12 K=4 tail4 (I_896) -> Qwen2.5 L12",
        "run_signature": sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "internal_self_reported",
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "design": {
            "in_template_sha256": EXPECTED_SPLIT_SHA,
            "oot_split_sha256": EXPECTED_OOT_SHA,
            "dst_layer": DST_LAYER,
            "dst_norm": round(dst_norm, 4),
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "arm_configs": ARM_CONFIGS,
            "prefix_fp16_bytes_K4_Q": 4 * 896 * 2,
            "thresholds_nats": THRESHOLDS,
            "grad_checks": grad_checks,
        },
        "ctx_anc_copy_head_audit": {
            ak: mean_copy(v2_res[ak]) for ak in ("L12_base", "L12_base_ep2", "L12_base_ep4", "L12_kl2", "L12_kl2_ep4", "L12_cal2")
        },
        "v2_summary_5seed": summarize(v2_res),
        "oot_summary_5seed": summarize(oot_res),
        "aggregates": aggs,
        "hypotheses": hypotheses,
        "figure_path": "assets/causal_relay_20_reg_l12.png",
    }
    out_json = BENCH_DIR / "causal_relay_20_report.json"
    write_strict_json(out_json, rep)
    fig_sha: str | None = None
    try:
        fig_sha = render_chart_20(rep, out_png)
        rep["figure_sha256"] = fig_sha
        write_strict_json(out_json, rep)
    except Exception as exc:  # pragma: no cover - defensive fallback
        print(f"[CR20] WARNING: chart rendering failed ({exc}); report JSON already saved.", flush=True)

    print(f"\n[CR20] DONE in {rep['runtime_seconds']:.1f}s -> {out_json}", flush=True)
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
