#!/usr/bin/env python3
"""CAUSAL-RELAY-15 (C38): Peak mid-layer weak-to-strong K=4 tail4 relay (SmolLM2 L18 & L24 -> Qwen2.5 L20).

Directly tests the bottleneck pre-diagnosed in CAUSAL-RELAY-14 (C37):
  - At SmolLM2 L30, both `last_L30` (59.4% < null95 65.6%) and `mean_L30` (65.6% < 75.0%) sit below
    their 200-permutation nulls and SmolLM2's pos0 sink has collapsed (19,865 -> 400.5).
  - At mid-late layers L18 & L24, SmolLM2's blind probe PEAKS (`mean_L18`: 81.25% vs null95 68.75%;
    `mean_L24`: 78.12% vs 71.88%, `ctx_anc` 100%) and its 19.9k pos0 sink is intact!
  - Uses strictly layer-matched zero-dictionary, zero-overlap neutral-corpus alignment maps
    (`S_L18 -> Q_L24` and `S_L24 -> Q_L24` from `extract_causal_relay15_neutral_maps.py`)
    plus flat-batch zero-padding Qwen2 L20..L23 backprop (`1,738`-norm pos0 sink pinned).

Pre-registered confirmatory hypotheses (FIXED `ep=8`, 5 fresh seeds `18101..18105`, Holm-adjusted
sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 positive seeds):
  - H1 (Peak mid-layer S18 zero-dict W2S rescue):   `Delta_sym(S18_orth) > 0.20 nats`
  - H2 (Mid-late S24 zero-dict W2S rescue):         `Delta_sym(S24_orth) > 0.20 nats`
  - H3 (K=4 Ridge logP win on strong S18 sender):   `logP(S18_ridge) - logP(S18_orth) > 0.15 nats`
  - H4 (Causal sender necessity vs nosnd):          `logP(S18_orth) - logP(S18_nosnd) > 0.50 nats`

Exploratory diagnostics (explicitly labeled):
  - Zero-train word-order shuffle ablations on all 4 active arms (`*_shuf`)
  - Paired `S18_orth - S24_orth` (`d_sym` & `logP`), `S24_ridge - S24_orth` (`logP` & `d_sym`),
    `S18_ridge - S18_orth` (`d_sym`)
  - Cross-study comparison vs C37 `L30_orth` (+0.061 / 50.9% / -7.88) & Qwen2.5 blind ceiling (62.5% / +0.649).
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    write_strict_json,
)
from run_causal_relay02 import (  # noqa: E402
    EXPECTED_SPLIT_SHA,
    FAMILIES,
    TMP_ROOT,
    stratified_bootstrap_ci95_fams,
)
from run_causal_relay03 import unit_rows  # noqa: E402
from run_causal_relay04_stitching import EXPECTED_OOT_SHA  # noqa: E402
from run_causal_relay05_l24_lowrank import (  # noqa: E402
    BATCH_SIZE,
    FIXED_EPOCHS,
    KL_BETA,
    LORA_LR_END,
    LORA_LR_START,
    LORA_WD,
    cosine_lr,
)
from run_causal_relay08_reverse_w2s import QwenReceiverEngine, load_qwen_emb_f32_mmap  # noqa: E402
from run_causal_relay11_blind_prefix import (  # noqa: E402
    PrefixLoRAStitcher,
    _scale_orth_to_wlex_radius,
    compute_tok_mean,
    derange_indices,
    load_prefix_seqs,
    splice_after_sink,
)
from run_causal_relay12_k4_dualbasis import select_k4_slots  # noqa: E402
from run_causal_relay14_sq_double_dissoc import (  # noqa: E402
    DST_LAYER,
    eval_sq_k4_arm,
    forward_qwen_prefix_batch_lps,
    load_sq_assets,
    partial_fwd_bwd_qwen_prefix_batch_kl,
    verify_qwen_prefix_gradients,
)

MID_MAPS_NPZ = TMP_ROOT / "causal_relay_15_cache" / "w_ctx_rev_mid_maps.npz"
MID_MAPS_META = TMP_ROOT / "causal_relay_15_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_15_ckpt"
SEEDS = [18101, 18102, 18103, 18104, 18105]
THRESHOLDS = {"H1": 0.20, "H2": 0.20, "H3": 0.15, "H4": 0.50}

# (arm_name, src_layer, map_kind, zero_sender)
ARM_SPECS: List[Tuple[str, int, str, bool]] = [
    ("S18_orth", 18, "orth", False),
    ("S24_orth", 24, "orth", False),
    ("S18_ridge", 18, "ridge", False),
    ("S24_ridge", 24, "ridge", False),
    ("S18_nosnd", 18, "orth", True),
]


def prep_mid_k4_features(
    seqs: Sequence[np.ndarray],
    mu_s: np.ndarray,
    c_s: float,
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
        else:
            out.append(((sub - mu_s[None, :]) / np.float32(c_s)).astype(np.float32))
    return out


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


def render_chart_15(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-15 -- MID-LAYER W2S K=4 tail4 (SmolLM2 L18 & L24 -> Qwen2.5 L20)", fill=(238, 244, 255), font=fb(17))
    d.text((28, 42), "Layer-matched neutral W_ctx (0 dict, 4.6 KB FP16, 1,738 sink pinned) | 5 fresh seeds 18101..18105 | ep=8 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 S18_orth d_sym > 0.20", "H1_S18_orth_dsym", 0.20, rep["hypotheses"]["H1"]["supported"]),
        ("H2 S24_orth d_sym > 0.20", "H2_S24_orth_dsym", 0.20, rep["hypotheses"]["H2"]["supported"]),
        ("H3 S18 ridge-orth logP > 0.15", "H3_S18_ridge_minus_orth_logp", 0.15, rep["hypotheses"]["H3"]["supported"]),
        ("H4 S18 orth-nosnd logP > 0.50", "H4_S18_orth_minus_nosnd_logp", 0.50, rep["hypotheses"]["H4"]["supported"]),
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
    d.text((42, 412), "Tests mid-layer SmolLM2 L18 (81.2% probe) & L24 (78.1%) vs L30 (C37, <null95).", fill=(154, 174, 216), font=fms)

    # Panel 2: Depth Ladder (L18 vs L24 vs C37 L30 ref vs Qwen Ceiling)
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. S->Q L20 Depth Ladder: Mid-Layer L18/L24 vs L30 (C37 ref)", fill=(96, 165, 250), font=fb(14))
    arms = rep["arm_summary_5seed"]
    mid_m = rep["design"]["w_ctx_rev_mid_meta"]["layers"]
    ladder = [
        ("S18 orth (R2=.27)", arms["S18_orth"]["delta_sym_mean"]["mean"], arms["S18_orth"]["binary_pair_acc_pct"]["mean"], arms["S18_orth"]["mean_target_logp"]["mean"], (52, 211, 153)),
        ("S18 ridge", arms["S18_ridge"]["delta_sym_mean"]["mean"], arms["S18_ridge"]["binary_pair_acc_pct"]["mean"], arms["S18_ridge"]["mean_target_logp"]["mean"], (192, 132, 252)),
        ("S24 orth", arms["S24_orth"]["delta_sym_mean"]["mean"], arms["S24_orth"]["binary_pair_acc_pct"]["mean"], arms["S24_orth"]["mean_target_logp"]["mean"], (96, 165, 250)),
        ("S24 ridge", arms["S24_ridge"]["delta_sym_mean"]["mean"], arms["S24_ridge"]["binary_pair_acc_pct"]["mean"], arms["S24_ridge"]["mean_target_logp"]["mean"], (167, 139, 250)),
        ("L30 orth (C37*)", 0.0609, 50.94, -7.885, (251, 191, 36)),
        ("L30 ridge (C37*)", 0.0183, 52.50, -7.741, (217, 160, 56)),
        ("Qwen blind text*", 0.6493, 62.50, -2.959, (248, 113, 113)),
    ]
    ladder[0] = (f"S18 orth (R2={mid_m['S18_to_Q24']['orth_val_r2_centered']:.2f})",) + ladder[0][1:]
    ladder[1] = (f"S18 ridge (R2={mid_m['S18_to_Q24']['ridge_val_r2_centered']:.2f})",) + ladder[1][1:]
    ladder[2] = (f"S24 orth (R2={mid_m['S24_to_Q24']['orth_val_r2_centered']:.2f})",) + ladder[2][1:]
    ladder[3] = (f"S24 ridge (R2={mid_m['S24_to_Q24']['ridge_val_r2_centered']:.2f})",) + ladder[3][1:]
    dmin, dmax = -0.1, 1.55
    bx0, bx1 = 1004, 1495
    mbx = lambda v: bx0 + (v - dmin) / (dmax - dmin) * (bx1 - bx0)  # noqa: E731
    d.line([mbx(0.0), 120, mbx(0.0), 400], fill=(100, 120, 160), width=1)
    for i, (lbl, dv, bv, lv, col) in enumerate(ladder):
        y = 132 + i * 38
        d.text((798, y + 2), lbl, fill=(224, 232, 248), font=fms)
        x0, x1 = min(mbx(0.0), mbx(dv)), max(mbx(0.0), mbx(dv))
        d.rectangle([x0, y, max(x1, x0 + 2), y + 20], fill=col)
        lbl_txt = f"{dv:+.3f} | {bv:.1f}% | {lv:.2f}"
        if x1 + 6 + len(lbl_txt) * 6.8 <= 1524:
            d.text((x1 + 6, y + 2), lbl_txt, fill=col, font=fms)
        else:
            d.text((x0 + 8, y + 2), lbl_txt, fill=(8, 12, 24), font=fms)
    d.text((798, 418), "*C37 L30 ref & Qwen2.5 plain-text blind ceiling shown for context.", fill=(154, 174, 216), font=fms)

    # Panel 3: All arms table
    d.rounded_rectangle([24, 476, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. All S->Q L20 Mid-Layer K=4 Arms (5-Seed Mean, ep=8, 11,778p)", fill=(251, 191, 36), font=fb(14))
    order = [
        ("S18_orth", "S18 orth (0 dict)"),
        ("S18_ridge", "S18 ridge (0 dict)"),
        ("S24_orth", "S24 orth (0 dict)"),
        ("S24_ridge", "S24 ridge (0 dict)"),
        ("S18_orth_shuf", "S18 orth shuf*"),
        ("S18_ridge_shuf", "S18 ridge shuf*"),
        ("S24_orth_shuf", "S24 orth shuf*"),
        ("S24_ridge_shuf", "S24 ridge shuf*"),
        ("S18_nosnd", "S18 nosnd ctrl"),
    ]
    d.text((42, 524), f"{'Arm':<19} {'T1%':>5} {'T5%':>5} {'Bin%':>6} {'logP':>7} {'d_sym':>7} {'3fam':>7} {'sw%':>6}", fill=(154, 174, 216), font=fms)
    d.line([42, 542, 738, 542], fill=(45, 62, 102), width=1)
    for i, (ak, albl) in enumerate(order):
        a = arms[ak]
        y = 554 + i * 33
        col = (52, 211, 153) if a["delta_sym_mean"]["mean"] >= 0.20 else ((248, 113, 113) if ("nosnd" in ak or "shuf" in ak) else (224, 232, 248))
        d.text(
            (42, y),
            f"{albl:<19} {a['top1_pct']['mean']:5.1f} {a['top5_pct']['mean']:5.1f} {a['binary_pair_acc_pct']['mean']:6.1f} "
            f"{a['mean_target_logp']['mean']:7.2f} {a['delta_sym_mean']['mean']:+7.3f} {a['delta_sym_3fam_no_anc_mean']:+7.3f} {a['answer_switch_rate_pct']['mean']:6.1f}",
            fill=col, font=fms,
        )
    d.text((42, 862), "*zero-train eval shuffle ablation. Ref C37 L30_orth: +0.061 / 50.9% / -7.88.", fill=(154, 174, 216), font=fms)

    # Panel 4: Per-family grouped bars
    d.rounded_rectangle([780, 476, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Per-Family delta_sym (nats): S18 & S24 Maps", fill=(192, 132, 252), font=fb(14))
    pf_series = [
        ("S18 orth", aggs["H1_S18_orth_dsym"]["per_family_means"], (52, 211, 153)),
        ("S18 ridge", aggs["EXP_S18_ridge_dsym"]["per_family_means"], (192, 132, 252)),
        ("S24 orth", aggs["H2_S24_orth_dsym"]["per_family_means"], (96, 165, 250)),
        ("S24 ridge", aggs["EXP_S24_ridge_dsym"]["per_family_means"], (251, 191, 36)),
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
            bx0_b = gx + si * (bw + 4)
            y0, y1 = myp(max(0.0, val)), myp(min(0.0, val))
            d.rectangle([bx0_b, y0, bx0_b + bw, max(y1, y0 + 2)], fill=scol)
            lbl_y = y0 - 14 if val >= 0 else y1 + 3
            d.text((bx0_b - 2, lbl_y), f"{val:+.2f}", fill=scol, font=fms)
    d.text((798, 862), "Compare C36 Q->S L24: orth +0.334 / 57.8%, ridge -6.36 logP / +0.351.", fill=(154, 174, 216), font=fms)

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
    print(f"[CAUSAL-RELAY-15] Loading S->Q L20 mid-layer assets... sig={sig}", flush=True)
    a = load_sq_assets()
    v2, W_lex_rev, pz = a["v2"], a["W_lex_rev"], a["pz"]
    tr_bnds, ho_bnds, dst_norm_20 = a["tr_bnds"], a["ho_bnds"], a["dst_norm_20"]
    mid = np.load(MID_MAPS_NPZ)
    mid_meta = json.loads(MID_MAPS_META.read_text(encoding="utf-8"))

    emb_f32 = load_qwen_emb_f32_mmap(create_if_missing=True)
    q_eng = QwenReceiverEngine(tail_start=DST_LAYER, emb_f32=emb_f32)

    pm_ho = {x: y for x, y in v2["heldout_pairs"]} | {y: x for x, y in v2["heldout_pairs"]}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]
    non_anc_idx = [i for i, f in enumerate(ho_fams) if f != "context_anchor"]

    tr_seqs = {L: load_prefix_seqs(pz, "tr", L) for L in (18, 24)}
    ho_seqs = {L: load_prefix_seqs(pz, "ho", L) for L in (18, 24)}
    mu_s: Dict[int, np.ndarray] = {}
    c_s: Dict[int, float] = {}
    W_map: Dict[Tuple[int, str], np.ndarray] = {}
    grad_checks: Dict[str, float] = {}
    tid0 = v2["train_tasks"][0]["target_id"]

    for L in (18, 24):
        mu_s[L] = mid[f"mu_S_L{L}"].astype(np.float32)
        c_s[L] = float(mid[f"c_S_L{L}"][0])
        mu_tok_L = compute_tok_mean(tr_seqs[L])
        X_w_all = [unit_rows(s - mu_tok_L).astype(np.float32) for s in tr_seqs[L]]
        X_o_all = [((s - mu_s[L][None, :]) / np.float32(c_s[L])).astype(np.float32) for s in tr_seqs[L]]
        W_map[(L, "orth")] = _scale_orth_to_wlex_radius(mid[f"W_orth_S{L}"].astype(np.float32), X_o_all, W_lex_rev, X_w_all)
        W_map[(L, "ridge")] = _scale_orth_to_wlex_radius(mid[f"W_ridge_S{L}"].astype(np.float32), X_o_all, W_lex_rev, X_w_all)
        x0 = ((select_k4_slots(tr_seqs[L][0], "tail4") - mu_s[L][None, :]) / np.float32(c_s[L])).astype(np.float32)
        grad_checks.update(verify_qwen_prefix_gradients(q_eng, W_map[(L, "orth")], x0, tr_bnds[0][DST_LAYER], dst_norm_20, tid0, f"S{L}_orth"))
        grad_checks.update(verify_qwen_prefix_gradients(q_eng, W_map[(L, "ridge")], x0, tr_bnds[0][DST_LAYER], dst_norm_20, tid0, f"S{L}_ridge"))

    print(f"  [GradCheck] ALL 20/20 + ref/batch fwd checks PASS: {grad_checks}", flush=True)
    if args.check_grads:
        return 0

    tids_tr = [t["target_id"] for t in v2["train_tasks"]]
    print("  Computing unpatched Qwen L20 KL soft priors on 64 train prompts...", flush=True)
    lps0_tr = forward_qwen_prefix_batch_lps(q_eng, [b[DST_LAYER] for b in tr_bnds], DST_LAYER, chunk_size=16)
    priors_20 = [np.exp(lp).astype(np.float32) for lp in lps0_tr]

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    active_arms = [sp[0] for sp in ARM_SPECS if not sp[3]]
    all_eval_names = [sp[0] for sp in ARM_SPECS] + [f"{nm}_shuf" for nm in active_arms]
    seed_results: Dict[str, List[Dict[str, Any]]] = {nm: [] for nm in all_eval_names}

    for a_idx, (arm_name, sl, map_kind, zero_s) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        print(f"  [Arm {arm_name}] src=L{sl} map={map_kind} zero_s={zero_s}", flush=True)
        X_tr = prep_mid_k4_features(tr_seqs[sl], mu_s[sl], c_s[sl], zero_s=zero_s)
        X_ho = prep_mid_k4_features(ho_seqs[sl], mu_s[sl], c_s[sl], zero_s=zero_s)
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

            init_sd = derive_stream_seed(sd, 5100 + a_idx * 10)
            ord_rng = derive_stream_rng(sd, 5200 + a_idx * 10)
            net = PrefixLoRAStitcher(W_map[(sl, map_kind)], norm_dst=dst_norm_20, seed=init_sd)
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
                        h_cats.append(splice_after_sink(tr_bnds[ii_i][DST_LAYER], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        b_tids.append(tids_tr[ii_i])
                        b_priors.append(priors_20[ii_i])
                    _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, h_cats, k_lens, DST_LAYER, b_tids, b_priors, KL_BETA)
                    acc = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for c_s_obj, dh_p in zip(p_caches, dh_ps):
                        g_i = net.backward_slots(dh_p, c_s_obj)
                        for k in net.names:
                            acc[k] += g_i[k]
                    inv_b = np.float32(1.0 / len(b_idx))
                    for k in net.names:
                        acc[k] *= inv_b
                    net.step_adamw(acc, lr=lr, wd=LORA_WD)

            ev_ho = eval_sq_k4_arm(q_eng, net, v2["heldout_tasks"], pm_ho, X_ho, ho_bnds)
            extra: Dict[str, Any] = {}
            if not zero_s:
                X_sh = prep_mid_k4_features(ho_seqs[sl], mu_s[sl], c_s[sl], shuffle_seed=18500)
                extra[f"{arm_name}_shuf"] = eval_sq_k4_arm(q_eng, net, v2["heldout_tasks"], pm_ho, X_sh, ho_bnds)

            ck_obj = {"run_signature": load_sig, "arm": arm_name, "seed": sd, "n_params": net.n_params(), "eval": ev_ho, "extra_evals": extra}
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
        "H1_S18_orth_dsym": mat_agg(m_ds["S18_orth"], 0),
        "H2_S24_orth_dsym": mat_agg(m_ds["S24_orth"], 1),
        "H3_S18_ridge_minus_orth_logp": mat_agg(m_lp["S18_ridge"] - m_lp["S18_orth"], 2),
        "H4_S18_orth_minus_nosnd_logp": mat_agg(m_lp["S18_orth"] - m_lp["S18_nosnd"], 3),
        "EXP_S18_ridge_dsym": mat_agg(m_ds["S18_ridge"], 10),
        "EXP_S24_ridge_dsym": mat_agg(m_ds["S24_ridge"], 11),
        "EXP_S18_minus_S24_orth_dsym": mat_agg(m_ds["S18_orth"] - m_ds["S24_orth"], 12),
        "EXP_S18_minus_S24_orth_logp": mat_agg(m_lp["S18_orth"] - m_lp["S24_orth"], 13),
        "EXP_S18_ridge_minus_orth_dsym": mat_agg(m_ds["S18_ridge"] - m_ds["S18_orth"], 14),
        "EXP_S24_ridge_minus_orth_logp": mat_agg(m_lp["S24_ridge"] - m_lp["S24_orth"], 15),
        "EXP_S24_ridge_minus_orth_dsym": mat_agg(m_ds["S24_ridge"] - m_ds["S24_orth"], 16),
        "EXP_S18_orth_shuf_drop_dsym": mat_agg(m_ds["S18_orth"] - m_ds["S18_orth_shuf"], 17),
        "EXP_S24_orth_shuf_drop_dsym": mat_agg(m_ds["S24_orth"] - m_ds["S24_orth_shuf"], 18),
        "EXP_S18_ridge_shuf_drop_dsym": mat_agg(m_ds["S18_ridge"] - m_ds["S18_ridge_shuf"], 19),
        "EXP_S24_ridge_shuf_drop_dsym": mat_agg(m_ds["S24_ridge"] - m_ds["S24_ridge_shuf"], 20),
    }

    h_keys = ["H1_S18_orth_dsym", "H2_S24_orth_dsym", "H3_S18_ridge_minus_orth_logp", "H4_S18_orth_minus_nosnd_logp"]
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

    out_png = ASSETS_DIR / "causal_relay_15_sq_midlayers.png"
    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/15.0",
        "study_id": "CAUSAL-RELAY-15",
        "direction": "SmolLM2-135M (L18 & L24) K=4 tail4 (layer-matched neutral W_ctx, 0 dict) -> Qwen2.5-0.5B L20",
        "run_signature": load_sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "internal_self_reported",
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "design": {
            "in_template_sha256": EXPECTED_SPLIT_SHA,
            "dst_layer": DST_LAYER,
            "dst_norm_20_non_sink": round(dst_norm_20, 4),
            "w_ctx_rev_mid_meta": mid_meta,
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "kl_beta": KL_BETA,
            "prefix_fp16_bytes_K4": 4 * 576 * 2,
            "thresholds_nats": THRESHOLDS,
            "grad_checks": grad_checks,
        },
        "blind_text_ceilings": {"smollm2": a["smol_ceiling"], "qwen25": a["qwen_ceiling"]},
        "arm_summary_5seed": arm_summary,
        "aggregates": aggs,
        "hypotheses": hypotheses,
        "figure_path": "assets/causal_relay_15_sq_midlayers.png",
    }
    rep["figure_sha256"] = render_chart_15(rep, out_png)
    out_json = BENCH_DIR / "causal_relay_15_report.json"
    write_strict_json(out_json, rep)

    print("\n=== CAUSAL-RELAY-15 SUMMARY ===", flush=True)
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
