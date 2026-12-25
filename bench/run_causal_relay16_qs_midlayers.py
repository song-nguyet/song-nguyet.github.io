#!/usr/bin/env python3
"""CAUSAL-RELAY-16 (C39): Symmetric Q->S peak mid-layer test (Qwen2.5 L12 & L18 -> SmolLM2 L24).

Directly tests whether CAUSAL-RELAY-15's (C38) historic S->Q mid-layer breakthrough
(+1.042 d_sym / 15.6% T5 / 64.4% bin, R^2=0.014 crushing R^2=0.419) generalizes symmetrically
to the strong-to-weak direction (`Qwen2.5-0.5B 7.2 KB FP16 K=4 tail4 -> SmolLM2-135M L24`):
  - In C36, Qwen2.5 FINAL layer L24 (`last_L24` probe 68.75%, +3.1 pts > null95) hit
    `L24_orth +0.334 / 57.8% bin / -6.87 logP` and `L24_ridge +0.351 / 54.4% / -6.36 logP`.
  - In `causal_relay_11_cache/meta.json`, Qwen2.5 mid-layers PEAK sharply higher:
    * `last_L12`: 84.38% (null95 71.88%, +12.5 pts; neg 100%, role 75%, upd 87.5%, anc 75%)
    * `last_L18`: 78.12% (null95 68.75%, +9.4 pts; neg 100%, role 62.5%, upd 87.5%, anc 62.5%)
  - Uses strictly layer-matched zero-dictionary, zero-overlap neutral-corpus maps
    (`Q_L12 -> S_L24` and `Q_L18 -> S_L24` from `extract_causal_relay16_neutral_maps.py`),
    existing `qwen_blind_prefix.npz`, and pins SmolLM2's 19,422-norm pos0 attention sink.

Pre-registered confirmatory hypotheses (FIXED `ep=8`, 5 fresh seeds `19101..19105`, Holm-adjusted
sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 positive seeds):
  - H1 (Peak mid-layer Q12 jumps over C36 L24 +0.334):  `Delta_sym(Q12_orth) > 0.50 nats`
  - H2 (Mid-late Q18 jumps over C36 L24 +0.334):        `Delta_sym(Q18_orth) > 0.50 nats`
  - H3 (Replicate C38 R^2 paradox: orth > ridge):       `logP(Q12_orth) - logP(Q12_ridge) > 0.15 nats`
  - H4 (Causal sender necessity vs nosnd):              `logP(Q12_orth) - logP(Q12_nosnd) > 0.50 nats`

Exploratory diagnostics (explicitly labeled):
  - Zero-train word-order shuffle ablations on all 4 active arms (`*_shuf`)
  - Paired `Q12_orth - Q18_orth`, `Q18_orth - Q18_ridge` (`logP` & `d_sym`), `Q12_orth - Q12_ridge` (`d_sym`)
  - Cross-study comparison vs C36 `L24_orth/ridge` & SmolLM2 blind text ceiling (51.6% / -0.305).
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
from run_causal_relay11_blind_prefix import (  # noqa: E402
    PrefixLoRAStitcher,
    _scale_orth_to_wlex_radius,
    compute_tok_mean,
    derange_indices,
    load_common_assets,
    load_prefix_seqs,
    partial_fwd_bwd_prefix_batch_kl,
    splice_after_sink,
    verify_prefix_gradients,
)
from run_causal_relay12_k4_dualbasis import select_k4_slots  # noqa: E402
from run_causal_relay13_double_dissociation import eval_k4_arm  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402

MID_MAPS_NPZ = TMP_ROOT / "causal_relay_16_cache" / "w_ctx_qs_mid_maps.npz"
MID_MAPS_META = TMP_ROOT / "causal_relay_16_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_16_ckpt"
SEEDS = [19101, 19102, 19103, 19104, 19105]
THRESHOLDS = {"H1": 0.50, "H2": 0.50, "H3": 0.15, "H4": 0.50}

# (arm_name, src_layer, map_kind, zero_sender)
ARM_SPECS: List[Tuple[str, int, str, bool]] = [
    ("Q12_orth", 12, "orth", False),
    ("Q18_orth", 18, "orth", False),
    ("Q12_ridge", 12, "ridge", False),
    ("Q18_ridge", 18, "ridge", False),
    ("Q12_nosnd", 12, "orth", True),
]


def prep_qs_mid_k4_features(
    seqs: Sequence[np.ndarray],
    mu_q: np.ndarray,
    c_q: float,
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
            out.append(((sub - mu_q[None, :]) / np.float32(c_q)).astype(np.float32))
    return out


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


def render_chart_16(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-16 -- SYMMETRIC Q->S MID-LAYER K=4 tail4 (Qwen2.5 L12 & L18 -> SmolLM2 L24)", fill=(238, 244, 255), font=fb(17))
    d.text((28, 42), "Layer-matched neutral W_ctx (0 dict, 7.2 KB FP16, 19,422 sink pinned) | 5 fresh seeds 19101..19105 | ep=8 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 Q12_orth d_sym > 0.50", "H1_Q12_orth_dsym", 0.50, rep["hypotheses"]["H1"]["supported"]),
        ("H2 Q18_orth d_sym > 0.50", "H2_Q18_orth_dsym", 0.50, rep["hypotheses"]["H2"]["supported"]),
        ("H3 Q12 orth-ridge logP > 0.15", "H3_Q12_orth_minus_ridge_logp", 0.15, rep["hypotheses"]["H3"]["supported"]),
        ("H4 Q12 orth-nosnd logP > 0.50", "H4_Q12_orth_minus_nosnd_logp", 0.50, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.2, 0.0, 0.8]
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
    d.text((42, 412), "Mirrors C38 (S->Q) in Q->S. H3 tests C38's orth > ridge paradox vs C36 L24.", fill=(154, 174, 216), font=fms)

    # Panel 2: Depth Ladder (Q12 vs Q18 vs C36 L24 ref vs SmolLM2 ceiling)
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Q->S L24 Depth Ladder: Mid-Layer Q12/Q18 vs L24 (C36 ref)", fill=(96, 165, 250), font=fb(14))
    arms = rep["arm_summary_5seed"]
    mm = rep["design"]["w_ctx_qs_mid_meta"]["layers"]
    ladder = [
        (f"Q12 orth (R2={mm['Q12_to_S24']['orth_val_r2_centered']:.2f})", arms["Q12_orth"]["delta_sym_mean"]["mean"], arms["Q12_orth"]["binary_pair_acc_pct"]["mean"], arms["Q12_orth"]["mean_target_logp"]["mean"], (52, 211, 153)),
        (f"Q12 ridge (R2={mm['Q12_to_S24']['ridge_val_r2_centered']:.2f})", arms["Q12_ridge"]["delta_sym_mean"]["mean"], arms["Q12_ridge"]["binary_pair_acc_pct"]["mean"], arms["Q12_ridge"]["mean_target_logp"]["mean"], (192, 132, 252)),
        (f"Q18 orth (R2={mm['Q18_to_S24']['orth_val_r2_centered']:.2f})", arms["Q18_orth"]["delta_sym_mean"]["mean"], arms["Q18_orth"]["binary_pair_acc_pct"]["mean"], arms["Q18_orth"]["mean_target_logp"]["mean"], (96, 165, 250)),
        (f"Q18 ridge (R2={mm['Q18_to_S24']['ridge_val_r2_centered']:.2f})", arms["Q18_ridge"]["delta_sym_mean"]["mean"], arms["Q18_ridge"]["binary_pair_acc_pct"]["mean"], arms["Q18_ridge"]["mean_target_logp"]["mean"], (167, 139, 250)),
        ("L24 orth (C36*)", 0.3338, 57.81, -6.870, (251, 191, 36)),
        ("L24 ridge (C36*)", 0.3511, 54.38, -6.363, (217, 160, 56)),
        ("SmolLM2 blind*", -0.3052, 51.56, -3.520, (248, 113, 113)),
    ]
    dmin = min(-0.45, min(x[1] for x in ladder) - 0.15)
    dmax = max(1.15, max(x[1] for x in ladder) + 0.45)
    bx0, bx1 = 1004, 1500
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
    d.text((798, 418), "*C36 L24 ref & SmolLM2 plain-text blind ceiling shown for context.", fill=(154, 174, 216), font=fms)

    # Panel 3: Table
    d.rounded_rectangle([24, 476, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. All Q->S L24 Mid-Layer K=4 Arms (5-Seed Mean, ep=8, 11,778p)", fill=(251, 191, 36), font=fb(14))
    order = [
        ("Q12_orth", "Q12 orth (0 dict)"),
        ("Q12_ridge", "Q12 ridge (0 dict)"),
        ("Q18_orth", "Q18 orth (0 dict)"),
        ("Q18_ridge", "Q18 ridge (0 dict)"),
        ("Q12_orth_shuf", "Q12 orth shuf*"),
        ("Q12_ridge_shuf", "Q12 ridge shuf*"),
        ("Q18_orth_shuf", "Q18 orth shuf*"),
        ("Q18_ridge_shuf", "Q18 ridge shuf*"),
        ("Q12_nosnd", "Q12 nosnd ctrl"),
    ]
    d.text((42, 524), f"{'Arm':<19} {'T1%':>5} {'T5%':>5} {'Bin%':>6} {'logP':>7} {'d_sym':>7} {'3fam':>7} {'sw%':>6}", fill=(154, 174, 216), font=fms)
    d.line([42, 542, 738, 542], fill=(45, 62, 102), width=1)
    for i, (ak, albl) in enumerate(order):
        a = arms[ak]
        y = 554 + i * 33
        col = (52, 211, 153) if a["delta_sym_mean"]["mean"] >= 0.50 else ((248, 113, 113) if ("nosnd" in ak or "shuf" in ak) else (224, 232, 248))
        d.text(
            (42, y),
            f"{albl:<19} {a['top1_pct']['mean']:5.1f} {a['top5_pct']['mean']:5.1f} {a['binary_pair_acc_pct']['mean']:6.1f} "
            f"{a['mean_target_logp']['mean']:7.2f} {a['delta_sym_mean']['mean']:+7.3f} {a['delta_sym_3fam_no_anc_mean']:+7.3f} {a['answer_switch_rate_pct']['mean']:6.1f}",
            fill=col, font=fms,
        )
    d.text((42, 862), "*zero-train eval shuffle ablation. Ref C36 L24_orth: +0.334 / 57.8% / -6.87.", fill=(154, 174, 216), font=fms)

    # Panel 4: Per-family grouped bars
    d.rounded_rectangle([780, 476, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Per-Family delta_sym (nats): Q12 & Q18 Maps", fill=(192, 132, 252), font=fb(14))
    pf_series = [
        ("Q12 orth", aggs["H1_Q12_orth_dsym"]["per_family_means"], (52, 211, 153)),
        ("Q12 ridge", aggs["EXP_Q12_ridge_dsym"]["per_family_means"], (192, 132, 252)),
        ("Q18 orth", aggs["H2_Q18_orth_dsym"]["per_family_means"], (96, 165, 250)),
        ("Q18 ridge", aggs["EXP_Q18_ridge_dsym"]["per_family_means"], (251, 191, 36)),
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
    d.text((798, 862), "Compare C38 S->Q L20: S18_orth +1.042 / 15.6% T5, S24_orth 64.4% bin.", fill=(154, 174, 216), font=fms)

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
    print(f"[CAUSAL-RELAY-16] Loading Q->S L24 mid-layer assets... sig={sig}", flush=True)
    v2, pmeta, engine, W_lex_v5, _n_clean, _newly_rem, _wctx_old, pz, tr_bnds, ho_bnds, dst_norm = load_common_assets()
    mid = np.load(MID_MAPS_NPZ)
    mid_meta = json.loads(MID_MAPS_META.read_text(encoding="utf-8"))

    pm_ho = {x: y for x, y in v2["heldout_pairs"]} | {y: x for x, y in v2["heldout_pairs"]}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]
    non_anc_idx = [i for i, f in enumerate(ho_fams) if f != "context_anchor"]

    tr_seqs = {L: load_prefix_seqs(pz, "tr", L) for L in (12, 18)}
    ho_seqs = {L: load_prefix_seqs(pz, "ho", L) for L in (12, 18)}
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

    tids_tr = [t["target_id"] for t in v2["train_tasks"]]
    priors_24 = []
    for i in range(len(tids_tr)):
        lg0, _, _ = forward_hooked(engine, tr_bnds[i][24], start_layer=24, end_layer=30)
        priors_24.append(np.exp(log_softmax_f64(lg0)).astype(np.float32))

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    active_arms = [sp[0] for sp in ARM_SPECS if not sp[3]]
    all_eval_names = [sp[0] for sp in ARM_SPECS] + [f"{nm}_shuf" for nm in active_arms]
    seed_results: Dict[str, List[Dict[str, Any]]] = {nm: [] for nm in all_eval_names}

    for a_idx, (arm_name, sl, map_kind, zero_s) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        print(f"  [Arm {arm_name}] src=L{sl} map={map_kind} zero_s={zero_s}", flush=True)
        X_tr = prep_qs_mid_k4_features(tr_seqs[sl], mu_q[sl], c_q[sl], zero_s=zero_s)
        X_ho = prep_qs_mid_k4_features(ho_seqs[sl], mu_q[sl], c_q[sl], zero_s=zero_s)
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

            init_sd = derive_stream_seed(sd, 6100 + a_idx * 10)
            ord_rng = derive_stream_rng(sd, 6200 + a_idx * 10)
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

            ev_ho = eval_k4_arm(engine, net, v2["heldout_tasks"], pm_ho, X_ho, ho_bnds)
            extra: Dict[str, Any] = {}
            if not zero_s:
                X_sh = prep_qs_mid_k4_features(ho_seqs[sl], mu_q[sl], c_q[sl], shuffle_seed=19500)
                extra[f"{arm_name}_shuf"] = eval_k4_arm(engine, net, v2["heldout_tasks"], pm_ho, X_sh, ho_bnds)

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
        "H1_Q12_orth_dsym": mat_agg(m_ds["Q12_orth"], 0),
        "H2_Q18_orth_dsym": mat_agg(m_ds["Q18_orth"], 1),
        "H3_Q12_orth_minus_ridge_logp": mat_agg(m_lp["Q12_orth"] - m_lp["Q12_ridge"], 2),
        "H4_Q12_orth_minus_nosnd_logp": mat_agg(m_lp["Q12_orth"] - m_lp["Q12_nosnd"], 3),
        "EXP_Q12_ridge_dsym": mat_agg(m_ds["Q12_ridge"], 10),
        "EXP_Q18_ridge_dsym": mat_agg(m_ds["Q18_ridge"], 11),
        "EXP_Q12_minus_Q18_orth_dsym": mat_agg(m_ds["Q12_orth"] - m_ds["Q18_orth"], 12),
        "EXP_Q12_minus_Q18_orth_logp": mat_agg(m_lp["Q12_orth"] - m_lp["Q18_orth"], 13),
        "EXP_Q12_orth_minus_ridge_dsym": mat_agg(m_ds["Q12_orth"] - m_ds["Q12_ridge"], 14),
        "EXP_Q18_orth_minus_ridge_logp": mat_agg(m_lp["Q18_orth"] - m_lp["Q18_ridge"], 15),
        "EXP_Q18_orth_minus_ridge_dsym": mat_agg(m_ds["Q18_orth"] - m_ds["Q18_ridge"], 16),
        "EXP_Q12_orth_shuf_drop_dsym": mat_agg(m_ds["Q12_orth"] - m_ds["Q12_orth_shuf"], 17),
        "EXP_Q18_orth_shuf_drop_dsym": mat_agg(m_ds["Q18_orth"] - m_ds["Q18_orth_shuf"], 18),
        "EXP_Q12_ridge_shuf_drop_dsym": mat_agg(m_ds["Q12_ridge"] - m_ds["Q12_ridge_shuf"], 19),
        "EXP_Q18_ridge_shuf_drop_dsym": mat_agg(m_ds["Q18_ridge"] - m_ds["Q18_ridge_shuf"], 20),
    }

    h_keys = ["H1_Q12_orth_dsym", "H2_Q18_orth_dsym", "H3_Q12_orth_minus_ridge_logp", "H4_Q12_orth_minus_nosnd_logp"]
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

    out_png = ASSETS_DIR / "causal_relay_16_qs_midlayers.png"
    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/16.0",
        "study_id": "CAUSAL-RELAY-16",
        "direction": "Qwen2.5-0.5B (L12 & L18) K=4 tail4 (layer-matched neutral W_ctx, 0 dict) -> SmolLM2-135M L24",
        "run_signature": load_sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "internal_self_reported",
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "design": {
            "in_template_sha256": EXPECTED_SPLIT_SHA,
            "w_ctx_qs_mid_meta": mid_meta,
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "kl_beta": KL_BETA,
            "prefix_fp16_bytes_K4": 4 * 896 * 2,
            "thresholds_nats": THRESHOLDS,
            "grad_checks": grad_checks,
        },
        "blind_text_ceilings": {"smollm2": pmeta["smollm2_blind_text_ceiling"], "qwen25": pmeta["qwen_blind_text_ceiling"]},
        "arm_summary_5seed": arm_summary,
        "aggregates": aggs,
        "hypotheses": hypotheses,
        "figure_path": "assets/causal_relay_16_qs_midlayers.png",
    }
    rep["figure_sha256"] = render_chart_16(rep, out_png)
    out_json = BENCH_DIR / "causal_relay_16_report.json"
    write_strict_json(out_json, rep)

    print("\n=== CAUSAL-RELAY-16 SUMMARY ===", flush=True)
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
