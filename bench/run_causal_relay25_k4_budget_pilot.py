#!/usr/bin/env python3
"""CAUSAL-RELAY-25 (C48): `DRAFT-K4-BUDGET` Development-Only Pilot on `v0.3` pool.

IMPORTANT SCOPE BOUNDARY (per `bench/PREREG_DRAFT_K4_BUDGET.md` Section I):
  This is a **development-only pilot** on the exposed `v0.3` pool (80 pairs / 160 prompts,
  4 novel deductive families: `set_intersection`, `injective_assignment`, `boolean_circuit`,
  `weighted_route_choice`). It is **NOT** a confirmatory freeze/execution of `DRAFT-K4-BUDGET`
  (Pythia-70M reference parity and newly sequestered families remain open).

Tests the exact matched-budget question at `C47`'s best all-family layer (`SmolLM2 L18 ->
Qwen2.5 L14`, zero-dict neutral `W_orth_S18_to_Q14`, train-only `med||XW||=1.0000`, `11,778`p,
`kl_beta=0.50, wd=0.05, lr=0.006->0.001, ep=8`, 5 fresh seeds `28101..28105`):
  * `K4_distinct`: `tail4=[-5:-1]` (4 distinct slots, 4,608 B FP16, 4 rx positions)
  * `K1_repeat4`:  `[-2,-2,-2,-2]` (PRIMARY CONTROL: 4 identical copies of last content slot,
                   exact same 4,608 B wire, 4 rx positions & 11,778 params; 1,152 B unique!)
  * `K1_single`:   `[-2]` (1 slot, 1,152 B FP16, diagnostic bandwidth control)
  * `K4_shuffle`:  trained `K4_distinct` evaluated with reversed slot order `[3,2,1,0]`
  * `nosnd_Q14`:   zero-sender control at Q14 (0 training steps)

Pre-registered pilot hypotheses (directional `greater`, Holm-adjusted pair-level sign-flip
`p < 0.05`, 10k stratified pair bootstrap, >=4/5 positive seeds; diagnostic family-level
Student-t CI95 df=3 also recorded per `PREREG_DRAFT_K4_BUDGET.md` Section G):
  - H1 (PRIMARY matched-budget, 16 exact pairs): `d_sym(K4_distinct - K1_repeat4) > +0.15 nats`
  - H2 (Slot-order sensitivity, 16 exact pairs):   `d_sym(K4_distinct - K4_shuffle) > +0.10 nats`
  - H3 (Causal necessity vs nosnd, 16 pairs):      `logP(K4_distinct - nosnd_Q14) > +1.00 nats`
  - H4 (Bandwidth vs 1xK1, 16 exact pairs):        `d_sym(K4_distinct - K1_single)  > +0.15 nats`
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
from PIL import Image, ImageDraw

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"
ASSETS_DIR = HUB_ROOT / "assets"
POOL_PATH = BENCH_DIR / "dev" / "causal_relay_draft_k4_budget_pool_v0.3.json"
EXPECTED_POOL_FILE_SHA = "0639eda1c84f2d5bc1e69940a4be842f6e2bfb56eb219b549ff8c4ebfd3ed187"
EXPECTED_POOL_CANON_SHA = "091fbaccc13892913bc435450ff0eb677119a5df259d8b6c0105d5a9a471152c"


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
    pair_level_summary,
    sign_flip_pvalue,
    student_t_ci95,
    write_strict_json,
)
from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # noqa: E402
from run_causal_relay02 import QWEN_DIR, TMP_ROOT, stratified_bootstrap_ci95_fams  # noqa: E402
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
from run_causal_relay22_sq_sweetspot import _load_font, _pair_avg  # noqa: E402

CR24_NPZ = TMP_ROOT / "causal_relay_24_cache" / "sq_fine_grid_and_maps.npz"
CR24_META = TMP_ROOT / "causal_relay_24_cache" / "meta.json"
CR25_NPZ = TMP_ROOT / "causal_relay_25_cache" / "k4_pilot_v03.npz"
CR25_META = TMP_ROOT / "causal_relay_25_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_25_ckpt"

DST_LAYER = 14
SEEDS = [28101, 28102, 28103, 28104, 28105]
THRESHOLDS = {"H1": 0.15, "H2": 0.10, "H3": 1.00, "H4": 0.15}
K4_FAMILIES = ("set_intersection", "injective_assignment", "boolean_circuit", "weighted_route_choice")
TRAIN_ARMS = ("K4_distinct", "K1_repeat4", "K1_single")
ALL_KEYS = ("K4_distinct", "K1_repeat4", "K1_single", "K4_shuffle", "nosnd_Q14")


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "pool_file_sha256": EXPECTED_POOL_FILE_SHA,
        "pool_canon_sha256": EXPECTED_POOL_CANON_SHA,
        "dst_layer": DST_LAYER,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "kl_beta": KL_BETA,
        "wd": LORA_WD,
        "lr_start": LORA_LR_START,
        "lr_end": LORA_LR_END,
        "thresholds": THRESHOLDS,
        "train_arms": list(TRAIN_ARMS),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _make_views(raw_tail4: np.ndarray, mu_s: np.ndarray, c_s: float) -> Dict[str, List[np.ndarray]]:
    norm = ((raw_tail4 - mu_s[None, None, :]) / np.float32(c_s)).astype(np.float32)
    return {
        "K4_distinct": [norm[i] for i in range(norm.shape[0])],
        "K1_repeat4": [np.repeat(norm[i, -1:, :], 4, axis=0) for i in range(norm.shape[0])],
        "K1_single": [norm[i, -1:, :] for i in range(norm.shape[0])],
        "K4_shuffle": [norm[i, ::-1, :].copy() for i in range(norm.shape[0])],
    }


def _family_t_ci_df3(item_eff: np.ndarray, fams: Sequence[str]) -> Dict[str, Any]:
    fam_means = {f: float(np.mean([item_eff[i] for i, ff in enumerate(fams) if ff == f])) for f in K4_FAMILIES}
    vals = np.asarray([fam_means[f] for f in K4_FAMILIES], dtype=np.float64)
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1))
    hw = 3.182446305284263 * std / math.sqrt(float(vals.size))  # exact t_{0.975, df=3}
    ci = {"mean": mean, "std": std, "low": mean - hw, "high": mean + hw, "df": 3}
    pair_stds = [float(np.std([item_eff[i] for i, ff in enumerate(fams) if ff == f], ddof=1)) for f in K4_FAMILIES]
    within_sd = float(np.sqrt(np.mean(np.square(pair_stds))))
    between_sd = std
    return {"family_means": {k: round(v, 4) for k, v in fam_means.items()}, "family_t_ci95_df3": ci, "within_family_sd": round(within_sd, 4), "between_family_sd": round(between_sd, 4)}


def render_chart_25(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: _load_font(s, bold=True)  # noqa: E731
    fm = _load_font(12, bold=False)
    fms = _load_font(11, bold=False)

    d.text((28, 14), "CAUSAL-RELAY-25 -- DRAFT-K4-BUDGET DEV PILOT (v0.3): MATCHED-BUDGET K=4 vs 4xK1", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "DEVELOPMENT-ONLY PILOT (not confirmatory freeze) | S18->Q14 W_orth | 4,608B K4/4xK1 vs 1,152B K1 | 5 seeds 28101..28105 | Ext repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Pilot Hypotheses (nats, 16 val pairs): 95% t-CI vs Thr", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 dsym K4 - K1_repeat4 > 0.15", "H1_K4_minus_K1rep4_dsym", 0.15, rep["hypotheses"]["H1"]["supported"]),
        ("H2 dsym K4 - K4_shuffle > 0.10", "H2_K4_minus_K4shuf_dsym", 0.10, rep["hypotheses"]["H2"]["supported"]),
        ("H3 logP K4 - nosnd_Q14 > 1.00", "H3_K4_minus_nosnd_logp", 1.00, rep["hypotheses"]["H3"]["supported"]),
        ("H4 dsym K4 - K1_single > 0.15", "H4_K4_minus_K1single_dsym", 0.15, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.5, 0.0, 1.2]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.3, max(all_v) + 0.5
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
        d.text((tx, y + 10 if mx(ci["mean"]) > (px0 + px1) * 0.55 else y - 9), txt, fill=col, font=fms)
    d.text((42, 424), "Yellow line = pre-reg pilot threshold. H1 = exact matched-budget (4,608B, 4 pos, 11,778p).", fill=(143, 165, 212), font=fms)

    # Panel 2: Arm comparison bars (Bin% & d_sym)
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Validation delta_sym (nats) & Binary Acc (%) vs B0", fill=(96, 165, 250), font=fb(14))
    arm_cols = [
        ("K4_distinct", (52, 211, 153)),
        ("K1_repeat4", (251, 191, 36)),
        ("K1_single", (167, 139, 250)),
        ("K4_shuffle", (248, 113, 113)),
        ("nosnd_Q14", (120, 134, 160)),
    ]
    vs = rep["val_summary_5seed"]
    b0 = rep["b0_plain_text_val"]
    # Left subchart: d_sym
    ds_vals = [vs[a]["delta_sym_mean"]["mean"] for a, _ in arm_cols] + [0.0, 0.5]
    dmin, dmax = min(ds_vals) - 0.15, max(ds_vals) + 0.25
    by0, by1 = 140, 390
    my = lambda v: by1 - (v - dmin) / (dmax - dmin) * (by1 - by0)  # noqa: E731
    d.rectangle([820, by0, 1140, by1], outline=(48, 66, 108), width=1)
    d.line([820, my(0), 1140, my(0)], fill=(120, 140, 175), width=1)
    for i, (ak, col) in enumerate(arm_cols):
        val = vs[ak]["delta_sym_mean"]["mean"]
        x0 = 834 + i * 60
        y_t, y_b = min(my(val), my(0)), max(my(val), my(0))
        d.rectangle([x0, y_t, x0 + 42, y_b], fill=col)
        lbl_s = ak.replace("_distinct", "").replace("_repeat4", "r4").replace("_single", "x1").replace("_shuffle", "sh")
        d.text((x0 + 2, by1 + 6), lbl_s[:6], fill=(200, 212, 236), font=fms)
        d.text((x0 - 2, y_t - 15 if val >= 0 else y_b + 2), f"{val:+.2f}", fill=col, font=fms)
    d.text((820, 116), "delta_sym (nats)", fill=(200, 212, 236), font=fm)
    # Right subchart: binary acc vs B0 lines
    rx0, rx1 = 1190, 1506
    d.rectangle([rx0, by0, rx1, by1], outline=(48, 66, 108), width=1)
    my_b = lambda v: by1 - v / 100.0 * (by1 - by0)  # noqa: E731
    d.line([rx0, my_b(50), rx1, my_b(50)], fill=(90, 110, 145), width=1)
    qb = b0["qwen25_05b"]["binary_pair_acc_pct"]
    sb = b0["smollm2_135m"]["binary_pair_acc_pct"]
    d.line([rx0, my_b(qb), rx1, my_b(qb)], fill=(96, 165, 250), width=2)
    d.text((rx0 + 4, my_b(qb) - 14), f"Qwen B0 {qb:.0f}%", fill=(96, 165, 250), font=fms)
    d.line([rx0, my_b(sb), rx1, my_b(sb)], fill=(244, 114, 182), width=2)
    d.text((rx0 + 4, my_b(sb) + 3), f"Smol B0 {sb:.0f}%", fill=(244, 114, 182), font=fms)
    for i, (ak, col) in enumerate(arm_cols):
        val = vs[ak]["binary_pair_acc_pct"]["mean"]
        x0 = rx0 + 12 + i * 59
        d.rectangle([x0, my_b(val), x0 + 40, by1], fill=col)
        lbl_s = ak.replace("_distinct", "").replace("_repeat4", "r4").replace("_single", "x1").replace("_shuffle", "sh")
        d.text((x0 + 2, by1 + 6), lbl_s[:6], fill=(200, 212, 236), font=fms)
        d.text((x0 + 2, my_b(val) - 15), f"{val:.0f}%", fill=col, font=fms)
    d.text((rx0, 116), "Binary Pair Acc (%)", fill=(200, 212, 236), font=fm)

    # Panel 3: Per-family K4 - K1_repeat4 d_sym
    d.rounded_rectangle([24, 480, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 494), "3. Per-Family delta_sym (K4_distinct vs K1_repeat4 vs K1_single)", fill=(251, 191, 36), font=fb(14))
    fam_short = {"set_intersection": "set_int", "injective_assignment": "inj_asg", "boolean_circuit": "bool_ckt", "weighted_route_choice": "wt_route"}
    pf_arms = [("K4_distinct", (52, 211, 153)), ("K1_repeat4", (251, 191, 36)), ("K1_single", (167, 139, 250)), ("K4_shuffle", (248, 113, 113))]
    vals_all = [0.0]
    for ak, _ in pf_arms:
        vals_all += [aggs[f"EXP_{ak}_dsym"]["per_family_means"][f] for f in K4_FAMILIES]
    vmin, vmax = min(vals_all) - 0.15, max(vals_all) + 0.25
    fx0, fx1, fy0, fy1 = 64, 730, 558, 822
    mfy = lambda v: fy1 - (v - vmin) / (vmax - vmin) * (fy1 - fy0)  # noqa: E731
    d.rectangle([fx0, fy0, fx1, fy1], outline=(48, 66, 108), width=1)
    d.line([fx0, mfy(0), fx1, mfy(0)], fill=(120, 140, 175), width=1)
    for lx, (ak, col) in enumerate(pf_arms):
        d.rectangle([50 + lx * 168, 526, 62 + lx * 168, 538], fill=col)
        d.text((68 + lx * 168, 525), ak, fill=(210, 220, 240), font=fms)
    gw = (fx1 - fx0) / 4
    for fi, fam in enumerate(K4_FAMILIES):
        cx = fx0 + fi * gw + 18
        for ai, (ak, col) in enumerate(pf_arms):
            val = aggs[f"EXP_{ak}_dsym"]["per_family_means"][fam]
            bx = cx + ai * 30
            yt, yb = min(mfy(val), mfy(0)), max(mfy(val), mfy(0))
            d.rectangle([bx, yt, bx + 24, yb], fill=col)
            if ai in (0, 1):
                d.text((bx - 3, yt - 13 if val >= 0 else yb + 2), f"{val:+.2f}", fill=col, font=fms)
        d.text((cx + 26, fy1 + 8), fam_short[fam], fill=(210, 220, 240), font=fm)

    # Panel 4: Summary table
    d.rounded_rectangle([780, 480, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 494), "4. Summary (5-Seed Mean) & Pilot Variance Diagnostics", fill=(192, 132, 252), font=fb(14))
    hdr_t = f"{'Arm':13s} {'T1/T5':>11s} {'Bin%':>6s} {'logP':>7s} {'d_sym':>7s} {'||dW||':>6s} {'Bytes':>6s}"
    d.text((798, 530), hdr_t, fill=(143, 165, 212), font=fms)
    d.line([798, 548, 1510, 548], fill=(48, 66, 108), width=1)
    by_map = {"K4_distinct": "4608B", "K1_repeat4": "4608B", "K1_single": "1152B", "K4_shuffle": "4608B", "nosnd_Q14": "0B"}
    for i, (ak, col) in enumerate(arm_cols):
        r = vs[ak]
        ln = f"{ak:13s} {r['top1_pct']['mean']:4.1f}/{r['top5_pct']['mean']:4.1f}% {r['binary_pair_acc_pct']['mean']:5.1f}% {r['mean_target_logp']['mean']:+6.2f} {r['delta_sym_mean']['mean']:+6.3f} {r['delta_w_fro']['mean']:5.2f} {by_map[ak]:>6s}"
        d.text((798, 558 + i * 26), ln, fill=col, font=fms)
    d.line([798, 698, 1510, 698], fill=(48, 66, 108), width=1)
    ft = rep["pilot_planning_diagnostics"]["H1_family_level_df3"]
    ci_f = ft["family_t_ci95_df3"]
    lines = [
        f"H1 family-level t-CI95 (df=3): {ci_f['mean']:+.3f} [{ci_f['low']:+.3f}, {ci_f['high']:+.3f}]",
        f"  within-fam SD={ft['within_family_sd']:.3f}  between-fam SD={ft['between_family_sd']:.3f}",
        f"  SmolLM2 B0 val: T1/T5={b0['smollm2_135m']['top1_pct']:.1f}/{b0['smollm2_135m']['top5_pct']:.1f}% bin={b0['smollm2_135m']['binary_pair_acc_pct']:.1f}% logP={b0['smollm2_135m']['mean_target_logp']:+.2f}",
        f"  Qwen2.5 B0 val: T1/T5={b0['qwen25_05b']['top1_pct']:.1f}/{b0['qwen25_05b']['top5_pct']:.1f}% bin={b0['qwen25_05b']['binary_pair_acc_pct']:.1f}% logP={b0['qwen25_05b']['mean_target_logp']:+.2f}",
        f"  Neutral R^2 S18->Q14 orth={rep['design']['neutral_r2_S18_to_Q14_orth']:.4f} | val codebook E/F/G/H disjoint from train A/B/C/D",
        "  NOTE: Exposed v0.3 dev pool ONLY. Not confirmatory DRAFT-K4-BUDGET.",
    ]
    for i, ln in enumerate(lines):
        d.text((798, 712 + i * 26), ln, fill=(210, 222, 244), font=fms)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return file_sha256(out_png)


def _stratified_boot_k4(item_effects: Sequence[float], item_families: Sequence[str], effect_index: int, n_resamples: int = 10_000, seed_root: int = 20261224) -> Dict[str, Any]:
    eff = np.asarray(item_effects, dtype=np.float64)
    groups = {fam: eff[[i for i, f in enumerate(item_families) if f == fam]] for fam in K4_FAMILIES if any(f == fam for f in item_families)}
    n_total = float(sum(len(v) for v in groups.values()))
    assert n_total == float(len(eff)), f"Family mismatch: {n_total} vs {len(eff)}"
    rng = np.random.default_rng([int(seed_root), int(effect_index)])
    totals = np.zeros(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, 2000):
        end = min(n_resamples, start + 2000)
        b = end - start
        acc = np.zeros(b, dtype=np.float64)
        for vals in groups.values():
            k = vals.shape[0]
            acc += vals[rng.integers(0, k, size=(b, k))].sum(axis=1)
        totals[start:end] = acc / n_total
    lo, hi = np.percentile(totals, [2.5, 97.5])
    return {"mean": float(np.mean(eff)), "low": float(lo), "high": float(hi), "resamples": int(n_resamples), "seed": [int(seed_root), int(effect_index)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-grads", action="store_true")
    ap.add_argument("--resume-sig", type=str, default=None)
    args = ap.parse_args()
    t0 = time.perf_counter()
    sig = compute_run_signature()
    accept_sigs = {sig} | ({args.resume_sig} if args.resume_sig else set())
    print(f"[CR25] Starting CAUSAL-RELAY-25 DRAFT-K4-BUDGET dev pilot (sig={sig}, check_grads={args.check_grads})", flush=True)

    assert file_sha256(POOL_PATH) == EXPECTED_POOL_FILE_SHA
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    assert pool["canonical_sha256"] == EXPECTED_POOL_CANON_SHA
    tr_items = [t for t in pool["tasks"] if t["split"] == "development_train"]
    va_items = [t for t in pool["tasks"] if t["split"] == "development_validation"]

    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    for it in tr_items + va_items:
        it["target_id"] = int(q_tok.encode(" " + it["target"])[0])
        it["alt_id"] = int(q_tok.encode(" " + it["alt_target"])[0])

    c24 = np.load(CR24_NPZ)
    c24_meta = json.loads(CR24_META.read_text(encoding="utf-8"))
    c25 = np.load(CR25_NPZ)
    c25_meta = json.loads(CR25_META.read_text(encoding="utf-8"))

    tr_bnds = _unpack_bounds(c25, "tr", (DST_LAYER,))
    va_bnds = _unpack_bounds(c25, "va", (DST_LAYER,))
    dst_norm = float(np.median([np.linalg.norm(b[DST_LAYER][t]) for b in tr_bnds for t in range(1, b[DST_LAYER].shape[0])]))
    print(f"[CR25] dst_norm Q{DST_LAYER}={dst_norm:.4f}", flush=True)

    mu_s = c24["mu_S_L18"].astype(np.float32)
    c_s = float(c24["c_S_L18"][0])
    tr_views = _make_views(c25["tr_S18_tail4"].astype(np.float32), mu_s, c_s)
    va_views = _make_views(c25["va_S18_tail4"].astype(np.float32), mu_s, c_s)

    # Single fixed train-only med||XW||=1.0000 scale derived from K4_distinct training slots
    W_raw = c24["W_orth_S18_to_Q14"].astype(np.float32)
    X_tr_k4 = np.concatenate(tr_views["K4_distinct"], axis=0)
    raw_med = float(np.median(np.linalg.norm(X_tr_k4 @ W_raw, axis=1)))
    W_sc = (W_raw / np.float32(raw_med + 1e-12)).astype(np.float32)
    sc_med = float(np.median(np.linalg.norm(X_tr_k4 @ W_sc, axis=1)))
    print(f"  [scale] W_orth_S18_to_Q14: med||XW|| {raw_med:.3f} -> {sc_med:.4f} (shared across all arms)", flush=True)

    q_emb_mm = load_qwen_emb_f32_mmap(create_if_missing=True)
    q_eng = QwenReceiverEngine(tail_start=DST_LAYER, emb_f32=q_emb_mm)

    p0_tr: Dict[int, List[np.ndarray]] = {}
    for klen in (4, 1):
        p0_list = []
        for i in range(len(tr_items)):
            h_z = splice_after_sink(tr_bnds[i][DST_LAYER], np.zeros((klen, 896), dtype=np.float32))
            p0_list.append(np.exp(forward_qwen_prefix_batch_lps(q_eng, [h_z], DST_LAYER)[0]).astype(np.float32))
        p0_tr[klen] = p0_list

    grad_checks: Dict[str, float] = {}
    for nm in TRAIN_ARMS:
        klen = 1 if nm == "K1_single" else 4
        net_chk = PrefixLoRAStitcher(W_sc, dst_norm, seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        gc = verify_arm_grads_at_layer(q_eng, DST_LAYER, nm, net_chk, tr_views[nm][1], tr_bnds[1][DST_LAYER], tr_items[1]["target_id"], p0_tr[klen][1])
        grad_checks.update(gc)
        print(f"  [grad OK] {nm} ({net_chk.n_params()}p, K={klen}): {gc}", flush=True)

    if args.check_grads:
        print(f"[CR25] --check-grads PASSED ({len(grad_checks)}/{len(grad_checks)} checks < 0.01).", flush=True)
        return 0

    pm_va: Dict[str, str] = {}
    va_pair_ids: List[str] = []
    for it in va_items:
        p = next(pr for pr in pool["pairs"] if pr["id"] == it["pair_id"])
        other = p["item_ids"][1] if p["item_ids"][0] == it["id"] else p["item_ids"][0]
        pm_va[it["id"]] = other
        va_pair_ids.append(it["pair_id"])
    va_fams = [it["family"] for it in va_items]

    net_z = PrefixLoRAStitcher(W_sc, dst_norm, seed=0)
    z_va = [np.zeros((4, 896), dtype=np.float32) for _ in va_items]
    ev_nosnd = eval_at_layer(q_eng, DST_LAYER, z_va, va_items, pm_va, va_bnds, net=net_z, track_copy_anc=False)
    ev_nosnd["delta_w_fro"] = 0.0
    print(f"  [nosnd_Q14] val logP={ev_nosnd['mean_target_logp']:+.3f} bin={ev_nosnd['binary_pair_acc_pct']:.1f}%", flush=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    res: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_KEYS}
    for _ in SEEDS:
        res["nosnd_Q14"].append(ev_nosnd)

    n_tr = len(tr_items)
    tr_tids = [it["target_id"] for it in tr_items]

    for a_idx, nm in enumerate(TRAIN_ARMS):
        klen = 1 if nm == "K1_single" else 4
        t_arm = time.perf_counter()
        print(f"  [ARM {nm}] S18->Q14 K={klen} lr={LORA_LR_START}->{LORA_LR_END} kl={KL_BETA} wd={LORA_WD} ep={FIXED_EPOCHS}", flush=True)
        feat_tr = tr_views[nm]
        feat_va = va_views[nm]
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") in accept_sigs:
                    res[nm].append(ck["val"])
                    if nm == "K4_distinct":
                        res["K4_shuffle"].append(ck["val_shuffle"])
                    print(f"    s={sd}: [CACHED] val d={np.mean(ck['val']['delta_sym']):+.3f}", flush=True)
                    continue

            net = PrefixLoRAStitcher(W_sc, dst_norm, seed=derive_stream_seed(sd, 15100 + a_idx * 10))
            rng_tr = derive_stream_rng(sd, 15200 + a_idx * 10)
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
                        p_s, c_s_l = net.forward_slots(feat_tr[int(idx)])
                        caches.append(c_s_l)
                        h_list.append(splice_after_sink(tr_bnds[int(idx)][DST_LAYER], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        btids.append(tr_tids[int(idx)])
                        bp0.append(p0_tr[klen][int(idx)])
                    _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, h_list, k_lens, DST_LAYER, btids, bp0, KL_BETA)
                    acc_g = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for c_s_l, d_p in zip(caches, dh_ps):
                        gi = net.backward_slots(d_p, c_s_l)
                        for k in net.names:
                            acc_g[k] += gi[k]
                    inv_b = np.float32(1.0 / len(idxs))
                    for k in net.names:
                        acc_g[k] *= inv_b
                    net.step_adamw(acc_g, lr, LORA_WD)

            dw = round(net.delta_w_fro(), 5)
            p_va = [net.forward_slots(x)[0] for x in feat_va]
            ev_va = eval_at_layer(q_eng, DST_LAYER, p_va, va_items, pm_va, va_bnds, net=net, track_copy_anc=False)
            ev_va["delta_w_fro"] = dw
            ck_obj: Dict[str, Any] = {"run_signature": sig, "arm": nm, "seed": sd, "n_params": net.n_params(), "val": ev_va}
            msg_sh = ""
            if nm == "K4_distinct":
                p_sh = [net.forward_slots(x)[0] for x in va_views["K4_shuffle"]]
                ev_sh = eval_at_layer(q_eng, DST_LAYER, p_sh, va_items, pm_va, va_bnds, net=net, track_copy_anc=False)
                ev_sh["delta_w_fro"] = dw
                ck_obj["val_shuffle"] = ev_sh
                res["K4_shuffle"].append(ev_sh)
                msg_sh = f" | shuf d={float(np.mean(ev_sh['delta_sym'])):+.3f} bin={ev_sh['binary_pair_acc_pct']:.1f}%"

            tmp_p = ck_path.with_suffix(".tmp")
            tmp_p.write_text(json.dumps(ck_obj), encoding="utf-8")
            tmp_p.replace(ck_path)
            res[nm].append(ev_va)
            print(
                f"    s={sd}: val T1/T5={ev_va['top1_pct']:4.1f}/{ev_va['top5_pct']:4.1f}% bin={ev_va['binary_pair_acc_pct']:5.1f}% "
                f"logP={ev_va['mean_target_logp']:+.2f} d={float(np.mean(ev_va['delta_sym'])):+.3f} sw={ev_va['answer_switch_rate_pct']:.0f}% ||dW||={dw:.3f}{msg_sh}",
                flush=True,
            )
        print(f"    [{nm}] done in {time.perf_counter()-t_arm:.1f}s", flush=True)

    def summarize(res_map: Mapping[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for nm in ALL_KEYS:
            rs = res_map[nm]
            out[nm] = {
                "n_params": 0 if nm == "nosnd_Q14" else 11778,
                "wire_bytes_fp16": 0 if nm == "nosnd_Q14" else (1152 if nm == "K1_single" else 4608),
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

    def mat_agg(mat: np.ndarray, h_idx: int) -> Dict[str, Any]:
        seed_means = mat.mean(axis=1).tolist()
        item_eff = mat.mean(axis=0)
        pf = {fam: round(float(np.mean([item_eff[i] for i, f in enumerate(va_fams) if f == fam])), 6) for fam in K4_FAMILIES}
        return {
            "seed_means": seed_means,
            "seed_t_ci95": student_t_ci95(seed_means),
            "item_bootstrap_ci95": _stratified_boot_k4(item_eff, list(va_fams), h_idx),
            "per_family_means": pf,
            "positive_seeds": int(sum(1 for v in seed_means if v > 0.0)),
            "_item_eff": item_eff,
        }

    vm_ds = {k: np.asarray([r["delta_sym"] for r in res[k]], dtype=np.float64) for k in ALL_KEYS}
    vm_lp = {k: np.asarray([r["gold_target_logp"] for r in res[k]], dtype=np.float64) for k in ALL_KEYS}

    aggs: Dict[str, Any] = {
        "H1_K4_minus_K1rep4_dsym": mat_agg(vm_ds["K4_distinct"] - vm_ds["K1_repeat4"], 0),
        "H2_K4_minus_K4shuf_dsym": mat_agg(vm_ds["K4_distinct"] - vm_ds["K4_shuffle"], 1),
        "H3_K4_minus_nosnd_logp": mat_agg(vm_lp["K4_distinct"] - vm_lp["nosnd_Q14"], 2),
        "H4_K4_minus_K1single_dsym": mat_agg(vm_ds["K4_distinct"] - vm_ds["K1_single"], 3),
    }
    for hi_o, ak in enumerate(ALL_KEYS):
        aggs[f"EXP_{ak}_dsym"] = mat_agg(vm_ds[ak], 20 + hi_o)

    pair_specs = {
        "H1_K4_minus_K1rep4_dsym": True,
        "H2_K4_minus_K4shuf_dsym": True,
        "H3_K4_minus_nosnd_logp": False,
        "H4_K4_minus_K1single_dsym": True,
    }
    h_keys = ["H1_K4_minus_K1rep4_dsym", "H2_K4_minus_K4shuf_dsym", "H3_K4_minus_nosnd_logp", "H4_K4_minus_K1single_dsym"]
    raw_ps, pair_raw_ps = [], []
    for hi, hk in enumerate(h_keys):
        item_eff = aggs[hk]["_item_eff"]
        sf = sign_flip_pvalue(item_eff, hi)
        aggs[hk]["sign_flip"] = sf
        raw_ps.append(float(sf["p_value"]))
        if pair_specs[hk]:
            pl = pair_level_summary(item_eff, va_pair_ids, fams=va_fams, alternative="greater", effect_index=hi)
        else:
            pvals, upids, upfams = _pair_avg(item_eff, va_pair_ids, va_fams)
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

    h1_fam_diag = _family_t_ci_df3(aggs["H1_K4_minus_K1rep4_dsym"]["_item_eff"], va_fams)
    h4_fam_diag = _family_t_ci_df3(aggs["H4_K4_minus_K1single_dsym"]["_item_eff"], va_fams)
    for d_ag in aggs.values():
        d_ag.pop("_item_eff", None)

    out_png = ASSETS_DIR / "causal_relay_25_k4_budget_pilot.png"
    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/25.0",
        "study_id": "CAUSAL-RELAY-25",
        "draft_slug": "DRAFT-K4-BUDGET-DEV-PILOT",
        "not_for_confirmatory_evaluation": True,
        "direction": "DRAFT-K4-BUDGET v0.3 dev pilot: SmolLM2 L18 -> Qwen2.5 L14 matched-budget K4 vs 4xK1",
        "run_signature": sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "internal_dev_pilot_self_reported",
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "design": {
            "pool_file_sha256": EXPECTED_POOL_FILE_SHA,
            "pool_canonical_sha256": EXPECTED_POOL_CANON_SHA,
            "dst_layer": DST_LAYER,
            "dst_norm": round(dst_norm, 4),
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "kl_beta": KL_BETA,
            "wd": LORA_WD,
            "lr_start": LORA_LR_START,
            "lr_end": LORA_LR_END,
            "thresholds_nats": THRESHOLDS,
            "neutral_r2_S18_to_Q14_orth": round(float(c24_meta["maps"]["S18_to_Q14"]["orth_val_r2_centered"]), 5),
            "w_train_scaling": {"raw_med_xw_norm": round(raw_med, 4), "scaled_med_xw_norm": round(sc_med, 4)},
            "grad_checks": grad_checks,
        },
        "b0_plain_text_val": c25_meta["b0_plain_text_val"],
        "val_summary_5seed": summarize(res),
        "pilot_planning_diagnostics": {"H1_family_level_df3": h1_fam_diag, "H4_family_level_df3": h4_fam_diag},
        "aggregates": aggs,
        "hypotheses": hypotheses,
        "figure_path": "assets/causal_relay_25_k4_budget_pilot.png",
    }
    out_json = BENCH_DIR / "causal_relay_25_report.json"
    write_strict_json(out_json, rep)
    fig_sha: str | None = None
    try:
        fig_sha = render_chart_25(rep, out_png)
        rep["figure_sha256"] = fig_sha
        write_strict_json(out_json, rep)
    except Exception as exc:
        print(f"[CR25] WARNING: chart rendering failed ({exc}); report JSON already saved.", flush=True)

    print(f"\n[CR25] DONE in {rep['runtime_seconds']:.1f}s -> {out_json}", flush=True)
    for hname, hk in zip(("H1", "H2", "H3", "H4"), h_keys):
        a = aggs[hk]
        ci = a["seed_t_ci95"]
        h = hypotheses[hname]
        print(
            f"  {hname} ({hk}): {ci['mean']:+.4f} t=[{ci['low']:+.4f},{ci['high']:+.4f}] "
            f"({a['positive_seeds']}/5, pair Holm p={a['pair_level_holm_p_value']:.5f}) -> {'PASS' if h['supported'] else 'FAIL'} {h['failed_criteria']}",
            flush=True,
        )
    print(f"  H1 family df=3 CI: {h1_fam_diag['family_t_ci95_df3']} within_sd={h1_fam_diag['within_family_sd']} between_sd={h1_fam_diag['between_family_sd']}", flush=True)
    print(f"  figure_sha256={fig_sha}", flush=True)
    print(f"  report_sha256={file_sha256(out_json)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
