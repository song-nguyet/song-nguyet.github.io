#!/usr/bin/env python3
"""CAUSAL-RELAY-09 (C32): Can LoRA-r8 + W_lex_v5 + late-layer stitching rescue TRUE BLIND '.' states (C25)?

Directly closes the single biggest methodological question left open by CAUSAL-RELAY-02..08:
  - In C25, TRUE BLIND sentence-final '.' states from 24L Qwen2.5-0.5B ("Note: the weather is not hot.",
    NO answer cue!) collapsed completely (H1 = -0.045 nats, 0.0% T1) under the old C24 recipe
    (L0 injection + 516k unregularized relay + 192 sentence-end bridge).
  - C26-C31 then switched to answer-aligned `oracle_text` states ("...so the weather is") AND upgraded
    to centering + W_lex_v5 + late-layer stitching + LoRA-r8 (11,778p).
  - We NEVER went back to test whether the C28-C31 recipe rescues TRUE BLIND '.' states -- OR whether
    non-lexical residual alignment (`W_ctx_orth`/`W_ctx_ridge` from C29) flips the winner against `W_lex_v5`
    when the transmitted state is a sentence summary rather than a next-token `lm_head` vector!

Zero new downloads, zero new Qwen forward passes (reuses exact cached `qwen_ctx_cache.npz` from C25,
`w_ctx_maps.npz` from C29, and `W_lex_v5` 3,955 clean words from C28).

Pre-registered confirmatory hypotheses (evaluated strictly at FIXED endpoint `ep=8`, 5 fresh seeds
`12101..12105`, Holm-adjusted sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 positive seeds):
  - H1 (Blind '.' rescue, C25 H1 threshold): `Delta_sym(L24_blind_wlex_kl) > 0.20 nats`
  - H2 (Causal sender necessity vs nosnd):    `logP(L24_blind_wlex_kl) - logP(L24_blind_wlex_nosnd) > 0.50 nats`
  - H3 (Contextual vs non-zero static L0 '.'):`logP(L24_blind_wlex_kl) - logP(L24_blind_L0_kl) > 0.20 nats`
  - H4 (W_ctx_orth vs W_lex on blind '.'):    `Delta_sym(L24_blind_wctx_orth_kl) - Delta_sym(L24_blind_wlex_kl) > 0.05 nats`

Exploratory diagnostics (explicitly labeled):
  - Blind '.' anisotropy audit (`pair_cos` raw vs `mu_tr`-centered vs `mu_bg`-centered across L0/L6/L12/L18/L24)
  - 5x2 zero-shot blind phase check (`Qwen L{0,6,12,18,24} -> SmolLM2 L{24,30}`)
  - `L24_blind_wctx_ridge_kl` vs `wctx_orth` vs `wlex` (tests if C29's R^2 proxy trap holds on blind '.')
  - `L24_blind_hybrid_kl` (`+1` `logit_gamma`, 11,779p) & `0L` readout (`L30_blind_wlex_kl`, `L30_blind_wctx_orth_kl`)
  - Leak-free linear `Delta`-probe inside Qwen's blind `L24` state (quantifies available sentence signal!)
  - Comparison against C25 (`-0.045`), C25 `B3-Blind4` (`3.13% / 28.13% / -7.338`), and C28 `oracle_text` (`+0.927`).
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
    LORA_RANK,
    LORA_SCALE,
    LORA_WD,
    LoRAStitcher,
    build_leak_free_w_lex_v5,
    cosine_lr,
    partial_fwd_bwd_last_kl,
)
from run_causal_relay06_residual_stitch import (  # noqa: E402
    EXPECTED_NEUTRAL_SHA,
    WCTX_MAPS_NPZ,
    ManifoldLoRAStitcher,
)
from run_causal_relay07_dualbasis_and_ceiling import DualBasisLoRAStitcher  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64, readout_logits  # noqa: E402

BLIND_CACHE_NPZ = TMP_ROOT / "causal_relay_02_cache" / "qwen_ctx_cache.npz"
BLIND_META_JSON = TMP_ROOT / "causal_relay_02_cache" / "qwen_ctx_meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_09_ckpt"

SEEDS = [12101, 12102, 12103, 12104, 12105]
SRC_CHECK_LAYERS = (0, 6, 12, 18, 24)
THRESHOLDS = {"H1": 0.20, "H2": 0.50, "H3": 0.20, "H4": 0.05}

# (arm_name, dst_layer, kind, src_mode, zero_sender)
ARM_SPECS: List[Tuple[str, int, str, str, bool]] = [
    ("L24_blind_wlex_kl", 24, "wlex", "L24", False),
    ("L24_blind_wlex_nosnd", 24, "wlex", "L24", True),
    ("L24_blind_L0_kl", 24, "wlex", "L0_raw", False),
    ("L24_blind_wctx_orth_kl", 24, "orth", "L24", False),
    ("L24_blind_wctx_ridge_kl", 24, "ridge", "L24", False),
    ("L24_blind_hybrid_kl", 24, "hybrid", "L24", False),
    ("L30_blind_wlex_kl", 30, "wlex", "L24", False),
    ("L30_blind_wctx_orth_kl", 30, "orth", "L24", False),
]


def pair_cos_mean(vecs: np.ndarray, tasks: Sequence[dict], pm: Mapping[str, str]) -> float:
    id_to_idx = {t["id"]: i for i, t in enumerate(tasks)}
    nrm = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)
    seen = set()
    cs = []
    for t in tasks:
        a, b = t["id"], pm[t["id"]]
        key = tuple(sorted((a, b)))
        if key in seen:
            continue
        seen.add(key)
        cs.append(float(np.dot(nrm[id_to_idx[a]], nrm[id_to_idx[b]])))
    return float(np.mean(cs))


def blind_linear_probe(
    tr_v: np.ndarray,
    ho_v: np.ndarray,
    tr_tasks: Sequence[dict],
    ho_tasks: Sequence[dict],
    tr_pairs: Sequence[Sequence[str]],
    ho_pairs: Sequence[Sequence[str]],
) -> Dict[str, Any]:
    """Exploratory leak-free Ridge binary probe inside Qwen blind L24 residual (pair-role +1/-1)."""
    def build_pair_deltas(vecs: np.ndarray, tasks: Sequence[dict], pairs: Sequence[Sequence[str]]):
        id_to_idx = {t["id"]: i for i, t in enumerate(tasks)}
        xs, ys, fs = [], [], []
        for a, b in pairs:
            ia, ib = id_to_idx[a], id_to_idx[b]
            xs.append(vecs[ia] - vecs[ib])
            ys.append(1.0)
            fs.append(tasks[ia]["family"])
            xs.append(vecs[ib] - vecs[ia])
            ys.append(-1.0)
            fs.append(tasks[ib]["family"])
        return np.stack(xs, axis=0).astype(np.float64), np.asarray(ys, dtype=np.float64), fs

    X_tr, y_tr, _ = build_pair_deltas(tr_v, tr_tasks, tr_pairs)
    X_ho, y_ho, f_ho = build_pair_deltas(ho_v, ho_tasks, ho_pairs)
    # Standard ridge solved via dual Gram (64x64) with lambda = 1.0 * mean diag
    G = X_tr @ X_tr.T
    lam = float(np.mean(np.diag(G))) + 1e-6
    alpha = np.linalg.solve(G + lam * np.eye(G.shape[0]), y_tr)
    pred_ho = (X_ho @ X_tr.T) @ alpha
    acc_all = 100.0 * float(np.mean(np.sign(pred_ho) == y_ho))
    pf = {}
    for fam in FAMILIES:
        idxs = [i for i, f in enumerate(f_ho) if f == fam]
        pf[fam] = round(100.0 * float(np.mean(np.sign(pred_ho[idxs]) == y_ho[idxs])), 2)
    return {"overall_pair_acc_pct": round(acc_all, 2), "per_family_acc_pct": pf}


def eval_arm(
    engine: SmolLM2Full30LayerEngine,
    net: Any,
    items: Sequence[dict],
    pm: Mapping[str, str],
    X_lex: np.ndarray,
    X_ctx: np.ndarray,
    bnds: Sequence[Dict[int, np.ndarray]],
    ld: int,
    kind: str,
    zero_s: bool,
) -> Dict[str, Any]:
    id_to_it = {it["id"]: it for it in items}
    xl_map = {it["id"]: (np.zeros_like(X_lex[i]) if zero_s else X_lex[i]) for i, it in enumerate(items)}
    xc_map = {it["id"]: (np.zeros_like(X_ctx[i]) if zero_s else X_ctx[i]) for i, it in enumerate(items)}
    lp_g, lp_d = {}, {}
    for i, it in enumerate(items):
        iid, pid = it["id"], pm[it["id"]]
        hg = bnds[i][ld].copy()
        hd = bnds[i][ld].copy()
        if kind == "hybrid":
            hg[-1], _ = net.forward(xl_map[iid], xc_map[iid], hg[-1])
            hd[-1], _ = net.forward(xl_map[pid], xc_map[pid], hd[-1])
        else:
            xg = xc_map[iid] if kind in ("ridge", "orth") else xl_map[iid]
            xd = xc_map[pid] if kind in ("ridge", "orth") else xl_map[pid]
            hg[-1], _ = net.forward(xg, hg[-1])
            hd[-1], _ = net.forward(xd, hd[-1])
        lg_g = readout_logits(engine, hg[-1]) if ld == 30 else forward_hooked(engine, hg, start_layer=ld, end_layer=30)[0]
        lg_d = readout_logits(engine, hd[-1]) if ld == 30 else forward_hooked(engine, hd, start_layer=ld, end_layer=30)[0]
        lp_g[iid] = log_softmax_f64(lg_g)
        lp_d[iid] = log_softmax_f64(lg_d)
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
        "learned_alpha": round(float(1.0 / (1.0 + math.exp(-float(np.clip(net.g[0], -10.0, 10.0))))), 4),
        "learned_gamma": round(float(1.0 / (1.0 + math.exp(-float(np.clip(net.logit_gamma[0], -10.0, 10.0))))), 4) if kind == "hybrid" else 0.0,
    }


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "thresholds": THRESHOLDS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def render_chart_09(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-09 -- BLIND '.' RESCUE TEST (24L QWEN2.5-0.5B -> 30L SMOLLM2-135M)", fill=(238, 244, 255), font=fb(19))
    d.text((28, 42), "No answer cue: sender sees only 'Note: ... .' | 64 held-out pairs | 5 seeds 12101..12105 | Fixed ep=8 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: Confirmatory H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 d_sym(L24_wlex) > 0.20", "H1_L24_blind_wlex_dsym", 0.20, rep["hypotheses"]["H1"]["supported"]),
        ("H2 L24_wlex - nosnd > 0.50", "H2_L24_blind_wlex_minus_nosnd", 0.50, rep["hypotheses"]["H2"]["supported"]),
        ("H3 L24_wlex - L0 '.' > 0.20", "H3_L24_blind_wlex_minus_L0", 0.20, rep["hypotheses"]["H3"]["supported"]),
        ("H4 wctx_orth - wlex > 0.05", "H4_L24_blind_orth_minus_wlex_dsym", 0.05, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.5, 0.0, 0.6]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.3, max(all_v) + 0.5
    px0, px1 = 278, 728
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
        tx = px0 + 6 if mx(ci["mean"]) > (px0 + px1) * 0.55 else int(mx(max(ci["high"], thr))) + 12
        tx = min(tx, px1 - 245)
        d.rectangle([tx - 3, y + 10, tx + len(txt) * 7, y + 25], fill=(12, 19, 36))
        d.text((tx, y + 11), txt, fill=col, font=fms)
    d.text((42, 412), "Yellow tick = pre-registered threshold. Tests rescue of C25 (-0.045 nats) without answer cue.", fill=(154, 174, 216), font=fms)

    # Panel 2: Anisotropy & Linear Probe inside Qwen blind '.' states
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Blind '.' Geometry & Zero-Shot Probe (No Task Training)", fill=(96, 165, 250), font=fb(14))
    geo = rep["blind_geometry"]
    d.text((798, 118), f"{'Layer':<7} {'raw_cos':>8} {'mu_tr':>8} {'mu_bg':>8} {'ZS_D24b':>9} {'ZS_D30b':>9}", fill=(154, 174, 216), font=fms)
    d.line([798, 136, 1510, 136], fill=(45, 62, 102), width=1)
    zs_pd = rep["zero_shot_blind_bin_pct"]
    for i, sl in enumerate(SRC_CHECK_LAYERS):
        g = geo[f"L{sl}"]
        y = 148 + i * 28
        d.text(
            (798, y),
            f"S L{sl:<3} {g['raw_pair_cos']:8.4f} {g['mu_tr_pair_cos']:8.4f} {g['mu_bg_pair_cos']:8.4f} "
            f"{zs_pd[f'S{sl}_D24']:8.1f}% {zs_pd[f'S{sl}_D30']:8.1f}%",
            fill=(224, 232, 248), font=fms,
        )
    pr = rep["blind_linear_probe_L24"]
    d.line([798, 298, 1510, 298], fill=(45, 62, 102), width=1)
    d.text((798, 310), f"Leak-free Ridge delta-probe in Qwen blind L24: overall {pr['overall_pair_acc_pct']:.1f}% pair acc", fill=(251, 191, 36), font=fb(13))
    pf = pr["per_family_acc_pct"]
    f_cols = [("neg_polarity", "neg_pol"), ("role_binding", "role"), ("update_overwrite", "upd"), ("context_anchor", "ctx_anc")]
    bx0 = 798
    for i, (fk, fl) in enumerate(f_cols):
        v = pf[fk]
        x0 = bx0 + i * 176
        bw = 152
        d.rectangle([x0, 344, x0 + bw, 368], fill=(24, 34, 62), outline=(45, 62, 102))
        fw = max(2, int(bw * v / 100.0))
        d.rectangle([x0, 344, x0 + fw, 368], fill=(52, 211, 153) if v >= 70 else ((251, 191, 36) if v >= 58 else (248, 113, 113)))
        d.text((x0 + 8, 349), f"{fl}: {v:.1f}%", fill=(245, 248, 255), font=fb(12))
    d.text((798, 386), "Linear probe proves whether minimal-pair contrast IS present in Qwen's blind '.' state.", fill=(154, 174, 216), font=fms)
    d.text((798, 412), "Refs: C25 old blind L24 = -0.045 nats (0.0/0.9%) | C25 B3-Blind4 = 3.1/28.1% (-7.34) | C28 oracle = +0.927", fill=(154, 174, 216), font=fms)

    # Panel 3: Trained Blind Arms Table
    d.rounded_rectangle([24, 476, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Trained Blind '.' Arms (5-Seed Mean, Fixed ep=8)", fill=(251, 191, 36), font=fb(14))
    arms = rep["arm_summary_5seed"]
    arm_order = [
        ("L24_blind_wlex_kl", "L24 wlex (11.8k)"),
        ("L24_blind_wctx_orth_kl", "L24 wctx_orth"),
        ("L24_blind_wctx_ridge_kl", "L24 wctx_ridge"),
        ("L24_blind_hybrid_kl", "L24 hybrid (+1)"),
        ("L30_blind_wlex_kl", "L30 wlex (0L)"),
        ("L30_blind_wctx_orth_kl", "L30 wctx_orth"),
        ("L24_blind_L0_kl", "L24 static L0 '.'"),
        ("L24_blind_wlex_nosnd", "L24 nosnd ctrl"),
    ]
    d.text((42, 524), f"{'Arm':<19} {'T1%':>5} {'T5%':>5} {'Bin%':>6} {'logP':>7} {'d_sym':>7} {'sw%':>6}", fill=(154, 174, 216), font=fms)
    d.line([42, 542, 738, 542], fill=(45, 62, 102), width=1)
    for i, (ak, albl) in enumerate(arm_order):
        a = arms[ak]
        y = 556 + i * 38
        col = (52, 211, 153) if a["delta_sym_mean"]["mean"] >= 0.20 else ((248, 113, 113) if ("nosnd" in ak or "L0" in ak) else (224, 232, 248))
        d.text(
            (42, y),
            f"{albl:<19} {a['top1_pct']['mean']:5.1f} {a['top5_pct']['mean']:5.1f} {a['binary_pair_acc_pct']['mean']:6.1f} "
            f"{a['mean_target_logp']['mean']:7.2f} {a['delta_sym_mean']['mean']:+7.3f} {a['answer_switch_rate_pct']['mean']:6.1f}",
            fill=col, font=fms,
        )

    # Panel 4: Per-family delta_sym comparison (blind L24 wlex vs wctx_orth vs wctx_ridge vs L30 wlex)
    d.rounded_rectangle([780, 476, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Per-Family Blind '.' delta_sym (nats): W_lex vs W_ctx", fill=(192, 132, 252), font=fb(14))
    pf_series = [
        ("L24 wlex", rep["aggregates"]["H1_L24_blind_wlex_dsym"]["per_family_means"], (52, 211, 153)),
        ("L24 orth", rep["aggregates"]["EXP_L24_blind_orth_dsym"]["per_family_means"], (96, 165, 250)),
        ("L24 ridge", rep["aggregates"]["EXP_L24_blind_ridge_dsym"]["per_family_means"], (251, 191, 36)),
        ("L30 wlex", rep["aggregates"]["EXP_L30_blind_wlex_dsym"]["per_family_means"], (192, 132, 252)),
    ]
    all_fv = [0.0, 0.5, -0.3]
    for _, pfm, _ in pf_series:
        all_fv += list(pfm.values())
    ymin, ymax = min(all_fv) - 0.15, max(all_fv) + 0.25
    px0, px1, py0, py1 = 852, 1506, 558, 816
    myp = lambda v: py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)  # noqa: E731
    d.rectangle([px0, py0, px1, py1], outline=(55, 76, 120), width=1)
    d.line([px0, myp(0.0), px1, myp(0.0)], fill=(120, 140, 180), width=1)
    d.text((px0 - 40, myp(0.0) - 6), "0.0", fill=(154, 174, 216), font=fms)
    # legend
    for si, (slbl, _, scol) in enumerate(pf_series):
        lx = 852 + si * 150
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
            if abs(val) < 0.14 and si in (1, 2):
                ty = (y0 - (26 if si == 2 else 14)) if val >= 0 else (y1 + (15 if si == 2 else 3))
            else:
                ty = y0 - 14 if val >= 0 else y1 + 3
            d.text((bx - 4, ty), f"{val:+.2f}", fill=scol, font=fms)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return file_sha256(out_png)


def cmd_run() -> int:
    t_start = time.perf_counter()
    sig = compute_run_signature()
    print(f"[CAUSAL-RELAY-09] run_signature={sig} | seeds={SEEDS} | fixed_ep={FIXED_EPOCHS}", flush=True)

    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    engine = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    for tasks in (v2["train_tasks"], v2["heldout_tasks"]):
        for t in tasks:
            t["target_id"] = int(tok.encode(" " + t["target"])[0])
            t["alt_target_id"] = int(tok.encode(" " + t["alt_target"])[0])

    pm_ho = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    id_to_ho = {t["id"]: t for t in v2["heldout_tasks"]}
    id_to_idx_ho = {t["id"]: i for i, t in enumerate(v2["heldout_tasks"])}

    bz = np.load(BLIND_CACHE_NPZ)
    bmeta = json.loads(BLIND_META_JSON.read_text(encoding="utf-8"))
    assert bmeta["split_canonical_sha256"] == EXPECTED_SPLIT_SHA
    wctx = np.load(WCTX_MAPS_NPZ)
    W_lex_v5, n_clean, newly_rem = build_leak_free_w_lex_v5(v2, oot)
    mu_Q_neu = wctx["mu_Q"].astype(np.float32)
    c_Q_neu = float(wctx["c_Q"][0])
    mu_S_24 = wctx["mu_S_L24"].astype(np.float32)
    rms_S_24 = float(wctx["rms_S_L24"][0])
    W_orth_24 = wctx["W_orth_L24"].astype(np.float32)
    W_ridge_24 = wctx["W_ridge_L24"].astype(np.float32)
    mu_S_30 = wctx["mu_S_L30"].astype(np.float32)
    rms_S_30 = float(wctx["rms_S_L30"][0])
    W_orth_30 = wctx["W_orth_L30"].astype(np.float32)

    # Receiver boundary states (exact same prompt format as C25-C30!)
    tr_bnds = []
    for t in v2["train_tasks"]:
        ids = tok.encode(t["receiver_prefix"] + t["receiver_bridge"])
        _, _, b = forward_hooked(engine, engine.embed_tokens[ids].astype(np.float32), capture_boundaries=True)
        tr_bnds.append({24: b[24], 30: b[30]})
    ho_bnds = []
    for t in v2["heldout_tasks"]:
        ids = tok.encode(t["receiver_prefix"] + t["receiver_bridge"])
        _, _, b = forward_hooked(engine, engine.embed_tokens[ids].astype(np.float32), capture_boundaries=True)
        ho_bnds.append({24: b[24], 30: b[30]})
    dst_norm = {ld: float(np.median([np.linalg.norm(b[ld][-1]) for b in tr_bnds])) for ld in (24, 30)}

    # 1. Geometry audit + 5x2 zero-shot blind check + linear probe
    print("  [Audit] Blind '.' anisotropy & zero-shot check across L0/L6/L12/L18/L24...", flush=True)
    geo: Dict[str, Any] = {}
    zs_bin: Dict[str, float] = {}
    zs_dsym: Dict[str, float] = {}
    for sl in SRC_CHECK_LAYERS:
        tr_s = bz[f"train_L{sl}"].astype(np.float32)
        ho_s = bz[f"heldout_L{sl}"].astype(np.float32)
        bg_s = bz[f"bg_L{sl}"].astype(np.float32)
        mu_tr = tr_s.mean(0, keepdims=True)
        mu_bg = bg_s.mean(0, keepdims=True)
        raw_c = pair_cos_mean(ho_s, v2["heldout_tasks"], pm_ho)
        tr_c = pair_cos_mean(ho_s - mu_tr, v2["heldout_tasks"], pm_ho) if sl > 0 else 1.0
        bg_c = pair_cos_mean(ho_s - mu_bg, v2["heldout_tasks"], pm_ho)
        geo[f"L{sl}"] = {"raw_pair_cos": round(raw_c, 5), "mu_tr_pair_cos": round(tr_c, 5), "mu_bg_pair_cos": round(bg_c, 5)}
        xh = unit_rows(ho_s) if sl == 0 else unit_rows(ho_s - mu_tr)
        for ld in (24, 30):
            nd = np.float32(dst_norm[ld])
            lps_g, lps_d = {}, {}
            for i, it in enumerate(v2["heldout_tasks"]):
                p_i = id_to_idx_ho[pm_ho[it["id"]]]
                for dct, vec in ((lps_g, xh[i]), (lps_d, xh[p_i])):
                    u = vec @ W_lex_v5
                    u = u / (np.linalg.norm(u) + 1e-8)
                    h = ho_bnds[i][ld].copy()
                    h[-1] = np.float32(0.5) * h[-1] + np.float32(0.5) * nd * u.astype(np.float32)
                    lg = readout_logits(engine, h[-1]) if ld == 30 else forward_hooked(engine, h, start_layer=ld, end_layer=30)[0]
                    dct[it["id"]] = log_softmax_f64(lg)
            bin_ok = sum(1 for it in v2["heldout_tasks"] if lps_g[it["id"]][it["target_id"]] > lps_g[it["id"]][it["alt_target_id"]])
            ds_l = [
                symmetric_swap_contrast(
                    lps_g[it["id"]][it["target_id"]], lps_d[it["id"]][it["target_id"]],
                    lps_g[pm_ho[it["id"]]][id_to_ho[pm_ho[it["id"]]]["target_id"]],
                    lps_d[pm_ho[it["id"]]][id_to_ho[pm_ho[it["id"]]]["target_id"]],
                )
                for it in v2["heldout_tasks"]
            ]
            zs_bin[f"S{sl}_D{ld}"] = round(100.0 * bin_ok / len(v2["heldout_tasks"]), 2)
            zs_dsym[f"S{sl}_D{ld}"] = round(float(np.mean(ds_l)), 4)
        print(f"    S_L{sl:02d}: raw={raw_c:.4f} mu_tr={tr_c:.4f} mu_bg={bg_c:.4f} | ZS D24={zs_bin[f'S{sl}_D24']:.1f}% ({zs_dsym[f'S{sl}_D24']:+.3f}) D30={zs_bin[f'S{sl}_D30']:.1f}% ({zs_dsym[f'S{sl}_D30']:+.3f})", flush=True)

    probe_res = blind_linear_probe(
        bz["train_L24"].astype(np.float32), bz["heldout_L24"].astype(np.float32),
        v2["train_tasks"], v2["heldout_tasks"], v2["train_pairs"], v2["heldout_pairs"],
    )
    print(f"  [Probe L24 blind '.'] {probe_res}", flush=True)

    # 2. Features & KL soft priors
    mu_tr_24 = bz["train_L24"].astype(np.float32).mean(0, keepdims=True)
    X_lex_tr = unit_rows(bz["train_L24"].astype(np.float32) - mu_tr_24)
    X_lex_ho = unit_rows(bz["heldout_L24"].astype(np.float32) - mu_tr_24)
    X_L0_tr = unit_rows(bz["train_L0"].astype(np.float32))  # non-zero static '.' control!
    X_L0_ho = unit_rows(bz["heldout_L0"].astype(np.float32))
    X_ctx_tr = ((bz["train_L24"].astype(np.float32) - mu_Q_neu[None, :]) / np.float32(c_Q_neu)).astype(np.float32)
    X_ctx_ho = ((bz["heldout_L24"].astype(np.float32) - mu_Q_neu[None, :]) / np.float32(c_Q_neu)).astype(np.float32)

    tids_tr = [t["target_id"] for t in v2["train_tasks"]]
    priors: Dict[int, List[np.ndarray]] = {24: [], 30: []}
    for ld in (24, 30):
        for i in range(len(tids_tr)):
            lg0 = readout_logits(engine, tr_bnds[i][30][-1]) if ld == 30 else forward_hooked(engine, tr_bnds[i][24], start_layer=24, end_layer=30)[0]
            priors[ld].append(np.exp(log_softmax_f64(lg0)).astype(np.float32))

    # 3. Train & evaluate 8 arms x 5 fresh seeds
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    seed_results: Dict[str, List[Dict[str, Any]]] = {a[0]: [] for a in ARM_SPECS}
    for a_idx, (arm_name, ld, kind, src_mode, zero_s) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        print(f"  [Arm {arm_name}] ld={ld} kind={kind} src={src_mode} zero_s={zero_s}", flush=True)
        xl_tr_cur = X_L0_tr if src_mode == "L0_raw" else X_lex_tr
        xl_ho_cur = X_L0_ho if src_mode == "L0_raw" else X_lex_ho
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{arm_name}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") == sig:
                    seed_results[arm_name].append(ck["eval"])
                    print(f"    [ckpt] s={sd} logP={ck['eval']['mean_target_logp']:+.3f} d={float(np.mean(ck['eval']['delta_sym'])):+.3f}", flush=True)
                    continue
            init_seed = derive_stream_seed(sd, 900 + a_idx)
            if kind == "hybrid":
                net: Any = DualBasisLoRAStitcher(W_lex_v5, W_orth_24, norm_dst=dst_norm[ld], seed=init_seed, rank=LORA_RANK, scale=LORA_SCALE)
            elif kind == "orth":
                W_m = (W_orth_30 if ld == 30 else W_orth_24) * np.float32(c_Q_neu)
                net = ManifoldLoRAStitcher(W_m, mu_S_30 if ld == 30 else mu_S_24, norm_scale=(rms_S_30 if ld == 30 else rms_S_24), seed=init_seed, rank=LORA_RANK, scale=LORA_SCALE)
            elif kind == "ridge":
                W_m = W_ridge_24 * np.float32(c_Q_neu)
                net = ManifoldLoRAStitcher(W_m, mu_S_24, norm_scale=rms_S_24, seed=init_seed, rank=LORA_RANK, scale=LORA_SCALE)
            else:
                net = LoRAStitcher(W_lex_v5, norm_dst=dst_norm[ld], seed=init_seed, rank=LORA_RANK, scale=LORA_SCALE)

            rng = derive_stream_rng(sd, 920 + a_idx)
            n_tr = len(v2["train_tasks"])
            for ep in range(FIXED_EPOCHS):
                lr = cosine_lr(ep, FIXED_EPOCHS, LORA_LR_START, LORA_LR_END)
                order = rng.permutation(n_tr)
                for b0 in range(0, n_tr, BATCH_SIZE):
                    bidx = order[b0 : b0 + BATCH_SIZE]
                    acc_g: Dict[str, np.ndarray] = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for idx in bidx.tolist():
                        hc = tr_bnds[idx][ld].copy()
                        if kind == "hybrid":
                            xl = np.zeros_like(xl_tr_cur[idx]) if zero_s else xl_tr_cur[idx]
                            xc = np.zeros_like(X_ctx_tr[idx]) if zero_s else X_ctx_tr[idx]
                            hc[-1], c = net.forward(xl, xc, hc[-1])
                        else:
                            xv = X_ctx_tr[idx] if kind in ("orth", "ridge") else xl_tr_cur[idx]
                            if zero_s:
                                xv = np.zeros_like(xv)
                            hc[-1], c = net.forward(xv, hc[-1])
                        _, _, dh = partial_fwd_bwd_last_kl(engine, hc, ld, tids_tr[idx], soft_prior=priors[ld][idx], kl_beta=KL_BETA)
                        gs = net.backward(dh, c)
                        for k in net.names:
                            acc_g[k] += gs[k]
                    inv_b = np.float32(1.0 / len(bidx))
                    for k in net.names:
                        acc_g[k] *= inv_b
                    net.step_adamw(acc_g, lr=lr, wd=LORA_WD)

            ev = eval_arm(engine, net, v2["heldout_tasks"], pm_ho, xl_ho_cur, X_ctx_ho, ho_bnds, ld, kind, zero_s)
            ev["n_params"] = net.n_params()
            write_strict_json(ck_path, {"run_signature": sig, "eval": ev})
            seed_results[arm_name].append(ev)
            print(
                f"    s={sd}: T1={ev['top1_pct']:4.1f}% T5={ev['top5_pct']:4.1f}% bin={ev['binary_pair_acc_pct']:5.1f}% "
                f"logP={ev['mean_target_logp']:+6.2f} d={float(np.mean(ev['delta_sym'])):+.3f} sw={ev['answer_switch_rate_pct']:4.1f}%",
                flush=True,
            )
        print(f"    [{arm_name}] done in {time.perf_counter() - t_arm:.1f}s", flush=True)

    # 4. Aggregate & confirmatory H1-H4
    def summ(a_name: str) -> Dict[str, Any]:
        rs = seed_results[a_name]
        return {
            "n_params": rs[0]["n_params"],
            "top1_pct": student_t_ci95([r["top1_pct"] for r in rs]),
            "top5_pct": student_t_ci95([r["top5_pct"] for r in rs]),
            "mean_target_logp": student_t_ci95([r["mean_target_logp"] for r in rs]),
            "binary_pair_acc_pct": student_t_ci95([r["binary_pair_acc_pct"] for r in rs]),
            "answer_switch_rate_pct": student_t_ci95([r["answer_switch_rate_pct"] for r in rs]),
            "delta_sym_mean": student_t_ci95([float(np.mean(r["delta_sym"])) for r in rs]),
            "learned_alpha": student_t_ci95([r["learned_alpha"] for r in rs]),
            "learned_gamma": student_t_ci95([r["learned_gamma"] for r in rs]),
        }

    arm_summary = {a[0]: summ(a[0]) for a in ARM_SPECS}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]

    def make_c(mat_fn, boot_tag: int, sf_tag: int | None = None) -> Dict[str, Any]:
        mat = np.asarray([mat_fn(s) for s in range(len(SEEDS))], dtype=np.float64)
        sm = np.mean(mat, axis=1)
        im = np.mean(mat, axis=0)
        out = {
            "seed_means": [float(x) for x in sm],
            "seed_t_ci95": student_t_ci95(sm.tolist()),
            "item_bootstrap_ci95": stratified_bootstrap_ci95_fams(im, ho_fams, boot_tag, n_resamples=10000, seed_root=20261224),
            "per_family_means": {
                fn: round(float(np.mean(im[[i for i, f in enumerate(ho_fams) if f == fn]])), 6)
                for fn in FAMILIES
            },
            "positive_seeds": int(np.sum(sm > 0.0)),
        }
        if sf_tag is not None:
            out["sign_flip"] = sign_flip_pvalue(im.tolist(), sf_tag, n_draws=20000, seed_root=20261225)
        return out

    aggs: Dict[str, Any] = {
        "H1_L24_blind_wlex_dsym": make_c(lambda s: seed_results["L24_blind_wlex_kl"][s]["delta_sym"], 900, 90),
        "H2_L24_blind_wlex_minus_nosnd": make_c(
            lambda s: np.asarray(seed_results["L24_blind_wlex_kl"][s]["gold_target_logp"]) - np.asarray(seed_results["L24_blind_wlex_nosnd"][s]["gold_target_logp"]), 901, 91
        ),
        "H3_L24_blind_wlex_minus_L0": make_c(
            lambda s: np.asarray(seed_results["L24_blind_wlex_kl"][s]["gold_target_logp"]) - np.asarray(seed_results["L24_blind_L0_kl"][s]["gold_target_logp"]), 902, 92
        ),
        "H4_L24_blind_orth_minus_wlex_dsym": make_c(
            lambda s: np.asarray(seed_results["L24_blind_wctx_orth_kl"][s]["delta_sym"]) - np.asarray(seed_results["L24_blind_wlex_kl"][s]["delta_sym"]), 903, 93
        ),
        "EXP_L24_blind_orth_dsym": make_c(lambda s: seed_results["L24_blind_wctx_orth_kl"][s]["delta_sym"], 904),
        "EXP_L24_blind_ridge_dsym": make_c(lambda s: seed_results["L24_blind_wctx_ridge_kl"][s]["delta_sym"], 905),
        "EXP_L24_blind_hyb_dsym": make_c(lambda s: seed_results["L24_blind_hybrid_kl"][s]["delta_sym"], 906),
        "EXP_L30_blind_wlex_dsym": make_c(lambda s: seed_results["L30_blind_wlex_kl"][s]["delta_sym"], 907),
        "EXP_L30_blind_orth_dsym": make_c(lambda s: seed_results["L30_blind_wctx_orth_kl"][s]["delta_sym"], 908),
        "EXP_L24_ridge_minus_orth_logp": make_c(
            lambda s: np.asarray(seed_results["L24_blind_wctx_ridge_kl"][s]["gold_target_logp"]) - np.asarray(seed_results["L24_blind_wctx_orth_kl"][s]["gold_target_logp"]), 909
        ),
        "EXP_L24_minus_L30_wlex_dsym": make_c(
            lambda s: np.asarray(seed_results["L24_blind_wlex_kl"][s]["delta_sym"]) - np.asarray(seed_results["L30_blind_wlex_kl"][s]["delta_sym"]), 910
        ),
    }

    h_keys = ("H1_L24_blind_wlex_dsym", "H2_L24_blind_wlex_minus_nosnd", "H3_L24_blind_wlex_minus_L0", "H4_L24_blind_orth_minus_wlex_dsym")
    h_ids = ("H1", "H2", "H3", "H4")
    holm_ps = holm_adjust([aggs[hk]["sign_flip"]["p_value"] for hk in h_keys])
    hyps: Dict[str, Any] = {}
    for hid, hk, hp in zip(h_ids, h_keys, holm_ps):
        aggs[hk]["holm_p_value"] = hp
        hyps[hid] = evaluate_decision_rule(
            seed_means=aggs[hk]["seed_means"],
            seed_ci=aggs[hk]["seed_t_ci95"],
            boot_ci=aggs[hk]["item_bootstrap_ci95"],
            threshold=THRESHOLDS[hid],
            holm_p=hp,
        )

    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/9.0",
        "study_id": "CAUSAL-RELAY-09",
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
            "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
            "w_lex_clean_rows": n_clean,
            "w_lex_additional_oot_removed": newly_rem,
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "thresholds_nats": THRESHOLDS,
        },
        "blind_geometry": geo,
        "zero_shot_blind_bin_pct": zs_bin,
        "zero_shot_blind_dsym": zs_dsym,
        "blind_linear_probe_L24": probe_res,
        "reference_prior_studies": {
            "C25_blind_L24_old_recipe": {"delta_sym": -0.0453, "top1_pct": 0.0, "top5_pct": 0.94, "logp": -7.454},
            "C25_B3_Blind4": {"top1_pct": 3.13, "top5_pct": 28.13, "logp": -7.338},
            "C28_oracle_L24_lora8_kl": {"delta_sym": 0.9267, "top1_pct": 5.94, "top5_pct": 19.69, "logp": -5.392},
        },
        "arm_summary_5seed": arm_summary,
        "aggregates": aggs,
        "hypotheses": hyps,
        "limitations": [
            "Single base-model pair (Qwen2.5-0.5B -> SmolLM2-135M), white-box receiver access, 64 in-template blind '.' minimal pairs.",
            "Static L0 '.' control uses raw unit-norm '.' embedding (non-zero constant input) so it learns an optimal constant template bias distinct from zero-sender.",
            "Geometry audit, linear probe, 5x2 zero-shot check, wctx_ridge, hybrid, and L30 arms are exploratory diagnostics.",
            "Author-run, self-reported; external independent reproductions remain 0.",
        ],
        "artifacts": {
            "command": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay09_blind_rescue.py",
            "report_path": "bench/causal_relay_09_report.json",
            "figure_path": "assets/causal_relay_09_blind_rescue.png",
        },
    }
    fig_path = ASSETS_DIR / "causal_relay_09_blind_rescue.png"
    rep["artifacts"]["figure_sha256"] = render_chart_09(rep, fig_path)
    rep_path = BENCH_DIR / "causal_relay_09_report.json"
    write_strict_json(rep_path, rep)
    print(f"\n[DONE] Saved {rep_path} ({file_sha256(rep_path)[:12]}...) and {fig_path} ({rep['artifacts']['figure_sha256'][:12]}...)", flush=True)
    for hid, hk in zip(h_ids, h_keys):
        ci = aggs[hk]["seed_t_ci95"]
        print(f"  {hid} ({hk}): {ci['mean']:+.4f} [{ci['low']:+.4f}, {ci['high']:+.4f}] ({aggs[hk]['positive_seeds']}/5) p_holm={aggs[hk]['holm_p_value']:.4f} -> {'PASS' if hyps[hid]['supported'] else 'FAIL'}", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.parse_args()
    raise SystemExit(cmd_run())
