#!/usr/bin/env python3
"""CAUSAL-RELAY-31 (C54): Capable-Sender `2x2` Anchor-vs-Chunk Multi-Slot Pre-Freeze Pilot
(`Qwen2.5-0.5B L18 -> SmolLM2-135M L24` on `DRAFT-K4-BUDGET` v0.4 ordered 4-family pool).

DEVELOPMENT-ONLY PRE-FREEZE PILOT (`not_for_confirmatory_evaluation: true`,
`pytorch_reference_parity_verified: false` — Pythia-70M PyTorch reference parity remains unrun
on Android Termux; pinned manifest at `bench/dev/pythia70m_checkpoint_manifest.json`).

Directly tests the two mechanisms diagnosed in C53 (`SmolLM2-135M L18 -> Qwen2.5-0.5B L14`,
where SmolLM2 B0 was 34.38% vs Qwen2.5 B0 68.75% across 4/4 ordered families, and 20-token
uniform chunks blurred causal clause updates to `H1 = +0.0202 nats`):
  1. Capable sender (`Qwen2.5-0.5B L18`, `B0 = 68.75%` bin, 4/4 families > 50%) relaying into
     `SmolLM2-135M L24` (`6L` remaining, `B0 = 34.38%`, zero-dict neutral `W_ridge_Q18_to_S24`).
  2. Clean `2x2` matched-budget factorial (`4,608 B` mapped FP16 / `7,168 B` raw `896-D`,
     `4` spliced positions, `11,778`p, single shared train-only `med||XW||=1.0000` scale from
     `K4_anchors`, `kl_beta=0.50, wd=0.05, lr=0.006->0.001, ep=8`, 5 fresh seeds `34101..34105`):
       - `K4_anchors`:        4 quarter-end causal states `[pt[-1] for pt in split(h[1:], 4)]`
       - `K1_anchor_repeat4`: 4 copies of exact mean of those exact same 4 quarter-end tokens!
       - `K4_chunks`:         4 uniform interior chunk means (exact C53 pooling on Qwen L18!)
       - `K1_chunk_repeat4`:  4 copies of 100% interior mean (exact C53 4xK1 control on Qwen L18!)
       - `K1_anchor_single`:  single-slot `K=1` mean of the 4 quarter-end anchor states (`1,152 B` mapped)
       - `K4_anchors_shuf`:   reversed slot order `[3,2,1,0]` on trained `K4_anchors`
       - `nosnd_S24`:         zeroed `4x576` prefix (`0`p)

Pre-registered pilot hypotheses (directional `greater`, Holm-adjusted pair-level sign-flip
`p < 0.05` across 32 val pairs, 10k stratified pair bootstrap, >=4/5 positive seeds; plus
exact `F=4` family-level Student-t CI `df=3, t_0.975=3.18245` diagnostic):
  - H1 (Matched-budget anchor multi-slot, 32 pairs): `d_sym(K4_anchors - K1_anchor_repeat4) > +0.15 nats`
  - H2 (Matched-budget chunk multi-slot, 32 pairs):  `d_sym(K4_chunks  - K1_chunk_repeat4)  > +0.10 nats`
  - H3 (Sharp anchors vs 20-tok chunk blur, 32 prs): `d_sym(K4_anchors - K4_chunks)         > +0.10 nats`
  - H4 (Causal sender necessity vs nosnd, 32 pairs): `logP(K4_anchors  - nosnd_S24)         > +1.00 nats`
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
from typing import Any, Dict, List, Mapping

import numpy as np
from PIL import Image, ImageDraw

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"
ASSETS_DIR = HUB_ROOT / "assets"
POOL_PATH = BENCH_DIR / "dev" / "causal_relay_draft_k4_budget_pool_v0.4.json"
EXPECTED_POOL_FILE_SHA = "26e1c03adb1eb70de2a05ebb0a8cb63570a88fc476a0ae65e8750f6c66db6509"
EXPECTED_POOL_CANON_SHA = "349d823b7cdff3528f2654d3d8724994f60c950349add717792998ca61b587b6"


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
from full_30layer_latent_cot_benchmark import (  # noqa: E402
    ExactBPETokenizer,
    SmolLM2Full30LayerEngine,
    ensure_cached,
)
from run_causal_relay02 import TMP_ROOT  # noqa: E402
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
    forward_prefix_batch_lps,
    partial_fwd_bwd_prefix_batch_kl,
    splice_after_sink,
)
from run_causal_relay23_qs_depth_ladder import (  # noqa: E402
    _load_font,
    _pair_avg,
    eval_smol_at_layer,
    unpack_rx,
)
from run_causal_relay30_v04_pilot import (  # noqa: E402
    C53_FAMILIES,
    _family_t_ci95_df3,
    _stratified_boot_c53,
)

CR16_NPZ = TMP_ROOT / "causal_relay_16_cache" / "w_ctx_qs_mid_maps.npz"
CR16_META = TMP_ROOT / "causal_relay_16_cache" / "meta.json"
CR31_NPZ = TMP_ROOT / "causal_relay_31_cache" / "qwen_v04_anchor_vs_chunk.npz"
CR31_META = TMP_ROOT / "causal_relay_31_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_31_ckpt"

SRC_LAYER = 18
DST_LAYER = 24
SEEDS = [34101, 34102, 34103, 34104, 34105]
THRESHOLDS = {"H1": 0.15, "H2": 0.10, "H3": 0.10, "H4": 1.00}
TRAIN_ARMS = ("K4_anchors", "K1_anchor_repeat4", "K4_chunks", "K1_chunk_repeat4", "K1_anchor_single")
ALL_KEYS = ("K4_anchors", "K1_anchor_repeat4", "K4_chunks", "K1_chunk_repeat4", "K1_anchor_single", "K4_anchors_shuf", "nosnd_S24")


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "pool_file_sha256": EXPECTED_POOL_FILE_SHA,
        "pool_canon_sha256": EXPECTED_POOL_CANON_SHA,
        "src_layer": SRC_LAYER,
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


def _make_views_31(z: Mapping[str, np.ndarray], prefix: str, mu_q: np.ndarray, c_q: float) -> Dict[str, List[np.ndarray]]:
    norm = lambda x: ((x.astype(np.float32) - mu_q[None, None, :]) / np.float32(c_q)).astype(np.float32)  # noqa: E731
    a4 = norm(z[f"{prefix}_anchors4"])
    am1 = norm(z[f"{prefix}_anchor_mean1"])
    c4 = norm(z[f"{prefix}_chunks4"])
    cm1 = norm(z[f"{prefix}_chunk_mean1"])
    return {
        "K4_anchors": [a4[i] for i in range(a4.shape[0])],
        "K1_anchor_repeat4": [np.repeat(am1[i], 4, axis=0) for i in range(am1.shape[0])],
        "K4_chunks": [c4[i] for i in range(c4.shape[0])],
        "K1_chunk_repeat4": [np.repeat(cm1[i], 4, axis=0) for i in range(cm1.shape[0])],
        "K1_anchor_single": [am1[i] for i in range(am1.shape[0])],
        "K4_anchors_shuf": [a4[i, ::-1, :].copy() for i in range(a4.shape[0])],
    }


def verify_smol_grads_k(
    s_eng: SmolLM2Full30LayerEngine,
    dst_layer: int,
    label: str,
    net: PrefixLoRAStitcher,
    x_slots: np.ndarray,
    h_rx: np.ndarray,
    tid: int,
    p0: np.ndarray,
) -> Dict[str, float]:
    p_s, cache = net.forward_slots(x_slots)
    klen = int(p_s.shape[0])
    h_sp = splice_after_sink(h_rx, p_s)
    _, _, dh_ps = partial_fwd_bwd_prefix_batch_kl(s_eng, [h_sp], [klen], dst_layer, [tid], [p0], KL_BETA)
    grads = net.backward_slots(dh_ps[0], cache)

    out: Dict[str, float] = {}
    u_dh = (dh_ps[0] / (np.linalg.norm(dh_ps[0]) + 1e-12)).astype(np.float32)
    eps_dh = np.float32(5e-2)
    lp_p = partial_fwd_bwd_prefix_batch_kl(s_eng, [splice_after_sink(h_rx, p_s + eps_dh * u_dh)], [klen], dst_layer, [tid], [p0], KL_BETA)[0][0]
    lp_m = partial_fwd_bwd_prefix_batch_kl(s_eng, [splice_after_sink(h_rx, p_s - eps_dh * u_dh)], [klen], dst_layer, [tid], [p0], KL_BETA)[0][0]
    fd_dh = (lp_p - lp_m) / (2.0 * float(eps_dh))
    an_dh = float(np.sum(dh_ps[0] * u_dh))
    rel_dh = abs(fd_dh - an_dh) / max(1e-4, abs(fd_dh) + abs(an_dh))
    out[f"{label}_dh_prefix_rel"] = round(rel_dh, 6)
    assert rel_dh < 0.01, f"{label}_dh_prefix failed: ana={an_dh:.6f} fd={fd_dh:.6f} rel={rel_dh:.6f}"

    for pname, eps_p in (("A", 5e-2), ("B", 5e-2), ("g", 2e-2), ("log_s", 1e-2)):
        arr = getattr(net, pname)
        u = (grads[pname] / (np.linalg.norm(grads[pname]) + 1e-12)).astype(np.float32)
        orig = arr.copy()
        arr[:] = orig + np.float32(eps_p) * u
        pp, _ = net.forward_slots(x_slots)
        lp_p = partial_fwd_bwd_prefix_batch_kl(s_eng, [splice_after_sink(h_rx, pp)], [klen], dst_layer, [tid], [p0], KL_BETA)[0][0]
        arr[:] = orig - np.float32(eps_p) * u
        pm_, _ = net.forward_slots(x_slots)
        lp_m = partial_fwd_bwd_prefix_batch_kl(s_eng, [splice_after_sink(h_rx, pm_)], [klen], dst_layer, [tid], [p0], KL_BETA)[0][0]
        arr[:] = orig
        fd = (lp_p - lp_m) / (2.0 * eps_p)
        an = float(np.sum(grads[pname] * u))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        out[f"{label}_{pname}_rel"] = round(rel, 6)
        assert rel < 0.01, f"{label}_{pname} failed: ana={an:.6f} fd={fd:.6f} rel={rel:.6f}"
    return out


def render_chart_31(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: _load_font(s, bold=True)  # noqa: E731
    fm = _load_font(12, bold=False)
    fms = _load_font(11, bold=False)

    d.text((28, 14), "CAUSAL-RELAY-31 (C54) -- CAPABLE-SENDER 2x2 ANCHOR-vs-CHUNK PILOT: Qwen2.5 L18 -> SmolLM2 L24 (v0.4)", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "DEV-ONLY PRE-FREEZE (not confirmatory; Pythia parity: NO) | 72/96 BPE-multiset-identical | W_ridge_Q18_to_S24 | 5 seeds 34101..34105 | Ext repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Pilot Hypotheses (nats, 32 val pairs): 95% t-CI vs Thr", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 dsym K4anc - K1anc4 > 0.15", "H1_K4anc_minus_K1anc4_dsym", 0.15, rep["hypotheses"]["H1"]["supported"]),
        ("H2 dsym K4chk - K1chk4 > 0.10", "H2_K4chk_minus_K1chk4_dsym", 0.10, rep["hypotheses"]["H2"]["supported"]),
        ("H3 dsym K4anc - K4chk  > 0.10", "H3_K4anc_minus_K4chk_dsym", 0.10, rep["hypotheses"]["H3"]["supported"]),
        ("H4 logP K4anc - nosnd  > 1.00", "H4_K4anc_minus_nosnd_logp", 1.00, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.3, 0.0, 1.2]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.3, max(all_v) + 0.55
    px0, px1 = 294, 728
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
        if mx(ci["high"]) > px1 - 245:
            tx = px0 + 4
            ty = y + 12
        else:
            tx = int(mx(max(ci["high"], thr))) + 10
            ty = y - 9
        d.rectangle([tx - 3, ty - 1, tx + len(txt) * 7, ty + 14], fill=(12, 19, 36))
        d.text((tx, ty), txt, fill=col, font=fms)
    d.text((42, 424), "Yellow = pre-reg pilot thr. H1 & H2 match exact tokens, bytes, 4 pos, 11,778p.", fill=(143, 165, 212), font=fms)

    # Panel 2: d_sym & Binary Acc across 2x2 + controls
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Validation delta_sym (nats) & Binary Acc (%) vs B0", fill=(96, 165, 250), font=fb(14))
    arm_cols = [
        ("K4_anchors", (52, 211, 153)),
        ("K1_anchor_repeat4", (251, 191, 36)),
        ("K4_chunks", (96, 165, 250)),
        ("K1_chunk_repeat4", (148, 163, 184)),
        ("K1_anchor_single", (167, 139, 250)),
        ("K4_anchors_shuf", (248, 113, 113)),
    ]
    short_lbl = {
        "K4_anchors": "K4a",
        "K1_anchor_repeat4": "K1a4",
        "K4_chunks": "K4c",
        "K1_chunk_repeat4": "K1c4",
        "K1_anchor_single": "K1a1",
        "K4_anchors_shuf": "shuf",
    }
    vs = rep["val_summary_5seed"]
    b0 = rep["b0_plain_text_val"]
    ds_vals = [vs[a]["delta_sym_mean"]["mean"] for a, _ in arm_cols] + [0.0, 0.5]
    dmin, dmax = min(ds_vals) - 0.25, max(ds_vals) + 0.40
    by0, by1 = 152, 390
    my = lambda v: by1 - (v - dmin) / (dmax - dmin) * (by1 - by0)  # noqa: E731
    d.rectangle([808, by0, 1148, by1], outline=(48, 66, 108), width=1)
    d.line([808, my(0), 1148, my(0)], fill=(120, 140, 175), width=1)
    d.text((808, 118), "delta_sym (nats)", fill=(200, 212, 236), font=fm)
    for i, (ak, col) in enumerate(arm_cols):
        val = vs[ak]["delta_sym_mean"]["mean"]
        x0 = 818 + i * 54
        yt, yb = min(my(val), my(0)), max(my(val), my(0))
        d.rectangle([x0, yt, x0 + 38, yb], fill=col)
        d.text((x0 + 2, by1 + 6), short_lbl[ak], fill=(200, 212, 236), font=fms)
        ty = max(by0 + 2, yt - 14) if val >= 0 else min(by1 - 13, yb + 2)
        d.rectangle([x0 - 2, ty - 1, x0 + 40, ty + 12], fill=(12, 19, 36))
        d.text((x0 - 1, ty), f"{val:+.2f}", fill=col, font=fms)

    rx0, rx1 = 1180, 1518
    d.rectangle([rx0, by0, rx1, by1], outline=(48, 66, 108), width=1)
    my_b = lambda v: by1 - v / 100.0 * (by1 - by0)  # noqa: E731
    d.line([rx0, my_b(50), rx1, my_b(50)], fill=(90, 110, 145), width=1)
    qb = b0["qwen25_05b"]["binary_pair_acc_pct"]
    sb = b0["smollm2_135m"]["binary_pair_acc_pct"]
    d.line([rx0, my_b(qb), rx1, my_b(qb)], fill=(96, 165, 250), width=2)
    d.line([rx0, my_b(sb), rx1, my_b(sb)], fill=(244, 114, 182), width=2)
    d.text((rx0, 116), "Binary Acc (%)", fill=(200, 212, 236), font=fm)
    d.text((rx0, 134), f"Rx Smol B0={sb:.1f}% | Tx Qwen B0={qb:.1f}%", fill=(244, 114, 182), font=fms)
    for i, (ak, col) in enumerate(arm_cols):
        val = vs[ak]["binary_pair_acc_pct"]["mean"]
        x0 = rx0 + 10 + i * 54
        d.rectangle([x0, my_b(val), x0 + 38, by1], fill=col)
        d.text((x0 + 2, by1 + 6), short_lbl[ak], fill=(200, 212, 236), font=fms)
        d.text((x0 + 3, min(by1 - 14, my_b(val) + 4)), f"{val:.0f}%", fill=(10, 15, 28), font=fms)

    # Panel 3: Per-family delta_sym across 4 ordered families (2x2 arms)
    d.rounded_rectangle([24, 480, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 494), "3. Per-Family delta_sym (2x2 Matched-Budget Factorial, nats)", fill=(251, 191, 36), font=fb(14))
    pf_arms = arm_cols[:4]
    fam_short = {
        "chain_substitution": "chain_sub",
        "lifo_register_ops": "lifo_reg",
        "chronological_custody": "custody",
        "ordered_exclusion_v4": "excl_v4",
    }
    vals_all = [0.0, 0.4]
    for ak, _ in pf_arms:
        vals_all += [aggs[f"EXP_{ak}_dsym"]["per_family_means"][f] for f in C53_FAMILIES]
    vmin, vmax = min(vals_all) - 0.25, max(vals_all) + 0.45
    fx0, fx1, fy0, fy1 = 58, 736, 560, 822
    mfy = lambda v: fy1 - (v - vmin) / (vmax - vmin) * (fy1 - fy0)  # noqa: E731
    d.rectangle([fx0, fy0, fx1, fy1], outline=(48, 66, 108), width=1)
    d.line([fx0, mfy(0), fx1, mfy(0)], fill=(120, 140, 175), width=1)
    leg_lbl = {
        "K4_anchors": "K4_anchors",
        "K1_anchor_repeat4": "4xK1_anc",
        "K4_chunks": "K4_chunks",
        "K1_chunk_repeat4": "4xK1_chk",
    }
    for lx, (ak, col) in enumerate(pf_arms):
        d.rectangle([46 + lx * 174, 526, 58 + lx * 174, 538], fill=col)
        d.text((64 + lx * 174, 525), leg_lbl[ak], fill=(210, 220, 240), font=fms)
    gw = (fx1 - fx0) / 4.0
    for fi, fam in enumerate(C53_FAMILIES):
        cx = fx0 + fi * gw + 14
        for ai, (ak, col) in enumerate(pf_arms):
            val = aggs[f"EXP_{ak}_dsym"]["per_family_means"][fam]
            bx = cx + ai * 35
            yt, yb = min(mfy(val), mfy(0)), max(mfy(val), mfy(0))
            d.rectangle([bx, yt, bx + 29, yb], fill=col)
            if ai in (0, 2):
                ty = max(fy0 + 2, yt - 14) if val >= 0 else min(fy1 - 13, yb + 2)
                lbl_v = f"{val:+.2f}"
                d.rectangle([bx - 2, ty - 1, bx + 33, ty + 12], fill=(12, 19, 36))
                d.text((bx - 1, ty), lbl_v, fill=col, font=fms)
        d.text((cx + 28, fy1 + 10), fam_short[fam], fill=(210, 220, 240), font=fm)
    ft1 = rep["exploratory"]["family_level_t_df3"]["H1_K4anc_minus_K1anc4_dsym"]
    ft3 = rep["exploratory"]["family_level_t_df3"]["H3_K4anc_minus_K4chk_dsym"]
    d.text((48, 860), f"df=3 fam CI: H1={ft1['mean']:+.3f} [{ft1['low']:+.2f},{ft1['high']:+.2f}] ({ft1['positive_families']}/4) | H3={ft3['mean']:+.3f} [{ft3['low']:+.2f},{ft3['high']:+.2f}] ({ft3['positive_families']}/4)", fill=(165, 185, 225), font=fms)

    # Panel 4: Summary table
    d.rounded_rectangle([780, 480, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 494), "4. Summary (5-Seed Mean) | Order Sensitivity & Honesty Gates", fill=(192, 132, 252), font=fb(14))
    d.text((798, 524), f"{'Arm':18s} {'T1/T5':>11s} {'Bin%':>6s} {'logP':>7s} {'d_sym':>7s} {'||dW||':>6s} {'RxBytes':>7s}", fill=(143, 165, 212), font=fms)
    d.line([798, 542, 1516, 542], fill=(48, 66, 108), width=1)
    by_map = {
        "K4_anchors": "4608B",
        "K1_anchor_repeat4": "4608B",
        "K4_chunks": "4608B",
        "K1_chunk_repeat4": "4608B",
        "K1_anchor_single": "1152B",
        "K4_anchors_shuf": "4608B",
        "nosnd_S24": "0B",
    }
    tbl_rows = arm_cols + [("nosnd_S24", (120, 134, 160))]
    for i, (ak, col) in enumerate(tbl_rows):
        r = vs[ak]
        ln = f"{ak:18s} {r['top1_pct']['mean']:4.1f}/{r['top5_pct']['mean']:4.1f}% {r['binary_pair_acc_pct']['mean']:5.1f}% {r['mean_target_logp']['mean']:+6.2f} {r['delta_sym_mean']['mean']:+6.3f} {r['delta_w_fro']['mean']:5.2f} {by_map[ak]:>7s}"
        d.text((798, 550 + i * 24), ln, fill=col, font=fms)
    d.line([798, 726, 1516, 726], fill=(48, 66, 108), width=1)
    sh_ci = aggs["EXP_K4anc_minus_shuf_dsym"]["seed_t_ci95"]
    s1_ci = aggs["EXP_K4anc_minus_K1single_dsym"]["seed_t_ci95"]
    ix_ci = aggs["EXP_2x2_anchor_chunk_interaction_dsym"]["seed_t_ci95"]
    lines = [
        f"EXP slot-order K4anc - shuf: {sh_ci['mean']:+.3f} [{sh_ci['low']:+.2f}, {sh_ci['high']:+.2f}] ({aggs['EXP_K4anc_minus_shuf_dsym']['positive_seeds']}/5)",
        f"EXP K4anc - K1_anchor_single: {s1_ci['mean']:+.3f} [{s1_ci['low']:+.2f}, {s1_ci['high']:+.2f}] | 2x2 interaction: {ix_ci['mean']:+.3f}",
        f"Qwen2.5 L18 -> SmolLM2 L24 neutral W_ridge R^2 = {rep['design']['neutral_r2_Q18_to_S24_ridge']:.4f}",
        f"Rx SmolLM2 B0={sb:.1f}% bin (primacy-inv.) vs Tx Qwen2.5 B0={qb:.1f}% bin (4/4 >50%)",
        "HONESTY BOUNDARY: Dev-only pre-freeze pilot; external independent reproductions = 0.",
    ]
    for i, ln in enumerate(lines):
        col_l = (248, 113, 113) if i == 4 else (210, 222, 244)
        d.text((798, 738 + i * 26), ln, fill=col_l, font=fms)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return file_sha256(out_png)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-grads", action="store_true")
    ap.add_argument("--resume-sig", type=str, default=None)
    args = ap.parse_args()
    t0 = time.perf_counter()
    sig = compute_run_signature()
    accept_sigs = {sig} | ({args.resume_sig} if args.resume_sig else set())
    print(f"[CR31] Starting CAUSAL-RELAY-31 Qwen2.5 L18 -> SmolLM2 L24 2x2 v0.4 pilot (sig={sig}, check_grads={args.check_grads})", flush=True)

    assert file_sha256(POOL_PATH) == EXPECTED_POOL_FILE_SHA
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    assert pool["canonical_sha256"] == EXPECTED_POOL_CANON_SHA
    assert pool["not_for_confirmatory_evaluation"] is True
    tr_items = [t for t in pool["tasks"] if t["split"] == "development_train"]
    va_items = [t for t in pool["tasks"] if t["split"] == "development_validation"]

    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    for it in tr_items + va_items:
        t_ids = s_tok.encode(" " + it["target"])
        a_ids = s_tok.encode(" " + it["alt_target"])
        assert len(t_ids) == 1 and len(a_ids) == 1
        it["target_id"] = int(t_ids[0])
        it["alt_id"] = int(a_ids[0])

    c16 = np.load(CR16_NPZ)
    c16_meta = json.loads(CR16_META.read_text(encoding="utf-8"))
    c31 = np.load(CR31_NPZ)
    c31_meta = json.loads(CR31_META.read_text(encoding="utf-8"))

    tr_rx = unpack_rx(c31, "tr", (DST_LAYER,))
    va_rx = unpack_rx(c31, "va", (DST_LAYER,))
    dst_norm = float(np.median([np.linalg.norm(b[DST_LAYER][t]) for b in tr_rx for t in range(1, b[DST_LAYER].shape[0])]))
    print(f"[CR31] SmolLM2 dst_norm L{DST_LAYER}={dst_norm:.4f}", flush=True)

    mu_q = c16["mu_Q_L18"].astype(np.float32)
    c_q = float(c16["c_Q_L18"][0])
    tr_views = _make_views_31(c31, "tr", mu_q, c_q)
    va_views = _make_views_31(c31, "va", mu_q, c_q)

    W_raw = c16["W_ridge_Q18"].astype(np.float32)
    X_tr_anc = np.concatenate(tr_views["K4_anchors"], axis=0)
    raw_med = float(np.median(np.linalg.norm(X_tr_anc @ W_raw, axis=1)))
    W_sc = (W_raw / np.float32(raw_med + 1e-12)).astype(np.float32)
    sc_med = float(np.median(np.linalg.norm(X_tr_anc @ W_sc, axis=1)))
    print(f"  [scale] W_ridge_Q18_to_S24: med||XW|| {raw_med:.3f} -> {sc_med:.4f} (shared across all arms)", flush=True)

    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    p0_tr: Dict[int, List[np.ndarray]] = {}
    for klen in (4, 1):
        p0_tr[klen] = [
            np.exp(forward_prefix_batch_lps(s_eng, [splice_after_sink(tr_rx[i][DST_LAYER], np.zeros((klen, 576), dtype=np.float32))], DST_LAYER)[0]).astype(np.float32)
            for i in range(len(tr_items))
        ]

    grad_checks: Dict[str, float] = {}
    for nm in TRAIN_ARMS:
        klen = 1 if nm == "K1_anchor_single" else 4
        net_chk = PrefixLoRAStitcher(W_sc, dst_norm, seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        gc_s = verify_smol_grads_k(s_eng, DST_LAYER, nm, net_chk, tr_views[nm][1], tr_rx[1][DST_LAYER], tr_items[1]["target_id"], p0_tr[klen][1])
        grad_checks.update(gc_s)
        print(f"  [grad OK] {nm} ({net_chk.n_params()}p, K={klen}): {gc_s}", flush=True)

    if args.check_grads:
        print(f"[CR31] --check-grads PASSED ({len(grad_checks)}/{len(grad_checks)} checks < 0.01).", flush=True)
        return 0

    pm_va: Dict[str, str] = {}
    va_pair_ids: List[str] = []
    pair_lookup = {pr["id"]: pr for pr in pool["pairs"]}
    for it in va_items:
        p = pair_lookup[it["pair_id"]]
        pm_va[it["id"]] = p["item_ids"][1] if p["item_ids"][0] == it["id"] else p["item_ids"][0]
        va_pair_ids.append(it["pair_id"])
    va_fams = [it["family"] for it in va_items]

    net_z = PrefixLoRAStitcher(W_sc, dst_norm, seed=0)
    z_va = [np.zeros((4, 576), dtype=np.float32) for _ in va_items]
    ev_nosnd = eval_smol_at_layer(s_eng, DST_LAYER, z_va, va_items, pm_va, va_rx, net=net_z, track_copy_anc=False)
    ev_nosnd["delta_w_fro"] = 0.0
    print(f"  [nosnd_S24] val logP={ev_nosnd['mean_target_logp']:+.3f} bin={ev_nosnd['binary_pair_acc_pct']:.1f}%", flush=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    res: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_KEYS}
    for _ in SEEDS:
        res["nosnd_S24"].append(ev_nosnd)

    n_tr = len(tr_items)
    tr_tids = [it["target_id"] for it in tr_items]

    for a_idx, nm in enumerate(TRAIN_ARMS):
        klen = 1 if nm == "K1_anchor_single" else 4
        t_arm = time.perf_counter()
        print(f"  [ARM {nm}] Q18->S24 K={klen} lr={LORA_LR_START}->{LORA_LR_END} kl={KL_BETA} wd={LORA_WD} ep={FIXED_EPOCHS}", flush=True)
        feat_tr = tr_views[nm]
        feat_va = va_views[nm]
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") in accept_sigs:
                    res[nm].append(ck["val"])
                    if nm == "K4_anchors":
                        res["K4_anchors_shuf"].append(ck["val_shuffle"])
                    print(f"    s={sd}: [CACHED] val d={np.mean(ck['val']['delta_sym']):+.3f}", flush=True)
                    continue

            net = PrefixLoRAStitcher(W_sc, dst_norm, seed=derive_stream_seed(sd, 20100 + a_idx * 10))
            rng_tr = derive_stream_rng(sd, 20200 + a_idx * 10)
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
                        h_list.append(splice_after_sink(tr_rx[int(idx)][DST_LAYER], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        btids.append(tr_tids[int(idx)])
                        bp0.append(p0_tr[klen][int(idx)])
                    _, _, dh_ps = partial_fwd_bwd_prefix_batch_kl(s_eng, h_list, k_lens, DST_LAYER, btids, bp0, KL_BETA)
                    acc_g = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for c_s_l, d_p in zip(caches, dh_ps):
                        gs = net.backward_slots(d_p, c_s_l)
                        for k in net.names:
                            acc_g[k] += gs[k]
                    inv_b = np.float32(1.0 / len(idxs))
                    net.step_adamw({k: v * inv_b for k, v in acc_g.items()}, lr=lr, wd=LORA_WD)

            p_va = [net.forward_slots(x)[0] for x in feat_va]
            ev_va = eval_smol_at_layer(s_eng, DST_LAYER, p_va, va_items, pm_va, va_rx, net=net, track_copy_anc=False)
            ev_va["delta_w_fro"] = round(net.delta_w_fro(), 5)
            ck_payload: Dict[str, Any] = {"run_signature": sig, "arm": nm, "seed": sd, "val": ev_va}
            if nm == "K4_anchors":
                p_sh = [net.forward_slots(x)[0] for x in va_views["K4_anchors_shuf"]]
                ev_sh = eval_smol_at_layer(s_eng, DST_LAYER, p_sh, va_items, pm_va, va_rx, net=net, track_copy_anc=False)
                ev_sh["delta_w_fro"] = ev_va["delta_w_fro"]
                ck_payload["val_shuffle"] = ev_sh
                res["K4_anchors_shuf"].append(ev_sh)
            tmp_ck = ck_path.with_suffix(".json.tmp")
            write_strict_json(tmp_ck, ck_payload)
            tmp_ck.replace(ck_path)
            res[nm].append(ev_va)
            print(
                f"    s={sd}: val T1/T5={ev_va['top1_pct']:.1f}/{ev_va['top5_pct']:.1f}% "
                f"bin={ev_va['binary_pair_acc_pct']:.1f}% logP={ev_va['mean_target_logp']:+.3f} "
                f"d_sym={np.mean(ev_va['delta_sym']):+.3f} ||dW||={ev_va['delta_w_fro']:.2f}",
                flush=True,
            )
        print(f"  [ARM {nm} done in {time.perf_counter() - t_arm:.1f}s]", flush=True)

    def summarize_arm(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        keys = ("top1_pct", "top5_pct", "mean_target_logp", "binary_pair_acc_pct", "answer_switch_rate_pct", "learned_alpha", "learned_scale", "delta_w_fro")
        out = {k: student_t_ci95([r[k] for r in runs]) for k in keys}
        out["delta_sym_mean"] = student_t_ci95([float(np.mean(r["delta_sym"])) for r in runs])
        return out

    val_sum = {nm: summarize_arm(res[nm]) for nm in ALL_KEYS}

    def pair_effect_stat(per_seed_vals: List[List[float]], idx: int) -> Dict[str, Any]:
        p_by_s, upids, pfams = [], [], []
        for sv in per_seed_vals:
            pv, upids, pfams = _pair_avg(sv, va_pair_ids, va_fams)
            p_by_s.append(pv)
        seed_means = [float(np.mean(pv)) for pv in p_by_s]
        pair_bar = np.mean(np.asarray(p_by_s, dtype=np.float64), axis=0).tolist()
        pf = {fm: round(float(np.mean([v for v, f in zip(pair_bar, pfams) if f == fm])), 6) for fm in C53_FAMILIES}
        pl = pair_level_summary(
            [v for v in pair_bar for _ in (0, 1)],
            [p for p in upids for _ in (0, 1)],
            fams=[f for f in pfams for _ in (0, 1)],
            alternative="greater",
            effect_index=idx,
        )
        return {
            "seed_means": [round(v, 6) for v in seed_means],
            "positive_seeds": int(sum(1 for v in seed_means if v > 0.0)),
            "seed_t_ci95": student_t_ci95(seed_means),
            "item_bootstrap_ci95": _stratified_boot_c53(pair_bar, pfams, effect_index=idx, seed_root=20261230),
            "pair_level": pl,
            "two_sided_sign_flip": sign_flip_pvalue(pair_bar, idx),
            "raw_sign_flip_p": float(pl["p_value"]),
            "per_family_means": pf,
        }

    effects = {
        "H1_K4anc_minus_K1anc4_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res["K4_anchors"], res["K1_anchor_repeat4"])
        ],
        "H2_K4chk_minus_K1chk4_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res["K4_chunks"], res["K1_chunk_repeat4"])
        ],
        "H3_K4anc_minus_K4chk_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res["K4_anchors"], res["K4_chunks"])
        ],
        "H4_K4anc_minus_nosnd_logp": [
            [a - b for a, b in zip(ra["gold_target_logp"], rb["gold_target_logp"])]
            for ra, rb in zip(res["K4_anchors"], res["nosnd_S24"])
        ],
        "EXP_K4anc_minus_shuf_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res["K4_anchors"], res["K4_anchors_shuf"])
        ],
        "EXP_K4anc_minus_K1single_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res["K4_anchors"], res["K1_anchor_single"])
        ],
        "EXP_2x2_anchor_chunk_interaction_dsym": [
            [(a4 - a1) - (c4 - c1) for a4, a1, c4, c1 in zip(ra4["delta_sym"], ra1["delta_sym"], rc4["delta_sym"], rc1["delta_sym"])]
            for ra4, ra1, rc4, rc1 in zip(res["K4_anchors"], res["K1_anchor_repeat4"], res["K4_chunks"], res["K1_chunk_repeat4"])
        ],
    }
    for ak in ALL_KEYS:
        effects[f"EXP_{ak}_dsym"] = [[v for v in r["delta_sym"]] for r in res[ak]]

    aggs = {k: pair_effect_stat(v, i + 1) for i, (k, v) in enumerate(effects.items())}
    conf_keys = [
        ("H1", "H1_K4anc_minus_K1anc4_dsym", THRESHOLDS["H1"], "d_sym(K4_anchors - K1_anchor_repeat4) > +0.15 nats (matched 4 tokens, bytes, 4 pos, 11,778p)"),
        ("H2", "H2_K4chk_minus_K1chk4_dsym", THRESHOLDS["H2"], "d_sym(K4_chunks - K1_chunk_repeat4) > +0.10 nats (capable-sender C53 counterpart)"),
        ("H3", "H3_K4anc_minus_K4chk_dsym", THRESHOLDS["H3"], "d_sym(K4_anchors - K4_chunks) > +0.10 nats (quarter-end causal anchors vs 20-token chunk blur)"),
        ("H4", "H4_K4anc_minus_nosnd_logp", THRESHOLDS["H4"], "logP(K4_anchors - nosnd_S24) > +1.00 nats (causal sender necessity)"),
    ]
    holm_ps = holm_adjust([aggs[ek]["raw_sign_flip_p"] for _, ek, _, _ in conf_keys])
    hyps: Dict[str, Any] = {}
    for (hid, ek, thr, desc), hp in zip(conf_keys, holm_ps):
        ag = aggs[ek]
        ag["holm_adjusted_p"] = round(float(hp), 6)
        dec = evaluate_decision_rule(
            seed_means=ag["seed_means"],
            seed_ci=ag["seed_t_ci95"],
            boot_ci=ag["pair_level"]["pair_bootstrap_ci95"],
            threshold=thr,
            holm_p=hp,
        )
        hyps[hid] = {"description": desc, "aggregate_key": ek, "holm_p": round(float(hp), 6), **dec}

    fam_t_df3 = {
        k: _family_t_ci95_df3(aggs[k]["per_family_means"])
        for k in (
            "H1_K4anc_minus_K1anc4_dsym",
            "H2_K4chk_minus_K1chk4_dsym",
            "H3_K4anc_minus_K4chk_dsym",
            "EXP_K4anc_minus_shuf_dsym",
            "EXP_K4anc_minus_K1single_dsym",
            "EXP_2x2_anchor_chunk_interaction_dsym",
            "EXP_K4_anchors_dsym",
            "EXP_K4_chunks_dsym",
        )
    }

    report: Dict[str, Any] = {
        "schema": "causal-relay-31-qwen-v04-anchor-vs-chunk-report/v1",
        "study_id": "CAUSAL-RELAY-31",
        "claim_id": "C54",
        "status": "development_only_pre_freeze_pilot",
        "not_for_confirmatory_evaluation": True,
        "pytorch_reference_parity_verified": False,
        "external_independent_reproductions": 0,
        "direction": f"Qwen2.5-0.5B L{SRC_LAYER} -> SmolLM2-135M L{DST_LAYER} (2x2 Anchor-vs-Chunk x K4-vs-4xK1 on DRAFT-K4-BUDGET v0.4)",
        "run_signature": sig,
        "resumed_from_signature": args.resume_sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "measured (internal development pilot, pre-freeze)",
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "arch": platform.machine(),
        },
        "design": {
            "pool_path": "bench/dev/causal_relay_draft_k4_budget_pool_v0.4.json",
            "pool_file_sha256": EXPECTED_POOL_FILE_SHA,
            "pool_canonical_sha256": EXPECTED_POOL_CANON_SHA,
            "n_train_items": len(tr_items),
            "n_val_items": len(va_items),
            "n_val_pairs": len(va_items) // 2,
            "families": list(C53_FAMILIES),
            "src_layer": SRC_LAYER,
            "dst_layer": DST_LAYER,
            "dst_norm": round(dst_norm, 4),
            "neutral_r2_Q18_to_S24_ridge": c16_meta["layers"]["Q18_to_S24"]["ridge_val_r2_centered"],
            "w_train_scaling": {"raw_med_xw_norm": round(raw_med, 4), "scaled_med_xw_norm": round(sc_med, 4)},
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "kl_beta": KL_BETA,
            "wd": LORA_WD,
            "lr_start": LORA_LR_START,
            "lr_end": LORA_LR_END,
            "thresholds_nats": THRESHOLDS,
            "grad_checks": grad_checks,
        },
        "b0_plain_text_val": c31_meta["b0_plain_text_val"],
        "val_summary_5seed": val_sum,
        "aggregates": aggs,
        "hypotheses": hyps,
        "exploratory": {
            "family_level_t_df3": fam_t_df3,
        },
    }

    fig_path = ASSETS_DIR / "causal_relay_31_qwen_v04_anchor_vs_chunk.png"
    fig_sha = render_chart_31(report, fig_path)
    report["figure_path"] = "assets/causal_relay_31_qwen_v04_anchor_vs_chunk.png"
    report["figure_sha256"] = fig_sha

    rep_path = BENCH_DIR / "causal_relay_31_report.json"
    write_strict_json(rep_path, report)
    print(f"[CR31] Report written -> {rep_path} ({file_sha256(rep_path)[:16]}...)", flush=True)
    for hid in ("H1", "H2", "H3", "H4"):
        h = hyps[hid]
        print(f"  {hid}: mean={aggs[h['aggregate_key']]['seed_t_ci95']['mean']:+.4f} holm_p={h['holm_p']:.5f} supported={h['supported']} failed={h['failed_criteria']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
