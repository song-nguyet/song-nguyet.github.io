#!/usr/bin/env python3
"""CAUSAL-RELAY-19 (C42): Causal depth-restoration test — does restoring Qwen2.5's middle layers
(`L12..L19`) cure C41's 100% skip-layer L20 recency/copy-head bias?

Directly tests the mechanism discovered in CAUSAL-RELAY-18 (C41):
  - At Qwen2.5 L20 (8 skipped layers, 4 layers left), `Q12_same_Q20` spiked to 100.0% ALT>TGT /
    50.0% ALT T1 / +3.96 d_logP on `context_anchor` (vs Qwen2.5 plain text: 0.0% ALT T1 / +0.085!),
    with `role_active +11.84`, `upd +5.14`, `neg +0.005`, `ctx_anc -3.96`, `OOT role_passive -0.37`.
  - Here, the sender is FIXED at `Qwen2.5 L12` (`K=4 tail4 = 7,168 B` FP16, `I_896`, 14,338p),
    and ONLY the receiver insertion depth varies with a 4-layer stride:
      * `same_L12`: 0 skipped layers, 12 receiver layers (L12..L23, exact layer-space match!)
      * `same_L16`: 4 skipped layers,  8 receiver layers (L16..L23)
      * `same_L20`: 8 skipped layers,  4 receiver layers (L20..L23, fresh-seed C41 replication)
      * `nosnd_L12`: zero-sender control at L12
  - ZERO new HF downloads, ZERO new extraction scripts (reuses cached `qwen_blind_prefix.npz`,
    `oot_blind_qwen_smol.npz`, `qwen_recv_bounds.npz`, `cr18_2hop_and_maps.npz`).

Pre-registered confirmatory hypotheses (FIXED `ep=8`, 5 fresh seeds `22101..22105`, Holm-adjusted
sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 positive seeds):
  - H1 (Restore L12..L19 cures `context_anchor`, n=16): `d_sym_anc(same_L12) - d_sym_anc(same_L20) > 1.50 nats`
  - H2 (Restore L12..L19 unlocks `neg_polarity`, n=16): `d_sym_neg(same_L12) - d_sym_neg(same_L20) > 0.50 nats`
  - H3 (Overall v2 calibration improves, n=64):         `logP_v2(same_L12) - logP_v2(same_L20) > 0.30 nats`
  - H4 (Causal necessity at L12 vs nosnd_L12, n=64):    `logP_v2(same_L12) - logP_v2(nosnd_L12) > 1.00 nats`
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
from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # noqa: E402
from run_causal_relay02 import (  # noqa: E402
    EXPECTED_SPLIT_SHA,
    FAMILIES,
    QWEN_DIR,
    TMP_ROOT,
    eval_logits_stats,
    stratified_bootstrap_ci95_fams,
)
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
from run_causal_relay08_reverse_w2s import (  # noqa: E402
    QWEN_RECV_NPZ,
    QwenReceiverEngine,
    _unpack_bounds,
    load_qwen_emb_f32_mmap,
)
from run_causal_relay11_blind_prefix import (  # noqa: E402
    PREFIX_CACHE_NPZ,
    PrefixLoRAStitcher,
    derange_indices,
    load_prefix_seqs,
    splice_after_sink,
)
from run_causal_relay12_k4_dualbasis import select_k4_slots  # noqa: E402
from run_causal_relay14_sq_double_dissoc import (  # noqa: E402
    forward_qwen_prefix_batch_lps,
    partial_fwd_bwd_qwen_prefix_batch_kl,
)

CR18_NPZ = TMP_ROOT / "causal_relay_18_cache" / "cr18_2hop_and_maps.npz"
CR18_META = TMP_ROOT / "causal_relay_18_cache" / "meta.json"
CR17_OOT_NPZ = TMP_ROOT / "causal_relay_17_cache" / "oot_blind_qwen_smol.npz"
CKPT_DIR = TMP_ROOT / "causal_relay_19_ckpt"

SEEDS = [22101, 22102, 22103, 22104, 22105]
THRESHOLDS = {"H1": 1.50, "H2": 0.50, "H3": 0.30, "H4": 1.00}
DEPTHS = (12, 16, 20)

# (arm_name, dst_layer, zero_sender)
ARM_SPECS: List[Tuple[str, int, bool]] = [
    ("same_L12", 12, False),
    ("same_L16", 16, False),
    ("same_L20", 20, False),
    ("nosnd_L12", 12, True),
]


def prep_q12_features(
    seqs: Sequence[np.ndarray],
    mu_q12: np.ndarray,
    c_q12: float,
    shuffle_seed: Optional[int] = None,
    zero_s: bool = False,
) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for i, s in enumerate(seqs):
        qk4 = select_k4_slots(s, "tail4").astype(np.float32)
        if shuffle_seed is not None:
            qk4 = qk4[derange_indices(qk4.shape[0], shuffle_seed + i)]
        if zero_s:
            out.append(np.zeros_like(qk4, dtype=np.float32))
        else:
            out.append(((qk4 - mu_q12[None, :]) / np.float32(c_q12)).astype(np.float32))
    return out


def verify_arm_grads_at_layer(
    q_eng: QwenReceiverEngine,
    dst_layer: int,
    label: str,
    net: PrefixLoRAStitcher,
    x_k4: np.ndarray,
    h_rx: np.ndarray,
    tid: int,
    p0: np.ndarray,
) -> Dict[str, float]:
    p_s, cache = net.forward_slots(x_k4)
    h_sp = splice_after_sink(h_rx, p_s)
    _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [h_sp], [int(p_s.shape[0])], dst_layer, [tid], [p0], KL_BETA)
    grads = net.backward_slots(dh_ps[0], cache)

    out: Dict[str, float] = {}
    u_dh = (dh_ps[0] / (np.linalg.norm(dh_ps[0]) + 1e-12)).astype(np.float32)
    eps_dh = np.float32(2e-2)
    lp_p, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, p_s + eps_dh * u_dh)], [int(p_s.shape[0])], dst_layer, [tid], [p0], KL_BETA)
    lp_m, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, p_s - eps_dh * u_dh)], [int(p_s.shape[0])], dst_layer, [tid], [p0], KL_BETA)
    fd_dh = (lp_p[0] - lp_m[0]) / (2.0 * float(eps_dh))
    an_dh = float(np.sum(dh_ps[0] * u_dh))
    rel_dh = abs(fd_dh - an_dh) / max(1e-4, abs(fd_dh) + abs(an_dh))
    out[f"{label}_dh_prefix_rel"] = round(rel_dh, 6)
    assert rel_dh < 0.01, f"{label}_dh_prefix failed: ana={an_dh:.6f} fd={fd_dh:.6f} rel={rel_dh:.6f}"

    for pname, eps_p in (("A", 5e-2), ("B", 5e-2), ("g", 2e-2), ("log_s", 2e-2)):
        arr = getattr(net, pname)
        u = (grads[pname] / (np.linalg.norm(grads[pname]) + 1e-12)).astype(np.float32)
        orig = arr.copy()
        arr[:] = orig + np.float32(eps_p) * u
        pp, _ = net.forward_slots(x_k4)
        lp_p, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, pp)], [int(pp.shape[0])], dst_layer, [tid], [p0], KL_BETA)
        arr[:] = orig - np.float32(eps_p) * u
        pm_, _ = net.forward_slots(x_k4)
        lp_m, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, pm_)], [int(pm_.shape[0])], dst_layer, [tid], [p0], KL_BETA)
        arr[:] = orig
        fd = (lp_p[0] - lp_m[0]) / (2.0 * eps_p)
        an = float(np.sum(grads[pname] * u))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        out[f"{label}_{pname}_rel"] = round(rel, 6)
        assert rel < 0.01, f"{label}_{pname} failed: ana={an:.6f} fd={fd:.6f} rel={rel:.6f}"
    return out


def eval_at_layer(
    q_eng: QwenReceiverEngine,
    dst_layer: int,
    p_slots: Sequence[np.ndarray],
    items: Sequence[dict],
    pm: Mapping[str, str],
    bnds: Sequence[Dict[int, np.ndarray]],
    net: Optional[PrefixLoRAStitcher] = None,
    track_copy_anc: bool = False,
) -> Dict[str, Any]:
    id_to_it = {it["id"]: it for it in items}
    id_to_idx = {it["id"]: i for i, it in enumerate(items)}
    h_gold = [splice_after_sink(bnds[i][dst_layer], p_slots[i]) for i in range(len(items))]
    h_donor = [splice_after_sink(bnds[i][dst_layer], p_slots[id_to_idx[pm[items[i]["id"]]]]) for i in range(len(items))]
    lp_g_list = forward_qwen_prefix_batch_lps(q_eng, h_gold, dst_layer)
    lp_d_list = forward_qwen_prefix_batch_lps(q_eng, h_donor, dst_layer)
    lp_g = {items[i]["id"]: lp_g_list[i] for i in range(len(items))}
    lp_d = {items[i]["id"]: lp_d_list[i] for i in range(len(items))}
    ds, glp = [], []
    pair_ok = sw = 0
    anc_alt_gt = anc_alt_t1 = anc_alt_t5 = anc_tgt_t5 = anc_n = 0
    anc_diffs: List[float] = []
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
            anc_alt_gt += int(lp_i[ai] > lp_i[yi])
            anc_alt_t1 += int(int(np.sum(lp_i > lp_i[ai])) + 1 == 1)
            anc_alt_t5 += int(int(np.sum(lp_i > lp_i[ai])) + 1 <= 5)
            anc_tgt_t5 += int(int(np.sum(lp_i > lp_i[yi])) + 1 <= 5)
            anc_diffs.append(float(lp_i[ai] - lp_i[yi]))
    st = eval_logits_stats([lp_g[it["id"]] for it in items], [it["target_id"] for it in items])
    out: Dict[str, Any] = {
        **st,
        "binary_pair_acc_pct": round(pair_ok * 100.0 / len(items), 4),
        "answer_switch_rate_pct": round(sw * 100.0 / len(items), 4),
        "delta_sym": ds,
        "gold_target_logp": glp,
        "learned_alpha": round(float(1.0 / (1.0 + math.exp(-float(np.clip(net.g[0], -GATE_CLAMP, GATE_CLAMP))))), 4) if net is not None else 1.0,
        "learned_scale": round(float(math.exp(float(np.clip(net.log_s[0], -LOG_S_CLAMP, LOG_S_CLAMP)))), 4) if net is not None else 1.0,
    }
    if track_copy_anc and anc_n > 0:
        out["ctx_anc_copy"] = {
            "n": anc_n,
            "alt_gt_tgt_pct": round(100.0 * anc_alt_gt / anc_n, 2),
            "alt_top1_pct": round(100.0 * anc_alt_t1 / anc_n, 2),
            "alt_top5_pct": round(100.0 * anc_alt_t5 / anc_n, 2),
            "tgt_top5_pct": round(100.0 * anc_tgt_t5 / anc_n, 2),
            "alt_minus_tgt_logp": round(float(np.mean(anc_diffs)), 4),
        }
    return out


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "depths": list(DEPTHS),
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "thresholds": THRESHOLDS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def render_chart_19(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-19 -- DEPTH-RESTORATION TEST: DOES RESTORING L12..L19 CURE L20 COPY-HEAD BIAS?", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "Fixed sender: Qwen2.5 L12 K=4 tail4 (I_896, 14,338p) -> Qwen2.5 L{12,16,20} | 5 seeds 22101..22105 | ep=8 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 ctx_anc L12 - L20 > 1.50", "H1_ctx_anc_L12_minus_L20_dsym", 1.50, rep["hypotheses"]["H1"]["supported"]),
        ("H2 neg_pol L12 - L20 > 0.50", "H2_neg_pol_L12_minus_L20_dsym", 0.50, rep["hypotheses"]["H2"]["supported"]),
        ("H3 v2 logP L12 - L20 > 0.30", "H3_v2_L12_minus_L20_logp", 0.30, rep["hypotheses"]["H3"]["supported"]),
        ("H4 v2 logP L12 - nosnd > 1.00", "H4_v2_L12_minus_nosnd_logp", 1.00, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.4, 0.0, 1.8]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.35, max(all_v) + 0.65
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
    d.text((42, 412), "H1/H2 test n=16 items each; H3/H4 test n=64. Yellow = threshold.", fill=(154, 174, 216), font=fms)

    # Panel 2: Copy-head phase transition curve
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Copy-Head Phase Transition on `context_anchor` (HA00..HA07)", fill=(248, 113, 113), font=fb(14))
    ca = rep["ctx_anc_copy_head_audit"]
    xs_lbl = ["L20\n(skip 8)", "L16\n(skip 4)", "L12\n(skip 0)", "Plain\nQwen"]
    c_list = [ca["same_L20_5seed"], ca["same_L16_5seed"], ca["same_L12_5seed"], ca["qwen25_plain_text_151936w"]]
    cx0, cx1, cy0, cy1 = 842, 1488, 150, 384
    d.rectangle([cx0, cy0, cx1, cy1], outline=(48, 66, 108), width=1)
    for pct in (0, 25, 50, 75, 100):
        yy = cy1 - pct / 100.0 * (cy1 - cy0)
        d.line([cx0, yy, cx1, yy], fill=(28, 40, 68), width=1)
        d.text((cx0 - 38, yy - 6), f"{pct}%", fill=(154, 174, 216), font=fms)
    xpos = [cx0 + i * (cx1 - cx0) / 3.0 for i in range(4)]
    for i, xl in enumerate(xs_lbl):
        for li, ln in enumerate(xl.split("\n")):
            d.text((xpos[i] - 24, cy1 + 8 + li * 14), ln, fill=(224, 232, 248), font=fms)
    curves = [
        ("ALT>TGT", "alt_gt_tgt_pct", (248, 113, 113)),
        ("ALT T5", "alt_top5_pct", (251, 191, 36)),
        ("ALT T1", "alt_top1_pct", (167, 139, 250)),
        ("TGT T5", "tgt_top5_pct", (52, 211, 153)),
    ]
    for ci_i, (lbl, key, col) in enumerate(curves):
        lx = 804 + ci_i * 175
        d.rectangle([lx, 116, lx + 14, 130], fill=col)
        d.text((lx + 20, 116), lbl, fill=(224, 232, 248), font=fm)
        pts = [(xpos[i], cy1 - c_list[i][key] / 100.0 * (cy1 - cy0)) for i in range(4)]
        d.line(pts, fill=col, width=3)
        for i, (px, py) in enumerate(pts):
            d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col)
            dy = -16 if key != "tgt_top5_pct" else 8
            d.text((px - 14, max(cy0 + 2, min(cy1 - 14, py + dy))), f"{c_list[i][key]:.0f}", fill=col, font=fms)
    d.text((798, 428), "d_logP(ALT-TGT): " + " -> ".join(f"{c['alt_minus_tgt_logp']:+.2f}" for c in c_list), fill=(224, 232, 248), font=fms)

    # Panel 3: Per-family delta_sym depth ladder
    d.rounded_rectangle([24, 476, 756, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Per-Family delta_sym (nats): L20 -> L16 -> L12", fill=(96, 165, 250), font=fb(14))
    p_l20 = aggs["EXP_v2_same_L20_dsym"]["per_family_means"]
    p_l16 = aggs["EXP_v2_same_L16_dsym"]["per_family_means"]
    p_l12 = aggs["EXP_v2_same_L12_dsym"]["per_family_means"]
    o_l20 = aggs["EXP_OOT_same_L20_dsym"]["per_family_means"]["role_binding"]
    o_l16 = aggs["EXP_OOT_same_L16_dsym"]["per_family_means"]["role_binding"]
    o_l12 = aggs["EXP_OOT_same_L12_dsym"]["per_family_means"]["role_binding"]
    series = [
        ("L20 (skip 8)", [p_l20["neg_polarity"], p_l20["role_binding"], p_l20["update_overwrite"], p_l20["context_anchor"], o_l20], (248, 113, 113)),
        ("L16 (skip 4)", [p_l16["neg_polarity"], p_l16["role_binding"], p_l16["update_overwrite"], p_l16["context_anchor"], o_l16], (251, 191, 36)),
        ("L12 (skip 0)", [p_l12["neg_polarity"], p_l12["role_binding"], p_l12["update_overwrite"], p_l12["context_anchor"], o_l12], (52, 211, 153)),
    ]
    for si, (slbl, _, scol) in enumerate(series):
        lx = 62 + si * 210
        d.rectangle([lx, 522, lx + 14, 536], fill=scol)
        d.text((lx + 20, 522), slbl, fill=(224, 232, 248), font=fm)
    all_fv = [v for _, vs, _ in series for v in vs]
    vmin, vmax = min(-4.5, min(all_fv) - 0.8), max(12.5, max(all_fv) + 1.2)
    by0, by1 = 556, 836
    my = lambda v: by1 - (v - vmin) / (vmax - vmin) * (by1 - by0)  # noqa: E731
    d.rectangle([68, by0, 738, by1], outline=(48, 66, 108), width=1)
    d.line([68, my(0), 738, my(0)], fill=(120, 145, 190), width=1)
    d.text((34, my(0) - 6), "0", fill=(154, 174, 216), font=fms)
    flbls = ["neg_pol", "role_act", "upd_ovw", "ctx_anc", "role_PASS"]
    gw = (738 - 68) / 5.0
    bw = 30
    for fi, fl in enumerate(flbls):
        cx = 68 + fi * gw + gw * 0.5
        d.text((cx - 28, by1 + 10), fl, fill=(224, 232, 248), font=fms)
        for si, (_, vs, scol) in enumerate(series):
            val = vs[fi]
            x0 = cx + (si - 1.5) * (bw + 3)
            y0, y1 = min(my(0), my(val)), max(my(0), my(val))
            d.rectangle([x0, y0, x0 + bw, y1], fill=scol)
            ty = y0 - 14 if val >= 0 else y1 + 2
            d.text((x0 - 2, max(by0 + 2, min(by1 - 14, ty))), f"{val:+.1f}", fill=scol, font=fms)

    # Panel 4: Summary table + raw zero-shot diagnostic
    d.rounded_rectangle([780, 476, 1536, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. v2 & OOT Summary (5-Seed Mean) + Zero-Shot Raw", fill=(251, 191, 36), font=fb(14))
    d.text((798, 522), "Split / Arm          T1%    T5%   Bin%   logP   d_sym   sw%", fill=(154, 174, 216), font=fm)
    d.line([798, 542, 1516, 542], fill=(48, 66, 108), width=1)
    v2s, oots, zs = rep["v2_summary_5seed"], rep["oot_summary_5seed"], rep["zeroshot_raw_q12_v2"]
    trows = [
        ("v2  same_L12", v2s["same_L12"], (52, 211, 153)),
        ("v2  same_L16", v2s["same_L16"], (251, 191, 36)),
        ("v2  same_L20", v2s["same_L20"], (248, 113, 113)),
        ("v2  nosnd_L12", v2s["nosnd_L12"], (148, 163, 184)),
        ("OOT same_L12", oots["same_L12"], (52, 211, 153)),
        ("OOT same_L16", oots["same_L16"], (251, 191, 36)),
        ("OOT same_L20", oots["same_L20"], (248, 113, 113)),
    ]
    for ri, (lbl, m, col) in enumerate(trows):
        y = 554 + ri * 29
        line = (
            f"{lbl:<19s} {m['top1_pct']['mean']:5.1f}  {m['top5_pct']['mean']:5.1f}  "
            f"{m['binary_pair_acc_pct']['mean']:5.1f}  {m['mean_target_logp']['mean']:+5.2f}  "
            f"{m['delta_sym_mean']['mean']:+6.3f}  {m['answer_switch_rate_pct']['mean']:5.1f}"
        )
        d.text((798, y), line, fill=col, font=fms)
    d.line([798, 766, 1516, 766], fill=(48, 66, 108), width=1)
    d.text((798, 776), "Zero-shot RAW un-centered Q12 -> L{12,16,20} (0 train params):", fill=(96, 165, 250), font=fms)
    for zi, L in enumerate(DEPTHS):
        zm = zs[f"raw_L{L}"]
        d.text(
            (798, 798 + zi * 20),
            f"  raw_L{L}: T1/T5={zm['top1_pct']:4.1f}/{zm['top5_pct']:4.1f}% bin={zm['binary_pair_acc_pct']:5.1f}% logP={zm['mean_target_logp']:+5.2f} d={float(np.mean(zm['delta_sym'])):+6.3f}",
            fill=(200, 215, 240),
            font=fms,
        )
    d.text((798, 864), "All depths pin Qwen2.5 pos0 sink (~1,738). Full 151,936w lm_head.", fill=(154, 174, 216), font=fms)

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
    print(f"[CR19] Starting CAUSAL-RELAY-19 (sig={sig}, check_grads={args.check_grads})", flush=True)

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
    cr18_meta = json.loads(CR18_META.read_text(encoding="utf-8"))
    mu_q12 = cr18["mu_Q_L12"].astype(np.float32)
    c_q12 = float(cr18["c_Q_L12"][0])

    pz = np.load(PREFIX_CACHE_NPZ)
    oz = np.load(CR17_OOT_NPZ)
    qz = np.load(QWEN_RECV_NPZ)

    tr_q12 = load_prefix_seqs(pz, "tr", 12)
    ho_q12 = load_prefix_seqs(pz, "ho", 12)
    oot_q12 = [oz["oot_L12"][i, : int(oz["oot_lens"][i])].astype(np.float32) for i in range(int(oz["oot_lens"].shape[0]))]

    tr_bnds = _unpack_bounds(qz, "tr", DEPTHS)
    ho_bnds = _unpack_bounds(qz, "ho", DEPTHS)
    oot_bnds = _unpack_bounds(qz, "oot", DEPTHS)
    dst_norms = {
        L: float(np.median([np.linalg.norm(b[L][t]) for b in tr_bnds for t in range(1, b[L].shape[0])]))
        for L in DEPTHS
    }
    print(f"[CR19] dst_norms={ {L: round(v, 2) for L, v in dst_norms.items()} }", flush=True)

    q_emb_mm = load_qwen_emb_f32_mmap(create_if_missing=True)
    q_eng = QwenReceiverEngine(tail_start=min(DEPTHS), emb_f32=q_emb_mm)

    X_tr = prep_q12_features(tr_q12, mu_q12, c_q12)
    X_ho = prep_q12_features(ho_q12, mu_q12, c_q12)
    X_oot = prep_q12_features(oot_q12, mu_q12, c_q12)
    X_tr_z = prep_q12_features(tr_q12, mu_q12, c_q12, zero_s=True)
    X_ho_z = prep_q12_features(ho_q12, mu_q12, c_q12, zero_s=True)
    X_oot_z = prep_q12_features(oot_q12, mu_q12, c_q12, zero_s=True)

    p0_tr_by_L: Dict[int, List[np.ndarray]] = {}
    for L in DEPTHS:
        p0_list = []
        for i in range(len(v2["train_tasks"])):
            h_z = splice_after_sink(tr_bnds[i][L], np.zeros((4, 896), dtype=np.float32))
            p0_list.append(np.exp(forward_qwen_prefix_batch_lps(q_eng, [h_z], L)[0]).astype(np.float32))
        p0_tr_by_L[L] = p0_list

    # 20/20 steepest-direction grad checks across all 3 depths + nosnd_L12
    grad_checks: Dict[str, float] = {}
    I_896 = np.eye(896, dtype=np.float32)
    for nm, dst_L, _zs in ARM_SPECS:
        net_chk = PrefixLoRAStitcher(I_896, dst_norms[dst_L], seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        gc = verify_arm_grads_at_layer(q_eng, dst_L, nm, net_chk, X_tr[0], tr_bnds[0][dst_L], v2["train_tasks"][0]["target_id"], p0_tr_by_L[dst_L][0])
        grad_checks.update(gc)
        print(f"  [grad OK] {nm} (L{dst_L}..L23, {net_chk.n_params()}p): {gc}", flush=True)

    if args.check_grads:
        print("[CR19] --check-grads PASSED (20/20 checks < 0.01).", flush=True)
        return 0

    pm_ho = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    pm_oot = {a: b for a, b in oot["pairs"]} | {b: a for a, b in oot["pairs"]}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]
    oot_fams = [t["family"] for t in oot["tasks"]]

    # Exploratory zero-shot RAW un-centered Q12 -> L{12,16,20} (0 training params!)
    raw_ho_slots = [select_k4_slots(s, "tail4").astype(np.float32) for s in ho_q12]
    zs_raw: Dict[str, Any] = {}
    for L in DEPTHS:
        # Preserve raw vector directions; scale median row norm to dst_norms[L] ONLY if L != 12 (for L12 raw exact!)
        if L == 12:
            ps = raw_ho_slots
        else:
            sc = np.float32(dst_norms[L] / dst_norms[12])
            ps = [p * sc for p in raw_ho_slots]
        ev_z = eval_at_layer(q_eng, L, ps, v2["heldout_tasks"], pm_ho, ho_bnds, net=None, track_copy_anc=True)
        zs_raw[f"raw_L{L}"] = ev_z
        print(
            f"  [ZS raw_L{L}] v2 T1/T5={ev_z['top1_pct']:4.1f}/{ev_z['top5_pct']:4.1f}% bin={ev_z['binary_pair_acc_pct']:5.1f}% "
            f"logP={ev_z['mean_target_logp']:+.2f} d={float(np.mean(ev_z['delta_sym'])):+.3f} copy={ev_z['ctx_anc_copy']}",
            flush=True,
        )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    v2_res: Dict[str, List[Dict[str, Any]]] = {nm: [] for nm, _, _ in ARM_SPECS}
    oot_res: Dict[str, List[Dict[str, Any]]] = {nm: [] for nm, _, _ in ARM_SPECS}
    n_tr = len(v2["train_tasks"])
    tr_tids = [t["target_id"] for t in v2["train_tasks"]]

    for a_idx, (nm, dst_L, zs) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        Xtr_a, Xho_a, Xoot_a = (X_tr_z, X_ho_z, X_oot_z) if zs else (X_tr, X_ho, X_oot)
        p0_list = p0_tr_by_L[dst_L]
        print(f"  [ARM {nm}] dst_L={dst_L} zero_s={zs} ep={FIXED_EPOCHS}", flush=True)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") == sig:
                    v2_res[nm].append(ck["v2"])
                    oot_res[nm].append(ck["oot"])
                    print(f"    s={sd}: [CACHED] v2 d={np.mean(ck['v2']['delta_sym']):+.3f} OOT d={np.mean(ck['oot']['delta_sym']):+.3f}", flush=True)
                    continue
            net = PrefixLoRAStitcher(I_896, dst_norms[dst_L], seed=derive_stream_seed(sd, 9100 + a_idx * 10))
            if not zs:
                rng_tr = derive_stream_rng(sd, 9200 + a_idx * 10)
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
                            p_s, c_s = net.forward_slots(Xtr_a[int(idx)])
                            caches.append(c_s)
                            h_list.append(splice_after_sink(tr_bnds[int(idx)][dst_L], p_s))
                            k_lens.append(int(p_s.shape[0]))
                            btids.append(tr_tids[int(idx)])
                            bp0.append(p0_list[int(idx)])
                        _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, h_list, k_lens, dst_L, btids, bp0, KL_BETA)
                        acc_g = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                        for c_s, d_p in zip(caches, dh_ps):
                            gi = net.backward_slots(d_p, c_s)
                            for k in net.names:
                                acc_g[k] += gi[k]
                        inv_b = np.float32(1.0 / len(idxs))
                        for k in net.names:
                            acc_g[k] *= inv_b
                        net.step_adamw(acc_g, lr, LORA_WD)

            p_ho = [net.forward_slots(x)[0] for x in Xho_a]
            p_oot = [net.forward_slots(x)[0] for x in Xoot_a]
            ev_v2 = eval_at_layer(q_eng, dst_L, p_ho, v2["heldout_tasks"], pm_ho, ho_bnds, net=net, track_copy_anc=not zs)
            ev_oot = eval_at_layer(q_eng, dst_L, p_oot, oot["tasks"], pm_oot, oot_bnds, net=net)

            ck_obj = {"run_signature": sig, "arm": nm, "seed": sd, "n_params": net.n_params(), "v2": ev_v2, "oot": ev_oot}
            tmp_p = ck_path.with_suffix(".tmp")
            tmp_p.write_text(json.dumps(ck_obj), encoding="utf-8")
            tmp_p.replace(ck_path)
            v2_res[nm].append(ev_v2)
            oot_res[nm].append(ev_oot)
            cp_s = f" ALT>TGT={ev_v2['ctx_anc_copy']['alt_gt_tgt_pct']:.0f}%" if "ctx_anc_copy" in ev_v2 else ""
            print(
                f"    s={sd}: v2 T1/T5={ev_v2['top1_pct']:4.1f}/{ev_v2['top5_pct']:4.1f}% bin={ev_v2['binary_pair_acc_pct']:5.1f}% "
                f"logP={ev_v2['mean_target_logp']:+.2f} d={float(np.mean(ev_v2['delta_sym'])):+.3f}{cp_s} | "
                f"OOT bin={ev_oot['binary_pair_acc_pct']:5.1f}% d={float(np.mean(ev_oot['delta_sym'])):+.3f}",
                flush=True,
            )
        print(f"    [{nm}] done in {time.perf_counter()-t_arm:.1f}s", flush=True)

    def summarize(res_map: Mapping[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for nm, rs in res_map.items():
            out[nm] = {
                "n_params": 14338,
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

    vm_ds = {k: np.asarray([r["delta_sym"] for r in v2_res[k]], dtype=np.float64) for k in v2_res}
    vm_lp = {k: np.asarray([r["gold_target_logp"] for r in v2_res[k]], dtype=np.float64) for k in v2_res}
    om_ds = {k: np.asarray([r["delta_sym"] for r in oot_res[k]], dtype=np.float64) for k in oot_res}

    anc_idx = [i for i, f in enumerate(ho_fams) if f == "context_anchor"]
    neg_idx = [i for i, f in enumerate(ho_fams) if f == "neg_polarity"]
    anc_fams = ["context_anchor"] * len(anc_idx)
    neg_fams = ["neg_polarity"] * len(neg_idx)

    aggs: Dict[str, Any] = {
        "H1_ctx_anc_L12_minus_L20_dsym": mat_agg((vm_ds["same_L12"] - vm_ds["same_L20"])[:, anc_idx], anc_fams, ["context_anchor"], 0),
        "H2_neg_pol_L12_minus_L20_dsym": mat_agg((vm_ds["same_L12"] - vm_ds["same_L20"])[:, neg_idx], neg_fams, ["neg_polarity"], 1),
        "H3_v2_L12_minus_L20_logp": mat_agg(vm_lp["same_L12"] - vm_lp["same_L20"], ho_fams, FAMILIES, 2),
        "H4_v2_L12_minus_nosnd_logp": mat_agg(vm_lp["same_L12"] - vm_lp["nosnd_L12"], ho_fams, FAMILIES, 3),
        "EXP_v2_same_L12_dsym": mat_agg(vm_ds["same_L12"], ho_fams, FAMILIES, 10),
        "EXP_v2_same_L16_dsym": mat_agg(vm_ds["same_L16"], ho_fams, FAMILIES, 11),
        "EXP_v2_same_L20_dsym": mat_agg(vm_ds["same_L20"], ho_fams, FAMILIES, 12),
        "EXP_OOT_same_L12_dsym": mat_agg(om_ds["same_L12"], oot_fams, OOT_FAMILIES, 13),
        "EXP_OOT_same_L16_dsym": mat_agg(om_ds["same_L16"], oot_fams, OOT_FAMILIES, 14),
        "EXP_OOT_same_L20_dsym": mat_agg(om_ds["same_L20"], oot_fams, OOT_FAMILIES, 15),
        "EXP_OOT_L12_minus_L20_dsym": mat_agg(om_ds["same_L12"] - om_ds["same_L20"], oot_fams, OOT_FAMILIES, 16),
    }

    h_keys = ["H1_ctx_anc_L12_minus_L20_dsym", "H2_neg_pol_L12_minus_L20_dsym", "H3_v2_L12_minus_L20_logp", "H4_v2_L12_minus_nosnd_logp"]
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

    out_png = ASSETS_DIR / "causal_relay_19_depth_restoration.png"
    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/19.0",
        "study_id": "CAUSAL-RELAY-19",
        "direction": "Causal depth restoration: Qwen2.5 L12 K=4 tail4 (I_896) -> Qwen2.5 L{12,16,20}",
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
            "prefix_fp16_bytes_K4_Q": 4 * 896 * 2,
            "thresholds_nats": THRESHOLDS,
            "grad_checks": grad_checks,
        },
        "ctx_anc_copy_head_audit": {
            "same_L20_5seed": mean_copy(v2_res["same_L20"]),
            "same_L16_5seed": mean_copy(v2_res["same_L16"]),
            "same_L12_5seed": mean_copy(v2_res["same_L12"]),
            "qwen25_plain_text_151936w": cr18_meta["qwen_plain_text_ctx_anc_copy_head_151936w"],
        },
        "zeroshot_raw_q12_v2": zs_raw,
        "v2_summary_5seed": summarize(v2_res),
        "oot_summary_5seed": summarize(oot_res),
        "aggregates": aggs,
        "hypotheses": hypotheses,
        "figure_path": "assets/causal_relay_19_depth_restoration.png",
    }
    rep["figure_sha256"] = render_chart_19(rep, out_png)
    out_json = BENCH_DIR / "causal_relay_19_report.json"
    write_strict_json(out_json, rep)

    print("\n=== CAUSAL-RELAY-19 SUMMARY ===", flush=True)
    for hn, hk in zip(("H1", "H2", "H3", "H4"), h_keys):
        ag = aggs[hk]
        ci = ag["seed_t_ci95"]
        bi = ag["item_bootstrap_ci95"]
        st = "PASS" if hypotheses[hn]["supported"] else "FAIL"
        print(f"  {hn} ({hk}): {ci['mean']:+.4f} t=[{ci['low']:+.4f}, {ci['high']:+.4f}] boot=[{bi['low']:+.4f}, {bi['high']:+.4f}] pos={ag['positive_seeds']}/5 Holm_p={ag['holm_p_value']:.4f} -> {st}", flush=True)
    print(f"  Copy-head ladder={rep['ctx_anc_copy_head_audit']}", flush=True)
    print(f"  Per-fam L12={aggs['EXP_v2_same_L12_dsym']['per_family_means']} | L16={aggs['EXP_v2_same_L16_dsym']['per_family_means']} | L20={aggs['EXP_v2_same_L20_dsym']['per_family_means']}", flush=True)
    print(f"  Saved {out_json} & {out_png} ({rep['figure_sha256'][:16]}...) in {rep['runtime_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
