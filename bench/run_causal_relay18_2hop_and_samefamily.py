#!/usr/bin/env python3
"""CAUSAL-RELAY-18 (C41): Same-family skip-layer ceiling (`Qwen2.5 L12 -> L20`) & TRUE 2-hop
zero-text cross-family blind round-trip (`Qwen2.5 L12 -> 6L SmolLM2 [L18..L23] -> Qwen2.5 L20`).

Tests three fundamental post-C40 questions with ZERO new Hugging Face downloads:
  1. Same-family ceiling (`Q12_same_Q20`, W_init=I_896, 14,338p): how much blind semantic signal
     does `Q12 tail4` carry into a 0.5B receiver when cross-family alignment error = 0?
     Crucially, tests whether `Qwen2.5 L20` eliminates `SmolLM2-135M`'s 87.5% copy-head inversion
     on `context_anchor` (HA00..HA07) and rescues passive `OOT role_binding`.
  2. TRUE 2-hop zero-text blind round-trip (`Q12_2hop_S_Q20`, 11,778p): `Qwen2.5 L12` premise
     `tail4` -> neutral `W_ridge_Q12_S18` -> 6 real frozen `SmolLM2-135M` layers (`L18..L23`,
     NO text, NO question tokens!) -> neutral `W_orth_S24_Q24` -> `Qwen2.5 L20`.
  3. Rank-576 linear-bottleneck control (`Q12_2hop_lin_Q20`, 11,778p): identical `896->576->896`
     rank-576 projection (`W_ridge_Q12_S18` then `W_orth_S18_Q24`) with ZERO SmolLM2 layers.

Pre-registered confirmatory hypotheses (FIXED `ep=8`, 5 fresh seeds `21101..21105`, Holm-adjusted
sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 positive seeds):
  - H1 (Same-family skip-layer blind ceiling):     `Delta_sym_v2(Q12_same_Q20) > 0.50 nats`
  - H2 (2-hop cross-family round-trip survives):   `Delta_sym_v2(Q12_2hop_S_Q20) > 0.50 nats`
  - H3 (6L SmolLM2 hop vs linear 896->576->896):   `Delta_sym_v2(Q12_2hop_S_Q20) - Delta_sym_v2(Q12_2hop_lin_Q20) > 0.15 nats`
  - H4 (Causal necessity on 2-hop vs nosnd):       `logP_v2(Q12_2hop_S_Q20) - logP_v2(Q12_Q20_nosnd) > 0.50 nats`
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
    DST_LAYER,
    forward_qwen_prefix_batch_lps,
    partial_fwd_bwd_qwen_prefix_batch_kl,
)
from run_causal_relay_audit import log_softmax_f64  # noqa: E402

CR18_NPZ = TMP_ROOT / "causal_relay_18_cache" / "cr18_2hop_and_maps.npz"
CR18_META = TMP_ROOT / "causal_relay_18_cache" / "meta.json"
CR15_MAPS_NPZ = TMP_ROOT / "causal_relay_15_cache" / "w_ctx_rev_mid_maps.npz"
CR17_OOT_NPZ = TMP_ROOT / "causal_relay_17_cache" / "oot_blind_qwen_smol.npz"
CR17_OOT_META = TMP_ROOT / "causal_relay_17_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_18_ckpt"

SEEDS = [21101, 21102, 21103, 21104, 21105]
THRESHOLDS = {"H1": 0.50, "H2": 0.50, "H3": 0.15, "H4": 0.50}

# (arm_name, mode, zero_sender)
ARM_SPECS: List[Tuple[str, str, bool]] = [
    ("Q12_same_Q20", "same", False),
    ("Q12_2hop_S_Q20", "2hop_S", False),
    ("Q12_2hop_lin_Q20", "2hop_lin", False),
    ("Q12_Q20_nosnd", "2hop_S", True),
]


def prep_features(
    mode: str,
    q12_seqs: Sequence[np.ndarray],
    s24_k4: np.ndarray,
    cr18: Mapping[str, np.ndarray],
    cr15: Mapping[str, np.ndarray],
    shuffle_seed: Optional[int] = None,
    zero_s: bool = False,
) -> List[np.ndarray]:
    mu_q12 = cr18["mu_Q_L12"].astype(np.float32)
    c_q12 = float(cr18["c_Q_L12"][0])
    W_r = cr18["W_ridge_Q12_S18"].astype(np.float32)
    c_s18 = float(cr18["c_S18"][0])
    mu_s24 = cr15["mu_S_L24"].astype(np.float32)
    c_s24 = float(cr15["c_S_L24"][0])
    out: List[np.ndarray] = []
    for i in range(len(q12_seqs)):
        if mode == "2hop_S":
            x = ((s24_k4[i].astype(np.float32) - mu_s24[None, :]) / np.float32(c_s24)).astype(np.float32)
        elif mode == "2hop_lin":
            qk4 = select_k4_slots(q12_seqs[i], "tail4").astype(np.float32)
            x = (((qk4 - mu_q12[None, :]) @ W_r) / np.float32(c_s18)).astype(np.float32)
        elif mode == "same":
            qk4 = select_k4_slots(q12_seqs[i], "tail4").astype(np.float32)
            x = ((qk4 - mu_q12[None, :]) / np.float32(c_q12)).astype(np.float32)
        else:
            raise ValueError(mode)
        if shuffle_seed is not None:
            x = x[derange_indices(x.shape[0], shuffle_seed + i)]
        if zero_s:
            x = np.zeros_like(x, dtype=np.float32)
        out.append(x)
    return out


def get_w_base(mode: str, cr15: Mapping[str, np.ndarray]) -> np.ndarray:
    if mode == "same":
        return np.eye(896, dtype=np.float32)
    if mode == "2hop_S":
        return cr15["W_orth_S24"].astype(np.float32)
    if mode == "2hop_lin":
        return cr15["W_orth_S18"].astype(np.float32)
    raise ValueError(mode)


def verify_arm_grads(
    q_eng: QwenReceiverEngine,
    label: str,
    net: PrefixLoRAStitcher,
    x_k4: np.ndarray,
    h_rx: np.ndarray,
    tid: int,
    p0: np.ndarray,
) -> Dict[str, float]:
    p_s, cache = net.forward_slots(x_k4)
    h_sp = splice_after_sink(h_rx, p_s)
    _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [h_sp], [int(p_s.shape[0])], DST_LAYER, [tid], [p0], KL_BETA)
    grads = net.backward_slots(dh_ps[0], cache)

    out: Dict[str, float] = {}
    u_dh = (dh_ps[0] / (np.linalg.norm(dh_ps[0]) + 1e-12)).astype(np.float32)
    eps_dh = np.float32(2e-2)
    lp_p, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, p_s + eps_dh * u_dh)], [int(p_s.shape[0])], DST_LAYER, [tid], [p0], KL_BETA)
    lp_m, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, p_s - eps_dh * u_dh)], [int(p_s.shape[0])], DST_LAYER, [tid], [p0], KL_BETA)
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
        lp_p, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, pp)], [int(pp.shape[0])], DST_LAYER, [tid], [p0], KL_BETA)
        arr[:] = orig - np.float32(eps_p) * u
        pm_, _ = net.forward_slots(x_k4)
        lp_m, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, pm_)], [int(pm_.shape[0])], DST_LAYER, [tid], [p0], KL_BETA)
        arr[:] = orig
        fd = (lp_p[0] - lp_m[0]) / (2.0 * eps_p)
        an = float(np.sum(grads[pname] * u))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        out[f"{label}_{pname}_rel"] = round(rel, 6)
        assert rel < 0.01, f"{label}_{pname} failed: ana={an:.6f} fd={fd:.6f} rel={rel:.6f}"
    return out


def eval_qwen_arm_rich(
    q_eng: QwenReceiverEngine,
    net: PrefixLoRAStitcher,
    items: Sequence[dict],
    pm: Mapping[str, str],
    X_list: Sequence[np.ndarray],
    bnds: Sequence[Dict[int, np.ndarray]],
    track_copy_anc: bool = False,
) -> Dict[str, Any]:
    id_to_it = {it["id"]: it for it in items}
    id_to_idx = {it["id"]: i for i, it in enumerate(items)}
    p_slots = [net.forward_slots(x)[0] for x in X_list]
    h_gold = [splice_after_sink(bnds[i][DST_LAYER], p_slots[i]) for i in range(len(items))]
    h_donor = [splice_after_sink(bnds[i][DST_LAYER], p_slots[id_to_idx[pm[items[i]["id"]]]]) for i in range(len(items))]
    lp_g_list = forward_qwen_prefix_batch_lps(q_eng, h_gold, DST_LAYER)
    lp_d_list = forward_qwen_prefix_batch_lps(q_eng, h_donor, DST_LAYER)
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
        "learned_alpha": round(float(1.0 / (1.0 + math.exp(-float(np.clip(net.g[0], -GATE_CLAMP, GATE_CLAMP))))), 4),
        "learned_scale": round(float(math.exp(float(np.clip(net.log_s[0], -LOG_S_CLAMP, LOG_S_CLAMP)))), 4),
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
        "dst_layer": DST_LAYER,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "thresholds": THRESHOLDS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        (
            "/system/fonts/DroidSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        )
        if bold
        else (
            "/system/fonts/DroidSansMono.ttf",
            "/system/fonts/DroidSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        )
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_chart_18(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: _load_font(s, bold=True)  # noqa: E731
    fm = _load_font(12, bold=False)
    fms = _load_font(11, bold=False)

    d.text((28, 14), "CAUSAL-RELAY-18 -- SAME-FAMILY Q12->Q20 CEILING & TRUE 2-HOP ZERO-TEXT ROUND-TRIP (Q12->6L SmolLM2->Q20)", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "K=4 tail4 (0 text, 0 dict) | Qwen2.5 L20 (1,738 sink pinned) | 5 seeds 21101..21105 | ep=8 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 Q12_same_Q20 d_sym > 0.50", "H1_v2_Q12_same_dsym", 0.50, rep["hypotheses"]["H1"]["supported"]),
        ("H2 Q12_2hop_S d_sym > 0.50", "H2_v2_Q12_2hop_S_dsym", 0.50, rep["hypotheses"]["H2"]["supported"]),
        ("H3 2hop_S - 2hop_lin > 0.15", "H3_v2_2hop_S_minus_lin_dsym", 0.15, rep["hypotheses"]["H3"]["supported"]),
        ("H4 2hop_S - nosnd logP > 0.50", "H4_v2_2hop_S_minus_nosnd_logp", 0.50, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.4, 0.0, 0.8]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.35, max(all_v) + 0.55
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
    d.text((42, 412), "H3 isolates 6 real frozen SmolLM2 layers vs rank-576 linear bottleneck.", fill=(154, 174, 216), font=fms)

    # Panel 2: Per-family v2 delta_sym bars
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. v2 Per-Family delta_sym (nats): Same vs 2-Hop vs Linear", fill=(96, 165, 250), font=fb(14))
    series = [
        ("Q12_same_Q20", aggs["H1_v2_Q12_same_dsym"]["per_family_means"], (167, 139, 250)),
        ("Q12_2hop_S", aggs["H2_v2_Q12_2hop_S_dsym"]["per_family_means"], (52, 211, 153)),
        ("Q12_2hop_lin", aggs["EXP_v2_Q12_2hop_lin_dsym"]["per_family_means"], (251, 191, 36)),
    ]
    for si, (slbl, _, scol) in enumerate(series):
        lx = 830 + si * 210
        d.rectangle([lx, 114, lx + 14, 128], fill=scol)
        d.text((lx + 20, 114), slbl, fill=(224, 232, 248), font=fm)
    vals = [pf[f] for _, pf, _ in series for f in FAMILIES]
    vmin, vmax = min(-2.4, min(vals) - 0.5), max(4.2, max(vals) + 0.7)
    by0, by1 = 148, 398
    my = lambda v: by1 - (v - vmin) / (vmax - vmin) * (by1 - by0)  # noqa: E731
    d.rectangle([832, by0, 1506, by1], outline=(48, 66, 108), width=1)
    d.line([832, my(0), 1506, my(0)], fill=(120, 145, 190), width=1)
    d.text((792, my(0) - 6), "0.0", fill=(154, 174, 216), font=fms)
    flbls = ["neg_pol", "role_bind", "upd_ovw", "ctx_anc"]
    gw = (1506 - 832) / 4.0
    bw = 36
    for fi, fam in enumerate(FAMILIES):
        cx = 832 + fi * gw + gw * 0.5
        d.text((cx - 28, by1 + 10), flbls[fi], fill=(224, 232, 248), font=fm)
        for si, (_, pf, scol) in enumerate(series):
            val = pf[fam]
            x0 = cx + (si - 1.5) * (bw + 4)
            y0, y1 = min(my(0), my(val)), max(my(0), my(val))
            d.rectangle([x0, y0, x0 + bw, y1], fill=scol)
            ty = y0 - 15 if val >= 0 else y1 + 3
            d.text((x0 - 2, ty), f"{val:+.2f}", fill=scol, font=fms)
    d.text((798, 428), "Check ctx_anc: does Qwen2.5 L20 fix SmolLM2-135M's -1.8 inversion?", fill=(154, 174, 216), font=fms)

    # Panel 3: Summary table (v2 + OOT)
    d.rounded_rectangle([24, 476, 756, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. v2 & OOT Summary (5-Seed Mean, ep=8, Qwen2.5 L20)", fill=(251, 191, 36), font=fb(14))
    d.text((42, 524), "Split / Arm           T1%    T5%   Bin%   logP   d_sym   sw%", fill=(154, 174, 216), font=fm)
    d.line([42, 544, 738, 544], fill=(48, 66, 108), width=1)
    v2s = rep["v2_summary_5seed"]
    oots = rep["oot_summary_5seed"]
    trows = [
        ("v2  Q12_same_Q20", v2s["Q12_same_Q20"], (167, 139, 250)),
        ("v2  Q12_same_shuf*", v2s["Q12_same_Q20_shuf"], (190, 200, 224)),
        ("v2  Q12_2hop_S_Q20", v2s["Q12_2hop_S_Q20"], (52, 211, 153)),
        ("v2  Q12_2hop_S_shuf*", v2s["Q12_2hop_S_Q20_shuf"], (190, 200, 224)),
        ("v2  Q12_2hop_lin_Q20", v2s["Q12_2hop_lin_Q20"], (251, 191, 36)),
        ("v2  Q12_Q20_nosnd", v2s["Q12_Q20_nosnd"], (248, 113, 113)),
        ("OOT Q12_same_Q20", oots["Q12_same_Q20"], (167, 139, 250)),
        ("OOT Q12_2hop_S_Q20", oots["Q12_2hop_S_Q20"], (52, 211, 153)),
        ("OOT Q12_2hop_lin_Q20", oots["Q12_2hop_lin_Q20"], (251, 191, 36)),
        ("OOT Q12_Q20_nosnd", oots["Q12_Q20_nosnd"], (248, 113, 113)),
    ]
    for ri, (lbl, m, col) in enumerate(trows):
        y = 556 + ri * 29
        line = (
            f"{lbl:<20s} {m['top1_pct']['mean']:5.1f}  {m['top5_pct']['mean']:5.1f}  "
            f"{m['binary_pair_acc_pct']['mean']:5.1f}  {m['mean_target_logp']['mean']:+5.2f}  "
            f"{m['delta_sym_mean']['mean']:+6.3f}  {m['answer_switch_rate_pct']['mean']:5.1f}"
        )
        d.text((42, y), line, fill=col, font=fms)
    d.text((42, 858), "same: 14,338p (I_896) | 2hop_S & 2hop_lin: 11,778p | *0-train shuffle.", fill=(154, 174, 216), font=fms)

    # Panel 4: Copy-head audit comparing Qwen2.5 vs SmolLM2
    d.rounded_rectangle([780, 476, 1536, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Copy-Head Audit on v2 `context_anchor` (HA00..HA07, n=16)", fill=(167, 139, 250), font=fb(14))
    d.text((798, 522), "System                 ALT>TGT  ALT T1  ALT T5  TGT T5  d_logP", fill=(154, 174, 216), font=fm)
    d.line([798, 542, 1516, 542], fill=(48, 66, 108), width=1)
    ca = rep["ctx_anc_copy_head_audit"]
    crows = [
        ("Qwen2.5 plain (152k)", ca["qwen25_plain_text_151936w"], (96, 165, 250)),
        ("Q12_same_Q20 (5s)", ca["Q12_same_Q20_5seed"], (167, 139, 250)),
        ("Q12_2hop_S_Q20 (5s)", ca["Q12_2hop_S_Q20_5seed"], (52, 211, 153)),
        ("Q12_2hop_lin_Q20 (5s)", ca["Q12_2hop_lin_Q20_5seed"], (251, 191, 36)),
        ("Ref C40 Smol plain*", ca["ref_c40_smollm2_plain_text"], (248, 113, 113)),
    ]
    for ri, (lbl, c, col) in enumerate(crows):
        y = 558 + ri * 38
        line = (
            f"{lbl:<21s}  {c['alt_gt_tgt_pct']:6.1f}%  {c['alt_top1_pct']:5.1f}%  "
            f"{c['alt_top5_pct']:5.1f}%  {c['tgt_top5_pct']:5.1f}%  {c['alt_minus_tgt_logp']:+6.2f}"
        )
        d.text((798, y), line, fill=col, font=fms)
    pf_oot_s = aggs["EXP_OOT_Q12_same_dsym"]["per_family_means"]
    pf_oot_2 = aggs["EXP_OOT_Q12_2hop_S_dsym"]["per_family_means"]
    d.text((798, 772), f"OOT role_PASSIVE: same={pf_oot_s['role_binding']:+.3f} | 2hop_S={pf_oot_2['role_binding']:+.3f}", fill=(224, 232, 248), font=fms)
    d.text((798, 796), f"OOT total d_sym:  same={aggs['EXP_OOT_Q12_same_dsym']['seed_t_ci95']['mean']:+.3f} | 2hop_S={aggs['EXP_OOT_Q12_2hop_S_dsym']['seed_t_ci95']['mean']:+.3f}", fill=(224, 232, 248), font=fms)
    d.text((798, 824), "Neutral Q12->S18 ridge val R2 = " + f"{rep['design']['cr18_extract_meta']['Q12_to_S18']['ridge_val_r2_centered']:.4f}", fill=(154, 174, 216), font=fms)
    d.text((798, 858), "*Ref from C40 (SmolLM2 49,152w). Same vs 2-hop use full 151,936w.", fill=(154, 174, 216), font=fms)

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
    print(f"[CR18] Starting CAUSAL-RELAY-18 (sig={sig}, check_grads={args.check_grads})", flush=True)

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
    cr15 = np.load(CR15_MAPS_NPZ)
    pz = np.load(PREFIX_CACHE_NPZ)
    oz = np.load(CR17_OOT_NPZ)
    qz = np.load(QWEN_RECV_NPZ)

    tr_q12 = load_prefix_seqs(pz, "tr", 12)
    ho_q12 = load_prefix_seqs(pz, "ho", 12)
    oot_q12 = [oz["oot_L12"][i, : int(oz["oot_lens"][i])].astype(np.float32) for i in range(int(oz["oot_lens"].shape[0]))]

    tr_bnds = _unpack_bounds(qz, "tr", (DST_LAYER,))
    ho_bnds = _unpack_bounds(qz, "ho", (DST_LAYER,))
    oot_bnds = _unpack_bounds(qz, "oot", (DST_LAYER,))
    dst_norm_20 = float(np.median([np.linalg.norm(b[DST_LAYER][t]) for b in tr_bnds for t in range(1, b[DST_LAYER].shape[0])]))

    q_emb_mm = load_qwen_emb_f32_mmap(create_if_missing=True)
    q_eng = QwenReceiverEngine(tail_start=DST_LAYER, emb_f32=q_emb_mm)
    print(f"[CR18] Qwen2.5 L20..L23 engine ready | dst_norm_20={dst_norm_20:.2f}", flush=True)

    # Build train priors p0 (zero-sender base Qwen L20..L23 distribution on train items)
    X_tr_by_arm = {nm: prep_features(mode, tr_q12, cr18["tr_s24_k4"], cr18, cr15, zero_s=zs) for nm, mode, zs in ARM_SPECS}
    X_ho_by_arm = {nm: prep_features(mode, ho_q12, cr18["ho_s24_k4"], cr18, cr15, zero_s=zs) for nm, mode, zs in ARM_SPECS}
    X_oot_by_arm = {nm: prep_features(mode, oot_q12, cr18["oot_s24_k4"], cr18, cr15, zero_s=zs) for nm, mode, zs in ARM_SPECS}

    p0_tr_list: List[np.ndarray] = []
    for i in range(len(v2["train_tasks"])):
        h_z = splice_after_sink(tr_bnds[i][DST_LAYER], np.zeros((4, 896), dtype=np.float32))
        lp0 = forward_qwen_prefix_batch_lps(q_eng, [h_z], DST_LAYER)[0]
        p0_tr_list.append(np.exp(lp0).astype(np.float32))

    # Gradient checks on ALL 4 arms (20/20 checks)
    grad_checks: Dict[str, float] = {}
    for nm, mode, zs in ARM_SPECS:
        Wb = get_w_base(mode, cr15)
        net_chk = PrefixLoRAStitcher(Wb, dst_norm_20, seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        x_chk = X_tr_by_arm[nm][0] if not zs else np.zeros((4, 576), dtype=np.float32)
        if zs:
            # Verify gradient wrt non-zero input on nosnd config (same graph as 2hop_S)
            x_chk = X_tr_by_arm["Q12_2hop_S_Q20"][0]
        gc = verify_arm_grads(q_eng, nm, net_chk, x_chk, tr_bnds[0][DST_LAYER], v2["train_tasks"][0]["target_id"], p0_tr_list[0])
        grad_checks.update(gc)
        print(f"  [grad OK] {nm} ({net_chk.n_params()}p): {gc}", flush=True)

    if args.check_grads:
        print("[CR18] --check-grads PASSED (20/20 checks < 0.01).", flush=True)
        return 0

    pm_ho = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    pm_oot = {a: b for a, b in oot["pairs"]} | {b: a for a, b in oot["pairs"]}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]
    oot_fams = [t["family"] for t in oot["tasks"]]

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    v2_res: Dict[str, List[Dict[str, Any]]] = {nm: [] for nm, _, _ in ARM_SPECS}
    oot_res: Dict[str, List[Dict[str, Any]]] = {nm: [] for nm, _, _ in ARM_SPECS}
    for nm, _, zs in ARM_SPECS:
        if not zs:
            v2_res[f"{nm}_shuf"] = []
            oot_res[f"{nm}_shuf"] = []

    n_tr = len(v2["train_tasks"])
    tr_tids = [t["target_id"] for t in v2["train_tasks"]]
    for a_idx, (nm, mode, zs) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        Wb = get_w_base(mode, cr15)
        X_tr, X_ho, X_oot = X_tr_by_arm[nm], X_ho_by_arm[nm], X_oot_by_arm[nm]
        print(f"  [ARM {nm}] mode={mode} zero_s={zs} W_base={Wb.shape} ep={FIXED_EPOCHS}", flush=True)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") == sig:
                    v2_res[nm].append(ck["v2"])
                    oot_res[nm].append(ck["oot"])
                    for ek, evd in ck["v2_extra"].items():
                        v2_res[ek].append(evd)
                    for ek, evd in ck["oot_extra"].items():
                        oot_res[ek].append(evd)
                    print(f"    s={sd}: [CACHED] v2 d={np.mean(ck['v2']['delta_sym']):+.3f} OOT d={np.mean(ck['oot']['delta_sym']):+.3f}", flush=True)
                    continue
            net = PrefixLoRAStitcher(Wb, dst_norm_20, seed=derive_stream_seed(sd, 8100 + a_idx * 10))
            if not zs:
                rng_tr = derive_stream_rng(sd, 8200 + a_idx * 10)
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
                            p_s, c_s = net.forward_slots(X_tr[int(idx)])
                            caches.append(c_s)
                            h_list.append(splice_after_sink(tr_bnds[int(idx)][DST_LAYER], p_s))
                            k_lens.append(int(p_s.shape[0]))
                            btids.append(tr_tids[int(idx)])
                            bp0.append(p0_tr_list[int(idx)])
                        _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, h_list, k_lens, DST_LAYER, btids, bp0, KL_BETA)
                        acc_g = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                        for c_s, d_p in zip(caches, dh_ps):
                            gi = net.backward_slots(d_p, c_s)
                            for k in net.names:
                                acc_g[k] += gi[k]
                        inv_b = np.float32(1.0 / len(idxs))
                        for k in net.names:
                            acc_g[k] *= inv_b
                        net.step_adamw(acc_g, lr, LORA_WD)

            ev_v2 = eval_qwen_arm_rich(q_eng, net, v2["heldout_tasks"], pm_ho, X_ho, ho_bnds, track_copy_anc=not zs)
            ev_oot = eval_qwen_arm_rich(q_eng, net, oot["tasks"], pm_oot, X_oot, oot_bnds)
            v2_ex: Dict[str, Any] = {}
            oot_ex: Dict[str, Any] = {}
            if not zs:
                X_ho_sh = prep_features(mode, ho_q12, cr18["ho_s24_k4"], cr18, cr15, shuffle_seed=910000 + sd)
                X_oot_sh = prep_features(mode, oot_q12, cr18["oot_s24_k4"], cr18, cr15, shuffle_seed=920000 + sd)
                v2_ex[f"{nm}_shuf"] = eval_qwen_arm_rich(q_eng, net, v2["heldout_tasks"], pm_ho, X_ho_sh, ho_bnds)
                oot_ex[f"{nm}_shuf"] = eval_qwen_arm_rich(q_eng, net, oot["tasks"], pm_oot, X_oot_sh, oot_bnds)

            ck_obj = {"run_signature": sig, "arm": nm, "seed": sd, "n_params": net.n_params(), "v2": ev_v2, "oot": ev_oot, "v2_extra": v2_ex, "oot_extra": oot_ex}
            tmp_p = ck_path.with_suffix(".tmp")
            tmp_p.write_text(json.dumps(ck_obj), encoding="utf-8")
            tmp_p.replace(ck_path)
            v2_res[nm].append(ev_v2)
            oot_res[nm].append(ev_oot)
            for ek, evd in v2_ex.items():
                v2_res[ek].append(evd)
            for ek, evd in oot_ex.items():
                oot_res[ek].append(evd)
            print(
                f"    s={sd}: v2 T1/T5={ev_v2['top1_pct']:4.1f}/{ev_v2['top5_pct']:4.1f}% bin={ev_v2['binary_pair_acc_pct']:5.1f}% "
                f"logP={ev_v2['mean_target_logp']:+.2f} d={float(np.mean(ev_v2['delta_sym'])):+.3f} | "
                f"OOT bin={ev_oot['binary_pair_acc_pct']:5.1f}% d={float(np.mean(ev_oot['delta_sym'])):+.3f}",
                flush=True,
            )
        print(f"    [{nm}] done in {time.perf_counter()-t_arm:.1f}s", flush=True)

    def summarize(res_map: Mapping[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for nm, rs in res_map.items():
            np_cnt = 14338 if nm.startswith("Q12_same") else 11778
            out[nm] = {
                "n_params": np_cnt,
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

    aggs: Dict[str, Any] = {
        "H1_v2_Q12_same_dsym": mat_agg(vm_ds["Q12_same_Q20"], ho_fams, FAMILIES, 0),
        "H2_v2_Q12_2hop_S_dsym": mat_agg(vm_ds["Q12_2hop_S_Q20"], ho_fams, FAMILIES, 1),
        "H3_v2_2hop_S_minus_lin_dsym": mat_agg(vm_ds["Q12_2hop_S_Q20"] - vm_ds["Q12_2hop_lin_Q20"], ho_fams, FAMILIES, 2),
        "H4_v2_2hop_S_minus_nosnd_logp": mat_agg(vm_lp["Q12_2hop_S_Q20"] - vm_lp["Q12_Q20_nosnd"], ho_fams, FAMILIES, 3),
        "EXP_v2_Q12_2hop_lin_dsym": mat_agg(vm_ds["Q12_2hop_lin_Q20"], ho_fams, FAMILIES, 10),
        "EXP_v2_2hop_S_minus_lin_logp": mat_agg(vm_lp["Q12_2hop_S_Q20"] - vm_lp["Q12_2hop_lin_Q20"], ho_fams, FAMILIES, 11),
        "EXP_v2_same_shuf_drop": mat_agg(vm_ds["Q12_same_Q20"] - vm_ds["Q12_same_Q20_shuf"], ho_fams, FAMILIES, 12),
        "EXP_v2_2hop_S_shuf_drop": mat_agg(vm_ds["Q12_2hop_S_Q20"] - vm_ds["Q12_2hop_S_Q20_shuf"], ho_fams, FAMILIES, 13),
        "EXP_v2_2hop_lin_shuf_drop": mat_agg(vm_ds["Q12_2hop_lin_Q20"] - vm_ds["Q12_2hop_lin_Q20_shuf"], ho_fams, FAMILIES, 14),
        "EXP_OOT_Q12_same_dsym": mat_agg(om_ds["Q12_same_Q20"], oot_fams, OOT_FAMILIES, 15),
        "EXP_OOT_Q12_2hop_S_dsym": mat_agg(om_ds["Q12_2hop_S_Q20"], oot_fams, OOT_FAMILIES, 16),
        "EXP_OOT_Q12_2hop_lin_dsym": mat_agg(om_ds["Q12_2hop_lin_Q20"], oot_fams, OOT_FAMILIES, 17),
        "EXP_OOT_2hop_S_minus_lin_dsym": mat_agg(om_ds["Q12_2hop_S_Q20"] - om_ds["Q12_2hop_lin_Q20"], oot_fams, OOT_FAMILIES, 18),
    }

    h_keys = ["H1_v2_Q12_same_dsym", "H2_v2_Q12_2hop_S_dsym", "H3_v2_2hop_S_minus_lin_dsym", "H4_v2_2hop_S_minus_nosnd_logp"]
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

    c40_rep = json.loads((BENCH_DIR / "causal_relay_17_report.json").read_text(encoding="utf-8"))
    out_png = ASSETS_DIR / "causal_relay_18_2hop_and_samefamily.png"
    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/18.0",
        "study_id": "CAUSAL-RELAY-18",
        "direction": "Same-family Q12->Q20 ceiling & TRUE 2-hop zero-text round-trip Q12->6L SmolLM2[L18..L23]->Q20",
        "run_signature": sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "internal_self_reported",
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "design": {
            "in_template_sha256": EXPECTED_SPLIT_SHA,
            "oot_split_sha256": EXPECTED_OOT_SHA,
            "dst_layer": DST_LAYER,
            "dst_norm_20": round(dst_norm_20, 4),
            "cr18_extract_meta": cr18_meta,
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "kl_beta": KL_BETA,
            "prefix_fp16_bytes_K4_Q": 4 * 896 * 2,
            "prefix_fp16_bytes_K4_S": 4 * 576 * 2,
            "thresholds_nats": THRESHOLDS,
            "grad_checks": grad_checks,
        },
        "ctx_anc_copy_head_audit": {
            "qwen25_plain_text_151936w": cr18_meta["qwen_plain_text_ctx_anc_copy_head_151936w"],
            "Q12_same_Q20_5seed": mean_copy(v2_res["Q12_same_Q20"]),
            "Q12_2hop_S_Q20_5seed": mean_copy(v2_res["Q12_2hop_S_Q20"]),
            "Q12_2hop_lin_Q20_5seed": mean_copy(v2_res["Q12_2hop_lin_Q20"]),
            "ref_c40_smollm2_plain_text": c40_rep["ctx_anc_copy_head_audit"]["smollm2_plain_text"],
        },
        "v2_summary_5seed": summarize(v2_res),
        "oot_summary_5seed": summarize(oot_res),
        "aggregates": aggs,
        "hypotheses": hypotheses,
        "figure_path": "assets/causal_relay_18_2hop_and_samefamily.png",
    }
    out_json = BENCH_DIR / "causal_relay_18_report.json"
    write_strict_json(out_json, rep)
    try:
        rep["figure_sha256"] = render_chart_18(rep, out_png)
        write_strict_json(out_json, rep)
    except Exception as exc:
        print(f"[CR18] WARNING: render_chart_18 failed ({type(exc).__name__}: {exc}); keeping report JSON at {out_json}", flush=True)

    print("\n=== CAUSAL-RELAY-18 SUMMARY ===", flush=True)
    for hn, hk in zip(("H1", "H2", "H3", "H4"), h_keys):
        ag = aggs[hk]
        ci = ag["seed_t_ci95"]
        bi = ag["item_bootstrap_ci95"]
        st = "PASS" if hypotheses[hn]["supported"] else "FAIL"
        print(f"  {hn} ({hk}): {ci['mean']:+.4f} t=[{ci['low']:+.4f}, {ci['high']:+.4f}] boot=[{bi['low']:+.4f}, {bi['high']:+.4f}] pos={ag['positive_seeds']}/5 Holm_p={ag['holm_p_value']:.4f} -> {st}", flush=True)
    print(f"  Copy-head audit={rep['ctx_anc_copy_head_audit']}", flush=True)
    fig_status = f"{rep['figure_sha256'][:16]}..." if rep.get("figure_sha256") else "SKIPPED"
    print(f"  Saved {out_json} & {out_png} ({fig_status}) in {rep['runtime_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
