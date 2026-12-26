#!/usr/bin/env python3
"""CAUSAL-RELAY-23 (C46): Symmetric Q->S cross-family depth ladder — does restoring
SmolLM2-135M depth (`L24 -> L18 -> L12`, from 6L to 12L/18L) mirror C42/C44/C45's
copy-head cure and inverted-V `logP` sweet spot (`Qwen2.5-0.5B L12 -> SmolLM2-135M L{12,18,24}`)?

Uses strictly zero-dictionary, zero-overlap neutral-corpus `W_ridge` maps (`C39/C40`
established compression `896->576` favors Ridge over semi-orthogonal Procrustes),
`7,168 B` FP16 `K=4 tail4`, `11,778` params, exact `C28/C40/C44/C45` hyperparameters
(`lr=0.006->0.001`, `kl_beta=0.50`, `wd=0.05`, `ep=8`, SmolLM2 pos0 sink pinned)
across 5 fresh seeds `26101..26105`:
  * `Q12_ridge_S12`: Qwen2.5 L12 -> W_ridge_Q12_to_S12 -> SmolLM2 L12 (18L, skip 0, layer-matched)
  * `Q12_ridge_S18`: Qwen2.5 L12 -> W_ridge_Q12_to_S18 -> SmolLM2 L18 (12L, skip 6, midpoint)
  * `Q12_ridge_S24`: Qwen2.5 L12 -> W_ridge_Q12        -> SmolLM2 L24 ( 6L, skip 12, C39/C40 anchor)
  * `nosnd_S18`:     zero-sender control at S18 (0 training steps)

Pre-registered confirmatory hypotheses (directional `greater`, Holm-adjusted pair-level
exact/MC sign-flip `p < 0.05`, 10k stratified pair bootstrap, >=4/5 positive seeds):
  - H1 (Mid-depth S18 beats S24 on v2 logP, n=64 / 32 pairs):   `logP_v2(S18) - logP_v2(S24) > 0.50 nats`
  - H2 (Full depth S12 cures ctx_anc vs S24, n=16 / 8 sym):     `d_sym_anc(S12) - d_sym_anc(S24) > 1.00 nats`
  - H3 (Layer-matched S12 beats S24 on v2 logP, n=64 / 32):     `logP_v2(S12) - logP_v2(S24) > 0.50 nats`
  - H4 (Causal necessity vs nosnd_S18, n=64 / 32 pairs):        `logP_v2(S18) - logP_v2(nosnd_S18) > 2.00 nats`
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
from run_causal_relay11_blind_prefix import (  # noqa: E402
    PrefixLoRAStitcher,
    forward_prefix_batch_lps,
    load_prefix_seqs,
    partial_fwd_bwd_prefix_batch_kl,
    splice_after_sink,
)
from run_causal_relay12_k4_dualbasis import select_k4_slots  # noqa: E402

CR11_NPZ = TMP_ROOT / "causal_relay_11_cache" / "qwen_blind_prefix.npz"
CR16_NPZ = TMP_ROOT / "causal_relay_16_cache" / "w_ctx_qs_mid_maps.npz"
CR17_OOT_NPZ = TMP_ROOT / "causal_relay_17_cache" / "oot_blind_qwen_smol.npz"
CR23_NPZ = TMP_ROOT / "causal_relay_23_cache" / "qs_depths_and_maps.npz"
CR23_META = TMP_ROOT / "causal_relay_23_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_23_ckpt"

SEEDS = [26101, 26102, 26103, 26104, 26105]
THRESHOLDS = {"H1": 0.50, "H2": 1.00, "H3": 0.50, "H4": 2.00}
DEPTHS = (12, 18, 24)

# (arm_name, dst_layer, map_source, map_key)
ARM_SPECS: List[Tuple[str, int, str, str]] = [
    ("Q12_ridge_S12", 12, "cr23", "W_ridge_Q12_to_S12"),
    ("Q12_ridge_S18", 18, "cr23", "W_ridge_Q12_to_S18"),
    ("Q12_ridge_S24", 24, "cr16", "W_ridge_Q12"),
]


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ("/system/fonts/DroidSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")
        if bold
        else ("/system/fonts/DroidSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf")
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def unpack_rx(z: Any, prefix: str, depths: Sequence[int]) -> List[Dict[int, np.ndarray]]:
    lens = z[f"{prefix}_rx_lens"]
    out: List[Dict[int, np.ndarray]] = []
    for i in range(int(lens.shape[0])):
        L_len = int(lens[i])
        out.append({dL: z[f"{prefix}_rx_L{dL}"][i, :L_len].astype(np.float32) for dL in depths})
    return out


def prep_q12_k4(seqs: Sequence[np.ndarray], mu_q: np.ndarray, c_q: float) -> List[np.ndarray]:
    return [((select_k4_slots(s, "tail4").astype(np.float32) - mu_q[None, :]) / np.float32(c_q)).astype(np.float32) for s in seqs]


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


def _pair_avg(vals: Sequence[float], pids: Sequence[Any], fams: Sequence[Any]) -> Tuple[List[float], List[Any], List[Any]]:
    buckets: Dict[Any, List[float]] = {}
    fam_map: Dict[Any, Any] = {}
    for v, pid, fm in zip(vals, pids, fams):
        buckets.setdefault(pid, []).append(float(v))
        fam_map[pid] = fm
    upids = list(buckets.keys())
    return [float(np.mean(buckets[p])) for p in upids], upids, [fam_map[p] for p in upids]


def verify_smol_grads_at_layer(
    s_eng: SmolLM2Full30LayerEngine,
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
    _, _, dh_ps = partial_fwd_bwd_prefix_batch_kl(s_eng, [h_sp], [int(p_s.shape[0])], dst_layer, [tid], [p0], KL_BETA)
    grads = net.backward_slots(dh_ps[0], cache)

    out: Dict[str, float] = {}
    u_dh = (dh_ps[0] / (np.linalg.norm(dh_ps[0]) + 1e-12)).astype(np.float32)
    eps_dh = np.float32(5e-2)
    lp_p = partial_fwd_bwd_prefix_batch_kl(s_eng, [splice_after_sink(h_rx, p_s + eps_dh * u_dh)], [4], dst_layer, [tid], [p0], KL_BETA)[0][0]
    lp_m = partial_fwd_bwd_prefix_batch_kl(s_eng, [splice_after_sink(h_rx, p_s - eps_dh * u_dh)], [4], dst_layer, [tid], [p0], KL_BETA)[0][0]
    fd_dh = (lp_p - lp_m) / (2.0 * float(eps_dh))
    an_dh = float(np.sum(dh_ps[0] * u_dh))
    rel_dh = abs(fd_dh - an_dh) / max(1e-4, abs(fd_dh) + abs(an_dh))
    out[f"{label}_dh_prefix_rel"] = round(rel_dh, 6)
    assert rel_dh < 0.01, f"{label}_dh_prefix failed: ana={an_dh:.6f} fd={fd_dh:.6f} rel={rel_dh:.6f}"

    # Use eps=1e-2 for log_s (inside exp(log_s)) to minimize truncation error in S12..S29.
    for pname, eps_p in (("A", 5e-2), ("B", 5e-2), ("g", 2e-2), ("log_s", 1e-2)):
        arr = getattr(net, pname)
        u = (grads[pname] / (np.linalg.norm(grads[pname]) + 1e-12)).astype(np.float32)
        orig = arr.copy()
        arr[:] = orig + np.float32(eps_p) * u
        pp, _ = net.forward_slots(x_k4)
        lp_p = partial_fwd_bwd_prefix_batch_kl(s_eng, [splice_after_sink(h_rx, pp)], [4], dst_layer, [tid], [p0], KL_BETA)[0][0]
        arr[:] = orig - np.float32(eps_p) * u
        pm_, _ = net.forward_slots(x_k4)
        lp_m = partial_fwd_bwd_prefix_batch_kl(s_eng, [splice_after_sink(h_rx, pm_)], [4], dst_layer, [tid], [p0], KL_BETA)[0][0]
        arr[:] = orig
        fd = (lp_p - lp_m) / (2.0 * eps_p)
        an = float(np.sum(grads[pname] * u))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        out[f"{label}_{pname}_rel"] = round(rel, 6)
        assert rel < 0.01, f"{label}_{pname} failed: ana={an:.6f} fd={fd:.6f} rel={rel:.6f}"
    return out


def eval_smol_at_layer(
    s_eng: SmolLM2Full30LayerEngine,
    dst_layer: int,
    p_slots: Sequence[np.ndarray],
    items: Sequence[dict],
    pm: Mapping[str, str],
    bnds: Sequence[Mapping[int, np.ndarray]],
    net: PrefixLoRAStitcher,
    track_copy_anc: bool = False,
) -> Dict[str, Any]:
    id_to_it = {it["id"]: it for it in items}
    id_to_idx = {it["id"]: i for i, it in enumerate(items)}
    h_gold = [splice_after_sink(bnds[i][dst_layer], p_slots[i]) for i in range(len(items))]
    h_donor = [splice_after_sink(bnds[i][dst_layer], p_slots[id_to_idx[pm[items[i]["id"]]]]) for i in range(len(items))]
    lp_g_list = forward_prefix_batch_lps(s_eng, h_gold, dst_layer)
    lp_d_list = forward_prefix_batch_lps(s_eng, h_donor, dst_layer)
    lp_g = {items[i]["id"]: lp_g_list[i] for i in range(len(items))}
    lp_d = {items[i]["id"]: lp_d_list[i] for i in range(len(items))}

    ds, glp = [], []
    t1 = t5 = pair_ok = sw = 0
    anc_alt_gt_tgt = anc_alt_t1 = anc_alt_t5 = anc_tgt_t5 = anc_n = 0
    anc_alt_minus_tgt: List[float] = []
    for it in items:
        iid, pid = it["id"], pm[it["id"]]
        yi, yp = int(it["target_id"]), int(id_to_it[pid]["target_id"])
        ai = int(it.get("alt_id", yp))
        lpg_i = lp_g[iid]
        rk = int(np.sum(lpg_i > lpg_i[yi])) + 1
        t1 += int(rk == 1)
        t5 += int(rk <= 5)
        ds.append(symmetric_swap_contrast(lpg_i[yi], lp_d[iid][yi], lp_g[pid][yp], lp_d[pid][yp]))
        glp.append(float(lpg_i[yi]))
        pair_ok += int(lpg_i[yi] > lpg_i[ai])
        sw += int(int(np.argmax(lpg_i)) != int(np.argmax(lp_d[iid])))
        if track_copy_anc and it["family"] == "context_anchor":
            anc_n += 1
            anc_alt_gt_tgt += int(lpg_i[ai] > lpg_i[yi])
            anc_alt_t1 += int(int(np.sum(lpg_i > lpg_i[ai])) + 1 == 1)
            anc_alt_t5 += int(int(np.sum(lpg_i > lpg_i[ai])) + 1 <= 5)
            anc_tgt_t5 += int(rk <= 5)
            anc_alt_minus_tgt.append(float(lpg_i[ai] - lpg_i[yi]))

    n = float(len(items))
    g_raw = float(net.g[0])
    out: Dict[str, Any] = {
        "top1_pct": round(100.0 * t1 / n, 4),
        "top5_pct": round(100.0 * t5 / n, 4),
        "mean_target_logp": round(float(np.mean(glp)), 4),
        "binary_pair_acc_pct": round(100.0 * pair_ok / n, 4),
        "answer_switch_rate_pct": round(100.0 * sw / n, 4),
        "delta_sym": [round(float(v), 6) for v in ds],
        "gold_target_logp": [round(float(v), 6) for v in glp],
        "learned_alpha": round(1.0 / (1.0 + float(np.exp(-g_raw))), 5),
        "learned_scale": round(float(np.exp(float(net.log_s[0]))), 5),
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


def render_chart_23(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: _load_font(s, bold=True)  # noqa: E731
    fm = _load_font(12, bold=False)
    fms = _load_font(11, bold=False)

    d.text((28, 14), "CAUSAL-RELAY-23 -- SYMMETRIC Q->S DEPTH LADDER: Qwen2.5 L12 -> SmolLM2 L{12,18,24}", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "Zero-dict W_ridge | 7.2 KB FP16 K=4 tail4 | 11,778p | lr=0.006->0.001 kl=0.5 wd=0.05 ep=8 | 5 seeds 26101..26105 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 v2 logP S18-S24 > 0.50", "H1_v2_Q12_S18_minus_S24_logp", 0.50, rep["hypotheses"]["H1"]["supported"]),
        ("H2 anc dsym S12-S24 > 1.00", "H2_ctx_anc_Q12_S12_minus_S24_dsym", 1.00, rep["hypotheses"]["H2"]["supported"]),
        ("H3 v2 logP S12-S24 > 0.50", "H3_v2_Q12_S12_minus_S24_logp", 0.50, rep["hypotheses"]["H3"]["supported"]),
        ("H4 v2 logP S18-nosnd > 2.00", "H4_v2_Q12_S18_minus_nosnd_logp", 2.00, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.5, 0.0, 2.2]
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
    d.text((42, 412), "H1/H3/H4: 32 pairs; H2: 8 exact sym pairs. Yellow = pre-registered thr.", fill=(154, 174, 216), font=fms)

    # Panel 2: Depth Ladder S24 -> S18 -> S12
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Q->S Depth Ladder: v2/OOT logP & ALT>TGT% (S24 -> S18 -> S12)", fill=(96, 165, 250), font=fb(14))
    v2s, oots, ca = rep["v2_summary_5seed"], rep["oot_summary_5seed"], rep["ctx_anc_copy_head_audit"]
    ord_arms = ("Q12_ridge_S24", "Q12_ridge_S18", "Q12_ridge_S12")
    lx0, lx1, ly0, ly1 = 846, 1148, 154, 386
    rx0, rx1 = 1220, 1502
    d.text((lx0, 118), "Target logP (higher=better)", fill=(200, 215, 240), font=fms)
    d.rectangle([lx0, ly0, lx1, ly1], outline=(48, 66, 108), width=1)
    pvals_all = [v2s[a]["mean_target_logp"]["mean"] for a in ord_arms] + [oots[a]["mean_target_logp"]["mean"] for a in ord_arms]
    pmin, pmax = min(-8.5, min(pvals_all) - 0.6), max(-1.5, max(pvals_all) + 0.6)
    mp = lambda v: ly1 - (v - pmin) / (pmax - pmin) * (ly1 - ly0)  # noqa: E731
    for gv in range(-8, -1, 2):
        if pmin <= gv <= pmax:
            yy = mp(gv)
            d.line([lx0, yy, lx1, yy], fill=(28, 40, 68), width=1)
            d.text((lx0 - 28, yy - 6), f"{gv}", fill=(154, 174, 216), font=fms)
    xs_l = [lx0 + 44, (lx0 + lx1) * 0.5, lx1 - 44]
    for xi, lbl in zip(xs_l, ("S24\n(6L)", "S18\n(12L)", "S12\n(18L)")):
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

    d.text((rx0, 118), "Bin% vs ALT>TGT% (0-100)", fill=(200, 215, 240), font=fms)
    d.rectangle([rx0, ly0, rx1, ly1], outline=(48, 66, 108), width=1)
    mq = lambda pct: ly1 - pct / 100.0 * (ly1 - ly0)  # noqa: E731
    for gv in (0, 25, 50, 75, 100):
        yy = mq(gv)
        d.line([rx0, yy, rx1, yy], fill=(28, 40, 68), width=1)
        d.text((rx0 - 32, yy - 6), f"{gv}%", fill=(154, 174, 216), font=fms)
    xs_r = [rx0 + 42, (rx0 + rx1) * 0.5, rx1 - 42]
    for xi, lbl in zip(xs_r, ("S24\n(6L)", "S18\n(12L)", "S12\n(18L)")):
        for li, ln in enumerate(lbl.split("\n")):
            d.text((xi - 14, ly1 + 8 + li * 13), ln, fill=(224, 232, 248), font=fms)
    for lbl, vals, col, dy in (
        ("ALT>T", [ca[a]["alt_gt_tgt_pct"] for a in ord_arms], (248, 113, 113), -16),
        ("v2Bin", [v2s[a]["binary_pair_acc_pct"]["mean"] for a in ord_arms], (96, 165, 250), 8),
        ("OOTBn", [oots[a]["binary_pair_acc_pct"]["mean"] for a in ord_arms], (167, 139, 250), -16),
    ):
        pts = [(x, mq(v)) for x, v in zip(xs_r, vals)]
        d.line(pts, fill=col, width=3)
        for (px, py), v in zip(pts, vals):
            d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col)
            d.text((px - 12, max(ly0 + 2, min(ly1 - 14, py + dy))), f"{v:.0f}", fill=col, font=fms)
    d.text((798, 428), "Left: green=v2 logP, yellow=OOT logP. Right: red=ALT>T, blue=v2 Bin, purple=OOT Bin.", fill=(154, 174, 216), font=fms)

    # Panel 3: Per-family delta_sym bar chart
    d.rounded_rectangle([24, 476, 756, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Per-Family delta_sym (nats): S24 vs S18 vs S12", fill=(167, 139, 250), font=fb(14))
    bar_arms = [
        ("Q12->S24", "Q12_ridge_S24", (248, 113, 113)),
        ("Q12->S18", "Q12_ridge_S18", (251, 191, 36)),
        ("Q12->S12", "Q12_ridge_S12", (52, 211, 153)),
    ]
    for si, (slbl, _, scol) in enumerate(bar_arms):
        lx = 62 + si * 210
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
    vmin, vmax = min(-2.5, min(all_fv) - 0.6), max(4.5, max(all_fv) + 0.9)
    by0, by1 = 556, 836
    my = lambda v: by1 - (v - vmin) / (vmax - vmin) * (by1 - by0)  # noqa: E731
    d.rectangle([62, by0, 738, by1], outline=(48, 66, 108), width=1)
    d.line([62, my(0), 738, my(0)], fill=(120, 145, 190), width=1)
    d.text((34, my(0) - 6), "0", fill=(154, 174, 216), font=fms)
    gw = (738 - 62) / len(f_specs)
    bw = 23
    for fi, (fl, _, _) in enumerate(f_specs):
        cx = 62 + fi * gw + gw * 0.5
        d.text((cx - 24, by1 + 10), fl, fill=(224, 232, 248), font=fms)
        for si, (_, _, scol) in enumerate(bar_arms):
            val = vals_mat[si][fi]
            x0 = cx + (si - 1.5) * (bw + 3) + 2
            y0, y1 = min(my(0), my(val)), max(my(0), my(val))
            d.rectangle([x0, y0, x0 + bw, y1], fill=scol)
            ty = y0 - 13 if val >= 0 else y1 + 2
            d.text((x0 - 2, max(by0 + 2, min(by1 - 13, ty))), f"{val:+.1f}", fill=scol, font=fms)

    # Panel 4: Summary table
    d.rounded_rectangle([780, 476, 1536, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. v2 & OOT Summary (5-Seed Mean) | ALT>T, ||dW|| & Neutral R^2", fill=(251, 191, 36), font=fb(14))
    d.text((798, 522), "Arm           v2 T1/T5   Bin   logP  d_sym   OOT T1/T5  Bin   logP  ALT>T ||dW||", fill=(154, 174, 216), font=fms)
    d.line([798, 542, 1516, 542], fill=(48, 66, 108), width=1)
    for ri, (ak, col) in enumerate((
        ("Q12_ridge_S12", (52, 211, 153)),
        ("Q12_ridge_S18", (251, 191, 36)),
        ("Q12_ridge_S24", (248, 113, 113)),
        ("nosnd_S18", (148, 163, 184)),
    )):
        y = 560 + ri * 38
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
    d.line([798, 720, 1516, 720], fill=(48, 66, 108), width=1)
    d.text((798, 734), "Zero-shot W_ridge (0 train steps, v2):", fill=(96, 165, 250), font=fms)
    for zi, (ak, zm) in enumerate(rep["zeroshot_ridge_v2"].items()):
        d.text(
            (798, 756 + zi * 22),
            f"  {ak:<13s}: T1/T5={zm['top1_pct']:4.1f}/{zm['top5_pct']:4.1f}% bin={zm['binary_pair_acc_pct']:5.1f}% logP={zm['mean_target_logp']:+5.2f} d={float(np.mean(zm['delta_sym'])):+5.2f} ALT>T={zm['ctx_anc_copy']['alt_gt_tgt_pct']:.0f}%",
            fill=(200, 215, 240),
            font=fms,
        )
    r2s = rep["design"]["neutral_ridge_r2"]
    d.text((798, 836), f"Neutral W_ridge R^2: Q12->S12 {r2s['Q12_to_S12']:.3f} | Q12->S18 {r2s['Q12_to_S18']:.3f} | Q12->S24 {r2s['Q12_to_S24']:.3f}", fill=(180, 198, 232), font=fms)
    d.text((798, 860), "Ref plain SmolLM2 blind: ALT>T 87.5% (+2.29) | v2 bin 51.6% | OOT +0.831 -5.66", fill=(154, 174, 216), font=fms)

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
    print(f"[CR23] Starting CAUSAL-RELAY-23 (sig={sig}, check_grads={args.check_grads})", flush=True)

    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    for sk in ("train_tasks", "heldout_tasks"):
        for t in v2[sk]:
            t["target_id"] = int(s_tok.encode(" " + t["target"])[0])
            t["alt_id"] = int(s_tok.encode(" " + t["alt_target"])[0])
    for t in oot["tasks"]:
        t["target_id"] = int(s_tok.encode(" " + t["target"])[0])
        t["alt_id"] = int(s_tok.encode(" " + t["alt_target"])[0])

    c11 = np.load(CR11_NPZ)
    c16 = np.load(CR16_NPZ)
    c17 = np.load(CR17_OOT_NPZ)
    c23 = np.load(CR23_NPZ)
    c23_meta = json.loads(CR23_META.read_text(encoding="utf-8"))

    tr_bnds = unpack_rx(c23, "tr", DEPTHS)
    ho_bnds = unpack_rx(c23, "ho", DEPTHS)
    oot_bnds = unpack_rx(c23, "oot", DEPTHS)
    dst_norms = {
        L: float(np.median([np.linalg.norm(b[L][t]) for b in tr_bnds for t in range(1, b[L].shape[0])]))
        for L in DEPTHS
    }
    print(f"[CR23] dst_norms={ {L: round(v, 4) for L, v in dst_norms.items()} }", flush=True)

    tr_seq = load_prefix_seqs(c11, "tr", 12)
    ho_seq = load_prefix_seqs(c11, "ho", 12)
    oot_seq = [c17["oot_L12"][i, : int(c17["oot_lens"][i])].astype(np.float32) for i in range(int(c17["oot_lens"].shape[0]))]
    mu_q = c16["mu_Q_L12"].astype(np.float32)
    c_q = float(c16["c_Q_L12"][0])
    feat_tr = prep_q12_k4(tr_seq, mu_q, c_q)
    feat_ho = prep_q12_k4(ho_seq, mu_q, c_q)
    feat_oot = prep_q12_k4(oot_seq, mu_q, c_q)

    # Normalize each frozen W_ridge base matrix to unit train median output norm
    # (matching W_orth's ~1.01 and CR-16/17's _scale_orth_to_wlex_radius convention,
    # strictly on train_tasks only with zero dictionary). Without this, raw W_ridge
    # has med||XW|| = 5.08 (S12) / 6.10 (S18) / 10.92 (S24), which suppresses the
    # LoRA update inside PrefixLoRAStitcher's RMS-normalized branch by 5x-11x
    # (caught in superseded run afd1fbc / sig=09cb9cdaee58fac9).
    X_tr_all = np.concatenate(feat_tr, axis=0)
    W_map: Dict[str, np.ndarray] = {}
    w_scale_meta: Dict[str, Dict[str, float]] = {}
    for nm, _dL, msrc, mkey in ARM_SPECS:
        mz = c23 if msrc == "cr23" else c16
        W_raw = mz[mkey].astype(np.float32)
        raw_med = float(np.median(np.linalg.norm(X_tr_all @ W_raw, axis=1)))
        W_sc = (W_raw / np.float32(raw_med + 1e-12)).astype(np.float32)
        sc_med = float(np.median(np.linalg.norm(X_tr_all @ W_sc, axis=1)))
        W_map[nm] = W_sc
        w_scale_meta[nm] = {"raw_med_xw_norm": round(raw_med, 4), "scaled_med_xw_norm": round(sc_med, 4), "raw_w_fro": round(float(np.linalg.norm(W_raw)), 4)}
        print(f"  [scale] {nm}: med||XW|| {raw_med:.3f} -> {sc_med:.4f} (||W_raw||_F={np.linalg.norm(W_raw):.2f})", flush=True)

    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    p0_tr_by_L: Dict[int, List[np.ndarray]] = {}
    for L in DEPTHS:
        p0_list = []
        for i in range(len(v2["train_tasks"])):
            h_z = splice_after_sink(tr_bnds[i][L], np.zeros((4, 576), dtype=np.float32))
            p0_list.append(np.exp(forward_prefix_batch_lps(s_eng, [h_z], L)[0]).astype(np.float32))
        p0_tr_by_L[L] = p0_list

    # 15/15 steepest-direction gradient checks across S{12,18,24}
    grad_idx = 0
    grad_checks: Dict[str, float] = {}
    for nm, dL, _msrc, _mkey in ARM_SPECS:
        net_chk = PrefixLoRAStitcher(W_map[nm], dst_norms[dL], seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        gc = verify_smol_grads_at_layer(s_eng, dL, nm, net_chk, feat_tr[grad_idx], tr_bnds[grad_idx][dL], v2["train_tasks"][grad_idx]["target_id"], p0_tr_by_L[dL][grad_idx])
        grad_checks.update(gc)
        print(f"  [grad OK] {nm} ({net_chk.n_params()}p, S{dL}..S29): {gc}", flush=True)

    if args.check_grads:
        print(f"[CR23] --check-grads PASSED ({len(grad_checks)}/{len(grad_checks)} checks < 0.01).", flush=True)
        return 0

    pm_ho = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    pm_oot = {a: b for a, b in oot["pairs"]} | {b: a for a, b in oot["pairs"]}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]
    oot_fams = [t["family"] for t in oot["tasks"]]

    # Zero-shot W_ridge diagnostics (0 training steps)
    zs_ridge: Dict[str, Any] = {}
    for nm, dL, _msrc, _mkey in ARM_SPECS:
        net_0 = PrefixLoRAStitcher(W_map[nm], dst_norms[dL], seed=0)
        p_ho0 = [net_0.forward_slots(x)[0] for x in feat_ho]
        ev0 = eval_smol_at_layer(s_eng, dL, p_ho0, v2["heldout_tasks"], pm_ho, ho_bnds, net=net_0, track_copy_anc=True)
        zs_ridge[nm] = ev0
        print(f"  [ZS {nm}] v2 T1/T5={ev0['top1_pct']:4.1f}/{ev0['top5_pct']:4.1f}% bin={ev0['binary_pair_acc_pct']:5.1f}% logP={ev0['mean_target_logp']:+.2f} d={float(np.mean(ev0['delta_sym'])):+.3f} ALT>T={ev0['ctx_anc_copy']['alt_gt_tgt_pct']:.0f}%", flush=True)

    # Zero-sender control at S18
    net_z = PrefixLoRAStitcher(W_map["Q12_ridge_S18"], dst_norms[18], seed=0)
    z_ho = [np.zeros((4, 576), dtype=np.float32) for _ in feat_ho]
    z_oot = [np.zeros((4, 576), dtype=np.float32) for _ in feat_oot]
    ev_nosnd_v2 = eval_smol_at_layer(s_eng, 18, z_ho, v2["heldout_tasks"], pm_ho, ho_bnds, net=net_z, track_copy_anc=False)
    ev_nosnd_oot = eval_smol_at_layer(s_eng, 18, z_oot, oot["tasks"], pm_oot, oot_bnds, net=net_z, track_copy_anc=False)
    ev_nosnd_v2["delta_w_fro"] = 0.0
    ev_nosnd_oot["delta_w_fro"] = 0.0
    print(f"  [nosnd_S18] v2 logP={ev_nosnd_v2['mean_target_logp']:+.2f} | OOT logP={ev_nosnd_oot['mean_target_logp']:+.2f}", flush=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    all_keys = [a[0] for a in ARM_SPECS] + ["nosnd_S18"]
    v2_res: Dict[str, List[Dict[str, Any]]] = {k: [] for k in all_keys}
    oot_res: Dict[str, List[Dict[str, Any]]] = {k: [] for k in all_keys}
    for _ in SEEDS:
        v2_res["nosnd_S18"].append(ev_nosnd_v2)
        oot_res["nosnd_S18"].append(ev_nosnd_oot)

    n_tr = len(v2["train_tasks"])
    tr_tids = [t["target_id"] for t in v2["train_tasks"]]

    for a_idx, (nm, dL, _msrc, _mkey) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        print(f"  [ARM {nm}] Q12->S{dL} lr={LORA_LR_START}->{LORA_LR_END} kl={KL_BETA} wd={LORA_WD} ep={FIXED_EPOCHS}", flush=True)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") == sig:
                    v2_res[nm].append(ck["v2"])
                    oot_res[nm].append(ck["oot"])
                    print(f"    s={sd}: [CACHED] v2 d={np.mean(ck['v2']['delta_sym']):+.3f} OOT d={np.mean(ck['oot']['delta_sym']):+.3f}", flush=True)
                    continue

            net = PrefixLoRAStitcher(W_map[nm], dst_norms[dL], seed=derive_stream_seed(sd, 13100 + a_idx * 10))
            rng_tr = derive_stream_rng(sd, 13200 + a_idx * 10)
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
                    _, _, dh_ps = partial_fwd_bwd_prefix_batch_kl(s_eng, h_list, k_lens, dL, btids, bp0, KL_BETA)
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
            ev_v2 = eval_smol_at_layer(s_eng, dL, p_ho, v2["heldout_tasks"], pm_ho, ho_bnds, net=net, track_copy_anc=True)
            ev_oot = eval_smol_at_layer(s_eng, dL, p_oot, oot["tasks"], pm_oot, oot_bnds, net=net, track_copy_anc=False)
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
                "n_params": 0 if nm == "nosnd_S18" else 11778,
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
    neg_idx = [i for i, f in enumerate(ho_fams) if f == "neg_polarity"]
    anc_fams = ["context_anchor"] * len(anc_idx)
    neg_fams = ["neg_polarity"] * len(neg_idx)

    aggs: Dict[str, Any] = {
        "H1_v2_Q12_S18_minus_S24_logp": mat_agg(vm_lp["Q12_ridge_S18"] - vm_lp["Q12_ridge_S24"], ho_fams, FAMILIES, 0),
        "H2_ctx_anc_Q12_S12_minus_S24_dsym": mat_agg((vm_ds["Q12_ridge_S12"] - vm_ds["Q12_ridge_S24"])[:, anc_idx], anc_fams, ["context_anchor"], 1),
        "H3_v2_Q12_S12_minus_S24_logp": mat_agg(vm_lp["Q12_ridge_S12"] - vm_lp["Q12_ridge_S24"], ho_fams, FAMILIES, 2),
        "H4_v2_Q12_S18_minus_nosnd_logp": mat_agg(vm_lp["Q12_ridge_S18"] - vm_lp["nosnd_S18"], ho_fams, FAMILIES, 3),
        "EXP_v2_Q12_S18_minus_S12_logp": mat_agg(vm_lp["Q12_ridge_S18"] - vm_lp["Q12_ridge_S12"], ho_fams, FAMILIES, 10),
        "EXP_v2_Q12_S18_minus_S24_dsym": mat_agg(vm_ds["Q12_ridge_S18"] - vm_ds["Q12_ridge_S24"], ho_fams, FAMILIES, 11),
        "EXP_v2_Q12_S12_minus_S24_dsym": mat_agg(vm_ds["Q12_ridge_S12"] - vm_ds["Q12_ridge_S24"], ho_fams, FAMILIES, 12),
        "EXP_oot_Q12_S18_minus_S12_logp": mat_agg(om_lp["Q12_ridge_S18"] - om_lp["Q12_ridge_S12"], oot_fams, OOT_FAMILIES, 13),
        "EXP_oot_Q12_S18_minus_S24_logp": mat_agg(om_lp["Q12_ridge_S18"] - om_lp["Q12_ridge_S24"], oot_fams, OOT_FAMILIES, 14),
        "EXP_oot_Q12_S18_minus_S24_dsym": mat_agg(om_ds["Q12_ridge_S18"] - om_ds["Q12_ridge_S24"], oot_fams, OOT_FAMILIES, 15),
        "EXP_oot_Q12_S12_minus_S24_dsym": mat_agg(om_ds["Q12_ridge_S12"] - om_ds["Q12_ridge_S24"], oot_fams, OOT_FAMILIES, 16),
        "EXP_ctx_anc_Q12_S18_minus_S24_dsym": mat_agg((vm_ds["Q12_ridge_S18"] - vm_ds["Q12_ridge_S24"])[:, anc_idx], anc_fams, ["context_anchor"], 17),
        "EXP_neg_pol_Q12_S12_minus_S24_dsym": mat_agg((vm_ds["Q12_ridge_S12"] - vm_ds["Q12_ridge_S24"])[:, neg_idx], neg_fams, ["neg_polarity"], 18),
    }
    for hi_o, ak in enumerate(("Q12_ridge_S12", "Q12_ridge_S18", "Q12_ridge_S24")):
        aggs[f"EXP_v2_{ak}_dsym"] = mat_agg(vm_ds[ak], ho_fams, FAMILIES, 30 + hi_o)
        aggs[f"EXP_oot_{ak}_dsym"] = mat_agg(om_ds[ak], oot_fams, OOT_FAMILIES, 40 + hi_o)

    ho_pair_ids = [tuple(sorted((t["id"], pm_ho[t["id"]]))) for t in v2["heldout_tasks"]]
    anc_pair_ids = [ho_pair_ids[i] for i in anc_idx]
    pair_specs = {
        "H1_v2_Q12_S18_minus_S24_logp": (False, ho_pair_ids, ho_fams),
        "H2_ctx_anc_Q12_S12_minus_S24_dsym": (True, anc_pair_ids, anc_fams),
        "H3_v2_Q12_S12_minus_S24_logp": (False, ho_pair_ids, ho_fams),
        "H4_v2_Q12_S18_minus_nosnd_logp": (False, ho_pair_ids, ho_fams),
    }
    h_keys = [
        "H1_v2_Q12_S18_minus_S24_logp",
        "H2_ctx_anc_Q12_S12_minus_S24_dsym",
        "H3_v2_Q12_S12_minus_S24_logp",
        "H4_v2_Q12_S18_minus_nosnd_logp",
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

    out_png = ASSETS_DIR / "causal_relay_23_qs_depth_ladder.png"
    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/23.0",
        "study_id": "CAUSAL-RELAY-23",
        "direction": "Symmetric Q->S cross-family depth ladder: Qwen2.5 L12 K=4 tail4 (W_ridge) -> SmolLM2 L{12,18,24}",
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
            "prefix_fp16_bytes_K4_Q": 4 * 896 * 2,
            "thresholds_nats": THRESHOLDS,
            "neutral_ridge_r2": {
                "Q12_to_S12": round(float(c23_meta["maps"]["Q12_to_S12"]["ridge_val_r2_centered"]), 5),
                "Q12_to_S18": round(float(c23_meta["maps"]["Q12_to_S18"]["ridge_val_r2_centered"]), 5),
                "Q12_to_S24": 0.54618,
            },
            "maps_meta": c23_meta["maps"],
            "w_ridge_train_scaling": w_scale_meta,
            "grad_checks": grad_checks,
        },
        "ctx_anc_copy_head_audit": {ak: mean_copy(v2_res[ak]) for ak in ("Q12_ridge_S12", "Q12_ridge_S18", "Q12_ridge_S24")},
        "zeroshot_ridge_v2": zs_ridge,
        "v2_summary_5seed": summarize(v2_res),
        "oot_summary_5seed": summarize(oot_res),
        "aggregates": aggs,
        "hypotheses": hypotheses,
        "figure_path": "assets/causal_relay_23_qs_depth_ladder.png",
    }
    out_json = BENCH_DIR / "causal_relay_23_report.json"
    write_strict_json(out_json, rep)
    fig_sha: str | None = None
    try:
        fig_sha = render_chart_23(rep, out_png)
        rep["figure_sha256"] = fig_sha
        write_strict_json(out_json, rep)
    except Exception as exc:  # pragma: no cover - defensive fallback
        print(f"[CR23] WARNING: chart rendering failed ({exc}); report JSON already saved.", flush=True)

    print(f"\n[CR23] DONE in {rep['runtime_seconds']:.1f}s -> {out_json}", flush=True)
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
