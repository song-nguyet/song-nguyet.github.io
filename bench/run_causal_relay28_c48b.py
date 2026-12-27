#!/usr/bin/env python3
"""CAUSAL-RELAY-28 (C51 / C48b): Fixed `v0.3` matched-budget `K=4` vs `4xK1` dev pilot.

DEVELOPMENT-ONLY DIAGNOSTIC PILOT (`not_for_confirmatory_evaluation: true`), NOT a confirmatory
freeze of `DRAFT-K4-BUDGET` (reuses exposed `v0.3` templates, `overlap_v03=28`, F=2 families).

Isolates both confounds found in C48 (`CAUSAL-RELAY-25`, 0/4 null):
  1. Keeps ONLY the 2 `B0`-solvable families (`set_intersection`, `injective_assignment`).
  2. Uses a shared codebook `A/B/C/D` across train (`t0, t1`, 64 pairs / 128 items) and val
     (`t2, t3`, 32 pairs / 64 items) with disjoint templates & person IDs.
  3. Compares full-prompt 4-chunk means (`K4_chunks`) vs 4x repeated global prompt mean
     (`K1_mean_repeat4`) — exact same 100% token coverage, 4,608 B FP16, 4 rx positions,
     11,778 params — plus `K1_mean_single` (1,152 B), `K4_tail4` (codebook-only control vs C48),
     `K4_shuffle` (reversed chunk order `[3,2,1,0]`), and `nosnd_Q14` (0 train steps).

Pre-registered pilot hypotheses (`SmolLM2 L18 -> Qwen2.5 L14`, zero-dict neutral `W_orth`,
single train-only `med||XW||=1.0000` scale from `K4_chunks`, `kl_beta=0.50, wd=0.05,
lr=0.006->0.001, ep=8`, 5 fresh seeds `31101..31105`, directional `greater`, Holm-adjusted
pair-level sign-flip `p < 0.05`, 10k stratified pair bootstrap, >=4/5 positive seeds):
  - H1 (Primary matched-budget, 32 pairs): `d_sym(K4_chunks - K1_mean_repeat4) > +0.15 nats`
  - H2 (Slot-order sensitivity, 32 pairs):   `d_sym(K4_chunks - K4_shuffle)      > +0.10 nats`
  - H3 (Causal necessity vs nosnd, 32 pairs):`logP(K4_chunks - nosnd_Q14)        > +1.00 nats`
  - H4 (Chunks vs question-tail, 32 pairs):  `d_sym(K4_chunks - K4_tail4)        > +0.15 nats`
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
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"
ASSETS_DIR = HUB_ROOT / "assets"
POOL_PATH = BENCH_DIR / "dev" / "causal_relay_c48b_shared_pool.json"
EXPECTED_POOL_FILE_SHA = "c85dd7756de7ce455d525942668894421426c94c0e1ab0e916d4ac17e30f3664"
EXPECTED_POOL_CANON_SHA = "6ac835b119413b8a3ba9023a353780d52b991a8325fb2c37e58c2b2bad88e46f"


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
from run_causal_relay02 import QWEN_DIR, TMP_ROOT  # noqa: E402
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
from run_causal_relay19_depth_restoration import eval_at_layer  # noqa: E402
from run_causal_relay22_sq_sweetspot import _load_font, _pair_avg  # noqa: E402

CR24_NPZ = TMP_ROOT / "causal_relay_24_cache" / "sq_fine_grid_and_maps.npz"
CR24_META = TMP_ROOT / "causal_relay_24_cache" / "meta.json"
CR28_NPZ = TMP_ROOT / "causal_relay_28_cache" / "c48b_shared_pool.npz"
CR28_META = TMP_ROOT / "causal_relay_28_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_28_ckpt"

DST_LAYER = 14
SEEDS = [31101, 31102, 31103, 31104, 31105]
THRESHOLDS = {"H1": 0.15, "H2": 0.10, "H3": 1.00, "H4": 0.15}
C48B_FAMILIES = ("set_intersection", "injective_assignment")
TRAIN_ARMS = ("K4_chunks", "K1_mean_repeat4", "K1_mean_single", "K4_tail4")
ALL_KEYS = ("K4_chunks", "K1_mean_repeat4", "K1_mean_single", "K4_tail4", "K4_shuffle", "nosnd_Q14")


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


def verify_arm_grads_at_layer_c48b(
    q_eng: QwenReceiverEngine,
    dst_layer: int,
    label: str,
    net: PrefixLoRAStitcher,
    x_k4: np.ndarray,
    h_rx: np.ndarray,
    tid: int,
    p0: np.ndarray,
) -> Dict[str, float]:
    """C51 FD gradient check: same protocol/tolerance as relay19, calibrated g/log_s steps.

    On the C48b shared-codebook chunks loss the shared 2e-2 steps are dominated by curvature:
    log_s rel 0.0201 at 2e-2 vs 0.0051 at 5e-3; g 0.0159 at 2e-2 vs 0.0012 at 5e-3; dh_prefix
    (K1_mean_single) 0.0112 at 2e-2 vs 0.0027 at 1e-2, while <=1e-3 falls into float32 noise.
    A/B keep the shared 5e-2 step; dh_prefix uses 1e-2 and g/log_s use 5e-3.
    """
    p_s, cache = net.forward_slots(x_k4)
    h_sp = splice_after_sink(h_rx, p_s)
    _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [h_sp], [int(p_s.shape[0])], dst_layer, [tid], [p0], KL_BETA)
    grads = net.backward_slots(dh_ps[0], cache)

    out: Dict[str, float] = {}
    u_dh = (dh_ps[0] / (np.linalg.norm(dh_ps[0]) + 1e-12)).astype(np.float32)
    eps_dh = np.float32(1e-2)
    lp_p, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, p_s + eps_dh * u_dh)], [int(p_s.shape[0])], dst_layer, [tid], [p0], KL_BETA)
    lp_m, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, p_s - eps_dh * u_dh)], [int(p_s.shape[0])], dst_layer, [tid], [p0], KL_BETA)
    fd_dh = (lp_p[0] - lp_m[0]) / (2.0 * float(eps_dh))
    an_dh = float(np.sum(dh_ps[0] * u_dh))
    rel_dh = abs(fd_dh - an_dh) / max(1e-4, abs(fd_dh) + abs(an_dh))
    out[f"{label}_dh_prefix_rel"] = round(rel_dh, 6)
    assert rel_dh < 0.01, f"{label}_dh_prefix failed: ana={an_dh:.6f} fd={fd_dh:.6f} rel={rel_dh:.6f}"

    for pname, eps_p in (("A", 5e-2), ("B", 5e-2), ("g", 5e-3), ("log_s", 5e-3)):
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


def _make_views(ch4: np.ndarray, m1: np.ndarray, t4: np.ndarray, mu_s: np.ndarray, c_s: float) -> Dict[str, List[np.ndarray]]:
    norm = lambda x: ((x - mu_s[None, None, :]) / np.float32(c_s)).astype(np.float32)  # noqa: E731
    ch_n, m1_n, t4_n = norm(ch4), norm(m1), norm(t4)
    return {
        "K4_chunks": [ch_n[i] for i in range(ch_n.shape[0])],
        "K1_mean_repeat4": [np.repeat(m1_n[i], 4, axis=0) for i in range(m1_n.shape[0])],
        "K1_mean_single": [m1_n[i] for i in range(m1_n.shape[0])],
        "K4_tail4": [t4_n[i] for i in range(t4_n.shape[0])],
        "K4_shuffle": [ch_n[i, ::-1, :].copy() for i in range(ch_n.shape[0])],
    }


def _stratified_boot_c48b(item_effects: Sequence[float], item_families: Sequence[str], effect_index: int, n_resamples: int = 10_000, seed_root: int = 20261226) -> Dict[str, Any]:
    eff = np.asarray(item_effects, dtype=np.float64)
    groups = {fam: eff[[i for i, f in enumerate(item_families) if f == fam]] for fam in C48B_FAMILIES if any(f == fam for f in item_families)}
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


def render_chart_28(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: _load_font(s, bold=True)  # noqa: E731
    fm = _load_font(12, bold=False)
    fms = _load_font(11, bold=False)

    d.text((28, 14), "CAUSAL-RELAY-28 (C48b) -- SHARED CODEBOOK 2-FAMILY PILOT: K4_chunks vs 4xK1_mean & K4_tail4", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "DEVELOPMENT-ONLY PILOT (not confirmatory) | S18->Q14 W_orth | A-D shared, t0/t1 vs t2/t3 | 4,608B matched | 5 seeds 31101..31105 | Ext repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Pilot Hypotheses (nats, 32 val pairs): 95% t-CI vs Thr", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 dsym K4ch - K1rep4 > 0.15", "H1_K4ch_minus_K1rep4_dsym", 0.15, rep["hypotheses"]["H1"]["supported"]),
        ("H2 dsym K4ch - K4shuf > 0.10", "H2_K4ch_minus_K4shuf_dsym", 0.10, rep["hypotheses"]["H2"]["supported"]),
        ("H3 logP K4ch - nosnd > 1.00", "H3_K4ch_minus_nosnd_logp", 1.00, rep["hypotheses"]["H3"]["supported"]),
        ("H4 dsym K4ch - K4tail4 > 0.15", "H4_K4ch_minus_K4tail4_dsym", 0.15, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.5, 0.0, 1.2]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.3, max(all_v) + 0.5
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
        if mx(ci["high"]) > px1 - 245:
            tx = px0 + 4
            ty = y + 12
        else:
            tx = int(mx(max(ci["high"], thr))) + 10
            ty = y - 9
        d.rectangle([tx - 3, ty - 1, tx + len(txt) * 7, ty + 14], fill=(12, 19, 36))
        d.text((tx, ty), txt, fill=col, font=fms)
    d.text((42, 424), "Yellow = pre-reg pilot thr. H1 matches 100% token cov, 4,608B, 4 pos, 11,778p.", fill=(143, 165, 212), font=fms)

    # Panel 2: d_sym & Binary Acc vs B0
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Validation delta_sym (nats) & Binary Acc (%) vs B0", fill=(96, 165, 250), font=fb(14))
    arm_cols = [
        ("K4_chunks", (52, 211, 153)),
        ("K1_mean_repeat4", (251, 191, 36)),
        ("K1_mean_single", (167, 139, 250)),
        ("K4_tail4", (96, 165, 250)),
        ("K4_shuffle", (248, 113, 113)),
        ("nosnd_Q14", (120, 134, 160)),
    ]
    short_lbl = {"K4_chunks": "K4ch", "K1_mean_repeat4": "K1r4", "K1_mean_single": "K1x1", "K4_tail4": "tail4", "K4_shuffle": "shuf", "nosnd_Q14": "nosnd"}
    vs = rep["val_summary_5seed"]
    b0 = rep["b0_plain_text_val"]
    ds_vals = [vs[a]["delta_sym_mean"]["mean"] for a, _ in arm_cols] + [0.0, 0.5]
    dmin, dmax = min(ds_vals) - 0.2, max(ds_vals) + 0.35
    by0, by1 = 140, 390
    my = lambda v: by1 - (v - dmin) / (dmax - dmin) * (by1 - by0)  # noqa: E731
    d.rectangle([812, by0, 1148, by1], outline=(48, 66, 108), width=1)
    d.line([812, my(0), 1148, my(0)], fill=(120, 140, 175), width=1)
    for i, (ak, col) in enumerate(arm_cols):
        val = vs[ak]["delta_sym_mean"]["mean"]
        x0 = 824 + i * 52
        yt, yb = min(my(val), my(0)), max(my(val), my(0))
        d.rectangle([x0, yt, x0 + 36, yb], fill=col)
        d.text((x0 + 2, by1 + 6), short_lbl[ak], fill=(200, 212, 236), font=fms)
        d.text((x0 - 3, max(by0 + 2, yt - 14) if val >= 0 else min(by1 - 12, yb + 2)), f"{val:+.2f}", fill=col, font=fms)
    d.text((812, 116), "delta_sym (nats)", fill=(200, 212, 236), font=fm)

    rx0, rx1 = 1184, 1516
    d.rectangle([rx0, by0, rx1, by1], outline=(48, 66, 108), width=1)
    my_b = lambda v: by1 - v / 100.0 * (by1 - by0)  # noqa: E731
    d.line([rx0, my_b(50), rx1, my_b(50)], fill=(90, 110, 145), width=1)
    qb = b0["qwen25_05b"]["binary_pair_acc_pct"]
    sb = b0["smollm2_135m"]["binary_pair_acc_pct"]
    d.line([rx0, my_b(qb), rx1, my_b(qb)], fill=(96, 165, 250), width=2)
    d.line([rx0, my_b(sb), rx1, my_b(sb)], fill=(244, 114, 182), width=2)
    d.text((rx0 + 4, my_b(sb) - 16), f"Smol B0 {sb:.0f}% | Qwen B0 {qb:.0f}%", fill=(244, 114, 182), font=fms)
    for i, (ak, col) in enumerate(arm_cols):
        val = vs[ak]["binary_pair_acc_pct"]["mean"]
        x0 = rx0 + 10 + i * 52
        d.rectangle([x0, my_b(val), x0 + 36, by1], fill=col)
        d.text((x0 + 2, by1 + 6), short_lbl[ak], fill=(200, 212, 236), font=fms)
        d.text((x0 + 2, min(by1 - 14, my_b(val) + 3)), f"{val:.0f}%", fill=(10, 15, 28), font=fms)
    d.text((rx0, 116), "Binary Pair Acc (%)", fill=(200, 212, 236), font=fm)

    # Panel 3: Per-family delta_sym (2 families)
    d.rounded_rectangle([24, 480, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 494), "3. Per-Family delta_sym (F=2 descriptive only)", fill=(251, 191, 36), font=fb(14))
    pf_arms = arm_cols[:5]
    vals_all = [0.0]
    for ak, _ in pf_arms:
        vals_all += [aggs[f"EXP_{ak}_dsym"]["per_family_means"][f] for f in C48B_FAMILIES]
    vmin, vmax = min(vals_all) - 0.25, max(vals_all) + 0.4
    fx0, fx1, fy0, fy1 = 64, 730, 560, 822
    mfy = lambda v: fy1 - (v - vmin) / (vmax - vmin) * (fy1 - fy0)  # noqa: E731
    d.rectangle([fx0, fy0, fx1, fy1], outline=(48, 66, 108), width=1)
    d.line([fx0, mfy(0), fx1, mfy(0)], fill=(120, 140, 175), width=1)
    for lx, (ak, col) in enumerate(pf_arms):
        d.rectangle([48 + lx * 138, 526, 60 + lx * 138, 538], fill=col)
        d.text((66 + lx * 138, 525), short_lbl[ak], fill=(210, 220, 240), font=fms)
    gw = (fx1 - fx0) / 2
    for fi, fam in enumerate(C48B_FAMILIES):
        cx = fx0 + fi * gw + 42
        for ai, (ak, col) in enumerate(pf_arms):
            val = aggs[f"EXP_{ak}_dsym"]["per_family_means"][fam]
            bx = cx + ai * 50
            yt, yb = min(mfy(val), mfy(0)), max(mfy(val), mfy(0))
            d.rectangle([bx, yt, bx + 40, yb], fill=col)
            d.text((bx, max(fy0 + 2, yt - 14) if val >= 0 else min(fy1 - 12, yb + 2)), f"{val:+.2f}", fill=col, font=fms)
        d.text((cx + 55, fy1 + 10), fam, fill=(210, 220, 240), font=fm)

    # Panel 4: Summary table
    d.rounded_rectangle([780, 480, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 494), "4. Summary (5-Seed Mean) & Comparison Notes", fill=(192, 132, 252), font=fb(14))
    d.text((798, 530), f"{'Arm':16s} {'T1/T5':>11s} {'Bin%':>6s} {'logP':>7s} {'d_sym':>7s} {'||dW||':>6s} {'Bytes':>6s}", fill=(143, 165, 212), font=fms)
    d.line([798, 548, 1510, 548], fill=(48, 66, 108), width=1)
    by_map = {"K4_chunks": "4608B", "K1_mean_repeat4": "4608B", "K1_mean_single": "1152B", "K4_tail4": "4608B", "K4_shuffle": "4608B", "nosnd_Q14": "0B"}
    for i, (ak, col) in enumerate(arm_cols):
        r = vs[ak]
        ln = f"{ak:16s} {r['top1_pct']['mean']:4.1f}/{r['top5_pct']['mean']:4.1f}% {r['binary_pair_acc_pct']['mean']:5.1f}% {r['mean_target_logp']['mean']:+6.2f} {r['delta_sym_mean']['mean']:+6.3f} {r['delta_w_fro']['mean']:5.2f} {by_map[ak]:>6s}"
        d.text((798, 558 + i * 26), ln, fill=col, font=fms)
    d.line([798, 720, 1510, 720], fill=(48, 66, 108), width=1)
    h1_fam = rep["exploratory"]["H1_family_means"]
    k1s = aggs["EXP_K4ch_minus_K1single_dsym"]["seed_t_ci95"]
    lines = [
        f"EXP K4ch - K1_single: {k1s['mean']:+.3f} [{k1s['low']:+.2f}, {k1s['high']:+.2f}] nats",
        f"H1 family means (F=2 desc.): set_int={h1_fam['set_intersection']:+.3f}, inj_asg={h1_fam['injective_assignment']:+.3f}",
        f"SmolLM2 B0 val: T1/T5={b0['smollm2_135m']['top1_pct']:.1f}/{b0['smollm2_135m']['top5_pct']:.1f}% bin={b0['smollm2_135m']['binary_pair_acc_pct']:.1f}% logP={b0['smollm2_135m']['mean_target_logp']:+.2f}",
        f"Qwen2.5 B0 val: T1/T5={b0['qwen25_05b']['top1_pct']:.1f}/{b0['qwen25_05b']['top5_pct']:.1f}% bin={b0['qwen25_05b']['binary_pair_acc_pct']:.1f}% logP={b0['qwen25_05b']['mean_target_logp']:+.2f}",
        f"Neutral R^2 S18->Q14 orth={rep['design']['neutral_r2_S18_to_Q14_orth']:.4f} | overlap_v03=28 prompts",
        "NOTE: Exposed dev-only C48b pilot. Not confirmatory DRAFT-K4-BUDGET.",
    ]
    for i, ln in enumerate(lines):
        d.text((798, 734 + i * 24), ln, fill=(210, 222, 244), font=fms)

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
    print(f"[CR28] Starting CAUSAL-RELAY-28 C48b shared-codebook pilot (sig={sig}, check_grads={args.check_grads})", flush=True)

    assert file_sha256(POOL_PATH) == EXPECTED_POOL_FILE_SHA
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    assert pool["canonical_sha256"] == EXPECTED_POOL_CANON_SHA
    tr_items = [t for t in pool["tasks"] if t["split"] == "development_train"]
    va_items = [t for t in pool["tasks"] if t["split"] == "development_validation"]

    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    for it in tr_items + va_items:
        t_ids = q_tok.encode(" " + it["target"])
        a_ids = q_tok.encode(" " + it["alt_target"])
        assert len(t_ids) == 1 and len(a_ids) == 1
        it["target_id"] = int(t_ids[0])
        it["alt_id"] = int(a_ids[0])

    c24 = np.load(CR24_NPZ)
    c24_meta = json.loads(CR24_META.read_text(encoding="utf-8"))
    c28 = np.load(CR28_NPZ)
    c28_meta = json.loads(CR28_META.read_text(encoding="utf-8"))

    tr_bnds = _unpack_bounds(c28, "tr", (DST_LAYER,))
    va_bnds = _unpack_bounds(c28, "va", (DST_LAYER,))
    dst_norm = float(np.median([np.linalg.norm(b[DST_LAYER][t]) for b in tr_bnds for t in range(1, b[DST_LAYER].shape[0])]))
    print(f"[CR28] dst_norm Q{DST_LAYER}={dst_norm:.4f}", flush=True)

    mu_s = c24["mu_S_L18"].astype(np.float32)
    c_s = float(c24["c_S_L18"][0])
    tr_views = _make_views(c28["tr_chunks4"].astype(np.float32), c28["tr_mean1"].astype(np.float32), c28["tr_tail4"].astype(np.float32), mu_s, c_s)
    va_views = _make_views(c28["va_chunks4"].astype(np.float32), c28["va_mean1"].astype(np.float32), c28["va_tail4"].astype(np.float32), mu_s, c_s)

    W_raw = c24["W_orth_S18_to_Q14"].astype(np.float32)
    X_tr_ch = np.concatenate(tr_views["K4_chunks"], axis=0)
    raw_med = float(np.median(np.linalg.norm(X_tr_ch @ W_raw, axis=1)))
    W_sc = (W_raw / np.float32(raw_med + 1e-12)).astype(np.float32)
    sc_med = float(np.median(np.linalg.norm(X_tr_ch @ W_sc, axis=1)))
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
        klen = 1 if nm == "K1_mean_single" else 4
        net_chk = PrefixLoRAStitcher(W_sc, dst_norm, seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        gc = verify_arm_grads_at_layer_c48b(q_eng, DST_LAYER, nm, net_chk, tr_views[nm][1], tr_bnds[1][DST_LAYER], tr_items[1]["target_id"], p0_tr[klen][1])
        grad_checks.update(gc)
        print(f"  [grad OK] {nm} ({net_chk.n_params()}p, K={klen}): {gc}", flush=True)

    if args.check_grads:
        print(f"[CR28] --check-grads PASSED ({len(grad_checks)}/{len(grad_checks)} checks < 0.01).", flush=True)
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
        klen = 1 if nm == "K1_mean_single" else 4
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
                    if nm == "K4_chunks":
                        res["K4_shuffle"].append(ck["val_shuffle"])
                    print(f"    s={sd}: [CACHED] val d={np.mean(ck['val']['delta_sym']):+.3f}", flush=True)
                    continue

            net = PrefixLoRAStitcher(W_sc, dst_norm, seed=derive_stream_seed(sd, 16100 + a_idx * 10))
            rng_tr = derive_stream_rng(sd, 16200 + a_idx * 10)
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
            if nm == "K4_chunks":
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
                "wire_bytes_fp16": 0 if nm == "nosnd_Q14" else (1152 if nm == "K1_mean_single" else 4608),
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
        pf = {fam: round(float(np.mean([item_eff[i] for i, f in enumerate(va_fams) if f == fam])), 6) for fam in C48B_FAMILIES}
        return {
            "seed_means": seed_means,
            "seed_t_ci95": student_t_ci95(seed_means),
            "item_bootstrap_ci95": _stratified_boot_c48b(item_eff, list(va_fams), h_idx),
            "per_family_means": pf,
            "positive_seeds": int(sum(1 for v in seed_means if v > 0.0)),
            "_item_eff": item_eff,
        }

    vm_ds = {k: np.asarray([r["delta_sym"] for r in res[k]], dtype=np.float64) for k in ALL_KEYS}
    vm_lp = {k: np.asarray([r["gold_target_logp"] for r in res[k]], dtype=np.float64) for k in ALL_KEYS}

    aggs: Dict[str, Any] = {
        "H1_K4ch_minus_K1rep4_dsym": mat_agg(vm_ds["K4_chunks"] - vm_ds["K1_mean_repeat4"], 0),
        "H2_K4ch_minus_K4shuf_dsym": mat_agg(vm_ds["K4_chunks"] - vm_ds["K4_shuffle"], 1),
        "H3_K4ch_minus_nosnd_logp": mat_agg(vm_lp["K4_chunks"] - vm_lp["nosnd_Q14"], 2),
        "H4_K4ch_minus_K4tail4_dsym": mat_agg(vm_ds["K4_chunks"] - vm_ds["K4_tail4"], 3),
        "EXP_K4ch_minus_K1single_dsym": mat_agg(vm_ds["K4_chunks"] - vm_ds["K1_mean_single"], 10),
        "EXP_K4tail4_minus_nosnd_logp": mat_agg(vm_lp["K4_tail4"] - vm_lp["nosnd_Q14"], 11),
    }
    for hi_o, ak in enumerate(ALL_KEYS):
        aggs[f"EXP_{ak}_dsym"] = mat_agg(vm_ds[ak], 20 + hi_o)

    pair_specs = {
        "H1_K4ch_minus_K1rep4_dsym": True,
        "H2_K4ch_minus_K4shuf_dsym": True,
        "H3_K4ch_minus_nosnd_logp": False,
        "H4_K4ch_minus_K4tail4_dsym": True,
    }
    h_keys = ["H1_K4ch_minus_K1rep4_dsym", "H2_K4ch_minus_K4shuf_dsym", "H3_K4ch_minus_nosnd_logp", "H4_K4ch_minus_K4tail4_dsym"]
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

    h1_fam_means = dict(aggs["H1_K4ch_minus_K1rep4_dsym"]["per_family_means"])
    for d_ag in aggs.values():
        d_ag.pop("_item_eff", None)

    out_png = ASSETS_DIR / "causal_relay_28_c48b_shared_pilot.png"
    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/28.0",
        "study_id": "CAUSAL-RELAY-28",
        "draft_slug": "DRAFT-K4-BUDGET-DEV-PILOT-C48B",
        "not_for_confirmatory_evaluation": True,
        "direction": "C48b dev pilot (shared A-D, 2 B0-solvable families): SmolLM2 L18 -> Qwen2.5 L14 K4_chunks vs 4xK1_mean",
        "run_signature": sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "internal_dev_pilot_self_reported",
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "design": {
            "pool_file_sha256": EXPECTED_POOL_FILE_SHA,
            "pool_canonical_sha256": EXPECTED_POOL_CANON_SHA,
            "overlap_with_v03_prompts": int(pool["split_policy"]["overlap_with_v03_prompts"]),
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
        "b0_plain_text_val": c28_meta["b0_plain_text_val"],
        "val_summary_5seed": summarize(res),
        "exploratory": {"H1_family_means": h1_fam_means, "note": "F=2 families is descriptive only (no family-level t-CI claimed)."},
        "aggregates": aggs,
        "hypotheses": hypotheses,
        "figure_path": "assets/causal_relay_28_c48b_shared_pilot.png",
    }
    out_json = BENCH_DIR / "causal_relay_28_report.json"
    write_strict_json(out_json, rep)
    fig_sha: str | None = None
    try:
        fig_sha = render_chart_28(rep, out_png)
        rep["figure_sha256"] = fig_sha
        write_strict_json(out_json, rep)
    except Exception as exc:
        print(f"[CR28] WARNING: chart rendering failed ({exc}); report JSON already saved.", flush=True)

    print(f"\n[CR28] DONE in {rep['runtime_seconds']:.1f}s -> {out_json}", flush=True)
    for hname, hk in zip(("H1", "H2", "H3", "H4"), h_keys):
        a = aggs[hk]
        ci = a["seed_t_ci95"]
        h = hypotheses[hname]
        print(
            f"  {hname} ({hk}): {ci['mean']:+.4f} t=[{ci['low']:+.4f},{ci['high']:+.4f}] "
            f"({a['positive_seeds']}/5, pair Holm p={a['pair_level_holm_p_value']:.5f}) -> {'PASS' if h['supported'] else 'FAIL'} {h['failed_criteria']}",
            flush=True,
        )
    print(f"  EXP K4ch - K1_single: {aggs['EXP_K4ch_minus_K1single_dsym']['seed_t_ci95']}", flush=True)
    print(f"  H1 family means (F=2 desc.): {h1_fam_means}", flush=True)
    print(f"  figure_sha256={fig_sha}", flush=True)
    print(f"  report_sha256={file_sha256(out_json)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
