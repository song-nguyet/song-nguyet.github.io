#!/usr/bin/env python3
"""CAUSAL-RELAY-32 (C55): First 3-Family Zero-Text 2-Hop Causal Relay Chain
(`Pythia-70M GPT-NeoX L4 -> 4L Qwen2.5-0.5B [L14..L17] -> 6L SmolLM2-135M L24`).

Traverses THREE genuinely distinct Transformer architecture families in sequence (`GPT-NeoX
70M -> Qwen2 494M -> Llama 135M`) with ZERO intermediate text decoding, ZERO question tokens
at the intermediate hop, and ZERO shared BPE dictionary (`relay-neutral-align-v1` byte-span maps,
train-only `med||XW||=1.0000`, `4.0 KB` Hop-1 / `7.2 KB` Hop-2 FP16 `K=4 tail4`, `kl_beta=0.50,
wd=0.05, lr=0.006->0.001, ep=8`, 5 fresh seeds `35101..35105`).

PARITY DISCLOSURE: `pytorch_reference_parity_verified: false` (PyTorch/Transformers/Safetensors
absent on Android Termux; pinned manifest at `bench/dev/pythia70m_checkpoint_manifest.json`).

Arms (`SmolLM2-135M L24` receiver, `6L` remaining):
  * `P4_2hop_Q14_18_S24` (`11,778`p): Full 3-family zero-text 2-hop chain (`Pythia L4` ->
    `W_ridge_P4_to_Q14` -> `4` real frozen `Qwen2.5` layers `[L14..L17]` -> `W_ridge_Q18_to_S24`)
  * `P4_2hop_lin896_S24` (`11,778`p): Rank-896 pure-linear 2-hop control (`Pythia L4` ->
    `W_ridge_P4_to_Q14` -> `0` Qwen layers -> `W_ridge_Q14_to_S24`, matched `11,778`p!)
  * `P4_2hop_orth_Q14_18_S24` (`11,778`p): Hop-1 orthogonal Procrustes anisotropy propagation test
    (`Pythia L4` -> `s_orth * W_orth_P4_to_Q14` -> `4L Qwen2.5 [L14..L17]` -> `W_ridge_Q18_to_S24`)
  * `P4_1hop_ridge_S24` (`8,706`p): Direct 1-hop `Pythia L4 -> W_ridge_P4_to_S24` reference
  * `P4_2hop_shuf_S24` (`11,778`p eval control): Reversed `[3,2,1,0]` slot order on `P4_2hop_Q14_18_S24`
  * `nosnd_S24` (`0`p): Zeroed `4x576` prefix

Pre-registered confirmatory hypotheses (directional `greater`, Holm-adjusted pair-level
exact/MC sign-flip `p < 0.05`, 10k stratified pair bootstrap, >=4/5 positive seeds):
  - H1 (3-family 2-hop causal transfer on v2, 32 pairs): `d_sym_v2(P4_2hop_Q14_18_S24) > 0.35 nats`
  - H2 (3-family 2-hop OOT generalization, 12 pairs):    `d_sym_OOT(P4_2hop_Q14_18_S24) > 0.25 nats`
  - H3 (4L 0.5B Qwen2 hop vs 0L linear 2-hop, 32 pairs): `logP_v2(P4_2hop_Q14_18_S24 - P4_2hop_lin896_S24) > 0.15 nats`
  - H4 (Hop-1 Ridge rescues 3-family 2-hop vs Orth):     `logP_v2(P4_2hop_Q14_18_S24 - P4_2hop_orth_Q14_18_S24) > 0.25 nats`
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
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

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
    partial_fwd_bwd_prefix_batch_kl,
    splice_after_sink,
)
from run_causal_relay23_qs_depth_ladder import (  # noqa: E402
    _load_font,
    _pair_avg,
    eval_smol_at_layer,
    unpack_rx,
    verify_smol_grads_at_layer,
)
from run_causal_relay29_pythia_smol import PYTHIA_REV, _prep_norm  # noqa: E402

CR23_NPZ = TMP_ROOT / "causal_relay_23_cache" / "qs_depths_and_maps.npz"
CR27_NPZ = TMP_ROOT / "causal_relay_27_cache" / "pythia70m_to_qwen_maps.npz"
CR29_NPZ = TMP_ROOT / "causal_relay_29_cache" / "pythia70m_to_smollm2_maps.npz"
CR29_META = TMP_ROOT / "causal_relay_29_cache" / "meta.json"
CR32_NPZ = TMP_ROOT / "causal_relay_32_cache" / "cr32_3fam_2hop.npz"
CR32_META = TMP_ROOT / "causal_relay_32_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_32_ckpt"

DST_LAYER = 24
SEEDS = [35101, 35102, 35103, 35104, 35105]
THRESHOLDS = {"H1": 0.35, "H2": 0.25, "H3": 0.15, "H4": 0.25}

# (arm_name, feat_key, w_source, w_key)
TRAIN_SPECS: List[Tuple[str, str, str, str]] = [
    ("P4_2hop_Q14_18_S24", "q18_ridge", "cr32", "W_ridge_Q18_to_S24"),
    ("P4_2hop_lin896_S24", "q14_lin", "cr32", "W_ridge_Q14_to_S24"),
    ("P4_2hop_orth_Q14_18_S24", "q18_orth", "cr32", "W_ridge_Q18_to_S24"),
    ("P4_1hop_ridge_S24", "p4_direct", "cr29", "W_ridge_P4_to_S24"),
]
ALL_KEYS = (
    "P4_2hop_Q14_18_S24",
    "P4_2hop_lin896_S24",
    "P4_2hop_orth_Q14_18_S24",
    "P4_1hop_ridge_S24",
    "P4_2hop_shuf_S24",
    "nosnd_S24",
)


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "pythia_revision": PYTHIA_REV,
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "dst_layer": DST_LAYER,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "kl_beta": KL_BETA,
        "wd": LORA_WD,
        "lr_start": LORA_LR_START,
        "lr_end": LORA_LR_END,
        "thresholds": THRESHOLDS,
        "train_specs": TRAIN_SPECS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def render_chart_32(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: _load_font(s, bold=True)  # noqa: E731
    fm = _load_font(12, bold=False)
    fms = _load_font(11, bold=False)

    d.text((28, 14), "CAUSAL-RELAY-32 (C55) -- FIRST 3-FAMILY ZERO-TEXT 2-HOP RELAY: Pythia-70M L4 -> 4L Qwen2.5 -> SmolLM2 L24", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "GPT-NeoX -> Qwen2 [L14..L17, 0 text] -> Llama [L24..L29] | Zero-dict byte-span maps | med||XW||=1.0 | 5 seeds 35101..35105 | PyTorch parity: NO | Ext repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Pre-Reg Thr", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 v2 dsym 2hop_Q14_18 > 0.35", "H1_v2_2hop_dsym", 0.35, rep["hypotheses"]["H1"]["supported"]),
        ("H2 OOT dsym 2hop_Q14_18 > 0.25", "H2_oot_2hop_dsym", 0.25, rep["hypotheses"]["H2"]["supported"]),
        ("H3 v2 logP 4LQwen - 0Llin > 0.15", "H3_v2_2hop_minus_lin_logp", 0.15, rep["hypotheses"]["H3"]["supported"]),
        ("H4 v2 logP Hop1_r - Hop1_o > 0.25", "H4_v2_2hop_ridge_minus_orth_logp", 0.25, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.6, 0.0, 0.8]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.35, max(all_v) + 0.55
    px0, px1 = 304, 728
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
    d.text((42, 420), "Yellow = pre-reg threshold. Directional pair-level Holm p < 0.05.", fill=(154, 174, 216), font=fms)

    # Panel 2: v2 & OOT d_sym and Binary Acc across arms
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. 3-Family 2-Hop vs 0L-Linear vs 1-Hop: d_sym & Binary Acc (%)", fill=(96, 165, 250), font=fb(14))
    v2s, oots = rep["v2_summary_5seed"], rep["oot_summary_5seed"]
    arm_cols = [
        ("P4_2hop_Q14_18_S24", (52, 211, 153)),
        ("P4_2hop_lin896_S24", (96, 165, 250)),
        ("P4_2hop_orth_Q14_18_S24", (251, 191, 36)),
        ("P4_1hop_ridge_S24", (167, 139, 250)),
        ("P4_2hop_shuf_S24", (248, 113, 113)),
    ]
    sl = {
        "P4_2hop_Q14_18_S24": "2h_4LQ",
        "P4_2hop_lin896_S24": "2h_lin",
        "P4_2hop_orth_Q14_18_S24": "2h_orth",
        "P4_1hop_ridge_S24": "1h_dir",
        "P4_2hop_shuf_S24": "2h_shuf",
    }
    by0, by1 = 148, 388
    lx0, lx1 = 812, 1148
    rx0, rx1 = 1184, 1518
    ds_all = [v2s[a]["delta_sym_mean"]["mean"] for a, _ in arm_cols] + [oots[a]["delta_sym_mean"]["mean"] for a, _ in arm_cols] + [0.0, 0.7]
    dmin, dmax = min(ds_all) - 0.18, max(ds_all) + 0.28
    mdy = lambda v: by1 - (v - dmin) / (dmax - dmin) * (by1 - by0)  # noqa: E731
    d.text((lx0, 118), "delta_sym: solid=v2, dim=OOT", fill=(200, 215, 240), font=fms)
    d.rectangle([lx0, by0, lx1, by1], outline=(48, 66, 108), width=1)
    d.line([lx0, mdy(0), lx1, mdy(0)], fill=(120, 145, 190), width=1)
    for i, (ak, col) in enumerate(arm_cols):
        cx = lx0 + 10 + i * 64
        vd, od = v2s[ak]["delta_sym_mean"]["mean"], oots[ak]["delta_sym_mean"]["mean"]
        dim = tuple(max(40, int(c * 0.62)) for c in col)
        d.rectangle([cx, min(mdy(0), mdy(vd)), cx + 22, max(mdy(0), mdy(vd))], fill=col)
        d.rectangle([cx + 24, min(mdy(0), mdy(od)), cx + 46, max(mdy(0), mdy(od))], fill=dim)
        d.text((cx - 1, by1 + 6), sl[ak], fill=(224, 232, 248), font=fms)
        ty = max(by0 + 2, min(mdy(0), mdy(vd)) - 14)
        d.text((cx - 2, ty), f"{vd:+.2f}", fill=col, font=fms)

    mp = lambda p: by1 - p / 100.0 * (by1 - by0)  # noqa: E731
    d.text((rx0, 118), "Binary Acc (%): solid=v2, dim=OOT", fill=(200, 215, 240), font=fms)
    d.rectangle([rx0, by0, rx1, by1], outline=(48, 66, 108), width=1)
    d.line([rx0, mp(50), rx1, mp(50)], fill=(120, 145, 190), width=1)
    for i, (ak, col) in enumerate(arm_cols):
        cx = rx0 + 10 + i * 64
        vb, ob = v2s[ak]["binary_pair_acc_pct"]["mean"], oots[ak]["binary_pair_acc_pct"]["mean"]
        dim = tuple(max(40, int(c * 0.65)) for c in col)
        d.rectangle([cx, mp(vb), cx + 22, by1], fill=col)
        d.rectangle([cx + 24, mp(ob), cx + 46, by1], fill=dim)
        d.text((cx - 1, by1 + 6), sl[ak], fill=(224, 232, 248), font=fms)
        d.text((cx, max(by0 + 2, mp(vb) - 14)), f"{vb:.0f}%", fill=col, font=fms)

    # Panel 3: Per-family delta_sym (v2 + OOT)
    d.rounded_rectangle([24, 476, 756, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Per-Family delta_sym (nats): 4L-Qwen 2-Hop vs 0L-Lin vs 1-Hop", fill=(167, 139, 250), font=fb(14))
    bar_arms = [
        ("2h_4LQwen", "P4_2hop_Q14_18_S24", (52, 211, 153)),
        ("2h_0Llin", "P4_2hop_lin896_S24", (96, 165, 250)),
        ("2h_Hop1o", "P4_2hop_orth_Q14_18_S24", (251, 191, 36)),
        ("1h_direct", "P4_1hop_ridge_S24", (167, 139, 250)),
    ]
    for si, (lb, _, scol) in enumerate(bar_arms):
        lx = 46 + si * 172
        d.rectangle([lx, 522, lx + 14, 536], fill=scol)
        d.text((lx + 20, 522), lb, fill=(224, 232, 248), font=fm)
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
    all_fv = [v for row in vals_mat for v in row] + [-1.5, 2.5]
    vmin, vmax = min(all_fv) - 0.5, max(all_fv) + 0.7
    by0p, by1p = 556, 836
    my = lambda v: by1p - (v - vmin) / (vmax - vmin) * (by1p - by0p)  # noqa: E731
    d.rectangle([62, by0p, 738, by1p], outline=(48, 66, 108), width=1)
    d.line([62, my(0), 738, my(0)], fill=(120, 145, 190), width=1)
    gw = (738 - 62) / len(f_specs)
    bw = 17
    for fi, (fl, _, _) in enumerate(f_specs):
        cx = 62 + fi * gw + gw * 0.5
        d.text((cx - 24, by1p + 10), fl, fill=(224, 232, 248), font=fms)
        for si, (_, _, scol) in enumerate(bar_arms):
            val = vals_mat[si][fi]
            x0 = cx + (si - 2.0) * (bw + 2) + 1
            y0, y1 = min(my(0), my(val)), max(my(0), my(val))
            d.rectangle([x0, y0, x0 + bw, y1], fill=scol)
            if si == 0:
                ty = int(max(by0p + 2, min(by1p - 14, y0 - 14 if val >= 0 else y1 + 3)))
                lbl_v = f"{val:+.1f}"
                lx_t = int(x0 - 5)
                d.rectangle([lx_t - 1, ty - 1, lx_t + len(lbl_v) * 6 + 2, ty + 12], fill=(12, 19, 36))
                d.text((lx_t, ty), lbl_v, fill=scol, font=fms)

    # Panel 4: Summary table
    d.rounded_rectangle([780, 476, 1536, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Summary (5-Seed Mean) | 2-Hop Retention & Honesty Note", fill=(251, 191, 36), font=fb(14))
    d.text((798, 520), "Arm                      v2 T1/T5   Bin   logP  d_sym  OOT T1/T5  Bin  d_sym", fill=(154, 174, 216), font=fms)
    d.line([798, 538, 1518, 538], fill=(48, 66, 108), width=1)
    tbl_rows = arm_cols + [("nosnd_S24", (120, 134, 160))]
    for ri, (ak, col) in enumerate(tbl_rows):
        y = 550 + ri * 28
        vm, om = v2s[ak], oots[ak]
        ln = (
            f"{ak:<24s} {vm['top1_pct']['mean']:4.1f}/{vm['top5_pct']['mean']:4.1f} "
            f"{vm['binary_pair_acc_pct']['mean']:5.1f} {vm['mean_target_logp']['mean']:+6.2f} "
            f"{vm['delta_sym_mean']['mean']:+6.2f}  {om['top1_pct']['mean']:4.1f}/{om['top5_pct']['mean']:4.1f} "
            f"{om['binary_pair_acc_pct']['mean']:4.1f} {om['delta_sym_mean']['mean']:+6.2f}"
        )
        d.text((798, y), ln, fill=col, font=fms)
    d.line([798, 730, 1518, 730], fill=(48, 66, 108), width=1)
    ret_v2 = rep["exploratory"]["two_hop_retention_vs_1hop_pct"]["v2_dsym_pct"]
    ret_oot = rep["exploratory"]["two_hop_retention_vs_1hop_pct"]["oot_dsym_pct"]
    ns_ci = aggs["EXP_v2_2hop_minus_nosnd_logp"]["seed_t_ci95"]
    sh_ci = aggs["EXP_v2_2hop_minus_shuf_dsym"]["seed_t_ci95"]
    r2s = rep["design"]["neutral_r2"]
    d.text((798, 744), f"3-Fam 2-Hop / 1-Hop retention: v2={ret_v2:.1f}% | OOT={ret_oot:.1f}%", fill=(52, 211, 153), font=fms)
    d.text((798, 770), f"EXP v2 2hop - nosnd logP: {ns_ci['mean']:+.2f} | slot-order 2hop - shuf d_sym: {sh_ci['mean']:+.3f}", fill=(195, 212, 240), font=fms)
    d.text((798, 796), f"Neutral R^2: P4->Q14(r/o) {r2s['P4_to_Q14_ridge']:.3f}/{r2s['P4_to_Q14_orth']:.3f} | Q18->S24 {r2s['Q18_to_S24_ridge']:.3f} | Q14->S24 {r2s['Q14_to_S24_ridge']:.3f}", fill=(195, 212, 240), font=fms)
    d.text((798, 824), "Chain: Pythia-70M (512D) -> Qwen2.5-0.5B [L14..L17] (896D) -> SmolLM2-135M [L24..L29] (576D).", fill=(195, 212, 240), font=fms)
    d.text((798, 854), "NOTE: GPT-NeoX PyTorch ref parity NOT verified locally on Termux. Ext repro: 0.", fill=(248, 113, 113), font=fms)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return file_sha256(out_png)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-grads", action="store_true")
    ap.add_argument("--resume-sig", default="")
    args = ap.parse_args()
    t0 = time.perf_counter()
    sig = compute_run_signature()
    accept_sigs = {sig} | ({args.resume_sig} if args.resume_sig else set())
    print(f"[CR32] Starting CAUSAL-RELAY-32 3-Family 2-Hop Pythia->Qwen[L14..L17]->SmolLM2 (sig={sig}, check_grads={args.check_grads})", flush=True)

    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    c23 = np.load(CR23_NPZ)
    c27 = np.load(CR27_NPZ)
    c29 = np.load(CR29_NPZ)
    c29_meta = json.loads(CR29_META.read_text(encoding="utf-8"))
    c32 = np.load(CR32_NPZ)
    c32_meta = json.loads(CR32_META.read_text(encoding="utf-8"))

    pm_v2 = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    pm_oot = {a: b for a, b in oot["pairs"]} | {b: a for a, b in oot["pairs"]}
    v2_fams = [t["family"] for t in v2["heldout_tasks"]]
    oot_fams = [t["family"] for t in oot["tasks"]]
    v2_pids = [tuple(sorted((t["id"], pm_v2[t["id"]]))) for t in v2["heldout_tasks"]]
    oot_pids = [tuple(sorted((t["id"], pm_oot[t["id"]]))) for t in oot["tasks"]]

    # Normalized Hop-2 input features per split
    mu_q18, c_q18 = c32["mu_Q_L18"].astype(np.float32), float(c32["c_Q_L18"][0])
    mu_q14, c_q14 = c32["mu_Q_L14"].astype(np.float32), float(c32["c_Q_L14"][0])
    mu_p4, c_p4 = c29["mu_P_L4"].astype(np.float32), float(c29["c_P_L4"][0])

    feats: Dict[str, Dict[str, List[np.ndarray]]] = {"tr": {}, "ho": {}, "oot": {}}
    for sk in ("tr", "ho", "oot"):
        feats[sk]["q18_ridge"] = _prep_norm(c32[f"{sk}_q18_ridge_k4"], mu_q18, c_q18)
        feats[sk]["q18_orth"] = _prep_norm(c32[f"{sk}_q18_orth_k4"], mu_q18, c_q18)
        feats[sk]["q14_lin"] = _prep_norm(c32[f"{sk}_q14_lin_k4"], mu_q14, c_q14)
        feats[sk]["p4_direct"] = _prep_norm(c27[f"{sk}_P4_tail4"], mu_p4, c_p4)
        feats[sk]["q18_ridge_shuf"] = [x[::-1, :].copy() for x in feats[sk]["q18_ridge"]]

    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    v2_s = json.loads(json.dumps(v2))
    oot_s = json.loads(json.dumps(oot))
    for sk in ("train_tasks", "heldout_tasks"):
        for t in v2_s[sk]:
            t["target_id"] = int(s_tok.encode(" " + t["target"])[0])
            t["alt_id"] = int(s_tok.encode(" " + t["alt_target"])[0])
    for t in oot_s["tasks"]:
        t["target_id"] = int(s_tok.encode(" " + t["target"])[0])
        t["alt_id"] = int(s_tok.encode(" " + t["alt_target"])[0])

    tr_rx_s = unpack_rx(c23, "tr", (DST_LAYER,))
    ho_rx_s = unpack_rx(c23, "ho", (DST_LAYER,))
    oot_rx_s = unpack_rx(c23, "oot", (DST_LAYER,))
    dst_norm = float(np.median([np.linalg.norm(b[DST_LAYER][t]) for b in tr_rx_s for t in range(1, b[DST_LAYER].shape[0])]))
    print(f"[CR32] SmolLM2 L{DST_LAYER} dst_norm={dst_norm:.4f}", flush=True)

    w_maps: Dict[str, np.ndarray] = {}
    w_scale_meta: Dict[str, Dict[str, float]] = {}
    for nm, fkey, wsrc, wkey in TRAIN_SPECS:
        w_raw = (c32[wkey] if wsrc == "cr32" else c29[wkey]).astype(np.float32)
        X_tr = np.concatenate(feats["tr"][fkey], axis=0)
        raw_med = float(np.median(np.linalg.norm(X_tr @ w_raw, axis=1)))
        w_sc = (w_raw / np.float32(raw_med + 1e-12)).astype(np.float32)
        sc_med = float(np.median(np.linalg.norm(X_tr @ w_sc, axis=1)))
        w_maps[nm] = w_sc
        w_scale_meta[nm] = {"raw_med_xw_norm": round(raw_med, 4), "scaled_med_xw_norm": round(sc_med, 4)}
        print(f"  [scale] {nm} ({w_sc.shape}): med||XW|| {raw_med:.3f} -> {sc_med:.4f}", flush=True)

    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    p0_tr_s = [
        np.exp(forward_prefix_batch_lps(s_eng, [splice_after_sink(tr_rx_s[i][DST_LAYER], np.zeros((4, 576), dtype=np.float32))], DST_LAYER)[0]).astype(np.float32)
        for i in range(len(v2_s["train_tasks"]))
    ]

    grad_checks: Dict[str, float] = {}
    for nm, fkey, _, _ in TRAIN_SPECS:
        net_chk = PrefixLoRAStitcher(w_maps[nm], dst_norm, seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        gc_s = verify_smol_grads_at_layer(s_eng, DST_LAYER, nm, net_chk, feats["tr"][fkey][1], tr_rx_s[1][DST_LAYER], v2_s["train_tasks"][1]["target_id"], p0_tr_s[1])
        grad_checks.update(gc_s)
        print(f"  [grad OK] {nm} ({net_chk.n_params()}p): {gc_s}", flush=True)

    if args.check_grads:
        print(f"[CR32] --check-grads PASSED ({len(grad_checks)}/{len(grad_checks)} checks < 0.01).", flush=True)
        return 0

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    res_v2: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_KEYS}
    res_oot: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_KEYS}

    net_z = PrefixLoRAStitcher(w_maps["P4_2hop_Q14_18_S24"], dst_norm, seed=0)
    ev_ns_v2 = eval_smol_at_layer(s_eng, DST_LAYER, [np.zeros((4, 576), dtype=np.float32) for _ in v2_s["heldout_tasks"]], v2_s["heldout_tasks"], pm_v2, ho_rx_s, net=net_z, track_copy_anc=False)
    ev_ns_oot = eval_smol_at_layer(s_eng, DST_LAYER, [np.zeros((4, 576), dtype=np.float32) for _ in oot_s["tasks"]], oot_s["tasks"], pm_oot, oot_rx_s, net=net_z, track_copy_anc=False)
    ev_ns_v2["delta_w_fro"] = 0.0
    ev_ns_oot["delta_w_fro"] = 0.0
    for _ in SEEDS:
        res_v2["nosnd_S24"].append(ev_ns_v2)
        res_oot["nosnd_S24"].append(ev_ns_oot)

    n_tr = len(v2_s["train_tasks"])
    tr_tids_s = [t["target_id"] for t in v2_s["train_tasks"]]
    for a_idx, (nm, fkey, _, _) in enumerate(TRAIN_SPECS):
        t_arm = time.perf_counter()
        print(f"  [ARM {nm}] feat={fkey} -> SmolLM2 L{DST_LAYER}", flush=True)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") in accept_sigs:
                    res_v2[nm].append(ck["v2"])
                    res_oot[nm].append(ck["oot"])
                    if nm == "P4_2hop_Q14_18_S24":
                        res_v2["P4_2hop_shuf_S24"].append(ck["v2_shuf"])
                        res_oot["P4_2hop_shuf_S24"].append(ck["oot_shuf"])
                    print(f"    s={sd}: [CACHED] v2 d={np.mean(ck['v2']['delta_sym']):+.3f} OOT d={np.mean(ck['oot']['delta_sym']):+.3f}", flush=True)
                    continue

            net = PrefixLoRAStitcher(w_maps[nm], dst_norm, seed=derive_stream_seed(sd, 21100 + a_idx * 10))
            rng_tr = derive_stream_rng(sd, 21200 + a_idx * 10)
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
                        p_s, c_s_l = net.forward_slots(feats["tr"][fkey][int(idx)])
                        caches.append(c_s_l)
                        h_list.append(splice_after_sink(tr_rx_s[int(idx)][DST_LAYER], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        btids.append(tr_tids_s[int(idx)])
                        bp0.append(p0_tr_s[int(idx)])
                    _, _, dh_ps = partial_fwd_bwd_prefix_batch_kl(s_eng, h_list, k_lens, DST_LAYER, btids, bp0, KL_BETA)
                    acc_g = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for c_s_l, d_p in zip(caches, dh_ps):
                        gs = net.backward_slots(d_p, c_s_l)
                        for k in net.names:
                            acc_g[k] += gs[k]
                    inv_b = np.float32(1.0 / len(idxs))
                    net.step_adamw({k: v * inv_b for k, v in acc_g.items()}, lr=lr, wd=LORA_WD)

            p_ho = [net.forward_slots(x)[0] for x in feats["ho"][fkey]]
            p_oo = [net.forward_slots(x)[0] for x in feats["oot"][fkey]]
            ev_v2 = eval_smol_at_layer(s_eng, DST_LAYER, p_ho, v2_s["heldout_tasks"], pm_v2, ho_rx_s, net=net, track_copy_anc=True)
            ev_oo = eval_smol_at_layer(s_eng, DST_LAYER, p_oo, oot_s["tasks"], pm_oot, oot_rx_s, net=net, track_copy_anc=False)
            ev_v2["delta_w_fro"] = round(net.delta_w_fro(), 5)
            ev_oo["delta_w_fro"] = ev_v2["delta_w_fro"]

            ck_payload: Dict[str, Any] = {"run_signature": sig, "arm": nm, "seed": sd, "v2": ev_v2, "oot": ev_oo}
            if nm == "P4_2hop_Q14_18_S24":
                p_ho_sh = [net.forward_slots(x)[0] for x in feats["ho"]["q18_ridge_shuf"]]
                p_oo_sh = [net.forward_slots(x)[0] for x in feats["oot"]["q18_ridge_shuf"]]
                ev_v2_sh = eval_smol_at_layer(s_eng, DST_LAYER, p_ho_sh, v2_s["heldout_tasks"], pm_v2, ho_rx_s, net=net, track_copy_anc=False)
                ev_oo_sh = eval_smol_at_layer(s_eng, DST_LAYER, p_oo_sh, oot_s["tasks"], pm_oot, oot_rx_s, net=net, track_copy_anc=False)
                ev_v2_sh["delta_w_fro"] = ev_v2["delta_w_fro"]
                ev_oo_sh["delta_w_fro"] = ev_oo["delta_w_fro"]
                ck_payload["v2_shuf"] = ev_v2_sh
                ck_payload["oot_shuf"] = ev_oo_sh
                res_v2["P4_2hop_shuf_S24"].append(ev_v2_sh)
                res_oot["P4_2hop_shuf_S24"].append(ev_oo_sh)

            tmp_ck = ck_path.with_suffix(".json.tmp")
            write_strict_json(tmp_ck, ck_payload)
            tmp_ck.replace(ck_path)
            res_v2[nm].append(ev_v2)
            res_oot[nm].append(ev_oo)
            print(
                f"    s={sd}: v2 T1/T5={ev_v2['top1_pct']:.1f}/{ev_v2['top5_pct']:.1f}% bin={ev_v2['binary_pair_acc_pct']:.1f}% "
                f"logP={ev_v2['mean_target_logp']:+.3f} d_sym={np.mean(ev_v2['delta_sym']):+.3f} | "
                f"OOT bin={ev_oo['binary_pair_acc_pct']:.1f}% d_sym={np.mean(ev_oo['delta_sym']):+.3f}",
                flush=True,
            )
        print(f"  [ARM {nm} done in {time.perf_counter() - t_arm:.1f}s]", flush=True)

    def summarize_arm(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        keys = ("top1_pct", "top5_pct", "mean_target_logp", "binary_pair_acc_pct", "answer_switch_rate_pct", "learned_alpha", "learned_scale", "delta_w_fro")
        out = {k: student_t_ci95([r[k] for r in runs]) for k in keys}
        out["delta_sym_mean"] = student_t_ci95([float(np.mean(r["delta_sym"])) for r in runs])
        return out

    v2_sum = {nm: summarize_arm(res_v2[nm]) for nm in ALL_KEYS}
    oot_sum = {nm: summarize_arm(res_oot[nm]) for nm in ALL_KEYS}

    def pair_effect_stat(per_seed_vals: List[List[float]], pids: List[Any], fams: List[str], fam_order: Tuple[str, ...], idx: int) -> Dict[str, Any]:
        p_by_s, upids, pfams = [], [], []
        for sv in per_seed_vals:
            pv, upids, pfams = _pair_avg(sv, pids, fams)
            p_by_s.append(pv)
        seed_means = [float(np.mean(pv)) for pv in p_by_s]
        pair_bar = np.mean(np.asarray(p_by_s, dtype=np.float64), axis=0).tolist()
        pf = {fm: round(float(np.mean([v for v, f in zip(pair_bar, pfams) if f == fm])), 6) for fm in fam_order}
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
            "item_bootstrap_ci95": stratified_bootstrap_ci95_fams(pair_bar, pfams, effect_index=idx, seed_root=20261230),
            "pair_level": pl,
            "two_sided_sign_flip": sign_flip_pvalue(pair_bar, idx),
            "raw_sign_flip_p": float(pl["p_value"]),
            "per_family_means": pf,
        }

    aggs: Dict[str, Any] = {}
    v2_effects = {
        "H1_v2_2hop_dsym": [[v for v in r["delta_sym"]] for r in res_v2["P4_2hop_Q14_18_S24"]],
        "H3_v2_2hop_minus_lin_logp": [
            [a - b for a, b in zip(ra["gold_target_logp"], rb["gold_target_logp"])]
            for ra, rb in zip(res_v2["P4_2hop_Q14_18_S24"], res_v2["P4_2hop_lin896_S24"])
        ],
        "H4_v2_2hop_ridge_minus_orth_logp": [
            [a - b for a, b in zip(ra["gold_target_logp"], rb["gold_target_logp"])]
            for ra, rb in zip(res_v2["P4_2hop_Q14_18_S24"], res_v2["P4_2hop_orth_Q14_18_S24"])
        ],
        "EXP_v2_2hop_minus_nosnd_logp": [
            [a - b for a, b in zip(ra["gold_target_logp"], rb["gold_target_logp"])]
            for ra, rb in zip(res_v2["P4_2hop_Q14_18_S24"], res_v2["nosnd_S24"])
        ],
        "EXP_v2_2hop_minus_shuf_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_v2["P4_2hop_Q14_18_S24"], res_v2["P4_2hop_shuf_S24"])
        ],
        "EXP_v2_2hop_minus_lin_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_v2["P4_2hop_Q14_18_S24"], res_v2["P4_2hop_lin896_S24"])
        ],
        "EXP_v2_2hop_minus_1hop_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_v2["P4_2hop_Q14_18_S24"], res_v2["P4_1hop_ridge_S24"])
        ],
    }
    for ak in ALL_KEYS:
        v2_effects[f"EXP_v2_{ak}_dsym"] = [[v for v in r["delta_sym"]] for r in res_v2[ak]]
    for i, (k, v) in enumerate(v2_effects.items()):
        aggs[k] = pair_effect_stat(v, v2_pids, v2_fams, tuple(FAMILIES), i + 1)

    oot_effects = {
        "H2_oot_2hop_dsym": [[v for v in r["delta_sym"]] for r in res_oot["P4_2hop_Q14_18_S24"]],
        "EXP_oot_2hop_minus_lin_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_oot["P4_2hop_Q14_18_S24"], res_oot["P4_2hop_lin896_S24"])
        ],
        "EXP_oot_2hop_minus_1hop_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_oot["P4_2hop_Q14_18_S24"], res_oot["P4_1hop_ridge_S24"])
        ],
    }
    for ak in ALL_KEYS:
        oot_effects[f"EXP_oot_{ak}_dsym"] = [[v for v in r["delta_sym"]] for r in res_oot[ak]]
    for i, (k, v) in enumerate(oot_effects.items()):
        aggs[k] = pair_effect_stat(v, oot_pids, oot_fams, tuple(OOT_FAMILIES), 100 + i)

    conf_keys = [
        ("H1", "H1_v2_2hop_dsym", THRESHOLDS["H1"], "v2 d_sym(P4_2hop_Q14_18_S24) > +0.35 nats (3-family zero-text 2-hop causal transfer)"),
        ("H2", "H2_oot_2hop_dsym", THRESHOLDS["H2"], "OOT d_sym(P4_2hop_Q14_18_S24) > +0.25 nats (3-family 2-hop out-of-template generalization)"),
        ("H3", "H3_v2_2hop_minus_lin_logp", THRESHOLDS["H3"], "v2 logP(P4_2hop_Q14_18_S24 - P4_2hop_lin896_S24) > +0.15 nats (4 frozen 0.5B Qwen2 layers vs 0L linear 2-hop)"),
        ("H4", "H4_v2_2hop_ridge_minus_orth_logp", THRESHOLDS["H4"], "v2 logP(P4_2hop_Q14_18_S24 - P4_2hop_orth_Q14_18_S24) > +0.25 nats (Hop-1 shrinkage vs orthogonal Procrustes)"),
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

    d_2h_v2 = v2_sum["P4_2hop_Q14_18_S24"]["delta_sym_mean"]["mean"]
    d_1h_v2 = v2_sum["P4_1hop_ridge_S24"]["delta_sym_mean"]["mean"]
    d_2h_oo = oot_sum["P4_2hop_Q14_18_S24"]["delta_sym_mean"]["mean"]
    d_1h_oo = oot_sum["P4_1hop_ridge_S24"]["delta_sym_mean"]["mean"]

    report: Dict[str, Any] = {
        "schema": "causal-relay-32-3family-2hop-report/v1",
        "study_id": "CAUSAL-RELAY-32",
        "claim_id": "C55",
        "direction": "Pythia-70M (GPT-NeoX L4) -> Qwen2.5-0.5B [L14..L17, 0 text] -> SmolLM2-135M (Llama L24)",
        "run_signature": sig,
        "resumed_from_signature": args.resume_sig or None,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "measured (internal)",
        "pytorch_reference_parity_verified": False,
        "parity_disclosure": "PyTorch/Transformers/Safetensors absent on Android Termux; pinned manifest at bench/dev/pythia70m_checkpoint_manifest.json.",
        "external_independent_reproductions": 0,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "arch": platform.machine(),
        },
        "design": {
            "hop0_sender": {"repo": "EleutherAI/pythia-70m", "revision": PYTHIA_REV, "layer": 4, "dim": 512},
            "hop1_relay": {"repo": "Qwen/Qwen2.5-0.5B", "layers": [14, 15, 16, 17], "tap_out": 18, "dim": 896, "sink_Q14_norm": c32_meta["sink_Q14_norm"]},
            "hop2_receiver": {"repo": "HuggingFaceTB/SmolLM2-135M", "dst_layer": DST_LAYER, "remaining_layers": 30 - DST_LAYER, "dim": 576, "dst_norm": round(dst_norm, 4)},
            "v2_split_sha256": EXPECTED_SPLIT_SHA,
            "oot_split_sha256": EXPECTED_OOT_SHA,
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "kl_beta": KL_BETA,
            "wd": LORA_WD,
            "lr_start": LORA_LR_START,
            "lr_end": LORA_LR_END,
            "thresholds_nats": THRESHOLDS,
            "neutral_r2": {
                "P4_to_Q14_orth": c32_meta["P4_to_Q14"]["orth_val_r2_centered"],
                "P4_to_Q14_ridge": c32_meta["P4_to_Q14"]["ridge_val_r2_centered"],
                "Q14_to_S24_orth": c32_meta["Q14_to_S24"]["orth_val_r2_centered"],
                "Q14_to_S24_ridge": c32_meta["Q14_to_S24"]["ridge_val_r2_centered"],
                "Q18_to_S24_orth": c32_meta["Q18_to_S24"]["orth_val_r2_centered"],
                "Q18_to_S24_ridge": c32_meta["Q18_to_S24"]["ridge_val_r2_centered"],
                "P4_to_S24_ridge": c29_meta["maps"]["P4_to_S24"]["ridge_val_r2_centered"],
            },
            "hop_norms": c32_meta["hop_norms"],
            "w_train_scaling": w_scale_meta,
            "grad_checks": grad_checks,
        },
        "v2_summary_5seed": v2_sum,
        "oot_summary_5seed": oot_sum,
        "aggregates": aggs,
        "hypotheses": hyps,
        "exploratory": {
            "two_hop_retention_vs_1hop_pct": {
                "v2_dsym_pct": round(100.0 * d_2h_v2 / max(1e-6, d_1h_v2), 2),
                "oot_dsym_pct": round(100.0 * d_2h_oo / max(1e-6, d_1h_oo), 2),
            },
        },
    }

    fig_path = ASSETS_DIR / "causal_relay_32_3family_2hop.png"
    fig_sha = render_chart_32(report, fig_path)
    report["figure_path"] = "assets/causal_relay_32_3family_2hop.png"
    report["figure_sha256"] = fig_sha

    rep_path = BENCH_DIR / "causal_relay_32_report.json"
    write_strict_json(rep_path, report)
    print(f"[CR32] Report written -> {rep_path} ({file_sha256(rep_path)[:16]}...)", flush=True)
    for hid in ("H1", "H2", "H3", "H4"):
        h = hyps[hid]
        print(f"  {hid}: mean={aggs[h['aggregate_key']]['seed_t_ci95']['mean']:+.4f} holm_p={h['holm_p']:.5f} supported={h['supported']} failed={h['failed_criteria']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
