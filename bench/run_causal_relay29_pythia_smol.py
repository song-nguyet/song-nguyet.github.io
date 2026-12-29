#!/usr/bin/env python3
"""CAUSAL-RELAY-29 (C52): Symmetric `Pythia-70M -> SmolLM2-135M L{18,24}` + `P4_ridge_Q16`
vs `P4_orth_Q16` head-to-head.

Completes the 3-family matrix (`GPT-NeoX <-> Llama` + `GPT-NeoX -> Qwen2` at Q16) using
pinned `EleutherAI/pythia-70m` @ `a39f36b100fe8a5377810d56c3f4789b9c53ac42` (zero-dict
byte-span `relay-neutral-align-v1` maps, train-only `med||XW||=1.0000`, `4,096 B` FP16
`K=4 tail4`, `kl_beta=0.50, wd=0.05, lr=0.006->0.001, ep=8`, 5 fresh seeds `32101..32105`).

PARITY DISCLOSURE: `pytorch_reference_parity_verified: false` (no PyTorch/Transformers/
Safetensors on Android Termux; pinned manifest at `bench/dev/pythia70m_checkpoint_manifest.json`).

Arms:
  SmolLM2-135M receiver (`8,706`p, `512->576`):
    * `P4_ridge_S24` (6L remaining), `P4_orth_S24` (6L), `P4_ridge_S18` (12L),
      `P5_ridge_S24` (6L), `nosnd_S24` (0p)
  Qwen2.5-0.5B receiver (`11,266`p, `512->896`, reuses CR27 `P4_to_Q16` + CR08 bounds):
    * `P4_ridge_Q16` (8L remaining), `P4_orth_Q16` (8L)

Pre-registered confirmatory hypotheses (directional `greater`, Holm-adjusted pair-level
exact/MC sign-flip `p < 0.05`, 10k stratified pair bootstrap, >=4/5 positive seeds):
  - H1 (GPT-NeoX->Llama causal relay, 32 pairs):  `d_sym_v2(P4_ridge_S24) > 0.50 nats`
  - H2 (Ridge beats negative-R^2 orth on S24):    `logP_v2(P4_ridge_S24 - P4_orth_S24) > 0.25 nats`
  - H3 (6L optimum beats 12L on GPT-NeoX->Llama): `logP_v2(P4_ridge_S24 - P4_ridge_S18) > 0.25 nats`
  - H4 (Ridge beats negative-R^2 orth at Q16):    `logP_v2(P4_ridge_Q16 - P4_orth_Q16) > 0.25 nats`
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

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
    QWEN_DIR,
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
from run_causal_relay08_reverse_w2s import (  # noqa: E402
    QWEN_RECV_NPZ,
    QwenReceiverEngine,
    _unpack_bounds,
    load_qwen_emb_f32_mmap,
)
from run_causal_relay11_blind_prefix import (  # noqa: E402
    PrefixLoRAStitcher,
    forward_prefix_batch_lps,
    partial_fwd_bwd_prefix_batch_kl,
    splice_after_sink,
)
from run_causal_relay14_sq_double_dissoc import (  # noqa: E402
    forward_qwen_prefix_batch_lps,
    partial_fwd_bwd_qwen_prefix_batch_kl,
)
from run_causal_relay19_depth_restoration import eval_at_layer, verify_arm_grads_at_layer  # noqa: E402
from run_causal_relay23_qs_depth_ladder import (  # noqa: E402
    _load_font,
    _pair_avg,
    eval_smol_at_layer,
    unpack_rx,
    verify_smol_grads_at_layer,
)

CR23_NPZ = TMP_ROOT / "causal_relay_23_cache" / "qs_depths_and_maps.npz"
CR27_NPZ = TMP_ROOT / "causal_relay_27_cache" / "pythia70m_to_qwen_maps.npz"
CR27_META = TMP_ROOT / "causal_relay_27_cache" / "meta.json"
CR29_NPZ = TMP_ROOT / "causal_relay_29_cache" / "pythia70m_to_smollm2_maps.npz"
CR29_META = TMP_ROOT / "causal_relay_29_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_29_ckpt"

PYTHIA_REV = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
SEEDS = [32101, 32102, 32103, 32104, 32105]
THRESHOLDS = {"H1": 0.50, "H2": 0.25, "H3": 0.25, "H4": 0.25}

SMOL_SPECS: List[Tuple[str, int, int, str]] = [
    ("P4_ridge_S24", 4, 24, "W_ridge_P4_to_S24"),
    ("P4_orth_S24", 4, 24, "W_orth_P4_to_S24"),
    ("P4_ridge_S18", 4, 18, "W_ridge_P4_to_S18"),
    ("P5_ridge_S24", 5, 24, "W_ridge_P5_to_S24"),
]
QWEN_SPECS: List[Tuple[str, int, int, str]] = [
    ("P4_ridge_Q16", 4, 16, "W_ridge_P4_to_Q16"),
    ("P4_orth_Q16", 4, 16, "W_orth_P4_to_Q16"),
]
ALL_KEYS = tuple(a[0] for a in SMOL_SPECS) + ("nosnd_S24",) + tuple(a[0] for a in QWEN_SPECS)


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "pythia_revision": PYTHIA_REV,
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "kl_beta": KL_BETA,
        "wd": LORA_WD,
        "lr_start": LORA_LR_START,
        "lr_end": LORA_LR_END,
        "thresholds": THRESHOLDS,
        "smol_specs": SMOL_SPECS,
        "qwen_specs": QWEN_SPECS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _prep_norm(raw_k4: np.ndarray, mu: np.ndarray, c: float) -> List[np.ndarray]:
    norm = ((raw_k4.astype(np.float32) - mu[None, None, :]) / np.float32(c)).astype(np.float32)
    return [norm[i] for i in range(norm.shape[0])]


def render_chart_29(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: _load_font(s, bold=True)  # noqa: E731
    fm = _load_font(12, bold=False)
    fms = _load_font(11, bold=False)

    d.text((28, 14), "CAUSAL-RELAY-29 -- PYTHIA-70M (GPT-NeoX) -> SmolLM2-135M L{18,24} & P4_ridge_Q16 vs P4_orth_Q16", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "Zero-dict byte-span neutral map | med||XW||=1.0 | 4.0 KB FP16 K=4 tail4 | 5 seeds 32101..32105 | PyTorch parity: NO | Ext repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats, 32 pairs): 95% t-CI vs Thr", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 v2 dsym P4r_S24 > 0.50", "H1_v2_P4_ridge_S24_dsym", 0.50, rep["hypotheses"]["H1"]["supported"]),
        ("H2 v2 logP P4r-P4o S24 > 0.25", "H2_v2_S24_ridge_minus_orth_logp", 0.25, rep["hypotheses"]["H2"]["supported"]),
        ("H3 v2 logP S24-S18 > 0.25", "H3_v2_P4r_S24_minus_S18_logp", 0.25, rep["hypotheses"]["H3"]["supported"]),
        ("H4 v2 logP P4r-P4o Q16 > 0.25", "H4_v2_Q16_ridge_minus_orth_logp", 0.25, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.5, 0.0, 0.8]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.3, max(all_v) + 0.55
    px0, px1 = 292, 728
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
    d.text((42, 420), "Yellow line = pre-reg threshold. Directional pair-level Holm p < 0.05.", fill=(154, 174, 216), font=fms)

    # Panel 2: v2 T1% & OOT T5% comparison across all 6 learned arms
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. v2 Top-1 / Top-5 (%) & OOT Binary Acc (%)", fill=(96, 165, 250), font=fb(14))
    v2s, oots = rep["v2_summary_5seed"], rep["oot_summary_5seed"]
    arm_cols = [
        ("P4_ridge_S24", (52, 211, 153)),
        ("P4_orth_S24", (251, 191, 36)),
        ("P4_ridge_S18", (96, 165, 250)),
        ("P5_ridge_S24", (148, 163, 184)),
        ("P4_ridge_Q16", (167, 139, 250)),
        ("P4_orth_Q16", (248, 113, 113)),
    ]
    sl = {"P4_ridge_S24": "P4rS24", "P4_orth_S24": "P4oS24", "P4_ridge_S18": "P4rS18", "P5_ridge_S24": "P5rS24", "P4_ridge_Q16": "P4rQ16", "P4_orth_Q16": "P4oQ16"}
    by0, by1 = 148, 388
    lx0, lx1 = 816, 1148
    rx0, rx1 = 1188, 1516
    mp = lambda p: by1 - p / 100.0 * (by1 - by0)  # noqa: E731
    d.text((lx0, 118), "v2 Top-1 (solid) & Top-5 (dim)", fill=(200, 215, 240), font=fms)
    d.rectangle([lx0, by0, lx1, by1], outline=(48, 66, 108), width=1)
    for gv in (25, 50, 75):
        d.line([lx0, mp(gv), lx1, mp(gv)], fill=(28, 40, 68), width=1)
    for i, (ak, col) in enumerate(arm_cols):
        cx = lx0 + 10 + i * 53
        t1, t5 = v2s[ak]["top1_pct"]["mean"], v2s[ak]["top5_pct"]["mean"]
        dim = tuple(max(40, int(c * 0.5)) for c in col)
        d.rectangle([cx, mp(t5), cx + 40, by1], fill=dim)
        d.rectangle([cx + 8, mp(t1), cx + 32, by1], fill=col)
        d.text((cx, by1 + 6), sl[ak], fill=(224, 232, 248), font=fms)
        d.text((cx + 2, max(by0 + 2, mp(t5) - 14)), f"{t5:.0f}", fill=col, font=fms)

    d.text((rx0, 118), "Binary Acc: solid=v2, dim=OOT", fill=(200, 215, 240), font=fms)
    d.rectangle([rx0, by0, rx1, by1], outline=(48, 66, 108), width=1)
    d.line([rx0, mp(50), rx1, mp(50)], fill=(120, 145, 190), width=1)
    for i, (ak, col) in enumerate(arm_cols):
        cx = rx0 + 10 + i * 53
        vb, ob = v2s[ak]["binary_pair_acc_pct"]["mean"], oots[ak]["binary_pair_acc_pct"]["mean"]
        dim = tuple(max(40, int(c * 0.65)) for c in col)
        d.rectangle([cx, mp(vb), cx + 19, by1], fill=col)
        d.rectangle([cx + 21, mp(ob), cx + 40, by1], fill=dim)
        d.text((cx, by1 + 6), sl[ak], fill=(224, 232, 248), font=fms)
        d.text((cx + 1, max(by0 + 2, mp(vb) - 14)), f"{vb:.0f}", fill=col, font=fms)

    # Panel 3: Per-family delta_sym (4 key arms)
    d.rounded_rectangle([24, 476, 756, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Per-Family delta_sym (nats): S24 vs S18 vs Q16", fill=(167, 139, 250), font=fb(14))
    bar_arms = [
        ("P4r_S24", "P4_ridge_S24", (52, 211, 153)),
        ("P4o_S24", "P4_orth_S24", (251, 191, 36)),
        ("P4r_S18", "P4_ridge_S18", (96, 165, 250)),
        ("P4r_Q16", "P4_ridge_Q16", (167, 139, 250)),
    ]
    for si, (lb, _, scol) in enumerate(bar_arms):
        lx = 48 + si * 170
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
    all_fv = [v for row in vals_mat for v in row]
    vmin, vmax = min(-2.0, min(all_fv) - 0.6), max(4.0, max(all_fv) + 0.9)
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
            if si == 0 or (fi == 5 and si == 3):
                ty = int(max(by0p + 2, min(by1p - 14, y0 - 14 if val >= 0 else y1 + 3)))
                lbl_v = f"{val:+.1f}"
                lx_t = int(x0 - 6)
                d.rectangle([lx_t - 1, ty - 1, lx_t + len(lbl_v) * 6 + 2, ty + 12], fill=(12, 19, 36))
                d.text((lx_t, ty), lbl_v, fill=scol, font=fms)

    # Panel 4: Summary table
    d.rounded_rectangle([780, 476, 1536, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Summary (5-Seed Mean) | Neutral R^2 & Parity Note", fill=(251, 191, 36), font=fb(14))
    d.text((798, 520), "Arm           v2 T1/T5   Bin   logP  d_sym   OOT T1/T5  Bin   logP  d_sym  ||dW||", fill=(154, 174, 216), font=fms)
    d.line([798, 538, 1516, 538], fill=(48, 66, 108), width=1)
    tbl_rows = arm_cols + [("nosnd_S24", (120, 134, 160))]
    for ri, (ak, col) in enumerate(tbl_rows):
        y = 550 + ri * 28
        vm, om = v2s[ak], oots[ak]
        ln = (
            f"{ak:<13s} {vm['top1_pct']['mean']:4.1f}/{vm['top5_pct']['mean']:4.1f}  "
            f"{vm['binary_pair_acc_pct']['mean']:4.1f}  {vm['mean_target_logp']['mean']:+5.2f}  "
            f"{vm['delta_sym_mean']['mean']:+5.2f}  {om['top1_pct']['mean']:4.1f}/{om['top5_pct']['mean']:4.1f}  "
            f"{om['binary_pair_acc_pct']['mean']:4.1f}  {om['mean_target_logp']['mean']:+5.2f}  "
            f"{om['delta_sym_mean']['mean']:+5.2f}  {vm['delta_w_fro']['mean']:5.2f}"
        )
        d.text((798, y), ln, fill=col, font=fms)
    d.line([798, 756, 1516, 756], fill=(48, 66, 108), width=1)
    r2s = rep["design"]["neutral_r2"]
    d.text((798, 772), f"Neutral R^2 (orth/ridge): P4->S24 {r2s['P4_S24_orth']:.3f}/{r2s['P4_S24_ridge']:.3f} | P4->S18 {r2s['P4_S18_orth']:.3f}/{r2s['P4_S18_ridge']:.3f}", fill=(195, 212, 240), font=fms)
    d.text((798, 796), f"  P5->S24 {r2s['P5_S24_orth']:.3f}/{r2s['P5_S24_ridge']:.3f} | P4->Q16 {r2s['P4_Q16_orth']:.3f}/{r2s['P4_Q16_ridge']:.3f}", fill=(195, 212, 240), font=fms)
    ex1 = aggs["EXP_v2_P5_minus_P4_S24_dsym"]["seed_t_ci95"]
    ex2 = aggs["EXP_v2_P4rS24_minus_nosnd_logp"]["seed_t_ci95"]
    d.text((798, 822), f"EXP v2 P4rS24-nosnd={ex2['mean']:+.2f} logP | P5-P4 S24={ex1['mean']:+.3f} d_sym", fill=(195, 212, 240), font=fms)
    d.text((798, 854), "NOTE: GPT-NeoX PyTorch ref parity NOT verified locally on Termux.", fill=(248, 113, 113), font=fms)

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
    print(f"[CR29] Starting CAUSAL-RELAY-29 Pythia-70M->SmolLM2 + Q16 (sig={sig}, check_grads={args.check_grads})", flush=True)

    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    c23 = np.load(CR23_NPZ)
    c27 = np.load(CR27_NPZ)
    c27_meta = json.loads(CR27_META.read_text(encoding="utf-8"))
    c29 = np.load(CR29_NPZ)
    c29_meta = json.loads(CR29_META.read_text(encoding="utf-8"))

    pm_v2 = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    pm_oot = {a: b for a, b in oot["pairs"]} | {b: a for a, b in oot["pairs"]}
    v2_fams = [t["family"] for t in v2["heldout_tasks"]]
    oot_fams = [t["family"] for t in oot["tasks"]]
    v2_pids = [tuple(sorted((t["id"], pm_v2[t["id"]]))) for t in v2["heldout_tasks"]]
    oot_pids = [tuple(sorted((t["id"], pm_oot[t["id"]]))) for t in oot["tasks"]]

    # Features (shared Pythia L4/L5 raw tail4, normalized per-map-pair moments)
    tr_f_s, ho_f_s, oot_f_s = {}, {}, {}
    for sL in (4, 5):
        mu = c29[f"mu_P_L{sL}"].astype(np.float32)
        c = float(c29[f"c_P_L{sL}"][0])
        tr_f_s[sL] = _prep_norm(c27[f"tr_P{sL}_tail4"], mu, c)
        ho_f_s[sL] = _prep_norm(c27[f"ho_P{sL}_tail4"], mu, c)
        oot_f_s[sL] = _prep_norm(c27[f"oot_P{sL}_tail4"], mu, c)

    mu_q4 = c27["mu_P_L4"].astype(np.float32)
    c_q4 = float(c27["c_P_L4"][0])
    tr_f_q4 = _prep_norm(c27["tr_P4_tail4"], mu_q4, c_q4)
    ho_f_q4 = _prep_norm(c27["ho_P4_tail4"], mu_q4, c_q4)
    oot_f_q4 = _prep_norm(c27["oot_P4_tail4"], mu_q4, c_q4)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    res_v2: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_KEYS}
    res_oot: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_KEYS}
    grad_checks: Dict[str, float] = {}
    w_scale_meta: Dict[str, Dict[str, float]] = {}

    # ================= PART 1: SmolLM2-135M receiver =================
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

    tr_rx_s = unpack_rx(c23, "tr", (18, 24))
    ho_rx_s = unpack_rx(c23, "ho", (18, 24))
    oot_rx_s = unpack_rx(c23, "oot", (18, 24))
    dst_norms_s = {dL: float(np.median([np.linalg.norm(b[dL][t]) for b in tr_rx_s for t in range(1, b[dL].shape[0])])) for dL in (18, 24)}
    print(f"[CR29] SmolLM2 dst_norms={ {k: round(v, 4) for k, v in dst_norms_s.items()} }", flush=True)

    w_smol: Dict[str, np.ndarray] = {}
    for nm, sL, dL, mkey in SMOL_SPECS:
        w_raw = c29[mkey].astype(np.float32)
        X_tr = np.concatenate(tr_f_s[sL], axis=0)
        raw_med = float(np.median(np.linalg.norm(X_tr @ w_raw, axis=1)))
        w_sc = (w_raw / np.float32(raw_med + 1e-12)).astype(np.float32)
        sc_med = float(np.median(np.linalg.norm(X_tr @ w_sc, axis=1)))
        w_smol[nm] = w_sc
        w_scale_meta[nm] = {"raw_med_xw_norm": round(raw_med, 4), "scaled_med_xw_norm": round(sc_med, 4)}
        print(f"  [scale] {nm} ({w_sc.shape}): med||XW|| {raw_med:.3f} -> {sc_med:.4f}", flush=True)

    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    p0_tr_s: Dict[int, List[np.ndarray]] = {}
    for dL in (18, 24):
        p0_tr_s[dL] = [np.exp(forward_prefix_batch_lps(s_eng, [splice_after_sink(tr_rx_s[i][dL], np.zeros((4, 576), dtype=np.float32))], dL)[0]).astype(np.float32) for i in range(len(v2_s["train_tasks"]))]

    for nm, sL, dL, _ in SMOL_SPECS:
        net_chk = PrefixLoRAStitcher(w_smol[nm], dst_norms_s[dL], seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        gc_s = verify_smol_grads_at_layer(s_eng, dL, nm, net_chk, tr_f_s[sL][1], tr_rx_s[1][dL], v2_s["train_tasks"][1]["target_id"], p0_tr_s[dL][1])
        grad_checks.update(gc_s)
        print(f"  [grad OK] {nm} ({net_chk.n_params()}p): {gc_s}", flush=True)

    if not args.check_grads:
        net_z = PrefixLoRAStitcher(w_smol["P4_ridge_S24"], dst_norms_s[24], seed=0)
        ev_ns_v2 = eval_smol_at_layer(s_eng, 24, [np.zeros((4, 576), dtype=np.float32) for _ in v2_s["heldout_tasks"]], v2_s["heldout_tasks"], pm_v2, ho_rx_s, net=net_z, track_copy_anc=False)
        ev_ns_oot = eval_smol_at_layer(s_eng, 24, [np.zeros((4, 576), dtype=np.float32) for _ in oot_s["tasks"]], oot_s["tasks"], pm_oot, oot_rx_s, net=net_z, track_copy_anc=False)
        ev_ns_v2["delta_w_fro"] = 0.0
        ev_ns_oot["delta_w_fro"] = 0.0
        for _ in SEEDS:
            res_v2["nosnd_S24"].append(ev_ns_v2)
            res_oot["nosnd_S24"].append(ev_ns_oot)

        n_tr = len(v2_s["train_tasks"])
        tr_tids_s = [t["target_id"] for t in v2_s["train_tasks"]]
        for a_idx, (nm, sL, dL, _) in enumerate(SMOL_SPECS):
            t_arm = time.perf_counter()
            print(f"  [ARM {nm}] Pythia L{sL} -> SmolLM2 L{dL} ({30 - dL}L left)", flush=True)
            for sd in SEEDS:
                ck_path = CKPT_DIR / f"{nm}_s{sd}.json"
                if ck_path.exists():
                    ck = json.loads(ck_path.read_text(encoding="utf-8"))
                    if ck.get("run_signature") in accept_sigs:
                        res_v2[nm].append(ck["v2"])
                        res_oot[nm].append(ck["oot"])
                        print(f"    s={sd}: [CACHED] v2 d={np.mean(ck['v2']['delta_sym']):+.3f} OOT d={np.mean(ck['oot']['delta_sym']):+.3f}", flush=True)
                        continue
                net = PrefixLoRAStitcher(w_smol[nm], dst_norms_s[dL], seed=derive_stream_seed(sd, 18100 + a_idx * 10))
                rng_tr = derive_stream_rng(sd, 18200 + a_idx * 10)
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
                            p_s, c_s_l = net.forward_slots(tr_f_s[sL][int(idx)])
                            caches.append(c_s_l)
                            h_list.append(splice_after_sink(tr_rx_s[int(idx)][dL], p_s))
                            k_lens.append(int(p_s.shape[0]))
                            btids.append(tr_tids_s[int(idx)])
                            bp0.append(p0_tr_s[dL][int(idx)])
                        _, _, dh_ps = partial_fwd_bwd_prefix_batch_kl(s_eng, h_list, k_lens, dL, btids, bp0, KL_BETA)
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
                ev_v2 = eval_smol_at_layer(s_eng, dL, [net.forward_slots(x)[0] for x in ho_f_s[sL]], v2_s["heldout_tasks"], pm_v2, ho_rx_s, net=net, track_copy_anc=True)
                ev_oot = eval_smol_at_layer(s_eng, dL, [net.forward_slots(x)[0] for x in oot_f_s[sL]], oot_s["tasks"], pm_oot, oot_rx_s, net=net, track_copy_anc=False)
                ev_v2["delta_w_fro"] = dw
                ev_oot["delta_w_fro"] = dw
                tmp_p = ck_path.with_suffix(".tmp")
                tmp_p.write_text(json.dumps({"run_signature": sig, "arm": nm, "seed": sd, "n_params": net.n_params(), "v2": ev_v2, "oot": ev_oot}), encoding="utf-8")
                tmp_p.replace(ck_path)
                res_v2[nm].append(ev_v2)
                res_oot[nm].append(ev_oot)
                print(
                    f"    s={sd}: v2 T1/T5={ev_v2['top1_pct']:4.1f}/{ev_v2['top5_pct']:4.1f}% bin={ev_v2['binary_pair_acc_pct']:5.1f}% "
                    f"logP={ev_v2['mean_target_logp']:+.2f} d={np.mean(ev_v2['delta_sym']):+.3f} ||dW||={dw:.3f} | "
                    f"OOT T1/T5={ev_oot['top1_pct']:4.1f}/{ev_oot['top5_pct']:4.1f}% bin={ev_oot['binary_pair_acc_pct']:5.1f}% d={np.mean(ev_oot['delta_sym']):+.3f}",
                    flush=True,
                )
            print(f"    [{nm}] done in {time.perf_counter()-t_arm:.1f}s", flush=True)
    del s_eng
    gc.collect()

    # ================= PART 2: Qwen2.5-0.5B L16 companion =================
    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    v2_q = json.loads(json.dumps(v2))
    oot_q = json.loads(json.dumps(oot))
    for sk in ("train_tasks", "heldout_tasks"):
        for t in v2_q[sk]:
            t["target_id"] = int(q_tok.encode(" " + t["target"])[0])
            t["alt_id"] = int(q_tok.encode(" " + t["alt_target"])[0])
    for t in oot_q["tasks"]:
        t["target_id"] = int(q_tok.encode(" " + t["target"])[0])
        t["alt_id"] = int(q_tok.encode(" " + t["alt_target"])[0])

    qz = np.load(QWEN_RECV_NPZ)
    tr_rx_q = _unpack_bounds(qz, "tr", (16,))
    ho_rx_q = _unpack_bounds(qz, "ho", (16,))
    oot_rx_q = _unpack_bounds(qz, "oot", (16,))
    dst_norm_q16 = float(np.median([np.linalg.norm(b[16][t]) for b in tr_rx_q for t in range(1, b[16].shape[0])]))

    w_qwen: Dict[str, np.ndarray] = {}
    X_tr_q = np.concatenate(tr_f_q4, axis=0)
    for nm, _sL, _dL, mkey in QWEN_SPECS:
        w_raw = c27[mkey].astype(np.float32)
        raw_med = float(np.median(np.linalg.norm(X_tr_q @ w_raw, axis=1)))
        w_sc = (w_raw / np.float32(raw_med + 1e-12)).astype(np.float32)
        sc_med = float(np.median(np.linalg.norm(X_tr_q @ w_sc, axis=1)))
        w_qwen[nm] = w_sc
        w_scale_meta[nm] = {"raw_med_xw_norm": round(raw_med, 4), "scaled_med_xw_norm": round(sc_med, 4)}
        print(f"  [scale] {nm} ({w_sc.shape}): med||XW|| {raw_med:.3f} -> {sc_med:.4f}", flush=True)

    q_emb_mm = load_qwen_emb_f32_mmap(create_if_missing=True)
    q_eng = QwenReceiverEngine(tail_start=16, emb_f32=q_emb_mm)
    p0_tr_q16 = [np.exp(forward_qwen_prefix_batch_lps(q_eng, [splice_after_sink(tr_rx_q[i][16], np.zeros((4, 896), dtype=np.float32))], 16)[0]).astype(np.float32) for i in range(len(v2_q["train_tasks"]))]

    for nm, _sL, dL, _ in QWEN_SPECS:
        net_chk = PrefixLoRAStitcher(w_qwen[nm], dst_norm_q16, seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        gc_q = verify_arm_grads_at_layer(q_eng, dL, nm, net_chk, tr_f_q4[1], tr_rx_q[1][dL], v2_q["train_tasks"][1]["target_id"], p0_tr_q16[1])
        grad_checks.update(gc_q)
        print(f"  [grad OK] {nm} ({net_chk.n_params()}p): {gc_q}", flush=True)

    if args.check_grads:
        print(f"[CR29] --check-grads PASSED ({len(grad_checks)}/{len(grad_checks)} checks < 0.01).", flush=True)
        return 0

    n_tr = len(v2_q["train_tasks"])
    tr_tids_q = [t["target_id"] for t in v2_q["train_tasks"]]
    for a_idx, (nm, sL, dL, _) in enumerate(QWEN_SPECS):
        t_arm = time.perf_counter()
        print(f"  [ARM {nm}] Pythia L{sL} -> Qwen2.5 L{dL} (8L left)", flush=True)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") in accept_sigs:
                    res_v2[nm].append(ck["v2"])
                    res_oot[nm].append(ck["oot"])
                    print(f"    s={sd}: [CACHED] v2 d={np.mean(ck['v2']['delta_sym']):+.3f} OOT d={np.mean(ck['oot']['delta_sym']):+.3f}", flush=True)
                    continue
            net = PrefixLoRAStitcher(w_qwen[nm], dst_norm_q16, seed=derive_stream_seed(sd, 18500 + a_idx * 10))
            rng_tr = derive_stream_rng(sd, 18600 + a_idx * 10)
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
                        p_s, c_s_l = net.forward_slots(tr_f_q4[int(idx)])
                        caches.append(c_s_l)
                        h_list.append(splice_after_sink(tr_rx_q[int(idx)][dL], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        btids.append(tr_tids_q[int(idx)])
                        bp0.append(p0_tr_q16[int(idx)])
                    _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, h_list, k_lens, dL, btids, bp0, KL_BETA)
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
            ev_v2 = eval_at_layer(q_eng, dL, [net.forward_slots(x)[0] for x in ho_f_q4], v2_q["heldout_tasks"], pm_v2, ho_rx_q, net=net, track_copy_anc=True)
            ev_oot = eval_at_layer(q_eng, dL, [net.forward_slots(x)[0] for x in oot_f_q4], oot_q["tasks"], pm_oot, oot_rx_q, net=net, track_copy_anc=False)
            ev_v2["delta_w_fro"] = dw
            ev_oot["delta_w_fro"] = dw
            tmp_p = ck_path.with_suffix(".tmp")
            tmp_p.write_text(json.dumps({"run_signature": sig, "arm": nm, "seed": sd, "n_params": net.n_params(), "v2": ev_v2, "oot": ev_oot}), encoding="utf-8")
            tmp_p.replace(ck_path)
            res_v2[nm].append(ev_v2)
            res_oot[nm].append(ev_oot)
            print(
                f"    s={sd}: v2 T1/T5={ev_v2['top1_pct']:4.1f}/{ev_v2['top5_pct']:4.1f}% bin={ev_v2['binary_pair_acc_pct']:5.1f}% "
                f"logP={ev_v2['mean_target_logp']:+.2f} d={np.mean(ev_v2['delta_sym']):+.3f} ||dW||={dw:.3f} | "
                f"OOT T1/T5={ev_oot['top1_pct']:4.1f}/{ev_oot['top5_pct']:4.1f}% bin={ev_oot['binary_pair_acc_pct']:5.1f}% d={np.mean(ev_oot['delta_sym']):+.3f}",
                flush=True,
            )
        print(f"    [{nm}] done in {time.perf_counter()-t_arm:.1f}s", flush=True)

    def summarize(res_map: Mapping[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for nm in ALL_KEYS:
            rs = res_map[nm]
            np_val = 0 if nm == "nosnd_S24" else (11266 if "Q16" in nm else 8706)
            out[nm] = {
                "n_params": np_val,
                "wire_bytes_fp16": 0 if nm == "nosnd_S24" else 4096,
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

    def mat_agg(mat: np.ndarray, fams: List[str], fams_order: tuple, h_idx: int) -> Dict[str, Any]:
        seed_means = mat.mean(axis=1).tolist()
        item_eff = mat.mean(axis=0)
        pf = {fam: round(float(np.mean([item_eff[i] for i, f in enumerate(fams) if f == fam])), 6) for fam in fams_order}
        return {
            "seed_means": seed_means,
            "seed_t_ci95": student_t_ci95(seed_means),
            "item_bootstrap_ci95": stratified_bootstrap_ci95_fams(item_eff, fams, h_idx),
            "per_family_means": pf,
            "positive_seeds": int(sum(1 for v in seed_means if v > 0.0)),
            "_item_eff": item_eff,
        }

    vm_ds = {k: np.asarray([r["delta_sym"] for r in res_v2[k]], dtype=np.float64) for k in ALL_KEYS}
    vm_lp = {k: np.asarray([r["gold_target_logp"] for r in res_v2[k]], dtype=np.float64) for k in ALL_KEYS}
    om_ds = {k: np.asarray([r["delta_sym"] for r in res_oot[k]], dtype=np.float64) for k in ALL_KEYS}

    aggs: Dict[str, Any] = {
        "H1_v2_P4_ridge_S24_dsym": mat_agg(vm_ds["P4_ridge_S24"], v2_fams, FAMILIES, 0),
        "H2_v2_S24_ridge_minus_orth_logp": mat_agg(vm_lp["P4_ridge_S24"] - vm_lp["P4_orth_S24"], v2_fams, FAMILIES, 1),
        "H3_v2_P4r_S24_minus_S18_logp": mat_agg(vm_lp["P4_ridge_S24"] - vm_lp["P4_ridge_S18"], v2_fams, FAMILIES, 2),
        "H4_v2_Q16_ridge_minus_orth_logp": mat_agg(vm_lp["P4_ridge_Q16"] - vm_lp["P4_orth_Q16"], v2_fams, FAMILIES, 3),
        "EXP_v2_P4rS24_minus_nosnd_logp": mat_agg(vm_lp["P4_ridge_S24"] - vm_lp["nosnd_S24"], v2_fams, FAMILIES, 10),
        "EXP_v2_P5_minus_P4_S24_dsym": mat_agg(vm_ds["P5_ridge_S24"] - vm_ds["P4_ridge_S24"], v2_fams, FAMILIES, 11),
        "EXP_oot_P4r_minus_P4o_Q16_dsym": mat_agg(om_ds["P4_ridge_Q16"] - om_ds["P4_orth_Q16"], oot_fams, OOT_FAMILIES, 12),
    }
    for hi_o, ak in enumerate(ALL_KEYS):
        aggs[f"EXP_v2_{ak}_dsym"] = mat_agg(vm_ds[ak], v2_fams, FAMILIES, 20 + hi_o)
        aggs[f"EXP_oot_{ak}_dsym"] = mat_agg(om_ds[ak], oot_fams, OOT_FAMILIES, 30 + hi_o)

    pair_specs = {
        "H1_v2_P4_ridge_S24_dsym": True,
        "H2_v2_S24_ridge_minus_orth_logp": False,
        "H3_v2_P4r_S24_minus_S18_logp": False,
        "H4_v2_Q16_ridge_minus_orth_logp": False,
    }
    h_keys = ["H1_v2_P4_ridge_S24_dsym", "H2_v2_S24_ridge_minus_orth_logp", "H3_v2_P4r_S24_minus_S18_logp", "H4_v2_Q16_ridge_minus_orth_logp"]
    raw_ps, pair_raw_ps = [], []
    for hi, hk in enumerate(h_keys):
        item_eff = aggs[hk]["_item_eff"]
        sf = sign_flip_pvalue(item_eff, hi)
        aggs[hk]["sign_flip"] = sf
        raw_ps.append(float(sf["p_value"]))
        if pair_specs[hk]:
            pl = pair_level_summary(item_eff, v2_pids, fams=v2_fams, alternative="greater", effect_index=hi)
        else:
            pvals, upids, upfams = _pair_avg(item_eff, v2_pids, v2_fams)
            pl = pair_level_summary(
                [v for v in pvals for _ in (0, 1)],
                [p for p in upids for _ in (0, 1)],
                fams=[f for f in upfams for _ in (0, 1)],
                alternative="greater",
                effect_index=hi,
            )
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

    ctx_copy: Dict[str, Dict[str, float]] = {}
    for nm in tuple(a[0] for a in SMOL_SPECS) + tuple(a[0] for a in QWEN_SPECS):
        rs = [r["ctx_anc_copy"] for r in res_v2[nm]]
        ctx_copy[nm] = {k: round(float(np.mean([x[k] for x in rs])), 2) for k in ("alt_gt_tgt_pct", "alt_top1_pct", "alt_top5_pct", "tgt_top5_pct", "alt_minus_tgt_logp")}

    r2s = {
        "P4_S24_orth": round(float(c29_meta["maps"]["P4_to_S24"]["orth_val_r2_centered"]), 5),
        "P4_S24_ridge": round(float(c29_meta["maps"]["P4_to_S24"]["ridge_val_r2_centered"]), 5),
        "P4_S18_orth": round(float(c29_meta["maps"]["P4_to_S18"]["orth_val_r2_centered"]), 5),
        "P4_S18_ridge": round(float(c29_meta["maps"]["P4_to_S18"]["ridge_val_r2_centered"]), 5),
        "P5_S24_orth": round(float(c29_meta["maps"]["P5_to_S24"]["orth_val_r2_centered"]), 5),
        "P5_S24_ridge": round(float(c29_meta["maps"]["P5_to_S24"]["ridge_val_r2_centered"]), 5),
        "P4_Q16_orth": round(float(c27_meta["maps"]["P4_to_Q16"]["orth_val_r2_centered"]), 5),
        "P4_Q16_ridge": round(float(c27_meta["maps"]["P4_to_Q16"]["ridge_val_r2_centered"]), 5),
    }

    out_png = ASSETS_DIR / "causal_relay_29_pythia_smol_and_q16.png"
    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/29.0",
        "study_id": "CAUSAL-RELAY-29",
        "direction": "Symmetric Pythia-70M (GPT-NeoX) -> SmolLM2-135M L{18,24} + P4_ridge_Q16 vs P4_orth_Q16",
        "run_signature": sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "internal_self_reported",
        "pytorch_reference_parity_verified": False,
        "parity_disclosure": c29_meta["parity_disclosure"],
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "design": {
            "sender_repo": "EleutherAI/pythia-70m",
            "sender_revision": PYTHIA_REV,
            "sender_sha256": c29_meta["pythia_sha256"],
            "n_fit_aligned_pairs_smol": c29_meta["n_fit_aligned_pairs"],
            "n_val_aligned_pairs_smol": c29_meta["n_val_aligned_pairs"],
            "v2_split_sha256": EXPECTED_SPLIT_SHA,
            "oot_split_sha256": EXPECTED_OOT_SHA,
            "dst_norms_smol": {str(k): round(v, 4) for k, v in dst_norms_s.items()},
            "dst_norm_q16": round(dst_norm_q16, 4),
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "kl_beta": KL_BETA,
            "wd": LORA_WD,
            "lr_start": LORA_LR_START,
            "lr_end": LORA_LR_END,
            "thresholds_nats": THRESHOLDS,
            "neutral_r2": r2s,
            "w_train_scaling": w_scale_meta,
            "grad_checks": grad_checks,
        },
        "v2_summary_5seed": summarize(res_v2),
        "oot_summary_5seed": summarize(res_oot),
        "ctx_anc_copy_head_audit": ctx_copy,
        "aggregates": aggs,
        "hypotheses": hypotheses,
        "figure_path": "assets/causal_relay_29_pythia_smol_and_q16.png",
    }
    out_json = BENCH_DIR / "causal_relay_29_report.json"
    write_strict_json(out_json, rep)
    fig_sha: str | None = None
    try:
        fig_sha = render_chart_29(rep, out_png)
        rep["figure_sha256"] = fig_sha
        write_strict_json(out_json, rep)
    except Exception as exc:
        print(f"[CR29] WARNING: chart rendering failed ({exc}); report JSON already saved.", flush=True)

    print(f"\n[CR29] DONE in {rep['runtime_seconds']:.1f}s -> {out_json}", flush=True)
    for hname, hk in zip(("H1", "H2", "H3", "H4"), h_keys):
        a = aggs[hk]
        ci = a["seed_t_ci95"]
        h = hypotheses[hname]
        print(
            f"  {hname} ({hk}): {ci['mean']:+.4f} t=[{ci['low']:+.4f},{ci['high']:+.4f}] "
            f"({a['positive_seeds']}/5, pair Holm p={a['pair_level_holm_p_value']:.5f}) -> {'PASS' if h['supported'] else 'FAIL'} {h['failed_criteria']}",
            flush=True,
        )
    print(f"  figure_sha256={fig_sha}", flush=True)
    print(f"  report_sha256={file_sha256(out_json)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
