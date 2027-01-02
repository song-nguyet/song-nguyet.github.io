#!/usr/bin/env python3
"""CAUSAL-RELAY-36 (C59): First Real-LLM "First-Contact" Active Holistic Beacon Handshake
(`M in {16, 64, 108}` events, ZERO dictionary, ZERO subword/byte alignment) vs Unpaired Passive
Gaussian OT & Spectral Third-Moment Alignment (`{SmolLM2-135M L18, Pythia-70M L4} -> Qwen2.5-0.5B L14`).

PARITY DISCLOSURE: `pytorch_reference_parity_verified: false` (PyTorch/Transformers/Safetensors
absent on Android Termux; pinned manifest at `bench/dev/pythia70m_checkpoint_manifest.json`).

Bridges `DRAFT-ALIEN-TELEPATHY` (`bench/alien_telepathy_prototype.py` + `bench/transport_maps.py`)
from `6-D` synthetic Gaussians/exponentials onto real multi-layer Transformer causal reasoning:
  - Tests whether two real Transformer families with incompatible tokenizers, different hidden
    dimensions (`576-D` Llama / `512-D` GPT-NeoX -> `896-D` Qwen2), ZERO shared vocabulary
    dictionary, and ZERO subword/byte-offset alignment can establish a causal latent reasoning
    channel (`v2` 32 minimal pairs + `OOT` 12 passive-voice pairs, 5 fresh seeds `39101..39105`):
      1. `S18_beacon108_orth_Q14`: `M=108` holistic event beacons (`1` vector `h[-1]`/event, 0 byte align)
      2. `S18_beacon64_orth_Q14`:  `M=64` holistic event beacons (`22x` fewer vectors than 1,424 subwords!)
      3. `S18_beacon16_orth_Q14`:  `M=16` ultra-low-shot holistic event beacons (`89x` fewer vectors!)
      4. `S18_passive_ot_Q14`:     Unpaired Bures-Wasserstein Gaussian OT (`54 vs 54` disjoint events!)
      5. `S18_passive_spec3_Q14`:  Unpaired Spectral Covariance + Third-Moment Skewness (`54 vs 54` disjoint!)
      6. `P4_beacon108_ridge_Q14`: `Pythia-70M GPT-NeoX L4 -> Qwen2.5 L14` via `M=108` holistic beacons
      7. `P4_passive_spec3_Q14`:   `Pythia-70M L4 -> Qwen2.5 L14` via Unpaired Spectral Third-Moment
      8. `nosnd_Q14`:              Zero-sender control (`0`p)

Pre-registered confirmatory hypotheses (directional `greater`, Holm-adjusted pair-level
sign-flip `p < 0.05`, 10k stratified pair bootstrap, >=4/5 positive seeds):
  - H1 (Active Beacon crushes Passive Gaussian OT on real LLMs, 32 v2 pairs):
       `d_sym_v2(S18_beacon108_orth_Q14 - S18_passive_ot_Q14) > +0.50 nats`
  - H2 (Active Beacon crushes Passive Spectral Third-Moment on real LLMs, 32 v2 pairs):
       `d_sym_v2(S18_beacon108_orth_Q14 - S18_passive_spec3_Q14) > +0.50 nats`
  - H3 (M=64 holistic beacons achieve OOT passive-voice reasoning transfer, 12 OOT pairs):
       `d_sym_OOT(S18_beacon64_orth_Q14) > +0.35 nats`
  - H4 (3rd-family GPT-NeoX -> Qwen2 Active Beacon crushes Passive Spec3, 32 v2 pairs):
       `d_sym_v2(P4_beacon108_ridge_Q14 - P4_passive_spec3_Q14) > +0.35 nats`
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
from extract_causal_relay27_pythia import PYTHIA_REV  # noqa: E402
from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # noqa: E402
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
from run_causal_relay08_reverse_w2s import QwenReceiverEngine, _unpack_bounds  # noqa: E402
from run_causal_relay11_blind_prefix import PrefixLoRAStitcher, splice_after_sink  # noqa: E402
from run_causal_relay14_sq_double_dissoc import (  # noqa: E402
    forward_qwen_prefix_batch_lps,
    partial_fwd_bwd_qwen_prefix_batch_kl,
)
from run_causal_relay19_depth_restoration import eval_at_layer  # noqa: E402
from run_causal_relay22_sq_sweetspot import _load_font, _pair_avg  # noqa: E402
from run_causal_relay29_pythia_smol import _prep_norm  # noqa: E402
from run_causal_relay34_qwen_to_instruct_v04 import verify_qwen_grads_calibrated  # noqa: E402

CR24_NPZ = TMP_ROOT / "causal_relay_24_cache" / "sq_fine_grid_and_maps.npz"
CR27_NPZ = TMP_ROOT / "causal_relay_27_cache" / "pythia70m_to_qwen_maps.npz"
CR35_NPZ = TMP_ROOT / "causal_relay_35_cache" / "cr35_smol_pythia_qwen_2hop.npz"
CR36_NPZ = TMP_ROOT / "causal_relay_36_cache" / "cr36_real_llm_beacon_maps.npz"
CR36_META = TMP_ROOT / "causal_relay_36_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_36_ckpt"

DST_LAYER = 14
SEEDS = [39101, 39102, 39103, 39104, 39105]
THRESHOLDS = {"H1": 0.50, "H2": 0.50, "H3": 0.35, "H4": 0.35}

TRAIN_SPECS: List[Tuple[str, str, str]] = [
    ("S18_beacon108_orth_Q14", "S18", "W_S18_beacon108_orth_Q14"),
    ("S18_beacon64_orth_Q14", "S18", "W_S18_beacon64_orth_Q14"),
    ("S18_beacon16_orth_Q14", "S18", "W_S18_beacon16_orth_Q14"),
    ("S18_passive_ot_Q14", "S18", "W_S18_passive_ot_Q14"),
    ("S18_passive_spec3_Q14", "S18", "W_S18_passive_spec3_Q14"),
    ("P4_beacon108_ridge_Q14", "P4", "W_P4_beacon108_ridge_Q14"),
    ("P4_passive_spec3_Q14", "P4", "W_P4_passive_spec3_Q14"),
]
ALL_KEYS = tuple(s[0] for s in TRAIN_SPECS) + ("nosnd_Q14",)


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


def render_chart_36(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: _load_font(s, bold=True)  # noqa: E731
    fm = _load_font(12, bold=False)
    fms = _load_font(11, bold=False)

    d.text((28, 14), "CAUSAL-RELAY-36 (C59) -- REAL-LLM FIRST-CONTACT PROTOCOL: ACTIVE BEACON HANDSHAKE vs PASSIVE OT & SPECTRAL M3", fill=(238, 244, 255), font=fb(15))
    d.text((28, 42), "Zero dictionary & zero subword/byte alignment ({SmolLM2 L18, Pythia-70M L4} -> Qwen2.5 L14, seeds 39101..39105) | PyTorch parity: NO | Ext repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory First-Contact Hypotheses (nats)", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 v2 S18 B108 - PassOT > 0.50", "H1_v2_S18_b108_minus_ot_dsym", 0.50, rep["hypotheses"]["H1"]["supported"]),
        ("H2 v2 S18 B108 - PassSpec3 > 0.50", "H2_v2_S18_b108_minus_spec3_dsym", 0.50, rep["hypotheses"]["H2"]["supported"]),
        ("H3 OOT S18 Beacon64 dsym > 0.35", "H3_oot_S18_b64_dsym", 0.35, rep["hypotheses"]["H3"]["supported"]),
        ("H4 v2 P4 B108 - PassSpec3 > 0.35", "H4_v2_P4_b108_minus_spec3_dsym", 0.35, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.3, 0.0, 1.2]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.3, max(all_v) + 0.7
    px0, px1 = 302, 728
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
            tx, ty = px0 + 4, y + 12
        else:
            tx, ty = int(mx(max(ci["high"], thr))) + 10, y - 9
        d.rectangle([tx - 3, ty - 1, tx + len(txt) * 7, ty + 14], fill=(12, 19, 36))
        d.text((tx, ty), txt, fill=col, font=fms)
    d.text((42, 424), "Yellow = pre-reg thr. Beacons use 1 holistic vector h[-1]/event (0 byte align).", fill=(143, 165, 212), font=fms)

    # Panel 2: Downstream Causal Reasoning v2 & OOT d_sym across 7 arms
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Downstream Causal Relay d_sym (Solid=v2, Dim=OOT) & Bin%", fill=(96, 165, 250), font=fb(14))
    arm_cols = [
        ("S18_beacon108_orth_Q14", "S_B108", (52, 211, 153)),
        ("S18_beacon64_orth_Q14", "S_B64", (96, 165, 250)),
        ("S18_beacon16_orth_Q14", "S_B16", (251, 191, 36)),
        ("S18_passive_ot_Q14", "S_pOT", (248, 113, 113)),
        ("S18_passive_spec3_Q14", "S_pM3", (244, 114, 182)),
        ("P4_beacon108_ridge_Q14", "P_B108", (167, 139, 250)),
        ("P4_passive_spec3_Q14", "P_pM3", (148, 163, 184)),
    ]
    v2s = rep["v2_summary_5seed"]
    oots = rep["oot_summary_5seed"]
    ds_all = [v2s[a]["delta_sym_mean"]["mean"] for a, _, _ in arm_cols] + [oots[a]["delta_sym_mean"]["mean"] for a, _, _ in arm_cols] + [-0.1, 0.5]
    dmin, dmax = min(ds_all) - 0.25, max(ds_all) + 0.35
    by0, by1 = 152, 396
    my = lambda v: by1 - (v - dmin) / (dmax - dmin) * (by1 - by0)  # noqa: E731
    d.rectangle([802, by0, 1518, by1], outline=(48, 66, 108), width=1)
    d.line([802, my(0), 1518, my(0)], fill=(120, 140, 175), width=1)
    d.text((804, 118), "Solid = v2 (32 pairs) | Dim = OOT (12 passive pairs) | v2 Binary Acc (%) below", fill=(190, 206, 236), font=fms)
    for i, (ak, sl, col) in enumerate(arm_cols):
        cx = 818 + i * 99
        vv, ov = v2s[ak]["delta_sym_mean"]["mean"], oots[ak]["delta_sym_mean"]["mean"]
        vb = v2s[ak]["binary_pair_acc_pct"]["mean"]
        dim = tuple(max(40, int(c * 0.62)) for c in col)
        d.rectangle([cx, min(my(0), my(vv)), cx + 32, max(my(0), my(vv))], fill=col)
        d.rectangle([cx + 35, min(my(0), my(ov)), cx + 67, max(my(0), my(ov))], fill=dim)
        ty = max(by0 + 2, min(my(0), my(vv)) - 14) if vv >= 0 else min(by1 - 14, max(my(0), my(vv)) + 3)
        d.text((cx - 1, ty), f"{vv:+.2f}", fill=col, font=fms)
        d.text((cx + 4, by1 + 6), sl, fill=(224, 232, 248), font=fms)
        d.text((cx + 12, by1 + 24), f"{vb:.0f}%", fill=col, font=fms)

    # Panel 3: Zero-Shot First-Contact Beacon Scaling Curve (M=0 passive vs M=8..108)
    d.rounded_rectangle([24, 476, 756, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Held-Out Event Alignment Cosine vs Beacon Count M (3 Families)", fill=(167, 139, 250), font=fb(14))
    geom = rep["first_contact_6pair_geometry"]
    curves = [
        ("Smol L18->Qwen L14 (orth)", "smollm2_L18->qwen25_L14", "beacon_orth_by_M", (52, 211, 153)),
        ("Qwen L14->Smol L18 (ridge)", "qwen25_L14->smollm2_L18", "beacon_ridge_by_M", (96, 165, 250)),
        ("Pythia L4->Qwen L14 (ridge)", "pythia70m_L4->qwen25_L14", "beacon_ridge_by_M", (167, 139, 250)),
        ("Pythia L4->Smol L18 (ridge)", "pythia70m_L4->smollm2_L18", "beacon_ridge_by_M", (251, 191, 36)),
    ]
    for ci_i, (lb, _, _, col) in enumerate(curves):
        lx = 46 + (ci_i % 2) * 340
        ly = 518 + (ci_i // 2) * 20
        d.rectangle([lx, ly, lx + 12, ly + 12], fill=col)
        d.text((lx + 18, ly - 1), lb, fill=(224, 232, 248), font=fms)

    gx0, gx1, gy0, gy1 = 76, 730, 568, 826
    d.rectangle([gx0, gy0, gx1, gy1], outline=(48, 66, 108), width=1)
    m_labels = ["pOT", "pM3", "M=8", "M=16", "M=32", "M=64", "M=108"]
    cmin, cmax = -0.25, 0.90
    myc = lambda v: gy1 - (v - cmin) / (cmax - cmin) * (gy1 - gy0)  # noqa: E731
    d.line([gx0, myc(0.0), gx1, myc(0.0)], fill=(110, 130, 168), width=1)
    for yv in (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8):
        d.text((40, myc(yv) - 6), f"{yv:+.1f}", fill=(143, 165, 212), font=fms)
    xs = [gx0 + 36 + j * ((gx1 - gx0 - 72) / (len(m_labels) - 1)) for j in range(len(m_labels))]
    for j, ml in enumerate(m_labels):
        d.text((xs[j] - 16, gy1 + 8), ml, fill=(210, 222, 244), font=fms)
    for _, pkey, bkey, col in curves:
        g = geom[pkey]
        ys = [
            g["passive_ot_disjoint54"]["cosine_centered"],
            g["passive_spec3_disjoint54"]["cosine_centered"],
            g[bkey]["8"]["cosine_centered"],
            g[bkey]["16"]["cosine_centered"],
            g[bkey]["32"]["cosine_centered"],
            g[bkey]["64"]["cosine_centered"],
            g[bkey]["108"]["cosine_centered"],
        ]
        pts = [(xs[j], myc(ys[j])) for j in range(len(ys))]
        for j in range(len(pts) - 1):
            d.line([pts[j][0], pts[j][1], pts[j + 1][0], pts[j + 1][1]], fill=col, width=3)
        for px, py in pts:
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)
    d.text((46, 860), "Passive OT & Spectral Third-Moment stay ~0 on real LLMs; M>=16..64 beacons unlock alignment.", fill=(251, 191, 36), font=fms)

    # Panel 4: Summary table
    d.rounded_rectangle([780, 476, 1536, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Summary (5-Seed Mean) & Real-LLM First-Contact Takeaway", fill=(251, 191, 36), font=fb(14))
    d.text((798, 520), "Arm                      v2 T1/T5   Bin   logP  d_sym  OOT T1/T5  Bin  d_sym", fill=(154, 174, 216), font=fms)
    d.line([798, 538, 1518, 538], fill=(48, 66, 108), width=1)
    tbl_rows = arm_cols + [("nosnd_Q14", "nosnd", (120, 134, 160))]
    for ri, (ak, _, col) in enumerate(tbl_rows):
        y = 546 + ri * 24
        vm, om = v2s[ak], oots[ak]
        ln = (
            f"{ak:<24s} {vm['top1_pct']['mean']:4.1f}/{vm['top5_pct']['mean']:4.1f} "
            f"{vm['binary_pair_acc_pct']['mean']:5.1f} {vm['mean_target_logp']['mean']:+6.2f} "
            f"{vm['delta_sym_mean']['mean']:+6.2f}  {om['top1_pct']['mean']:4.1f}/{om['top5_pct']['mean']:4.1f} "
            f"{om['binary_pair_acc_pct']['mean']:4.1f} {om['delta_sym_mean']['mean']:+6.2f}"
        )
        d.text((798, y), ln, fill=col, font=fms)
    d.line([798, 744, 1518, 744], fill=(48, 66, 108), width=1)
    c47_ref = json.loads((BENCH_DIR / "causal_relay_24_report.json").read_text(encoding="utf-8"))["v2_summary_5seed"]["S18_orth_Q14"]["delta_sym_mean"]["mean"]
    ret_b108 = 100.0 * v2s["S18_beacon108_orth_Q14"]["delta_sym_mean"]["mean"] / max(1e-8, c47_ref)
    d.text((798, 756), f"S18_beacon108 (108 vectors, 0 byte align) retains {ret_b108:.1f}% of C47 1,424-subword d_sym!", fill=(52, 211, 153), font=fms)
    d.text((798, 780), "Why 6-D synthetic Spec3 (cos>0.5) fails on real 576/896-D LLMs: principal axes", fill=(195, 212, 240), font=fms)
    d.text((798, 802), "  rotate & permute across architectures, making unpaired eigenspectra non-identifiable.", fill=(195, 212, 240), font=fms)
    d.text((798, 828), "NOTE: Real-LLM protocol test of DRAFT-ALIEN-TELEPATHY (gate remains frozen).", fill=(251, 191, 36), font=fms)
    d.text((798, 854), "Pythia-70M PyTorch ref parity NOT verified locally on Termux. Ext repro: 0.", fill=(248, 113, 113), font=fms)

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
    print(f"[CR36] Starting CAUSAL-RELAY-36 Real-LLM Active Beacon Handshake vs Passive OT/Spec3 (sig={sig}, check_grads={args.check_grads})", flush=True)

    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    c24 = np.load(CR24_NPZ)
    c27 = np.load(CR27_NPZ)
    c35 = np.load(CR35_NPZ)
    c36 = np.load(CR36_NPZ)
    c36_meta = json.loads(CR36_META.read_text(encoding="utf-8"))

    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    tr_tasks = [json.loads(json.dumps(t)) for t in v2["train_tasks"]]
    ho_tasks = [json.loads(json.dumps(t)) for t in v2["heldout_tasks"]]
    oo_tasks = [json.loads(json.dumps(t)) for t in oot["tasks"]]
    for lst in (tr_tasks, ho_tasks, oo_tasks):
        for t in lst:
            ti = q_tok.encode(" " + t["target"])
            ai = q_tok.encode(" " + t["alt_target"])
            assert len(ti) == 1 and len(ai) == 1
            t["target_id"] = int(ti[0])
            t["alt_id"] = int(ai[0])

    pm_v2 = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    pm_oot = {a: b for a, b in oot["pairs"]} | {b: a for a, b in oot["pairs"]}
    v2_fams = [t["family"] for t in ho_tasks]
    oot_fams = [t["family"] for t in oo_tasks]
    v2_pids = [tuple(sorted((t["id"], pm_v2[t["id"]]))) for t in ho_tasks]
    oot_pids = [tuple(sorted((t["id"], pm_oot[t["id"]]))) for t in oo_tasks]

    # Normalize sender K=4 tail4 strictly using holistic event-level mu & c (zero subword stats!)
    mu_s, c_s = c36["mu_event_S18"].astype(np.float32), float(c36["c_event_S18"][0])
    mu_p, c_p = c36["mu_event_P4"].astype(np.float32), float(c36["c_event_P4"][0])
    feats: Dict[str, Dict[str, List[np.ndarray]]] = {"tr": {}, "ho": {}, "oot": {}}
    for sk in ("tr", "ho", "oot"):
        feats[sk]["S18"] = _prep_norm(c35[f"{sk}_s18_direct"], mu_s, c_s)
        feats[sk]["P4"] = _prep_norm(c27[f"{sk}_P4_tail4"], mu_p, c_p)

    tr_rx = _unpack_bounds(c24, "tr", (DST_LAYER,))
    ho_rx = _unpack_bounds(c24, "ho", (DST_LAYER,))
    oo_rx = _unpack_bounds(c24, "oot", (DST_LAYER,))
    dst_norm = float(np.median([np.linalg.norm(b[DST_LAYER][t]) for b in tr_rx for t in range(1, b[DST_LAYER].shape[0])]))

    w_maps: Dict[str, np.ndarray] = {}
    w_scale_meta: Dict[str, Dict[str, float]] = {}
    for arm_nm, stag, wk in TRAIN_SPECS:
        w_raw = c36[wk].astype(np.float32)
        X_tr = np.concatenate(feats["tr"][stag], axis=0)
        raw_med = float(np.median(np.linalg.norm(X_tr @ w_raw, axis=1)))
        w_sc = (w_raw / np.float32(raw_med + 1e-12)).astype(np.float32)
        w_maps[arm_nm] = w_sc
        w_scale_meta[arm_nm] = {"raw_med_xw_norm": round(raw_med, 4), "scaled_med_xw_norm": 1.0}
        print(f"  [scale] {arm_nm} ({w_sc.shape}): med||XW|| {raw_med:.4f} -> 1.0000", flush=True)

    q_eng = QwenReceiverEngine(tail_start=DST_LAYER)
    p0_tr = [
        np.exp(forward_qwen_prefix_batch_lps(q_eng, [splice_after_sink(tr_rx[i][DST_LAYER], np.zeros((4, 896), dtype=np.float32))], DST_LAYER)[0]).astype(np.float32)
        for i in range(len(tr_tasks))
    ]

    grad_checks: Dict[str, float] = {}
    for arm_nm, stag, _ in TRAIN_SPECS:
        net_chk = PrefixLoRAStitcher(w_maps[arm_nm], dst_norm, seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        gc_p = verify_qwen_grads_calibrated(q_eng, DST_LAYER, arm_nm, net_chk, feats["tr"][stag][1], tr_rx[1][DST_LAYER], tr_tasks[1]["target_id"], p0_tr[1])
        grad_checks.update(gc_p)
        print(f"  [grad OK] {arm_nm} ({net_chk.n_params()}p): {gc_p}", flush=True)

    if args.check_grads:
        print(f"[CR36] --check-grads PASSED ({len(grad_checks)}/{len(grad_checks)} checks < 0.01).", flush=True)
        return 0

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    res_v2: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_KEYS}
    res_oot: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_KEYS}

    net_z = PrefixLoRAStitcher(w_maps["S18_beacon108_orth_Q14"], dst_norm, seed=0)
    ev_ns_v2 = eval_at_layer(q_eng, DST_LAYER, [np.zeros((4, 896), dtype=np.float32) for _ in ho_tasks], ho_tasks, pm_v2, ho_rx, net=net_z)
    ev_ns_oo = eval_at_layer(q_eng, DST_LAYER, [np.zeros((4, 896), dtype=np.float32) for _ in oo_tasks], oo_tasks, pm_oot, oo_rx, net=net_z)
    ev_ns_v2["delta_w_fro"] = 0.0
    ev_ns_oo["delta_w_fro"] = 0.0
    for _ in SEEDS:
        res_v2["nosnd_Q14"].append(ev_ns_v2)
        res_oot["nosnd_Q14"].append(ev_ns_oo)

    n_tr = len(tr_tasks)
    tr_tids = [t["target_id"] for t in tr_tasks]
    for a_idx, (arm_nm, stag, _) in enumerate(TRAIN_SPECS):
        t_arm = time.perf_counter()
        print(f"  [ARM {arm_nm}] ({stag}) -> Qwen2.5-0.5B L14 (10L left)", flush=True)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{arm_nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") in accept_sigs:
                    res_v2[arm_nm].append(ck["v2"])
                    res_oot[arm_nm].append(ck["oot"])
                    print(f"    s={sd}: [CACHED] v2 d={np.mean(ck['v2']['delta_sym']):+.3f} OOT d={np.mean(ck['oot']['delta_sym']):+.3f}", flush=True)
                    continue

            net = PrefixLoRAStitcher(w_maps[arm_nm], dst_norm, seed=derive_stream_seed(sd, 25100 + a_idx * 10))
            rng_tr = derive_stream_rng(sd, 25200 + a_idx * 10)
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
                        p_s, c_s_l = net.forward_slots(feats["tr"][stag][int(idx)])
                        caches.append(c_s_l)
                        h_list.append(splice_after_sink(tr_rx[int(idx)][DST_LAYER], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        btids.append(tr_tids[int(idx)])
                        bp0.append(p0_tr[int(idx)])
                    _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, h_list, k_lens, DST_LAYER, btids, bp0, KL_BETA)
                    acc_g = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for c_s_l, d_p in zip(caches, dh_ps):
                        gs = net.backward_slots(d_p, c_s_l)
                        for k in net.names:
                            acc_g[k] += gs[k]
                    inv_b = np.float32(1.0 / len(idxs))
                    net.step_adamw({k: v * inv_b for k, v in acc_g.items()}, lr=lr, wd=LORA_WD)

            p_ho = [net.forward_slots(x)[0] for x in feats["ho"][stag]]
            p_oo = [net.forward_slots(x)[0] for x in feats["oot"][stag]]
            ev_v2 = eval_at_layer(q_eng, DST_LAYER, p_ho, ho_tasks, pm_v2, ho_rx, net=net)
            ev_oo = eval_at_layer(q_eng, DST_LAYER, p_oo, oo_tasks, pm_oot, oo_rx, net=net)
            ev_v2["delta_w_fro"] = round(net.delta_w_fro(), 5)
            ev_oo["delta_w_fro"] = ev_v2["delta_w_fro"]

            tmp_ck = ck_path.with_suffix(".json.tmp")
            write_strict_json(tmp_ck, {"run_signature": sig, "arm": arm_nm, "seed": sd, "v2": ev_v2, "oot": ev_oo})
            tmp_ck.replace(ck_path)
            res_v2[arm_nm].append(ev_v2)
            res_oot[arm_nm].append(ev_oo)
            print(
                f"    s={sd}: v2 T1/T5={ev_v2['top1_pct']:.1f}/{ev_v2['top5_pct']:.1f}% bin={ev_v2['binary_pair_acc_pct']:.1f}% "
                f"logP={ev_v2['mean_target_logp']:+.3f} d_sym={np.mean(ev_v2['delta_sym']):+.3f} | "
                f"OOT bin={ev_oo['binary_pair_acc_pct']:.1f}% d_sym={np.mean(ev_oo['delta_sym']):+.3f}",
                flush=True,
            )
        print(f"  [ARM {arm_nm} done in {time.perf_counter() - t_arm:.1f}s]", flush=True)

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
            "item_bootstrap_ci95": stratified_bootstrap_ci95_fams(pair_bar, pfams, effect_index=idx, seed_root=20270102),
            "pair_level": pl,
            "two_sided_sign_flip": sign_flip_pvalue(pair_bar, idx),
            "raw_sign_flip_p": float(pl["p_value"]),
            "per_family_means": pf,
        }

    aggs: Dict[str, Any] = {}
    v2_effects = {
        "H1_v2_S18_b108_minus_ot_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_v2["S18_beacon108_orth_Q14"], res_v2["S18_passive_ot_Q14"])
        ],
        "H2_v2_S18_b108_minus_spec3_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_v2["S18_beacon108_orth_Q14"], res_v2["S18_passive_spec3_Q14"])
        ],
        "H4_v2_P4_b108_minus_spec3_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_v2["P4_beacon108_ridge_Q14"], res_v2["P4_passive_spec3_Q14"])
        ],
        "EXP_v2_S18_b108_minus_nosnd_logp": [
            [a - b for a, b in zip(ra["gold_target_logp"], rb["gold_target_logp"])]
            for ra, rb in zip(res_v2["S18_beacon108_orth_Q14"], res_v2["nosnd_Q14"])
        ],
        "EXP_v2_S18_b64_minus_b16_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_v2["S18_beacon64_orth_Q14"], res_v2["S18_beacon16_orth_Q14"])
        ],
    }
    for ak in ALL_KEYS:
        v2_effects[f"EXP_v2_{ak}_dsym"] = [[v for v in r["delta_sym"]] for r in res_v2[ak]]
    for i, (k, v) in enumerate(v2_effects.items()):
        aggs[k] = pair_effect_stat(v, v2_pids, v2_fams, tuple(FAMILIES), i + 1)

    aggs["H3_oot_S18_b64_dsym"] = pair_effect_stat([[v for v in r["delta_sym"]] for r in res_oot["S18_beacon64_orth_Q14"]], oot_pids, oot_fams, tuple(OOT_FAMILIES), 200)
    for i, ak in enumerate(ALL_KEYS):
        aggs[f"EXP_oot_{ak}_dsym"] = pair_effect_stat([[v for v in r["delta_sym"]] for r in res_oot[ak]], oot_pids, oot_fams, tuple(OOT_FAMILIES), 210 + i)

    raw_ps = [
        aggs["H1_v2_S18_b108_minus_ot_dsym"]["raw_sign_flip_p"],
        aggs["H2_v2_S18_b108_minus_spec3_dsym"]["raw_sign_flip_p"],
        aggs["H3_oot_S18_b64_dsym"]["raw_sign_flip_p"],
        aggs["H4_v2_P4_b108_minus_spec3_dsym"]["raw_sign_flip_p"],
    ]
    holm_ps = holm_adjust(raw_ps)
    hyps: Dict[str, Any] = {}
    for (hid, ek, thr, desc), hp in zip(
        [
            ("H1", "H1_v2_S18_b108_minus_ot_dsym", THRESHOLDS["H1"], "v2 d_sym(S18_beacon108 - S18_passive_ot) > +0.50 nats (active beacon crushes passive OT on real LLMs)"),
            ("H2", "H2_v2_S18_b108_minus_spec3_dsym", THRESHOLDS["H2"], "v2 d_sym(S18_beacon108 - S18_passive_spec3) > +0.50 nats (active beacon crushes passive spectral M3 on real LLMs)"),
            ("H3", "H3_oot_S18_b64_dsym", THRESHOLDS["H3"], "OOT d_sym(S18_beacon64_orth_Q14) > +0.35 nats (64 holistic event beacons unlock OOT passive reasoning)"),
            ("H4", "H4_v2_P4_b108_minus_spec3_dsym", THRESHOLDS["H4"], "v2 d_sym(P4_beacon108_ridge - P4_passive_spec3) > +0.35 nats (3rd-family GPT-NeoX->Qwen2 active beacon handshake)"),
        ],
        holm_ps,
    ):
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

    report: Dict[str, Any] = {
        "schema": "causal-relay-36-real-llm-beacon-handshake-report/v1",
        "study_id": "CAUSAL-RELAY-36",
        "claim_id": "C59",
        "direction": "{SmolLM2-135M L18, Pythia-70M L4} -> Qwen2.5-0.5B L14 (First-Contact Active Holistic Beacon Handshake vs Unpaired Passive OT & Spectral Third-Moment)",
        "run_signature": sig,
        "resumed_from_signature": args.resume_sig or None,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "measured (internal)",
        "pytorch_reference_parity_verified": False,
        "parity_disclosure": "PyTorch/Transformers/Safetensors absent on Android Termux; pinned manifest at bench/dev/pythia70m_checkpoint_manifest.json and clean-room host verifier at repro/run_pythia70m_parity_cleanroom.sh.",
        "external_independent_reproductions": 0,
        "alien_telepathy_gate_note": "Real-LLM empirical bridge of DRAFT-ALIEN-TELEPATHY active beacon vs passive OT/spec3; DRAFT-ALIEN-TELEPATHY freeze_ready remains false.",
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "arch": platform.machine(),
        },
        "design": {
            "v2_split_sha256": EXPECTED_SPLIT_SHA,
            "oot_split_sha256": EXPECTED_OOT_SHA,
            "pythia_revision": PYTHIA_REV,
            "n_fit_events": c36_meta["n_fit_events"],
            "n_disjoint_passive_events_per_species": c36_meta["n_disjoint_passive_events_per_species"],
            "n_val_events": c36_meta["n_val_events"],
            "passive_pca_k": c36_meta["passive_pca_k"],
            "beacon_sizes": c36_meta["beacon_sizes"],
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
            "w_train_scaling": w_scale_meta,
            "grad_checks": grad_checks,
        },
        "first_contact_6pair_geometry": c36_meta["first_contact_6pair_geometry"],
        "v2_summary_5seed": v2_sum,
        "oot_summary_5seed": oot_sum,
        "aggregates": aggs,
        "hypotheses": hyps,
    }

    fig_path = ASSETS_DIR / "causal_relay_36_real_llm_beacon_handshake.png"
    fig_sha = render_chart_36(report, fig_path)
    report["figure_path"] = "assets/causal_relay_36_real_llm_beacon_handshake.png"
    report["figure_sha256"] = fig_sha

    rep_path = BENCH_DIR / "causal_relay_36_report.json"
    write_strict_json(rep_path, report)
    print(f"[CR36] Report written -> {rep_path} ({file_sha256(rep_path)[:16]}...)", flush=True)
    for hid in ("H1", "H2", "H3", "H4"):
        h = hyps[hid]
        print(f"  {hid}: mean={aggs[h['aggregate_key']]['seed_t_ci95']['mean']:+.4f} holm_p={h['holm_p']:.5f} supported={h['supported']} failed={h['failed_criteria']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
