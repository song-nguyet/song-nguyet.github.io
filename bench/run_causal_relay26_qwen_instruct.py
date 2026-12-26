#!/usr/bin/env python3
"""CAUSAL-RELAY-26 (C49): Instruction-tuned receiver transfer test — does C47's
`S18 -> Q{14,16,18}` depth law & scale-matched `W_ridge` vs `W_orth` trade-off generalize
from base `Qwen2.5-0.5B` to `Qwen/Qwen2.5-0.5B-Instruct` (`7ae55760...`)?

Exact C47 matrix & hyperparams (`lr=0.006->0.001, kl_beta=0.50, wd=0.05, ep=8`,
`11,778`p, `4,608 B` FP16 `K=4 tail4`, train-only `med||XW||=1.0000`, zero dictionary),
5 fresh seeds `29101..29105`:
  * `S18_orth_QI14` (10L)
  * `S18_orth_QI16` (8L)
  * `S18_ridge_QI16` (8L, train-scaled `med||XW||=1.0000`)
  * `S18_orth_QI18` (6L)
  * `nosnd_QI16` (0p zero-sender control)

Pre-registered confirmatory hypotheses (mirroring C47, directional `greater`, Holm-adjusted
pair-level exact/MC sign-flip `p < 0.05`, 10k stratified pair bootstrap, >=4/5 positive seeds):
  - H1 (Transfers C47 H2, 12 exact pairs): `d_sym_OOT(QI14_orth - QI16_orth) > 0.20 nats`
  - H2 (Transfers C47 H1, 32 pairs):       `logP_v2(QI16_orth - QI16_ridge) > 0.25 nats`
  - H3 (Transfers C47 H3, 12 exact pairs): `d_sym_OOT(QI18_orth - QI16_orth) > 0.20 nats`
  - H4 (Causal necessity, 32 pairs):       `logP_v2(QI16_orth - nosnd_QI16) > 2.00 nats`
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
from extract_causal_relay26_qwen_instruct import (  # noqa: E402
    CACHE_DIR as CR26_CACHE,
    INST_DIR,
    INST_REV,
    INST_SHAS,
)
from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # noqa: E402
from qwen25_streaming import _load_header, _load_qwen_layer, _rope_tables, bf16_bytes_to_f32  # noqa: E402
from run_causal_relay02 import EXPECTED_SPLIT_SHA, FAMILIES, TMP_ROOT, stratified_bootstrap_ci95_fams  # noqa: E402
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
    QWEN_DIM,
    QWEN_VOCAB,
    QwenReceiverEngine,
    _unpack_bounds,
)
from run_causal_relay11_blind_prefix import PrefixLoRAStitcher, splice_after_sink  # noqa: E402
from run_causal_relay14_sq_double_dissoc import (  # noqa: E402
    forward_qwen_prefix_batch_lps,
    partial_fwd_bwd_qwen_prefix_batch_kl,
)
from run_causal_relay19_depth_restoration import eval_at_layer, verify_arm_grads_at_layer  # noqa: E402
from run_causal_relay21_sq_depth_restoration import CR21_NPZ, prep_s_features, unpack_seq  # noqa: E402
from run_causal_relay22_sq_sweetspot import _load_font, _pair_avg  # noqa: E402

CR26_NPZ = CR26_CACHE / "sq_instruct_and_maps.npz"
CR26_META = CR26_CACHE / "meta.json"
INST_EMB_BIN = CR26_CACHE / "qwen_inst_emb_f32.bin"
CKPT_DIR = TMP_ROOT / "causal_relay_26_ckpt"

SEEDS = [29101, 29102, 29103, 29104, 29105]
THRESHOLDS = {"H1": 0.20, "H2": 0.25, "H3": 0.20, "H4": 2.00}
DEPTHS = (14, 16, 18)

ARM_SPECS: List[Tuple[str, int, str]] = [
    ("S18_orth_QI14", 14, "W_orth_S18_to_QI14"),
    ("S18_orth_QI16", 16, "W_orth_S18_to_QI16"),
    ("S18_ridge_QI16", 16, "W_ridge_S18_to_QI16"),
    ("S18_orth_QI18", 18, "W_orth_S18_to_QI18"),
]


class QwenInstructReceiverEngine(QwenReceiverEngine):
    """Lightweight Qwen2.5-0.5B-Instruct tail receiver pointing at pinned INST_DIR."""

    def __init__(self, tail_start: int = 14) -> None:
        CR26_CACHE.mkdir(parents=True, exist_ok=True)
        n_bytes = QWEN_VOCAB * QWEN_DIM * 4
        hdr, bo, raw_mm = _load_header(INST_DIR / "model.safetensors")
        if not (INST_EMB_BIN.exists() and INST_EMB_BIN.stat().st_size == n_bytes):
            emb_meta = hdr["model.embed_tokens.weight"]
            s, e = emb_meta["data_offsets"]
            u16 = raw_mm[bo + int(s) : bo + int(e)].view(np.uint16).reshape(QWEN_VOCAB, QWEN_DIM)
            mm_out = np.memmap(INST_EMB_BIN, dtype=np.float32, mode="w+", shape=(QWEN_VOCAB, QWEN_DIM))
            for r0 in range(0, QWEN_VOCAB, 16384):
                r1 = min(QWEN_VOCAB, r0 + 16384)
                mm_out[r0:r1] = (u16[r0:r1].astype(np.uint32) << 16).view(np.float32)
            mm_out.flush()
            del mm_out
        cfg = json.loads((INST_DIR / "config.json").read_text(encoding="utf-8"))
        self.num_layers = int(cfg["num_hidden_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.eps = float(cfg["rms_norm_eps"])
        self.rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
        self.tail_start = int(tail_start)
        self.final_norm = bf16_bytes_to_f32(raw_mm, bo, hdr["model.norm.weight"])
        self.layers: Dict[int, Dict[str, np.ndarray]] = {}
        for l_idx in range(self.tail_start, self.num_layers):
            self.layers[l_idx] = _load_qwen_layer(hdr, bo, raw_mm, l_idx)
        self.cos_cache, self.sin_cache = _rope_tables(128, self.head_dim, self.rope_theta)
        self.emb_f32 = np.memmap(INST_EMB_BIN, dtype=np.float32, mode="r", shape=(QWEN_VOCAB, QWEN_DIM))


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "model_revision": INST_REV,
        "model_file_sha256": INST_SHAS,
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


def render_chart_26(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: _load_font(s, bold=True)  # noqa: E731
    fm = _load_font(12, bold=False)
    fms = _load_font(11, bold=False)

    d.text((28, 14), "CAUSAL-RELAY-26 -- INSTRUCTION-TUNED TRANSFER: SmolLM2 L18 -> Qwen2.5-0.5B-Instruct L{14,16,18}", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "Mirrors C47 | Zero-dict | med||XW||=1.0 | 4.6 KB FP16 K=4 tail4 | 11,778p | 5 seeds 29101..29105 | Ext repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Transfer Hypotheses (nats): 95% t-CI vs Thr", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 OOT dsym QI14-QI16 > 0.20", "H1_oot_QI14_minus_QI16_dsym", 0.20, rep["hypotheses"]["H1"]["supported"]),
        ("H2 v2 logP orth-ridge QI16 > 0.25", "H2_v2_QI16_orth_minus_ridge_logp", 0.25, rep["hypotheses"]["H2"]["supported"]),
        ("H3 OOT dsym QI18-QI16 > 0.20", "H3_oot_QI18_minus_QI16_dsym", 0.20, rep["hypotheses"]["H3"]["supported"]),
        ("H4 v2 logP QI16-nosnd > 2.00", "H4_v2_QI16_orth_minus_nosnd_logp", 2.00, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.5, 0.0, 2.2]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.35, max(all_v) + 0.65
    px0, px1 = 305, 728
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
    d.text((42, 424), "Pinned Qwen2.5-0.5B-Instruct @ 7ae55760. Yellow line = pre-reg thr.", fill=(143, 165, 212), font=fms)

    # Panel 2: Fine-grid QI18 -> QI16 -> QI14 (+ QI16 ridge)
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Instruct Fine-Grid: QI18 -> QI16 -> QI14 (+ QI16 ridge)", fill=(96, 165, 250), font=fb(14))
    vs, os_ = rep["v2_summary_5seed"], rep["oot_summary_5seed"]
    xs = [880, 975, 1070]
    labels_x = ["QI18\n(6L)", "QI16\n(8L)", "QI14\n(10L)"]
    arms_ord = ["S18_orth_QI18", "S18_orth_QI16", "S18_orth_QI14"]
    d.rectangle([820, 140, 1125, 392], outline=(48, 66, 108), width=1)
    d.text((822, 116), "Target logP (higher=better)", fill=(200, 212, 236), font=fm)
    lmin = min([vs[a]["mean_target_logp"]["mean"] for a in arms_ord + ["S18_ridge_QI16"]] + [os_[a]["mean_target_logp"]["mean"] for a in arms_ord + ["S18_ridge_QI16"]]) - 0.6
    lmax = max([vs[a]["mean_target_logp"]["mean"] for a in arms_ord + ["S18_ridge_QI16"]] + [os_[a]["mean_target_logp"]["mean"] for a in arms_ord + ["S18_ridge_QI16"]]) + 0.6
    myl = lambda v: 382 - (v - lmin) / (lmax - lmin) * 230  # noqa: E731
    for i in range(2):
        d.line([xs[i], myl(vs[arms_ord[i]]["mean_target_logp"]["mean"]), xs[i + 1], myl(vs[arms_ord[i + 1]]["mean_target_logp"]["mean"])], fill=(52, 211, 153), width=3)
        d.line([xs[i], myl(os_[arms_ord[i]]["mean_target_logp"]["mean"]), xs[i + 1], myl(os_[arms_ord[i + 1]]["mean_target_logp"]["mean"])], fill=(251, 191, 36), width=3)
    for i, a in enumerate(arms_ord):
        yv, yo = myl(vs[a]["mean_target_logp"]["mean"]), myl(os_[a]["mean_target_logp"]["mean"])
        d.ellipse([xs[i] - 5, yv - 5, xs[i] + 5, yv + 5], fill=(52, 211, 153))
        d.text((xs[i] - 18, yv - 18), f"{vs[a]['mean_target_logp']['mean']:.2f}", fill=(52, 211, 153), font=fms)
        d.ellipse([xs[i] - 5, yo - 5, xs[i] + 5, yo + 5], fill=(251, 191, 36))
        d.text((xs[i] - 18, yo + 8), f"{os_[a]['mean_target_logp']['mean']:.2f}", fill=(251, 191, 36), font=fms)
        d.text((xs[i] - 16, 400), labels_x[i], fill=(200, 212, 236), font=fms)
    yrv, yro = myl(vs["S18_ridge_QI16"]["mean_target_logp"]["mean"]), myl(os_["S18_ridge_QI16"]["mean_target_logp"]["mean"])
    d.rectangle([xs[1] - 5, yrv - 5, xs[1] + 5, yrv + 5], fill=(167, 139, 250))
    d.text((xs[1] + 9, yrv - 4), f"r:{vs['S18_ridge_QI16']['mean_target_logp']['mean']:.2f}", fill=(167, 139, 250), font=fms)
    d.rectangle([xs[1] - 5, yro - 5, xs[1] + 5, yro + 5], fill=(167, 139, 250))
    d.text((xs[1] + 9, yro - 4), f"r:{os_['S18_ridge_QI16']['mean_target_logp']['mean']:.2f}", fill=(167, 139, 250), font=fms)

    rx = [1235, 1345, 1455]
    d.rectangle([1185, 140, 1506, 392], outline=(48, 66, 108), width=1)
    d.text((1185, 116), "v2 Bin (blue), OOT Bin (amb), ALT>T (red)", fill=(200, 212, 236), font=fms)
    myp = lambda v: 382 - v / 100.0 * 230  # noqa: E731
    cpy = rep["ctx_anc_copy_head_audit"]
    series = [
        ([vs[a]["binary_pair_acc_pct"]["mean"] for a in arms_ord], (96, 165, 250), -17),
        ([os_[a]["binary_pair_acc_pct"]["mean"] for a in arms_ord], (251, 191, 36), 8),
        ([cpy[a]["alt_gt_tgt_pct"] for a in arms_ord], (248, 113, 113), -16),
    ]
    for vals, col, dy in series:
        for i in range(2):
            d.line([rx[i], myp(vals[i]), rx[i + 1], myp(vals[i + 1])], fill=col, width=3)
        for i, v in enumerate(vals):
            d.ellipse([rx[i] - 5, myp(v) - 5, rx[i] + 5, myp(v) + 5], fill=col)
            d.text((rx[i] - 10, myp(v) + dy), f"{v:.0f}", fill=col, font=fms)
    for i in range(3):
        d.text((rx[i] - 16, 400), labels_x[i], fill=(200, 212, 236), font=fms)

    # Panel 3: Per-family d_sym
    d.rounded_rectangle([24, 480, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 494), "3. Per-Family delta_sym (v2 & OOT): QI18, QI16 orth/ridge, QI14", fill=(251, 191, 36), font=fb(14))
    pf_arms = [
        ("QI18_orth", "S18_orth_QI18", (248, 113, 113)),
        ("QI16_orth", "S18_orth_QI16", (251, 191, 36)),
        ("QI16_ridge", "S18_ridge_QI16", (167, 139, 250)),
        ("QI14_orth", "S18_orth_QI14", (52, 211, 153)),
    ]
    fkeys = [("v2", f) for f in FAMILIES] + [("oot", f) for f in OOT_FAMILIES]
    fshort = {"neg_polarity": "neg", "role_binding": "act", "update_overwrite": "upd", "context_anchor": "anc"}
    vals_all = [0.0]
    for _, ak, _ in pf_arms:
        vals_all += [aggs[f"EXP_v2_{ak}_dsym"]["per_family_means"][f] for f in FAMILIES]
        vals_all += [aggs[f"EXP_oot_{ak}_dsym"]["per_family_means"][f] for f in OOT_FAMILIES]
    vmin, vmax = min(vals_all) - 0.8, max(vals_all) + 1.0
    fx0, fx1, fy0, fy1 = 56, 736, 558, 830
    mfy = lambda v: fy1 - (v - vmin) / (vmax - vmin) * (fy1 - fy0)  # noqa: E731
    d.rectangle([fx0, fy0, fx1, fy1], outline=(48, 66, 108), width=1)
    d.line([fx0, mfy(0), fx1, mfy(0)], fill=(120, 140, 175), width=1)
    for lx, (lbl, _, col) in enumerate(pf_arms):
        d.rectangle([48 + lx * 172, 526, 60 + lx * 172, 538], fill=col)
        d.text((66 + lx * 172, 525), lbl, fill=(210, 220, 240), font=fms)
    gw = (fx1 - fx0) / 7
    for fi, (sp, fam) in enumerate(fkeys):
        cx = fx0 + fi * gw + 10
        lbl_f = ("OOT:" if sp == "oot" else "v2:") + ("pas" if (sp == "oot" and fam == "role_binding") else fshort[fam])
        for ai, (_, ak, col) in enumerate(pf_arms):
            val = aggs[f"EXP_{sp}_{ak}_dsym"]["per_family_means"][fam]
            bx = cx + ai * 19
            yt, yb = min(mfy(val), mfy(0)), max(mfy(val), mfy(0))
            d.rectangle([bx, yt, bx + 16, yb], fill=col)
            if lbl_f in ("v2:anc", "OOT:pas"):
                d.text((bx - 2, yt - 13 if val >= 0 else yb + 2), f"{val:+.1f}", fill=col, font=fms)
        d.text((cx + 10, fy1 + 8), lbl_f, fill=(210, 220, 240), font=fms)

    # Panel 4: Summary table + B0 comparison
    d.rounded_rectangle([780, 480, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 494), "4. Summary (5-Seed Mean) | Instruct B0 | Neutral R^2", fill=(192, 132, 252), font=fb(14))
    hdr_t = f"{'Arm':14s} {'v2 T1/T5':>10s} {'Bin':>5s} {'logP':>6s} {'d':>5s} {'OOT T1/T5':>10s} {'Bin':>5s} {'d':>5s} {'ALT':>4s}"
    d.text((798, 530), hdr_t, fill=(143, 165, 212), font=fms)
    d.line([798, 548, 1516, 548], fill=(48, 66, 108), width=1)
    for i, (ak, col) in enumerate([
        ("S18_orth_QI14", (52, 211, 153)),
        ("S18_orth_QI16", (251, 191, 36)),
        ("S18_ridge_QI16", (167, 139, 250)),
        ("S18_orth_QI18", (248, 113, 113)),
        ("nosnd_QI16", (120, 134, 160)),
    ]):
        vr, or_ = vs[ak], os_[ak]
        alt_s = f"{cpy[ak]['alt_gt_tgt_pct']:.0f}%" if ak in cpy else "--"
        ln = f"{ak:14s} {vr['top1_pct']['mean']:4.1f}/{vr['top5_pct']['mean']:4.1f} {vr['binary_pair_acc_pct']['mean']:5.1f} {vr['mean_target_logp']['mean']:+6.2f} {vr['delta_sym_mean']['mean']:+5.2f} {or_['top1_pct']['mean']:4.1f}/{or_['top5_pct']['mean']:4.1f} {or_['binary_pair_acc_pct']['mean']:5.1f} {or_['delta_sym_mean']['mean']:+5.2f} {alt_s:>4s}"
        d.text((798, 558 + i * 28), ln, fill=col, font=fms)
    d.line([798, 708, 1516, 708], fill=(48, 66, 108), width=1)
    b0 = rep["b0_instruct_plain_text"]
    nr = rep["design"]["neutral_r2"]
    lines = [
        f"Qwen2.5-0.5B-Instruct B0 (plain text):",
        f"  v2 : T1/T5={b0['v2']['top1_pct']:.1f}/{b0['v2']['top5_pct']:.1f}% bin={b0['v2']['binary_pair_acc_pct']:.1f}% logP={b0['v2']['mean_target_logp']:+.2f} ALT>T={b0['v2']['ctx_anc_copy']['alt_gt_tgt_pct']:.1f}%",
        f"  OOT: T1/T5={b0['oot']['top1_pct']:.1f}/{b0['oot']['top5_pct']:.1f}% bin={b0['oot']['binary_pair_acc_pct']:.1f}% logP={b0['oot']['mean_target_logp']:+.2f}",
        f"Neutral R^2 (orth/ridge): QI14 {nr['QI14_orth']:.3f}/{nr['QI14_ridge']:.3f} | QI16 {nr['QI16_orth']:.3f}/{nr['QI16_ridge']:.3f} | QI18 {nr['QI18_orth']:.3f}/{nr['QI18_ridge']:.3f}",
        f"pos0 sink norms (Instruct): {rep['design']['sink_pos0_med_norms']}  (base Qwen2.5 ~1,738)",
    ]
    for i, ln in enumerate(lines):
        d.text((798, 722 + i * 26), ln, fill=(210, 222, 244), font=fms)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return file_sha256(out_png)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-grads", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    sig = compute_run_signature()
    print(f"[CR26] Starting CAUSAL-RELAY-26 Qwen2.5-0.5B-Instruct transfer (sig={sig}, check_grads={args.check_grads})", flush=True)

    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    q_tok = ExactBPETokenizer(str(INST_DIR / "tokenizer.json"))
    for sk in ("train_tasks", "heldout_tasks"):
        for t in v2[sk]:
            t["target_id"] = int(q_tok.encode(" " + t["target"])[0])
            t["alt_id"] = int(q_tok.encode(" " + t["alt_target"])[0])
    for t in oot["tasks"]:
        t["target_id"] = int(q_tok.encode(" " + t["target"])[0])
        t["alt_id"] = int(q_tok.encode(" " + t["alt_target"])[0])

    c21 = np.load(CR21_NPZ)
    c26 = np.load(CR26_NPZ)
    c26_meta = json.loads(CR26_META.read_text(encoding="utf-8"))

    tr_bnds = _unpack_bounds(c26, "tr", DEPTHS)
    ho_bnds = _unpack_bounds(c26, "ho", DEPTHS)
    oot_bnds = _unpack_bounds(c26, "oot", DEPTHS)
    dst_norms = {
        L: float(np.median([np.linalg.norm(b[L][t]) for b in tr_bnds for t in range(1, b[L].shape[0])]))
        for L in DEPTHS
    }
    print(f"[CR26] dst_norms={ {L: round(v, 4) for L, v in dst_norms.items()} } | sinks={c26_meta['sink_pos0_med_norms']}", flush=True)

    q_eng = QwenInstructReceiverEngine(tail_start=min(DEPTHS))

    tr_seq = unpack_seq(c21["tr_L18"], c21["tr_lens"])
    ho_seq = unpack_seq(c21["ho_L18"], c21["ho_lens"])
    oot_seq = unpack_seq(c21["oot_L18"], c21["oot_lens"])
    mu_s = c21["mu_S_L18"].astype(np.float32)
    c_s = float(c21["c_S_L18"][0])
    feat_tr = prep_s_features(tr_seq, mu_s, c_s)
    feat_ho = prep_s_features(ho_seq, mu_s, c_s)
    feat_oot = prep_s_features(oot_seq, mu_s, c_s)

    X_tr_all = np.concatenate(feat_tr, axis=0)
    W_map: Dict[str, np.ndarray] = {}
    w_scale_meta: Dict[str, Dict[str, float]] = {}
    for nm, _dL, mkey in ARM_SPECS:
        W_raw = c26[mkey].astype(np.float32)
        raw_med = float(np.median(np.linalg.norm(X_tr_all @ W_raw, axis=1)))
        W_sc = (W_raw / np.float32(raw_med + 1e-12)).astype(np.float32)
        sc_med = float(np.median(np.linalg.norm(X_tr_all @ W_sc, axis=1)))
        W_map[nm] = W_sc
        w_scale_meta[nm] = {"raw_med_xw_norm": round(raw_med, 4), "scaled_med_xw_norm": round(sc_med, 4), "raw_w_fro": round(float(np.linalg.norm(W_raw)), 4)}
        print(f"  [scale] {nm}: med||XW|| {raw_med:.3f} -> {sc_med:.4f} (||W_raw||_F={np.linalg.norm(W_raw):.2f})", flush=True)

    p0_tr_by_L: Dict[int, List[np.ndarray]] = {}
    for L in DEPTHS:
        p0_list = []
        for i in range(len(v2["train_tasks"])):
            h_z = splice_after_sink(tr_bnds[i][L], np.zeros((4, 896), dtype=np.float32))
            p0_list.append(np.exp(forward_qwen_prefix_batch_lps(q_eng, [h_z], L)[0]).astype(np.float32))
        p0_tr_by_L[L] = p0_list

    grad_checks: Dict[str, float] = {}
    for nm, dL, _mkey in ARM_SPECS:
        net_chk = PrefixLoRAStitcher(W_map[nm], dst_norms[dL], seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        gc = verify_arm_grads_at_layer(q_eng, dL, nm, net_chk, feat_tr[1], tr_bnds[1][dL], v2["train_tasks"][1]["target_id"], p0_tr_by_L[dL][1])
        grad_checks.update(gc)
        print(f"  [grad OK] {nm} ({net_chk.n_params()}p, L{dL}..L23): {gc}", flush=True)

    if args.check_grads:
        print(f"[CR26] --check-grads PASSED ({len(grad_checks)}/{len(grad_checks)} checks < 0.01).", flush=True)
        return 0

    pm_ho = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    pm_oot = {a: b for a, b in oot["pairs"]} | {b: a for a, b in oot["pairs"]}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]
    oot_fams = [t["family"] for t in oot["tasks"]]

    zs_v2: Dict[str, Any] = {}
    for nm, dL, _mkey in ARM_SPECS:
        net_0 = PrefixLoRAStitcher(W_map[nm], dst_norms[dL], seed=0)
        p_ho0 = [net_0.forward_slots(x)[0] for x in feat_ho]
        ev0 = eval_at_layer(q_eng, dL, p_ho0, v2["heldout_tasks"], pm_ho, ho_bnds, net=net_0, track_copy_anc=True)
        zs_v2[nm] = ev0
        print(f"  [ZS {nm}] v2 T1/T5={ev0['top1_pct']:4.1f}/{ev0['top5_pct']:4.1f}% bin={ev0['binary_pair_acc_pct']:5.1f}% logP={ev0['mean_target_logp']:+.2f} d={float(np.mean(ev0['delta_sym'])):+.3f}", flush=True)

    net_z = PrefixLoRAStitcher(W_map["S18_orth_QI16"], dst_norms[16], seed=0)
    z_ho = [np.zeros((4, 896), dtype=np.float32) for _ in feat_ho]
    z_oot = [np.zeros((4, 896), dtype=np.float32) for _ in feat_oot]
    ev_nosnd_v2 = eval_at_layer(q_eng, 16, z_ho, v2["heldout_tasks"], pm_ho, ho_bnds, net=net_z, track_copy_anc=False)
    ev_nosnd_oot = eval_at_layer(q_eng, 16, z_oot, oot["tasks"], pm_oot, oot_bnds, net=net_z, track_copy_anc=False)
    ev_nosnd_v2["delta_w_fro"] = 0.0
    ev_nosnd_oot["delta_w_fro"] = 0.0
    print(f"  [nosnd_QI16] v2 logP={ev_nosnd_v2['mean_target_logp']:+.2f} | OOT logP={ev_nosnd_oot['mean_target_logp']:+.2f}", flush=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    all_keys = [a[0] for a in ARM_SPECS] + ["nosnd_QI16"]
    v2_res: Dict[str, List[Dict[str, Any]]] = {k: [] for k in all_keys}
    oot_res: Dict[str, List[Dict[str, Any]]] = {k: [] for k in all_keys}
    for _ in SEEDS:
        v2_res["nosnd_QI16"].append(ev_nosnd_v2)
        oot_res["nosnd_QI16"].append(ev_nosnd_oot)

    n_tr = len(v2["train_tasks"])
    tr_tids = [t["target_id"] for t in v2["train_tasks"]]

    for a_idx, (nm, dL, _mkey) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        print(f"  [ARM {nm}] S18->QI{dL} lr={LORA_LR_START}->{LORA_LR_END} kl={KL_BETA} wd={LORA_WD} ep={FIXED_EPOCHS}", flush=True)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") == sig:
                    v2_res[nm].append(ck["v2"])
                    oot_res[nm].append(ck["oot"])
                    print(f"    s={sd}: [CACHED] v2 d={np.mean(ck['v2']['delta_sym']):+.3f} OOT d={np.mean(ck['oot']['delta_sym']):+.3f}", flush=True)
                    continue

            net = PrefixLoRAStitcher(W_map[nm], dst_norms[dL], seed=derive_stream_seed(sd, 16100 + a_idx * 10))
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
                        p_s, c_s = net.forward_slots(feat_tr[int(idx)])
                        caches.append(c_s)
                        h_list.append(splice_after_sink(tr_bnds[int(idx)][dL], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        btids.append(tr_tids[int(idx)])
                        bp0.append(p0_tr_by_L[dL][int(idx)])
                    _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, h_list, k_lens, dL, btids, bp0, KL_BETA)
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
            ev_v2 = eval_at_layer(q_eng, dL, p_ho, v2["heldout_tasks"], pm_ho, ho_bnds, net=net, track_copy_anc=True)
            ev_oot = eval_at_layer(q_eng, dL, p_oot, oot["tasks"], pm_oot, oot_bnds, net=net, track_copy_anc=False)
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
                "n_params": 0 if nm == "nosnd_QI16" else 11778,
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

    aggs: Dict[str, Any] = {
        "H1_oot_QI14_minus_QI16_dsym": mat_agg(om_ds["S18_orth_QI14"] - om_ds["S18_orth_QI16"], oot_fams, OOT_FAMILIES, 0),
        "H2_v2_QI16_orth_minus_ridge_logp": mat_agg(vm_lp["S18_orth_QI16"] - vm_lp["S18_ridge_QI16"], ho_fams, FAMILIES, 1),
        "H3_oot_QI18_minus_QI16_dsym": mat_agg(om_ds["S18_orth_QI18"] - om_ds["S18_orth_QI16"], oot_fams, OOT_FAMILIES, 2),
        "H4_v2_QI16_orth_minus_nosnd_logp": mat_agg(vm_lp["S18_orth_QI16"] - vm_lp["nosnd_QI16"], ho_fams, FAMILIES, 3),
        "EXP_v2_QI16_orth_minus_ridge_dsym": mat_agg(vm_ds["S18_orth_QI16"] - vm_ds["S18_ridge_QI16"], ho_fams, FAMILIES, 10),
        "EXP_oot_QI16_orth_minus_ridge_dsym": mat_agg(om_ds["S18_orth_QI16"] - om_ds["S18_ridge_QI16"], oot_fams, OOT_FAMILIES, 11),
    }
    for hi_o, ak in enumerate(("S18_orth_QI14", "S18_orth_QI16", "S18_ridge_QI16", "S18_orth_QI18")):
        aggs[f"EXP_v2_{ak}_dsym"] = mat_agg(vm_ds[ak], ho_fams, FAMILIES, 30 + hi_o)
        aggs[f"EXP_oot_{ak}_dsym"] = mat_agg(om_ds[ak], oot_fams, OOT_FAMILIES, 40 + hi_o)

    ho_pair_ids = [tuple(sorted((t["id"], pm_ho[t["id"]]))) for t in v2["heldout_tasks"]]
    oot_pair_ids = [tuple(sorted((t["id"], pm_oot[t["id"]]))) for t in oot["tasks"]]
    pair_specs = {
        "H1_oot_QI14_minus_QI16_dsym": (True, oot_pair_ids, oot_fams),
        "H2_v2_QI16_orth_minus_ridge_logp": (False, ho_pair_ids, ho_fams),
        "H3_oot_QI18_minus_QI16_dsym": (True, oot_pair_ids, oot_fams),
        "H4_v2_QI16_orth_minus_nosnd_logp": (False, ho_pair_ids, ho_fams),
    }
    h_keys = ["H1_oot_QI14_minus_QI16_dsym", "H2_v2_QI16_orth_minus_ridge_logp", "H3_oot_QI18_minus_QI16_dsym", "H4_v2_QI16_orth_minus_nosnd_logp"]
    raw_ps, pair_raw_ps = [], []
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

    out_png = ASSETS_DIR / "causal_relay_26_qwen_instruct_transfer.png"
    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/26.0",
        "study_id": "CAUSAL-RELAY-26",
        "direction": "Instruction-tuned transfer: SmolLM2 L18 -> Qwen2.5-0.5B-Instruct L{14,16,18} + scale-matched W_ridge vs W_orth",
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "model_revision": INST_REV,
        "model_file_sha256": INST_SHAS,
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
            "sink_pos0_med_norms": c26_meta["sink_pos0_med_norms"],
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "kl_beta": KL_BETA,
            "wd": LORA_WD,
            "lr_start": LORA_LR_START,
            "lr_end": LORA_LR_END,
            "prefix_fp16_bytes_K4_S": 4 * 576 * 2,
            "thresholds_nats": THRESHOLDS,
            "neutral_r2": {
                f"QI{L}_{k}": round(float(c26_meta["maps"][f"S18_to_QI{L}"][f"{k}_val_r2_centered"]), 5)
                for L in DEPTHS for k in ("orth", "ridge")
            },
            "w_train_scaling": w_scale_meta,
            "maps_meta": c26_meta["maps"],
            "grad_checks": grad_checks,
        },
        "b0_instruct_plain_text": c26_meta["b0_plain_text"],
        "ctx_anc_copy_head_audit": {ak: mean_copy(v2_res[ak]) for ak in ("S18_orth_QI14", "S18_orth_QI16", "S18_ridge_QI16", "S18_orth_QI18")},
        "zeroshot_v2": zs_v2,
        "v2_summary_5seed": summarize(v2_res),
        "oot_summary_5seed": summarize(oot_res),
        "aggregates": aggs,
        "hypotheses": hypotheses,
        "figure_path": "assets/causal_relay_26_qwen_instruct_transfer.png",
    }
    out_json = BENCH_DIR / "causal_relay_26_report.json"
    write_strict_json(out_json, rep)
    fig_sha: str | None = None
    try:
        fig_sha = render_chart_26(rep, out_png)
        rep["figure_sha256"] = fig_sha
        write_strict_json(out_json, rep)
    except Exception as exc:
        print(f"[CR26] WARNING: chart rendering failed ({exc}); report JSON already saved.", flush=True)

    print(f"\n[CR26] DONE in {rep['runtime_seconds']:.1f}s -> {out_json}", flush=True)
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
