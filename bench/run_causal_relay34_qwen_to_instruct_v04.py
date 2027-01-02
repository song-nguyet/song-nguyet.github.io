#!/usr/bin/env python3
"""CAUSAL-RELAY-34 (C57): Capable-Sender x Capable-Receiver `2x2` Anchor-vs-Chunk Multi-Slot
Pre-Freeze `v0.4` Pilot (`Qwen2.5-0.5B L18 -> Qwen2.5-0.5B-Instruct L14` on `DRAFT-K4-BUDGET` v0.4).

DEVELOPMENT-ONLY PRE-FREEZE PILOT (`not_for_confirmatory_evaluation: true`,
`pytorch_reference_parity_verified: false` — Pythia-70M PyTorch reference parity remains unrun
on Android Termux; pinned manifest at `bench/dev/pythia70m_checkpoint_manifest.json`).

Completes the `2x2` Sender x Receiver `B0` capability matrix on `DRAFT-K4-BUDGET` v0.4
(96 pairs / 192 prompts, 72/96 BPE-multiset-identical pairs):
  - C53 (`Weak SmolLM2 34.4% -> Strong Qwen2.5 68.8%`): sender B0_tx bottleneck (`H1 +0.0202`)
  - C54 (`Strong Qwen2.5 68.8% -> Weak SmolLM2 34.4%`): receiver B0_rx bottleneck (`H1 +0.0183`)
  - C57 (`Strong Qwen2.5-0.5B L18 -> Strong Qwen2.5-0.5B-Instruct L14` @ `7ae55760`, `10L` left):
    both endpoints exceed `65%` plain-text `B0`, across two distinct checkpoints (`060db649`
    base pretraining vs `7ae55760` instruction-tuned), zero-dict neutral `W_orth(Q18->QI14)`
    + `W_ridge(Q18->QI14)` comparison, single shared train-only `med||XW||=1.0000` scale,
    `7,168 B` FP16 (`4x896`), `14,338`p `LoRA-r8`, `kl_beta=0.50, wd=0.05, lr=0.006->0.001,
    ep=8`, 5 fresh seeds `37101..37105`:
      * `K4_anchors`:        4 quarter-end causal states (`W_orth`, `7,168 B`, `14,338`p)
      * `K1_anchor_repeat4`: 4 copies of mean of those 4 quarter-end states (`W_orth`, `7,168 B`)
      * `K4_chunks`:         4 uniform interior chunk means (`W_orth`, `7,168 B`)
      * `K1_chunk_repeat4`:  4 copies of 100% interior mean (`W_orth`, `7,168 B`)
      * `K1_anchor_single`:  single `K=1` mean of the 4 quarter-end states (`W_orth`, `1,792 B`)
      * `K4_anchors_ridge`:  4 quarter-end causal states (`W_ridge`, `7,168 B`, `14,338`p)
      * `K4_anchors_shuf`:   reversed `[3,2,1,0]` slot order on trained `K4_anchors`
      * `nosnd_QI14`:        zeroed `4x896` prefix (`0`p)

Pre-registered pilot hypotheses (directional `greater`, Holm-adjusted pair-level sign-flip
`p < 0.05` across 32 val pairs, 10k stratified pair bootstrap, >=4/5 positive seeds; plus
exact `F=4` family-level Student-t CI `df=3, t_0.975=3.18245` diagnostic):
  - H1 (Matched-budget anchor multi-slot, 32 pairs): `d_sym(K4_anchors - K1_anchor_repeat4) > +0.15 nats`
  - H2 (Matched-budget chunk multi-slot, 32 pairs):  `d_sym(K4_chunks  - K1_chunk_repeat4)  > +0.10 nats`
  - H3 (Sharp anchors vs 20-tok chunk blur, 32 prs): `d_sym(K4_anchors - K4_chunks)         > +0.10 nats`
  - H4 (Causal sender necessity vs nosnd, 32 pairs): `logP(K4_anchors  - nosnd_QI14)        > +1.00 nats`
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
from typing import Any, Dict, List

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
from extract_causal_relay26_qwen_instruct import INST_DIR, INST_REV  # noqa: E402
from extract_causal_relay34_qwen_to_instruct_v04 import ensure_qwen_instruct_cached  # noqa: E402
from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # noqa: E402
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
from run_causal_relay11_blind_prefix import PrefixLoRAStitcher, splice_after_sink  # noqa: E402
from run_causal_relay14_sq_double_dissoc import (  # noqa: E402
    forward_qwen_prefix_batch_lps,
    partial_fwd_bwd_qwen_prefix_batch_kl,
)
from run_causal_relay19_depth_restoration import eval_at_layer  # noqa: E402
from run_causal_relay22_sq_sweetspot import _load_font, _pair_avg  # noqa: E402
from run_causal_relay26_qwen_instruct import QwenInstructReceiverEngine  # noqa: E402
from run_causal_relay30_v04_pilot import (  # noqa: E402
    C53_FAMILIES,
    _family_t_ci95_df3,
    _stratified_boot_c53,
)

CR34_NPZ = TMP_ROOT / "causal_relay_34_cache" / "qwen_to_instruct_v04.npz"
CR34_META = TMP_ROOT / "causal_relay_34_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_34_ckpt"

SRC_LAYER = 18
DST_LAYER = 14
SEEDS = [37101, 37102, 37103, 37104, 37105]
THRESHOLDS = {"H1": 0.15, "H2": 0.10, "H3": 0.10, "H4": 1.00}
TRAIN_ARMS = (
    "K4_anchors",
    "K1_anchor_repeat4",
    "K4_chunks",
    "K1_chunk_repeat4",
    "K1_anchor_single",
    "K4_anchors_ridge",
)
ALL_KEYS = TRAIN_ARMS + ("K4_anchors_shuf", "nosnd_QI14")


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "pool_file_sha256": EXPECTED_POOL_FILE_SHA,
        "pool_canon_sha256": EXPECTED_POOL_CANON_SHA,
        "receiver_revision": INST_REV,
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


def _unpack_single_depth(pad: np.ndarray, lens: np.ndarray, d_layer: int) -> List[Dict[int, np.ndarray]]:
    return [{d_layer: pad[i, : int(lens[i])].astype(np.float32)} for i in range(int(lens.shape[0]))]


def _make_2x2_views(
    anc4: np.ndarray,
    anc1: np.ndarray,
    chk4: np.ndarray,
    chk1: np.ndarray,
    mu: np.ndarray,
    c: float,
) -> Dict[str, List[np.ndarray]]:
    nrm = lambda x: ((x - mu[None, None, :]) / np.float32(c)).astype(np.float32)  # noqa: E731
    a4, a1, c4, c1 = nrm(anc4), nrm(anc1), nrm(chk4), nrm(chk1)
    return {
        "K4_anchors": [a4[i] for i in range(a4.shape[0])],
        "K1_anchor_repeat4": [np.repeat(a1[i], 4, axis=0) for i in range(a1.shape[0])],
        "K4_chunks": [c4[i] for i in range(c4.shape[0])],
        "K1_chunk_repeat4": [np.repeat(c1[i], 4, axis=0) for i in range(c1.shape[0])],
        "K1_anchor_single": [a1[i] for i in range(a1.shape[0])],
        "K4_anchors_ridge": [a4[i] for i in range(a4.shape[0])],
        "K4_anchors_shuf": [a4[i, ::-1, :].copy() for i in range(a4.shape[0])],
    }


def verify_qwen_grads_calibrated(
    q_eng: QwenInstructReceiverEngine,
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
    _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, p_s)], [klen], dst_layer, [tid], [p0], KL_BETA)
    grads = net.backward_slots(dh_ps[0], cache)

    out: Dict[str, float] = {}
    u_dh = (dh_ps[0] / (np.linalg.norm(dh_ps[0]) + 1e-12)).astype(np.float32)
    eps_dh = np.float32(1e-2)
    lp_p, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, p_s + eps_dh * u_dh)], [klen], dst_layer, [tid], [p0], KL_BETA)
    lp_m, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, p_s - eps_dh * u_dh)], [klen], dst_layer, [tid], [p0], KL_BETA)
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
        pp, _ = net.forward_slots(x_slots)
        lp_p, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, pp)], [int(pp.shape[0])], dst_layer, [tid], [p0], KL_BETA)
        arr[:] = orig - np.float32(eps_p) * u
        pm_, _ = net.forward_slots(x_slots)
        lp_m, _, _ = partial_fwd_bwd_qwen_prefix_batch_kl(q_eng, [splice_after_sink(h_rx, pm_)], [int(pm_.shape[0])], dst_layer, [tid], [p0], KL_BETA)
        arr[:] = orig
        fd = (lp_p[0] - lp_m[0]) / (2.0 * eps_p)
        an = float(np.sum(grads[pname] * u))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        out[f"{label}_{pname}_rel"] = round(rel, 6)
        assert rel < 0.01, f"{label}_{pname} failed: ana={an:.6f} fd={fd:.6f} rel={rel:.6f}"
    return out


def render_chart_34(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: _load_font(s, bold=True)  # noqa: E731
    fm = _load_font(12, bold=False)
    fms = _load_font(11, bold=False)

    d.text((28, 14), "CAUSAL-RELAY-34 (C57) -- CAPABLE-TX x CAPABLE-RX v0.4 PILOT: Qwen2.5-0.5B L18 -> Qwen2.5-Instruct L14", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "DEV-ONLY PRE-FREEZE (not confirmatory; Pythia parity: NO) | 2x2 Anchor-vs-Chunk x K4-vs-4xK1 (72/96 BPE-multiset pairs, seeds 37101..37105) | Ext repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Pre-Registered Pilot Hypotheses (32 val pairs, nats)", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 dsym K4anc - K1ancrep4 > 0.15", "H1_K4anc_minus_K1ancrep4_dsym", 0.15, rep["hypotheses"]["H1"]["supported"]),
        ("H2 dsym K4chk - K1chkrep4 > 0.10", "H2_K4chk_minus_K1chkrep4_dsym", 0.10, rep["hypotheses"]["H2"]["supported"]),
        ("H3 dsym K4anc - K4chk > 0.10", "H3_K4anc_minus_K4chk_dsym", 0.10, rep["hypotheses"]["H3"]["supported"]),
        ("H4 logP K4anc - nosnd > 1.00", "H4_K4anc_minus_nosnd_logp", 1.00, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.3, 0.0, 1.2]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.3, max(all_v) + 0.6
    px0, px1 = 300, 728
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
        if mx(ci["high"]) > px1 - 250:
            tx, ty = px0 + 4, y + 12
        else:
            tx, ty = int(mx(max(ci["high"], thr))) + 10, y - 9
        d.rectangle([tx - 3, ty - 1, tx + len(txt) * 7, ty + 14], fill=(12, 19, 36))
        d.text((tx, ty), txt, fill=col, font=fms)
    d.text((42, 424), "Yellow = pre-reg thr. Matched 7,168B FP16 (4x896), 14,338p across K4 vs 4xK1.", fill=(143, 165, 212), font=fms)

    # Panel 2: Validation d_sym & Binary Acc across arms
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Validation delta_sym (nats) & Binary Acc (%) vs B0", fill=(96, 165, 250), font=fb(14))
    arm_cols = [
        ("K4_anchors", "K4a", (52, 211, 153)),
        ("K1_anchor_repeat4", "K1ar", (251, 191, 36)),
        ("K4_chunks", "K4c", (96, 165, 250)),
        ("K1_chunk_repeat4", "K1cr", (167, 139, 250)),
        ("K4_anchors_ridge", "K4ar", (244, 114, 182)),
        ("K4_anchors_shuf", "shuf", (248, 113, 113)),
    ]
    vs = rep["val_summary_5seed"]
    b0 = rep["b0_plain_text_val"]
    ds_vals = [vs[a]["delta_sym_mean"]["mean"] for a, _, _ in arm_cols] + [-0.05, 0.25]
    dmin, dmax = min(ds_vals) - 0.12, max(ds_vals) + 0.22
    by0, by1 = 152, 390
    my = lambda v: by1 - (v - dmin) / (dmax - dmin) * (by1 - by0)  # noqa: E731
    d.rectangle([806, by0, 1144, by1], outline=(48, 66, 108), width=1)
    d.line([806, my(0), 1144, my(0)], fill=(120, 140, 175), width=1)
    d.text((806, 118), "delta_sym (nats)", fill=(200, 212, 236), font=fm)
    for i, (ak, sl, col) in enumerate(arm_cols):
        val = vs[ak]["delta_sym_mean"]["mean"]
        x0 = 814 + i * 54
        yt, yb = min(my(val), my(0)), max(my(val), my(0))
        d.rectangle([x0, yt, x0 + 36, yb], fill=col)
        d.text((x0 + 2, by1 + 6), sl, fill=(200, 212, 236), font=fms)
        ty = max(by0 + 2, yt - 14) if val >= 0 else min(by1 - 13, yb + 2)
        d.rectangle([x0 - 2, ty - 1, x0 + 40, ty + 12], fill=(12, 19, 36))
        d.text((x0 - 1, ty), f"{val:+.2f}", fill=col, font=fms)

    rx0, rx1 = 1178, 1518
    d.rectangle([rx0, by0, rx1, by1], outline=(48, 66, 108), width=1)
    my_b = lambda v: by1 - v / 100.0 * (by1 - by0)  # noqa: E731
    d.line([rx0, my_b(50), rx1, my_b(50)], fill=(90, 110, 145), width=1)
    qb = b0["qwen25_05b"]["binary_pair_acc_pct"]
    qib = b0["qwen25_05b_instruct"]["binary_pair_acc_pct"]
    d.line([rx0, my_b(qb), rx1, my_b(qb)], fill=(96, 165, 250), width=2)
    d.line([rx0, my_b(qib), rx1, my_b(qib)], fill=(52, 211, 153), width=2)
    d.text((rx0, 116), "Binary Acc (%)", fill=(200, 212, 236), font=fm)
    d.text((rx0, 134), f"Qwen B0={qb:.1f}% | Qwen-Inst B0={qib:.1f}%", fill=(52, 211, 153), font=fms)
    for i, (ak, sl, col) in enumerate(arm_cols):
        val = vs[ak]["binary_pair_acc_pct"]["mean"]
        x0 = rx0 + 8 + i * 55
        d.rectangle([x0, my_b(val), x0 + 36, by1], fill=col)
        d.text((x0 + 2, by1 + 6), sl, fill=(200, 212, 236), font=fms)
        d.text((x0 + 2, min(by1 - 14, my_b(val) + 4)), f"{val:.0f}%", fill=(10, 15, 28), font=fms)

    # Panel 3: Per-family delta_sym across 4 ordered families
    d.rounded_rectangle([24, 480, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 494), "3. Per-Family delta_sym (F=4 ordered families, nats)", fill=(251, 191, 36), font=fb(14))
    pf_arms = arm_cols[:4]
    fam_short = {
        "chain_substitution": "chain_sub",
        "lifo_register_ops": "lifo_reg",
        "chronological_custody": "custody",
        "ordered_exclusion_v4": "excl_v4",
    }
    vals_all = [-0.05, 0.2]
    for ak, _, _ in pf_arms:
        vals_all += [aggs[f"EXP_{ak}_dsym"]["per_family_means"][f] for f in C53_FAMILIES]
    vmin, vmax = min(vals_all) - 0.15, max(vals_all) + 0.25
    fx0, fx1, fy0, fy1 = 58, 736, 560, 822
    mfy = lambda v: fy1 - (v - vmin) / (vmax - vmin) * (fy1 - fy0)  # noqa: E731
    d.rectangle([fx0, fy0, fx1, fy1], outline=(48, 66, 108), width=1)
    d.line([fx0, mfy(0), fx1, mfy(0)], fill=(120, 140, 175), width=1)
    for lx, (ak, sl, col) in enumerate(pf_arms):
        d.rectangle([48 + lx * 172, 526, 60 + lx * 172, 538], fill=col)
        d.text((66 + lx * 172, 525), f"{sl}: {ak[:13]}", fill=(210, 220, 240), font=fms)
    gw = (fx1 - fx0) / 4.0
    for fi, fam in enumerate(C53_FAMILIES):
        cx = fx0 + fi * gw + 14
        for ai, (ak, _, col) in enumerate(pf_arms):
            val = aggs[f"EXP_{ak}_dsym"]["per_family_means"][fam]
            bx = cx + ai * 35
            yt, yb = min(mfy(val), mfy(0)), max(mfy(val), mfy(0))
            d.rectangle([bx, yt, bx + 29, yb], fill=col)
            if ai in (0, 2):
                ty = max(fy0 + 2, yt - 14) if val >= 0 else min(fy1 - 13, yb + 2)
                d.rectangle([bx - 2, ty - 1, bx + 33, ty + 12], fill=(12, 19, 36))
                d.text((bx - 1, ty), f"{val:+.2f}", fill=col, font=fms)
        d.text((cx + 26, fy1 + 10), fam_short[fam], fill=(210, 220, 240), font=fm)
    ft = rep["exploratory"]["family_level_t_df3"]["H1_K4anc_minus_K1ancrep4_dsym"]
    d.text((48, 860), f"Family-level H1 t-CI (F=4, df=3): {ft['mean']:+.3f} [{ft['low']:+.2f}, {ft['high']:+.2f}] ({ft['positive_families']}/4 pos families)", fill=(165, 185, 225), font=fms)

    # Panel 4: Summary table & 2x2 C53/C54/C57 capability synthesis
    d.rounded_rectangle([780, 480, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 494), "4. Summary (5-Seed Mean) & C53/C54/C57 B0_tx x B0_rx Synthesis", fill=(192, 132, 252), font=fb(14))
    d.text((798, 522), f"{'Arm':18s} {'T1/T5':>11s} {'Bin%':>6s} {'logP':>7s} {'d_sym':>7s} {'sw%':>5s} {'||dW||':>6s}", fill=(143, 165, 212), font=fms)
    d.line([798, 540, 1518, 540], fill=(48, 66, 108), width=1)
    tbl_arms = arm_cols + [("K1_anchor_single", "K1a1", (192, 132, 252)), ("nosnd_QI14", "nosnd", (120, 134, 160))]
    for i, (ak, _, col) in enumerate(tbl_arms):
        r = vs[ak]
        ln = f"{ak:18s} {r['top1_pct']['mean']:4.1f}/{r['top5_pct']['mean']:4.1f}% {r['binary_pair_acc_pct']['mean']:5.1f}% {r['mean_target_logp']['mean']:+6.2f} {r['delta_sym_mean']['mean']:+6.3f} {r['answer_switch_rate_pct']['mean']:4.1f}% {r['delta_w_fro']['mean']:5.2f}"
        d.text((798, 548 + i * 23), ln, fill=col, font=fms)
    d.line([798, 738, 1518, 738], fill=(48, 66, 108), width=1)
    qib_f = b0["qwen25_05b_instruct"]["by_family"]
    mm = rep["design"]["map_Q18_to_QI14"]
    inter = aggs["EXP_2x2_anchor_chunk_interaction_dsym"]["seed_t_ci95"]["mean"]
    lines = [
        f"Qwen-Instruct B0 ({qib:.1f}% bin, T1={b0['qwen25_05b_instruct']['top1_pct']:.1f}%): chain={qib_f['chain_substitution']['bin_pct']:.0f} lifo={qib_f['lifo_register_ops']['bin_pct']:.0f} cust={qib_f['chronological_custody']['bin_pct']:.0f} excl={qib_f['ordered_exclusion_v4']['bin_pct']:.0f}",
        f"Neutral Q18->QI14 R^2: orth={mm['orth_val_r2_centered']:.3f} | ridge={mm['ridge_val_r2_centered']:.3f} | 2x2 inter={inter:+.3f}",
        "C53 (34%->69%): +0.020 | C54 (69%->34%): +0.018 | C57 (69%->QI): completes 2x2 B0 table.",
        "HONESTY BOUNDARY: Dev-only pre-freeze pilot (not confirmatory). Ext repro: 0.",
    ]
    for i, ln in enumerate(lines):
        col_l = (248, 113, 113) if i == 3 else (210, 222, 244)
        d.text((798, 750 + i * 28), ln, fill=col_l, font=fms)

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
    print(f"[CR34] Starting CAUSAL-RELAY-34 Qwen2.5 L18 -> Qwen2.5-Instruct L14 v0.4 2x2 pilot (sig={sig}, check_grads={args.check_grads})", flush=True)

    assert file_sha256(POOL_PATH) == EXPECTED_POOL_FILE_SHA
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    assert pool["canonical_sha256"] == EXPECTED_POOL_CANON_SHA
    assert pool["not_for_confirmatory_evaluation"] is True

    ensure_qwen_instruct_cached()
    c34 = np.load(CR34_NPZ)
    c34_meta = json.loads(CR34_META.read_text(encoding="utf-8"))

    qi_tok = ExactBPETokenizer(str(INST_DIR / "tokenizer.json"))
    tr_tasks = [json.loads(json.dumps(t)) for t in pool["tasks"] if t["split"] == "development_train"]
    va_tasks = [json.loads(json.dumps(t)) for t in pool["tasks"] if t["split"] == "development_validation"]
    for lst in (tr_tasks, va_tasks):
        for t in lst:
            ti = qi_tok.encode(" " + t["target"])
            ai = qi_tok.encode(" " + t["alt_target"])
            assert len(ti) == 1 and len(ai) == 1
            t["target_id"] = int(ti[0])
            t["alt_id"] = int(ai[0])

    pm_va: Dict[str, str] = {}
    va_pids: List[str] = []
    pair_lookup = {pr["id"]: pr for pr in pool["pairs"]}
    for it in va_tasks:
        pr = pair_lookup[it["pair_id"]]
        pm_va[it["id"]] = pr["item_ids"][1] if pr["item_ids"][0] == it["id"] else pr["item_ids"][0]
        va_pids.append(it["pair_id"])
    va_fams = [t["family"] for t in va_tasks]
    assert len(set(va_pids)) == 32

    mu_q, c_q = c34["mu_Q_L18"].astype(np.float32), float(c34["c_Q_L18"][0])
    tr_views = _make_2x2_views(c34["tr_anchors4"], c34["tr_anchor_mean1"], c34["tr_chunks4"], c34["tr_chunk_mean1"], mu_q, c_q)
    va_views = _make_2x2_views(c34["va_anchors4"], c34["va_anchor_mean1"], c34["va_chunks4"], c34["va_chunk_mean1"], mu_q, c_q)

    tr_rx = _unpack_single_depth(c34["tr_QI14"], c34["tr_lens"], DST_LAYER)
    va_rx = _unpack_single_depth(c34["va_QI14"], c34["va_lens"], DST_LAYER)
    dst_norm = float(np.median([np.linalg.norm(b[DST_LAYER][t]) for b in tr_rx for t in range(1, b[DST_LAYER].shape[0])]))

    X_anc_tr = np.concatenate(tr_views["K4_anchors"], axis=0)
    w_orth_raw = c34["W_orth_Q18_to_QI14"].astype(np.float32)
    raw_med_orth = float(np.median(np.linalg.norm(X_anc_tr @ w_orth_raw, axis=1)))
    w_orth_sc = (w_orth_raw / np.float32(raw_med_orth + 1e-12)).astype(np.float32)

    w_ridge_raw = c34["W_ridge_Q18_to_QI14"].astype(np.float32)
    raw_med_ridge = float(np.median(np.linalg.norm(X_anc_tr @ w_ridge_raw, axis=1)))
    w_ridge_sc = (w_ridge_raw / np.float32(raw_med_ridge + 1e-12)).astype(np.float32)
    print(f"[CR34] dst_norm={dst_norm:.4f} | orth med||XW|| {raw_med_orth:.4f}->1.0 | ridge med||XW|| {raw_med_ridge:.4f}->1.0", flush=True)

    qi_eng = QwenInstructReceiverEngine(tail_start=DST_LAYER)
    p0_tr = [
        np.exp(forward_qwen_prefix_batch_lps(qi_eng, [splice_after_sink(tr_rx[i][DST_LAYER], np.zeros((4, 896), dtype=np.float32))], DST_LAYER)[0]).astype(np.float32)
        for i in range(len(tr_tasks))
    ]
    p0_tr_k1 = [
        np.exp(forward_qwen_prefix_batch_lps(qi_eng, [splice_after_sink(tr_rx[i][DST_LAYER], np.zeros((1, 896), dtype=np.float32))], DST_LAYER)[0]).astype(np.float32)
        for i in range(len(tr_tasks))
    ]

    w_by_arm = {a: (w_ridge_sc if a == "K4_anchors_ridge" else w_orth_sc) for a in TRAIN_ARMS}
    grad_checks: Dict[str, float] = {}
    for arm_nm in TRAIN_ARMS:
        net_chk = PrefixLoRAStitcher(w_by_arm[arm_nm], dst_norm, seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        p0_use = p0_tr_k1[1] if arm_nm == "K1_anchor_single" else p0_tr[1]
        gc_p = verify_qwen_grads_calibrated(qi_eng, DST_LAYER, arm_nm, net_chk, tr_views[arm_nm][1], tr_rx[1][DST_LAYER], tr_tasks[1]["target_id"], p0_use)
        grad_checks.update(gc_p)
        print(f"  [grad OK] {arm_nm} ({net_chk.n_params()}p): {gc_p}", flush=True)

    if args.check_grads:
        print(f"[CR34] --check-grads PASSED ({len(grad_checks)}/{len(grad_checks)} checks < 0.01).", flush=True)
        return 0

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    res_va: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_KEYS}

    net_z = PrefixLoRAStitcher(w_orth_sc, dst_norm, seed=0)
    ev_ns = eval_at_layer(qi_eng, DST_LAYER, [np.zeros((4, 896), dtype=np.float32) for _ in va_tasks], va_tasks, pm_va, va_rx, net=net_z)
    ev_ns["delta_w_fro"] = 0.0
    for _ in SEEDS:
        res_va["nosnd_QI14"].append(ev_ns)

    n_tr = len(tr_tasks)
    tr_tids = [t["target_id"] for t in tr_tasks]
    for a_idx, arm_nm in enumerate(TRAIN_ARMS):
        t_arm = time.perf_counter()
        p0_bank = p0_tr_k1 if arm_nm == "K1_anchor_single" else p0_tr
        print(f"  [ARM {arm_nm}] Qwen2.5 L18 -> Qwen2.5-Instruct L14 (10L left)", flush=True)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{arm_nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") in accept_sigs:
                    res_va[arm_nm].append(ck["val"])
                    if arm_nm == "K4_anchors" and "val_shuf" in ck:
                        res_va["K4_anchors_shuf"].append(ck["val_shuf"])
                    print(f"    s={sd}: [CACHED] bin={ck['val']['binary_pair_acc_pct']:.1f}% d_sym={np.mean(ck['val']['delta_sym']):+.4f}", flush=True)
                    continue

            net = PrefixLoRAStitcher(w_by_arm[arm_nm], dst_norm, seed=derive_stream_seed(sd, 23100 + a_idx * 10))
            rng_tr = derive_stream_rng(sd, 23200 + a_idx * 10)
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
                        p_s, c_s_l = net.forward_slots(tr_views[arm_nm][int(idx)])
                        caches.append(c_s_l)
                        h_list.append(splice_after_sink(tr_rx[int(idx)][DST_LAYER], p_s))
                        k_lens.append(int(p_s.shape[0]))
                        btids.append(tr_tids[int(idx)])
                        bp0.append(p0_bank[int(idx)])
                    _, _, dh_ps = partial_fwd_bwd_qwen_prefix_batch_kl(qi_eng, h_list, k_lens, DST_LAYER, btids, bp0, KL_BETA)
                    acc_g = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for c_s_l, d_p in zip(caches, dh_ps):
                        gs = net.backward_slots(d_p, c_s_l)
                        for k in net.names:
                            acc_g[k] += gs[k]
                    inv_b = np.float32(1.0 / len(idxs))
                    net.step_adamw({k: v * inv_b for k, v in acc_g.items()}, lr=lr, wd=LORA_WD)

            p_va = [net.forward_slots(x)[0] for x in va_views[arm_nm]]
            ev_va = eval_at_layer(qi_eng, DST_LAYER, p_va, va_tasks, pm_va, va_rx, net=net)
            ev_va["delta_w_fro"] = round(net.delta_w_fro(), 5)

            payload_ck: Dict[str, Any] = {"run_signature": sig, "arm": arm_nm, "seed": sd, "val": ev_va}
            if arm_nm == "K4_anchors":
                p_sh = [net.forward_slots(x)[0] for x in va_views["K4_anchors_shuf"]]
                ev_sh = eval_at_layer(qi_eng, DST_LAYER, p_sh, va_tasks, pm_va, va_rx, net=net)
                ev_sh["delta_w_fro"] = ev_va["delta_w_fro"]
                payload_ck["val_shuf"] = ev_sh
                res_va["K4_anchors_shuf"].append(ev_sh)

            tmp_ck = ck_path.with_suffix(".json.tmp")
            write_strict_json(tmp_ck, payload_ck)
            tmp_ck.replace(ck_path)
            res_va[arm_nm].append(ev_va)
            print(
                f"    s={sd}: T1/T5={ev_va['top1_pct']:.1f}/{ev_va['top5_pct']:.1f}% bin={ev_va['binary_pair_acc_pct']:.1f}% "
                f"logP={ev_va['mean_target_logp']:+.3f} d_sym={np.mean(ev_va['delta_sym']):+.4f}",
                flush=True,
            )
        print(f"  [ARM {arm_nm} done in {time.perf_counter() - t_arm:.1f}s]", flush=True)

    def summarize_arm(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        keys = ("top1_pct", "top5_pct", "mean_target_logp", "binary_pair_acc_pct", "answer_switch_rate_pct", "learned_alpha", "learned_scale", "delta_w_fro")
        out = {k: student_t_ci95([r[k] for r in runs]) for k in keys}
        out["delta_sym_mean"] = student_t_ci95([float(np.mean(r["delta_sym"])) for r in runs])
        return out

    val_sum = {nm: summarize_arm(res_va[nm]) for nm in ALL_KEYS}

    def pair_effect_stat(per_seed_vals: List[List[float]], idx: int) -> Dict[str, Any]:
        p_by_s, upids, pfams = [], [], []
        for sv in per_seed_vals:
            pv, upids, pfams = _pair_avg(sv, va_pids, va_fams)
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
            "item_bootstrap_ci95": _stratified_boot_c53(pair_bar, pfams, effect_index=idx, seed_root=20270102),
            "pair_level": pl,
            "two_sided_sign_flip": sign_flip_pvalue(pair_bar, idx),
            "raw_sign_flip_p": float(pl["p_value"]),
            "per_family_means": pf,
        }

    effects = {
        "H1_K4anc_minus_K1ancrep4_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_va["K4_anchors"], res_va["K1_anchor_repeat4"])
        ],
        "H2_K4chk_minus_K1chkrep4_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_va["K4_chunks"], res_va["K1_chunk_repeat4"])
        ],
        "H3_K4anc_minus_K4chk_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_va["K4_anchors"], res_va["K4_chunks"])
        ],
        "H4_K4anc_minus_nosnd_logp": [
            [a - b for a, b in zip(ra["gold_target_logp"], rb["gold_target_logp"])]
            for ra, rb in zip(res_va["K4_anchors"], res_va["nosnd_QI14"])
        ],
        "EXP_K4anc_minus_shuf_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_va["K4_anchors"], res_va["K4_anchors_shuf"])
        ],
        "EXP_K4anc_minus_K1single_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_va["K4_anchors"], res_va["K1_anchor_single"])
        ],
        "EXP_K4anc_orth_minus_ridge_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_va["K4_anchors"], res_va["K4_anchors_ridge"])
        ],
        "EXP_2x2_anchor_chunk_interaction_dsym": [
            [(a - b) - (c - d) for a, b, c, d in zip(ra["delta_sym"], rb["delta_sym"], rc["delta_sym"], rd["delta_sym"])]
            for ra, rb, rc, rd in zip(res_va["K4_anchors"], res_va["K1_anchor_repeat4"], res_va["K4_chunks"], res_va["K1_chunk_repeat4"])
        ],
    }
    for ak in ALL_KEYS:
        effects[f"EXP_{ak}_dsym"] = [[v for v in r["delta_sym"]] for r in res_va[ak]]

    aggs = {k: pair_effect_stat(v, i + 1) for i, (k, v) in enumerate(effects.items())}
    raw_ps = [
        aggs["H1_K4anc_minus_K1ancrep4_dsym"]["raw_sign_flip_p"],
        aggs["H2_K4chk_minus_K1chkrep4_dsym"]["raw_sign_flip_p"],
        aggs["H3_K4anc_minus_K4chk_dsym"]["raw_sign_flip_p"],
        aggs["H4_K4anc_minus_nosnd_logp"]["raw_sign_flip_p"],
    ]
    holm_ps = holm_adjust(raw_ps)
    hyps: Dict[str, Any] = {}
    for (hid, ek, thr, desc), hp in zip(
        [
            ("H1", "H1_K4anc_minus_K1ancrep4_dsym", THRESHOLDS["H1"], "d_sym(K4_anchors - K1_anchor_repeat4) > +0.15 nats (matched 7,168B capable-tx x capable-rx)"),
            ("H2", "H2_K4chk_minus_K1chkrep4_dsym", THRESHOLDS["H2"], "d_sym(K4_chunks - K1_chunk_repeat4) > +0.10 nats (matched 7,168B chunk multi-slot)"),
            ("H3", "H3_K4anc_minus_K4chk_dsym", THRESHOLDS["H3"], "d_sym(K4_anchors - K4_chunks) > +0.10 nats (quarter-end causal anchors vs 20-tok chunk blur)"),
            ("H4", "H4_K4anc_minus_nosnd_logp", THRESHOLDS["H4"], "logP(K4_anchors - nosnd_QI14) > +1.00 nats (causal sender necessity)"),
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

    fam_t_df3 = {
        k: _family_t_ci95_df3(aggs[k]["per_family_means"])
        for k in (
            "H1_K4anc_minus_K1ancrep4_dsym",
            "H2_K4chk_minus_K1chkrep4_dsym",
            "H3_K4anc_minus_K4chk_dsym",
            "H4_K4anc_minus_nosnd_logp",
            "EXP_2x2_anchor_chunk_interaction_dsym",
        )
    }

    report: Dict[str, Any] = {
        "schema": "causal-relay-34-qwen-to-instruct-v04-report/v1",
        "study_id": "CAUSAL-RELAY-34",
        "claim_id": "C57",
        "status": "development_only_pre_freeze_pilot",
        "not_for_confirmatory_evaluation": True,
        "pytorch_reference_parity_verified": False,
        "external_independent_reproductions": 0,
        "direction": "Qwen2.5-0.5B L18 -> Qwen2.5-0.5B-Instruct L14 (2x2 Anchor-vs-Chunk x K4-vs-4xK1 on DRAFT-K4-BUDGET v0.4)",
        "run_signature": sig,
        "resumed_from_signature": args.resume_sig or None,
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
            "sender_repo": "Qwen/Qwen2.5-0.5B",
            "receiver_repo": "Qwen/Qwen2.5-0.5B-Instruct",
            "receiver_revision": INST_REV,
            "n_train_items": 128,
            "n_val_items": 64,
            "n_val_pairs": 32,
            "families": list(C53_FAMILIES),
            "src_layer": SRC_LAYER,
            "dst_layer": DST_LAYER,
            "dst_norm": round(dst_norm, 4),
            "map_Q18_to_QI14": c34_meta["map_Q18_to_QI14"],
            "w_train_scaling": {
                "orth_raw_med_xw_norm": round(raw_med_orth, 4),
                "ridge_raw_med_xw_norm": round(raw_med_ridge, 4),
                "scaled_med_xw_norm": 1.0,
            },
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
        "b0_plain_text_val": c34_meta["b0_plain_text_val"],
        "val_summary_5seed": val_sum,
        "aggregates": aggs,
        "hypotheses": hyps,
        "exploratory": {
            "family_level_t_df3": fam_t_df3,
        },
    }

    fig_path = ASSETS_DIR / "causal_relay_34_qwen_to_instruct_v04.png"
    fig_sha = render_chart_34(report, fig_path)
    report["figure_path"] = "assets/causal_relay_34_qwen_to_instruct_v04.png"
    report["figure_sha256"] = fig_sha

    rep_path = BENCH_DIR / "causal_relay_34_report.json"
    write_strict_json(rep_path, report)
    print(f"[CR34] Report written -> {rep_path} ({file_sha256(rep_path)[:16]}...)", flush=True)
    for hid in ("H1", "H2", "H3", "H4"):
        h = hyps[hid]
        print(f"  {hid}: mean={aggs[h['aggregate_key']]['seed_t_ci95']['mean']:+.4f} holm_p={h['holm_p']:.5f} supported={h['supported']} failed={h['failed_criteria']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
