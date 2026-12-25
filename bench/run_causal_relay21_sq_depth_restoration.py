#!/usr/bin/env python3
"""CAUSAL-RELAY-21 (C44): Cross-family depth restoration — does restoring Qwen2.5 `L12..L19`
cure cross-family `context_anchor` inversion & lift `neg_polarity` (`SmolLM2 L{12,18} -> Qwen2.5 L12`
vs `C38`'s `S18 -> Q20`)?

Uses strictly zero-dictionary, zero-overlap neutral-corpus `W_orth` maps (`C38` showed expansion
`576->896` strongly favors semi-orthogonal Procrustes over Ridge) cached by
`extract_causal_relay21_sq_l12_maps.py` (`S12->Q12 R^2=0.3363`, `S18->Q12 R^2=0.3813`) and
`causal_relay_15_cache/w_ctx_rev_mid_maps.npz` (`S18->Q24 R^2=0.0137`).

Uses exact C28/C38/C42 hyperparameters (`lr=0.006->0.001`, `kl_beta=0.50`, `wd=0.05`, `ep=8`,
`11,778` params, `4,608 B` FP16 K=4 tail4, Qwen2.5 pos0 sink pinned) across 5 fresh seeds `24101..24105`:
  * `S12_orth_Q12`: SmolLM2 L12 -> W_orth_S12_to_Q12 -> Qwen2.5 L12 (12L, skip 0, layer-matched)
  * `S18_orth_Q12`: SmolLM2 L18 -> W_orth_S18_to_Q12 -> Qwen2.5 L12 (12L, skip 0, peak S18)
  * `S18_orth_Q20`: SmolLM2 L18 -> W_orth_S18_to_Q24 -> Qwen2.5 L20 (4L, skip 8, fresh-seed C38 anchor)
  * `nosnd_Q12`:    zero-sender control at Q12 (0 training steps)

Pre-registered confirmatory hypotheses (Holm sign-flip `p < 0.05`, 10k stratified bootstrap,
>=4/5 positive seeds):
  - H1 (Cross-family depth cures `ctx_anc`, n=16):   `d_sym_anc(S18_orth_Q12) - d_sym_anc(S18_orth_Q20) > 1.00 nats`
  - H2 (Cross-family depth lifts `neg_pol`, n=16):   `d_sym_neg(S18_orth_Q12) - d_sym_neg(S18_orth_Q20) > 0.30 nats`
  - H3 (Layer-matched S12->Q12 blind signal, n=64):  `d_sym_v2(S12_orth_Q12) > 0.50 nats`
  - H4 (Causal necessity vs nosnd_Q12, n=64):        `logP_v2(S18_orth_Q12) - logP_v2(nosnd_Q12) > 1.00 nats`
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
    sign_flip_pvalue,
    student_t_ci95,
    write_strict_json,
)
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
from run_causal_relay08_reverse_w2s import (  # noqa: E402
    QWEN_RECV_NPZ,
    QwenReceiverEngine,
    _unpack_bounds,
    load_qwen_emb_f32_mmap,
)
from run_causal_relay11_blind_prefix import PrefixLoRAStitcher, splice_after_sink  # noqa: E402
from run_causal_relay12_k4_dualbasis import select_k4_slots  # noqa: E402
from run_causal_relay14_sq_double_dissoc import (  # noqa: E402
    forward_qwen_prefix_batch_lps,
    partial_fwd_bwd_qwen_prefix_batch_kl,
)
from run_causal_relay19_depth_restoration import eval_at_layer, verify_arm_grads_at_layer  # noqa: E402

CR21_NPZ = TMP_ROOT / "causal_relay_21_cache" / "sq_l12_prefix_and_maps.npz"
CR15_MAPS_NPZ = TMP_ROOT / "causal_relay_15_cache" / "w_ctx_rev_mid_maps.npz"
CKPT_DIR = TMP_ROOT / "causal_relay_21_ckpt"

SEEDS = [24101, 24102, 24103, 24104, 24105]
THRESHOLDS = {"H1": 1.00, "H2": 0.30, "H3": 0.50, "H4": 1.00}
DEPTHS = (12, 20)

# (arm_name, src_layer, dst_layer, map_source, map_key)
ARM_SPECS: List[Tuple[str, int, int, str, str]] = [
    ("S12_orth_Q12", 12, 12, "cr21", "W_orth_S12_to_Q12"),
    ("S18_orth_Q12", 18, 12, "cr21", "W_orth_S18_to_Q12"),
    ("S18_orth_Q20", 18, 20, "cr15", "W_orth_S18"),
]


def prep_s_features(seqs: Sequence[np.ndarray], mu_s: np.ndarray, c_s: float) -> List[np.ndarray]:
    return [((select_k4_slots(s, "tail4").astype(np.float32) - mu_s[None, :]) / np.float32(c_s)).astype(np.float32) for s in seqs]


def unpack_seq(arr: np.ndarray, lens: np.ndarray) -> List[np.ndarray]:
    return [arr[i, : int(lens[i])].astype(np.float32) for i in range(int(lens.shape[0]))]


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


def render_chart_21(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-21 -- CROSS-FAMILY DEPTH RESTORATION: SmolLM2 L{12,18} -> Qwen2.5 L{12,20}", fill=(238, 244, 255), font=fb(16))
    d.text((28, 42), "Zero-dict W_orth | 4.6 KB FP16 K=4 tail4 | 11,778p | lr=0.006->0.001 kl=0.5 wd=0.05 ep=8 | 5 seeds 24101..24105 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 ctx_anc S18 Q12-Q20 > 1.00", "H1_ctx_anc_S18_Q12_minus_Q20_dsym", 1.00, rep["hypotheses"]["H1"]["supported"]),
        ("H2 neg_pol S18 Q12-Q20 > 0.30", "H2_neg_pol_S18_Q12_minus_Q20_dsym", 0.30, rep["hypotheses"]["H2"]["supported"]),
        ("H3 v2 dsym S12_orth_Q12 > 0.50", "H3_v2_S12_orth_Q12_dsym", 0.50, rep["hypotheses"]["H3"]["supported"]),
        ("H4 v2 logP S18_Q12-nosnd > 1.00", "H4_v2_S18_Q12_minus_nosnd_logp", 1.00, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.5, 0.0, 1.5]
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
    d.text((42, 412), "H1/H2 n=16 each; H3/H4 n=64. Yellow = pre-registered threshold.", fill=(154, 174, 216), font=fms)

    # Panel 2: Copy-head audit cross-family (S18_Q20 vs S18_Q12 vs S12_Q12 vs Qwen plain text)
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. Cross-Family Copy-Head Audit (context_anchor HA00..HA07)", fill=(248, 113, 113), font=fb(14))
    ca = rep["ctx_anc_copy_head_audit"]
    xs_lbl = ["S18->Q20\n(skip 8)", "S18->Q12\n(skip 0)", "S12->Q12\n(match)", "Plain\nQwen"]
    c_list = [
        ca["S18_orth_Q20"],
        ca["S18_orth_Q12"],
        ca["S12_orth_Q12"],
        {"alt_gt_tgt_pct": 56.25, "alt_top1_pct": 0.0, "alt_top5_pct": 12.5, "tgt_top5_pct": 18.75, "alt_minus_tgt_logp": 0.0849},
    ]
    cx0, cx1, cy0, cy1 = 842, 1488, 150, 384
    d.rectangle([cx0, cy0, cx1, cy1], outline=(48, 66, 108), width=1)
    for pct in (0, 25, 50, 75, 100):
        yy = cy1 - pct / 100.0 * (cy1 - cy0)
        d.line([cx0, yy, cx1, yy], fill=(28, 40, 68), width=1)
        d.text((cx0 - 38, yy - 6), f"{pct}%", fill=(154, 174, 216), font=fms)
    xpos = [cx0 + i * (cx1 - cx0) / 3.0 for i in range(4)]
    for i, xl in enumerate(xs_lbl):
        for li, ln in enumerate(xl.split("\n")):
            d.text((xpos[i] - 28, cy1 + 8 + li * 14), ln, fill=(224, 232, 248), font=fms)
    for ci_i, (lbl, key, col) in enumerate((
        ("ALT>TGT", "alt_gt_tgt_pct", (248, 113, 113)),
        ("ALT T5", "alt_top5_pct", (251, 191, 36)),
        ("ALT T1", "alt_top1_pct", (167, 139, 250)),
        ("TGT T5", "tgt_top5_pct", (52, 211, 153)),
    )):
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

    # Panel 3: Per-family delta_sym bar chart
    d.rounded_rectangle([24, 476, 756, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Per-Family delta_sym (nats): Cross-Family S->Q L12 vs L20", fill=(96, 165, 250), font=fb(14))
    bar_arms = [
        ("S18->Q20", "S18_orth_Q20", (248, 113, 113)),
        ("S18->Q12", "S18_orth_Q12", (52, 211, 153)),
        ("S12->Q12", "S12_orth_Q12", (96, 165, 250)),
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
    d.text((798, 490), "4. v2 & OOT Summary (5-Seed Mean) + Zero-Shot W_orth", fill=(251, 191, 36), font=fb(14))
    d.text((798, 522), "Arm           v2 T1/T5   Bin   logP  d_sym   OOT T1/T5  Bin   logP  ||dW||", fill=(154, 174, 216), font=fms)
    d.line([798, 542, 1516, 542], fill=(48, 66, 108), width=1)
    v2s, oots = rep["v2_summary_5seed"], rep["oot_summary_5seed"]
    for ri, (ak, col) in enumerate((
        ("S12_orth_Q12", (96, 165, 250)),
        ("S18_orth_Q12", (52, 211, 153)),
        ("S18_orth_Q20", (248, 113, 113)),
        ("nosnd_Q12", (148, 163, 184)),
    )):
        y = 560 + ri * 40
        vm, om = v2s[ak], oots[ak]
        line = (
            f"{ak:<13s} {vm['top1_pct']['mean']:4.1f}/{vm['top5_pct']['mean']:4.1f}  "
            f"{vm['binary_pair_acc_pct']['mean']:4.1f}  {vm['mean_target_logp']['mean']:+5.2f}  "
            f"{vm['delta_sym_mean']['mean']:+5.2f}  {om['top1_pct']['mean']:4.1f}/{om['top5_pct']['mean']:4.1f}  "
            f"{om['binary_pair_acc_pct']['mean']:4.1f}  {om['mean_target_logp']['mean']:+5.2f}  "
            f"{vm['delta_w_fro']['mean']:5.2f}"
        )
        d.text((798, y), line, fill=col, font=fms)
    d.line([798, 728, 1516, 728], fill=(48, 66, 108), width=1)
    d.text((798, 742), "Zero-shot W_orth (0 train steps, v2):", fill=(96, 165, 250), font=fms)
    for zi, (ak, zm) in enumerate(rep["zeroshot_orth_v2"].items()):
        d.text(
            (798, 766 + zi * 22),
            f"  {ak:<13s}: T1/T5={zm['top1_pct']:4.1f}/{zm['top5_pct']:4.1f}% bin={zm['binary_pair_acc_pct']:5.1f}% logP={zm['mean_target_logp']:+5.2f} d={float(np.mean(zm['delta_sym'])):+5.2f} ALT>T={zm['ctx_anc_copy']['alt_gt_tgt_pct']:.0f}%",
            fill=(200, 215, 240),
            font=fms,
        )
    d.text((798, 844), "Ref plain Qwen2.5 blind v2: 35.9/60.9%, bin 62.5%, logP -2.96, d +0.65", fill=(180, 198, 232), font=fms)
    d.text((798, 866), "Neutral R^2 (orth): S12->Q12 0.336 | S18->Q12 0.381 | S18->Q24 0.014", fill=(154, 174, 216), font=fms)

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
    print(f"[CR21] Starting CAUSAL-RELAY-21 (sig={sig}, check_grads={args.check_grads})", flush=True)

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

    c21 = np.load(CR21_NPZ)
    c15 = np.load(CR15_MAPS_NPZ)
    qz = np.load(QWEN_RECV_NPZ)

    tr_bnds = _unpack_bounds(qz, "tr", DEPTHS)
    ho_bnds = _unpack_bounds(qz, "ho", DEPTHS)
    oot_bnds = _unpack_bounds(qz, "oot", DEPTHS)
    dst_norms = {
        L: float(np.median([np.linalg.norm(b[L][t]) for b in tr_bnds for t in range(1, b[L].shape[0])]))
        for L in DEPTHS
    }
    print(f"[CR21] dst_norms={ {L: round(v, 4) for L, v in dst_norms.items()} }", flush=True)

    q_emb_mm = load_qwen_emb_f32_mmap(create_if_missing=True)
    q_eng = QwenReceiverEngine(tail_start=min(DEPTHS), emb_f32=q_emb_mm)

    # Precompute features per arm
    feat_tr: Dict[str, List[np.ndarray]] = {}
    feat_ho: Dict[str, List[np.ndarray]] = {}
    feat_oot: Dict[str, List[np.ndarray]] = {}
    W_map: Dict[str, np.ndarray] = {}
    for nm, sL, _dL, msrc, mkey in ARM_SPECS:
        tr_seq = unpack_seq(c21[f"tr_L{sL}"], c21["tr_lens"])
        ho_seq = unpack_seq(c21[f"ho_L{sL}"], c21["ho_lens"])
        oot_seq = unpack_seq(c21[f"oot_L{sL}"], c21["oot_lens"])
        mz = c21 if msrc == "cr21" else c15
        mu_s = mz[f"mu_S_L{sL}"].astype(np.float32)
        c_s = float(mz[f"c_S_L{sL}"][0])
        feat_tr[nm] = prep_s_features(tr_seq, mu_s, c_s)
        feat_ho[nm] = prep_s_features(ho_seq, mu_s, c_s)
        feat_oot[nm] = prep_s_features(oot_seq, mu_s, c_s)
        W_map[nm] = mz[mkey].astype(np.float32)

    p0_tr_by_L: Dict[int, List[np.ndarray]] = {}
    for L in DEPTHS:
        p0_list = []
        for i in range(len(v2["train_tasks"])):
            h_z = splice_after_sink(tr_bnds[i][L], np.zeros((4, 896), dtype=np.float32))
            p0_list.append(np.exp(forward_qwen_prefix_batch_lps(q_eng, [h_z], L)[0]).astype(np.float32))
        p0_tr_by_L[L] = p0_list

    # 15/15 steepest-direction gradient checks across all 3 arms
    grad_checks: Dict[str, float] = {}
    for nm, _sL, dL, _msrc, _mkey in ARM_SPECS:
        net_chk = PrefixLoRAStitcher(W_map[nm], dst_norms[dL], seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        gc = verify_arm_grads_at_layer(q_eng, dL, nm, net_chk, feat_tr[nm][0], tr_bnds[0][dL], v2["train_tasks"][0]["target_id"], p0_tr_by_L[dL][0])
        grad_checks.update(gc)
        print(f"  [grad OK] {nm} ({net_chk.n_params()}p, L{dL}..L23): {gc}", flush=True)

    if args.check_grads:
        print(f"[CR21] --check-grads PASSED ({len(grad_checks)}/{len(grad_checks)} checks < 0.01).", flush=True)
        return 0

    pm_ho = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    pm_oot = {a: b for a, b in oot["pairs"]} | {b: a for a, b in oot["pairs"]}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]
    oot_fams = [t["family"] for t in oot["tasks"]]

    # Zero-shot W_orth diagnostics (0 training steps)
    zs_orth: Dict[str, Any] = {}
    for nm, _sL, dL, _msrc, _mkey in ARM_SPECS:
        net_0 = PrefixLoRAStitcher(W_map[nm], dst_norms[dL], seed=0)
        p_ho0 = [net_0.forward_slots(x)[0] for x in feat_ho[nm]]
        ev0 = eval_at_layer(q_eng, dL, p_ho0, v2["heldout_tasks"], pm_ho, ho_bnds, net=net_0, track_copy_anc=True)
        zs_orth[nm] = ev0
        print(f"  [ZS {nm}] v2 T1/T5={ev0['top1_pct']:4.1f}/{ev0['top5_pct']:4.1f}% bin={ev0['binary_pair_acc_pct']:5.1f}% logP={ev0['mean_target_logp']:+.2f} d={float(np.mean(ev0['delta_sym'])):+.3f} ALT>T={ev0['ctx_anc_copy']['alt_gt_tgt_pct']:.0f}%", flush=True)

    # Zero-sender baseline at Q12
    net_z = PrefixLoRAStitcher(W_map["S18_orth_Q12"], dst_norms[12], seed=0)
    z_ho = [np.zeros((4, 896), dtype=np.float32) for _ in feat_ho["S18_orth_Q12"]]
    z_oot = [np.zeros((4, 896), dtype=np.float32) for _ in feat_oot["S18_orth_Q12"]]
    ev_nosnd_v2 = eval_at_layer(q_eng, 12, z_ho, v2["heldout_tasks"], pm_ho, ho_bnds, net=net_z, track_copy_anc=False)
    ev_nosnd_oot = eval_at_layer(q_eng, 12, z_oot, oot["tasks"], pm_oot, oot_bnds, net=net_z, track_copy_anc=False)
    ev_nosnd_v2["delta_w_fro"] = 0.0
    ev_nosnd_oot["delta_w_fro"] = 0.0
    print(f"  [nosnd_Q12] v2 logP={ev_nosnd_v2['mean_target_logp']:+.2f} | OOT logP={ev_nosnd_oot['mean_target_logp']:+.2f}", flush=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    all_keys = [a[0] for a in ARM_SPECS] + ["nosnd_Q12"]
    v2_res: Dict[str, List[Dict[str, Any]]] = {k: [] for k in all_keys}
    oot_res: Dict[str, List[Dict[str, Any]]] = {k: [] for k in all_keys}
    for _ in SEEDS:
        v2_res["nosnd_Q12"].append(ev_nosnd_v2)
        oot_res["nosnd_Q12"].append(ev_nosnd_oot)

    n_tr = len(v2["train_tasks"])
    tr_tids = [t["target_id"] for t in v2["train_tasks"]]

    for a_idx, (nm, sL, dL, _msrc, _mkey) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        print(f"  [ARM {nm}] S{sL}->Q{dL} lr={LORA_LR_START}->{LORA_LR_END} kl={KL_BETA} wd={LORA_WD} ep={FIXED_EPOCHS}", flush=True)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") == sig:
                    v2_res[nm].append(ck["v2"])
                    oot_res[nm].append(ck["oot"])
                    print(f"    s={sd}: [CACHED] v2 d={np.mean(ck['v2']['delta_sym']):+.3f} OOT d={np.mean(ck['oot']['delta_sym']):+.3f}", flush=True)
                    continue

            net = PrefixLoRAStitcher(W_map[nm], dst_norms[dL], seed=derive_stream_seed(sd, 11100 + a_idx * 10))
            rng_tr = derive_stream_rng(sd, 11200 + a_idx * 10)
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
                        p_s, c_s = net.forward_slots(feat_tr[nm][int(idx)])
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
            p_ho = [net.forward_slots(x)[0] for x in feat_ho[nm]]
            p_oot = [net.forward_slots(x)[0] for x in feat_oot[nm]]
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
                "n_params": 0 if nm == "nosnd_Q12" else 11778,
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
        "H1_ctx_anc_S18_Q12_minus_Q20_dsym": mat_agg((vm_ds["S18_orth_Q12"] - vm_ds["S18_orth_Q20"])[:, anc_idx], anc_fams, ["context_anchor"], 0),
        "H2_neg_pol_S18_Q12_minus_Q20_dsym": mat_agg((vm_ds["S18_orth_Q12"] - vm_ds["S18_orth_Q20"])[:, neg_idx], neg_fams, ["neg_polarity"], 1),
        "H3_v2_S12_orth_Q12_dsym": mat_agg(vm_ds["S12_orth_Q12"], ho_fams, FAMILIES, 2),
        "H4_v2_S18_Q12_minus_nosnd_logp": mat_agg(vm_lp["S18_orth_Q12"] - vm_lp["nosnd_Q12"], ho_fams, FAMILIES, 3),
        "EXP_v2_S18_Q12_minus_Q20_logp": mat_agg(vm_lp["S18_orth_Q12"] - vm_lp["S18_orth_Q20"], ho_fams, FAMILIES, 10),
        "EXP_oot_S18_Q12_minus_Q20_dsym": mat_agg(om_ds["S18_orth_Q12"] - om_ds["S18_orth_Q20"], oot_fams, OOT_FAMILIES, 11),
        "EXP_oot_S18_Q12_minus_Q20_logp": mat_agg(om_lp["S18_orth_Q12"] - om_lp["S18_orth_Q20"], oot_fams, OOT_FAMILIES, 12),
        "EXP_v2_S12_minus_S18_Q12_dsym": mat_agg(vm_ds["S12_orth_Q12"] - vm_ds["S18_orth_Q12"], ho_fams, FAMILIES, 13),
    }
    for hi_o, ak in enumerate(("S12_orth_Q12", "S18_orth_Q12", "S18_orth_Q20")):
        aggs[f"EXP_v2_{ak}_dsym"] = mat_agg(vm_ds[ak], ho_fams, FAMILIES, 20 + hi_o)
        aggs[f"EXP_oot_{ak}_dsym"] = mat_agg(om_ds[ak], oot_fams, OOT_FAMILIES, 30 + hi_o)

    h_keys = [
        "H1_ctx_anc_S18_Q12_minus_Q20_dsym",
        "H2_neg_pol_S18_Q12_minus_Q20_dsym",
        "H3_v2_S12_orth_Q12_dsym",
        "H4_v2_S18_Q12_minus_nosnd_logp",
    ]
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

    out_png = ASSETS_DIR / "causal_relay_21_sq_depth_restoration.png"
    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/21.0",
        "study_id": "CAUSAL-RELAY-21",
        "direction": "Cross-family depth restoration: SmolLM2 L{12,18} K=4 tail4 (W_orth) -> Qwen2.5 L{12,20}",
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
            "prefix_fp16_bytes_K4_S": 4 * 576 * 2,
            "thresholds_nats": THRESHOLDS,
            "grad_checks": grad_checks,
        },
        "ctx_anc_copy_head_audit": {ak: mean_copy(v2_res[ak]) for ak in ("S12_orth_Q12", "S18_orth_Q12", "S18_orth_Q20")},
        "zeroshot_orth_v2": zs_orth,
        "v2_summary_5seed": summarize(v2_res),
        "oot_summary_5seed": summarize(oot_res),
        "aggregates": aggs,
        "hypotheses": hypotheses,
        "figure_path": "assets/causal_relay_21_sq_depth_restoration.png",
    }
    fig_sha = render_chart_21(rep, out_png)
    rep["figure_sha256"] = fig_sha
    out_json = BENCH_DIR / "causal_relay_21_report.json"
    write_strict_json(out_json, rep)

    print(f"\n[CR21] DONE in {rep['runtime_seconds']:.1f}s -> {out_json}", flush=True)
    for hname, hk in zip(("H1", "H2", "H3", "H4"), h_keys):
        a = aggs[hk]
        ci = a["seed_t_ci95"]
        h = hypotheses[hname]
        print(
            f"  {hname} ({hk}): {ci['mean']:+.4f} t=[{ci['low']:+.4f},{ci['high']:+.4f}] "
            f"({a['positive_seeds']}/5, Holm p={a['holm_p_value']:.5f}) -> {'PASS' if h['supported'] else 'FAIL'} {h['failed_criteria']}",
            flush=True,
        )
    print(f"  figure_sha256={fig_sha}", flush=True)
    print(f"  report_sha256={file_sha256(out_json)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
