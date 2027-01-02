#!/usr/bin/env python3
"""CAUSAL-RELAY-35 (C58): Bidirectional 3-Family Zero-Text 2-Hop Cycle via a `70M GPT-NeoX`
Intermediate Bottleneck (`SmolLM2-135M L18 -> 2L Pythia-70M [L2..L3, 0 text] -> 10L Qwen2.5-0.5B L14`)
+ Exploratory Neutral-Corpus Spectral Effective-Rank (`erank`) 6-Fold LOPO Atlas Diagnostics.

PARITY DISCLOSURE: `pytorch_reference_parity_verified: false` (PyTorch/Transformers/Safetensors
absent on Android Termux; pinned manifest at `bench/dev/pythia70m_checkpoint_manifest.json`).

Completes the 3-point Middle-Hop Capacity Asymmetry Test (`C41` `0.27x` vs `C55` `7.1x` vs `C58` `0.52x`):
  - Routes `135M SmolLM2-135M L18` (`576-D`) -> `70M Pythia-70M` (`GPT-NeoX`, `512-D`, `2` frozen
    parallel-residual blocks `L2..L3`, ZERO text tokens) -> `494M Qwen2.5-0.5B L14` (`896-D`, `10L` left),
    5 fresh seeds `38101..38105`:
      * `S18_2hop_P2_4_Q14` (`11,266`p): `S18 -> W_ridge(S18->P2) -> 2L Pythia [L2..L3] -> W_ridge(P4->Q14)`
      * `S18_2hop_lin512_Q14` (`11,266`p): `S18 -> W_ridge(S18->P2) -> 0L Pythia -> W_ridge(P2->Q14)`
      * `S18_2hop_orth_P2_4_Q14` (`11,266`p): `S18 -> s_orth*W_orth(S18->P2) -> 2L Pythia [L2..L3] -> W_ridge(P4->Q14)`
      * `S18_1hop_orth_Q14` (`11,778`p): Direct 1-hop `SmolLM2 L18 -> W_orth(S18->Q14) -> Qwen2.5 L14` ceiling
      * `S18_2hop_shuf_Q14` (`11,266`p eval control): Reversed `[3,2,1,0]` slot order on `S18_2hop_P2_4_Q14`
      * `nosnd_Q14` (`0`p): Zeroed `4x896` prefix

Pre-registered confirmatory hypotheses (ALL 4 on brand-new prospective `CAUSAL-RELAY-35` runs,
directional `greater`, Holm-adjusted pair-level sign-flip `p < 0.05`, 10k stratified pair bootstrap):
  - H1 (3-family 2-hop transfer via 70M GPT-NeoX on v2, 32 pairs): `d_sym_v2(S18_2hop_P2_4_Q14) > +0.50 nats`
  - H2 (3-family 2-hop OOT generalization via GPT-NeoX, 12 pairs): `d_sym_OOT(S18_2hop_P2_4_Q14) > +0.25 nats`
  - H3 (Hop-1 on-manifold Ridge vs off-manifold Orth at P2, 32p):  `logP_v2(S18_2hop_P2_4_Q14 - S18_2hop_orth_P2_4_Q14) > +0.50 nats`
  - H4 (70M middle-hop 2L Pythia vs 0L rank-512 linear, 32 pairs): `logP_v2(S18_2hop_P2_4_Q14 - S18_2hop_lin512_Q14) > +0.15 nats`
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

import relay_atlas_core as atlas_core  # noqa: E402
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
CR35_META = TMP_ROOT / "causal_relay_35_cache" / "meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_35_ckpt"

DST_LAYER = 14
SEEDS = [38101, 38102, 38103, 38104, 38105]
THRESHOLDS = {"H1": 0.50, "H2": 0.25, "H3": 0.50, "H4": 0.15}

TRAIN_SPECS: List[Tuple[str, str, str, str]] = [
    ("S18_2hop_P2_4_Q14", "p4_ridge", "cr27", "W_ridge_P4_to_Q14"),
    ("S18_2hop_lin512_Q14", "p2_lin", "cr35", "W_ridge_P2_to_Q14"),
    ("S18_2hop_orth_P2_4_Q14", "p4_orth", "cr27", "W_ridge_P4_to_Q14"),
    ("S18_1hop_orth_Q14", "s18_direct", "cr24", "W_orth_S18_to_Q14"),
]
ALL_KEYS = (
    "S18_2hop_P2_4_Q14",
    "S18_2hop_lin512_Q14",
    "S18_2hop_orth_P2_4_Q14",
    "S18_1hop_orth_Q14",
    "S18_2hop_shuf_Q14",
    "nosnd_Q14",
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


def _exploratory_erank_lopo_diagnostic(erank_map: Mapping[str, Any]) -> Dict[str, Any]:
    """Post-C56 exploratory diagnostic: replace additive `aniso_ridge_gain` with neutral-corpus
    Shannon spectral effective rank `log(erank(XW))/log(min(Ds,Dd))` + depth-gated `rem_frac * R^2`
    under the same 6-fold LOPO split across the 30 1-hop 3-family cells (explicitly labeled
    `exploratory_post_c56_diagnostic: true`, NOT a confirmatory hypothesis).
    """
    r33 = json.loads((BENCH_DIR / "causal_relay_33_report.json").read_text(encoding="utf-8"))
    cells = r33["mechanistic_atlas_lopo"]["cells"]
    dims = {"pythia70m": (6, 512), "smollm2_135m": (30, 576), "qwen25_05b": (24, 896)}

    y_all = np.asarray([float(c["observed_delta_sym"]) for c in cells], dtype=np.float64)
    dirs = sorted({c["direction"] for c in cells})
    X_lin = np.asarray(
        [[c["atlas_lin_features"][k] for k in ("src_depth_frac", "dst_depth_frac", "layer_offset", "dim_ratio", "is_ridge")] for c in cells],
        dtype=np.float64,
    )
    X_erank = []
    erank_records = []
    for c in cells:
        sm, sL, dm, dL = c["src_model"], int(c["src_layer"]), c["dst_model"], int(c["dst_layer"])
        pkey = f"{sm}_L{sL}->{dm}_L{dL}"
        em = erank_map[pkey]
        er_val = float(em["erank_ridge_val"] if c["map_class"] == "ridge" else em["erank_orth_val"])
        Ld, Dd = dims[dm]
        _, Ds = dims[sm]
        rem_frac = float(Ld - dL) / float(Ld)
        er_ratio = math.log(max(1.0, er_val)) / math.log(float(min(Ds, Dd)))
        r2_clip = float(c["mech_features"]["neutral_r2_clipped"])
        mf = c["mech_features"]
        X_erank.append([
            float(mf["b0_rx_train_margin"]),
            float(mf["b0_tx_train_margin"]),
            float(mf["rem_sweet_prox"]),
            float(mf["src_mid_prox"]),
            er_ratio,
            rem_frac * r2_clip,
        ])
        erank_records.append({
            "cell_id": c["cell_id"],
            "direction": c["direction"],
            "map_class": c["map_class"],
            "erank_xw_neutral": round(er_val, 3),
            "erank_ratio": round(er_ratio, 4),
            "rem_frac": round(rem_frac, 4),
        })
    X_er = np.asarray(X_erank, dtype=np.float64)

    def _fit_ridge(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, lam: float = 1.0) -> np.ndarray:
        mu = Xtr.mean(0)
        sd = np.where(Xtr.std(0) > 1e-8, Xtr.std(0), 1.0)
        Ztr = (Xtr - mu) / sd
        Zte = (Xte - mu) / sd
        ym = float(np.mean(ytr))
        w = np.linalg.solve(Ztr.T @ Ztr + lam * np.eye(Ztr.shape[1]), Ztr.T @ (ytr - ym))
        return ym + Zte @ w

    pred_lin = np.zeros_like(y_all)
    pred_er = np.zeros_like(y_all)
    fold_out = {}
    for d_hold in dirs:
        te = np.asarray([c["direction"] == d_hold for c in cells], dtype=bool)
        tr = ~te
        pred_lin[te] = _fit_ridge(X_lin[tr], y_all[tr], X_lin[te], lam=1.0)
        pred_er[te] = _fit_ridge(X_er[tr], y_all[tr], X_er[te], lam=1.0)
        fold_out[d_hold] = {
            "mae_atlas_lin": round(float(np.mean(np.abs(y_all[te] - pred_lin[te]))), 5),
            "mae_c56_mech": r33["mechanistic_atlas_lopo"]["by_fold"][d_hold]["mae_mech"],
            "mae_erank_mech": round(float(np.mean(np.abs(y_all[te] - pred_er[te]))), 5),
        }
    ev_er = atlas_core.prediction_metrics(y_all, pred_er)
    ev_lin = atlas_core.prediction_metrics(y_all, pred_lin)
    return {
        "exploratory_post_c56_diagnostic": True,
        "note": "Post-C56 diagnostic explaining C56's S->P4 rank-collapse residual via neutral-corpus Shannon erank(XW); not a prospective confirmatory test.",
        "mae_atlas_lin": round(float(ev_lin["mae"]), 6),
        "mae_c56_mech": r33["mechanistic_atlas_lopo"]["overall_6fold_lopo"]["mae_mech"],
        "mae_erank_mech": round(float(ev_er["mae"]), 6),
        "spearman_rho_c56_mech": r33["mechanistic_atlas_lopo"]["overall_6fold_lopo"]["spearman_rho_mech"],
        "spearman_rho_erank_mech": round(float(ev_er["spearman_rho"]), 6),
        "positive_folds_erank_vs_lin": int(sum(1 for f in fold_out.values() if f["mae_erank_mech"] < f["mae_atlas_lin"])),
        "by_fold": fold_out,
        "sample_erank_cells": [r for r in erank_records if "P4" in r["cell_id"] or "P2" in r["cell_id"]],
    }


def render_chart_35(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: _load_font(s, bold=True)  # noqa: E731
    fm = _load_font(12, bold=False)
    fms = _load_font(11, bold=False)

    d.text((28, 14), "CAUSAL-RELAY-35 (C58) -- 3-FAMILY ZERO-TEXT 2-HOP VIA 70M GPT-NEOX: SmolLM2 L18 -> 2L Pythia [L2..3] -> Qwen2.5 L14", fill=(238, 244, 255), font=fb(15))
    d.text((28, 42), "Tests 70M GPT-NeoX intermediate bottleneck (0.52x capacity ratio vs C55 7.1x & C41 0.27x, seeds 38101..38105) | PyTorch parity: NO | Ext repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (32 v2 / 12 OOT pairs, nats)", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 v2 dsym 2hop_P2_4 > 0.50", "H1_v2_2hop_dsym", 0.50, rep["hypotheses"]["H1"]["supported"]),
        ("H2 OOT dsym 2hop_P2_4 > 0.25", "H2_oot_2hop_dsym", 0.25, rep["hypotheses"]["H2"]["supported"]),
        ("H3 v2 logP 2hop(r-o) > 0.50", "H3_v2_2hop_ridge_minus_orth_logp", 0.50, rep["hypotheses"]["H3"]["supported"]),
        ("H4 v2 logP 2hop - lin512 > 0.15", "H4_v2_2hop_minus_lin512_logp", 0.15, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.5, 0.0, 1.2]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.35, max(all_v) + 0.75
    px0, px1 = 294, 728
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
    d.text((42, 424), "Yellow = pre-reg thr. Zero English tokens at Hop-1 Pythia-70M [L2..L3].", fill=(143, 165, 212), font=fms)

    # Panel 2: v2 & OOT d_sym + Binary Acc
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. 3-Family 2-Hop vs 0L-Linear, Hop1-Orth & Direct 1-Hop", fill=(96, 165, 250), font=fb(14))
    arm_cols = [
        ("S18_2hop_P2_4_Q14", "2h_P24", (52, 211, 153)),
        ("S18_2hop_lin512_Q14", "0L_lin", (96, 165, 250)),
        ("S18_2hop_orth_P2_4_Q14", "Hop1_o", (251, 191, 36)),
        ("S18_1hop_orth_Q14", "1h_dir", (167, 139, 250)),
        ("S18_2hop_shuf_Q14", "2h_shf", (248, 113, 113)),
    ]
    v2s = rep["v2_summary_5seed"]
    oots = rep["oot_summary_5seed"]
    ds_all = [v2s[a]["delta_sym_mean"]["mean"] for a, _, _ in arm_cols] + [oots[a]["delta_sym_mean"]["mean"] for a, _, _ in arm_cols] + [0.0]
    dmin, dmax = min(ds_all) - 0.25, max(ds_all) + 0.45
    by0, by1 = 152, 390
    my = lambda v: by1 - (v - dmin) / (dmax - dmin) * (by1 - by0)  # noqa: E731
    d.rectangle([806, by0, 1144, by1], outline=(48, 66, 108), width=1)
    d.line([806, my(0), 1144, my(0)], fill=(120, 140, 175), width=1)
    d.text((806, 118), "delta_sym: solid=v2, dim=OOT", fill=(200, 215, 240), font=fms)
    for i, (ak, sl, col) in enumerate(arm_cols):
        cx = 816 + i * 65
        vv, ov = v2s[ak]["delta_sym_mean"]["mean"], oots[ak]["delta_sym_mean"]["mean"]
        dim = tuple(max(40, int(c * 0.65)) for c in col)
        d.rectangle([cx, min(my(0), my(vv)), cx + 22, max(my(0), my(vv))], fill=col)
        d.rectangle([cx + 24, min(my(0), my(ov)), cx + 46, max(my(0), my(ov))], fill=dim)
        d.text((cx, by1 + 6), sl, fill=(224, 232, 248), font=fms)
        d.text((cx - 2, max(by0 + 2, min(my(0), my(vv)) - 14)), f"{vv:+.2f}", fill=col, font=fms)

    rx0, rx1 = 1178, 1518
    mp = lambda p: by1 - p / 100.0 * (by1 - by0)  # noqa: E731
    d.text((rx0, 118), "Binary Acc (%): solid=v2, dim=OOT", fill=(200, 215, 240), font=fms)
    d.rectangle([rx0, by0, rx1, by1], outline=(48, 66, 108), width=1)
    d.line([rx0, mp(50), rx1, mp(50)], fill=(120, 145, 190), width=1)
    for i, (ak, sl, col) in enumerate(arm_cols):
        cx = rx0 + 10 + i * 65
        vb, ob = v2s[ak]["binary_pair_acc_pct"]["mean"], oots[ak]["binary_pair_acc_pct"]["mean"]
        dim = tuple(max(40, int(c * 0.65)) for c in col)
        d.rectangle([cx, mp(vb), cx + 22, by1], fill=col)
        d.rectangle([cx + 24, mp(ob), cx + 46, by1], fill=dim)
        d.text((cx, by1 + 6), sl, fill=(224, 232, 248), font=fms)
        d.text((cx, max(by0 + 2, mp(vb) - 14)), f"{vb:.0f}%", fill=col, font=fms)

    # Panel 3: Per-family delta_sym (v2 + OOT)
    d.rounded_rectangle([24, 476, 756, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Per-Family delta_sym (7 Families) & Middle-Hop Capacity Law", fill=(167, 139, 250), font=fb(14))
    bar_arms = arm_cols[:4]
    for si, (_, sl, scol) in enumerate(bar_arms):
        lx = 46 + si * 172
        d.rectangle([lx, 522, lx + 14, 536], fill=scol)
        d.text((lx + 20, 522), sl, fill=(224, 232, 248), font=fm)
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
    for ak, _, _ in bar_arms:
        vp = aggs[f"EXP_v2_{ak}_dsym"]["per_family_means"]
        op = aggs[f"EXP_oot_{ak}_dsym"]["per_family_means"]
        vals_mat.append([vp[fn] if sp == "v2" else op[fn] for _, sp, fn in f_specs])
    all_fv = [v for row in vals_mat for v in row] + [-0.8, 2.5]
    vmin, vmax = min(all_fv) - 0.45, max(all_fv) + 0.65
    by0p, by1p = 556, 822
    myf = lambda v: by1p - (v - vmin) / (vmax - vmin) * (by1p - by0p)  # noqa: E731
    d.rectangle([62, by0p, 738, by1p], outline=(48, 66, 108), width=1)
    d.line([62, myf(0), 738, myf(0)], fill=(120, 145, 190), width=1)
    gw = (738 - 62) / len(f_specs)
    bw = 17
    for fi, (fl, _, _) in enumerate(f_specs):
        cx = 62 + fi * gw + gw * 0.5
        d.text((cx - 24, by1p + 8), fl, fill=(224, 232, 248), font=fms)
        for si, (_, _, scol) in enumerate(bar_arms):
            val = vals_mat[si][fi]
            x0 = cx + (si - 2.0) * (bw + 2) + 1
            y0, y1 = min(myf(0), myf(val)), max(myf(0), myf(val))
            d.rectangle([x0, y0, x0 + bw, y1], fill=scol)
            if si == 0:
                ty = int(max(by0p + 2, min(by1p - 14, y0 - 14 if val >= 0 else y1 + 3)))
                lbl_v = f"{val:+.1f}"
                d.rectangle([int(x0 - 5), ty - 1, int(x0 - 5) + len(lbl_v) * 6 + 2, ty + 12], fill=(12, 19, 36))
                d.text((int(x0 - 5), ty), lbl_v, fill=scol, font=fms)
    h4m = aggs["H4_v2_2hop_minus_lin512_logp"]["seed_t_ci95"]["mean"]
    d.text((46, 858), f"Capacity Law (2hop - 0L lin logP): C41 (0.27x)=-0.633 | C58 (0.52x)={h4m:+.3f} | C55 (7.1x)=+0.234", fill=(251, 191, 36), font=fms)

    # Panel 4: Summary table & Exploratory Spectral erank LOPO diagnostic
    d.rounded_rectangle([780, 476, 1536, 896], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Summary (5-Seed Mean) & Neutral Spectral erank(XW) Diagnostic", fill=(251, 191, 36), font=fb(14))
    d.text((798, 520), "Arm                      v2 T1/T5   Bin   logP  d_sym  OOT T1/T5  Bin  d_sym", fill=(154, 174, 216), font=fms)
    d.line([798, 538, 1518, 538], fill=(48, 66, 108), width=1)
    tbl_rows = arm_cols + [("nosnd_Q14", "nosnd", (120, 134, 160))]
    for ri, (ak, _, col) in enumerate(tbl_rows):
        y = 548 + ri * 26
        vm, om = v2s[ak], oots[ak]
        ln = (
            f"{ak:<24s} {vm['top1_pct']['mean']:4.1f}/{vm['top5_pct']['mean']:4.1f} "
            f"{vm['binary_pair_acc_pct']['mean']:5.1f} {vm['mean_target_logp']['mean']:+6.2f} "
            f"{vm['delta_sym_mean']['mean']:+6.2f}  {om['top1_pct']['mean']:4.1f}/{om['top5_pct']['mean']:4.1f} "
            f"{om['binary_pair_acc_pct']['mean']:4.1f} {om['delta_sym_mean']['mean']:+6.2f}"
        )
        d.text((798, y), ln, fill=col, font=fms)
    d.line([798, 714, 1518, 714], fill=(48, 66, 108), width=1)
    ret = rep["exploratory"]["two_hop_retention_vs_1hop_pct"]
    erd = rep["exploratory"]["neutral_erank_lopo_diagnostic"]
    sample_er = {r["cell_id"]: r["erank_xw_neutral"] for r in erd["sample_erank_cells"]}
    d.text((798, 726), f"2-Hop / Direct 1-Hop retention: v2={ret['v2_dsym_pct']:.1f}% | OOT={ret['oot_dsym_pct']:.1f}%", fill=(52, 211, 153), font=fms)
    d.text((798, 750), f"Neutral erank(XW) into Pythia: S18_orth_P4={sample_er.get('S18_orth_P4', 0):.1f} vs S18_ridge_P4={sample_er.get('S18_ridge_P4', 0):.1f} (rank collapse!)", fill=(251, 191, 36), font=fms)
    d.text((798, 774), f"Exploratory 30-cell 6-fold LOPO w/ erank: MAE {erd['mae_c56_mech']:.3f}->{erd['mae_erank_mech']:.3f} (lin {erd['mae_atlas_lin']:.3f}), rho={erd['spearman_rho_erank_mech']:+.3f}", fill=(195, 212, 240), font=fms)
    d.text((798, 800), "Chain: SmolLM2 L18 (576D) -> Pythia-70M [L2..L3, 0 text] (512D) -> Qwen2.5 L14 (896D).", fill=(195, 212, 240), font=fms)
    d.text((798, 830), "NOTE: Pythia-70M PyTorch ref parity NOT verified locally on Termux. Ext repro: 0.", fill=(248, 113, 113), font=fms)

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
    print(f"[CR35] Starting CAUSAL-RELAY-35 SmolLM2->Pythia[L2..L3]->Qwen2.5 3-Family 2-Hop (sig={sig}, check_grads={args.check_grads})", flush=True)

    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    c24 = np.load(CR24_NPZ)
    c27 = np.load(CR27_NPZ)
    c35 = np.load(CR35_NPZ)
    c35_meta = json.loads(CR35_META.read_text(encoding="utf-8"))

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

    mu_p4, c_p4 = c27["mu_P_L4"].astype(np.float32), float(c27["c_P_L4"][0])
    mu_p2, c_p2 = c35["mu_P_L2"].astype(np.float32), float(c35["c_P_L2"][0])
    mu_s18, c_s18 = c35["mu_S_L18"].astype(np.float32), float(c35["c_S_L18"][0])

    feats: Dict[str, Dict[str, List[np.ndarray]]] = {"tr": {}, "ho": {}, "oot": {}}
    for sk in ("tr", "ho", "oot"):
        feats[sk]["p4_ridge"] = _prep_norm(c35[f"{sk}_p4_ridge"], mu_p4, c_p4)
        feats[sk]["p4_orth"] = _prep_norm(c35[f"{sk}_p4_orth"], mu_p4, c_p4)
        feats[sk]["p2_lin"] = _prep_norm(c35[f"{sk}_p2_lin"], mu_p2, c_p2)
        feats[sk]["s18_direct"] = _prep_norm(c35[f"{sk}_s18_direct"], mu_s18, c_s18)
        feats[sk]["p4_ridge_shuf"] = [x[::-1].copy() for x in feats[sk]["p4_ridge"]]

    tr_rx = _unpack_bounds(c24, "tr", (DST_LAYER,))
    ho_rx = _unpack_bounds(c24, "ho", (DST_LAYER,))
    oo_rx = _unpack_bounds(c24, "oot", (DST_LAYER,))
    dst_norm = float(np.median([np.linalg.norm(b[DST_LAYER][t]) for b in tr_rx for t in range(1, b[DST_LAYER].shape[0])]))

    src_banks = {"cr24": c24, "cr27": c27, "cr35": c35}
    w_maps: Dict[str, np.ndarray] = {}
    w_scale_meta: Dict[str, Dict[str, float]] = {}
    for arm_nm, fk, bnk, wk in TRAIN_SPECS:
        w_raw = src_banks[bnk][wk].astype(np.float32)
        X_tr = np.concatenate(feats["tr"][fk], axis=0)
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
    for arm_nm, fk, _, _ in TRAIN_SPECS:
        net_chk = PrefixLoRAStitcher(w_maps[arm_nm], dst_norm, seed=42)
        net_chk.B[:] = np.random.default_rng(7).standard_normal(net_chk.B.shape).astype(np.float32) * np.float32(0.02)
        net_chk.g[0] = np.float32(0.15)
        net_chk.log_s[0] = np.float32(-0.10)
        gc_p = verify_qwen_grads_calibrated(q_eng, DST_LAYER, arm_nm, net_chk, feats["tr"][fk][1], tr_rx[1][DST_LAYER], tr_tasks[1]["target_id"], p0_tr[1])
        grad_checks.update(gc_p)
        print(f"  [grad OK] {arm_nm} ({net_chk.n_params()}p): {gc_p}", flush=True)

    if args.check_grads:
        print(f"[CR35] --check-grads PASSED ({len(grad_checks)}/{len(grad_checks)} checks < 0.01).", flush=True)
        return 0

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    res_v2: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_KEYS}
    res_oot: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_KEYS}

    net_z = PrefixLoRAStitcher(w_maps["S18_2hop_P2_4_Q14"], dst_norm, seed=0)
    ev_ns_v2 = eval_at_layer(q_eng, DST_LAYER, [np.zeros((4, 896), dtype=np.float32) for _ in ho_tasks], ho_tasks, pm_v2, ho_rx, net=net_z)
    ev_ns_oo = eval_at_layer(q_eng, DST_LAYER, [np.zeros((4, 896), dtype=np.float32) for _ in oo_tasks], oo_tasks, pm_oot, oo_rx, net=net_z)
    ev_ns_v2["delta_w_fro"] = 0.0
    ev_ns_oo["delta_w_fro"] = 0.0
    for _ in SEEDS:
        res_v2["nosnd_Q14"].append(ev_ns_v2)
        res_oot["nosnd_Q14"].append(ev_ns_oo)

    n_tr = len(tr_tasks)
    tr_tids = [t["target_id"] for t in tr_tasks]
    for a_idx, (arm_nm, fk, _, _) in enumerate(TRAIN_SPECS):
        t_arm = time.perf_counter()
        print(f"  [ARM {arm_nm}] ({fk}) -> Qwen2.5-0.5B L14 (10L left)", flush=True)
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{arm_nm}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") in accept_sigs:
                    res_v2[arm_nm].append(ck["v2"])
                    res_oot[arm_nm].append(ck["oot"])
                    if arm_nm == "S18_2hop_P2_4_Q14" and "v2_shuf" in ck:
                        res_v2["S18_2hop_shuf_Q14"].append(ck["v2_shuf"])
                        res_oot["S18_2hop_shuf_Q14"].append(ck["oot_shuf"])
                    print(f"    s={sd}: [CACHED] v2 d={np.mean(ck['v2']['delta_sym']):+.3f} OOT d={np.mean(ck['oot']['delta_sym']):+.3f}", flush=True)
                    continue

            net = PrefixLoRAStitcher(w_maps[arm_nm], dst_norm, seed=derive_stream_seed(sd, 24100 + a_idx * 10))
            rng_tr = derive_stream_rng(sd, 24200 + a_idx * 10)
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
                        p_s, c_s_l = net.forward_slots(feats["tr"][fk][int(idx)])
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

            p_ho = [net.forward_slots(x)[0] for x in feats["ho"][fk]]
            p_oo = [net.forward_slots(x)[0] for x in feats["oot"][fk]]
            ev_v2 = eval_at_layer(q_eng, DST_LAYER, p_ho, ho_tasks, pm_v2, ho_rx, net=net)
            ev_oo = eval_at_layer(q_eng, DST_LAYER, p_oo, oo_tasks, pm_oot, oo_rx, net=net)
            ev_v2["delta_w_fro"] = round(net.delta_w_fro(), 5)
            ev_oo["delta_w_fro"] = ev_v2["delta_w_fro"]

            payload_ck: Dict[str, Any] = {"run_signature": sig, "arm": arm_nm, "seed": sd, "v2": ev_v2, "oot": ev_oo}
            if arm_nm == "S18_2hop_P2_4_Q14":
                p_ho_s = [net.forward_slots(x)[0] for x in feats["ho"]["p4_ridge_shuf"]]
                p_oo_s = [net.forward_slots(x)[0] for x in feats["oot"]["p4_ridge_shuf"]]
                ev_v2_s = eval_at_layer(q_eng, DST_LAYER, p_ho_s, ho_tasks, pm_v2, ho_rx, net=net)
                ev_oo_s = eval_at_layer(q_eng, DST_LAYER, p_oo_s, oo_tasks, pm_oot, oo_rx, net=net)
                ev_v2_s["delta_w_fro"] = ev_v2["delta_w_fro"]
                ev_oo_s["delta_w_fro"] = ev_v2["delta_w_fro"]
                payload_ck["v2_shuf"] = ev_v2_s
                payload_ck["oot_shuf"] = ev_oo_s
                res_v2["S18_2hop_shuf_Q14"].append(ev_v2_s)
                res_oot["S18_2hop_shuf_Q14"].append(ev_oo_s)

            tmp_ck = ck_path.with_suffix(".json.tmp")
            write_strict_json(tmp_ck, payload_ck)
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
        "H1_v2_2hop_dsym": [[v for v in r["delta_sym"]] for r in res_v2["S18_2hop_P2_4_Q14"]],
        "H3_v2_2hop_ridge_minus_orth_logp": [
            [a - b for a, b in zip(ra["gold_target_logp"], rb["gold_target_logp"])]
            for ra, rb in zip(res_v2["S18_2hop_P2_4_Q14"], res_v2["S18_2hop_orth_P2_4_Q14"])
        ],
        "H4_v2_2hop_minus_lin512_logp": [
            [a - b for a, b in zip(ra["gold_target_logp"], rb["gold_target_logp"])]
            for ra, rb in zip(res_v2["S18_2hop_P2_4_Q14"], res_v2["S18_2hop_lin512_Q14"])
        ],
        "EXP_v2_2hop_minus_nosnd_logp": [
            [a - b for a, b in zip(ra["gold_target_logp"], rb["gold_target_logp"])]
            for ra, rb in zip(res_v2["S18_2hop_P2_4_Q14"], res_v2["nosnd_Q14"])
        ],
        "EXP_v2_2hop_minus_shuf_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_v2["S18_2hop_P2_4_Q14"], res_v2["S18_2hop_shuf_Q14"])
        ],
        "EXP_v2_2hop_minus_lin512_dsym": [
            [a - b for a, b in zip(ra["delta_sym"], rb["delta_sym"])]
            for ra, rb in zip(res_v2["S18_2hop_P2_4_Q14"], res_v2["S18_2hop_lin512_Q14"])
        ],
    }
    for ak in ALL_KEYS:
        v2_effects[f"EXP_v2_{ak}_dsym"] = [[v for v in r["delta_sym"]] for r in res_v2[ak]]
    for i, (k, v) in enumerate(v2_effects.items()):
        aggs[k] = pair_effect_stat(v, v2_pids, v2_fams, tuple(FAMILIES), i + 1)

    aggs["H2_oot_2hop_dsym"] = pair_effect_stat([[v for v in r["delta_sym"]] for r in res_oot["S18_2hop_P2_4_Q14"]], oot_pids, oot_fams, tuple(OOT_FAMILIES), 200)
    for i, ak in enumerate(ALL_KEYS):
        aggs[f"EXP_oot_{ak}_dsym"] = pair_effect_stat([[v for v in r["delta_sym"]] for r in res_oot[ak]], oot_pids, oot_fams, tuple(OOT_FAMILIES), 210 + i)

    raw_ps = [
        aggs["H1_v2_2hop_dsym"]["raw_sign_flip_p"],
        aggs["H2_oot_2hop_dsym"]["raw_sign_flip_p"],
        aggs["H3_v2_2hop_ridge_minus_orth_logp"]["raw_sign_flip_p"],
        aggs["H4_v2_2hop_minus_lin512_logp"]["raw_sign_flip_p"],
    ]
    holm_ps = holm_adjust(raw_ps)
    hyps: Dict[str, Any] = {}
    for (hid, ek, thr, desc), hp in zip(
        [
            ("H1", "H1_v2_2hop_dsym", THRESHOLDS["H1"], "v2 d_sym(S18_2hop_P2_4_Q14) > +0.50 nats (3-family zero-text 2-hop via 70M GPT-NeoX)"),
            ("H2", "H2_oot_2hop_dsym", THRESHOLDS["H2"], "OOT d_sym(S18_2hop_P2_4_Q14) > +0.25 nats (OOT passive generalization via 2L Pythia-70M)"),
            ("H3", "H3_v2_2hop_ridge_minus_orth_logp", THRESHOLDS["H3"], "v2 logP(2hop_ridge_hop1 - 2hop_orth_hop1) > +0.50 nats (P2 on-manifold W_ridge >> W_orth across 2 hops)"),
            ("H4", "H4_v2_2hop_minus_lin512_logp", THRESHOLDS["H4"], "v2 logP(S18_2hop_P2_4_Q14 - S18_2hop_lin512_Q14) > +0.15 nats (70M 2L GPT-NeoX hop vs 0L rank-512 linear)"),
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

    erank_diag = _exploratory_erank_lopo_diagnostic(c35_meta["erank_by_pair_neutral_val"])
    ret_v2 = 100.0 * v2_sum["S18_2hop_P2_4_Q14"]["delta_sym_mean"]["mean"] / max(1e-8, v2_sum["S18_1hop_orth_Q14"]["delta_sym_mean"]["mean"])
    ret_oot = 100.0 * oot_sum["S18_2hop_P2_4_Q14"]["delta_sym_mean"]["mean"] / max(1e-8, oot_sum["S18_1hop_orth_Q14"]["delta_sym_mean"]["mean"])

    report: Dict[str, Any] = {
        "schema": "causal-relay-35-smol-pythia-qwen-2hop-report/v1",
        "study_id": "CAUSAL-RELAY-35",
        "claim_id": "C58",
        "direction": "SmolLM2-135M (Llama L18) -> Pythia-70M (GPT-NeoX [L2..L3, 0 text]) -> Qwen2.5-0.5B (Qwen2 L14)",
        "run_signature": sig,
        "resumed_from_signature": args.resume_sig or None,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "measured (internal)",
        "pytorch_reference_parity_verified": False,
        "parity_disclosure": "PyTorch/Transformers/Safetensors absent on Android Termux; pinned manifest at bench/dev/pythia70m_checkpoint_manifest.json and clean-room host verifier at repro/run_pythia70m_parity_cleanroom.sh.",
        "external_independent_reproductions": 0,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "arch": platform.machine(),
        },
        "design": {
            "hop0_sender": {"repo": "HuggingFaceTB/SmolLM2-135M", "layer": 18, "dim": 576},
            "hop1_relay": {"repo": "EleutherAI/pythia-70m", "revision": PYTHIA_REV, "layers": [2, 3], "tap_out": 4, "dim": 512, "sink_P2_norm": c35_meta["sink_P2_norm"]},
            "hop2_receiver": {"repo": "Qwen/Qwen2.5-0.5B", "dst_layer": DST_LAYER, "remaining_layers": 10, "dim": 896, "dst_norm": round(dst_norm, 4)},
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
            "neutral_maps": c35_meta["neutral_maps"],
            "hop_norms": c35_meta["hop_norms"],
            "w_train_scaling": w_scale_meta,
            "grad_checks": grad_checks,
        },
        "v2_summary_5seed": v2_sum,
        "oot_summary_5seed": oot_sum,
        "aggregates": aggs,
        "hypotheses": hyps,
        "exploratory": {
            "two_hop_retention_vs_1hop_pct": {
                "v2_dsym_pct": round(ret_v2, 2),
                "oot_dsym_pct": round(ret_oot, 2),
            },
            "middle_hop_capacity_law_3points": {
                "C41_0_27x_135M_over_494M_logp_diff": -0.6325,
                "C58_0_52x_70M_over_135M_logp_diff": aggs["H4_v2_2hop_minus_lin512_logp"]["seed_t_ci95"]["mean"],
                "C55_7_06x_494M_over_70M_logp_diff": 0.2338,
            },
            "neutral_erank_lopo_diagnostic": erank_diag,
        },
    }

    fig_path = ASSETS_DIR / "causal_relay_35_smol_pythia_qwen_2hop.png"
    fig_sha = render_chart_35(report, fig_path)
    report["figure_path"] = "assets/causal_relay_35_smol_pythia_qwen_2hop.png"
    report["figure_sha256"] = fig_sha

    rep_path = BENCH_DIR / "causal_relay_35_report.json"
    write_strict_json(rep_path, report)
    print(f"[CR35] Report written -> {rep_path} ({file_sha256(rep_path)[:16]}...)", flush=True)
    for hid in ("H1", "H2", "H3", "H4"):
        h = hyps[hid]
        print(f"  {hid}: mean={aggs[h['aggregate_key']]['seed_t_ci95']['mean']:+.4f} holm_p={h['holm_p']:.5f} supported={h['supported']} failed={h['failed_criteria']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
