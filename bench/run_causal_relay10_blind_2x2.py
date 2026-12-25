#!/usr/bin/env python3
"""CAUSAL-RELAY-10 (C33): Breaking the blind '.' ceiling -- S->Q 2x2 factorial {L24,L30} x {last '.', mean_pool}.

Directly closes the paradox uncovered by CAUSAL-RELAY-08 (C31) & CAUSAL-RELAY-09 (C32):
  - In C32 (Q->S blind '.'), LoRA-r8 + W_lex_v5 + L24 failed H1 (+0.0051 nats, p=0.9535) even though
    H3 beat static '.' (+1.617 nats) and neg_polarity hit +0.678 (100% linear probe), because
    update_overwrite (-0.249) and context_anchor (-0.676) canceled them out.
  - In C31 (S->Q oracle_text), SmolLM2-135M proved FAR stronger than Qwen2.5-0.5B on context_anchor
    (+2.769 vs -1.364) AND mid-late S_L24 beat S_L30 zero-shot (73.4% at D22, +1.756 at D24).

This pre-registered 2x2 factorial tests THREE surgical hypotheses with ZERO new downloads and
ZERO new Qwen forward passes (reuses cached `qwen_recv_bounds.npz` from C31 + `W_lex_v5_rev` 3,955w):
  1. Does reversing to the stronger sender (SmolLM2-135M -> Qwen2.5-0.5B) rescue TRUE BLIND '.'?
  2. At matched 1-vector (576-D) bandwidth, does unsupervised `mean_pool` over `sender_prompt` beat
     the single sentence-final '.' token (keeping role_binding & update_overwrite alive)?
  3. On true blind '.', does mid-late `S_L24` beat final `S_L30` (testing C31's S24>S30 peak)?

Pre-registered confirmatory hypotheses (evaluated strictly at FIXED endpoint `ep=8`, 5 fresh seeds
`13101..13105`, Holm-adjusted sign-flip `p < 0.05`, 10k stratified bootstrap, >=4/5 positive seeds):
  - H1 (S->Q blind '.' rescue, C25/C32 thr):   `Delta_sym(L24_rev_blind_last_L30) > 0.20 nats`
  - H2 (vs non-zero static L0 '.', C32 H3):    `logP(L24_rev_blind_last_L30) - logP(L24_rev_blind_L0_ctrl) > 0.20 nats`
  - H3 (mean_pool vs last '.' at L24):         `Delta_sym(L24_rev_blind_mean_L24) - Delta_sym(L24_rev_blind_last_L24) > 0.15 nats`
  - H4 (S_L24 peak vs S_L30 on blind '.'):     `Delta_sym(L24_rev_blind_last_L24) - Delta_sym(L24_rev_blind_last_L30) > 0.05 nats`

Exploratory diagnostics (explicitly labeled):
  - 2x5 Ridge linear delta-probe inside SmolLM2 blind states ({L6,L12,L18,L24,L30} x {last, mean})
  - 2x5 zero-shot blind check into Qwen L24 & anisotropy audit (`raw_cos`, `mu_tr_cos`)
  - `L24_rev_blind_mean_L30` (completes 2x2 factorial) & `L24_rev_blind_last_nosnd` causal control.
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
    QWEN_DIR,
    TMP_ROOT,
    eval_logits_stats,
    stratified_bootstrap_ci95_fams,
)
from run_causal_relay03 import unit_rows  # noqa: E402
from run_causal_relay04_stitching import EXPECTED_OOT_SHA  # noqa: E402
from run_causal_relay05_l24_lowrank import (  # noqa: E402
    BATCH_SIZE,
    FIXED_EPOCHS,
    KL_BETA,
    LORA_LR_END,
    LORA_LR_START,
    LORA_RANK,
    LORA_SCALE,
    LORA_WD,
    LoRAStitcher,
    cosine_lr,
)
from run_causal_relay08_reverse_w2s import (  # noqa: E402
    QWEN_EMB_F32_BIN,
    QWEN_RECV_NPZ,
    QwenReceiverEngine,
    _unpack_bounds,
    build_leak_free_w_lex_v5_rev,
    load_qwen_emb_f32_mmap,
)
from run_causal_relay09_blind_rescue import blind_linear_probe, pair_cos_mean  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402

CKPT_DIR = TMP_ROOT / "causal_relay_10_ckpt"
SEEDS = [13101, 13102, 13103, 13104, 13105]
PROBE_LAYERS = (6, 12, 18, 24, 30)
THRESHOLDS = {"H1": 0.20, "H2": 0.20, "H3": 0.15, "H4": 0.05}

# (arm_name, feat_key, zero_sender)
ARM_SPECS: List[Tuple[str, str, bool]] = [
    ("L24_rev_blind_last_L30", "last_L30", False),
    ("L24_rev_blind_last_nosnd", "last_L30", True),
    ("L24_rev_blind_L0_ctrl", "L0_raw", False),
    ("L24_rev_blind_last_L24", "last_L24", False),
    ("L24_rev_blind_mean_L24", "mean_L24", False),
    ("L24_rev_blind_mean_L30", "mean_L30", False),
]


def eval_qwen_l24_arm(
    q_eng: QwenReceiverEngine,
    net: LoRAStitcher,
    items: Sequence[dict],
    pm: Mapping[str, str],
    X_unit: np.ndarray,
    bnds: Sequence[Dict[int, np.ndarray]],
    zero_s: bool,
) -> Dict[str, Any]:
    id_to_it = {it["id"]: it for it in items}
    x_map = {it["id"]: (np.zeros_like(X_unit[i]) if zero_s else X_unit[i]) for i, it in enumerate(items)}
    hg_list, hd_list = [], []
    for i, it in enumerate(items):
        iid, pid = it["id"], pm[it["id"]]
        hg = bnds[i][24].copy()
        hd = bnds[i][24].copy()
        hg[-1], _ = net.forward(x_map[iid], hg[-1])
        hd[-1], _ = net.forward(x_map[pid], hd[-1])
        hg_list.append(hg)
        hd_list.append(hd)
    hn_g = q_eng.forward_last_batch_from_layer(hg_list, 24)
    hn_d = q_eng.forward_last_batch_from_layer(hd_list, 24)
    lg_g = q_eng.lm_head_batch_logits(hn_g)
    lg_d = q_eng.lm_head_batch_logits(hn_d)
    lp_g = {it["id"]: log_softmax_f64(lg_g[i]) for i, it in enumerate(items)}
    lp_d = {it["id"]: log_softmax_f64(lg_d[i]) for i, it in enumerate(items)}
    ds, glp = [], []
    pair_ok = sw = 0
    for it in items:
        iid, pid = it["id"], pm[it["id"]]
        yi, yp = it["target_id"], id_to_it[pid]["target_id"]
        ds.append(symmetric_swap_contrast(lp_g[iid][yi], lp_d[iid][yi], lp_g[pid][yp], lp_d[pid][yp]))
        glp.append(float(lp_g[iid][yi]))
        pair_ok += int(lp_g[iid][yi] > lp_g[iid][yp])
        sw += int(int(np.argmax(lp_g[iid])) != int(np.argmax(lp_d[iid])))
    st = eval_logits_stats([lp_g[it["id"]] for it in items], [it["target_id"] for it in items])
    return {
        **st,
        "binary_pair_acc_pct": round(pair_ok * 100.0 / len(items), 4),
        "answer_switch_rate_pct": round(sw * 100.0 / len(items), 4),
        "delta_sym": ds,
        "gold_target_logp": glp,
        "learned_alpha": round(float(1.0 / (1.0 + math.exp(-float(np.clip(net.g[0], -10.0, 10.0))))), 4),
    }


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "thresholds": THRESHOLDS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def render_chart_10(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-10 -- BLIND '.' & MEAN-POOL 2x2 FACTORIAL (30L SMOLLM2-135M -> 24L QWEN2.5-0.5B)", fill=(238, 244, 255), font=fb(18))
    d.text((28, 42), "No answer cue: blind 'sender_prompt' | 64 held-out pairs | 5 seeds 13101..13105 | Fixed ep=8 | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: Confirmatory H1-H4
    d.rounded_rectangle([24, 70, 756, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): 95% t-CI vs Threshold", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 d_sym(last_L30) > 0.20", "H1_L24_rev_blind_last_L30_dsym", 0.20, rep["hypotheses"]["H1"]["supported"]),
        ("H2 last_L30 - L0 '.' > 0.20", "H2_last_L30_minus_L0", 0.20, rep["hypotheses"]["H2"]["supported"]),
        ("H3 mean_L24 - last_L24 > 0.15", "H3_mean_minus_last_L24_dsym", 0.15, rep["hypotheses"]["H3"]["supported"]),
        ("H4 last_L24 - last_L30 > 0.05", "H4_last_L24_minus_L30_dsym", 0.05, rep["hypotheses"]["H4"]["supported"]),
    ]
    all_v = [-0.4, 0.0, 0.5]
    for _, k, thr, _ in rows:
        ci = aggs[k]["seed_t_ci95"]
        all_v += [ci["low"], ci["high"], thr]
    xmin, xmax = min(all_v) - 0.25, max(all_v) + 0.45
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
    d.text((42, 412), "Yellow tick = pre-registered threshold. Mirrors C32 (Q->S blind '.') in reverse S->Q.", fill=(154, 174, 216), font=fms)

    # Panel 2: 2x5 SmolLM2 Linear Delta-Probe Heatmap (last '.' vs mean_pool)
    d.rounded_rectangle([780, 70, 1536, 456], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 84), "2. SmolLM2 Blind Linear Probe Acc %: Last '.' vs Mean-Pool", fill=(96, 165, 250), font=fb(14))
    pr = rep["smollm2_blind_probes"]
    d.text((798, 118), f"{'Mode':<9} {'All%':>6} {'neg':>6} {'role':>6} {'upd':>6} {'anc':>6} {'ZS_b':>6} {'ZS_d':>7}", fill=(154, 174, 216), font=fms)
    d.line([798, 136, 1516, 136], fill=(45, 62, 102), width=1)
    zs = rep["zero_shot_blind_L24"]
    r_idx = 0
    for mode in ("last", "mean"):
        for sl in PROBE_LAYERS:
            pk = f"{mode}_L{sl}"
            p = pr[pk]
            pf = p["per_family_acc_pct"]
            y = 148 + r_idx * 26
            col = (52, 211, 153) if p["overall_pair_acc_pct"] >= 80 else ((251, 191, 36) if p["overall_pair_acc_pct"] >= 68 else (224, 232, 248))
            d.text(
                (798, y),
                f"{pk:<9} {p['overall_pair_acc_pct']:5.1f}% {pf['neg_polarity']:5.1f}% {pf['role_binding']:5.1f}% "
                f"{pf['update_overwrite']:5.1f}% {pf['context_anchor']:5.1f}% {zs[pk]['bin_pct']:5.1f}% {zs[pk]['delta_sym']:+7.3f}",
                fill=col, font=fms,
            )
            r_idx += 1
        if mode == "last":
            d.line([798, 148 + r_idx * 26 - 2, 1516, 148 + r_idx * 26 - 2], fill=(45, 62, 102), width=1)
    d.text((798, 418), "Compare C32 Qwen blind L24 probe: 68.8% all (neg 100%, role 50%, upd 50%, anc 75%).", fill=(154, 174, 216), font=fms)

    # Panel 3: Trained 2x2 arms table
    d.rounded_rectangle([24, 476, 756, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 490), "3. Trained S->Q Blind Arms (5-Seed Mean, Fixed ep=8)", fill=(251, 191, 36), font=fb(14))
    arms = rep["arm_summary_5seed"]
    arm_order = [
        ("L24_rev_blind_last_L30", "last '.' L30"),
        ("L24_rev_blind_last_L24", "last '.' L24"),
        ("L24_rev_blind_mean_L24", "mean_pool L24"),
        ("L24_rev_blind_mean_L30", "mean_pool L30"),
        ("L24_rev_blind_L0_ctrl", "static L0 '.'"),
        ("L24_rev_blind_last_nosnd", "nosnd ctrl"),
    ]
    d.text((42, 524), f"{'Arm':<16} {'T1%':>5} {'T5%':>5} {'Bin%':>6} {'logP':>7} {'d_sym':>7} {'sw%':>6}", fill=(154, 174, 216), font=fms)
    d.line([42, 542, 738, 542], fill=(45, 62, 102), width=1)
    for i, (ak, albl) in enumerate(arm_order):
        a = arms[ak]
        y = 558 + i * 42
        col = (52, 211, 153) if a["delta_sym_mean"]["mean"] >= 0.20 else ((248, 113, 113) if ("nosnd" in ak or "L0" in ak) else (224, 232, 248))
        d.text(
            (42, y),
            f"{albl:<16} {a['top1_pct']['mean']:5.1f} {a['top5_pct']['mean']:5.1f} {a['binary_pair_acc_pct']['mean']:6.1f} "
            f"{a['mean_target_logp']['mean']:7.2f} {a['delta_sym_mean']['mean']:+7.3f} {a['answer_switch_rate_pct']['mean']:6.1f}",
            fill=col, font=fms,
        )
    d.text((42, 822), "Ref C32 Q->S blind L24: 2.5/12.2% | 51.2% bin | -5.89 | +0.005 (H1 FAIL)", fill=(154, 174, 216), font=fms)
    d.text((42, 846), "Ref C31 S->Q oracle L24: 7.8/21.2% | 67.5% bin | -5.22 | +0.985 (H1 PASS)", fill=(154, 174, 216), font=fms)

    # Panel 4: Per-family delta_sym (2x2)
    d.rounded_rectangle([780, 476, 1536, 892], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((798, 490), "4. Per-Family S->Q Blind delta_sym (nats): 2x2 Factorial", fill=(192, 132, 252), font=fb(14))
    pf_series = [
        ("last L30", rep["aggregates"]["H1_L24_rev_blind_last_L30_dsym"]["per_family_means"], (52, 211, 153)),
        ("last L24", rep["aggregates"]["EXP_last_L24_dsym"]["per_family_means"], (96, 165, 250)),
        ("mean L24", rep["aggregates"]["EXP_mean_L24_dsym"]["per_family_means"], (251, 191, 36)),
        ("mean L30", rep["aggregates"]["EXP_mean_L30_dsym"]["per_family_means"], (192, 132, 252)),
    ]
    all_fv = [0.0, 0.5, -0.3]
    for _, pfm, _ in pf_series:
        all_fv += list(pfm.values())
    ymin, ymax = min(all_fv) - 0.15, max(all_fv) + 0.25
    px0, px1, py0, py1 = 852, 1506, 558, 816
    myp = lambda v: py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)  # noqa: E731
    d.rectangle([px0, py0, px1, py1], outline=(55, 76, 120), width=1)
    d.line([px0, myp(0.0), px1, myp(0.0)], fill=(120, 140, 180), width=1)
    d.text((px0 - 40, myp(0.0) - 6), "0.0", fill=(154, 174, 216), font=fms)
    for si, (slbl, _, scol) in enumerate(pf_series):
        lx = 852 + si * 150
        d.rectangle([lx, 526, lx + 14, 540], fill=scol)
        d.text((lx + 20, 526), slbl, fill=(224, 232, 248), font=fms)
    f_keys = ("neg_polarity", "role_binding", "update_overwrite", "context_anchor")
    f_short = ("neg_pol", "role_bind", "upd_over", "ctx_anc")
    gw = (px1 - px0) / 4.0
    bw = 26
    for fi, (fk, fs) in enumerate(zip(f_keys, f_short)):
        cx = px0 + fi * gw + gw / 2.0
        d.text((cx - 28, py1 + 10), fs, fill=(190, 206, 238), font=fms)
        for si, (_, pfm, scol) in enumerate(pf_series):
            val = pfm[fk]
            bx = cx - 2 * bw - 4 + si * (bw + 3)
            y0, y1 = min(myp(0.0), myp(val)), max(myp(0.0), myp(val))
            d.rectangle([bx, y0, bx + bw, max(y0 + 2, y1)], fill=scol)
            if abs(val) < 0.14 and si in (1, 2):
                ty = (y0 - (26 if si == 2 else 14)) if val >= 0 else (y1 + (15 if si == 2 else 3))
            else:
                ty = y0 - 14 if val >= 0 else y1 + 3
            d.text((bx - 4, ty), f"{val:+.2f}", fill=scol, font=fms)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return file_sha256(out_png)


def cmd_run(cleanup_mmap: bool = False) -> int:
    t_start = time.perf_counter()
    sig = compute_run_signature()
    print(f"[CAUSAL-RELAY-10] run_signature={sig} | seeds={SEEDS} | fixed_ep={FIXED_EPOCHS}", flush=True)

    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    for tasks in (v2["train_tasks"], v2["heldout_tasks"]):
        for t in tasks:
            t["target_id"] = int(q_tok.encode(" " + t["target"])[0])
            t["alt_target_id"] = int(q_tok.encode(" " + t["alt_target"])[0])

    pm_ho = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    id_to_ho = {t["id"]: t for t in v2["heldout_tasks"]}
    id_to_idx_ho = {t["id"]: i for i, t in enumerate(v2["heldout_tasks"])}

    # 1. Extract SmolLM2-135M blind `sender_prompt` last '.' & mean_pool states (~8s!)
    print("  [1/4] Extracting SmolLM2-135M blind sender_prompt (last '.' & mean_pool)...", flush=True)
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    feats_tr: Dict[str, np.ndarray] = {}
    feats_ho: Dict[str, np.ndarray] = {}
    for tag, tasks, dst_d in (("tr", v2["train_tasks"], feats_tr), ("ho", v2["heldout_tasks"], feats_ho)):
        by_k: Dict[str, List[np.ndarray]] = {"L0_raw": []}
        for sl in PROBE_LAYERS:
            by_k[f"last_L{sl}"] = []
            by_k[f"mean_L{sl}"] = []
        for t in tasks:
            ids = s_tok.encode(t["sender_prompt"])
            _, _, bnds = forward_hooked(s_eng, s_eng.embed_tokens[ids].astype(np.float32), capture_boundaries=True)
            by_k["L0_raw"].append(bnds[0][-1])
            for sl in PROBE_LAYERS:
                by_k[f"last_L{sl}"].append(bnds[sl][-1])
                by_k[f"mean_L{sl}"].append(bnds[sl].mean(axis=0))
        for k, v in by_k.items():
            dst_d[k] = np.stack(v, axis=0).astype(np.float32)
    del s_eng

    # Verify L0 '.' is identical across pairs (non-zero static control!)
    l0_diffs = [float(np.max(np.abs(feats_ho["L0_raw"][id_to_idx_ho[a]] - feats_ho["L0_raw"][id_to_idx_ho[b]]))) for a, b in v2["heldout_pairs"]]
    print(f"    L0 '.' max pair diff={max(l0_diffs):.6f}", flush=True)

    # 2. Load Qwen2.5-0.5B receiver bounds & build F32 memmap
    print("  [2/4] Loading cached Qwen L24 receiver bounds & F32 emb memmap...", flush=True)
    rb = np.load(QWEN_RECV_NPZ)
    tr_bnds = _unpack_bounds(rb, "tr", (24,))
    ho_bnds = _unpack_bounds(rb, "ho", (24,))
    dst_norm_24 = float(np.median([np.linalg.norm(b[24][-1]) for b in tr_bnds]))
    emb_f32 = load_qwen_emb_f32_mmap(create_if_missing=True)
    q_eng = QwenReceiverEngine(tail_start=24, emb_f32=emb_f32)
    W_lex_rev, n_clean, newly_rem = build_leak_free_w_lex_v5_rev(v2, oot)

    # 3. Exploratory probes, anisotropy & zero-shot check across {last, mean} x {L6..L30}
    print("  [3/4] Running 2x5 linear delta-probes, anisotropy & zero-shot checks...", flush=True)
    probes: Dict[str, Any] = {}
    geo: Dict[str, Any] = {}
    zs_res: Dict[str, Any] = {}
    X_tr_map: Dict[str, np.ndarray] = {"L0_raw": unit_rows(feats_tr["L0_raw"])}
    X_ho_map: Dict[str, np.ndarray] = {"L0_raw": unit_rows(feats_ho["L0_raw"])}

    for mode in ("last", "mean"):
        for sl in PROBE_LAYERS:
            pk = f"{mode}_L{sl}"
            tr_v, ho_v = feats_tr[pk], feats_ho[pk]
            mu_tr = tr_v.mean(0, keepdims=True)
            geo[pk] = {
                "raw_pair_cos": round(pair_cos_mean(ho_v, v2["heldout_tasks"], pm_ho), 5),
                "mu_tr_pair_cos": round(pair_cos_mean(ho_v - mu_tr, v2["heldout_tasks"], pm_ho), 5),
            }
            probes[pk] = blind_linear_probe(tr_v, ho_v, v2["train_tasks"], v2["heldout_tasks"], v2["train_pairs"], v2["heldout_pairs"])
            xh = unit_rows(ho_v - mu_tr)
            if pk in ("last_L24", "last_L30", "mean_L24", "mean_L30"):
                X_tr_map[pk] = unit_rows(tr_v - mu_tr)
                X_ho_map[pk] = xh
            # Zero-shot L24 check
            zs_net = LoRAStitcher(W_lex_rev, norm_dst=dst_norm_24, seed=0, cal_only=True, init_gate=0.0)
            ev_zs = eval_qwen_l24_arm(q_eng, zs_net, v2["heldout_tasks"], pm_ho, xh, ho_bnds, zero_s=False)
            zs_res[pk] = {
                "top1_pct": ev_zs["top1_pct"],
                "top5_pct": ev_zs["top5_pct"],
                "bin_pct": ev_zs["binary_pair_acc_pct"],
                "logp": ev_zs["mean_target_logp"],
                "delta_sym": round(float(np.mean(ev_zs["delta_sym"])), 4),
            }
            print(f"    {pk:<9}: probe={probes[pk]['overall_pair_acc_pct']:5.1f}% {probes[pk]['per_family_acc_pct']} | ZS bin={zs_res[pk]['bin_pct']:5.1f}% d={zs_res[pk]['delta_sym']:+.3f}", flush=True)

    # Precompute KL soft priors once
    tids_tr = [t["target_id"] for t in v2["train_tasks"]]
    hn0 = q_eng.forward_last_batch_from_layer([b[24] for b in tr_bnds], 24)
    lg0 = q_eng.lm_head_batch_logits(hn0)
    p0_all = np.stack([np.exp(log_softmax_f64(lg0[i])).astype(np.float32) for i in range(len(tids_tr))], axis=0)

    # 4. Train & evaluate 6 arms x 5 fresh seeds
    print("  [4/4] Training 6 arms x 5 seeds (13101..13105, fixed ep=8)...", flush=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    seed_results: Dict[str, List[Dict[str, Any]]] = {a[0]: [] for a in ARM_SPECS}
    for a_idx, (arm_name, fkey, zero_s) in enumerate(ARM_SPECS):
        t_arm = time.perf_counter()
        print(f"  [Arm {arm_name}] feat={fkey} zero_s={zero_s}", flush=True)
        Xtr, Xho = X_tr_map[fkey], X_ho_map[fkey]
        for sd in SEEDS:
            ck_path = CKPT_DIR / f"{arm_name}_s{sd}.json"
            if ck_path.exists():
                ck = json.loads(ck_path.read_text(encoding="utf-8"))
                if ck.get("run_signature") == sig:
                    seed_results[arm_name].append(ck["eval"])
                    print(f"    [ckpt] s={sd} logP={ck['eval']['mean_target_logp']:+.3f} d={float(np.mean(ck['eval']['delta_sym'])):+.3f}", flush=True)
                    continue
            init_seed = derive_stream_seed(sd, 1000 + a_idx)
            net = LoRAStitcher(W_lex_rev, norm_dst=dst_norm_24, seed=init_seed, rank=LORA_RANK, scale=LORA_SCALE)
            rng = derive_stream_rng(sd, 1020 + a_idx)
            n_tr = len(v2["train_tasks"])
            for ep in range(FIXED_EPOCHS):
                lr = cosine_lr(ep, FIXED_EPOCHS, LORA_LR_START, LORA_LR_END)
                order = rng.permutation(n_tr)
                for b0 in range(0, n_tr, BATCH_SIZE):
                    bidx = order[b0 : b0 + BATCH_SIZE]
                    h_batch, caches = [], []
                    for idx in bidx.tolist():
                        hc = tr_bnds[idx][24].copy()
                        xv = np.zeros_like(Xtr[idx]) if zero_s else Xtr[idx]
                        hc[-1], c = net.forward(xv, hc[-1])
                        h_batch.append(hc)
                        caches.append(c)
                    _, _, dh_list = q_eng.partial_fwd_bwd_batch_kl(
                        h_batch, 24, [tids_tr[i] for i in bidx.tolist()],
                        soft_priors=p0_all[bidx], kl_beta=KL_BETA,
                    )
                    acc_g = {k: np.zeros_like(getattr(net, k)) for k in net.names}
                    for dh, c in zip(dh_list, caches):
                        gs = net.backward(dh, c)
                        for k in net.names:
                            acc_g[k] += gs[k]
                    inv_b = np.float32(1.0 / len(bidx))
                    for k in net.names:
                        acc_g[k] *= inv_b
                    net.step_adamw(acc_g, lr=lr, wd=LORA_WD)

            ev = eval_qwen_l24_arm(q_eng, net, v2["heldout_tasks"], pm_ho, Xho, ho_bnds, zero_s=zero_s)
            ev["n_params"] = net.n_params()
            write_strict_json(ck_path, {"run_signature": sig, "eval": ev})
            seed_results[arm_name].append(ev)
            print(
                f"    s={sd}: T1={ev['top1_pct']:4.1f}% T5={ev['top5_pct']:4.1f}% bin={ev['binary_pair_acc_pct']:5.1f}% "
                f"logP={ev['mean_target_logp']:+6.2f} d={float(np.mean(ev['delta_sym'])):+.3f} sw={ev['answer_switch_rate_pct']:4.1f}%",
                flush=True,
            )
        print(f"    [{arm_name}] done in {time.perf_counter() - t_arm:.1f}s", flush=True)

    # 5. Aggregate & confirmatory H1-H4
    def summ(a_name: str) -> Dict[str, Any]:
        rs = seed_results[a_name]
        return {
            "n_params": rs[0]["n_params"],
            "top1_pct": student_t_ci95([r["top1_pct"] for r in rs]),
            "top5_pct": student_t_ci95([r["top5_pct"] for r in rs]),
            "mean_target_logp": student_t_ci95([r["mean_target_logp"] for r in rs]),
            "binary_pair_acc_pct": student_t_ci95([r["binary_pair_acc_pct"] for r in rs]),
            "answer_switch_rate_pct": student_t_ci95([r["answer_switch_rate_pct"] for r in rs]),
            "delta_sym_mean": student_t_ci95([float(np.mean(r["delta_sym"])) for r in rs]),
            "learned_alpha": student_t_ci95([r["learned_alpha"] for r in rs]),
        }

    arm_summary = {a[0]: summ(a[0]) for a in ARM_SPECS}
    ho_fams = [t["family"] for t in v2["heldout_tasks"]]

    def make_c(mat_fn, boot_tag: int, sf_tag: int | None = None) -> Dict[str, Any]:
        mat = np.asarray([mat_fn(s) for s in range(len(SEEDS))], dtype=np.float64)
        sm = np.mean(mat, axis=1)
        im = np.mean(mat, axis=0)
        out = {
            "seed_means": [float(x) for x in sm],
            "seed_t_ci95": student_t_ci95(sm.tolist()),
            "item_bootstrap_ci95": stratified_bootstrap_ci95_fams(im, ho_fams, boot_tag, n_resamples=10000, seed_root=20261224),
            "per_family_means": {
                fn: round(float(np.mean(im[[i for i, f in enumerate(ho_fams) if f == fn]])), 6)
                for fn in FAMILIES
            },
            "positive_seeds": int(np.sum(sm > 0.0)),
        }
        if sf_tag is not None:
            out["sign_flip"] = sign_flip_pvalue(im.tolist(), sf_tag, n_draws=20000, seed_root=20261225)
        return out

    aggs: Dict[str, Any] = {
        "H1_L24_rev_blind_last_L30_dsym": make_c(lambda s: seed_results["L24_rev_blind_last_L30"][s]["delta_sym"], 1000, 100),
        "H2_last_L30_minus_L0": make_c(
            lambda s: np.asarray(seed_results["L24_rev_blind_last_L30"][s]["gold_target_logp"]) - np.asarray(seed_results["L24_rev_blind_L0_ctrl"][s]["gold_target_logp"]), 1001, 101
        ),
        "H3_mean_minus_last_L24_dsym": make_c(
            lambda s: np.asarray(seed_results["L24_rev_blind_mean_L24"][s]["delta_sym"]) - np.asarray(seed_results["L24_rev_blind_last_L24"][s]["delta_sym"]), 1002, 102
        ),
        "H4_last_L24_minus_L30_dsym": make_c(
            lambda s: np.asarray(seed_results["L24_rev_blind_last_L24"][s]["delta_sym"]) - np.asarray(seed_results["L24_rev_blind_last_L30"][s]["delta_sym"]), 1003, 103
        ),
        "EXP_last_L24_dsym": make_c(lambda s: seed_results["L24_rev_blind_last_L24"][s]["delta_sym"], 1004),
        "EXP_mean_L24_dsym": make_c(lambda s: seed_results["L24_rev_blind_mean_L24"][s]["delta_sym"], 1005),
        "EXP_mean_L30_dsym": make_c(lambda s: seed_results["L24_rev_blind_mean_L30"][s]["delta_sym"], 1006),
        "EXP_last_L30_minus_nosnd_logp": make_c(
            lambda s: np.asarray(seed_results["L24_rev_blind_last_L30"][s]["gold_target_logp"]) - np.asarray(seed_results["L24_rev_blind_last_nosnd"][s]["gold_target_logp"]), 1007
        ),
        "EXP_mean_minus_last_L30_dsym": make_c(
            lambda s: np.asarray(seed_results["L24_rev_blind_mean_L30"][s]["delta_sym"]) - np.asarray(seed_results["L24_rev_blind_last_L30"][s]["delta_sym"]), 1008
        ),
    }

    h_keys = ("H1_L24_rev_blind_last_L30_dsym", "H2_last_L30_minus_L0", "H3_mean_minus_last_L24_dsym", "H4_last_L24_minus_L30_dsym")
    h_ids = ("H1", "H2", "H3", "H4")
    holm_ps = holm_adjust([aggs[hk]["sign_flip"]["p_value"] for hk in h_keys])
    hyps: Dict[str, Any] = {}
    for hid, hk, hp in zip(h_ids, h_keys, holm_ps):
        aggs[hk]["holm_p_value"] = hp
        hyps[hid] = evaluate_decision_rule(
            seed_means=aggs[hk]["seed_means"],
            seed_ci=aggs[hk]["seed_t_ci95"],
            boot_ci=aggs[hk]["item_bootstrap_ci95"],
            threshold=THRESHOLDS[hid],
            holm_p=hp,
        )

    rep: Dict[str, Any] = {
        "schema": "causal-relay-audit/10.0",
        "study_id": "CAUSAL-RELAY-10",
        "direction": "SmolLM2-135M (30L, 576D) blind sender_prompt -> Qwen2.5-0.5B (24L, 896D) L24",
        "run_signature": sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
        "evidence_class": "internal_self_reported",
        "environment": {
            "os": f"{platform.system()} ({platform.release()})",
            "cpu": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "design": {
            "in_template_sha256": EXPECTED_SPLIT_SHA,
            "w_lex_rev_clean_rows": n_clean,
            "w_lex_additional_oot_removed": newly_rem,
            "seeds": SEEDS,
            "fixed_epochs": FIXED_EPOCHS,
            "batch_size": BATCH_SIZE,
            "thresholds_nats": THRESHOLDS,
            "l0_max_pair_diff": round(max(l0_diffs), 7),
        },
        "blind_geometry": geo,
        "smollm2_blind_probes": probes,
        "zero_shot_blind_L24": zs_res,
        "arm_summary_5seed": arm_summary,
        "aggregates": aggs,
        "hypotheses": hyps,
        "limitations": [
            "Single reversed base-model pair (SmolLM2-135M -> Qwen2.5-0.5B L24 readout), 64 in-template blind minimal pairs.",
            "Linear probes, anisotropy audit, zero-shot checks, mean_L30, and nosnd contrasts are exploratory diagnostics.",
            "Author-run, self-reported; external independent reproductions remain 0.",
        ],
        "artifacts": {
            "command": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay10_blind_2x2.py --run --cleanup-mmap",
            "report_path": "bench/causal_relay_10_report.json",
            "figure_path": "assets/causal_relay_10_blind_2x2.png",
        },
    }
    fig_path = ASSETS_DIR / "causal_relay_10_blind_2x2.png"
    rep["artifacts"]["figure_sha256"] = render_chart_10(rep, fig_path)
    rep_path = BENCH_DIR / "causal_relay_10_report.json"
    write_strict_json(rep_path, rep)
    print(f"\n[DONE] Saved {rep_path} ({file_sha256(rep_path)[:12]}...) and {fig_path} ({rep['artifacts']['figure_sha256'][:12]}...)", flush=True)
    for hid, hk in zip(h_ids, h_keys):
        ci = aggs[hk]["seed_t_ci95"]
        print(f"  {hid} ({hk}): {ci['mean']:+.4f} [{ci['low']:+.4f}, {ci['high']:+.4f}] ({aggs[hk]['positive_seeds']}/5) p_holm={aggs[hk]['holm_p_value']:.4f} -> {'PASS' if hyps[hid]['supported'] else 'FAIL'}", flush=True)
    if cleanup_mmap and QWEN_EMB_F32_BIN.exists():
        QWEN_EMB_F32_BIN.unlink()
        print(f"  Cleaned temp memmap {QWEN_EMB_F32_BIN.name}", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--cleanup-mmap", action="store_true")
    args = ap.parse_args()
    raise SystemExit(cmd_run(cleanup_mmap=args.cleanup_mmap))
