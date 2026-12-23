#!/usr/bin/env python3
"""CAUSAL-RELAY-01: Pre-registered causal audit and circuit map of the cross-family continuous relay.

Strict compliance with `docs/superpowers/specs/2026-12-22-causal-relay-audit-design.md`.
- Static Qwen2.5-0.5B embedding sender ONLY (NO Qwen transformer layers run).
- Reuses pinned `jko-neuralese` engine & relay modules without modifying them.
- Verifies all pinned source/cache/split SHA-256 hashes before running.
- Runs manipulation checks on training-split prompts before any held-out scoring.
- Saves strict finite JSON (`allow_nan=False`) reports + honest figure `assets/causal_relay_audit.png`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"
SPLITS_DIR = BENCH_DIR / "splits"
ASSETS_DIR = HUB_ROOT / "assets"
JKO_REPO = Path("/data/user/0/ai.antigem/files/home/projects/jko-neuralese")
JKO_PY = JKO_REPO / "python"
for p in (BENCH_DIR, JKO_PY):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from causal_relay_stats import (  # noqa: E402
    FAMILY_ORDER,
    QUARANTINE_WORDS,
    canonical_json_sha256,
    derive_stream_rng,
    derive_stream_seed,
    evaluate_decision_rule,
    file_sha256,
    holm_adjust,
    null_slot_contrast,
    residual_patch_recovery,
    sign_flip_pvalue,
    stratified_bootstrap_ci95,
    student_t_ci95,
    symmetric_swap_contrast,
    validate_split_object,
    write_strict_json,
)
from full_30layer_latent_cot_benchmark import (  # noqa: E402
    ExactBPETokenizer,
    SmolLM2Full30LayerEngine,
    ensure_cached,
)
from train_cross_family_safetensors_bridge import (  # noqa: E402
    CACHE_DIR as BRIDGE_CACHE_DIR,
    ResidualSiLUBridge,
    l2_norm,
    ridge_warmstart,
)
from train_qwen_to_smollm2_30layer_relay import CrossFamily30LayerRelay  # noqa: E402
from train_smollm2_30layer_latent_cot import forward_and_backward_30layers, rotate_half  # noqa: E402

EXPECTED_JKO_COMMIT = "83b9416650e1b02816496b8c913aa9ac88a91d00"
EXPECTED_PIN_PREFIXES = {
    "full_30layer_latent_cot_benchmark.py": ("04aec3bd", "4abeed"),
    "train_qwen_to_smollm2_30layer_relay.py": ("d6110d15", "8ff48"),
    "train_smollm2_30layer_latent_cot.py": ("b8c27644", "2994e5"),
    "model.safetensors": ("80521b40", "55da1"),
    "matched3_16384.json": ("824974ca", "f72e15"),
    "qwen25_05b_emb_16384.npy": ("c7800778", "88affc"),
    "smollm2_135m_emb_16384.npy": ("4796f4c8", "3611f"),
}
MAX_RUNTIME_SECONDS = 4 * 3600.0


def log_softmax_f64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - float(np.max(x))
    return x - math.log(float(np.sum(np.exp(x))))


def readout_logits(engine: SmolLM2Full30LayerEngine, h_last: np.ndarray) -> np.ndarray:
    h_norm = engine._rmsnorm(h_last.astype(np.float32)[None, :], engine.final_norm, engine.eps)[0]
    return engine.embed_tokens @ h_norm


def forward_hooked(
    engine: SmolLM2Full30LayerEngine,
    h_init: np.ndarray,
    start_layer: int = 0,
    end_layer: int = 30,
    capture_boundaries: bool = False,
    attn_knockout: Optional[Mapping[int, Sequence[Tuple[int, int]]]] = None,
    check_probs: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray]]:
    """Exact LlamaForCausalLM forward from boundary `start_layer` to `end_layer` with optional
    residual boundary capture and `-inf` attention knockout `(q_idx, k_idx)` per layer.
    Returns `(logits, h_end, boundaries)` where `boundaries[l]` is residual right before layer `l`
    (and `boundaries[30]` is residual after layer 29, before final RMSNorm).
    """
    h = h_init.astype(np.float32).copy()
    seq_len = h.shape[0]
    causal_mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)
    scale = np.float32(1.0 / math.sqrt(engine.head_dim))
    cos = engine.cos_cache[:seq_len, None, :]
    sin = engine.sin_cache[:seq_len, None, :]
    boundaries: Dict[int, np.ndarray] = {}
    if capture_boundaries:
        boundaries[start_layer] = h.copy()

    for l_idx in range(start_layer, end_layer):
        lw = engine.layers[l_idx]
        xn = engine._rmsnorm(h, lw["in_norm"], engine.eps)
        q_raw = (xn @ lw["q"].T).reshape(seq_len, engine.num_heads, engine.head_dim)
        k_raw = (xn @ lw["k"].T).reshape(seq_len, engine.num_kv_heads, engine.head_dim)
        v_raw = (xn @ lw["v"].T).reshape(seq_len, engine.num_kv_heads, engine.head_dim)

        q_rope = q_raw * cos + rotate_half(q_raw) * sin
        k_rope = k_raw * cos + rotate_half(k_raw) * sin
        k_rep = np.repeat(k_rope, engine.kv_groups, axis=1)
        v_rep = np.repeat(v_raw, engine.kv_groups, axis=1)

        qt = np.transpose(q_rope, (1, 0, 2))
        kt = np.transpose(k_rep, (1, 2, 0))
        vt = np.transpose(v_rep, (1, 0, 2))

        scores = (qt @ kt) * scale + causal_mask[None, :, :]
        if attn_knockout and l_idx in attn_knockout:
            for q_i, k_i in attn_knockout[l_idx]:
                scores[:, q_i, k_i] = -np.inf
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        if check_probs:
            if not np.all(np.isfinite(probs)):
                raise AssertionError(f"Non-finite attention probs at layer {l_idx}")
            if not np.allclose(probs.sum(axis=-1), 1.0, atol=1e-5):
                raise AssertionError(f"Attention prob rows do not sum to 1 at layer {l_idx}")

        ctx = probs @ vt
        attn_flat = np.transpose(ctx, (1, 0, 2)).reshape(seq_len, engine.hidden_size)
        h = h + (attn_flat @ lw["o"].T)

        mn = engine._rmsnorm(h, lw["post_norm"], engine.eps)
        gate = mn @ lw["gate"].T
        silu = gate / (np.float32(1.0) + np.exp(-np.clip(gate, -20.0, 20.0)))
        up = mn @ lw["up"].T
        h = h + ((silu * up) @ lw["down"].T)

        if capture_boundaries:
            boundaries[l_idx + 1] = h.copy()

    logits = readout_logits(engine, h[-1]) if end_layer == engine.num_layers else np.empty((0,), dtype=np.float32)
    return logits, h, boundaries


def run_manipulation_checks_on_train(
    engine: SmolLM2Full30LayerEngine,
    tok: ExactBPETokenizer,
    sample_tasks: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Verifies hook fidelity, attention row normalisation, boundary patching identities,
    full downstream KO nullity, and partial-depth residual continuation equivalence (< 1e-4 logits).
    """
    assert len(sample_tasks) >= 2
    t_a, t_b = sample_tasks[0], sample_tasks[1]
    pfx_ids = tok.encode(t_a["premise"])
    sfx_ids = tok.encode(t_a["bridge"])
    s_pos = len(pfx_ids)
    seq_a = engine.embed_tokens[pfx_ids + tok.encode(" " + t_a["subject"]) + sfx_ids].astype(np.float32)
    seq_b = engine.embed_tokens[pfx_ids + tok.encode(" " + t_b["subject"]) + sfx_ids].astype(np.float32)
    seq_len = seq_a.shape[0]
    y_a = tok.encode(t_a["target"])[0]
    y_b = tok.encode(t_b["target"])[0]

    # 1. No-hook exact match vs stock engine.forward_embeds
    stock_lg, _, _ = engine.forward_embeds(seq_a)
    hook_lg, _, bounds_a = forward_hooked(engine, seq_a, capture_boundaries=True, check_probs=True)
    max_diff_no_hook = float(np.max(np.abs(stock_lg - hook_lg)))

    donor_lg, _, bounds_b = forward_hooked(engine, seq_b, capture_boundaries=True, check_probs=True)
    la_gold = log_softmax_f64(hook_lg)
    la_donor = log_softmax_f64(donor_lg)
    delta_1 = float(la_gold[y_a] - la_donor[y_a])
    # Symmetry check on single prompt uses gold-donor pair (y_a, y_b)
    def rec(lg: np.ndarray) -> float:
        lp = log_softmax_f64(lg)
        return residual_patch_recovery(lp[y_a], la_donor[y_a], la_donor[y_b], lp[y_b])

    d_sym_item = 0.5 * ((la_gold[y_a] - la_donor[y_a]) + (la_donor[y_b] - la_gold[y_b]))

    # 2. Boundary identities: R_slot(0)=d_sym, R_slot(30)=0, R_final(0)=0, R_final(30)=d_sym
    h_s0 = bounds_b[0].copy(); h_s0[s_pos] = bounds_a[0][s_pos]
    r_slot_0 = rec(forward_hooked(engine, h_s0, start_layer=0, end_layer=30)[0])
    h_s30 = bounds_b[30].copy(); h_s30[s_pos] = bounds_a[30][s_pos]
    r_slot_30 = rec(readout_logits(engine, h_s30[-1]))
    h_f0 = bounds_b[0].copy(); h_f0[-1] = bounds_a[0][-1]
    r_final_0 = rec(forward_hooked(engine, h_f0, start_layer=0, end_layer=30)[0])
    h_f30 = bounds_b[30].copy(); h_f30[-1] = bounds_a[30][-1]
    r_final_30 = rec(readout_logits(engine, h_f30[-1]))

    # 3. Partial-depth patch continuation at l=15 vs full forward with manual mid-layer overwrite
    h_p15 = bounds_b[15].copy(); h_p15[s_pos] = bounds_a[15][s_pos]
    lg_part15, _, _ = forward_hooked(engine, h_p15, start_layer=15, end_layer=30)
    _, h_mid, _ = forward_hooked(engine, seq_b, start_layer=0, end_layer=15)
    h_mid[s_pos] = bounds_a[15][s_pos]
    lg_full15, _, _ = forward_hooked(engine, h_mid, start_layer=15, end_layer=30)
    max_diff_partial15 = float(np.max(np.abs(lg_part15 - lg_full15)))

    # 4. Attention knockout prob sum check on M_slot and M_ctrl
    m_slot = {l: [(seq_len - 1, s_pos)] for l in range(30)}
    m_ctrl = {l: [(seq_len - 1, s_pos // 2)] for l in range(30)}
    _ = forward_hooked(engine, seq_a, attn_knockout=m_slot, check_probs=True)
    _ = forward_hooked(engine, seq_a, attn_knockout=m_ctrl, check_probs=True)

    # 5. Full downstream knockout: block key s from ALL queries > s at all 30 layers
    full_ko = {l: [(q, s_pos) for q in range(s_pos + 1, seq_len)] for l in range(30)}
    lg_ko_a, _, _ = forward_hooked(engine, seq_a, attn_knockout=full_ko, check_probs=True)
    lg_ko_b, _, _ = forward_hooked(engine, seq_b, attn_knockout=full_ko, check_probs=True)
    max_diff_full_ko = float(np.max(np.abs(lg_ko_a - lg_ko_b)))

    err_s0 = abs(r_slot_0 - d_sym_item)
    err_s30 = abs(r_slot_30)
    err_f0 = abs(r_final_0)
    err_f30 = abs(r_final_30 - d_sym_item)
    tol = 1e-4
    all_passed = all(v < tol for v in (
        max_diff_no_hook, err_s0, err_s30, err_f0, err_f30, max_diff_partial15, max_diff_full_ko
    ))
    return {
        "all_passed": bool(all_passed),
        "tolerance": tol,
        "train_prompt_pair": [t_a["id"], t_b["id"]],
        "max_abs_logit_diff_no_hook_vs_stock": round(max_diff_no_hook, 8),
        "r_slot_0_err": round(err_s0, 8),
        "r_slot_30_err": round(err_s30, 8),
        "r_final_0_err": round(err_f0, 8),
        "r_final_30_err": round(err_f30, 8),
        "max_abs_logit_diff_partial15": round(max_diff_partial15, 8),
        "max_abs_logit_diff_full_downstream_ko": round(max_diff_full_ko, 8),
        "attention_prob_norm_checked": True,
        "note": f"sample_gold_minus_donor_nats={delta_1:.4f}",
    }


def verify_source_and_cache_pins() -> Dict[str, Any]:
    jko_commit = subprocess.check_output(["git", "-C", str(JKO_REPO), "rev-parse", "HEAD"], text=True).strip()
    if jko_commit != EXPECTED_JKO_COMMIT:
        raise RuntimeError(f"jko-neuralese commit mismatch: {jko_commit} != {EXPECTED_JKO_COMMIT}")
    paths = {
        "full_30layer_latent_cot_benchmark.py": JKO_PY / "full_30layer_latent_cot_benchmark.py",
        "train_qwen_to_smollm2_30layer_relay.py": JKO_PY / "train_qwen_to_smollm2_30layer_relay.py",
        "train_smollm2_30layer_latent_cot.py": JKO_PY / "train_smollm2_30layer_latent_cot.py",
        "model.safetensors": Path(ensure_cached("model.safetensors")),
        "tokenizer.json": Path(ensure_cached("tokenizer.json")),
        "matched3_16384.json": Path(BRIDGE_CACHE_DIR) / "matched3_16384.json",
        "qwen25_05b_emb_16384.npy": Path(BRIDGE_CACHE_DIR) / "qwen25_05b_emb_16384.npy",
        "smollm2_135m_emb_16384.npy": Path(BRIDGE_CACHE_DIR) / "smollm2_135m_emb_16384.npy",
    }
    hashes: Dict[str, str] = {}
    for name, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing pinned file: {p}")
        h = file_sha256(p)
        hashes[name] = h
        if name in EXPECTED_PIN_PREFIXES:
            pfx, sfx = EXPECTED_PIN_PREFIXES[name]
            if not (h.startswith(pfx) and h.endswith(sfx)):
                raise RuntimeError(f"SHA-256 pin mismatch for {name}: got {h}, expected {pfx}...{sfx}")
    return {"jko_neuralese_commit": jko_commit, "file_sha256": hashes}


def read_mem_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts[0] in ("MemTotal:", "MemAvailable:"):
                info[parts[0].rstrip(":")] = int(parts[1]) // 1024
    except Exception:
        pass
    return info


def check_runtime_guard(t0: float, stage: str) -> None:
    elapsed = time.perf_counter() - t0
    if elapsed > MAX_RUNTIME_SECONDS:
        raise RuntimeError(f"Runtime guard exceeded ({elapsed:.1f}s > {MAX_RUNTIME_SECONDS:.0f}s) at stage {stage}")


def render_audit_chart(rep: dict, out_png: Path) -> str:
    W, H = 1480, 860
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    d.text((28, 14), "CAUSAL-RELAY-01 — CAUSAL AUDIT & CIRCUIT MAP (QWEN2.5-0.5B EMBEDDING -> 30L SMOLLM2-135M)", fill=(238, 244, 255), font=fb(20))
    d.text((28, 42), f"Split: relay-causal-audit-v1 (48 held-out, 5 seeds 4101..4105, static embedding sender — NO Qwen transformer layers) | Internal self-reported; external repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: Confirmatory effects (H1-H4 + H3 specificity diff + exploratory cross-family)
    d.rounded_rectangle([24, 70, 740, 440], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Effects (nats): Seed-t 95% CI (bar) & Item Bootstrap CI (tick)", fill=(52, 211, 153), font=fb(14))
    eff_keys = [
        ("H1_delta_sym", "H1 Δ_sym (thr 0.20)", 0.20, rep["hypotheses"]["H1"]["supported"]),
        ("H2_delta_null", "H2 Δ_null (thr 0.25)", 0.25, rep["hypotheses"]["H2"]["supported"]),
        ("H3_drop_slot", "H3 drop_slot (thr 0.10)", 0.10, rep["hypotheses"]["H3"]["supported"]),
        ("H3_spec_diff", "H3 drop_slot−ctrl (>0)", 0.0, rep["hypotheses"]["H3"]["co_primary_specificity_ok"]),
        ("H4_r_slot_29", "H4 R_slot(29) (thr 0.05)", 0.05, rep["hypotheses"]["H4"]["supported"]),
        ("EXP_cross_family_sym", "Exp cross-fam Δ_sym", None, None),
    ]
    aggs = rep["aggregates"]
    all_vals = [0.0]
    for k, _, thr, _ in eff_keys:
        sc, bc = aggs[k]["seed_t_ci95"], aggs[k]["item_bootstrap_ci95"]
        all_vals.extend([sc["low"], sc["high"], bc["low"], bc["high"]])
        if thr is not None:
            all_vals.append(thr)
    vmin, vmax = min(-0.2, min(all_vals) * 1.15), max(0.5, max(all_vals) * 1.15)
    x0, x1 = 230, 710
    map_x = lambda v: x0 + int((v - vmin) / max(1e-9, vmax - vmin) * (x1 - x0))  # noqa: E731
    zx = map_x(0.0)
    d.line([zx, 118, zx, 408], fill=(100, 116, 139), width=2)
    for i, (k, lbl, thr, ok) in enumerate(eff_keys):
        y = 138 + i * 44
        sc, bc = aggs[k]["seed_t_ci95"], aggs[k]["item_bootstrap_ci95"]
        col = (148, 163, 184) if ok is None else ((52, 211, 153) if ok else (248, 113, 113))
        d.text((38, y - 7), lbl, fill=(224, 235, 255), font=fm)
        if thr is not None:
            tx = map_x(thr)
            d.line([tx, y - 14, tx, y + 14], fill=(251, 191, 36), width=2)
        d.line([map_x(sc["low"]), y, map_x(sc["high"]), y], fill=col, width=4)
        d.line([map_x(bc["low"]), y - 7, map_x(bc["low"]), y + 7], fill=(56, 189, 248), width=2)
        d.line([map_x(bc["high"]), y - 7, map_x(bc["high"]), y + 7], fill=(56, 189, 248), width=2)
        mx = map_x(sc["mean"])
        d.ellipse([mx - 5, y - 5, mx + 5, y + 5], fill=col)
        d.text((map_x(sc["high"]) + 6 if mx < 600 else 234, y + 10), f"{sc['mean']:+.3f} [{sc['low']:+.3f},{sc['high']:+.3f}]", fill=(180, 200, 230), font=fm)
    d.text((40, 414), "green=supported  red=not supported  grey=exploratory  yellow tick=threshold  blue ticks=item boot CI", fill=(143, 165, 212), font=fm)

    # Panel 2: Accuracy summary & baselines
    d.rounded_rectangle([762, 70, 1456, 440], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((780, 84), "2. Reference Conditions & Baselines (48 held-out, %)", fill=(56, 189, 248), font=fb(14))
    bs = rep["baselines"]
    cm = rep["condition_summary_5seed"]
    bars = [
        ("B0 full-text oracle (0-hop)", bs["B0_direct_0hop_oracle"]["top1_pct"], bs["B0_direct_0hop_oracle"]["top5_pct"], (148, 163, 184)),
        ("B3 text relay r=384", bs["B3_text_cot_relay_r384"]["top1_pct"], bs["B3_text_cot_relay_r384"]["top5_pct"], (56, 189, 248)),
        ("B2 Procrustes (bg 3840)", bs["B2_orth_procrustes_background"]["top1_pct"], bs["B2_orth_procrustes_background"]["top5_pct"], (167, 139, 250)),
        ("B1 raw unaligned", bs["B1_raw_unaligned"]["top1_pct"], bs["B1_raw_unaligned"]["top5_pct"], (248, 113, 113)),
        ("Gold relay slot (5-seed)", cm["gold"]["top1_pct"]["mean"], cm["gold"]["top5_pct"]["mean"], (52, 211, 153)),
        ("Donor relay slot (5-seed)", cm["donor"]["top1_pct"]["mean"], cm["donor"]["top5_pct"]["mean"], (251, 191, 36)),
        ("Zero slot (5-seed)", cm["zero"]["top1_pct"]["mean"], cm["zero"]["top5_pct"]["mean"], (100, 116, 139)),
        ("Gaussian null avg (5-seed)", cm["gaussian_mean"]["top1_pct"]["mean"], cm["gaussian_mean"]["top5_pct"]["mean"], (100, 116, 139)),
    ]
    for i, (lbl, t1, t5, col) in enumerate(bars):
        y = 114 + i * 38
        d.text((780, y), f"{lbl:<28} T1={t1:5.1f}%  T5={t5:5.1f}%", fill=(224, 235, 255), font=fm)
        d.rounded_rectangle([1145, y + 2, 1145 + max(2, int(t1 * 2.8)), y + 11], radius=2, fill=col)
        d.rounded_rectangle([1145, y + 13, 1145 + max(2, int(t5 * 2.8)), y + 20], radius=2, fill=(56, 189, 248))

    # Panel 3: Exploratory layerwise residual patching (R_slot vs R_final, l=0..30)
    d.rounded_rectangle([24, 460, 740, 836], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 474), "3. Exploratory Residual Patching (16-item subset, l=0..30, nats)", fill=(167, 139, 250), font=fb(14))
    prof = rep["exploratory_profiles"]
    rs = prof["R_slot_layers_0_to_30"]
    rf = prof["R_final_layers_0_to_30"]
    yvals = [0.0] + [r["seed_t_ci95"]["low"] for r in rs] + [r["seed_t_ci95"]["high"] for r in rs] + [r["seed_t_ci95"]["low"] for r in rf] + [r["seed_t_ci95"]["high"] for r in rf]
    ymin, ymax = min(-0.2, min(yvals) * 1.1), max(0.5, max(yvals) * 1.1)
    gx0, gy0, gx1, gy1 = 78, 514, 712, 790
    d.line([gx0, gy1, gx1, gy1], fill=(80, 100, 140)); d.line([gx0, gy0, gx0, gy1], fill=(80, 100, 140))
    py_map = lambda v: gy1 - int((v - ymin) / max(1e-9, ymax - ymin) * (gy1 - gy0))  # noqa: E731
    px_map = lambda l: gx0 + int(l / 30.0 * (gx1 - gx0))  # noqa: E731
    d.line([gx0, py_map(0.0), gx1, py_map(0.0)], fill=(70, 90, 120), width=1)
    for arr, col in ((rs, (52, 211, 153)), (rf, (56, 189, 248))):
        pts = [(px_map(r["layer"]), py_map(r["seed_t_ci95"]["mean"])) for r in arr]
        d.line(pts, fill=col, width=3)
    d.text((gx0 + 8, gy0 + 4), f"max {ymax:+.2f} / min {ymin:+.2f} nats", fill=(143, 165, 212), font=fm)
    d.text((gx0, gy1 + 8), "green = R_slot(l)    cyan = R_final(l)    L0 .. L30 (readout boundary)", fill=(224, 235, 255), font=fm)

    # Panel 4: Exploratory single-layer attention KO drop (l=0..29)
    d.rounded_rectangle([762, 460, 1456, 836], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((780, 474), "4. Exploratory Single-Layer KO Drop (q=T−1 → k=slot, 16 items, nats)", fill=(251, 191, 36), font=fb(14))
    ko = prof["single_layer_ko_drop_0_to_29"]
    kvals = [0.0] + [r["seed_t_ci95"]["mean"] for r in ko]
    kmin, kmax = min(-0.1, min(kvals) * 1.2), max(0.2, max(kvals) * 1.2)
    kx0, ky0, kx1, ky1 = 818, 514, 1430, 790
    d.line([kx0, ky1, kx1, ky1], fill=(80, 100, 140)); d.line([kx0, ky0, kx0, ky1], fill=(80, 100, 140))
    ky_map = lambda v: ky1 - int((v - kmin) / max(1e-9, kmax - kmin) * (ky1 - ky0))  # noqa: E731
    z_y = ky_map(0.0)
    d.line([kx0, z_y, kx1, z_y], fill=(100, 116, 139), width=1)
    bw = max(6, (kx1 - kx0) // 34)
    for r in ko:
        l = r["layer"]
        cx = kx0 + int((l + 0.5) / 30.0 * (kx1 - kx0))
        vy = ky_map(r["seed_t_ci95"]["mean"])
        col = (251, 191, 36) if r["seed_t_ci95"]["mean"] >= 0 else (248, 113, 113)
        d.rectangle([cx - bw // 2, min(z_y, vy), cx + bw // 2, max(z_y, vy)], fill=col)
    d.text((kx0 + 8, ky0 + 4), f"max {kmax:+.2f} / min {kmin:+.2f} nats", fill=(143, 165, 212), font=fm)
    d.text((kx0, ky1 + 8), "Exploratory only — Holm-adjusted per-layer p-values in JSON report", fill=(224, 235, 255), font=fm)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG", optimize=True)
    return file_sha256(out_png)


def main() -> int:
    t0 = time.perf_counter()
    print("[Stage 1/6] Verifying source/cache/split SHA-256 pins...", flush=True)
    pins = verify_source_and_cache_pins()

    sp_path = SPLITS_DIR / "relay_causal_audit_v1.json"
    split = json.loads(sp_path.read_text(encoding="utf-8"))
    canon_sha = canonical_json_sha256(split)
    sums_text = (SPLITS_DIR / "SHA256SUMS").read_text(encoding="utf-8")
    if f"{canon_sha}  {sp_path.name}" not in sums_text:
        raise RuntimeError(f"Split hash {canon_sha} missing from SHA256SUMS!")

    matched = json.loads((Path(BRIDGE_CACHE_DIR) / "matched3_16384.json").read_text(encoding="utf-8"))
    qwen_all = np.load(Path(BRIDGE_CACHE_DIR) / "qwen25_05b_emb_16384.npy")
    smol_all = np.load(Path(BRIDGE_CACHE_DIR) / "smollm2_135m_emb_16384.npy")
    bank_words = {m[0] for m in matched}
    word_to_qs = {m[0]: (int(m[1]), int(m[3])) for m in matched}

    tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    split_summary = validate_split_object(split, bank_words=bank_words, encode_fn=tok.encode)
    print(f"  split {split['split_id']} sha256={canon_sha} validated OK", flush=True)

    engine = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    manip = run_manipulation_checks_on_train(engine, tok, split["train_tasks"][:2])
    if not manip["all_passed"]:
        raise RuntimeError(f"Manipulation checks failed on train prompts: {manip}")
    print(f"  manipulation checks PASSED (max_diff_no_hook={manip['max_abs_logit_diff_no_hook_vs_stock']})", flush=True)

    # Leak-free background rows (exclude all 112 train+heldout queried words + quarantine words)
    excluded_cf = set(QUARANTINE_WORDS)
    for t in split["train_tasks"] + split["heldout_tasks"]:
        excluded_cf.add(t["subject"].strip().lower())
        excluded_cf.add(t["target"].strip().lower())
    bg_rows = [m for m in matched if m[0].strip().lower() not in excluded_cf]
    print(f"  leak-free background rows: {len(bg_rows)} / {len(matched)}", flush=True)

    Q_bg_unit = l2_norm(qwen_all[[m[1] for m in bg_rows]].astype(np.float64))
    S_bg_raw = smol_all[[m[3] for m in bg_rows]].astype(np.float64)
    S_bg_unit = l2_norm(S_bg_raw)
    native_smol_norm = float(np.median(np.linalg.norm(S_bg_raw, axis=1)))

    q_mean = Q_bg_unit.mean(axis=0, keepdims=True)
    _, _, vt_q = np.linalg.svd(Q_bg_unit - q_mean, full_matrices=False)
    V_384 = vt_q[:384].T.astype(np.float32)

    def sspj384(vec: np.ndarray) -> np.ndarray:
        q_u = vec.astype(np.float32)
        q_u = q_u / (np.linalg.norm(q_u) + 1e-8)
        p = V_384 @ (V_384.T @ q_u)
        return (p / (np.linalg.norm(p) + 1e-8)).astype(np.float32)

    Q_bg_san = l2_norm((Q_bg_unit @ V_384) @ V_384.T)
    Q_bg_san32 = Q_bg_san.astype(np.float32)
    S_bg_u32 = S_bg_unit.astype(np.float32)
    W_proc = ridge_warmstart(Q_bg_san.astype(np.float64), S_bg_unit, reg=12.0)

    all_words = [m[0] for m in matched]
    Q_all_unit = l2_norm(qwen_all[[m[1] for m in matched]].astype(np.float64)).astype(np.float32)

    def compile_items(raw_list: Sequence[Mapping[str, Any]]) -> List[dict]:
        out = []
        for t in raw_list:
            q_id, s_id = word_to_qs[t["subject"]]
            pfx_ids = tok.encode(t["premise"])
            sfx_ids = tok.encode(t["bridge"])
            tgt_id = tok.encode(t["target"])[0]
            oracle_ids = tok.encode(f"{t['premise']} {t['subject']}{t['bridge']}")
            s_u = smol_all[s_id].astype(np.float32)
            s_u = s_u / (np.linalg.norm(s_u) + 1e-8)
            out.append({
                "id": t["id"],
                "family": t["family"],
                "premise": t["premise"],
                "subject": t["subject"],
                "bridge": t["bridge"],
                "target": t["target"],
                "target_id": tgt_id,
                "s_pos": len(pfx_ids),
                "pfx_emb": engine.embed_tokens[pfx_ids].astype(np.float32),
                "sfx_emb": engine.embed_tokens[sfx_ids].astype(np.float32),
                "oracle_emb": engine.embed_tokens[oracle_ids].astype(np.float32),
                "q_sspj384": sspj384(qwen_all[q_id]),
                "s_unit": s_u,
            })
        return out

    train_items = compile_items(split["train_tasks"])
    heldout_items = sorted(compile_items(split["heldout_tasks"]), key=lambda x: x["id"])
    id_to_item = {it["id"]: it for it in heldout_items}
    partner_map: Dict[str, str] = {}
    for a, b in split["heldout_pairs"]:
        partner_map[a] = b
        partner_map[b] = a
    cross_donor_map: Dict[str, str] = split["cross_family_exploratory_donors"]
    subset_ids: List[str] = split["heldout_circuit_subset_ids"]
    subset_set = set(subset_ids)

    def eval_logits_stats(logits_list: Sequence[np.ndarray], items: Sequence[dict]) -> dict:
        h1 = h5 = 0
        probs = []
        for lg, it in zip(logits_list, items):
            lp = log_softmax_f64(lg)
            top5 = np.argsort(lp)[-5:][::-1]
            h1 += int(int(top5[0]) == it["target_id"])
            h5 += int(it["target_id"] in top5)
            probs.append(math.exp(float(lp[it["target_id"]])) * 100.0)
        n = len(items)
        return {
            "top1_pct": round(h1 * 100.0 / n, 4),
            "top5_pct": round(h5 * 100.0 / n, 4),
            "mean_target_prob_pct": round(float(np.mean(probs)), 4),
        }

    # ---------------------------------------------------------------- Stage 2: Baselines B0-B3 once
    print("[Stage 2/6] Evaluating baselines B0, B1, B2 (train & bg Procrustes), B3 (real text r=384)...", flush=True)
    ts = time.perf_counter()
    b0_lg = [forward_hooked(engine, it["oracle_emb"])[0] for it in heldout_items]
    b0_ms = (time.perf_counter() - ts) * 1000.0 / len(heldout_items)
    b0 = {**eval_logits_stats(b0_lg, heldout_items), "latency_ms_per_thought": round(b0_ms, 2)}

    def run_slot_list(slots: Sequence[np.ndarray]) -> Tuple[List[np.ndarray], float]:
        t_s = time.perf_counter()
        lgs = [
            forward_hooked(engine, np.concatenate([it["pfx_emb"], c[None, :], it["sfx_emb"]], axis=0))[0]
            for it, c in zip(heldout_items, slots)
        ]
        return lgs, (time.perf_counter() - t_s) * 1000.0 / len(heldout_items)

    b1_slots = []
    for it in heldout_items:
        r = it["q_sspj384"][:576]
        b1_slots.append((r / (np.linalg.norm(r) + 1e-8)) * np.float32(native_smol_norm))
    b1_lg, b1_ms = run_slot_list(b1_slots)
    b1 = {**eval_logits_stats(b1_lg, heldout_items), "latency_ms_per_thought": round(b1_ms, 2), "wire_bytes": 2304}

    def orth_procrustes(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        u, _, vt = np.linalg.svd(X.astype(np.float64).T @ Y.astype(np.float64), full_matrices=False)
        return (u @ vt).astype(np.float32)

    W_tr = orth_procrustes(
        np.stack([it["q_sspj384"] for it in train_items]),
        np.stack([it["s_unit"] for it in train_items]),
    )
    W_bg = orth_procrustes(Q_bg_san, S_bg_unit)
    b2_tr_slots = [((it["q_sspj384"] @ W_tr) / (np.linalg.norm(it["q_sspj384"] @ W_tr) + 1e-8)) * np.float32(native_smol_norm) for it in heldout_items]
    b2_bg_slots = [((it["q_sspj384"] @ W_bg) / (np.linalg.norm(it["q_sspj384"] @ W_bg) + 1e-8)) * np.float32(native_smol_norm) for it in heldout_items]
    b2_tr_lg, b2_tr_ms = run_slot_list(b2_tr_slots)
    b2_bg_lg, b2_bg_ms = run_slot_list(b2_bg_slots)
    b2_tr = {**eval_logits_stats(b2_tr_lg, heldout_items), "latency_ms_per_thought": round(b2_tr_ms, 2)}
    b2_bg = {**eval_logits_stats(b2_bg_lg, heldout_items), "latency_ms_per_thought": round(b2_bg_ms, 2)}

    b3_lg, b3_bytes, b3_exact = [], [], 0
    ts = time.perf_counter()
    for it in heldout_items:
        dec_word = all_words[int(np.argmax(Q_all_unit @ it["q_sspj384"]))]
        b3_exact += int(dec_word == it["subject"])
        wire = json.dumps({"premise": it["premise"], "subject": dec_word, "bridge": it["bridge"]}).encode("utf-8")
        b3_bytes.append(len(wire))
        ids = tok.encode(f"{it['premise']} {dec_word}{it['bridge']}")
        b3_lg.append(forward_hooked(engine, engine.embed_tokens[ids].astype(np.float32))[0])
    b3_ms = (time.perf_counter() - ts) * 1000.0 / len(heldout_items)
    b3 = {
        **eval_logits_stats(b3_lg, heldout_items),
        "exact_word_decode_pct": round(b3_exact * 100.0 / len(heldout_items), 4),
        "mean_wire_bytes": round(float(np.mean(b3_bytes)), 2),
        "latency_ms_per_thought": round(b3_ms, 2),
    }
    baselines = {
        "B0_direct_0hop_oracle": b0,
        "B1_raw_unaligned": b1,
        "B2_orth_procrustes_64train": b2_tr,
        "B2_orth_procrustes_background": b2_bg,
        "B3_text_cot_relay_r384": b3,
    }
    print(f"  B0={b0['top1_pct']}%/{b0['top5_pct']}%  B1={b1['top1_pct']}%  B2bg={b2_bg['top1_pct']}%  B3={b3['top1_pct']}% ({b3['mean_wire_bytes']}B)", flush=True)

    # ---------------------------------------------------------------- Stages 3-5: 5 seeds
    seeds: List[int] = list(split["seeds"])
    per_seed_reports: List[dict] = []
    per_item_dump: Dict[str, Any] = {"split_id": split["split_id"], "seeds": {}}

    # Accumulators across seeds (48 items in canonical sorted ID order)
    item_ids = [it["id"] for it in heldout_items]
    item_fams = [it["family"] for it in heldout_items]
    sub_fams = [id_to_item[sid]["family"] for sid in subset_ids]

    primary_effects = ["H1_delta_sym", "H2_delta_null", "H3_drop_slot", "H3_drop_ctrl", "H3_spec_diff", "H4_r_slot_29", "EXP_cross_family_sym"]
    seed_eff_means: Dict[str, List[float]] = {k: [] for k in primary_effects}
    item_eff_mat: Dict[str, List[List[float]]] = {k: [] for k in primary_effects}
    cond_seed_acc: Dict[str, Dict[str, List[float]]] = {
        c: {"top1_pct": [], "top5_pct": [], "mean_target_prob_pct": []}
        for c in ("gold", "donor", "zero", "gaussian_mean")
    }
    switch_rates: List[float] = []
    gold_beats_donor_rates: List[float] = []

    sub_dsym_seeds: List[float] = []
    sub_rslot_mat: List[List[List[float]]] = []   # [5][31][16]
    sub_rfinal_mat: List[List[List[float]]] = []  # [5][31][16]
    sub_ko_mat: List[List[List[float]]] = []      # [5][30][16]

    for sd_idx, sd in enumerate(seeds):
        check_runtime_guard(t0, f"seed_{sd}_start")
        ts_sd = time.perf_counter()
        print(f"[Stage 3-5/6] Seed {sd} ({sd_idx + 1}/5) — elapsed {ts_sd - t0:.1f}s", flush=True)

        br_seed = derive_stream_seed(sd, 101)
        rng_bg = derive_stream_rng(sd, 102)
        rng_tr = derive_stream_rng(sd, 103)

        bridge = ResidualSiLUBridge(W_proc, hidden_dim=384, seed=br_seed)
        n_bg = Q_bg_san32.shape[0]
        tau = np.float32(0.055)
        for ep_b in range(14):
            perm = rng_bg.permutation(n_bg)
            lr_b = 0.0045 * (0.90 ** ep_b)
            for s_i in range(0, n_bg, 256):
                idx_b = perm[s_i : s_i + 256]
                xb, yb = Q_bg_san32[idx_b], S_bg_u32[idx_b]
                pred_b, b_cache = bridge.forward(xb)
                logits_b = (pred_b @ yb.T) / tau
                logits_b -= np.max(logits_b, axis=1, keepdims=True)
                ex = np.exp(logits_b)
                pr = ex / np.sum(ex, axis=1, keepdims=True)
                bs = len(idx_b)
                pr[np.arange(bs), np.arange(bs)] -= np.float32(1.0)
                dy = (pr @ yb) / (tau * np.float32(bs)) - (np.float32(0.5 / bs) * yb)
                bridge.backward_and_step(dy, b_cache, lr=lr_b)

        relay = CrossFamily30LayerRelay(bridge, base_norm=native_smol_norm)
        epoch_nll: List[float] = []
        for ep in range(8):
            order = rng_tr.permutation(len(train_items))
            lr_ep = 0.025 * (0.86 ** ep)
            ep_losses = []
            for b_start in range(0, len(train_items), 6):
                batch_ids = order[b_start : b_start + 6]
                grads_acc = {k: np.zeros_like(getattr(relay, k)) for k in relay.names}
                for idx in batch_ids:
                    it = train_items[int(idx)]
                    c0, r_cache = relay.forward(it["q_sspj384"])
                    seq = np.concatenate([it["pfx_emb"], c0[None, :], it["sfx_emb"]], axis=0)
                    nll_val, p_out, d_seq = forward_and_backward_30layers(engine, seq, it["target_id"])
                    ep_losses.append(float(nll_val))
                    g_item = relay.grad_single(d_seq[it["s_pos"]], r_cache)
                    for k in relay.names:
                        grads_acc[k] += g_item[k] / float(len(batch_ids))
                relay.step_adamw(grads_acc, lr=lr_ep)
            epoch_nll.append(round(float(np.mean(ep_losses)), 6))
        print(f"  trained 8 ep: NLL {epoch_nll[0]:.3f} -> {epoch_nll[-1]:.3f} ({time.perf_counter() - ts_sd:.1f}s)", flush=True)

        # Compute held-out slots + latency
        t_sl = time.perf_counter()
        slots: Dict[str, np.ndarray] = {it["id"]: relay.forward(it["q_sspj384"])[0] for it in heldout_items}
        slot_enc_ms = (time.perf_counter() - t_sl) * 1000.0 / len(heldout_items)

        # Run behavioural conditions on all 48 held-out items
        def make_seq(it: dict, c: np.ndarray) -> np.ndarray:
            return np.concatenate([it["pfx_emb"], c[None, :], it["sfx_emb"]], axis=0)

        t_fwd = time.perf_counter()
        lp_gold: Dict[str, np.ndarray] = {}
        bounds_gold: Dict[str, Dict[int, np.ndarray]] = {}
        for it in heldout_items:
            iid = it["id"]
            cap = iid in subset_set
            lg, _, bnd = forward_hooked(engine, make_seq(it, slots[iid]), capture_boundaries=cap)
            lp_gold[iid] = log_softmax_f64(lg)
            if cap:
                bounds_gold[iid] = bnd
        fwd_ms = (time.perf_counter() - t_fwd) * 1000.0 / len(heldout_items)

        lp_donor: Dict[str, np.ndarray] = {}
        bounds_donor: Dict[str, Dict[int, np.ndarray]] = {}
        h4_l29_lp: Dict[str, np.ndarray] = {}
        lp_zero: Dict[str, np.ndarray] = {}
        lp_g1: Dict[str, np.ndarray] = {}
        lp_g2: Dict[str, np.ndarray] = {}
        lp_gold_mslot: Dict[str, np.ndarray] = {}
        lp_donor_mslot: Dict[str, np.ndarray] = {}
        lp_gold_mctrl: Dict[str, np.ndarray] = {}
        lp_donor_mctrl: Dict[str, np.ndarray] = {}
        lp_cross_donor: Dict[str, np.ndarray] = {}
        lp_cross_rev: Dict[str, np.ndarray] = {}

        zero_vec = np.zeros((engine.hidden_size,), dtype=np.float32)

        for idx, it in enumerate(heldout_items):
            iid = it["id"]
            pid = partner_map[iid]
            cid = cross_donor_map[iid]
            s_pos = it["s_pos"]
            seq_len = it["pfx_emb"].shape[0] + 1 + it["sfx_emb"].shape[0]
            m_slot = {l: [(seq_len - 1, s_pos)] for l in range(30)}
            m_ctrl = {l: [(seq_len - 1, s_pos // 2)] for l in range(30)}

            # Always capture l=29 for H4 (full 48 items); capture all 0..30 for circuit subset (16 items)
            if iid in subset_set:
                lg_d, _, bnd_d = forward_hooked(engine, make_seq(it, slots[pid]), capture_boundaries=True)
                bounds_donor[iid] = bnd_d
                h29_g = bounds_gold[iid][29]
                h29_d = bnd_d[29]
            else:
                lg_d, h29_d, _ = forward_hooked(engine, make_seq(it, slots[pid]), start_layer=0, end_layer=29)
                lg_d = forward_hooked(engine, h29_d, start_layer=29, end_layer=30)[0]
                _, h29_g, _ = forward_hooked(engine, make_seq(it, slots[iid]), start_layer=0, end_layer=29)
            lp_donor[iid] = log_softmax_f64(lg_d)

            # H4: patch donor run B_i at boundary l=29 slot position with gold h_29^A[s]
            h29_patch = h29_d.copy()
            h29_patch[s_pos] = h29_g[s_pos]
            h4_l29_lp[iid] = log_softmax_f64(forward_hooked(engine, h29_patch, start_layer=29, end_layer=30)[0])

            # Null slots: zero and 2 norm-matched Gaussians seeded by [20261222, idx, k]
            c_norm = float(np.linalg.norm(slots[iid]))
            z1 = np.random.default_rng([20261222, idx, 1]).standard_normal(engine.hidden_size).astype(np.float32)
            z2 = np.random.default_rng([20261222, idx, 2]).standard_normal(engine.hidden_size).astype(np.float32)
            g1 = z1 * np.float32(c_norm / (float(np.linalg.norm(z1)) + 1e-12))
            g2 = z2 * np.float32(c_norm / (float(np.linalg.norm(z2)) + 1e-12))
            lp_zero[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, zero_vec))[0])
            lp_g1[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, g1))[0])
            lp_g2[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, g2))[0])

            # Attention knockout M_slot & M_ctrl (both masks applied in both gold and donor runs)
            lp_gold_mslot[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, slots[iid]), attn_knockout=m_slot)[0])
            lp_donor_mslot[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, slots[pid]), attn_knockout=m_slot)[0])
            lp_gold_mctrl[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, slots[iid]), attn_knockout=m_ctrl)[0])
            lp_donor_mctrl[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, slots[pid]), attn_knockout=m_ctrl)[0])

            # Cross-family exploratory donor (both directions: prompt i w/ c_d and prompt d w/ c_i)
            lp_cross_donor[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, slots[cid]))[0])
            lp_cross_rev[iid] = log_softmax_f64(forward_hooked(engine, make_seq(id_to_item[cid], slots[iid]))[0])

        # Compute per-item metrics on all 48 held-out items
        eff_seed: Dict[str, List[float]] = {k: [] for k in primary_effects}
        switches = 0
        gold_gt_donor = 0
        per_item_rows = []
        for it in heldout_items:
            iid = it["id"]
            pid = partner_map[iid]
            cid = cross_donor_map[iid]
            yi = it["target_id"]
            yp = id_to_item[pid]["target_id"]
            yd = id_to_item[cid]["target_id"]

            d_sym = symmetric_swap_contrast(lp_gold[iid][yi], lp_donor[iid][yi], lp_gold[pid][yp], lp_donor[pid][yp])
            d_null = null_slot_contrast(lp_gold[iid][yi], lp_zero[iid][yi], lp_g1[iid][yi], lp_g2[iid][yi])
            d_sym_ms = symmetric_swap_contrast(lp_gold_mslot[iid][yi], lp_donor_mslot[iid][yi], lp_gold_mslot[pid][yp], lp_donor_mslot[pid][yp])
            d_sym_mc = symmetric_swap_contrast(lp_gold_mctrl[iid][yi], lp_donor_mctrl[iid][yi], lp_gold_mctrl[pid][yp], lp_donor_mctrl[pid][yp])
            dr_slot = d_sym - d_sym_ms
            dr_ctrl = d_sym - d_sym_mc
            spec_diff = dr_slot - dr_ctrl
            r29 = residual_patch_recovery(h4_l29_lp[iid][yi], lp_donor[iid][yi], lp_donor[iid][yp], h4_l29_lp[iid][yp])
            d_cross = symmetric_swap_contrast(lp_gold[iid][yi], lp_cross_donor[iid][yi], lp_gold[cid][yd], lp_cross_rev[iid][yd])

            eff_seed["H1_delta_sym"].append(d_sym)
            eff_seed["H2_delta_null"].append(d_null)
            eff_seed["H3_drop_slot"].append(dr_slot)
            eff_seed["H3_drop_ctrl"].append(dr_ctrl)
            eff_seed["H3_spec_diff"].append(spec_diff)
            eff_seed["H4_r_slot_29"].append(r29)
            eff_seed["EXP_cross_family_sym"].append(d_cross)

            top1_g = int(np.argmax(lp_gold[iid]))
            top1_d = int(np.argmax(lp_donor[iid]))
            switches += int(top1_g != top1_d)
            gold_gt_donor += int(lp_gold[iid][yi] > lp_gold[iid][yp])
            g_rank = int(np.sum(lp_gold[iid] > lp_gold[iid][yi])) + 1
            d_rank = int(np.sum(lp_gold[iid] > lp_gold[iid][yp])) + 1
            per_item_rows.append({
                "id": iid, "family": it["family"], "partner": pid,
                "L_gold_yi": round(float(lp_gold[iid][yi]), 5),
                "L_donor_yi": round(float(lp_donor[iid][yi]), 5),
                "L_zero_yi": round(float(lp_zero[iid][yi]), 5),
                "L_g1_yi": round(float(lp_g1[iid][yi]), 5),
                "L_g2_yi": round(float(lp_g2[iid][yi]), 5),
                "gold_rank": g_rank, "donor_rank": d_rank,
                "switched_top1": bool(top1_g != top1_d),
                "delta_sym": round(d_sym, 5),
                "delta_null": round(d_null, 5),
                "drop_slot": round(dr_slot, 5),
                "drop_ctrl": round(dr_ctrl, 5),
                "r_slot_29": round(r29, 5),
                "exp_cross_sym": round(d_cross, 5),
            })

        # Condition accuracies
        def cond_acc(lp_map: Dict[str, np.ndarray]) -> dict:
            h1 = h5 = 0; ps = []
            for it in heldout_items:
                lp = lp_map[it["id"]]
                top5 = np.argsort(lp)[-5:][::-1]
                h1 += int(int(top5[0]) == it["target_id"])
                h5 += int(it["target_id"] in top5)
                ps.append(math.exp(float(lp[it["target_id"]])) * 100.0)
            n = len(heldout_items)
            return {"top1_pct": round(h1 * 100.0 / n, 4), "top5_pct": round(h5 * 100.0 / n, 4), "mean_target_prob_pct": round(float(np.mean(ps)), 4)}

        cg, cd_, cz = cond_acc(lp_gold), cond_acc(lp_donor), cond_acc(lp_zero)
        c1, c2 = cond_acc(lp_g1), cond_acc(lp_g2)
        cgm = {k: round(0.5 * (c1[k] + c2[k]), 4) for k in ("top1_pct", "top5_pct", "mean_target_prob_pct")}
        for cname, cdict in (("gold", cg), ("donor", cd_), ("zero", cz), ("gaussian_mean", cgm)):
            for m in ("top1_pct", "top5_pct", "mean_target_prob_pct"):
                cond_seed_acc[cname][m].append(cdict[m])
        switch_rates.append(switches * 100.0 / len(heldout_items))
        gold_beats_donor_rates.append(gold_gt_donor * 100.0 / len(heldout_items))

        # Stage 5: Circuit subset profiles (16 items) — R_slot(0..30), R_final(0..30), single-layer KO(0..29)
        rs_seed: List[List[float]] = [[] for _ in range(31)]
        rf_seed: List[List[float]] = [[] for _ in range(31)]
        ko_seed: List[List[float]] = [[] for _ in range(30)]
        sub_dsym_items: List[float] = []
        for sid in subset_ids:
            it = id_to_item[sid]
            pid = partner_map[sid]
            yi = it["target_id"]
            yp = id_to_item[pid]["target_id"]
            s_pos = it["s_pos"]
            seq_len = it["pfx_emb"].shape[0] + 1 + it["sfx_emb"].shape[0]
            dsym_sub = symmetric_swap_contrast(lp_gold[sid][yi], lp_donor[sid][yi], lp_gold[pid][yp], lp_donor[pid][yp])
            sub_dsym_items.append(dsym_sub)

            bg_s = bounds_gold[sid]
            bd_s = bounds_donor[sid]
            for l in range(31):
                hs = bd_s[l].copy(); hs[s_pos] = bg_s[l][s_pos]
                hf = bd_s[l].copy(); hf[-1] = bg_s[l][-1]
                if l == 30:
                    lp_ps = log_softmax_f64(readout_logits(engine, hs[-1]))
                    lp_pf = log_softmax_f64(readout_logits(engine, hf[-1]))
                else:
                    lp_ps = log_softmax_f64(forward_hooked(engine, hs, start_layer=l, end_layer=30)[0])
                    lp_pf = log_softmax_f64(forward_hooked(engine, hf, start_layer=l, end_layer=30)[0])
                rs_seed[l].append(residual_patch_recovery(lp_ps[yi], lp_donor[sid][yi], lp_donor[sid][yp], lp_ps[yp]))
                rf_seed[l].append(residual_patch_recovery(lp_pf[yi], lp_donor[sid][yi], lp_donor[sid][yp], lp_pf[yp]))

            # Partner runs for subset single-layer KO: capture boundaries once & continue from layer l
            it_p = id_to_item[pid]
            seq_len_p = it_p["pfx_emb"].shape[0] + 1 + it_p["sfx_emb"].shape[0]
            sp_p = it_p["s_pos"]
            _, _, bounds_pg = forward_hooked(engine, make_seq(it_p, slots[pid]), capture_boundaries=True)
            _, _, bounds_pd = forward_hooked(engine, make_seq(it_p, slots[sid]), capture_boundaries=True)
            for l in range(30):
                ko_i = {l: [(seq_len - 1, s_pos)]}
                ko_p = {l: [(seq_len_p - 1, sp_p)]}
                l_g_i = log_softmax_f64(forward_hooked(engine, bg_s[l], start_layer=l, end_layer=30, attn_knockout=ko_i)[0])[yi]
                l_d_i = log_softmax_f64(forward_hooked(engine, bd_s[l], start_layer=l, end_layer=30, attn_knockout=ko_i)[0])[yi]
                l_g_p = log_softmax_f64(forward_hooked(engine, bounds_pg[l], start_layer=l, end_layer=30, attn_knockout=ko_p)[0])[yp]
                l_d_p = log_softmax_f64(forward_hooked(engine, bounds_pd[l], start_layer=l, end_layer=30, attn_knockout=ko_p)[0])[yp]
                ko_seed[l].append(dsym_sub - symmetric_swap_contrast(l_g_i, l_d_i, l_g_p, l_d_p))

        sub_dsym_mean = float(np.mean(sub_dsym_items))
        sub_dsym_seeds.append(sub_dsym_mean)
        sub_rslot_mat.append(rs_seed)
        sub_rfinal_mat.append(rf_seed)
        sub_ko_mat.append(ko_seed)

        for k in primary_effects:
            seed_eff_means[k].append(float(np.mean(eff_seed[k])))
            item_eff_mat[k].append(eff_seed[k])

        per_seed_reports.append({
            "seed": sd,
            "rng_seeds": {"bridge_init": br_seed, "bg_order_stream": [sd, 102], "relay_order_stream": [sd, 103]},
            "training_epoch_nll": epoch_nll,
            "latency_ms_per_thought": round(slot_enc_ms + fwd_ms, 2),
            "conditions": {"gold": cg, "donor": cd_, "zero": cz, "gaussian_1": c1, "gaussian_2": c2, "gaussian_mean": cgm},
            "answer_switch_rate_pct": round(switches * 100.0 / len(heldout_items), 4),
            "gold_beats_donor_rank_pct": round(gold_gt_donor * 100.0 / len(heldout_items), 4),
            "effect_means": {k: round(float(np.mean(eff_seed[k])), 6) for k in primary_effects},
            "subset_delta_sym_mean": round(sub_dsym_mean, 6),
            "seed_wall_seconds": round(time.perf_counter() - ts_sd, 2),
        })
        per_item_dump["seeds"][str(sd)] = per_item_rows
        print(
            f"  seed {sd} done ({per_seed_reports[-1]['seed_wall_seconds']}s): "
            f"gold={cg['top1_pct']:.1f}%/{cg['top5_pct']:.1f}% "
            f"H1={per_seed_reports[-1]['effect_means']['H1_delta_sym']:+.3f} "
            f"H2={per_seed_reports[-1]['effect_means']['H2_delta_null']:+.3f} "
            f"H3={per_seed_reports[-1]['effect_means']['H3_drop_slot']:+.3f} "
            f"H4={per_seed_reports[-1]['effect_means']['H4_r_slot_29']:+.3f}",
            flush=True,
        )

    # ---------------------------------------------------------------- Stage 6: Aggregate & Decide
    print("[Stage 6/6] Aggregating statistics, Holm correction, circuit profiles & writing artifacts...", flush=True)
    aggregates: Dict[str, Any] = {}
    raw_sf_ps: Dict[str, float] = {}
    effect_index_map = {k: i for i, k in enumerate(primary_effects)}
    hyp_index_map = {"H1_delta_sym": 0, "H2_delta_null": 1, "H3_drop_slot": 2, "H4_r_slot_29": 3}

    for k in primary_effects:
        s_means = seed_eff_means[k]
        s_ci = student_t_ci95(s_means)
        item_avg = np.mean(np.asarray(item_eff_mat[k], dtype=np.float64), axis=0).tolist()
        b_ci = stratified_bootstrap_ci95(item_avg, item_fams, effect_index=effect_index_map[k], n_resamples=10_000)
        fam_means = {f: round(float(np.mean([v for v, fm in zip(item_avg, item_fams) if fm == f])), 6) for f in FAMILY_ORDER}
        entry: Dict[str, Any] = {
            "seed_means": [round(float(x), 6) for x in s_means],
            "seed_t_ci95": s_ci,
            "item_mean": round(float(np.mean(item_avg)), 6),
            "item_bootstrap_ci95": b_ci,
            "per_family_means": fam_means,
            "positive_seeds": int(sum(1 for x in s_means if x > 0.0)),
        }
        if k in hyp_index_map:
            sf = sign_flip_pvalue(item_avg, hypothesis_index=hyp_index_map[k], n_draws=20_000)
            entry["sign_flip"] = sf
            raw_sf_ps[k] = sf["p_value"]
        elif k == "H3_spec_diff":
            entry["sign_flip_descriptive"] = sign_flip_pvalue(item_avg, hypothesis_index=10, n_draws=20_000)
        elif k == "EXP_cross_family_sym":
            entry["exploratory_only"] = True
        aggregates[k] = entry

    holm_keys = ["H1_delta_sym", "H2_delta_null", "H3_drop_slot", "H4_r_slot_29"]
    holm_ps = holm_adjust([raw_sf_ps[k] for k in holm_keys])
    for k, hp in zip(holm_keys, holm_ps):
        aggregates[k]["holm_p_value"] = round(hp, 6)

    thr = split["confirmatory_thresholds_nats"]
    h1_dec = evaluate_decision_rule(seed_eff_means["H1_delta_sym"], aggregates["H1_delta_sym"]["seed_t_ci95"], aggregates["H1_delta_sym"]["item_bootstrap_ci95"], thr["H1"], aggregates["H1_delta_sym"]["holm_p_value"])
    h2_dec = evaluate_decision_rule(seed_eff_means["H2_delta_null"], aggregates["H2_delta_null"]["seed_t_ci95"], aggregates["H2_delta_null"]["item_bootstrap_ci95"], thr["H2"], aggregates["H2_delta_null"]["holm_p_value"])
    h3_prim = evaluate_decision_rule(seed_eff_means["H3_drop_slot"], aggregates["H3_drop_slot"]["seed_t_ci95"], aggregates["H3_drop_slot"]["item_bootstrap_ci95"], thr["H3"], aggregates["H3_drop_slot"]["holm_p_value"])
    h3_spec_ok = (
        aggregates["H3_spec_diff"]["seed_t_ci95"]["low"] > 0.0
        and aggregates["H3_spec_diff"]["item_bootstrap_ci95"]["low"] > 0.0
        and aggregates["H3_spec_diff"]["positive_seeds"] >= 4
    )
    h3_failed = list(h3_prim["failed_criteria"])
    if not h3_spec_ok:
        h3_failed.append("co_primary_slot_specificity_diff")
    h3_dec = {
        **h3_prim,
        "co_primary_specificity_ok": bool(h3_spec_ok),
        "supported": bool(h3_prim["supported"] and h3_spec_ok),
        "failed_criteria": h3_failed,
    }
    h4_dec = evaluate_decision_rule(seed_eff_means["H4_r_slot_29"], aggregates["H4_r_slot_29"]["seed_t_ci95"], aggregates["H4_r_slot_29"]["item_bootstrap_ci95"], thr["H4"], aggregates["H4_r_slot_29"]["holm_p_value"])
    hypotheses = {"H1": h1_dec, "H2": h2_dec, "H3": h3_dec, "H4": h4_dec}

    # Exploratory circuit subset aggregation + Holm across layers within each curve
    sub_denom = float(np.mean(sub_dsym_seeds))
    def agg_layer_curve(mat_5_L_16: List[List[List[float]]], base_eff_idx: int, base_hyp_idx: int) -> List[dict]:
        arr = np.asarray(mat_5_L_16, dtype=np.float64)  # [5, L, 16]
        n_layers = arr.shape[1]
        raw_ps = []
        rows = []
        for l in range(n_layers):
            s_means = arr[:, l, :].mean(axis=1).tolist()
            item_avg = arr[:, l, :].mean(axis=0).tolist()
            sci = student_t_ci95(s_means)
            bci = stratified_bootstrap_ci95(item_avg, sub_fams, effect_index=base_eff_idx + l, n_resamples=10_000)
            sf = sign_flip_pvalue(item_avg, hypothesis_index=base_hyp_idx + l, n_draws=20_000)
            raw_ps.append(sf["p_value"])
            norm_val = None if abs(sub_denom) < 1e-9 else round(sci["mean"] / sub_denom, 6)
            rows.append({"layer": l, "seed_t_ci95": sci, "item_bootstrap_ci95": bci, "normalized_by_subset_delta_sym": norm_val, "raw_sign_flip_p": sf["p_value"]})
        hps = holm_adjust(raw_ps)
        for r, hp in zip(rows, hps):
            r["exploratory_holm_p_across_layers"] = round(hp, 6)
        return rows

    exploratory_profiles = {
        "subset_size": len(subset_ids),
        "subset_ids": subset_ids,
        "subset_delta_sym_seed_t_ci95": student_t_ci95(sub_dsym_seeds),
        "note": "Exploratory layerwise profiles only; Holm-adjusted within each curve across layers. H4 (l=29 on all 48 items) is the only confirmatory layer test.",
        "R_slot_layers_0_to_30": agg_layer_curve(sub_rslot_mat, 100, 100),
        "R_final_layers_0_to_30": agg_layer_curve(sub_rfinal_mat, 200, 200),
        "single_layer_ko_drop_0_to_29": agg_layer_curve(sub_ko_mat, 300, 300),
    }

    cond_summary = {
        cname: {m: student_t_ci95(vals) for m, vals in mdict.items()}
        for cname, mdict in cond_seed_acc.items()
    }
    cond_summary["answer_switch_rate_pct"] = student_t_ci95(switch_rates)
    cond_summary["gold_beats_donor_rank_pct"] = student_t_ci95(gold_beats_donor_rates)

    per_item_path = BENCH_DIR / "causal_relay_audit_per_item.json"
    per_item_sha = write_strict_json(per_item_path, per_item_dump)

    report = {
        "schema": "causal-relay-audit/1.0",
        "study_id": "CAUSAL-RELAY-01",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "internal_self_reported",
        "protocol": {
            "spec_path": "docs/superpowers/specs/2026-12-22-causal-relay-audit-design.md",
            "seeds": seeds,
            "rng_stream_ids": split["rng_stream_ids"],
            "thresholds_nats": thr,
            "decision_rule": "threshold met AND seed-t 95% CI > 0 AND stratified item bootstrap 95% CI > 0 AND >=4/5 seeds positive AND Holm-adjusted sign-flip p < 0.05 (plus H3 co-primary specificity diff CIs > 0 and >=4/5 seeds positive)",
            "bootstrap_resamples": 10000,
            "sign_flip_draws": 20000,
        },
        "source_pins": pins,
        "environment": {
            "os": f"{platform.system()} ({platform.release()})",
            "cpu": platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "mem_mb": read_mem_info(),
        },
        "split": {
            "split_id": split["split_id"],
            "canonical_sha256": canon_sha,
            "background_row_count": len(bg_rows),
            "native_smollm2_median_norm": round(native_smol_norm, 6),
            **split_summary,
        },
        "baselines": baselines,
        "condition_summary_5seed": cond_summary,
        "per_seed": per_seed_reports,
        "aggregates": aggregates,
        "hypotheses": hypotheses,
        "manipulation_checks": manip,
        "exploratory_profiles": exploratory_profiles,
        "limitations": [
            "Static Qwen2.5-0.5B token-embedding sender only; NO Qwen transformer forward pass or contextual hidden state is computed.",
            "48 one-token held-out items across four hand-curated relation families with the same templates in train and held-out (lexical disjointness only, not unseen relation types).",
            "One model pair (Qwen2.5-0.5B embeddings -> SmolLM2-135M), one Android ARM64 CPU machine, 5 seeds; synthetic tasks.",
            "Attention knockout can be off-distribution; residual patching tests necessity/sufficiency for the probed path, not an exclusive or complete circuit.",
            "One fixed within-family pairing; cross-family swap and layerwise curves are exploratory only.",
            "Internal self-reported evidence; external independent reproductions: 0.",
        ],
        "artifacts": {
            "command": "python3 bench/run_causal_relay_audit.py",
            "per_item_path": "bench/causal_relay_audit_per_item.json",
            "per_item_sha256": per_item_sha,
            "figure_path": "assets/causal_relay_audit.png",
        },
    }

    fig_path = ASSETS_DIR / "causal_relay_audit.png"
    report["artifacts"]["figure_sha256"] = render_audit_chart(report, fig_path)
    rep_path = BENCH_DIR / "causal_relay_audit_report.json"
    rep_sha = write_strict_json(rep_path, report)

    print(json.dumps({
        "done": True,
        "runtime_seconds": report["runtime_seconds"],
        "report_sha256": rep_sha,
        "per_item_sha256": per_item_sha,
        "figure_sha256": report["artifacts"]["figure_sha256"],
        "hypotheses": {k: {"supported": v["supported"], "mean": aggregates[mk]["seed_t_ci95"]["mean"], "failed": v["failed_criteria"]}
                       for k, mk in (("H1", "H1_delta_sym"), ("H2", "H2_delta_null"), ("H3", "H3_drop_slot"), ("H4", "H4_r_slot_29"))
                       for v in [hypotheses[k]]},
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
