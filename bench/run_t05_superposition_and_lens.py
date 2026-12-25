#!/usr/bin/env python3
"""Deliverables 2 & 3 Runner:
  - Part A: Real 30-Layer Mechanistic Interpretability `Logit Lens` Waterfall (`L0..L29`)
    & Non-Negative Concept Mixture Decomposition (`neuralese_sdk.lens`) on `Qwen2.5-0.5B -> SmolLM2-135M`.
  - Part B: `NeuraleseBench v2` Task `T05` — Multi-Concept Epistemic Superposition Relay
    (5 seeds `3001..3005`, Student-t 95% CI, matched 1-pass compute vs `B1`, `B2`, `B3-Top1`,
    `B3-Top2-1Pass` `"<w1> or <w2>"` text prompt, and `2x`-compute `B0` 2-pass text ensemble).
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
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"
SPLITS_DIR = BENCH_DIR / "splits"
RESULTS_DIR = BENCH_DIR / "results"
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

SDK_PY = _sibling_repo("NEURALESE_SDK_DIR", "neuralese-sdk", "https://github.com/song-nguyet/neuralese-sdk.git") / "python"
JKO_PY = _sibling_repo("NEURALESE_JKO_DIR", "jko-neuralese", "https://github.com/song-nguyet/jko-neuralese.git") / "python"
for p in (SDK_PY, JKO_PY):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from neuralese_sdk.lens import decompose_concept_mixture, trace_layer_trajectory  # noqa: E402
from full_30layer_latent_cot_benchmark import (  # noqa: E402
    ExactBPETokenizer,
    SmolLM2Full30LayerEngine,
    ensure_cached,
    softmax_f64,
)
from train_cross_family_safetensors_bridge import (  # noqa: E402
    CACHE_DIR as BRIDGE_CACHE_DIR,
    ResidualSiLUBridge,
    l2_norm,
    ridge_warmstart,
)
from train_qwen_to_smollm2_30layer_relay import CrossFamily30LayerRelay  # noqa: E402
from train_smollm2_30layer_latent_cot import backward_rmsnorm, rotate_half  # noqa: E402

T_CRIT_DF4 = 2.7764451051977987

# 18 Training Superposition Mixtures (100% built from TRAIN_TASKS concepts — zero overlap with held-out!)
TRAIN_SUPERPOSITIONS: List[Tuple[str, str, str, float, str, str, str]] = [
    ("Hot is to cold, and day is to night, so", "fast", "dark", 0.60, " is to", " slow", " light"),
    ("Hot is to cold, and day is to night, so", "black", "true", 0.55, " is to", " white", " false"),
    ("Hot is to cold, and day is to night, so", "left", "first", 0.65, " is to", " right", " last"),
    ("Hot is to cold, and day is to night, so", "early", "hard", 0.50, " is to", " late", " soft"),
    ("Hot is to cold, and day is to night, so", "open", "start", 0.60, " is to", " closed", " stop"),
    ("Hot is to cold, and day is to night, so", "love", "send", 0.55, " is to", " hate", " receive"),
    ("Hot is to cold, and day is to night, so", "push", "read", 0.65, " is to", " pull", " write"),
    ("Hot is to cold, and day is to night, so", "small", "short", 0.50, " is to", " large", " long"),
    ("Hot is to cold, and day is to night, so", "question", "cause", 0.60, " is to", " answer", " effect"),
    ("Hot is to cold, and day is to night, so", "cause", "source", 0.55, " is to", " effect", " target"),
    ("Spain is to Madrid, and Italy is to Rome, so", "England", "China", 0.60, " is to", " London", " Beijing"),
    ("Spain is to Madrid, and Italy is to Rome, so", "China", "England", 0.65, " is to", " Beijing", " London"),
    ("Hot is to cold, and day is to night, so", "fast", "open", 0.50, " is to", " slow", " closed"),
    ("Hot is to cold, and day is to night, so", "dark", "hard", 0.60, " is to", " light", " soft"),
    ("Hot is to cold, and day is to night, so", "small", "early", 0.55, " is to", " large", " late"),
    ("Hot is to cold, and day is to night, so", "start", "push", 0.60, " is to", " stop", " pull"),
    ("Hot is to cold, and day is to night, so", "true", "first", 0.50, " is to", " false", " last"),
    ("Hot is to cold, and day is to night, so", "read", "send", 0.65, " is to", " write", " receive"),
]

# 16 Strictly Held-Out UNSEEN Superposition Tasks (`superposition-16-heldout-v1`, 100% disjoint subjects & targets!)
UNSEEN_SUPERPOSITIONS: List[Tuple[str, str, str, float, str, str, str]] = [
    ("Hot is to cold, and day is to night, so", "north", "east", 0.60, " is to", " south", " west"),
    ("Hot is to cold, and day is to night, so", "east", "north", 0.65, " is to", " west", " south"),
    ("Hot is to cold, and day is to night, so", "north", "summer", 0.55, " is to", " south", " winter"),
    ("Hot is to cold, and day is to night, so", "east", "rich", 0.60, " is to", " west", " poor"),
    ("Hot is to cold, and day is to night, so", "summer", "input", 0.50, " is to", " winter", " output"),
    ("Hot is to cold, and day is to night, so", "rich", "young", 0.60, " is to", " poor", " old"),
    ("Hot is to cold, and day is to night, so", "input", "north", 0.55, " is to", " output", " south"),
    ("Hot is to cold, and day is to night, so", "young", "summer", 0.65, " is to", " old", " winter"),
    ("King is to queen, and uncle is to aunt, so", "brother", "king", 0.60, " is to", " sister", " queen"),
    ("Boy is to girl, and husband is to wife, so", "king", "brother", 0.55, " is to", " queen", " sister"),
    ("King is to prince, and mother is to daughter, so", "parent", "brother", 0.50, " is to", " child", " sister"),
    ("King is to queen, and uncle is to aunt, so", "brother", "parent", 0.60, " is to", " sister", " child"),
    ("Spain is to Madrid, and Italy is to Rome, so", "France", "Germany", 0.60, " is to", " Paris", " Berlin"),
    ("Spain is to Madrid, and Italy is to Rome, so", "Germany", "Russia", 0.55, " is to", " Berlin", " Moscow"),
    ("Spain is to Madrid, and Italy is to Rome, so", "France", "Russia", 0.50, " is to", " Paris", " Moscow"),
    ("Spain is to Madrid, and Italy is to Rome, so", "Russia", "France", 0.65, " is to", " Moscow", " Paris"),
]


def canonical_json_sha256(obj: dict) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def mean_ci95_any(vals: List[float], pct_clamp: bool = False) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    half = T_CRIT_DF4 * sd / math.sqrt(max(1, len(arr)))
    lo, hi = m - half, m + half
    if pct_clamp:
        lo, hi = max(0.0, lo), min(100.0, hi)
    return {"mean": round(m, 4), "std": round(sd, 4), "low": round(lo, 4), "high": round(hi, 4)}


def forward_30layers_with_states_and_soft_kl_backward(
    engine: SmolLM2Full30LayerEngine,
    embeds: np.ndarray,
    target_dist: np.ndarray | None = None,
    capture_layers: Tuple[int, ...] = (),
) -> Tuple[np.ndarray, float, np.ndarray | None, Dict[int, np.ndarray]]:
    """Runs all 30 layers of SmolLM2-135M, optionally capturing last-token hidden states at
    `capture_layers` for Logit Lens AND running exact analytical KL backward when `target_dist` is given.
    """
    h = embeds.astype(np.float32).copy()
    seq_len = h.shape[0]
    causal_mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float32), k=1)
    scale = np.float32(1.0 / math.sqrt(engine.head_dim))
    cos = engine.cos_cache[:seq_len, None, :]
    sin = engine.sin_cache[:seq_len, None, :]

    captured: Dict[int, np.ndarray] = {}
    caches = []
    for l_idx, lw in enumerate(engine.layers):
        h_in = h
        xn = engine._rmsnorm(h_in, lw["in_norm"], engine.eps)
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
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)

        ctx = probs @ vt
        attn_flat = np.transpose(ctx, (1, 0, 2)).reshape(seq_len, engine.hidden_size)
        h_mid = h_in + (attn_flat @ lw["o"].T)

        mn = engine._rmsnorm(h_mid, lw["post_norm"], engine.eps)
        gate = mn @ lw["gate"].T
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(gate, -20.0, 20.0)))
        silu = gate * sig
        up = mn @ lw["up"].T
        inter = silu * up
        h = h_mid + (inter @ lw["down"].T)

        if l_idx in capture_layers:
            captured[l_idx] = h[-1].copy()
        if target_dist is not None:
            caches.append((h_in, qt, kt, vt, probs, h_mid, gate, sig, silu, up))

    h_last = h[-1:]
    h_norm = engine._rmsnorm(h_last, engine.final_norm, engine.eps)[0]
    logits = engine.embed_tokens @ h_norm
    p = softmax_f64(logits)

    if target_dist is None:
        return p, 0.0, None, captured

    # Exact KL(target_dist || p) in bits and d(CE)/d(logits) = p - target_dist
    mask_pos = target_dist > 1e-15
    kl_bits = float(np.sum(target_dist[mask_pos] * np.log2(target_dist[mask_pos] / np.maximum(1e-15, p[mask_pos]))))

    dlogits = (p - target_dist).astype(np.float32)
    dh_norm = dlogits @ engine.embed_tokens
    dh = np.zeros_like(h, dtype=np.float32)
    dh[-1:] = backward_rmsnorm(dh_norm[None, :], h_last, engine.final_norm, engine.eps)

    for l_idx in range(engine.num_layers - 1, -1, -1):
        lw = engine.layers[l_idx]
        h_in, qt, kt, vt, probs, h_mid, gate, sig, silu, up = caches[l_idx]
        d_inter = dh @ lw["down"]
        d_up = d_inter * silu
        d_silu = d_inter * up
        d_gate = d_silu * (sig * (np.float32(1.0) + gate * (np.float32(1.0) - sig)))
        d_mn = (d_gate @ lw["gate"]) + (d_up @ lw["up"])
        dh_mid = dh + backward_rmsnorm(d_mn, h_mid, lw["post_norm"], engine.eps)

        d_attn_flat = dh_mid @ lw["o"]
        d_ctx = np.transpose(d_attn_flat.reshape(seq_len, engine.num_heads, engine.head_dim), (1, 0, 2))
        d_probs = d_ctx @ np.transpose(vt, (0, 2, 1))
        d_vt = np.transpose(probs, (0, 2, 1)) @ d_ctx

        d_scores = (probs * (d_probs - np.sum(d_probs * probs, axis=-1, keepdims=True))) * scale
        d_qt = d_scores @ np.transpose(kt, (0, 2, 1))
        d_kt = np.transpose(qt, (0, 2, 1)) @ d_scores

        d_q_rope = np.transpose(d_qt, (1, 0, 2))
        d_k_rep = np.transpose(d_kt, (2, 0, 1))
        d_v_rep = np.transpose(d_vt, (1, 0, 2))

        d_k_rope = d_k_rep.reshape(seq_len, engine.num_kv_heads, engine.kv_groups, engine.head_dim).sum(axis=2)
        d_v_raw = d_v_rep.reshape(seq_len, engine.num_kv_heads, engine.kv_groups, engine.head_dim).sum(axis=2)

        d_q_raw = d_q_rope * cos - rotate_half(d_q_rope) * sin
        d_k_raw = d_k_rope * cos - rotate_half(d_k_rope) * sin

        d_xn = (
            (d_q_raw.reshape(seq_len, engine.hidden_size) @ lw["q"])
            + (d_k_raw.reshape(seq_len, engine.num_kv_heads * engine.head_dim) @ lw["k"])
            + (d_v_raw.reshape(seq_len, engine.num_kv_heads * engine.head_dim) @ lw["v"])
        )
        dh = dh_mid + backward_rmsnorm(d_xn, h_in, lw["in_norm"], engine.eps)

    return p, kl_bits, dh, captured


def freeze_t05_split() -> Tuple[Path, str]:
    obj = {
        "schema": 1,
        "split_id": "superposition-16-heldout-v1",
        "claim": "C19",
        "task_family": "superposition-relay",
        "frozen_on": "2026-12-16",
        "frozen_before": "no further tuning on these 16 multi-hypothesis items",
        "tasks": [
            {
                "id": f"S{idx + 1:02d}",
                "premise": pfx,
                "concept_1": c1,
                "concept_2": c2,
                "alpha_1": alpha,
                "bridge": sfx,
                "target_1": t1,
                "target_2": t2,
            }
            for idx, (pfx, c1, c2, alpha, sfx, t1, t2) in enumerate(UNSEEN_SUPERPOSITIONS)
        ],
    }
    sp_path = SPLITS_DIR / "superposition_16_v1.json"
    sp_path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = []
    out_sha = ""
    for sp in sorted(SPLITS_DIR.glob("*.json")):
        d = json.loads(sp.read_text(encoding="utf-8"))
        sh = canonical_json_sha256(d)
        if d["split_id"] == "superposition-16-heldout-v1":
            out_sha = sh
        lines.append(f"{sh}  {sp.name}")
    (SPLITS_DIR / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sp_path, out_sha


def kl_div_bits(p_star: np.ndarray, p_hat: np.ndarray) -> float:
    m = p_star > 1e-15
    return float(np.sum(p_star[m] * np.log2(p_star[m] / np.maximum(1e-15, p_hat[m]))))


def render_t05_and_lens_chart(rep: dict, lens_trace: dict, out_png: Path) -> None:
    W, H = 1440, 800
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    f_h1 = ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", 23)
    f_h2 = ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", 16)
    f_m = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 13)

    d.text(
        (28, 16),
        "T05 SUPERPOSITION RELAY (5-SEED 95% CI) & 30-LAYER HUMAN-READABLE LOGIT LENS",
        fill=(238, 244, 255),
        font=f_h1,
    )
    d.text(
        (28, 46),
        "Testing Multi-Hypothesis Epistemic Mixtures (q_mix = alpha*q1 + (1-alpha)*q2) at Matched 1-Pass Compute vs. Text-CoT",
        fill=(143, 165, 212),
        font=f_m,
    )

    # Panel 1: T05 Dual-Target Top-5 Simultaneous Recall (%) at Matched 1-Pass Compute
    d.rounded_rectangle([24, 78, 708, 430], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 92), "1. T05 Dual-Target Simultaneous Top-5 Recall (16 Unseen Mixtures)", fill=(52, 211, 153), font=f_h2)
    bs = rep["baselines"]
    tr = rep["trained_superposition_relay_5seed"]
    p1_bars = [
        ("B1 Raw Mixture (1 pass)", bs["B1_raw_mixture_1pass"]["dual_top5_recall_pct"], bs["B1_raw_mixture_1pass"]["kl_bits"], (248, 113, 113)),
        ("B3-Top1 Greedy 1-Word Text (1p)", bs["B3_top1_greedy_text_1pass"]["dual_top5_recall_pct"], bs["B3_top1_greedy_text_1pass"]["kl_bits"], (251, 191, 36)),
        ("B2 Orth-Procrustes Mixture (1p)", bs["B2_orth_procrustes_mixture_1pass"]["dual_top5_recall_pct"], bs["B2_orth_procrustes_mixture_1pass"]["kl_bits"], (167, 139, 250)),
        ("B3-Top2 '<w1> or <w2>' Text (1p)", bs["B3_top2_or_prompt_1pass"]["dual_top5_recall_pct"], bs["B3_top2_or_prompt_1pass"]["kl_bits"], (56, 189, 248)),
        ("Trained Continuous Slot (5-Seed)", tr["dual_top5_recall_pct"]["mean"], tr["kl_bits"]["mean"], (52, 211, 153)),
    ]
    for i, (lbl, dual, klv, col) in enumerate(p1_bars):
        y = 128 + i * 56
        d.text((42, y), f"{lbl:<32} Dual-Top5: {dual:5.1f}% | KL: {klv:4.2f}b", fill=(224, 235, 255), font=f_m)
        bw = int((dual / 100.0) * 610)
        d.rounded_rectangle([42, y + 20, 42 + max(6, bw), y + 38], radius=5, fill=col)
    ci_d = tr["dual_top5_recall_pct"]
    d.text((42, 408), f"5-Seed Dual-Top5 95% CI: [{ci_d['low']:.1f}%, {ci_d['high']:.1f}%] | 2x-Pass B0 Ceiling: {bs['B0_2pass_text_ensemble_2x_compute']['dual_top5_recall_pct']:.1f}%", fill=(251, 191, 36), font=f_m)

    # Panel 2: KL(p* || p_hat) Divergence Comparison (Lower = Better Calibration!)
    d.rounded_rectangle([732, 78, 1416, 430], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((750, 92), "2. Posterior Distribution KL(p* || p_hat) in Bits (Lower = Better!)", fill=(56, 189, 248), font=f_h2)
    max_kl = max(4.0, max(r[2] for r in p1_bars) * 1.05)
    for i, (lbl, _, klv, col) in enumerate(p1_bars):
        y = 128 + i * 56
        d.text((750, y), f"{lbl:<32} KL = {klv:5.3f} bits", fill=(224, 235, 255), font=f_m)
        bw = int(min(1.0, klv / max_kl) * 610)
        d.rounded_rectangle([750, y + 20, 750 + max(6, bw), y + 38], radius=5, fill=col)
    d.text((750, 408), f"2x-Compute B0 2-Pass Text Ensemble KL = {bs['B0_2pass_text_ensemble_2x_compute']['kl_bits']:.3f} bits (costs 2x forward FLOPs)", fill=(143, 165, 212), font=f_m)

    # Panel 3: 30-Layer Human-Readable Logit Lens Waterfall (0.60*France + 0.40*Germany -> Paris + Berlin!)
    d.rounded_rectangle([24, 448, 860, 778], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 462), "3. 30-Layer SmolLM2 Logit Lens Waterfall (Mixture: 0.60*France + 0.40*Germany)", fill=(167, 139, 250), font=f_h2)
    wf = lens_trace["superposition_france_germany"]["layer_waterfall"]
    for idx, row in enumerate(wf[:8]):
        y = 496 + idx * 34
        top_str = ", ".join([f"{t['token'].strip() or '?'}({t['prob_pct']:.1f}%)" for t in row["top_k"][:3]])
        d.text((42, y), f"L{row['layer']:02d} | H={row['entropy_bits']:5.2f}b | {top_str[:68]}", fill=(224, 235, 255), font=f_m)

    # Panel 4: Concept Mixture Decoder & NTP v0.2 HMAC-SHA-256 Summary
    d.rounded_rectangle([884, 448, 1416, 778], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((902, 462), "4. Sender Mixture Lens & NTP v0.2 (76B)", fill=(52, 211, 153), font=f_h2)
    decomp = lens_trace["superposition_france_germany"]["sender_mixture_decomposition"]
    lines4 = [
        f"• Input Superposition : 0.60*France + 0.40*Germany",
        f"• Explained Energy    : {decomp['explained_energy_pct']:.2f}%",
    ]
    for c in decomp["components"][:3]:
        lines4.append(f"  - '{c['word']}': share {c['mixture_share_pct']:.1f}% (cos {c['direct_cosine']:.3f})")
    lines4.extend([
        "• NTP Frame v0.2      : 76 Bytes (0x03)",
        "• Auth Tag            : HMAC-SHA-256-128",
        "• Replay Window       : 64-pkt Sliding Bitmap",
        "• Key ID & Basis Hash : kid=1, SHA-256[0..8]",
    ])
    for idx, ln in enumerate(lines4):
        d.text((902, 498 + idx * 29), ln, fill=(224, 235, 255), font=f_m)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG", optimize=True)


def main() -> int:
    t0_all = time.perf_counter()
    tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    engine = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))

    with open(os.path.join(BRIDGE_CACHE_DIR, "matched3_16384.json"), "r", encoding="utf-8") as f:
        matched = json.load(f)
    qwen_all = np.load(os.path.join(BRIDGE_CACHE_DIR, "qwen25_05b_emb_16384.npy"))
    smol_all = np.load(os.path.join(BRIDGE_CACHE_DIR, "smollm2_135m_emb_16384.npy"))

    sp_path, sp_sha = freeze_t05_split()
    print(f"[1/4] Frozen superposition-16-heldout-v1 SHA-256 = {sp_sha}", flush=True)

    word_to_qs = {m[0]: (m[1], m[3]) for m in matched}
    holdout_words = set()
    for _, c1, c2, _, _, y1, y2 in UNSEEN_SUPERPOSITIONS:
        holdout_words.update([c1.strip(), c2.strip(), y1.strip(), y2.strip()])

    bg_rows = [m for m in matched if m[0] not in holdout_words]
    Q_bg_unit = l2_norm(qwen_all[[m[1] for m in bg_rows]].astype(np.float64))
    S_bg_raw = smol_all[[m[3] for m in bg_rows]].astype(np.float64)
    S_bg_unit = l2_norm(S_bg_raw)
    native_smol_norm = float(np.median(np.linalg.norm(S_bg_raw, axis=1)))

    _, _, vt_q = np.linalg.svd(Q_bg_unit - Q_bg_unit.mean(axis=0, keepdims=True), full_matrices=False)
    V_384 = vt_q[:384].T.astype(np.float32)

    def sspj384(vec: np.ndarray) -> np.ndarray:
        p = V_384 @ (V_384.T @ vec)
        return (p / (np.linalg.norm(p) + 1e-8)).astype(np.float32)

    all_words = [m[0] for m in matched]
    Q_all_san = l2_norm((l2_norm(qwen_all[[m[1] for m in matched]].astype(np.float64)) @ V_384) @ V_384.T)

    # Precompute oracle single-concept distributions p(. | c) in SmolLM2-135M for exact p* mixture targets!
    oracle_cache: Dict[Tuple[str, str, str], np.ndarray] = {}

    def get_oracle_dist(pfx: str, subj: str, sfx: str) -> np.ndarray:
        key = (pfx, subj, sfx)
        if key not in oracle_cache:
            ids = tok.encode(f"{pfx} {subj}{sfx}")
            logits, _, _ = engine.forward_embeds(engine.embed_tokens[ids].astype(np.float32))
            oracle_cache[key] = softmax_f64(logits)
        return oracle_cache[key]

    def compile_mixtures(raw_list: List[Tuple[str, str, str, float, str, str, str]]) -> List[dict]:
        items = []
        for pfx, c1, c2, alpha, sfx, t1, t2 in raw_list:
            q1_id, _ = word_to_qs[c1]
            q2_id, _ = word_to_qs[c2]
            q1 = sspj384(qwen_all[q1_id].astype(np.float32))
            q2 = sspj384(qwen_all[q2_id].astype(np.float32))
            q_mix = float(alpha) * q1 + float(1.0 - alpha) * q2
            q_mix = (q_mix / (np.linalg.norm(q_mix) + 1e-8)).astype(np.float32)

            p1 = get_oracle_dist(pfx, c1, sfx)
            p2 = get_oracle_dist(pfx, c2, sfx)
            p_star = float(alpha) * p1 + float(1.0 - alpha) * p2

            t1_id = tok.encode(t1)[0]
            t2_id = tok.encode(t2)[0]
            items.append({
                "pfx": pfx,
                "sfx": sfx,
                "c1": c1,
                "c2": c2,
                "alpha": alpha,
                "t1": t1,
                "t2": t2,
                "t1_id": t1_id,
                "t2_id": t2_id,
                "pfx_emb": engine.embed_tokens[tok.encode(pfx)].astype(np.float32),
                "sfx_emb": engine.embed_tokens[tok.encode(sfx)].astype(np.float32),
                "q_mix": q_mix,
                "q1_only": q1,
                "p_star": p_star,
            })
        return items

    train_mix = compile_mixtures(TRAIN_SUPERPOSITIONS)
    test_mix = compile_mixtures(UNSEEN_SUPERPOSITIONS)

    def score_predictions(dists: List[np.ndarray], ms_per_item: float, wire_bytes: float, passes: int) -> dict:
        prim_t1, dual_t5, kls, pair_mass = 0, 0, [], []
        for it, p_hat in zip(test_mix, dists):
            top5 = np.argsort(p_hat)[-5:][::-1]
            if int(top5[0]) in (it["t1_id"], it["t2_id"]):
                prim_t1 += 1
            if (it["t1_id"] in top5) and (it["t2_id"] in top5):
                dual_t5 += 1
            kls.append(kl_div_bits(it["p_star"], p_hat))
            pair_mass.append(float(p_hat[it["t1_id"]] + p_hat[it["t2_id"]]) * 100.0)
        n = len(test_mix)
        return {
            "primary_top1_pct": round(prim_t1 * 100.0 / n, 2),
            "dual_top5_recall_pct": round(dual_t5 * 100.0 / n, 2),
            "kl_bits": round(float(np.mean(kls)), 4),
            "pair_prob_mass_pct": round(float(np.mean(pair_mass)), 2),
            "latency_ms_per_thought": round(ms_per_item, 2),
            "wire_bytes": round(wire_bytes, 1),
            "receiver_forward_passes": passes,
        }

    print("[2/4] Evaluating B1, B2, B3-Top1, B3-Top2-1Pass, and B0 2-Pass Ceiling...", flush=True)
    # B1: Raw mixture truncated 896 -> 576
    t_s = time.perf_counter()
    b1_dists = []
    for it in test_mix:
        v = it["q_mix"][:576]
        v = (v / (np.linalg.norm(v) + 1e-8)) * np.float32(native_smol_norm)
        seq = np.concatenate([it["pfx_emb"], v[None, :], it["sfx_emb"]], axis=0)
        logits, _, _ = engine.forward_embeds(seq)
        b1_dists.append(softmax_f64(logits))
    b1_res = score_predictions(b1_dists, (time.perf_counter() - t_s) * 1000.0 / len(test_mix), 2304.0, 1)

    # B2: Strict SVD Orthogonal Procrustes on 4,001 non-test anchor words
    Q_bg_san = l2_norm((Q_bg_unit @ V_384) @ V_384.T)
    u_bg, _, vt_bg = np.linalg.svd(Q_bg_san.T @ S_bg_unit, full_matrices=False)
    W_orth_bg = (u_bg @ vt_bg).astype(np.float32)
    t_s = time.perf_counter()
    b2_dists = []
    for it in test_mix:
        v = it["q_mix"] @ W_orth_bg
        v = (v / (np.linalg.norm(v) + 1e-8)) * np.float32(native_smol_norm)
        seq = np.concatenate([it["pfx_emb"], v[None, :], it["sfx_emb"]], axis=0)
        logits, _, _ = engine.forward_embeds(seq)
        b2_dists.append(softmax_f64(logits))
    b2_res = score_predictions(b2_dists, (time.perf_counter() - t_s) * 1000.0 / len(test_mix), 2304.0, 1)

    # B3-Top1: Greedy 1-word text decode -> 1 pass
    t_s = time.perf_counter()
    b3_t1_dists, b3_t1_bytes = [], []
    for it in test_mix:
        w1 = all_words[int(np.argmax(Q_all_san @ it["q_mix"]))]
        b3_t1_bytes.append(len(json.dumps({"premise": it["pfx"], "w": w1, "bridge": it["sfx"]}).encode("utf-8")))
        ids = tok.encode(f"{it['pfx']} {w1}{it['sfx']}")
        logits, _, _ = engine.forward_embeds(engine.embed_tokens[ids].astype(np.float32))
        b3_t1_dists.append(softmax_f64(logits))
    b3_t1_res = score_predictions(b3_t1_dists, (time.perf_counter() - t_s) * 1000.0 / len(test_mix), float(np.mean(b3_t1_bytes)), 1)

    # B3-Top2-1Pass: Sender decodes Top-2 mixture words via `decompose_concept_mixture` -> "<w1> or <w2>" in 1 pass!
    t_s = time.perf_counter()
    b3_t2_1p_dists, b3_t2_bytes, b0_2p_dists = [], [], []
    for it in test_mix:
        dec = decompose_concept_mixture(it["q_mix"], Q_all_san, all_words, max_atoms=2)
        comps = dec["components"]
        w1 = comps[0]["word"] if comps else "unknown"
        w2 = comps[1]["word"] if len(comps) > 1 else w1
        a1 = (comps[0]["mixture_share_pct"] / 100.0) if comps else 0.5
        b3_t2_bytes.append(len(json.dumps({"premise": it["pfx"], "w1": w1, "w2": w2, "a1": round(a1, 3), "bridge": it["sfx"]}).encode("utf-8")))
        ids_or = tok.encode(f"{it['pfx']} {w1} or {w2}{it['sfx']}")
        logits_or, _, _ = engine.forward_embeds(engine.embed_tokens[ids_or].astype(np.float32))
        b3_t2_1p_dists.append(softmax_f64(logits_or))
    b3_t2_1p_res = score_predictions(b3_t2_1p_dists, (time.perf_counter() - t_s) * 1000.0 / len(test_mix), float(np.mean(b3_t2_bytes)), 1)

    # B0 (2x-Compute Text Ensemble Ceiling: runs SmolLM2 TWICE per item!)
    t_s = time.perf_counter()
    for it in test_mix:
        dec = decompose_concept_mixture(it["q_mix"], Q_all_san, all_words, max_atoms=2)
        comps = dec["components"]
        w1 = comps[0]["word"] if comps else "unknown"
        w2 = comps[1]["word"] if len(comps) > 1 else w1
        a1 = (comps[0]["mixture_share_pct"] / 100.0) if len(comps) > 1 else 1.0
        l1, _, _ = engine.forward_embeds(engine.embed_tokens[tok.encode(f"{it['pfx']} {w1}{it['sfx']}")].astype(np.float32))
        l2, _, _ = engine.forward_embeds(engine.embed_tokens[tok.encode(f"{it['pfx']} {w2}{it['sfx']}")].astype(np.float32))
        b0_2p_dists.append(a1 * softmax_f64(l1) + (1.0 - a1) * softmax_f64(l2))
    b0_2p_res = score_predictions(b0_2p_dists, (time.perf_counter() - t_s) * 1000.0 / len(test_mix), float(np.mean(b3_t2_bytes)), 2)

    print("[3/4] Training 5-Seed Continuous Superposition 30-Layer Relay (seeds 3001..3005)...", flush=True)
    W_proc = ridge_warmstart(Q_bg_san.astype(np.float64), S_bg_unit, reg=12.0)
    Q_bg_san32 = Q_bg_san.astype(np.float32)
    S_bg_u32 = S_bg_unit.astype(np.float32)

    seeds = [3001, 3002, 3003, 3004, 3005]
    seed_rows = []
    first_relay = None
    for sd in seeds:
        bridge = ResidualSiLUBridge(W_proc, hidden_dim=384, seed=sd)
        rng_b = np.random.default_rng(sd + 77)
        n_bg = Q_bg_san32.shape[0]
        tau = np.float32(0.055)
        for ep_b in range(12):
            perm = rng_b.permutation(n_bg)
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
        rng_tr = np.random.default_rng(sd + 900)
        batch_size = 6
        for ep in range(6):
            order = rng_tr.permutation(len(train_mix))
            lr_ep = 0.024 * (0.85 ** ep)
            for b_start in range(0, len(train_mix), batch_size):
                batch_ids = order[b_start : b_start + batch_size]
                grads_acc = {k: np.zeros_like(getattr(relay, k)) for k in relay.names}
                for idx in batch_ids:
                    it = train_mix[int(idx)]
                    c0, r_cache = relay.forward(it["q_mix"])
                    s_pos = it["pfx_emb"].shape[0]
                    seq = np.concatenate([it["pfx_emb"], c0[None, :], it["sfx_emb"]], axis=0)
                    _, _, d_seq, _ = forward_30layers_with_states_and_soft_kl_backward(engine, seq, target_dist=it["p_star"])
                    g_item = relay.grad_single(d_seq[s_pos], r_cache)
                    for k in relay.names:
                        grads_acc[k] += g_item[k] / float(len(batch_ids))
                relay.step_adamw(grads_acc, lr=lr_ep)

        if first_relay is None:
            first_relay = relay

        t_ev = time.perf_counter()
        dists = []
        for it in test_mix:
            c0, _ = relay.forward(it["q_mix"])
            seq = np.concatenate([it["pfx_emb"], c0[None, :], it["sfx_emb"]], axis=0)
            logits, _, _ = engine.forward_embeds(seq)
            dists.append(softmax_f64(logits))
        ev_ms = (time.perf_counter() - t_ev) * 1000.0 / len(test_mix)
        sc = score_predictions(dists, ev_ms, 2304.0, 1)
        seed_rows.append({"seed": sd, **sc})
        print(f"  [Seed {sd}] Dual-Top5 = {sc['dual_top5_recall_pct']}% | Primary-Top1 = {sc['primary_top1_pct']}% | KL = {sc['kl_bits']}b", flush=True)

    # Part A: Generate Real 30-Layer Mechanistic Interpretability Logit Lens Waterfall (`L0..L29`)!
    print("[4/4] Generating 30-Layer Human-Readable Logit Lens Trace & Validating JSON...", flush=True)
    probe_layers = (0, 4, 8, 12, 16, 20, 24, 27, 29)
    fg_item = next(it for it in test_mix if it["c1"] == "France" and it["c2"] == "Germany")

    # 1. Single concept France
    c0_single, _ = first_relay.forward(fg_item["q1_only"])
    seq_single = np.concatenate([fg_item["pfx_emb"], c0_single[None, :], fg_item["sfx_emb"]], axis=0)
    _, _, _, states_single = forward_30layers_with_states_and_soft_kl_backward(
        engine, seq_single, target_dist=None, capture_layers=probe_layers
    )
    wf_single = trace_layer_trajectory(
        states_single,
        unembed_matrix=engine.embed_tokens,
        id_to_token=tok.id_to_tok,
        rms_weight=engine.final_norm,
        eps=engine.eps,
        top_k=5,
    )

    # 2. Superposition 0.60*France + 0.40*Germany
    c0_mix, _ = first_relay.forward(fg_item["q_mix"])
    seq_mix = np.concatenate([fg_item["pfx_emb"], c0_mix[None, :], fg_item["sfx_emb"]], axis=0)
    _, _, _, states_mix = forward_30layers_with_states_and_soft_kl_backward(
        engine, seq_mix, target_dist=None, capture_layers=probe_layers
    )
    wf_mix = trace_layer_trajectory(
        states_mix,
        unembed_matrix=engine.embed_tokens,
        id_to_token=tok.id_to_tok,
        rms_weight=engine.final_norm,
        eps=engine.eps,
        top_k=5,
    )
    sender_decomp = decompose_concept_mixture(fg_item["q_mix"], Q_all_san, all_words, max_atoms=3)

    lens_trace = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": "Qwen2.5-0.5B (896-D) -> SSPJ(r=384) -> 30-Layer SmolLM2-135M (576-D, 49,152 vocab)",
        "single_concept_france": {
            "sender_mixture_decomposition": decompose_concept_mixture(fg_item["q1_only"], Q_all_san, all_words, max_atoms=3),
            "layer_waterfall": wf_single,
        },
        "superposition_france_germany": {
            "true_mixture": "0.60 * France + 0.40 * Germany",
            "expected_targets": [" Paris", " Berlin"],
            "sender_mixture_decomposition": sender_decomp,
            "layer_waterfall": wf_mix,
        },
    }
    lens_path = BENCH_DIR / "neuralese_lens_30layer_trace.json"
    lens_path.write_text(json.dumps(lens_trace, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    rep = {
        "task": "T05 Multi-Concept Epistemic Superposition Relay",
        "split_id": "superposition-16-heldout-v1",
        "split_sha256": sp_sha,
        "runtime_seconds": round(time.perf_counter() - t0_all, 2),
        "seeds": seeds,
        "per_seed": seed_rows,
        "trained_superposition_relay_5seed": {
            "primary_top1_pct": mean_ci95_any([r["primary_top1_pct"] for r in seed_rows], pct_clamp=True),
            "dual_top5_recall_pct": mean_ci95_any([r["dual_top5_recall_pct"] for r in seed_rows], pct_clamp=True),
            "kl_bits": mean_ci95_any([r["kl_bits"] for r in seed_rows], pct_clamp=False),
            "pair_prob_mass_pct": mean_ci95_any([r["pair_prob_mass_pct"] for r in seed_rows], pct_clamp=True),
            "latency_ms_per_thought": mean_ci95_any([r["latency_ms_per_thought"] for r in seed_rows], pct_clamp=False),
            "receiver_forward_passes": 1,
        },
        "baselines": {
            "B1_raw_mixture_1pass": b1_res,
            "B2_orth_procrustes_mixture_1pass": b2_res,
            "B3_top1_greedy_text_1pass": b3_t1_res,
            "B3_top2_or_prompt_1pass": b3_t2_1p_res,
            "B0_2pass_text_ensemble_2x_compute": b0_2p_res,
        },
    }
    rep_path = BENCH_DIR / "t05_superposition_report.json"
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rep_sha = hashlib.sha256(rep_path.read_bytes()).hexdigest()

    chart_path = ASSETS_DIR / "t05_superposition_and_logit_lens.png"
    render_t05_and_lens_chart(rep, lens_trace, chart_path)

    hub_commit = subprocess.check_output(["git", "-C", str(HUB_ROOT), "rev-parse", "HEAD"], text=True).strip()
    tr5 = rep["trained_superposition_relay_5seed"]
    nb2_t05 = {
        "schema_version": "neuralese-bench-result/2.0",
        "submission": {
            "id": "nb2-internal-t05-superposition-5seed",
            "date": "2026-12-16",
            "submitter": "song-nguyet",
            "self_reported": True,
            "notes": "5-seed T05 Epistemic Superposition Relay at matched 1-pass compute vs B1, B2, B3-Top1 greedy text, B3-Top2 '<w1> or <w2>' 1-pass text, and 2x-compute B0 2-pass text ceiling.",
        },
        "task": {
            "task_id": "T05",
            "split_id": "superposition-16-heldout-v1",
            "split_sha256": sp_sha,
            "seed": 3001,
            "budget": {
                "device": f"Android {platform.machine()}, Python {platform.python_version()}, NumPy {np.__version__} (CPU)",
                "latency_status": "measured",
                "latency_ms_per_thought": tr5["latency_ms_per_thought"]["mean"],
                "bytes_status": "measured",
                "bytes_per_thought": 2304,
                "tokens_or_flops": "1 single 30-layer SmolLM2-135M forward pass with 1 continuous superposition slot (5 seeds: 3001..3005)",
            },
        },
        "model": {
            "name": "Qwen2.5-0.5B -> SSPJ -> 30L SmolLM2-135M Superposition Relay (5-seed mean)",
            "family": "Qwen2 -> LlamaForCausalLM (SmolLM2)",
            "params": 136425986,
            "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
            "dtype": "float32 (NumPy)",
        },
        "environment": {
            "os": f"{platform.system()} ({platform.release()})",
            "cpu": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "metrics": {
            "fidelity": {
                "top1_pct": tr5["primary_top1_pct"]["mean"],
                "top5_pct": tr5["dual_top5_recall_pct"]["mean"],
                "mean_target_prob_pct": tr5["pair_prob_mass_pct"]["mean"],
                "ci95": {
                    "top1_low": tr5["primary_top1_pct"]["low"],
                    "top1_high": tr5["primary_top1_pct"]["high"],
                },
            },
            "cost": {
                "latency_ms_per_thought": tr5["latency_ms_per_thought"]["mean"],
            },
        },
        "baselines": [
            {
                "id": "B0",
                "status": "measured",
                "top1_pct": b0_2p_res["primary_top1_pct"],
                "top5_pct": b0_2p_res["dual_top5_recall_pct"],
                "mean_target_prob_pct": b0_2p_res["pair_prob_mass_pct"],
                "note": f"2x-compute 2-pass text ensemble ceiling (KL={b0_2p_res['kl_bits']} bits, {b0_2p_res['latency_ms_per_thought']} ms = 2 full 30L passes).",
            },
            {
                "id": "B1",
                "status": "measured",
                "top1_pct": b1_res["primary_top1_pct"],
                "top5_pct": b1_res["dual_top5_recall_pct"],
                "mean_target_prob_pct": b1_res["pair_prob_mass_pct"],
                "note": f"Raw unaligned mixture (1 pass, KL={b1_res['kl_bits']} bits).",
            },
            {
                "id": "B2",
                "status": "measured",
                "top1_pct": b2_res["primary_top1_pct"],
                "top5_pct": b2_res["dual_top5_recall_pct"],
                "mean_target_prob_pct": b2_res["pair_prob_mass_pct"],
                "note": f"SVD Orthogonal Procrustes mixture on 4,001 non-test anchors (1 pass, KL={b2_res['kl_bits']} bits).",
            },
            {
                "id": "B3",
                "status": "measured",
                "top1_pct": b3_t1_res["primary_top1_pct"],
                "top5_pct": b3_t1_res["dual_top5_recall_pct"],
                "mean_target_prob_pct": b3_t1_res["pair_prob_mass_pct"],
                "note": f"1-pass greedy 1-word Text-CoT (KL={b3_t1_res['kl_bits']} bits); 1-pass '<w1> or <w2>' text prompt achieves Dual-Top5={b3_t2_1p_res['dual_top5_recall_pct']}% (KL={b3_t2_1p_res['kl_bits']} bits).",
            },
        ],
        "evidence": {
            "command": "python3 bench/run_t05_superposition_and_lens.py",
            "commit": hub_commit,
            "artifact_path": "bench/t05_superposition_report.json",
            "artifact_sha256": rep_sha,
        },
        "caveats": [
            f"top5_pct records Dual-Target Simultaneous Top-5 Recall (both y1 and y2 in Top-5 from 1 pass); KL(p*||p_hat) = {tr5['kl_bits']['mean']} bits.",
            "16 held-out 2-concept mixtures on small models; 2x-compute 2-pass text ensemble (B0) still provides an upper bound when paying 2x receiver FLOPs.",
            "Self-reported internal run; external independent reproductions: 0.",
        ],
        "status": "measured",
    }
    (RESULTS_DIR / "nb2-internal-t05-superposition-5seed.json").write_text(
        json.dumps(nb2_t05, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    subprocess.run(
        [sys.executable, str(BENCH_DIR / "validate_result.py"), *[str(p) for p in sorted(RESULTS_DIR.glob("*.json"))]],
        check=True,
    )
    print(f"T05 & 30L Logit Lens ALL DONE in {rep['runtime_seconds']}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
