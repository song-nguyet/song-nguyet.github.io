#!/usr/bin/env python3
"""Extract & fit layer-matched Q->S neutral-corpus alignment maps:
  Qwen2.5-0.5B L12 -> SmolLM2-135M L24  (W_orth_Q12, W_ridge_Q12)
  Qwen2.5-0.5B L18 -> SmolLM2-135M L24  (W_orth_Q18, W_ridge_Q18)

Strictly uses `relay-neutral-align-v1` (128 neutral sentences, 1,424 fit / 204 val byte-exact pairs,
0 overlap with v2 or OOT). Streams Qwen2.5 BF16 ONLY through layer 18 (zero new HF downloads).
Runs BEFORE any CAUSAL-RELAY-16 training or held-out evaluation.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"
SPLITS_DIR = BENCH_DIR / "splits"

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

from causal_relay_stats import canonical_json_sha256  # noqa: E402
from full_30layer_latent_cot_benchmark import (  # noqa: E402
    ExactBPETokenizer,
    SmolLM2Full30LayerEngine,
    ensure_cached,
)
from qwen25_streaming import (  # noqa: E402
    _layer_forward_single,
    _load_header,
    _load_qwen_layer,
    _rope_tables,
    bf16_rows_to_f32,
)
from run_causal_relay02 import QWEN_DIR, TMP_ROOT, orth_procrustes  # noqa: E402
from run_causal_relay06_residual_stitch import (  # noqa: E402
    EXPECTED_NEUTRAL_SHA,
    RIDGE_MULT_GRID,
    r2_and_cosine,
)
from run_causal_relay_audit import forward_hooked  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_16_cache"
SRC_LAYERS = (12, 18)


def fit_qs_maps(Qf: np.ndarray, Qv: np.ndarray, Sf: np.ndarray, Sv: np.ndarray, layer: int) -> tuple[dict, dict]:
    mu_Q = Qf.mean(0, keepdims=True)
    mu_S = Sf.mean(0, keepdims=True)
    Qfc, Qvc = Qf - mu_Q, Qv - mu_Q
    Sfc, Svc = Sf - mu_S, Sv - mu_S
    c_Q = float(np.median(np.linalg.norm(Qfc, axis=1)))
    rms_Q = float(np.sqrt(np.mean(np.sum(Qfc * Qfc, axis=1))))
    rms_S = float(np.sqrt(np.mean(np.sum(Sfc * Sfc, axis=1))))
    # Semi-orthogonal SVD Procrustes Q->S [896, 576] (W^T W = I_576)
    W_orth = orth_procrustes(Qfc, Sfc)
    s_orth = rms_S / (rms_Q + 1e-12)
    r2_orth, cos_orth = r2_and_cosine(Svc, Qvc @ (s_orth * W_orth))
    _, cos_orth_full = r2_and_cosine(Sv, mu_S + Qvc @ (s_orth * W_orth))

    XtX = Qfc.T @ Qfc
    XtY = Qfc.T @ Sfc
    mean_var = float(np.trace(XtX) / Qfc.shape[1])
    I_q = np.eye(Qfc.shape[1], dtype=np.float64)
    best_r2, best_mult, best_W, best_cos, best_cos_full = -1e9, RIDGE_MULT_GRID[0], None, 0.0, 0.0
    grid = []
    for mult in RIDGE_MULT_GRID:
        lam = mult * mean_var
        W_r = np.linalg.solve(XtX + lam * I_q, XtY)
        r2_r, cos_r = r2_and_cosine(Svc, Qvc @ W_r)
        grid.append({"mult": float(mult), "val_r2_centered": round(r2_r, 5), "val_cos_centered": round(cos_r, 5)})
        if r2_r > best_r2:
            best_r2, best_mult, best_W, best_cos = r2_r, float(mult), W_r, cos_r
            _, best_cos_full = r2_and_cosine(Sv, mu_S + Qvc @ W_r)
    assert best_W is not None
    arrs = {
        f"mu_Q_L{layer}": mu_Q[0].astype(np.float32),
        f"c_Q_L{layer}": np.array([c_Q], dtype=np.float32),
        f"rms_Q_L{layer}": np.array([rms_Q], dtype=np.float32),
        f"W_orth_Q{layer}": W_orth.astype(np.float32),
        f"W_ridge_Q{layer}": best_W.astype(np.float32),
    }
    meta = {
        "layer": layer,
        "c_Q_med_norm": round(c_Q, 4),
        "rms_Q": round(rms_Q, 4),
        "rms_S": round(rms_S, 4),
        "s_orth": round(s_orth, 4),
        "orth_val_r2_centered": round(r2_orth, 5),
        "orth_val_cos_centered": round(cos_orth, 5),
        "orth_val_cos_with_mean": round(cos_orth_full, 5),
        "ridge_best_mult": best_mult,
        "ridge_val_r2_centered": round(best_r2, 5),
        "ridge_val_cos_centered": round(best_cos, 5),
        "ridge_val_cos_with_mean": round(best_cos_full, 5),
        "ridge_grid": grid,
    }
    return arrs, meta


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA

    # 1. SmolLM2 L24 targets on neutral corpus (~20s)
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    S_fit_rows, S_val_rows = [], []
    print(f"[CR16 extract 1/2] Forwarding SmolLM2-135M L24 over {len(neu['sentences'])} neutral sentences...", flush=True)
    for r in neu["sentences"]:
        ids = s_tok.encode(r["text"])
        assert len(ids) == r["s_len"], r["id"]
        emb = s_eng.embed_tokens[ids].astype(np.float32)
        _, _, bnds = forward_hooked(s_eng, emb, capture_boundaries=True)
        dst = S_fit_rows if r["split"] == "fit" else S_val_rows
        for _qp, sp in r["aligned_pairs"]:
            dst.append(bnds[24][int(sp)])
    Sf = np.stack(S_fit_rows, axis=0).astype(np.float64)
    Sv = np.stack(S_val_rows, axis=0).astype(np.float64)
    del s_eng
    print(f"  SmolLM2 L24 targets ready: {Sf.shape} / {Sv.shape} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 2. Qwen2.5 BF16 streaming ONLY through L18 (~60s)
    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    seqs = [q_tok.encode(r["text"]) for r in neu["sentences"]]
    for r, sq in zip(neu["sentences"], seqs):
        assert len(sq) == r["q_len"], r["id"]
    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    hdr, bo, mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    cos, sin = _rope_tables(max(len(s) for s in seqs), head_dim, rope_theta)

    print(f"[CR16 extract 2/2] Streaming Qwen2.5-0.5B BF16 L1..L18 over {len(seqs)} neutral sentences...", flush=True)
    states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in seqs]
    q_caps: Dict[int, List[np.ndarray]] = {}
    for l_idx in range(max(SRC_LAYERS)):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in states]
        del lw
        if (l_idx + 1) in SRC_LAYERS:
            q_caps[l_idx + 1] = [h.copy() for h in states]
        if (l_idx + 1) % 6 == 0:
            print(f"  Qwen layer {l_idx + 1}/18 ({time.perf_counter() - t0:.1f}s)", flush=True)

    npz_out: Dict[str, np.ndarray] = {}
    layer_meta: Dict[str, dict] = {}
    for L in SRC_LAYERS:
        qf_rows, qv_rows = [], []
        for st, r in zip(q_caps[L], neu["sentences"]):
            dst = qf_rows if r["split"] == "fit" else qv_rows
            for qp, _sp in r["aligned_pairs"]:
                dst.append(st[int(qp)])
        Qf = np.stack(qf_rows, axis=0).astype(np.float64)
        Qv = np.stack(qv_rows, axis=0).astype(np.float64)
        assert Qf.shape[0] == Sf.shape[0] and Qv.shape[0] == Sv.shape[0]
        arrs, m = fit_qs_maps(Qf, Qv, Sf, Sv, L)
        npz_out.update(arrs)
        layer_meta[f"Q{L}_to_S24"] = m
        print(f"  Q_L{L}->S_L24: orth R2={m['orth_val_r2_centered']:.4f} cos_c={m['orth_val_cos_centered']:.4f} | ridge(m={m['ridge_best_mult']}) R2={m['ridge_val_r2_centered']:.4f} cos_c={m['ridge_val_cos_centered']:.4f}", flush=True)

    np.savez_compressed(CACHE_DIR / "w_ctx_qs_mid_maps.npz", **npz_out)
    meta = {
        "corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "n_fit_pairs": int(Sf.shape[0]),
        "n_val_pairs": int(Sv.shape[0]),
        "layers": layer_meta,
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR16 extract] Done in {meta['extract_seconds']:.1f}s -> {CACHE_DIR / 'w_ctx_qs_mid_maps.npz'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
