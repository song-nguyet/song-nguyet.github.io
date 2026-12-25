#!/usr/bin/env python3
"""Extract & fit layer-matched reverse neutral-corpus alignment maps:
  SmolLM2-135M L18 -> Qwen2.5-0.5B L24  (W_orth_S18, W_ridge_S18)
  SmolLM2-135M L24 -> Qwen2.5-0.5B L24  (W_orth_S24, W_ridge_S24)

Strictly uses `relay-neutral-align-v1` (128 neutral sentences, 1,424 fit / 204 val byte-exact pairs,
0 overlap with v2 or OOT) and existing cached `qwen_neutral_L24.npz`. Zero new HF downloads, zero Qwen passes.
Runs BEFORE any CAUSAL-RELAY-15 training or held-out evaluation.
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
from run_causal_relay02 import TMP_ROOT, orth_procrustes  # noqa: E402
from run_causal_relay06_residual_stitch import (  # noqa: E402
    EXPECTED_NEUTRAL_SHA,
    QWEN_NEUTRAL_NPZ,
    RIDGE_MULT_GRID,
    r2_and_cosine,
)
from run_causal_relay_audit import forward_hooked  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_15_cache"
SRC_LAYERS = (18, 24)


def fit_maps_for_layer(Sf: np.ndarray, Sv: np.ndarray, Qf: np.ndarray, Qv: np.ndarray, layer: int) -> tuple[dict, dict]:
    mu_S = Sf.mean(0, keepdims=True)
    mu_Q = Qf.mean(0, keepdims=True)
    Sfc, Svc = Sf - mu_S, Sv - mu_S
    Qfc, Qvc = Qf - mu_Q, Qv - mu_Q
    c_S = float(np.median(np.linalg.norm(Sfc, axis=1)))
    rms_S = float(np.sqrt(np.mean(np.sum(Sfc * Sfc, axis=1))))
    rms_Q = float(np.sqrt(np.mean(np.sum(Qfc * Qfc, axis=1))))
    W_orth = orth_procrustes(Sfc, Qfc)  # [576, 896]
    s_orth = rms_Q / (rms_S + 1e-12)
    r2_orth, cos_orth = r2_and_cosine(Qvc, Svc @ (s_orth * W_orth))
    _, cos_orth_full = r2_and_cosine(Qv, mu_Q + Svc @ (s_orth * W_orth))

    XtX = Sfc.T @ Sfc
    XtY = Sfc.T @ Qfc
    mean_var = float(np.trace(XtX) / Sfc.shape[1])
    I_s = np.eye(Sfc.shape[1], dtype=np.float64)
    best_r2, best_mult, best_W, best_cos, best_cos_full = -1e9, RIDGE_MULT_GRID[0], None, 0.0, 0.0
    grid = []
    for mult in RIDGE_MULT_GRID:
        lam = mult * mean_var
        W_r = np.linalg.solve(XtX + lam * I_s, XtY)
        r2_r, cos_r = r2_and_cosine(Qvc, Svc @ W_r)
        grid.append({"mult": float(mult), "val_r2_centered": round(r2_r, 5), "val_cos_centered": round(cos_r, 5)})
        if r2_r > best_r2:
            best_r2, best_mult, best_W, best_cos = r2_r, float(mult), W_r, cos_r
            _, best_cos_full = r2_and_cosine(Qv, mu_Q + Svc @ W_r)
    assert best_W is not None
    arrs = {
        f"mu_S_L{layer}": mu_S[0].astype(np.float32),
        f"c_S_L{layer}": np.array([c_S], dtype=np.float32),
        f"rms_S_L{layer}": np.array([rms_S], dtype=np.float32),
        f"W_orth_S{layer}": W_orth.astype(np.float32),
        f"W_ridge_S{layer}": best_W.astype(np.float32),
    }
    meta = {
        "layer": layer,
        "c_S_med_norm": round(c_S, 4),
        "rms_S": round(rms_S, 4),
        "rms_Q": round(rms_Q, 4),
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

    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    qn = np.load(QWEN_NEUTRAL_NPZ)
    Qf = qn["Q_fit"].astype(np.float64)
    Qv = qn["Q_val"].astype(np.float64)

    fit_rows: Dict[int, List[np.ndarray]] = {L: [] for L in SRC_LAYERS}
    val_rows: Dict[int, List[np.ndarray]] = {L: [] for L in SRC_LAYERS}
    print(f"[CR15 extract] Forwarding SmolLM2-135M over {len(neu['sentences'])} neutral sentences...", flush=True)
    for i, r in enumerate(neu["sentences"]):
        ids = s_tok.encode(r["text"])
        assert len(ids) == r["s_len"], r["id"]
        emb = s_eng.embed_tokens[ids].astype(np.float32)
        _, _, bnds = forward_hooked(s_eng, emb, capture_boundaries=True)
        dst = fit_rows if r["split"] == "fit" else val_rows
        for _qp, sp in r["aligned_pairs"]:
            for L in SRC_LAYERS:
                dst[L].append(bnds[L][int(sp)])
        if (i + 1) % 32 == 0:
            print(f"  neutral {i + 1}/{len(neu['sentences'])} ({time.perf_counter() - t0:.1f}s)", flush=True)

    npz_out: Dict[str, np.ndarray] = {}
    layer_meta: Dict[str, dict] = {}
    for L in SRC_LAYERS:
        Sf = np.stack(fit_rows[L], axis=0).astype(np.float64)
        Sv = np.stack(val_rows[L], axis=0).astype(np.float64)
        assert Sf.shape[0] == Qf.shape[0] and Sv.shape[0] == Qv.shape[0]
        arrs, m = fit_maps_for_layer(Sf, Sv, Qf, Qv, L)
        npz_out.update(arrs)
        layer_meta[f"S{L}_to_Q24"] = m
        print(f"  S_L{L}->Q_L24: orth R2={m['orth_val_r2_centered']:.4f} cos_c={m['orth_val_cos_centered']:.4f} | ridge(m={m['ridge_best_mult']}) R2={m['ridge_val_r2_centered']:.4f} cos_c={m['ridge_val_cos_centered']:.4f}", flush=True)

    np.savez_compressed(CACHE_DIR / "w_ctx_rev_mid_maps.npz", **npz_out)
    meta = {
        "corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "n_fit_pairs": int(Qf.shape[0]),
        "n_val_pairs": int(Qv.shape[0]),
        "layers": layer_meta,
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR15 extract] Done in {meta['extract_seconds']:.1f}s -> {CACHE_DIR / 'w_ctx_rev_mid_maps.npz'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
