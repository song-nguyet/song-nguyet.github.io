#!/usr/bin/env python3
"""Extract & cache first-contact latent protocol maps for `CAUSAL-RELAY-36` (C59):
First Real-LLM Active Holistic Beacon Handshake (`M in {8,16,32,64,108}` events, ZERO dictionary,
ZERO subword/byte alignment) vs Unpaired Passive Gaussian OT & Spectral Third-Moment Alignment
across `{SmolLM2-135M L18, Pythia-70M L4, Qwen2.5-0.5B L14}`.

PARITY DISCLOSURE: `pytorch_reference_parity_verified: false` (PyTorch/Transformers/Safetensors
absent on Android Termux; pinned manifest at `bench/dev/pythia70m_checkpoint_manifest.json`).

Bridges `DRAFT-ALIEN-TELEPATHY` (`bench/alien_telepathy_prototype.py` + `bench/transport_maps.py`)
from `6-D` synthetic toy matrices onto REAL multi-layer Transformer residual streams:
  - Each of the 128 neutral stimulus events in `relay-neutral-align-v1` (108 fit, 20 held-out val,
    0 overlap with `v2` or `OOT`) produces ONLY ONE holistic end-of-event hidden vector `h_L[-1]`
    per model (zero token/byte-offset alignment, zero shared vocabulary dictionary!).
  - Fits on the 108 fit events:
      1. `passive_ot`: Unpaired Bures-Wasserstein Gaussian OT (`transport_maps.fit_gaussian_ot_map`)
         in top-`k=32` PCA coordinates between STRICTLY DISJOINT stimulus halves (`54` even events
         for Species A vs `54` odd events for Species B, `E_even cap E_odd = empty`!).
      2. `passive_spec3`: Unpaired Spectral Covariance + Third-Moment Skewness Sign Disambiguation
         (`alien_telepathy_prototype.fit_spectral_third_moment` in top-`k=32` variance-ordered PCA
         axes) on the exact same STRICTLY DISJOINT `54 vs 54` stimulus halves!
      3. `beacon_M` (`M in {8, 16, 32, 64, 108}`): Active First-Contact Beacon Handshake where both
         models observe the first `M` shared stimulus events (`1` holistic `h_L[-1]` per event,
         ZERO byte/subword alignment!), fitting Orthogonal Procrustes (`S18->Q14`) and tuned L2
         Ridge (`P4->Q14`, internal `80/20` beacon-fit split).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

import transport_maps as tm  # noqa: E402
from causal_relay_stats import canonical_json_sha256  # noqa: E402
from extract_causal_relay27_pythia import PYTHIA_DIR, PYTHIA_REV  # noqa: E402
from extract_causal_relay33_into_pythia import _ensure_pinned_pythia  # noqa: E402
from full_30layer_latent_cot_benchmark import (  # noqa: E402
    ExactBPETokenizer,
    SmolLM2Full30LayerEngine,
    ensure_cached,
)
from gpt_neox_streaming import Pythia70MEngine  # noqa: E402
from qwen25_streaming import (  # noqa: E402
    _layer_forward_single,
    _load_header,
    _load_qwen_layer,
    _rope_tables,
    bf16_rows_to_f32,
)
from run_causal_relay02 import QWEN_DIR, TMP_ROOT  # noqa: E402
from run_causal_relay06_residual_stitch import EXPECTED_NEUTRAL_SHA  # noqa: E402
from run_causal_relay_audit import forward_hooked  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_36_cache"
PASSIVE_K = 32
BEACON_SIZES = (8, 16, 32, 64, 108)


def _eval_event_map(X_val_n: np.ndarray, Y_val: np.ndarray, mu_y: np.ndarray, W: np.ndarray) -> Dict[str, float]:
    Yt = Y_val - mu_y[None, :]
    Yp = X_val_n @ W
    r2 = 1.0 - float(np.sum((Yt - Yp) ** 2)) / (float(np.sum(Yt * Yt)) + 1e-12)
    ytn = Yt / (np.linalg.norm(Yt, axis=1, keepdims=True) + 1e-12)
    ypn = Yp / (np.linalg.norm(Yp, axis=1, keepdims=True) + 1e-12)
    cos = float(np.mean(np.sum(ytn * ypn, axis=1)))
    sims = ypn @ ytn.T
    top1 = 100.0 * float(np.mean(np.argmax(sims, axis=1) == np.arange(Yt.shape[0])))
    return {
        "cosine_centered": round(cos, 6),
        "r2_centered": round(r2, 6),
        "event_top1_pct": round(top1, 2),
    }


def _top_k_pca(X_centered: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(Z [N, k], V_k [D, k])` sorted by descending singular value with deterministic column sign."""
    u, s, vt = np.linalg.svd(X_centered, full_matrices=False)
    vk = vt[:k].T.copy()
    # Canonicalize arbitrary SVD sign via max-abs entry before passive matching
    for j in range(k):
        idx = int(np.argmax(np.abs(vk[:, j])))
        if vk[idx, j] < 0.0:
            vk[:, j] *= -1.0
    return X_centered @ vk, vk


def _fit_unpaired_passive_ot(X_even_n: np.ndarray, Y_odd: np.ndarray, k: int = PASSIVE_K) -> Tuple[np.ndarray, np.ndarray]:
    k_eff = min(k, X_even_n.shape[0] - 2, Y_odd.shape[0] - 2, X_even_n.shape[1], Y_odd.shape[1])
    mu_x = X_even_n.mean(axis=0)
    mu_y = Y_odd.mean(axis=0)
    Zx, Vx = _top_k_pca(X_even_n - mu_x, k_eff)
    Zy, Vy = _top_k_pca(Y_odd - mu_y, k_eff)
    ot = tm.fit_gaussian_ot_map(Zx, Zy, ridge=1e-3)
    W = (Vx @ ot.matrix @ Vy.T).astype(np.float32)
    return W, mu_y


def _fit_unpaired_passive_spec3(X_even_n: np.ndarray, Y_odd: np.ndarray, k: int = PASSIVE_K) -> Tuple[np.ndarray, np.ndarray]:
    """Real-LLM lift of `alien_telepathy_prototype.fit_spectral_third_moment` on top-`k` principal axes."""
    k_eff = min(k, X_even_n.shape[0] - 2, Y_odd.shape[0] - 2, X_even_n.shape[1], Y_odd.shape[1])
    mu_x = X_even_n.mean(axis=0)
    mu_y = Y_odd.mean(axis=0)
    Zx, Vx = _top_k_pca(X_even_n - mu_x, k_eff)
    Zy, Vy = _top_k_pca(Y_odd - mu_y, k_eff)
    m3x = np.mean(Zx ** 3, axis=0)
    m3y = np.mean(Zy ** 3, axis=0)
    signs = np.where(m3x * m3y >= 0.0, 1.0, -1.0)
    std_ratio = (np.std(Zy, axis=0) + 1e-8) / (np.std(Zx, axis=0) + 1e-8)
    W = (Vx @ np.diag(signs * std_ratio) @ Vy.T).astype(np.float32)
    return W, mu_y


def _fit_beacon_orth(X_m_n: np.ndarray, Y_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu_y = Y_m.mean(axis=0)
    Xc = X_m_n - X_m_n.mean(axis=0)
    Yc = Y_m - mu_y
    u, _, vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    W = (u @ vt).astype(np.float32)
    return W, mu_y


def _fit_beacon_ridge(X_m_n: np.ndarray, Y_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    mu_y = Y_m.mean(axis=0)
    Yc = Y_m - mu_y
    n = X_m_n.shape[0]
    d = X_m_n.shape[1]
    n_tr = max(4, int(round(0.8 * n)))
    Xtr, Xtu = X_m_n[:n_tr], X_m_n[n_tr:]
    Ytr, Ytu = Yc[:n_tr], Yc[n_tr:]
    base_scale = max(1e-8, float(np.trace(Xtr.T @ Xtr)) / float(d))
    best_mult, best_r2 = 1.0, -1e18
    if Xtu.shape[0] >= 2:
        for mult in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
            w_try = np.linalg.solve(Xtr.T @ Xtr + (mult * base_scale) * np.eye(d), Xtr.T @ Ytr)
            r2 = 1.0 - float(np.sum((Ytu - Xtu @ w_try) ** 2)) / (float(np.sum(Ytu * Ytu)) + 1e-12)
            if r2 > best_r2:
                best_r2, best_mult = r2, mult
    full_scale = max(1e-8, float(np.trace(X_m_n.T @ X_m_n)) / float(d))
    W = np.linalg.solve(X_m_n.T @ X_m_n + (best_mult * full_scale) * np.eye(d), X_m_n.T @ Yc).astype(np.float32)
    return W, mu_y, best_mult


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_pinned_pythia()

    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA
    fit_sents = [r for r in neu["sentences"] if r["split"] == "fit"]
    val_sents = [r for r in neu["sentences"] if r["split"] == "val"]
    assert len(fit_sents) == 108 and len(val_sents) == 20
    ordered_sents = fit_sents + val_sents

    # 1. SmolLM2-135M L18 holistic event vector h_18[-1]
    print("[CR36 extract 1/3] Extracting holistic event vectors h[-1] for SmolLM2-135M L18 (128 events)...", flush=True)
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    s_ev = []
    for r in ordered_sents:
        ids = s_tok.encode(r["text"])
        _, _, bnds = forward_hooked(s_eng, s_eng.embed_tokens[ids].astype(np.float32), capture_boundaries=True)
        s_ev.append(bnds[18][-1].astype(np.float64))
    S_all = np.stack(s_ev, axis=0)
    del s_eng
    gc.collect()

    # 2. Pythia-70M L4 holistic event vector h_4[-1]
    print("[CR36 extract 2/3] Extracting holistic event vectors h[-1] for Pythia-70M L4 (128 events)...", flush=True)
    p_tok = ExactBPETokenizer(str(PYTHIA_DIR / "tokenizer.json"))
    p_eng = Pythia70MEngine(PYTHIA_DIR, max_sequence_length=512, release_mmap=True)
    p_ev = []
    for r in ordered_sents:
        ids = p_tok.encode(r["text"])
        bnds, _ = p_eng.forward(ids, capture_layers=(4,), capture_all_positions=True)
        p_ev.append(bnds[4][-1].astype(np.float64))
    P_all = np.stack(p_ev, axis=0)
    del p_eng
    gc.collect()

    # 3. Qwen2.5-0.5B L14 holistic event vector h_14[-1]
    print("[CR36 extract 3/3] Extracting holistic event vectors h[-1] for Qwen2.5-0.5B L14 (128 events)...", flush=True)
    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    q_seqs = [q_tok.encode(r["text"]) for r in ordered_sents]
    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    hdr, bo, mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    cos, sin = _rope_tables(max(len(s) for s in q_seqs), head_dim, rope_theta)
    hs_q = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in q_seqs]
    for l_idx in range(14):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        hs_q = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in hs_q]
        del lw
    Q_all = np.stack([h[-1].astype(np.float64) for h in hs_q], axis=0)
    del hs_q, mm
    gc.collect()

    species = {
        "smollm2_L18": (S_all[:108], S_all[108:]),
        "pythia70m_L4": (P_all[:108], P_all[108:]),
        "qwen25_L14": (Q_all[:108], Q_all[108:]),
    }

    # Normalize each source species on its own 108 fit observations (zero cross-species information!)
    norm_stats: Dict[str, Tuple[np.ndarray, float, np.ndarray, np.ndarray]] = {}
    for nm, (Xf, Xv) in species.items():
        mu = Xf.mean(axis=0)
        c = float(np.median(np.linalg.norm(Xf - mu, axis=1)))
        norm_stats[nm] = (mu, c, (Xf - mu) / c, (Xv - mu) / c)

    # Evaluate full 6-pair 3-family First-Contact Geometry Curve (passive OT, passive Spec3, Beacon M=8..108)
    pair_curves: Dict[str, Any] = {}
    saved_arrays: Dict[str, np.ndarray] = {
        "mu_event_S18": norm_stats["smollm2_L18"][0].astype(np.float32),
        "c_event_S18": np.array([norm_stats["smollm2_L18"][1]], dtype=np.float32),
        "mu_event_P4": norm_stats["pythia70m_L4"][0].astype(np.float32),
        "c_event_P4": np.array([norm_stats["pythia70m_L4"][1]], dtype=np.float32),
    }

    for src_nm in ("smollm2_L18", "pythia70m_L4", "qwen25_L14"):
        for dst_nm in ("smollm2_L18", "pythia70m_L4", "qwen25_L14"):
            if src_nm == dst_nm:
                continue
            _, _, Xf_n, Xv_n = norm_stats[src_nm]
            Yf, Yv = species[dst_nm]
            # Strictly disjoint halves for passive methods: even [0,2,...,106] vs odd [1,3,...,107]
            X_even = Xf_n[0::2]
            Y_odd = Yf[1::2]
            assert X_even.shape[0] == 54 and Y_odd.shape[0] == 54

            w_ot, mu_y_ot = _fit_unpaired_passive_ot(X_even, Y_odd, k=PASSIVE_K)
            w_s3, mu_y_s3 = _fit_unpaired_passive_spec3(X_even, Y_odd, k=PASSIVE_K)

            entry: Dict[str, Any] = {
                "passive_ot_disjoint54": _eval_event_map(Xv_n, Yv, mu_y_ot, w_ot.astype(np.float64)),
                "passive_spec3_disjoint54": _eval_event_map(Xv_n, Yv, mu_y_s3, w_s3.astype(np.float64)),
                "beacon_orth_by_M": {},
                "beacon_ridge_by_M": {},
            }
            for m_sz in BEACON_SIZES:
                wo_m, mu_yo = _fit_beacon_orth(Xf_n[:m_sz], Yf[:m_sz])
                wr_m, mu_yr, mult_r = _fit_beacon_ridge(Xf_n[:m_sz], Yf[:m_sz])
                entry["beacon_orth_by_M"][str(m_sz)] = _eval_event_map(Xv_n, Yv, mu_yo, wo_m.astype(np.float64))
                rm = _eval_event_map(Xv_n, Yv, mu_yr, wr_m.astype(np.float64))
                rm["ridge_mult"] = mult_r
                entry["beacon_ridge_by_M"][str(m_sz)] = rm

                if src_nm == "smollm2_L18" and dst_nm == "qwen25_L14" and m_sz in (16, 64, 108):
                    saved_arrays[f"W_S18_beacon{m_sz}_orth_Q14"] = wo_m
                if src_nm == "pythia70m_L4" and dst_nm == "qwen25_L14" and m_sz == 108:
                    saved_arrays["W_P4_beacon108_ridge_Q14"] = wr_m

            if src_nm == "smollm2_L18" and dst_nm == "qwen25_L14":
                saved_arrays["W_S18_passive_ot_Q14"] = w_ot
                saved_arrays["W_S18_passive_spec3_Q14"] = w_s3
            if src_nm == "pythia70m_L4" and dst_nm == "qwen25_L14":
                saved_arrays["W_P4_passive_spec3_Q14"] = w_s3

            pkey = f"{src_nm}->{dst_nm}"
            pair_curves[pkey] = entry
            print(
                f"  [first-contact {pkey}] passive_OT cos={entry['passive_ot_disjoint54']['cosine_centered']:+.3f} | "
                f"passive_Spec3 cos={entry['passive_spec3_disjoint54']['cosine_centered']:+.3f} | "
                f"beacon16(o) cos={entry['beacon_orth_by_M']['16']['cosine_centered']:+.3f} | "
                f"beacon108(o/r) cos={entry['beacon_orth_by_M']['108']['cosine_centered']:+.3f}/{entry['beacon_ridge_by_M']['108']['cosine_centered']:+.3f}",
                flush=True,
            )

    out_npz = CACHE_DIR / "cr36_real_llm_beacon_maps.npz"
    tmp_npz = CACHE_DIR / "cr36_real_llm_beacon_maps.tmp.npz"
    np.savez(tmp_npz, **saved_arrays)
    tmp_npz.replace(out_npz)

    meta = {
        "study_id": "CAUSAL-RELAY-36",
        "claim_id": "C59",
        "pythia_revision": PYTHIA_REV,
        "pytorch_reference_parity_verified": False,
        "n_fit_events": 108,
        "n_disjoint_passive_events_per_species": 54,
        "n_val_events": 20,
        "passive_pca_k": PASSIVE_K,
        "beacon_sizes": list(BEACON_SIZES),
        "first_contact_6pair_geometry": pair_curves,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[CR36 extract] Saved {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB) in {meta['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
