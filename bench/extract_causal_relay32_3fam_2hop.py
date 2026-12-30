#!/usr/bin/env python3
"""Extract & cache assets for `CAUSAL-RELAY-32` (C55): First 3-Family Zero-Text 2-Hop Causal
Relay Chain (`Pythia-70M GPT-NeoX L4 -> 4L Qwen2.5-0.5B [L14..L17] -> 6L SmolLM2-135M L24`).

PARITY DISCLOSURE: `pytorch_reference_parity_verified: false` (PyTorch/Transformers/Safetensors
absent on Android Termux; pinned manifest at `bench/dev/pythia70m_checkpoint_manifest.json`).

Zero-dictionary, zero-overlap neutral-corpus construction (`relay-neutral-align-v1`):
  1. Fits `Qwen2.5-0.5B L14 -> SmolLM2-135M L24` (`W_ridge_Q14_to_S24`) and
     `Qwen2.5-0.5B L18 -> SmolLM2-135M L24` (`W_ridge_Q18_to_S24`) on the 1,424 fit / 204 val
     byte-exact neutral pairs, and records the neutral fit-split mean `Qwen2.5 L14` `pos 0`
     attention sink (`sink_Q14`) and mean `mu_Q14`.
  2. Executes the TRUE 3-family zero-text Hop-1 latent propagation through 4 real frozen
     `Qwen2.5-0.5B` GQA+QKV-bias+SwiGLU+RMSNorm layers (`L14, L15, L16, L17` -> boundary `L18`)
     with NO text tokens and NO receiver prompt:
       - Ridge Hop-1: `q14_r = mu_Q14 + (p4_k4 - mu_P4) @ W_ridge_P4_to_Q14`
         `[sink_Q14; q14_r]` (`[5, 896]`) -> `Qwen L14..L17` -> `q18_r = h_out[1:5]` (`[4, 896]`)
       - Orth Hop-1 (RMS-matched `s_orth * W_orth_P4_to_Q14`):
         `q14_o = mu_Q14 + (p4_k4 - mu_P4) @ (s_orth * W_orth_P4_to_Q14)`
         `[sink_Q14; q14_o]` (`[5, 896]`) -> `Qwen L14..L17` -> `q18_o = h_out[1:5]` (`[4, 896]`)
       - Linear 0-Layer Hop-1 control (`q14_r`, bypassing `Qwen L14..L17` entirely!)
     across `v2` train (64), `v2` heldout (64), and `OOT` passive/paraphrase (24).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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

import extract_causal_relay23_qs_depths as cr23_ext  # noqa: E402
import extract_causal_relay27_pythia as cr27_ext  # noqa: E402
import extract_causal_relay29_pythia_smol as cr29_ext  # noqa: E402
from causal_relay_stats import canonical_json_sha256  # noqa: E402
from extract_causal_relay16_neutral_maps import fit_qs_maps  # noqa: E402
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
from run_causal_relay02 import EXPECTED_SPLIT_SHA, QWEN_DIR, TMP_ROOT  # noqa: E402
from run_causal_relay04_stitching import EXPECTED_OOT_SHA  # noqa: E402
from run_causal_relay06_residual_stitch import EXPECTED_NEUTRAL_SHA  # noqa: E402
from run_causal_relay_audit import forward_hooked  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_32_cache"
CR23_NPZ = TMP_ROOT / "causal_relay_23_cache" / "qs_depths_and_maps.npz"
CR27_NPZ = TMP_ROOT / "causal_relay_27_cache" / "pythia70m_to_qwen_maps.npz"
CR27_META = TMP_ROOT / "causal_relay_27_cache" / "meta.json"
CR29_NPZ = TMP_ROOT / "causal_relay_29_cache" / "pythia70m_to_smollm2_maps.npz"


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not CR23_NPZ.is_file():
        cr23_ext.main()
    if not (CR27_NPZ.is_file() and CR27_META.is_file()):
        cr27_ext.main()
    if not CR29_NPZ.is_file():
        cr29_ext.main()

    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    c27 = np.load(CR27_NPZ)
    c27_meta = json.loads(CR27_META.read_text(encoding="utf-8"))

    # 1. SmolLM2-135M L24 neutral targets over 128 neutral sentences
    print("[CR32 extract 1/3] SmolLM2-135M L24 neutral targets (128 sentences)...", flush=True)
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    sf24_rows, sv24_rows = [], []
    for r in neu["sentences"]:
        ids = s_tok.encode(r["text"])
        assert len(ids) == r["s_len"], r["id"]
        _, _, bnds = forward_hooked(s_eng, s_eng.embed_tokens[ids].astype(np.float32), capture_boundaries=True)
        dst = sf24_rows if r["split"] == "fit" else sv24_rows
        for _qp, sp in r["aligned_pairs"]:
            dst.append(bnds[24][int(sp)])
    Sf24 = np.stack(sf24_rows, axis=0).astype(np.float64)
    Sv24 = np.stack(sv24_rows, axis=0).astype(np.float64)
    del s_eng
    gc.collect()

    # 2. Stream Qwen2.5-0.5B BF16 L0..L18 on neutral corpus AND run Hop-1 zero-text L14..L17 pass
    print("[CR32 extract 2/3] Streaming Qwen2.5-0.5B L0..L18 neutral + zero-text Hop-1 [L14..L17] on Pythia L4 tail4...", flush=True)
    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    neu_seqs = [q_tok.encode(r["text"]) for r in neu["sentences"]]
    for r, sq in zip(neu["sentences"], neu_seqs):
        assert len(sq) == r["q_len"], r["id"]

    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    hdr, bo, mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    max_len = max(5, max(len(s) for s in neu_seqs))
    cos, sin = _rope_tables(max_len, head_dim, rope_theta)

    neu_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in neu_seqs]
    q14_neu_caps: List[np.ndarray] = []
    q18_neu_caps: List[np.ndarray] = []
    sink_Q14 = np.zeros((896,), dtype=np.float32)
    mu_Q14_hop1 = np.zeros((896,), dtype=np.float32)

    mu_P4 = c27["mu_P_L4"].astype(np.float32)
    W_r_p4_q14 = c27["W_ridge_P4_to_Q14"].astype(np.float32)
    s_orth_p4_q14 = np.float32(float(c27_meta["maps"]["P4_to_Q14"]["s_orth"]))
    W_o_p4_q14_scaled = (s_orth_p4_q14 * c27["W_orth_P4_to_Q14"].astype(np.float32)).astype(np.float32)

    hop_r_states: Dict[str, List[np.ndarray]] = {}
    hop_o_states: Dict[str, List[np.ndarray]] = {}
    q14_lin_out: Dict[str, np.ndarray] = {}

    for l_idx in range(18):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        neu_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in neu_states]
        if l_idx + 1 == 14:
            q14_neu_caps = [h.copy() for h in neu_states]
            fit_sinks = []
            qf14_tmp = []
            for st, r in zip(q14_neu_caps, neu["sentences"]):
                if r["split"] == "fit":
                    fit_sinks.append(st[0].astype(np.float64))
                    for qp, _sp in r["aligned_pairs"]:
                        qf14_tmp.append(st[int(qp)].astype(np.float64))
            sink_Q14 = np.mean(np.stack(fit_sinks, axis=0), axis=0).astype(np.float32)
            mu_Q14_hop1 = np.mean(np.stack(qf14_tmp, axis=0), axis=0).astype(np.float32)
            print(f"  Captured Q14 neutral: sink_Q14_norm={float(np.linalg.norm(sink_Q14)):.1f}, ||mu_Q14||={float(np.linalg.norm(mu_Q14_hop1)):.2f}", flush=True)
            for sk in ("tr", "ho", "oot"):
                p4_arr = c27[f"{sk}_P4_tail4"].astype(np.float32)
                q14_r_batch = (mu_Q14_hop1[None, None, :] + (p4_arr - mu_P4[None, None, :]) @ W_r_p4_q14).astype(np.float32)
                q14_o_batch = (mu_Q14_hop1[None, None, :] + (p4_arr - mu_P4[None, None, :]) @ W_o_p4_q14_scaled).astype(np.float32)
                q14_lin_out[f"{sk}_q14_lin_k4"] = q14_r_batch
                hop_r_states[sk] = [np.concatenate([sink_Q14[None, :], q14_r_batch[i]], axis=0).astype(np.float32) for i in range(p4_arr.shape[0])]
                hop_o_states[sk] = [np.concatenate([sink_Q14[None, :], q14_o_batch[i]], axis=0).astype(np.float32) for i in range(p4_arr.shape[0])]
        elif l_idx >= 14:
            for sk in ("tr", "ho", "oot"):
                hop_r_states[sk] = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in hop_r_states[sk]]
                hop_o_states[sk] = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in hop_o_states[sk]]
            if l_idx + 1 == 18:
                q18_neu_caps = [h.copy() for h in neu_states]
        del lw
        if (l_idx + 1) in (6, 12, 14, 18):
            print(f"  Qwen layer {l_idx + 1}/18 ({time.perf_counter() - t0:.1f}s)", flush=True)
    del mm, neu_states
    gc.collect()

    # 3. Fit Q14 -> S24 and Q18 -> S24 neutral maps
    print("[CR32 extract 3/3] Fitting Q14->S24 & Q18->S24 zero-dict neutral maps...", flush=True)
    def _split_q(caps: List[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        qf, qv = [], []
        for st, r in zip(caps, neu["sentences"]):
            dst = qf if r["split"] == "fit" else qv
            for qp, _sp in r["aligned_pairs"]:
                dst.append(st[int(qp)])
        return np.stack(qf, axis=0).astype(np.float64), np.stack(qv, axis=0).astype(np.float64)

    Qf14, Qv14 = _split_q(q14_neu_caps)
    Qf18, Qv18 = _split_q(q18_neu_caps)
    arr14, m_q14_s24 = fit_qs_maps(Qf14, Qv14, Sf24, Sv24, 14)
    arr18, m_q18_s24 = fit_qs_maps(Qf18, Qv18, Sf24, Sv24, 18)
    print(f"  Q14->S24 ridge R^2={m_q14_s24['ridge_val_r2_centered']:.4f} | Q18->S24 ridge R^2={m_q18_s24['ridge_val_r2_centered']:.4f}", flush=True)

    q18_hop_out: Dict[str, np.ndarray] = {}
    hop_norms: Dict[str, Any] = {}
    for sk in ("tr", "ho", "oot"):
        r_k4 = np.stack([h[1:5].astype(np.float32).copy() for h in hop_r_states[sk]], axis=0)
        o_k4 = np.stack([h[1:5].astype(np.float32).copy() for h in hop_o_states[sk]], axis=0)
        q18_hop_out[f"{sk}_q18_ridge_k4"] = r_k4
        q18_hop_out[f"{sk}_q18_orth_k4"] = o_k4
        hop_norms[sk] = {
            "q14_ridge_med_norm": round(float(np.median(np.linalg.norm(q14_lin_out[f"{sk}_q14_lin_k4"], axis=2))), 3),
            "q18_ridge_med_norm": round(float(np.median(np.linalg.norm(r_k4, axis=2))), 3),
            "q18_orth_med_norm": round(float(np.median(np.linalg.norm(o_k4, axis=2))), 3),
        }
        print(f"  Hop-1 {sk}: {hop_norms[sk]}", flush=True)

    out_npz = CACHE_DIR / "cr32_3fam_2hop.npz"
    np.savez_compressed(
        out_npz,
        sink_Q14=sink_Q14,
        mu_Q_L14=arr14["mu_Q_L14"],
        c_Q_L14=arr14["c_Q_L14"],
        W_orth_Q14_to_S24=arr14["W_orth_Q14"],
        W_ridge_Q14_to_S24=arr14["W_ridge_Q14"],
        mu_Q_L18=arr18["mu_Q_L18"],
        c_Q_L18=arr18["c_Q_L18"],
        W_orth_Q18_to_S24=arr18["W_orth_Q18"],
        W_ridge_Q18_to_S24=arr18["W_ridge_Q18"],
        **q14_lin_out,
        **q18_hop_out,
    )
    meta = {
        "pythia_repo": "EleutherAI/pythia-70m",
        "pythia_revision": c27_meta["pythia_revision"],
        "pytorch_reference_parity_verified": False,
        "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "sink_Q14_norm": round(float(np.linalg.norm(sink_Q14)), 3),
        "s_orth_P4_to_Q14": float(s_orth_p4_q14),
        "P4_to_Q14": c27_meta["maps"]["P4_to_Q14"],
        "Q14_to_S24": m_q14_s24,
        "Q18_to_S24": m_q18_s24,
        "hop_norms": hop_norms,
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR32 extract] Done in {meta['extract_seconds']:.1f}s -> {out_npz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
