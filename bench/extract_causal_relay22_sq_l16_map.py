#!/usr/bin/env python3
"""Extract & cache the zero-dictionary neutral-corpus map `SmolLM2-135M L18 -> Qwen2.5-0.5B L16`
for CAUSAL-RELAY-22 (C45): Cross-family sweet-spot depth ladder `S18 -> Q{12,16,20}`.

Strictly uses `relay-neutral-align-v1` (128 neutral sentences, 1,424 fit / 204 val pairs,
zero overlap with v2 held-out or OOT):
  1. Forwards SmolLM2-135M over `neutral (128)` capturing `S_L18`.
  2. Streams Qwen2.5-0.5B BF16 layers `0..15` over `neutral (128)` capturing `Q_L16`.
  3. Fits `W_orth_S18_to_Q16` (and diagnostic `W_ridge_S18_to_Q16`) via `fit_maps_for_layer`.

Prefix sequences (`tr_L18`, `ho_L18`, `oot_L18`), `S18->Q12` (`R^2=0.3813`), `S18->Q24`
(`R^2=0.0137`), and Qwen2.5 receiver bounds at `L{12,16,20}` are already cached in
`causal_relay_21_cache/`, `causal_relay_15_cache/`, and `causal_relay_08_cache/`.

Saves strictly to `$TMPDIR/causal_relay_22_cache/`. Zero new HF downloads.
Runs BEFORE any CAUSAL-RELAY-22 training or held-out/OOT evaluation.
"""
from __future__ import annotations

import gc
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
from extract_causal_relay15_neutral_maps import fit_maps_for_layer  # noqa: E402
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
from run_causal_relay02 import QWEN_DIR, TMP_ROOT  # noqa: E402
from run_causal_relay06_residual_stitch import EXPECTED_NEUTRAL_SHA  # noqa: E402
from run_causal_relay_audit import forward_hooked  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_22_cache"
SRC_LAYER = 18
DST_LAYER = 16


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA

    # 1. SmolLM2-135M forward pass over neutral (128) -> S_L18
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    sf_rows: List[np.ndarray] = []
    sv_rows: List[np.ndarray] = []
    print(f"[CR22 extract 1/3] SmolLM2-135M L{SRC_LAYER} over {len(neu['sentences'])} neutral sentences...", flush=True)
    for r in neu["sentences"]:
        ids = s_tok.encode(r["text"])
        assert len(ids) == r["s_len"], r["id"]
        emb = s_eng.embed_tokens[ids].astype(np.float32)
        _, _, bnds = forward_hooked(s_eng, emb, capture_boundaries=True)
        dst = sf_rows if r["split"] == "fit" else sv_rows
        for _qp, sp in r["aligned_pairs"]:
            dst.append(bnds[SRC_LAYER][int(sp)])
    del s_eng
    gc.collect()

    # 2. Stream Qwen2.5-0.5B BF16 layers 0..15 over neutral (128) -> Q_L16
    print(f"[CR22 extract 2/3] Streaming Qwen2.5-0.5B BF16 layers 0..{DST_LAYER - 1} over neutral corpus...", flush=True)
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
    cos, sin = _rope_tables(max(len(s) for s in neu_seqs), head_dim, rope_theta)
    neu_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in neu_seqs]
    for l_idx in range(DST_LAYER):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        neu_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in neu_states]
        del lw
        if (l_idx + 1) % 4 == 0:
            print(f"  Qwen layer {l_idx + 1}/{DST_LAYER} ({time.perf_counter() - t0:.1f}s)", flush=True)
    del mm
    gc.collect()

    qf_rows, qv_rows = [], []
    for st, r in zip(neu_states, neu["sentences"]):
        dst = qf_rows if r["split"] == "fit" else qv_rows
        for qp, _sp in r["aligned_pairs"]:
            dst.append(st[int(qp)])

    Sf = np.stack(sf_rows, axis=0).astype(np.float64)
    Sv = np.stack(sv_rows, axis=0).astype(np.float64)
    Qf = np.stack(qf_rows, axis=0).astype(np.float64)
    Qv = np.stack(qv_rows, axis=0).astype(np.float64)
    assert Sf.shape[0] == Qf.shape[0] and Sv.shape[0] == Qv.shape[0]

    # 3. Fit zero-dictionary, zero-overlap S18 -> Q16 neutral maps
    print("[CR22 extract 3/3] Fitting S18->Q16 neutral maps...", flush=True)
    arrs, m = fit_maps_for_layer(Sf, Sv, Qf, Qv, SRC_LAYER)
    maps_out: Dict[str, np.ndarray] = {}
    for k, v in arrs.items():
        if k.startswith("W_orth_S"):
            maps_out["W_orth_S18_to_Q16"] = v
        elif k.startswith("W_ridge_S"):
            maps_out["W_ridge_S18_to_Q16"] = v
        else:
            maps_out[k] = v

    # Cross-check S18 centering consistency with CR21 cache
    cr21 = np.load(TMP_ROOT / "causal_relay_21_cache" / "sq_l12_prefix_and_maps.npz")
    max_mu_diff = float(np.max(np.abs(maps_out["mu_S_L18"] - cr21["mu_S_L18"])))
    max_c_diff = float(abs(float(maps_out["c_S_L18"][0]) - float(cr21["c_S_L18"][0])))
    assert max_mu_diff < 1e-4 and max_c_diff < 1e-4, (max_mu_diff, max_c_diff)

    out_npz = CACHE_DIR / "s18_to_q16_map.npz"
    np.savez_compressed(out_npz, **maps_out)
    meta = {
        "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "n_fit_pairs": int(Sf.shape[0]),
        "n_val_pairs": int(Sv.shape[0]),
        "map_S18_to_Q16": m,
        "cr21_mu_max_diff": round(max_mu_diff, 8),
        "cr21_c_diff": round(max_c_diff, 8),
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  S18_to_Q16: orth R2={m['orth_val_r2_centered']:.4f} cos_c={m['orth_val_cos_centered']:.4f} "
        f"| ridge(m={m['ridge_best_mult']}) R2={m['ridge_val_r2_centered']:.4f} cos_c={m['ridge_val_cos_centered']:.4f} "
        f"| mu_diff={max_mu_diff:.2e}",
        flush=True,
    )
    print(f"[CR22 extract] Done in {meta['extract_seconds']:.1f}s -> {out_npz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
