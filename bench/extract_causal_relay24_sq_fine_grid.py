#!/usr/bin/env python3
"""Extract & cache neutral-corpus maps `S18 -> Q{14,18}` and `Qwen2.5 L14` receiver bounds
for CAUSAL-RELAY-24 (C47): Fine-grid `SmolLM2-135M L18 -> Qwen2.5-0.5B L{14,16,18}` +
scale-matched `W_ridge` vs `W_orth` at `Q16`.

Strictly uses `relay-neutral-align-v1` (128 neutral sentences, 1,424 fit / 204 val pairs,
zero overlap with v2 held-out or OOT) plus receiver prompts for `rx_L14` (cross-checks
`rx_L16` against `qwen_recv_bounds.npz`).
Saves strictly to `$TMPDIR/causal_relay_24_cache/`. Zero new HF downloads.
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
from extract_causal_relay11_prefix import pack_ragged  # noqa: E402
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
from run_causal_relay02 import EXPECTED_SPLIT_SHA, QWEN_DIR, TMP_ROOT  # noqa: E402
from run_causal_relay04_stitching import EXPECTED_OOT_SHA  # noqa: E402
from run_causal_relay06_residual_stitch import EXPECTED_NEUTRAL_SHA  # noqa: E402
from run_causal_relay08_reverse_w2s import QWEN_RECV_NPZ  # noqa: E402
from run_causal_relay_audit import forward_hooked  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_24_cache"
SRC_LAYER = 18
MAP_DST_LAYERS = (14, 18)


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    # 1. SmolLM2-135M L18 over neutral (128)
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    sf_rows: List[np.ndarray] = []
    sv_rows: List[np.ndarray] = []
    print(f"[CR24 extract 1/3] SmolLM2-135M L{SRC_LAYER} over {len(neu['sentences'])} neutral sentences...", flush=True)
    for r in neu["sentences"]:
        ids = s_tok.encode(r["text"])
        assert len(ids) == r["s_len"], r["id"]
        _, _, bnds = forward_hooked(s_eng, s_eng.embed_tokens[ids].astype(np.float32), capture_boundaries=True)
        dst = sf_rows if r["split"] == "fit" else sv_rows
        for _qp, sp in r["aligned_pairs"]:
            dst.append(bnds[SRC_LAYER][int(sp)])
    Sf = np.stack(sf_rows, axis=0).astype(np.float64)
    Sv = np.stack(sv_rows, axis=0).astype(np.float64)
    del s_eng
    gc.collect()

    # 2. Stream Qwen2.5-0.5B BF16 layers 0..17 over neutral (128) + receiver prompts (for L14 bounds + L16 check)
    print("[CR24 extract 2/3] Streaming Qwen2.5-0.5B BF16 L0..L17 over neutral & L0..L15 over rx prompts...", flush=True)
    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    neu_seqs = [q_tok.encode(r["text"]) for r in neu["sentences"]]
    for r, sq in zip(neu["sentences"], neu_seqs):
        assert len(sq) == r["q_len"], r["id"]
    tr_rx_seqs = [q_tok.encode(t["receiver_prefix"] + t["receiver_bridge"]) for t in v2["train_tasks"]]
    ho_rx_seqs = [q_tok.encode(t["receiver_prefix"] + t["receiver_bridge"]) for t in v2["heldout_tasks"]]
    oot_rx_seqs = [q_tok.encode(t["receiver_prefix"] + t["receiver_bridge"]) for t in oot["tasks"]]

    all_seqs = neu_seqs + tr_rx_seqs + ho_rx_seqs + oot_rx_seqs
    n_neu = len(neu_seqs)
    n_tr, n_ho, n_oot = len(tr_rx_seqs), len(ho_rx_seqs), len(oot_rx_seqs)
    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    hdr, bo, mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    cos, sin = _rope_tables(max(len(s) for s in all_seqs), head_dim, rope_theta)

    neu_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in neu_seqs]
    rx_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in tr_rx_seqs + ho_rx_seqs + oot_rx_seqs]
    q_neu_caps: Dict[int, List[np.ndarray]] = {}
    rx_l14_caps: List[np.ndarray] = []
    rx_l16_chk: List[np.ndarray] = []

    for l_idx in range(18):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        neu_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in neu_states]
        if l_idx < 16:
            rx_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in rx_states]
        del lw
        layer_id = l_idx + 1
        if layer_id in MAP_DST_LAYERS:
            q_neu_caps[layer_id] = [h.copy() for h in neu_states]
        if layer_id == 14:
            rx_l14_caps = [h.copy() for h in rx_states]
        if layer_id == 16:
            rx_l16_chk = [h.copy() for h in rx_states]
        if layer_id % 4 == 0 or layer_id == 18:
            print(f"  Qwen layer {layer_id}/18 ({time.perf_counter() - t0:.1f}s)", flush=True)
    del mm
    gc.collect()

    out_npz: Dict[str, np.ndarray] = {}
    tr_arr, tr_lens = pack_ragged(rx_l14_caps[:n_tr])
    ho_arr, ho_lens = pack_ragged(rx_l14_caps[n_tr : n_tr + n_ho])
    oot_arr, oot_lens = pack_ragged(rx_l14_caps[n_tr + n_ho :])
    out_npz.update({"tr_L14": tr_arr, "tr_lens": tr_lens, "ho_L14": ho_arr, "ho_lens": ho_lens, "oot_L14": oot_arr, "oot_lens": oot_lens})

    # Sanity cross-check L16 rx bounds against cached qwen_recv_bounds.npz
    qz = np.load(QWEN_RECV_NPZ)
    tr16_chk, _ = pack_ragged(rx_l16_chk[:n_tr])
    max_l16_diff = float(np.max(np.abs(tr16_chk - qz["tr_L16"])))
    assert max_l16_diff < 1e-3, f"tr_L16 mismatch vs qwen_recv_bounds.npz: {max_l16_diff}"

    # 3. Fit S18 -> Q{14,18} neutral maps
    print("[CR24 extract 3/3] Fitting S18->Q{14,18} neutral maps...", flush=True)
    maps_meta: Dict[str, dict] = {}
    for dL in MAP_DST_LAYERS:
        qf_rows, qv_rows = [], []
        for st, r in zip(q_neu_caps[dL], neu["sentences"]):
            dst = qf_rows if r["split"] == "fit" else qv_rows
            for qp, _sp in r["aligned_pairs"]:
                dst.append(st[int(qp)])
        Qf = np.stack(qf_rows, axis=0).astype(np.float64)
        Qv = np.stack(qv_rows, axis=0).astype(np.float64)
        arrs, m = fit_maps_for_layer(Sf, Sv, Qf, Qv, SRC_LAYER)
        for k, v in arrs.items():
            if k.startswith("W_orth_S"):
                out_npz[f"W_orth_S18_to_Q{dL}"] = v
            elif k.startswith("W_ridge_S"):
                out_npz[f"W_ridge_S18_to_Q{dL}"] = v
            else:
                out_npz[k] = v
        maps_meta[f"S18_to_Q{dL}"] = m
        print(
            f"  S18_to_Q{dL}: orth R2={m['orth_val_r2_centered']:.4f} cos_c={m['orth_val_cos_centered']:.4f} | "
            f"ridge(m={m['ridge_best_mult']}) R2={m['ridge_val_r2_centered']:.4f} cos_c={m['ridge_val_cos_centered']:.4f}",
            flush=True,
        )

    cr21 = np.load(TMP_ROOT / "causal_relay_21_cache" / "sq_l12_prefix_and_maps.npz")
    mu_diff = float(np.max(np.abs(out_npz["mu_S_L18"] - cr21["mu_S_L18"])))
    c_diff = float(abs(float(out_npz["c_S_L18"][0]) - float(cr21["c_S_L18"][0])))
    assert mu_diff < 1e-4 and c_diff < 1e-4, (mu_diff, c_diff)

    out_path = CACHE_DIR / "sq_fine_grid_and_maps.npz"
    np.savez_compressed(out_path, **out_npz)
    meta = {
        "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "maps": maps_meta,
        "cr21_mu_max_diff": round(mu_diff, 8),
        "cr21_c_diff": round(c_diff, 8),
        "qwen_rx_l16_max_diff": round(max_l16_diff, 8),
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR24 extract] Done in {meta['extract_seconds']:.1f}s | mu_diff={mu_diff:.2e} l16_diff={max_l16_diff:.2e} -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
