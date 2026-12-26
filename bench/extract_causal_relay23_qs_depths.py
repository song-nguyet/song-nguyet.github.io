#!/usr/bin/env python3
"""Extract & cache zero-dictionary neutral-corpus maps and SmolLM2 receiver bounds
for CAUSAL-RELAY-23 (C46): Symmetric Q->S cross-family depth ladder
`Qwen2.5-0.5B L12 -> SmolLM2-135M L{12,18,24}`.

Strictly uses `relay-neutral-align-v1` (128 neutral sentences, 1,424 fit / 204 val pairs,
zero overlap with v2 held-out or OOT):
  1. Streams Qwen2.5-0.5B BF16 layers `0..11` over `neutral (128)` -> `Q_L12`.
  2. Forwards SmolLM2-135M over `neutral (128)` -> `S_L12, S_L18` (cross-checks `S_L24`),
     and over `v2 train (64)`, `v2 heldout (64)`, and `OOT (24)` receiver prompts
     (`t["receiver_prefix"] + t["receiver_bridge"]`) -> `rx_L{12,18,24}`.
  3. Fits `W_ridge_Q12_to_S12`, `W_ridge_Q12_to_S18` (plus diagnostic `W_orth_*`) via
     `fit_qs_maps` (compression 896 -> 576 favors Ridge per C39/C40).

Sender blind prefixes (`tr_L12`, `ho_L12`, `oot_L12`) and `Q12 -> S24` (`W_ridge_Q12`,
`R^2=0.5462`) are already cached in `causal_relay_11_cache/`, `causal_relay_17_cache/`,
and `causal_relay_16_cache/`.

Saves strictly to `$TMPDIR/causal_relay_23_cache/`. Zero new HF downloads.
Runs BEFORE any CAUSAL-RELAY-23 training or held-out/OOT evaluation.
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

CACHE_DIR = TMP_ROOT / "causal_relay_23_cache"
DST_LAYERS = (12, 18, 24)


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    # 1. Stream Qwen2.5-0.5B layers 0..11 over neutral corpus -> Q_L12
    print("[CR23 extract 1/3] Streaming Qwen2.5-0.5B BF16 layers 0..11 over neutral corpus...", flush=True)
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
    states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in neu_seqs]
    for l_idx in range(12):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in states]
        del lw
        if (l_idx + 1) % 4 == 0:
            print(f"  Qwen layer {l_idx + 1}/12 ({time.perf_counter() - t0:.1f}s)", flush=True)
    del mm
    gc.collect()

    qf_rows, qv_rows = [], []
    for st, r in zip(states, neu["sentences"]):
        dst = qf_rows if r["split"] == "fit" else qv_rows
        for qp, _sp in r["aligned_pairs"]:
            dst.append(st[int(qp)])
    Qf12 = np.stack(qf_rows, axis=0).astype(np.float64)
    Qv12 = np.stack(qv_rows, axis=0).astype(np.float64)

    # 2. Forward SmolLM2-135M over neutral (128) + v2 train/heldout + OOT receiver prompts
    print("[CR23 extract 2/3] Forwarding SmolLM2-135M for neutral targets & L{12,18,24} rx bounds...", flush=True)
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))

    sf_by_L: Dict[int, List[np.ndarray]] = {L: [] for L in (12, 18)}
    sv_by_L: Dict[int, List[np.ndarray]] = {L: [] for L in (12, 18)}
    for r in neu["sentences"]:
        ids = s_tok.encode(r["text"])
        assert len(ids) == r["s_len"], r["id"]
        _, _, bnds = forward_hooked(s_eng, s_eng.embed_tokens[ids].astype(np.float32), capture_boundaries=True)
        for L in (12, 18):
            dst = sf_by_L[L] if r["split"] == "fit" else sv_by_L[L]
            for _qp, sp in r["aligned_pairs"]:
                dst.append(bnds[L][int(sp)])

    out_npz: Dict[str, np.ndarray] = {}
    rx_norms: Dict[str, Dict[str, float]] = {}
    for sp_name, tasks in (("tr", v2["train_tasks"]), ("ho", v2["heldout_tasks"]), ("oot", oot["tasks"])):
        caps: Dict[int, List[np.ndarray]] = {L: [] for L in DST_LAYERS}
        for t in tasks:
            rx_ids = s_tok.encode(t["receiver_prefix"] + t["receiver_bridge"])
            _, _, bnds = forward_hooked(s_eng, s_eng.embed_tokens[rx_ids].astype(np.float32), capture_boundaries=True)
            for L in DST_LAYERS:
                caps[L].append(bnds[L].astype(np.float32).copy())
        for L in DST_LAYERS:
            arr, lens = pack_ragged(caps[L])
            out_npz[f"{sp_name}_rx_L{L}"] = arr
            if L == DST_LAYERS[0]:
                out_npz[f"{sp_name}_rx_lens"] = lens
            if sp_name == "tr":
                p0 = [float(np.linalg.norm(h[0])) for h in caps[L]]
                pr = [float(np.linalg.norm(x)) for h in caps[L] for x in h[1:]]
                rx_norms[f"L{L}"] = {"pos0_median": round(float(np.median(p0)), 2), "rest_median": round(float(np.median(pr)), 2)}
    del s_eng
    gc.collect()

    # Cross-check CR17 OOT rx_L24 consistency
    cr17 = np.load(TMP_ROOT / "causal_relay_17_cache" / "oot_blind_qwen_smol.npz")
    max_oot_diff = float(np.max(np.abs(out_npz["oot_rx_L24"] - cr17["oot_rx_L24"])))
    assert max_oot_diff < 1e-4, f"oot_rx_L24 mismatch vs CR17: {max_oot_diff}"

    # 3. Fit Q12 -> S{12,18} neutral maps (compression 896 -> 576)
    print("[CR23 extract 3/3] Fitting Q12->S{12,18} neutral maps...", flush=True)
    layer_meta: Dict[str, dict] = {}
    for dL in (12, 18):
        Sf = np.stack(sf_by_L[dL], axis=0).astype(np.float64)
        Sv = np.stack(sv_by_L[dL], axis=0).astype(np.float64)
        arrs, m = fit_qs_maps(Qf12, Qv12, Sf, Sv, 12)
        for k, v in arrs.items():
            if k == "W_orth_Q12":
                out_npz[f"W_orth_Q12_to_S{dL}"] = v
            elif k == "W_ridge_Q12":
                out_npz[f"W_ridge_Q12_to_S{dL}"] = v
            else:
                out_npz[k] = v
        layer_meta[f"Q12_to_S{dL}"] = m
        print(
            f"  Q12_to_S{dL}: orth R2={m['orth_val_r2_centered']:.4f} cos_c={m['orth_val_cos_centered']:.4f} | "
            f"ridge(m={m['ridge_best_mult']}) R2={m['ridge_val_r2_centered']:.4f} cos_c={m['ridge_val_cos_centered']:.4f}",
            flush=True,
        )

    cr16 = np.load(TMP_ROOT / "causal_relay_16_cache" / "w_ctx_qs_mid_maps.npz")
    mu_diff = float(np.max(np.abs(out_npz["mu_Q_L12"] - cr16["mu_Q_L12"])))
    c_diff = float(abs(float(out_npz["c_Q_L12"][0]) - float(cr16["c_Q_L12"][0])))
    assert mu_diff < 1e-4 and c_diff < 1e-4, (mu_diff, c_diff)

    out_path = CACHE_DIR / "qs_depths_and_maps.npz"
    np.savez_compressed(out_path, **out_npz)
    meta = {
        "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "smollm2_rx_norms": rx_norms,
        "maps": layer_meta,
        "cr16_mu_max_diff": round(mu_diff, 8),
        "cr16_c_diff": round(c_diff, 8),
        "cr17_oot_rx_l24_max_diff": round(max_oot_diff, 8),
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR23 extract] Done in {meta['extract_seconds']:.1f}s | mu_diff={mu_diff:.2e} oot_rx_diff={max_oot_diff:.2e} -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
