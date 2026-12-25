#!/usr/bin/env python3
"""Extract & cache assets for CAUSAL-RELAY-21 (C44): Cross-family depth restoration
`SmolLM2-135M L{12,18} -> Qwen2.5-0.5B L{12,16,20}`.

Strictly uses `relay-neutral-align-v1` (128 neutral sentences, 1,424 fit / 204 val pairs,
0 overlap with v2 held-out or OOT), `relay-contextual-audit-v2`, and `relay-oot-paraphrase-v1`
(answer cue stripped via `strip_oot_cue`).
  1. Forwards SmolLM2-135M over `neutral (128)`, `v2 train (64)`, `v2 heldout (64)`, and `OOT (24)`
     capturing `L12` & `L18` blind sequences + 200-perm probe-null audit on `L12` & `L18`.
  2. Streams Qwen2.5-0.5B BF16 layers `0..11` ONLY (half the model) over `neutral (128)` to capture
     `Q_L12` neutral targets.
  3. Fits strictly zero-dictionary, zero-overlap neutral-corpus maps:
       * `S_L12 -> Q_L12` (layer-matched exact depth!)
       * `S_L18 -> Q_L12` (peak mid-late SmolLM2 -> Qwen L12)
       * `S_L12 -> Q_L24` (from cached `qwen_neutral_L24.npz` for `S12 -> Q20` control)
     (`S_L18 -> Q_L24` already lives in `causal_relay_15_cache/w_ctx_rev_mid_maps.npz`.)

Saves strictly to `$TMPDIR/causal_relay_21_cache/`. Zero new HF downloads.
Runs BEFORE any CAUSAL-RELAY-21 training or held-out/OOT evaluation.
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
from extract_causal_relay11_prefix import blind_probe_with_null, pack_ragged  # noqa: E402
from extract_causal_relay15_neutral_maps import fit_maps_for_layer  # noqa: E402
from extract_causal_relay17_oot_prefix import strip_oot_cue  # noqa: E402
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
from run_causal_relay06_residual_stitch import EXPECTED_NEUTRAL_SHA, QWEN_NEUTRAL_NPZ  # noqa: E402
from run_causal_relay_audit import forward_hooked  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_21_cache"
SRC_LAYERS = (12, 18)


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    # 1. SmolLM2-135M forward pass over neutral (128), v2 train (64), v2 heldout (64), OOT (24)
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))

    neu_fit: Dict[int, List[np.ndarray]] = {L: [] for L in SRC_LAYERS}
    neu_val: Dict[int, List[np.ndarray]] = {L: [] for L in SRC_LAYERS}
    print(f"[CR21 extract 1/3] SmolLM2-135M over {len(neu['sentences'])} neutral sentences...", flush=True)
    for r in neu["sentences"]:
        ids = s_tok.encode(r["text"])
        assert len(ids) == r["s_len"], r["id"]
        emb = s_eng.embed_tokens[ids].astype(np.float32)
        _, _, bnds = forward_hooked(s_eng, emb, capture_boundaries=True)
        dst = neu_fit if r["split"] == "fit" else neu_val
        for _qp, sp in r["aligned_pairs"]:
            for L in SRC_LAYERS:
                dst[L].append(bnds[L][int(sp)])

    tr_tasks = v2["train_tasks"]
    ho_tasks = v2["heldout_tasks"]
    oot_tasks = oot["tasks"]
    blind_oot_prompts = [strip_oot_cue(t) for t in oot_tasks]
    v2_caps: Dict[int, List[np.ndarray]] = {L: [] for L in SRC_LAYERS}
    oot_caps: Dict[int, List[np.ndarray]] = {L: [] for L in SRC_LAYERS}

    print(f"[CR21 extract 1/3] SmolLM2-135M blind prefixes: {len(tr_tasks)} tr + {len(ho_tasks)} ho + {len(oot_tasks)} oot...", flush=True)
    for t in tr_tasks + ho_tasks:
        ids = s_tok.encode(t["sender_prompt"])
        emb = s_eng.embed_tokens[ids].astype(np.float32)
        _, _, bnds = forward_hooked(s_eng, emb, capture_boundaries=True)
        for L in SRC_LAYERS:
            v2_caps[L].append(bnds[L].astype(np.float32).copy())
    for txt in blind_oot_prompts:
        ids = s_tok.encode(txt)
        emb = s_eng.embed_tokens[ids].astype(np.float32)
        _, _, bnds = forward_hooked(s_eng, emb, capture_boundaries=True)
        for L in SRC_LAYERS:
            oot_caps[L].append(bnds[L].astype(np.float32).copy())

    n_tr = len(tr_tasks)
    probe_audit = {}
    pfx_out: Dict[str, np.ndarray] = {}
    s_norms: Dict[str, Dict[str, float]] = {}
    for L in SRC_LAYERS:
        tr_arr, tr_lens = pack_ragged(v2_caps[L][:n_tr])
        ho_arr, ho_lens = pack_ragged(v2_caps[L][n_tr:])
        oot_arr, oot_lens = pack_ragged(oot_caps[L])
        pfx_out[f"tr_L{L}"] = tr_arr
        pfx_out[f"ho_L{L}"] = ho_arr
        pfx_out[f"oot_L{L}"] = oot_arr
        if L == SRC_LAYERS[0]:
            pfx_out["tr_lens"] = tr_lens
            pfx_out["ho_lens"] = ho_lens
            pfx_out["oot_lens"] = oot_lens
        p0 = [float(np.linalg.norm(h[0])) for h in v2_caps[L][n_tr:]]
        pr = [float(np.linalg.norm(x)) for h in v2_caps[L][n_tr:] for x in h[1:]]
        s_norms[f"L{L}"] = {"pos0_median": round(float(np.median(p0)), 2), "rest_median": round(float(np.median(pr)), 2)}
        tr_last = np.stack([h[-1] for h in v2_caps[L][:n_tr]], axis=0)
        ho_last = np.stack([h[-1] for h in v2_caps[L][n_tr:]], axis=0)
        tr_mean = np.stack([h.mean(0) for h in v2_caps[L][:n_tr]], axis=0)
        ho_mean = np.stack([h.mean(0) for h in v2_caps[L][n_tr:]], axis=0)
        probe_audit[f"last_L{L}"] = blind_probe_with_null(tr_last, ho_last, tr_tasks, ho_tasks, v2["train_pairs"], v2["heldout_pairs"], seed=24100 + L)
        probe_audit[f"mean_L{L}"] = blind_probe_with_null(tr_mean, ho_mean, tr_tasks, ho_tasks, v2["train_pairs"], v2["heldout_pairs"], seed=24200 + L)
        pl, pm = probe_audit[f"last_L{L}"], probe_audit[f"mean_L{L}"]
        print(f"  Probe last_L{L}: {pl['overall_pair_acc_pct']:.2f}% pf={pl['per_family_acc_pct']} null95={pl['null_p95_pct']}%", flush=True)
        print(f"  Probe mean_L{L}: {pm['overall_pair_acc_pct']:.2f}% pf={pm['per_family_acc_pct']} null95={pm['null_p95_pct']}%", flush=True)

    # Free SmolLM2-135M FP32 weights (~540 MB) before streaming Qwen2.5-0.5B BF16 layers
    del s_eng
    gc.collect()

    # 2. Stream Qwen2.5-0.5B layers 0..11 ONLY over neutral corpus (128 sentences)
    print(f"[CR21 extract 2/3] Streaming Qwen2.5-0.5B BF16 layers 0..11 over neutral corpus...", flush=True)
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
    for l_idx in range(12):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        neu_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in neu_states]
        del lw
        if (l_idx + 1) % 4 == 0:
            print(f"  Qwen layer {l_idx + 1}/12 ({time.perf_counter() - t0:.1f}s)", flush=True)
    del mm
    gc.collect()

    qf12_rows, qv12_rows = [], []
    for st, r in zip(neu_states, neu["sentences"]):
        dst = qf12_rows if r["split"] == "fit" else qv12_rows
        for qp, _sp in r["aligned_pairs"]:
            dst.append(st[int(qp)])
    Qf12 = np.stack(qf12_rows, axis=0).astype(np.float64)
    Qv12 = np.stack(qv12_rows, axis=0).astype(np.float64)

    qn24 = np.load(QWEN_NEUTRAL_NPZ)
    Qf24 = qn24["Q_fit"].astype(np.float64)
    Qv24 = qn24["Q_val"].astype(np.float64)

    # 3. Fit zero-dictionary, zero-overlap neutral-corpus maps
    print("[CR21 extract 3/3] Fitting S{12,18}->Q12 and S12->Q24 neutral maps...", flush=True)
    maps_out: Dict[str, np.ndarray] = {}
    layer_meta: Dict[str, dict] = {}
    for sL, qf, qv, tag in (
        (12, Qf12, Qv12, "S12_to_Q12"),
        (18, Qf12, Qv12, "S18_to_Q12"),
        (12, Qf24, Qv24, "S12_to_Q24"),
    ):
        Sf = np.stack(neu_fit[sL], axis=0).astype(np.float64)
        Sv = np.stack(neu_val[sL], axis=0).astype(np.float64)
        assert Sf.shape[0] == qf.shape[0] and Sv.shape[0] == qv.shape[0], (tag, Sf.shape, qf.shape, Sv.shape, qv.shape)
        arrs, m = fit_maps_for_layer(Sf, Sv, qf, qv, sL)
        for k, v in arrs.items():
            # Rename uniquely per pair (keep mu_S_L{sL} / c_S_L{sL} consistent too)
            if k.startswith("W_orth_S"):
                maps_out[f"W_orth_{tag}"] = v
            elif k.startswith("W_ridge_S"):
                maps_out[f"W_ridge_{tag}"] = v
            else:
                maps_out[k] = v
        layer_meta[tag] = m
        print(
            f"  {tag}: orth R2={m['orth_val_r2_centered']:.4f} cos_c={m['orth_val_cos_centered']:.4f} | "
            f"ridge(m={m['ridge_best_mult']}) R2={m['ridge_val_r2_centered']:.4f} cos_c={m['ridge_val_cos_centered']:.4f}",
            flush=True,
        )

    np.savez_compressed(CACHE_DIR / "sq_l12_prefix_and_maps.npz", **pfx_out, **maps_out)
    meta = {
        "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "smollm2_snd_norms": s_norms,
        "probe_audit_200perm": probe_audit,
        "maps": layer_meta,
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR21 extract] Done in {meta['extract_seconds']:.1f}s -> {CACHE_DIR / 'sq_l12_prefix_and_maps.npz'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
