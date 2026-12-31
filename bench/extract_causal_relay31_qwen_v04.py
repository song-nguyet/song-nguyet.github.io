#!/usr/bin/env python3
"""Extract & cache `CAUSAL-RELAY-31` (C54) capable-sender `2x2` anchor-vs-chunk multi-slot
dev-pilot features (`Qwen2.5-0.5B L18 -> SmolLM2-135M L24` on `DRAFT-K4-BUDGET` v0.4).

DEVELOPMENT-ONLY PRE-FREEZE PILOT (`not_for_confirmatory_evaluation: true`,
`pytorch_reference_parity_verified: false` — Pythia-70M PyTorch reference parity remains unrun
on Android Termux; see `bench/dev/pythia70m_checkpoint_manifest.json`). Saves strictly to
`$TMPDIR/causal_relay_31_cache/`.

Directly tests the two concrete bottlenecks isolated by C53 (`SmolLM2-135M B0 = 34.38%` vs
`Qwen2.5-0.5B B0 = 68.75%`, plus 20-token uniform chunk blur):
  1. Upgrades sender to `Qwen2.5-0.5B L18` (solves 4/4 ordered v0.4 families in plain text B0)
     relaying into `SmolLM2-135M L24` (`6L` remaining, zero-dict neutral `W_ridge_Q18_to_S24`).
  2. Extracts a clean `2x2` matched-token pooling representation on `v0.4` (128 train / 64 val):
     - `anchors4`:     `[pt[-1] for pt in np.array_split(h[1:], 4)]` (4 quarter-end causal
                       summary states, ending with final question-closing state `h[-1]`)
     - `anchor_mean1`: `anchors4.mean(axis=0, keepdims=True)` (exact mean of those 4 tokens!)
     - `chunks4`:      `[pt.mean(0) for pt in np.array_split(h[1:-1], 4)]` (exact C53 100%
                       interior uniform chunk-mean pooling)
     - `chunk_mean1`:  `h[1:-1].mean(axis=0, keepdims=True)` (exact C53 100% interior mean!)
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
POOL_PATH = BENCH_DIR / "dev" / "causal_relay_draft_k4_budget_pool_v0.4.json"
EXPECTED_POOL_FILE_SHA = "26e1c03adb1eb70de2a05ebb0a8cb63570a88fc476a0ae65e8750f6c66db6509"
EXPECTED_POOL_CANON_SHA = "349d823b7cdff3528f2654d3d8724994f60c950349add717792998ca61b587b6"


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

import extract_causal_relay16_neutral_maps as cr16_ext  # noqa: E402
from causal_relay_stats import file_sha256  # noqa: E402
from extract_causal_relay11_prefix import pack_ragged  # noqa: E402
from extract_causal_relay30_v04_pilot import C53_FAMILIES, _b0_summary, _qwen_last_lps  # noqa: E402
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
    bf16_bytes_to_f32,
    bf16_rows_to_f32,
)
from run_causal_relay02 import QWEN_DIR, TMP_ROOT  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_31_cache"
CR16_NPZ = TMP_ROOT / "causal_relay_16_cache" / "w_ctx_qs_mid_maps.npz"
CR16_META = TMP_ROOT / "causal_relay_16_cache" / "meta.json"
SRC_LAYER = 18
DST_LAYER = 24


def _pool_anchor_and_chunk_slots(h_layer: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(anchors4 [4,D], anchor_mean1 [1,D], chunks4 [4,D], chunk_mean1 [1,D])`."""
    assert h_layer.shape[0] >= 6, f"Sequence too short: {h_layer.shape}"
    post_bos = h_layer[1:].astype(np.float32)
    q_parts = np.array_split(post_bos, 4, axis=0)
    assert all(pt.shape[0] >= 1 for pt in q_parts)
    anchors4 = np.stack([pt[-1] for pt in q_parts], axis=0).astype(np.float32)
    anchor_mean1 = anchors4.mean(axis=0, keepdims=True).astype(np.float32)

    interior = h_layer[1:-1].astype(np.float32)
    c_parts = np.array_split(interior, 4, axis=0)
    assert all(pt.shape[0] >= 1 for pt in c_parts)
    chunks4 = np.stack([pt.mean(axis=0) for pt in c_parts], axis=0).astype(np.float32)
    chunk_mean1 = interior.mean(axis=0, keepdims=True).astype(np.float32)
    return anchors4, anchor_mean1, chunks4, chunk_mean1


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not (CR16_NPZ.is_file() and CR16_META.is_file()):
        print("[CR31 extract] CR16 Q18->S24 neutral maps cache missing; building via extract_causal_relay16_neutral_maps...", flush=True)
        cr16_ext.main()

    assert file_sha256(POOL_PATH) == EXPECTED_POOL_FILE_SHA, "v0.4 pool file SHA mismatch!"
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    assert pool["canonical_sha256"] == EXPECTED_POOL_CANON_SHA, "v0.4 canonical SHA mismatch!"
    assert pool["not_for_confirmatory_evaluation"] is True

    tr_items = [t for t in pool["tasks"] if t["split"] == "development_train"]
    va_items = [t for t in pool["tasks"] if t["split"] == "development_validation"]
    assert len(tr_items) == 128 and len(va_items) == 64

    cr30_meta_path = TMP_ROOT / "causal_relay_30_cache" / "meta.json"
    reuse_s_b0 = None
    reuse_q_b0 = None
    if cr30_meta_path.is_file():
        m30 = json.loads(cr30_meta_path.read_text(encoding="utf-8"))
        if m30.get("pool_file_sha256") == EXPECTED_POOL_FILE_SHA and m30.get("pool_canonical_sha256") == EXPECTED_POOL_CANON_SHA:
            reuse_s_b0 = m30.get("b0_plain_text_val", {}).get("smollm2_135m")
            reuse_q_b0 = m30.get("b0_plain_text_val", {}).get("qwen25_05b")

    # 1. SmolLM2-135M L24 receiver prefix (deduplicated) + plain-text B0 on 64 val oracle_texts
    print(f"[CR31 extract 1/2] SmolLM2-135M L{DST_LAYER} rx prefix (reuse_CR30_Smol_B0={reuse_s_b0 is not None})...", flush=True)
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    rx_texts = [it["receiver_prefix"] + it["receiver_bridge"].rstrip() for it in tr_items + va_items]
    uniq_rx = sorted(set(rx_texts))
    rx_idx_map = {txt: i for i, txt in enumerate(uniq_rx)}
    rx_l24_uniq: List[np.ndarray] = []
    for txt in uniq_rx:
        r_ids = s_tok.encode(txt)
        _, _, bnds = forward_hooked(s_eng, s_eng.embed_tokens[r_ids].astype(np.float32), capture_boundaries=True)
        rx_l24_uniq.append(bnds[DST_LAYER].astype(np.float32))

    if reuse_s_b0 is not None:
        s_b0 = reuse_s_b0
    else:
        s_b0_lps, s_tids, s_aids = [], [], []
        for it in va_items:
            o_ids = s_tok.encode(it["oracle_text"].rstrip())
            logits_o, _, _ = forward_hooked(s_eng, s_eng.embed_tokens[o_ids].astype(np.float32), capture_boundaries=False)
            s_b0_lps.append(log_softmax_f64(logits_o).astype(np.float32))
            t_id = s_tok.encode(" " + it["target"])
            a_id = s_tok.encode(" " + it["alt_target"])
            assert len(t_id) == 1 and len(a_id) == 1
            s_tids.append(int(t_id[0]))
            s_aids.append(int(a_id[0]))
        s_b0 = _b0_summary(s_b0_lps, va_items, s_tids, s_aids)
    print(f"  SmolLM2-135M B0 val: T1/T5={s_b0['top1_pct']:.1f}/{s_b0['top5_pct']:.1f}% bin={s_b0['binary_pair_acc_pct']:.1f}% logP={s_b0['mean_target_logp']:+.3f}", flush=True)
    del s_eng
    gc.collect()

    # 2. Qwen2.5-0.5B BF16 streaming L0..L18 on 192 sender_prompts (+ B0 reuse from CR30 if SHA-verified, else L0..L24)

    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    all_items = tr_items + va_items
    snd_seqs = [q_tok.encode(it["sender_prompt"]) for it in all_items]
    va_b0_seqs = [q_tok.encode(it["oracle_text"].rstrip()) for it in va_items] if reuse_q_b0 is None else []
    q_tids = [int(q_tok.encode(" " + it["target"])[0]) for it in va_items]
    q_aids = [int(q_tok.encode(" " + it["alt_target"])[0]) for it in va_items]

    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    num_layers = int(cfg["num_hidden_layers"])
    target_layers = SRC_LAYER if reuse_q_b0 is not None else num_layers
    print(f"[CR31 extract 2/2] Streaming Qwen2.5-0.5B BF16 L0..L{target_layers} (reuse_CR30_B0={reuse_q_b0 is not None})...", flush=True)
    hdr, bo, mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    final_norm = bf16_bytes_to_f32(mm, bo, hdr["model.norm.weight"])
    max_len = max(len(s) for s in snd_seqs + va_b0_seqs)
    cos, sin = _rope_tables(max_len, head_dim, rope_theta)

    step_ckpt = CACHE_DIR / "_qwen_stream_ckpt.npz"
    start_l = 0
    snd_l18: List[np.ndarray] = []
    if step_ckpt.is_file():
        zck = np.load(step_ckpt)
        start_l = int(zck["done_layers"][0])
        snd_lens = [int(x) for x in zck["snd_lens"]]
        snd_arr = zck["snd_arr"]
        snd_states = [snd_arr[i, :snd_lens[i]].astype(np.float32).copy() for i in range(len(snd_lens))] if start_l < SRC_LAYER else []
        if start_l >= SRC_LAYER:
            snd_l18 = [snd_arr[i, :snd_lens[i]].astype(np.float32).copy() for i in range(len(snd_lens))]
        if reuse_q_b0 is None:
            b0_lens = [int(x) for x in zck["b0_lens"]]
            b0_arr = zck["b0_arr"]
            b0_states = [b0_arr[i, :b0_lens[i]].astype(np.float32).copy() for i in range(len(b0_lens))]
        else:
            b0_states = []
        print(f"  [RESUMED Qwen streaming from layer {start_l}/{target_layers}]", flush=True)
    else:
        snd_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in snd_seqs]
        b0_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in va_b0_seqs] if reuse_q_b0 is None else []

    for l_idx in range(start_l, target_layers):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        if l_idx < SRC_LAYER:
            snd_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in snd_states]
            if l_idx + 1 == SRC_LAYER:
                snd_l18 = [h.copy() for h in snd_states]
        if reuse_q_b0 is None:
            b0_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in b0_states]
        del lw
        if (l_idx + 1) % 2 == 0 or l_idx + 1 == SRC_LAYER or l_idx + 1 == target_layers:
            cur_s = snd_l18 if (l_idx + 1) >= SRC_LAYER else snd_states
            s_arr, s_lens = pack_ragged(cur_s)
            save_kw: Dict[str, Any] = {"done_layers": np.array([l_idx + 1], dtype=np.int32), "snd_arr": s_arr, "snd_lens": s_lens}
            if reuse_q_b0 is None:
                b_arr, b_lens = pack_ragged(b0_states)
                save_kw["b0_arr"] = b_arr
                save_kw["b0_lens"] = b_lens
            tmp_z = CACHE_DIR / "_qwen_stream_ckpt_tmp.npz"
            np.savez(tmp_z, **save_kw)
            tmp_z.replace(step_ckpt)
            print(f"  Qwen layer {l_idx + 1}/{target_layers} checkpointed ({time.perf_counter() - t0:.1f}s)", flush=True)
        if l_idx + 1 == SRC_LAYER and snd_states:
            del snd_states
            snd_states = []

    if reuse_q_b0 is not None:
        q_b0 = reuse_q_b0
    else:
        es, ee = emb_meta["data_offsets"]
        V, D = (int(x) for x in emb_meta["shape"])
        emb_u16 = mm[bo + int(es) : bo + int(ee)].view(np.uint16).reshape(V, D)
        q_b0_lps = _qwen_last_lps(b0_states, final_norm, emb_u16, eps)
        q_b0 = _b0_summary(q_b0_lps, va_items, q_tids, q_aids)
    print(f"  Qwen2.5-0.5B B0 val: T1/T5={q_b0['top1_pct']:.1f}/{q_b0['top5_pct']:.1f}% bin={q_b0['binary_pair_acc_pct']:.1f}% logP={q_b0['mean_target_logp']:+.3f}", flush=True)
    del mm
    gc.collect()
    step_ckpt.unlink(missing_ok=True)

    n_tr = len(tr_items)
    tr_a4, tr_am1, tr_c4, tr_cm1 = [], [], [], []
    va_a4, va_am1, va_c4, va_cm1 = [], [], [], []
    for idx, h18 in enumerate(snd_l18):
        a4, am1, c4, cm1 = _pool_anchor_and_chunk_slots(h18)
        if idx < n_tr:
            tr_a4.append(a4)
            tr_am1.append(am1)
            tr_c4.append(c4)
            tr_cm1.append(cm1)
        else:
            va_a4.append(a4)
            va_am1.append(am1)
            va_c4.append(c4)
            va_cm1.append(cm1)

    all_rx = [rx_l24_uniq[rx_idx_map[txt]] for txt in rx_texts]
    tr_rx_arr, tr_rx_lens = pack_ragged(all_rx[:n_tr])
    va_rx_arr, va_rx_lens = pack_ragged(all_rx[n_tr:])

    out_npz = CACHE_DIR / "qwen_v04_anchor_vs_chunk.npz"
    np.savez_compressed(
        out_npz,
        tr_anchors4=np.stack(tr_a4, axis=0),
        va_anchors4=np.stack(va_a4, axis=0),
        tr_anchor_mean1=np.stack(tr_am1, axis=0),
        va_anchor_mean1=np.stack(va_am1, axis=0),
        tr_chunks4=np.stack(tr_c4, axis=0),
        va_chunks4=np.stack(va_c4, axis=0),
        tr_chunk_mean1=np.stack(tr_cm1, axis=0),
        va_chunk_mean1=np.stack(va_cm1, axis=0),
        tr_rx_L24=tr_rx_arr,
        tr_rx_lens=tr_rx_lens,
        va_rx_L24=va_rx_arr,
        va_rx_lens=va_rx_lens,
    )
    meta: Dict[str, Any] = {
        "pool_file_sha256": EXPECTED_POOL_FILE_SHA,
        "pool_canonical_sha256": EXPECTED_POOL_CANON_SHA,
        "status": "development_only_pre_freeze_package",
        "not_for_confirmatory_evaluation": True,
        "pytorch_reference_parity_verified": False,
        "src_model": "Qwen/Qwen2.5-0.5B",
        "dst_model": "HuggingFaceTB/SmolLM2-135M",
        "src_layer": SRC_LAYER,
        "dst_layer": DST_LAYER,
        "n_unique_rx_prefixes": len(uniq_rx),
        "families": list(C53_FAMILIES),
        "b0_plain_text_val": {"smollm2_135m": s_b0, "qwen25_05b": q_b0},
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR31 extract] Done in {meta['extract_seconds']:.1f}s -> {out_npz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
