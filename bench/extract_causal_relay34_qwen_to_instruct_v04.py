#!/usr/bin/env python3
"""Extract & cache `CAUSAL-RELAY-34` (C57) capable-sender x capable-receiver `2x2`
anchor-vs-chunk multi-slot pre-freeze `v0.4` dev-pilot features:
`Qwen/Qwen2.5-0.5B L18 -> Qwen/Qwen2.5-0.5B-Instruct L14` (`7ae55760...`).

DEVELOPMENT-ONLY PRE-FREEZE PILOT (`not_for_confirmatory_evaluation: true`,
`pytorch_reference_parity_verified: false`). Saves strictly to `$TMPDIR/causal_relay_34_cache/`.

Completes the `2x2` Sender-Capability x Receiver-Capability table on `DRAFT-K4-BUDGET` v0.4
(96 pairs / 192 prompts, 72/96 BPE-multiset-identical pairs):
  - C53 (`Weak SmolLM2 34.4% -> Strong Qwen2.5 68.8%`): sender B0_tx bottleneck (`H1 +0.0202`)
  - C54 (`Strong Qwen2.5 68.8% -> Weak SmolLM2 34.4%`): receiver B0_rx bottleneck (`H1 +0.0183`)
  - C57 (`Strong Qwen2.5-0.5B L18 -> Strong Qwen2.5-0.5B-Instruct L14`): two distinct checkpoints
    (base pretraining `060db649...` vs post-trained instruction checkpoint `7ae55760...`),
    zero-dict `relay-neutral-align-v1` maps `W_orth_Q18_to_QI14` and `W_ridge_Q18_to_QI14`,
    plus plain-text `B0` pre-screen on `Qwen2.5-0.5B-Instruct`.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"
SPLITS_DIR = BENCH_DIR / "splits"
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

import extract_causal_relay31_qwen_v04 as cr31_ext  # noqa: E402
from causal_relay_stats import canonical_json_sha256, file_sha256  # noqa: E402
from extract_causal_relay11_prefix import pack_ragged  # noqa: E402
from extract_causal_relay15_neutral_maps import fit_maps_for_layer  # noqa: E402
from extract_causal_relay26_qwen_instruct import INST_DIR, INST_REV, INST_SHAS  # noqa: E402
from extract_causal_relay30_v04_pilot import _b0_summary  # noqa: E402
from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # noqa: E402
from qwen25_streaming import (  # noqa: E402
    _layer_forward_single,
    _load_header,
    _load_qwen_layer,
    _rope_tables,
    bf16_bytes_to_f32,
    bf16_rows_to_f32,
    rmsnorm,
)
from run_causal_relay02 import QWEN_DIR, TMP_ROOT  # noqa: E402
from run_causal_relay06_residual_stitch import EXPECTED_NEUTRAL_SHA  # noqa: E402
from run_causal_relay_audit import log_softmax_f64  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_34_cache"
CR31_NPZ = TMP_ROOT / "causal_relay_31_cache" / "qwen_v04_anchor_vs_chunk.npz"
CR31_META = TMP_ROOT / "causal_relay_31_cache" / "meta.json"
SRC_LAYER = 18
DST_LAYER = 14


def ensure_qwen_instruct_cached() -> Path:
    INST_DIR.mkdir(parents=True, exist_ok=True)
    for fname, exp_sha in INST_SHAS.items():
        fpath = INST_DIR / fname
        if fpath.is_file() and file_sha256(fpath) == exp_sha:
            continue
        url = f"https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/{INST_REV}/{fname}"
        tmp_f = fpath.with_suffix(fpath.suffix + ".part")
        print(f"[CR34 extract] Downloading pinned {fname} from {url} ...", flush=True)
        urllib.request.urlretrieve(url, tmp_f)
        got = file_sha256(tmp_f)
        if got != exp_sha:
            tmp_f.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {fname}: got {got}, expected {exp_sha}")
        tmp_f.replace(fpath)
    return INST_DIR


def _stream_qwen_dir_states(
    model_dir: Path,
    seq_ids: List[List[int]],
    stop_layer: int,
    want_last_lps: bool = False,
) -> tuple[List[np.ndarray], List[np.ndarray]]:
    """Stream BF16 Qwen2 checkpoint layer-by-layer; return states at `stop_layer` (+ optional final log-probs)."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg["num_hidden_layers"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    hdr, bo, mm = _load_header(model_dir / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    max_len = max(len(s) for s in seq_ids)
    cos, sin = _rope_tables(max_len, head_dim, rope_theta)

    hs = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in seq_ids]
    captured: List[np.ndarray] = []
    max_l = num_layers if want_last_lps else stop_layer
    for l_idx in range(max_l):
        if l_idx == stop_layer:
            captured = [h.copy() for h in hs]
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        hs = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in hs]
        del lw
    if stop_layer == max_l:
        captured = [h.copy() for h in hs]

    lps: List[np.ndarray] = []
    if want_last_lps:
        norm_w = bf16_bytes_to_f32(mm, bo, hdr["model.norm.weight"])
        es, ee = emb_meta["data_offsets"]
        u16_emb = mm[bo + int(es) : bo + int(ee)].view(np.uint16).reshape(tuple(emb_meta["shape"]))
        hn_mat = np.stack([rmsnorm(h[-1:], norm_w, eps)[0] for h in hs], axis=0)
        vocab = u16_emb.shape[0]
        logits_mat = np.empty((len(hs), vocab), dtype=np.float32)
        for r0 in range(0, vocab, 16384):
            r1 = min(vocab, r0 + 16384)
            eb = (u16_emb[r0:r1].astype(np.uint32) << 16).view(np.float32)
            logits_mat[:, r0:r1] = hn_mat @ eb.T
        lps = [log_softmax_f64(logits_mat[i]) for i in range(len(hs))]
    del mm
    gc.collect()
    return captured, lps


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = CACHE_DIR / "qwen_to_instruct_v04.npz"
    out_meta = CACHE_DIR / "meta.json"

    if not (CR31_NPZ.is_file() and CR31_META.is_file()):
        print("[CR34 extract] Building CR31 Qwen2.5 L18 v0.4 sender cache first...", flush=True)
        cr31_ext.main()

    ensure_qwen_instruct_cached()

    assert file_sha256(POOL_PATH) == EXPECTED_POOL_FILE_SHA
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    assert pool["canonical_sha256"] == EXPECTED_POOL_CANON_SHA
    assert pool["not_for_confirmatory_evaluation"] is True

    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA

    tr_items = [t for t in pool["tasks"] if t["split"] == "development_train"]
    va_items = [t for t in pool["tasks"] if t["split"] == "development_validation"]
    assert len(tr_items) == 128 and len(va_items) == 64

    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    qi_tok = ExactBPETokenizer(str(INST_DIR / "tokenizer.json"))

    neu_q_ids = [q_tok.encode(r["text"]) for r in neu["sentences"]]
    neu_qi_ids = [qi_tok.encode(r["text"]) for r in neu["sentences"]]
    for r, sq, sqi in zip(neu["sentences"], neu_q_ids, neu_qi_ids):
        assert sq == sqi and len(sq) == r["q_len"], f"Tokenizer mismatch on {r['id']}"

    # 1. Neutral Qwen2.5-0.5B L18 -> Qwen2.5-0.5B-Instruct L14 map (post-BOS interior tokens 1..L-1)
    print("[CR34 extract 1/3] Streaming base Qwen2.5 L18 neutral states (128 sentences)...", flush=True)
    q18_neu, _ = _stream_qwen_dir_states(QWEN_DIR, neu_q_ids, stop_layer=SRC_LAYER, want_last_lps=False)
    xf_rows, xv_rows = [], []
    for r, h in zip(neu["sentences"], q18_neu):
        (xf_rows if r["split"] == "fit" else xv_rows).append(h[1:].astype(np.float64))
    Xf = np.concatenate(xf_rows, axis=0)
    Xv = np.concatenate(xv_rows, axis=0)
    del q18_neu, xf_rows, xv_rows
    gc.collect()

    print("[CR34 extract 2/3] Streaming Qwen2.5-0.5B-Instruct L14 neutral + v0.4 rx prefix + val B0...", flush=True)
    rx_texts = [it["receiver_prefix"] + it["receiver_bridge"].rstrip() for it in tr_items + va_items]
    uniq_rx = sorted(set(rx_texts))
    rx_idx_map = {txt: i for i, txt in enumerate(uniq_rx)}
    uniq_rx_ids = [qi_tok.encode(txt) for txt in uniq_rx]
    va_b0_ids = [qi_tok.encode(it["oracle_text"].rstrip()) for it in va_items]

    all_qi_seqs = neu_qi_ids + uniq_rx_ids + va_b0_ids
    n_neu = len(neu_qi_ids)
    n_urx = len(uniq_rx_ids)

    # Stream QI L14 for neutral + uniq_rx, and full 24L for va_b0_ids
    qi14_neu_rx, _ = _stream_qwen_dir_states(INST_DIR, neu_qi_ids + uniq_rx_ids, stop_layer=DST_LAYER, want_last_lps=False)
    _, va_qi_lps = _stream_qwen_dir_states(INST_DIR, va_b0_ids, stop_layer=DST_LAYER, want_last_lps=True)
    del all_qi_seqs

    yf_rows, yv_rows = [], []
    for r, h in zip(neu["sentences"], qi14_neu_rx[:n_neu]):
        (yf_rows if r["split"] == "fit" else yv_rows).append(h[1:].astype(np.float64))
    Yf = np.concatenate(yf_rows, axis=0)
    Yv = np.concatenate(yv_rows, axis=0)
    rx_qi14_uniq = [h.astype(np.float32) for h in qi14_neu_rx[n_neu : n_neu + n_urx]]
    del qi14_neu_rx, yf_rows, yv_rows
    gc.collect()

    mu_q18 = Xf.mean(axis=0)
    Xf_c = Xf - mu_q18
    Xv_c = Xv - mu_q18
    c_q18 = float(np.median(np.linalg.norm(Xf_c, axis=1)))
    Xf_n = Xf_c / c_q18
    Xv_n = Xv_c / c_q18
    rms_q18 = float(np.sqrt(np.mean(np.sum(Xf_n * Xf_n, axis=1))))

    arrs_map, map_meta = fit_maps_for_layer(Xf_n, Xv_n, Yf, Yv, SRC_LAYER)
    w_orth = arrs_map[f"W_orth_S{SRC_LAYER}"]
    w_ridge = arrs_map[f"W_ridge_S{SRC_LAYER}"]
    print(
        f"[CR34 extract 3/3] Neutral Q18->QI14 ({Xf.shape[0]} fit / {Xv.shape[0]} val): "
        f"orth R^2={map_meta['orth_val_r2_centered']:.4f} | ridge R^2={map_meta['ridge_val_r2_centered']:.4f}",
        flush=True,
    )

    for it in va_items:
        ti = qi_tok.encode(" " + it["target"])
        ai = qi_tok.encode(" " + it["alt_target"])
        assert len(ti) == 1 and len(ai) == 1
        it["qi_target_id"] = int(ti[0])
        it["qi_alt_id"] = int(ai[0])
    qi_b0 = _b0_summary(
        va_qi_lps,
        va_items,
        [it["qi_target_id"] for it in va_items],
        [it["qi_alt_id"] for it in va_items],
    )
    print(
        f"  [B0 Qwen2.5-0.5B-Instruct] T1/T5={qi_b0['top1_pct']:.2f}/{qi_b0['top5_pct']:.2f}% "
        f"bin={qi_b0['binary_pair_acc_pct']:.2f}% logP={qi_b0['mean_target_logp']:.3f}",
        flush=True,
    )

    m31 = json.loads(CR31_META.read_text(encoding="utf-8"))
    c31 = np.load(CR31_NPZ)

    tr_rx = [rx_qi14_uniq[rx_idx_map[it["receiver_prefix"] + it["receiver_bridge"].rstrip()]] for it in tr_items]
    va_rx = [rx_qi14_uniq[rx_idx_map[it["receiver_prefix"] + it["receiver_bridge"].rstrip()]] for it in va_items]
    tr_rx_pad, tr_rx_lens = pack_ragged(tr_rx)
    va_rx_pad, va_rx_lens = pack_ragged(va_rx)

    arrays: Dict[str, np.ndarray] = {
        "tr_anchors4": c31["tr_anchors4"].astype(np.float32),
        "va_anchors4": c31["va_anchors4"].astype(np.float32),
        "tr_anchor_mean1": c31["tr_anchor_mean1"].astype(np.float32),
        "va_anchor_mean1": c31["va_anchor_mean1"].astype(np.float32),
        "tr_chunks4": c31["tr_chunks4"].astype(np.float32),
        "va_chunks4": c31["va_chunks4"].astype(np.float32),
        "tr_chunk_mean1": c31["tr_chunk_mean1"].astype(np.float32),
        "va_chunk_mean1": c31["va_chunk_mean1"].astype(np.float32),
        "tr_QI14": tr_rx_pad,
        "tr_lens": tr_rx_lens,
        "va_QI14": va_rx_pad,
        "va_lens": va_rx_lens,
        "mu_Q_L18": mu_q18.astype(np.float32),
        "c_Q_L18": np.array([c_q18], dtype=np.float32),
        "W_orth_Q18_to_QI14": w_orth,
        "W_ridge_Q18_to_QI14": w_ridge,
    }
    tmp_npz = CACHE_DIR / "qwen_to_instruct_v04.tmp.npz"
    np.savez(tmp_npz, **arrays)
    tmp_npz.replace(out_npz)

    meta = {
        "study_id": "CAUSAL-RELAY-34",
        "claim_id": "C57",
        "status": "development_only_pre_freeze_pilot",
        "not_for_confirmatory_evaluation": True,
        "pool_file_sha256": EXPECTED_POOL_FILE_SHA,
        "pool_canonical_sha256": EXPECTED_POOL_CANON_SHA,
        "sender_repo": "Qwen/Qwen2.5-0.5B",
        "receiver_repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "receiver_revision": INST_REV,
        "src_layer": SRC_LAYER,
        "dst_layer": DST_LAYER,
        "n_neutral_fit_tokens": int(Xf.shape[0]),
        "n_neutral_val_tokens": int(Xv.shape[0]),
        "map_Q18_to_QI14": map_meta,
        "b0_plain_text_val": {
            "smollm2_135m": m31["b0_plain_text_val"]["smollm2_135m"],
            "qwen25_05b": m31["b0_plain_text_val"]["qwen25_05b"],
            "qwen25_05b_instruct": qi_b0,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[CR34 extract] Saved {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB) in {meta['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
