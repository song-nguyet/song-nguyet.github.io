#!/usr/bin/env python3
"""Extract & cache assets for CAUSAL-RELAY-18 (C41):
  1. Fit neutral-corpus Q_L12 -> S_L18 alignment map (`W_ridge_Q12_S18`, `W_orth_Q12_S18`)
     strictly on `relay-neutral-align-v1` (1,424 fit / 204 val byte-exact pairs, 0 overlap with v2/OOT),
     plus the neutral fit-split mean `SmolLM2 L18` pos0 attention sink (`19.9k`-norm).
  2. Run the TRUE 2-hop zero-text blind premise pass through 6 real frozen SmolLM2-135M layers (`L18..L23`):
       Qwen2.5 L12 `tail4` -> `mu_S18 + (q - mu_Q12) @ W_ridge_Q12_S18`
       -> `[sink_S18_neutral, s18_k4]` -> `SmolLM2 L18..L23` (NO text, NO question tokens!)
       -> `s24_k4` (`[4, 576]`, 4,608 B FP16)
     for `v2 train (64)`, `v2 heldout (64)`, and `OOT (24)`.
  3. Compute `Qwen2.5-0.5B` plain-text `context_anchor` copy-head audit (`HA00..HA07`, n=16)
     over the FULL 151,936-vocab `lm_head` (apples-to-apples with `Q12_*_Q20` receivers).

Saves strictly to `$TMPDIR/causal_relay_18_cache/`. Zero new HF downloads.
Runs BEFORE any CAUSAL-RELAY-18 training or held-out/OOT relay evaluation.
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
    bf16_bytes_to_f32,
    bf16_rows_to_f32,
    rmsnorm,
)
from run_causal_relay02 import EXPECTED_SPLIT_SHA, QWEN_DIR, TMP_ROOT  # noqa: E402
from run_causal_relay06_residual_stitch import EXPECTED_NEUTRAL_SHA  # noqa: E402
from run_causal_relay08_reverse_w2s import load_qwen_emb_f32_mmap  # noqa: E402
from run_causal_relay11_blind_prefix import PREFIX_CACHE_NPZ, load_prefix_seqs  # noqa: E402
from run_causal_relay12_k4_dualbasis import select_k4_slots  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_18_cache"
OOT_CACHE_NPZ = TMP_ROOT / "causal_relay_17_cache" / "oot_blind_qwen_smol.npz"


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA

    # 1. SmolLM2 L18 neutral targets + fit-split mean pos0 sink (also capture L24 RMS norm diagnostic)
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    S18_fit_rows, S18_val_rows, S24_val_norms, fit_sinks = [], [], [], []
    print(f"[CR18 extract 1/3] SmolLM2 L18 neutral targets & sink over {len(neu['sentences'])} sentences...", flush=True)
    for r in neu["sentences"]:
        ids = s_tok.encode(r["text"])
        assert len(ids) == r["s_len"], r["id"]
        emb = s_eng.embed_tokens[ids].astype(np.float32)
        _, _, bnds = forward_hooked(s_eng, emb, capture_boundaries=True)
        if r["split"] == "fit":
            fit_sinks.append(bnds[18][0].astype(np.float64))
            for _qp, sp in r["aligned_pairs"]:
                S18_fit_rows.append(bnds[18][int(sp)])
        else:
            for _qp, sp in r["aligned_pairs"]:
                S18_val_rows.append(bnds[18][int(sp)])
                S24_val_norms.append(float(np.linalg.norm(bnds[24][int(sp)])))
    Sf18 = np.stack(S18_fit_rows, axis=0).astype(np.float64)
    Sv18 = np.stack(S18_val_rows, axis=0).astype(np.float64)
    mu_S18 = Sf18.mean(0).astype(np.float32)
    c_S18 = float(np.median(np.linalg.norm(Sf18 - mu_S18[None, :], axis=1)))
    sink_S18 = np.mean(np.stack(fit_sinks, axis=0), axis=0).astype(np.float32)
    print(
        f"  S18 fit={Sf18.shape} val={Sv18.shape} c_S18={c_S18:.2f} "
        f"sink_S18_norm={float(np.linalg.norm(sink_S18)):.1f} real_S24_med_norm={float(np.median(S24_val_norms)):.1f} "
        f"({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # 2. Qwen2.5 BF16 streaming through L12 on neutral corpus (plus L24 on 16 HA* copy-head prompts)
    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    neu_seqs = [q_tok.encode(r["text"]) for r in neu["sentences"]]
    for r, sq in zip(neu["sentences"], neu_seqs):
        assert len(sq) == r["q_len"], r["id"]
    anc_tasks = [t for t in v2["heldout_tasks"] if t["family"] == "context_anchor"]
    assert len(anc_tasks) == 16
    anc_seqs = [q_tok.encode(t["sender_prompt"] + " " + t["receiver_prefix"] + t["receiver_bridge"]) for t in anc_tasks]
    all_seqs = neu_seqs + anc_seqs

    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg["num_hidden_layers"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    hdr, bo, mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    final_norm = bf16_bytes_to_f32(mm, bo, hdr["model.norm.weight"])
    cos, sin = _rope_tables(max(len(s) for s in all_seqs), head_dim, rope_theta)

    print(f"[CR18 extract 2/3] Streaming Qwen2.5 BF16 (neutral L1..L12, HA* copy-head L1..L24)...", flush=True)
    neu_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in neu_seqs]
    anc_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in anc_seqs]
    q12_neu_caps: List[np.ndarray] = []
    for l_idx in range(num_layers):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        if l_idx < 12:
            neu_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in neu_states]
            if l_idx == 11:
                q12_neu_caps = [h.copy() for h in neu_states]
                del neu_states
        anc_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in anc_states]
        del lw
        if (l_idx + 1) % 6 == 0:
            print(f"  Qwen layer {l_idx + 1}/{num_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Fit Q12 -> S18 map strictly on neutral corpus
    qf_rows, qv_rows = [], []
    for st, r in zip(q12_neu_caps, neu["sentences"]):
        dst = qf_rows if r["split"] == "fit" else qv_rows
        for qp, _sp in r["aligned_pairs"]:
            dst.append(st[int(qp)])
    Qf12 = np.stack(qf_rows, axis=0).astype(np.float64)
    Qv12 = np.stack(qv_rows, axis=0).astype(np.float64)
    arrs, m_q12_s18 = fit_qs_maps(Qf12, Qv12, Sf18, Sv18, 12)
    print(
        f"  Q_L12->S_L18: orth R2={m_q12_s18['orth_val_r2_centered']:.4f} cos_c={m_q12_s18['orth_val_cos_centered']:.4f} | "
        f"ridge(m={m_q12_s18['ridge_best_mult']}) R2={m_q12_s18['ridge_val_r2_centered']:.4f} cos_c={m_q12_s18['ridge_val_cos_centered']:.4f}",
        flush=True,
    )

    # Qwen2.5 plain-text HA* copy-head audit (full 151,936 vocab, apples-to-apples with Q12_*_Q20)
    q_emb_mm = load_qwen_emb_f32_mmap(create_if_missing=True)
    hn_anc = np.stack([rmsnorm(h[-1:], final_norm, eps)[0] for h in anc_states], axis=0).astype(np.float32)
    logits_anc = hn_anc @ np.asarray(q_emb_mm).T
    alt_gt = alt_t1 = alt_t5 = tgt_t5 = 0
    diffs = []
    for i, t in enumerate(anc_tasks):
        lp = log_softmax_f64(logits_anc[i])
        yi = int(q_tok.encode(" " + t["target"])[0])
        ai = int(q_tok.encode(" " + t["alt_target"])[0])
        alt_gt += int(lp[ai] > lp[yi])
        alt_t1 += int(int(np.sum(lp > lp[ai])) + 1 == 1)
        alt_t5 += int(int(np.sum(lp > lp[ai])) + 1 <= 5)
        tgt_t5 += int(int(np.sum(lp > lp[yi])) + 1 <= 5)
        diffs.append(float(lp[ai] - lp[yi]))
    q_copy_anc = {
        "n": len(anc_tasks),
        "alt_gt_tgt_pct": round(100.0 * alt_gt / len(anc_tasks), 2),
        "alt_top1_pct": round(100.0 * alt_t1 / len(anc_tasks), 2),
        "alt_top5_pct": round(100.0 * alt_t5 / len(anc_tasks), 2),
        "tgt_top5_pct": round(100.0 * tgt_t5 / len(anc_tasks), 2),
        "alt_minus_tgt_logp": round(float(np.mean(diffs)), 4),
    }
    print(f"  Qwen2.5 plain-text ctx_anc copy-head (151,936w): {q_copy_anc}", flush=True)

    # 3. TRUE 2-hop zero-text blind premise pass through 6 real frozen SmolLM2 layers (L18..L23)
    print("[CR18 extract 3/3] Running 2-hop blind pass Q12 -> W_ridge -> SmolLM2[L18..L23] -> s24 (0 text, 0 question)...", flush=True)
    mu_Q12 = arrs["mu_Q_L12"]
    W_ridge_q12_s18 = arrs["W_ridge_Q12"]
    pz = np.load(PREFIX_CACHE_NPZ)
    oz = np.load(OOT_CACHE_NPZ)
    splits = {
        "tr": [select_k4_slots(s, "tail4") for s in load_prefix_seqs(pz, "tr", 12)],
        "ho": [select_k4_slots(s, "tail4") for s in load_prefix_seqs(pz, "ho", 12)],
        "oot": [
            oz["oot_L12"][i, : int(oz["oot_lens"][i])].astype(np.float32)
            for i in range(int(oz["oot_lens"].shape[0]))
        ],
    }
    splits["oot"] = [select_k4_slots(s, "tail4") for s in splits["oot"]]

    s24_out: Dict[str, np.ndarray] = {}
    hop_norms: Dict[str, dict] = {}
    for sk, seq_list in splits.items():
        hop_rows = []
        s18_norms, s24_norms = [], []
        for q_k4 in seq_list:
            s18 = (mu_S18[None, :] + (q_k4 - mu_Q12[None, :]) @ W_ridge_q12_s18).astype(np.float32)
            s18_norms.append(float(np.median(np.linalg.norm(s18, axis=1))))
            h_in = np.concatenate([sink_S18[None, :], s18], axis=0).astype(np.float32)
            _, h_out, _ = forward_hooked(s_eng, h_in, start_layer=18, end_layer=24)
            s24 = h_out[1:5].astype(np.float32).copy()
            s24_norms.append(float(np.median(np.linalg.norm(s24, axis=1))))
            hop_rows.append(s24)
        s24_out[f"{sk}_s24_k4"] = np.stack(hop_rows, axis=0)
        hop_norms[sk] = {
            "s18_med_norm": round(float(np.median(s18_norms)), 2),
            "s24_med_norm": round(float(np.median(s24_norms)), 2),
        }
        print(f"  2-hop {sk}: {s24_out[f'{sk}_s24_k4'].shape} | s18_norm={hop_norms[sk]['s18_med_norm']} -> s24_norm={hop_norms[sk]['s24_med_norm']}", flush=True)

    # Check cosine/norm diagnostics against neutral real S18/S24 (sanity check)
    np.savez_compressed(
        CACHE_DIR / "cr18_2hop_and_maps.npz",
        mu_Q_L12=mu_Q12,
        c_Q_L12=arrs["c_Q_L12"],
        rms_Q_L12=arrs["rms_Q_L12"],
        W_orth_Q12_S18=arrs["W_orth_Q12"],
        W_ridge_Q12_S18=W_ridge_q12_s18,
        mu_S18=mu_S18,
        c_S18=np.array([c_S18], dtype=np.float32),
        sink_S18=sink_S18,
        **s24_out,
    )
    meta = {
        "corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "n_fit_pairs": int(Sf18.shape[0]),
        "n_val_pairs": int(Sv18.shape[0]),
        "Q12_to_S18": m_q12_s18,
        "S18_c_med_norm": round(c_S18, 4),
        "sink_S18_norm": round(float(np.linalg.norm(sink_S18)), 2),
        "real_S24_val_med_norm": round(float(np.median(S24_val_norms)), 2),
        "hop_norms": hop_norms,
        "qwen_plain_text_ctx_anc_copy_head_151936w": q_copy_anc,
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR18 extract] Done in {meta['extract_seconds']:.1f}s -> {CACHE_DIR / 'cr18_2hop_and_maps.npz'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
