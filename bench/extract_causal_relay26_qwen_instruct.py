#!/usr/bin/env python3
"""Extract & cache neutral-corpus maps `S18 -> QI{14,16,18}`, receiver bounds, and plain-text
`B0` + `ctx_anc` copy-head audit for CAUSAL-RELAY-26 (C49): transfer of C47's fine-grid
depth law and scale-matched `W_ridge` vs `W_orth` onto `Qwen/Qwen2.5-0.5B-Instruct`.

Pinned model: `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775`
(`$TMPDIR/qwen25_05b_instruct/`):
  - config.json       sha256 `18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45`
  - tokenizer.json    sha256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`
  - model.safetensors sha256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`

Strictly zero-dictionary, zero-overlap `relay-neutral-align-v1` maps. Saves compact `.npz`
plus `meta.json` strictly to `$TMPDIR/causal_relay_26_cache/`.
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

from causal_relay_stats import canonical_json_sha256, file_sha256  # noqa: E402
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
    bf16_bytes_to_f32,
    bf16_rows_to_f32,
    rmsnorm,
)
from run_causal_relay02 import EXPECTED_SPLIT_SHA, FAMILIES, TMP_ROOT, eval_logits_stats  # noqa: E402
from run_causal_relay04_stitching import EXPECTED_OOT_SHA, OOT_FAMILIES  # noqa: E402
from run_causal_relay06_residual_stitch import EXPECTED_NEUTRAL_SHA  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402

INST_DIR = TMP_ROOT / "qwen25_05b_instruct"
INST_REV = "7ae557604adf67be50417f59c2c2f167def9a775"
INST_SHAS = {
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
}
CACHE_DIR = TMP_ROOT / "causal_relay_26_cache"
SRC_LAYER = 18
DST_LAYERS = (14, 16, 18)


def _b0_and_copy(lps: List[np.ndarray], items: List[Dict[str, Any]], fams_order: tuple, track_copy: bool = False) -> Dict[str, Any]:
    tids = [int(it["target_id"]) for it in items]
    aids = [int(it["alt_id"]) for it in items]
    st = eval_logits_stats(lps, tids)
    pair_ok = [int(lp[t] > lp[a]) for lp, t, a in zip(lps, tids, aids)]
    by_fam: Dict[str, Dict[str, float]] = {}
    for fam in fams_order:
        idx = [i for i, it in enumerate(items) if it["family"] == fam]
        by_fam[fam] = {
            "n": len(idx),
            "top1_pct": round(100.0 * sum(int(int(np.argmax(lps[i])) == tids[i]) for i in idx) / len(idx), 2),
            "bin_pct": round(100.0 * sum(pair_ok[i] for i in idx) / len(idx), 2),
            "mean_logp": round(float(np.mean([lps[i][tids[i]] for i in idx])), 4),
            "mean_tgt_minus_alt": round(float(np.mean([lps[i][tids[i]] - lps[i][aids[i]] for i in idx])), 4),
        }
    out: Dict[str, Any] = {
        "n": len(items),
        "top1_pct": st["top1_pct"],
        "top5_pct": st["top5_pct"],
        "mean_target_logp": st["mean_target_logp"],
        "binary_pair_acc_pct": round(100.0 * sum(pair_ok) / len(items), 4),
        "by_family": by_fam,
    }
    if track_copy:
        idx = [i for i, it in enumerate(items) if it["family"] == "context_anchor"]
        ag = sum(int(lps[i][aids[i]] > lps[i][tids[i]]) for i in idx)
        at1 = sum(int(int(np.sum(lps[i] > lps[i][aids[i]])) + 1 == 1) for i in idx)
        at5 = sum(int(int(np.sum(lps[i] > lps[i][aids[i]])) + 1 <= 5) for i in idx)
        tt5 = sum(int(int(np.sum(lps[i] > lps[i][tids[i]])) + 1 <= 5) for i in idx)
        out["ctx_anc_copy"] = {
            "n": len(idx),
            "alt_gt_tgt_pct": round(100.0 * ag / len(idx), 2),
            "alt_top1_pct": round(100.0 * at1 / len(idx), 2),
            "alt_top5_pct": round(100.0 * at5 / len(idx), 2),
            "tgt_top5_pct": round(100.0 * tt5 / len(idx), 2),
            "alt_minus_tgt_logp": round(float(np.mean([lps[i][aids[i]] - lps[i][tids[i]] for i in idx])), 4),
        }
    return out


def _qwen_last_lps(states: List[np.ndarray], final_norm: np.ndarray, emb_u16: np.ndarray, eps: float) -> List[np.ndarray]:
    hn = np.stack([rmsnorm(h[-1:], eps)[0] * final_norm for h in states], axis=0).astype(np.float32)
    V = emb_u16.shape[0]
    logits = np.empty((hn.shape[0], V), dtype=np.float32)
    for r0 in range(0, V, 16384):
        r1 = min(V, r0 + 16384)
        wf = (emb_u16[r0:r1].astype(np.uint32) << 16).view(np.float32)
        logits[:, r0:r1] = hn @ wf.T
    return [log_softmax_f64(logits[i]).astype(np.float32) for i in range(hn.shape[0])]


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for fn, exp in INST_SHAS.items():
        p = INST_DIR / fn
        assert p.is_file(), f"Missing {p}"
        got = file_sha256(p)
        assert got == exp, f"{fn} sha mismatch: {got} != {exp}"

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
    print(f"[CR26 extract 1/3] SmolLM2-135M L{SRC_LAYER} over {len(neu['sentences'])} neutral sentences...", flush=True)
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

    # 2. Stream Qwen2.5-0.5B-Instruct BF16 L0..L23 over neutral (L0..L17), rx prefixes (L0..L17), B0 oracle_text (L0..L23)
    print("[CR26 extract 2/3] Streaming Qwen2.5-0.5B-Instruct BF16 L0..L23...", flush=True)
    q_tok = ExactBPETokenizer(str(INST_DIR / "tokenizer.json"))
    for it in v2["heldout_tasks"] + oot["tasks"]:
        it["target_id"] = int(q_tok.encode(" " + it["target"])[0])
        it["alt_id"] = int(q_tok.encode(" " + it["alt_target"])[0])

    neu_seqs = [q_tok.encode(r["text"]) for r in neu["sentences"]]
    for r, sq in zip(neu["sentences"], neu_seqs):
        assert len(sq) == r["q_len"], r["id"]
    tr_rx_seqs = [q_tok.encode(t["receiver_prefix"] + t["receiver_bridge"]) for t in v2["train_tasks"]]
    ho_rx_seqs = [q_tok.encode(t["receiver_prefix"] + t["receiver_bridge"]) for t in v2["heldout_tasks"]]
    oot_rx_seqs = [q_tok.encode(t["receiver_prefix"] + t["receiver_bridge"]) for t in oot["tasks"]]
    ho_b0_seqs = [q_tok.encode(t["oracle_text"]) for t in v2["heldout_tasks"]]
    oot_b0_seqs = [q_tok.encode(t["oracle_text"]) for t in oot["tasks"]]

    n_tr, n_ho, n_oot = len(tr_rx_seqs), len(ho_rx_seqs), len(oot_rx_seqs)
    cfg = json.loads((INST_DIR / "config.json").read_text(encoding="utf-8"))
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    num_layers = int(cfg["num_hidden_layers"])
    hdr, bo, mm = _load_header(INST_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    final_norm = bf16_bytes_to_f32(mm, bo, hdr["model.norm.weight"])
    max_len = max(len(s) for s in neu_seqs + tr_rx_seqs + ho_rx_seqs + oot_rx_seqs + ho_b0_seqs + oot_b0_seqs)
    cos, sin = _rope_tables(max_len, head_dim, rope_theta)

    neu_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in neu_seqs]
    rx_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in tr_rx_seqs + ho_rx_seqs + oot_rx_seqs]
    b0_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in ho_b0_seqs + oot_b0_seqs]
    q_neu_caps: Dict[int, List[np.ndarray]] = {}
    rx_caps: Dict[int, List[np.ndarray]] = {}

    for l_idx in range(num_layers):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        if l_idx < max(DST_LAYERS):
            neu_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in neu_states]
            rx_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in rx_states]
        b0_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in b0_states]
        del lw
        layer_id = l_idx + 1
        if layer_id in DST_LAYERS:
            q_neu_caps[layer_id] = [h.copy() for h in neu_states]
            rx_caps[layer_id] = [h.copy() for h in rx_states]
        if layer_id % 4 == 0 or layer_id in DST_LAYERS or layer_id == num_layers:
            print(f"  Qwen-Instruct layer {layer_id}/{num_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)

    es, ee = emb_meta["data_offsets"]
    V, D = (int(x) for x in emb_meta["shape"])
    emb_u16 = mm[bo + int(es) : bo + int(ee)].view(np.uint16).reshape(V, D)
    b0_lps = _qwen_last_lps(b0_states, final_norm, emb_u16, eps)
    b0_v2 = _b0_and_copy(b0_lps[:n_ho], v2["heldout_tasks"], FAMILIES, track_copy=True)
    b0_oot = _b0_and_copy(b0_lps[n_ho:], oot["tasks"], OOT_FAMILIES, track_copy=False)
    print(f"  Qwen2.5-0.5B-Instruct B0 v2: T1/T5={b0_v2['top1_pct']:.1f}/{b0_v2['top5_pct']:.1f}% bin={b0_v2['binary_pair_acc_pct']:.1f}% logP={b0_v2['mean_target_logp']:+.2f} ALT>T={b0_v2['ctx_anc_copy']['alt_gt_tgt_pct']:.1f}%", flush=True)
    print(f"  Qwen2.5-0.5B-Instruct B0 OOT: T1/T5={b0_oot['top1_pct']:.1f}/{b0_oot['top5_pct']:.1f}% bin={b0_oot['binary_pair_acc_pct']:.1f}% logP={b0_oot['mean_target_logp']:+.2f}", flush=True)
    del mm
    gc.collect()

    out_npz: Dict[str, np.ndarray] = {}
    sink_norms: Dict[str, float] = {}
    for dL in DST_LAYERS:
        tr_arr, tr_lens = pack_ragged(rx_caps[dL][:n_tr])
        ho_arr, ho_lens = pack_ragged(rx_caps[dL][n_tr : n_tr + n_ho])
        oot_arr, oot_lens = pack_ragged(rx_caps[dL][n_tr + n_ho :])
        out_npz[f"tr_L{dL}"] = tr_arr
        out_npz[f"ho_L{dL}"] = ho_arr
        out_npz[f"oot_L{dL}"] = oot_arr
        if dL == DST_LAYERS[0]:
            out_npz["tr_lens"] = tr_lens
            out_npz["ho_lens"] = ho_lens
            out_npz["oot_lens"] = oot_lens
        sink_norms[str(dL)] = round(float(np.median([np.linalg.norm(h[0]) for h in rx_caps[dL][:n_tr]])), 2)

    # 3. Fit S18 -> QI{14,16,18} neutral maps
    print("[CR26 extract 3/3] Fitting S18->QI{14,16,18} neutral maps...", flush=True)
    maps_meta: Dict[str, dict] = {}
    for dL in DST_LAYERS:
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
                out_npz[f"W_orth_S18_to_QI{dL}"] = v
            elif k.startswith("W_ridge_S"):
                out_npz[f"W_ridge_S18_to_QI{dL}"] = v
            else:
                out_npz[k] = v
        maps_meta[f"S18_to_QI{dL}"] = m
        print(
            f"  S18_to_QI{dL}: orth R2={m['orth_val_r2_centered']:.4f} cos_c={m['orth_val_cos_centered']:.4f} | "
            f"ridge(m={m['ridge_best_mult']}) R2={m['ridge_val_r2_centered']:.4f} cos_c={m['ridge_val_cos_centered']:.4f}",
            flush=True,
        )

    cr21 = np.load(TMP_ROOT / "causal_relay_21_cache" / "sq_l12_prefix_and_maps.npz")
    mu_diff = float(np.max(np.abs(out_npz["mu_S_L18"] - cr21["mu_S_L18"])))
    c_diff = float(abs(float(out_npz["c_S_L18"][0]) - float(cr21["c_S_L18"][0])))
    assert mu_diff < 1e-4 and c_diff < 1e-4, (mu_diff, c_diff)

    out_path = CACHE_DIR / "sq_instruct_and_maps.npz"
    np.savez_compressed(out_path, **out_npz)
    meta = {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "model_revision": INST_REV,
        "model_file_sha256": INST_SHAS,
        "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "sink_pos0_med_norms": sink_norms,
        "b0_plain_text": {"v2": b0_v2, "oot": b0_oot},
        "maps": maps_meta,
        "cr21_mu_max_diff": round(mu_diff, 8),
        "cr21_c_diff": round(c_diff, 8),
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR26 extract] Done in {meta['extract_seconds']:.1f}s | mu_diff={mu_diff:.2e} -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
