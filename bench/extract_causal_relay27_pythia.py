#!/usr/bin/env python3
"""Extract & cache neutral-corpus maps `Pythia-70M L{4,5} -> Qwen2.5-0.5B L{14,16}`,
`Pythia-70M` `v2`/`OOT` blind `tail4` prefix states, factual sanity probe, and plain-text
`B0` + `ctx_anc` copy-head audit for CAUSAL-RELAY-27 (C50): 3rd architecture family transfer
(`GPT-NeoX`, 6L, 512D, 8H, parallel residual, partial RoPE 0.25, LayerNorm, untied head).

Pinned model: `EleutherAI/pythia-70m` @ `a39f36b100fe8a5377810d56c3f4789b9c53ac42`
(`$TMPDIR/pythia_70m/`):
  - config.json       sha256 `002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43`
  - tokenizer.json    sha256 `c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624`
  - model.safetensors sha256 `ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15`

PARITY DISCLOSURE: PyTorch, Transformers, and Safetensors are absent in this Android Termux
environment; NO PyTorch reference parity check ran locally (`jko-neuralese/python/
check_pythia70m_parity.py` is available for execution on a PyTorch host). Local sanity
checks verify artifact SHA-256s, finite logits, factual next-token prompts, and Pythia-70M
plain-text `B0` accuracy on `v2`/`OOT`.

Strictly zero-dictionary, dynamically byte-span-aligned `relay-neutral-align-v1` maps
(128 neutral sentences, 1,355 fit / 197 val exact UTF-8 byte-span pairs, excluding `pos 0`,
zero overlap with `v2`/`OOT`). Saves compact `.npz` + `meta.json` strictly to
`$TMPDIR/causal_relay_27_cache/`.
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

from causal_relay_stats import canonical_json_sha256, file_sha256  # noqa: E402
from extract_causal_relay15_neutral_maps import fit_maps_for_layer  # noqa: E402
from extract_causal_relay17_oot_prefix import strip_oot_cue  # noqa: E402
from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # noqa: E402
from gpt_neox_streaming import Pythia70MEngine  # noqa: E402
from qwen25_streaming import (  # noqa: E402
    _layer_forward_single,
    _load_header,
    _load_qwen_layer,
    _rope_tables,
    bf16_rows_to_f32,
)
from run_causal_relay02 import EXPECTED_SPLIT_SHA, FAMILIES, QWEN_DIR, TMP_ROOT, eval_logits_stats  # noqa: E402
from run_causal_relay04_stitching import EXPECTED_OOT_SHA, OOT_FAMILIES  # noqa: E402
from run_causal_relay06_residual_stitch import EXPECTED_NEUTRAL_SHA  # noqa: E402
from run_causal_relay_audit import log_softmax_f64  # noqa: E402

PYTHIA_DIR = TMP_ROOT / "pythia_70m"
PYTHIA_REV = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
PYTHIA_SHAS = {
    "config.json": "002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43",
    "tokenizer.json": "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624",
    "model.safetensors": "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15",
}
CACHE_DIR = TMP_ROOT / "causal_relay_27_cache"
SRC_LAYERS = (4, 5)
DST_LAYERS = (14, 16)
FACTUAL_PROBES = (
    "The capital of France is",
    "The capital of Japan is",
    "Water freezes at 0 degrees",
    "Two plus two equals",
)


def _byte_spans(tok: ExactBPETokenizer, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    ids = tok.encode(text)
    out: List[Tuple[int, int]] = []
    pos = 0
    for tid in ids:
        s = tok.id_to_tok[tid].replace("Ġ", " ").replace("Ċ", "\n")
        b = len(s.encode("utf-8"))
        out.append((pos, pos + b))
        pos += b
    assert pos == len(text.encode("utf-8")), f"Byte-span mismatch {pos} vs {len(text.encode('utf-8'))}: {text!r}"
    return ids, out


def _pythia_b0(
    eng: Pythia70MEngine,
    tok: ExactBPETokenizer,
    items: List[Dict[str, Any]],
    fams_order: tuple,
    track_copy: bool = False,
) -> Dict[str, Any]:
    lps, tids, aids, kept = [], [], [], []
    skipped = 0
    for it in items:
        t_ids = tok.encode(" " + it["target"])
        a_ids = tok.encode(" " + it["alt_target"])
        if len(t_ids) != 1 or len(a_ids) != 1:
            skipped += 1
            continue
        p_ids = tok.encode(it["oracle_text"].rstrip())
        _, logits = eng.forward(p_ids, capture_layers=(), capture_all_positions=False)
        assert np.all(np.isfinite(logits)), f"Non-finite logits on {it['id']}"
        lps.append(log_softmax_f64(logits).astype(np.float32))
        tids.append(int(t_ids[0]))
        aids.append(int(a_ids[0]))
        kept.append(it)
    st = eval_logits_stats(lps, tids)
    pair_ok = [int(lp[t] > lp[a]) for lp, t, a in zip(lps, tids, aids)]
    by_fam: Dict[str, Dict[str, float]] = {}
    for fam in fams_order:
        idx = [i for i, it in enumerate(kept) if it["family"] == fam]
        if not idx:
            continue
        by_fam[fam] = {
            "n": len(idx),
            "top1_pct": round(100.0 * sum(int(int(np.argmax(lps[i])) == tids[i]) for i in idx) / len(idx), 2),
            "bin_pct": round(100.0 * sum(pair_ok[i] for i in idx) / len(idx), 2),
            "mean_logp": round(float(np.mean([lps[i][tids[i]] for i in idx])), 4),
            "mean_tgt_minus_alt": round(float(np.mean([lps[i][tids[i]] - lps[i][aids[i]] for i in idx])), 4),
        }
    out: Dict[str, Any] = {
        "n_eval": len(kept),
        "n_total": len(items),
        "n_skipped_multitok": skipped,
        "top1_pct": st["top1_pct"],
        "top5_pct": st["top5_pct"],
        "mean_target_logp": st["mean_target_logp"],
        "binary_pair_acc_pct": round(100.0 * sum(pair_ok) / len(kept), 4),
        "by_family": by_fam,
    }
    if track_copy:
        idx = [i for i, it in enumerate(kept) if it["family"] == "context_anchor"]
        ag = sum(int(lps[i][aids[i]] > lps[i][tids[i]]) for i in idx)
        at1 = sum(int(int(np.sum(lps[i] > lps[i][aids[i]])) + 1 == 1) for i in idx)
        out["ctx_anc_copy"] = {
            "n": len(idx),
            "alt_gt_tgt_pct": round(100.0 * ag / len(idx), 2),
            "alt_top1_pct": round(100.0 * at1 / len(idx), 2),
            "alt_minus_tgt_logp": round(float(np.mean([lps[i][aids[i]] - lps[i][tids[i]] for i in idx])), 4),
        }
    return out


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for fn, exp_sha in PYTHIA_SHAS.items():
        fp = PYTHIA_DIR / fn
        assert fp.is_file(), f"Missing {fp}"
        got = file_sha256(fp)
        assert got == exp_sha, f"SHA mismatch for {fn}: expected {exp_sha}, got {got}"
    print("[CR27 extract] Pinned EleutherAI/pythia-70m SHA-256 verified (3/3).", flush=True)

    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    p_tok = ExactBPETokenizer(str(PYTHIA_DIR / "tokenizer.json"))

    # Build strictly byte-exact Qwen<->Pythia alignments on relay-neutral-align-v1 (pos > 0)
    align_rows: List[Tuple[dict, List[int], List[int], List[Tuple[int, int]]]] = []
    n_fit_pairs = n_val_pairs = 0
    for r in neu["sentences"]:
        qi, qs = _byte_spans(q_tok, r["text"])
        pi, ps = _byte_spans(p_tok, r["text"])
        assert len(qi) == r["q_len"], r["id"]
        p_map = {sp: j for j, sp in enumerate(ps) if j > 0}
        pairs = [(i, p_map[sp]) for i, sp in enumerate(qs) if i > 0 and sp in p_map]
        align_rows.append((r, qi, pi, pairs))
        if r["split"] == "fit":
            n_fit_pairs += len(pairs)
        else:
            n_val_pairs += len(pairs)
    print(f"[CR27 extract] Byte-exact Qwen<->Pythia alignments: fit={n_fit_pairs}, val={n_val_pairs}", flush=True)

    # 1. Pythia-70M sanity probes, B0, neutral L{4,5}, and v2/OOT tail4 L{4,5}
    p_eng = Pythia70MEngine(PYTHIA_DIR, max_sequence_length=512, release_mmap=True)
    probe_out = []
    for pr in FACTUAL_PROBES:
        ids = p_tok.encode(pr)
        _, lg = p_eng.forward(ids, capture_layers=(), capture_all_positions=False)
        assert np.all(np.isfinite(lg))
        top5 = [p_tok.decode_token(int(k)) for k in np.argsort(lg)[-5:][::-1]]
        probe_out.append({"prompt": pr, "top5": top5})
        print(f"  [sanity] {pr!r} -> {top5}", flush=True)

    print("[CR27 extract 1/3] Pythia-70M L{4,5} neutral + v2/OOT tail4 + B0...", flush=True)
    pf_rows: Dict[int, List[np.ndarray]] = {L: [] for L in SRC_LAYERS}
    pv_rows: Dict[int, List[np.ndarray]] = {L: [] for L in SRC_LAYERS}
    for r, _qi, pi, pairs in align_rows:
        caps, _ = p_eng.forward(pi, capture_layers=SRC_LAYERS, capture_all_positions=True)
        dst = pf_rows if r["split"] == "fit" else pv_rows
        for _qp, pp in pairs:
            for L in SRC_LAYERS:
                dst[L].append(caps[L][int(pp)])

    def _extract_tail4(items: List[Dict[str, Any]], is_oot: bool = False) -> Dict[int, np.ndarray]:
        out: Dict[int, List[np.ndarray]] = {L: [] for L in SRC_LAYERS}
        for it in items:
            sp = strip_oot_cue(it) if is_oot else it["sender_prompt"]
            ids = p_tok.encode(sp)
            assert len(ids) >= 6, f"Short sender prompt {it['id']}: {ids}"
            caps, _ = p_eng.forward(ids, capture_layers=SRC_LAYERS, capture_all_positions=True)
            for L in SRC_LAYERS:
                out[L].append(caps[L][-5:-1].astype(np.float32))
        return {L: np.stack(out[L], axis=0) for L in SRC_LAYERS}

    tr_t4 = _extract_tail4(v2["train_tasks"])
    ho_t4 = _extract_tail4(v2["heldout_tasks"])
    oot_t4 = _extract_tail4(oot["tasks"], is_oot=True)

    b0_v2 = _pythia_b0(p_eng, p_tok, v2["heldout_tasks"], FAMILIES, track_copy=True)
    b0_oot = _pythia_b0(p_eng, p_tok, oot["tasks"], OOT_FAMILIES, track_copy=False)
    print(
        f"  Pythia-70M B0: v2 T1/T5={b0_v2['top1_pct']:.1f}/{b0_v2['top5_pct']:.1f}% bin={b0_v2['binary_pair_acc_pct']:.1f}% (n={b0_v2['n_eval']}/{b0_v2['n_total']}) | "
        f"OOT T1/T5={b0_oot['top1_pct']:.1f}/{b0_oot['top5_pct']:.1f}% bin={b0_oot['binary_pair_acc_pct']:.1f}%",
        flush=True,
    )
    del p_eng
    gc.collect()

    # 2. Stream Qwen2.5-0.5B BF16 L0..L15 over 128 neutral sentences ONLY (rx bounds cached!)
    print("[CR27 extract 2/3] Streaming Qwen2.5-0.5B BF16 L0..L15 over 128 neutral sentences...", flush=True)
    neu_q_seqs = [qi for _r, qi, _pi, _pairs in align_rows]
    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    hdr, bo, mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    cos, sin = _rope_tables(max(len(s) for s in neu_q_seqs), head_dim, rope_theta)

    q_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in neu_q_seqs]
    q_neu_caps: Dict[int, List[np.ndarray]] = {}
    for l_idx in range(max(DST_LAYERS)):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        q_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in q_states]
        del lw
        lid = l_idx + 1
        if lid in DST_LAYERS:
            q_neu_caps[lid] = [h.copy() for h in q_states]
        if lid % 4 == 0 or lid in DST_LAYERS:
            print(f"  Qwen layer {lid}/{max(DST_LAYERS)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    del mm
    gc.collect()

    # 3. Fit P{4,5} -> Q{14,16} neutral maps (zero dict, train-only moments)
    print("[CR27 extract 3/3] Fitting Pythia L{4,5} -> Qwen2.5 L{14,16} neutral maps...", flush=True)
    out_npz: Dict[str, np.ndarray] = {}
    for sL in SRC_LAYERS:
        out_npz[f"tr_P{sL}_tail4"] = tr_t4[sL]
        out_npz[f"ho_P{sL}_tail4"] = ho_t4[sL]
        out_npz[f"oot_P{sL}_tail4"] = oot_t4[sL]
    maps_meta: Dict[str, dict] = {}
    for sL in SRC_LAYERS:
        Sf = np.stack(pf_rows[sL], axis=0).astype(np.float64)
        Sv = np.stack(pv_rows[sL], axis=0).astype(np.float64)
        for dL in DST_LAYERS:
            if (sL, dL) not in ((4, 14), (4, 16), (5, 14)):
                continue
            qf_rows, qv_rows = [], []
            for st, (r, _qi, _pi, pairs) in zip(q_neu_caps[dL], align_rows):
                dst = qf_rows if r["split"] == "fit" else qv_rows
                for qp, _pp in pairs:
                    dst.append(st[int(qp)])
            Qf = np.stack(qf_rows, axis=0).astype(np.float64)
            Qv = np.stack(qv_rows, axis=0).astype(np.float64)
            arrs, m = fit_maps_for_layer(Sf, Sv, Qf, Qv, sL)
            out_npz[f"mu_P_L{sL}"] = arrs[f"mu_S_L{sL}"]
            out_npz[f"c_P_L{sL}"] = arrs[f"c_S_L{sL}"]
            out_npz[f"W_orth_P{sL}_to_Q{dL}"] = arrs[f"W_orth_S{sL}"]
            out_npz[f"W_ridge_P{sL}_to_Q{dL}"] = arrs[f"W_ridge_S{sL}"]
            maps_meta[f"P{sL}_to_Q{dL}"] = m
            print(
                f"  P{sL}_to_Q{dL}: orth R2={m['orth_val_r2_centered']:.4f} cos_c={m['orth_val_cos_centered']:.4f} | "
                f"ridge(m={m['ridge_best_mult']}) R2={m['ridge_val_r2_centered']:.4f} cos_c={m['ridge_val_cos_centered']:.4f}",
                flush=True,
            )

    out_path = CACHE_DIR / "pythia70m_to_qwen_maps.npz"
    np.savez_compressed(out_path, **out_npz)
    meta = {
        "pythia_repo": "EleutherAI/pythia-70m",
        "pythia_revision": PYTHIA_REV,
        "pythia_sha256": PYTHIA_SHAS,
        "pytorch_reference_parity_verified": False,
        "parity_disclosure": "PyTorch/Transformers/Safetensors absent on Android Termux; check_pythia70m_parity.py not run locally.",
        "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "n_fit_aligned_pairs": n_fit_pairs,
        "n_val_aligned_pairs": n_val_pairs,
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "factual_probes": probe_out,
        "pythia_b0_plain_text": {"v2": b0_v2, "oot": b0_oot},
        "maps": maps_meta,
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR27 extract] Done in {meta['extract_seconds']:.1f}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
