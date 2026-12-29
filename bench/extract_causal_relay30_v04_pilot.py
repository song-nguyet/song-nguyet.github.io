#!/usr/bin/env python3
"""Extract & cache `CAUSAL-RELAY-30` (C53) `DRAFT-K4-BUDGET` v0.4 4-family ordered dev-pilot features.

DEVELOPMENT-ONLY PRE-FREEZE PILOT (`not_for_confirmatory_evaluation: true`), NOT a confirmatory
freeze of `DRAFT-K4-BUDGET` (Pythia-70M PyTorch reference parity remains unrun on Android Termux;
see `bench/dev/pythia70m_checkpoint_manifest.json`). Saves strictly to `$TMPDIR/causal_relay_30_cache/`.

Extracts from `SmolLM2-135M L18` on `causal_relay_draft_k4_budget_pool_v0.4.json` (128 train / 64 val,
4 brand-new order-sensitive families: `chain_substitution`, `lifo_register_ops`,
`chronological_custody`, `ordered_exclusion_v4`):
  - `chunks4`: 4 contiguous chunk means over `h[1:-1]` (100% interior content coverage)
  - `mean1`:   global mean over `h[1:-1]` (exact same 100% token coverage, K=1)
And plain-text `B0` logits on the 64 dev-val `oracle_text` prompts for both `SmolLM2-135M`
and `Qwen2.5-0.5B` (reported per family), plus `Qwen2.5-0.5B L14` receiver prefix states
(`receiver_prefix + receiver_bridge.rstrip()`, predicting `'ĠA'..'ĠD'`).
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

from causal_relay_stats import file_sha256  # noqa: E402
from extract_causal_relay11_prefix import pack_ragged  # noqa: E402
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
from run_causal_relay02 import QWEN_DIR, TMP_ROOT, eval_logits_stats  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_30_cache"
SRC_LAYER = 18
DST_LAYER = 14
C53_FAMILIES = (
    "chain_substitution",
    "lifo_register_ops",
    "chronological_custody",
    "ordered_exclusion_v4",
)


def _pool_slots(h_layer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (chunks4 [4, D], mean1 [1, D]) from one sequence's L18 states."""
    assert h_layer.shape[0] >= 6, f"Sequence too short: {h_layer.shape}"
    interior = h_layer[1:-1].astype(np.float32)
    parts = np.array_split(interior, 4, axis=0)
    assert all(pt.shape[0] >= 1 for pt in parts)
    chunks4 = np.stack([pt.mean(axis=0) for pt in parts], axis=0).astype(np.float32)
    mean1 = interior.mean(axis=0, keepdims=True).astype(np.float32)
    return chunks4, mean1


def _b0_summary(lps: List[np.ndarray], items: List[Dict[str, Any]], tids: List[int], aids: List[int]) -> Dict[str, Any]:
    st = eval_logits_stats(lps, tids)
    pair_ok = [int(lp[t] > lp[a]) for lp, t, a in zip(lps, tids, aids)]
    by_fam: Dict[str, Dict[str, float]] = {}
    for fam in C53_FAMILIES:
        idx = [i for i, it in enumerate(items) if it["family"] == fam]
        by_fam[fam] = {
            "n": len(idx),
            "top1_pct": round(100.0 * sum(int(int(np.argmax(lps[i])) == tids[i]) for i in idx) / len(idx), 2),
            "bin_pct": round(100.0 * sum(pair_ok[i] for i in idx) / len(idx), 2),
            "mean_logp": round(float(np.mean([lps[i][tids[i]] for i in idx])), 4),
        }
    return {
        "n": len(items),
        "top1_pct": st["top1_pct"],
        "top5_pct": st["top5_pct"],
        "mean_target_logp": st["mean_target_logp"],
        "binary_pair_acc_pct": round(100.0 * sum(pair_ok) / len(items), 4),
        "by_family": by_fam,
    }


def _qwen_last_lps(states: List[np.ndarray], final_norm: np.ndarray, emb_u16: np.ndarray, eps: float) -> List[np.ndarray]:
    hn = np.stack([rmsnorm(h[-1:], final_norm, eps)[0] for h in states], axis=0).astype(np.float32)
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
    assert file_sha256(POOL_PATH) == EXPECTED_POOL_FILE_SHA, "v0.4 pool file SHA mismatch!"
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    assert pool["canonical_sha256"] == EXPECTED_POOL_CANON_SHA, "v0.4 canonical SHA mismatch!"
    assert pool["not_for_confirmatory_evaluation"] is True

    tr_items = [t for t in pool["tasks"] if t["split"] == "development_train"]
    va_items = [t for t in pool["tasks"] if t["split"] == "development_validation"]
    assert len(tr_items) == 128 and len(va_items) == 64

    # 1. SmolLM2-135M L18 chunks4 / mean1 + plain-text B0 pre-screen on dev_validation
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    print(f"[CR30 extract 1/2] SmolLM2-135M L{SRC_LAYER} (128 tr + 64 va) + B0 oracle_text (64 va)...", flush=True)
    tr_ch, tr_m1 = [], []
    for it in tr_items:
        ids = s_tok.encode(it["sender_prompt"])
        _, _, bnds = forward_hooked(s_eng, s_eng.embed_tokens[ids].astype(np.float32), capture_boundaries=True)
        c4, m1 = _pool_slots(bnds[SRC_LAYER])
        tr_ch.append(c4)
        tr_m1.append(m1)

    va_ch, va_m1 = [], []
    s_b0_lps, s_tids, s_aids = [], [], []
    for it in va_items:
        ids = s_tok.encode(it["sender_prompt"])
        _, _, bnds = forward_hooked(s_eng, s_eng.embed_tokens[ids].astype(np.float32), capture_boundaries=True)
        c4, m1 = _pool_slots(bnds[SRC_LAYER])
        va_ch.append(c4)
        va_m1.append(m1)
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
    for fam, fst in s_b0["by_family"].items():
        print(f"    [Smol B0 {fam}] T1={fst['top1_pct']:.1f}% bin={fst['bin_pct']:.1f}% logP={fst['mean_logp']:+.3f}", flush=True)
    del s_eng
    gc.collect()

    # 2. Qwen2.5-0.5B L14 receiver prefix (deduplicated) + plain-text B0 on 64 val oracle_texts
    print("[CR30 extract 2/2] Streaming Qwen2.5-0.5B BF16 L0..L13 rx prefix & L0..L23 B0 oracle_text...", flush=True)
    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    rx_texts = [it["receiver_prefix"] + it["receiver_bridge"].rstrip() for it in tr_items + va_items]
    uniq_rx = sorted(set(rx_texts))
    rx_idx_map = {txt: i for i, txt in enumerate(uniq_rx)}
    uniq_rx_seqs = [q_tok.encode(txt) for txt in uniq_rx]
    va_b0_seqs = [q_tok.encode(it["oracle_text"].rstrip()) for it in va_items]
    q_tids = [int(q_tok.encode(" " + it["target"])[0]) for it in va_items]
    q_aids = [int(q_tok.encode(" " + it["alt_target"])[0]) for it in va_items]

    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    num_layers = int(cfg["num_hidden_layers"])
    hdr, bo, mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    final_norm = bf16_bytes_to_f32(mm, bo, hdr["model.norm.weight"])
    max_len = max(len(s) for s in uniq_rx_seqs + va_b0_seqs)
    cos, sin = _rope_tables(max_len, head_dim, rope_theta)

    rx_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in uniq_rx_seqs]
    b0_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in va_b0_seqs]
    rx_l14_uniq: List[np.ndarray] = []

    for l_idx in range(num_layers):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        if l_idx < DST_LAYER:
            rx_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in rx_states]
        b0_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in b0_states]
        del lw
        if l_idx + 1 == DST_LAYER:
            rx_l14_uniq = [h.copy() for h in rx_states]
        if (l_idx + 1) % 6 == 0 or l_idx + 1 == DST_LAYER or l_idx + 1 == num_layers:
            print(f"  Qwen layer {l_idx + 1}/{num_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)

    es, ee = emb_meta["data_offsets"]
    V, D = (int(x) for x in emb_meta["shape"])
    emb_u16 = mm[bo + int(es) : bo + int(ee)].view(np.uint16).reshape(V, D)
    q_b0_lps = _qwen_last_lps(b0_states, final_norm, emb_u16, eps)
    q_b0 = _b0_summary(q_b0_lps, va_items, q_tids, q_aids)
    print(f"  Qwen2.5-0.5B B0 val: T1/T5={q_b0['top1_pct']:.1f}/{q_b0['top5_pct']:.1f}% bin={q_b0['binary_pair_acc_pct']:.1f}% logP={q_b0['mean_target_logp']:+.3f}", flush=True)
    for fam, fst in q_b0["by_family"].items():
        print(f"    [Qwen B0 {fam}] T1={fst['top1_pct']:.1f}% bin={fst['bin_pct']:.1f}% logP={fst['mean_logp']:+.3f}", flush=True)
    del mm
    gc.collect()

    all_rx = [rx_l14_uniq[rx_idx_map[txt]] for txt in rx_texts]
    tr_rx_arr, tr_rx_lens = pack_ragged(all_rx[: len(tr_items)])
    va_rx_arr, va_rx_lens = pack_ragged(all_rx[len(tr_items) :])
    out_npz = CACHE_DIR / "v04_ordered_pool.npz"
    np.savez_compressed(
        out_npz,
        tr_chunks4=np.stack(tr_ch, axis=0),
        va_chunks4=np.stack(va_ch, axis=0),
        tr_mean1=np.stack(tr_m1, axis=0),
        va_mean1=np.stack(va_m1, axis=0),
        tr_L14=tr_rx_arr,
        tr_lens=tr_rx_lens,
        va_L14=va_rx_arr,
        va_lens=va_rx_lens,
    )
    meta = {
        "pool_file_sha256": EXPECTED_POOL_FILE_SHA,
        "pool_canonical_sha256": EXPECTED_POOL_CANON_SHA,
        "status": "development_only_pre_freeze_package",
        "not_for_confirmatory_evaluation": True,
        "pytorch_reference_parity_verified": False,
        "src_layer": SRC_LAYER,
        "dst_layer": DST_LAYER,
        "n_unique_rx_prefixes": len(uniq_rx),
        "b0_plain_text_val": {"smollm2_135m": s_b0, "qwen25_05b": q_b0},
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR30 extract] Done in {meta['extract_seconds']:.1f}s -> {out_npz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
