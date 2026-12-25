#!/usr/bin/env python3
"""CAUSAL-RELAY-07: Dual-basis hybrid stitching (W_lex + W_ctx_orth), Qwen sender ceiling & Sparse-Prob Pareto.

Directly follows CAUSAL-RELAY-05 (`C28`, 4/4 pass; L30_wlex `74.7%` bin / `25.0%` T5 / `+1.20` nats)
and CAUSAL-RELAY-06 (`C29`, `R^2` proxy trap: `W_ctx_ridge` lost by `-0.983` nats overall yet
outperformed `W_lex_v5` on `context_anchor` by `+0.694` nats at L30).

Answers THREE decisive questions with ZERO new Hugging Face downloads:
  1. **Sender Ceiling Audit:** How well does `Qwen2.5-0.5B`'s OWN tied `lm_head` perform on
     `v2` (64 pairs) and `oot` (24 passive/paraphrase pairs) per family? (Separates true
     cross-family channel loss from base-model sender error!)
  2. **Rate-Accuracy Pareto Frontier (0 task-trained params):** Continuous `W_lex_v5` (`76 B`
     NTP v0.4 / `1,792 B` BF16) vs. sparse top-K Qwen shared-vocab probability transfer
     (`SparseProb_K`, `K in {1,2,5,16,64}`, `4K+4` bytes) and `p_Q^(K) @ E_S` injected into
     `SmolLM2 L30` (`39,234/49,152` exact byte-string token intersection!).
  3. **Dual-Basis Hybrid Stitcher (`+1` param `logit_gamma`):** Does fusing `u_lex` (`W_lex_v5`
     tied `lm_head` axis) with `u_orth` (`W_ctx_orth` neutral-corpus orthogonal scaffold) beat
     pure `W_lex_v5` under `LoRA-r8` (`11,779` vs `11,778` params, fixed `ep=8`, 5 seeds
     `10101..10105`, Holm sign-flip `p < 0.05`, 10k stratified boot, >=4/5 positive seeds)?

Pre-registered confirmatory hypotheses:
  - H1: `logP(L30_hybrid_kl) - logP(L30_wlex_kl) > 0.15 nats`
  - H2: `logP(L30_hybrid_kl) - logP(L30_hybrid_nosnd) > 0.50 nats`
  - H3: `Delta_sym(L30_hybrid_kl) - Delta_sym(L30_wlex_kl) > 0.05 nats`
  - H4: `Delta_sym(L24_hybrid_kl) - Delta_sym(L24_wlex_kl) > 0.05 nats`

Sender ceiling, sparse top-K Pareto curves, learned `gamma` weights, and per-family `context_anchor`
breakdowns are explicitly labeled exploratory diagnostics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"
SPLITS_DIR = BENCH_DIR / "splits"
ASSETS_DIR = HUB_ROOT / "assets"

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

from causal_relay_stats import (  # noqa: E402
    canonical_json_sha256,
    derive_stream_rng,
    derive_stream_seed,
    evaluate_decision_rule,
    file_sha256,
    holm_adjust,
    sign_flip_pvalue,
    student_t_ci95,
    symmetric_swap_contrast,
    write_strict_json,
)
from full_30layer_latent_cot_benchmark import (  # noqa: E402
    ExactBPETokenizer,
    SmolLM2Full30LayerEngine,
    ensure_cached,
)
from qwen25_streaming import _load_header, bf16_bytes_to_f32, rmsnorm  # noqa: E402
from run_causal_relay02 import (  # noqa: E402
    EXPECTED_SPLIT_SHA,
    FAMILIES,
    QWEN_DIR,
    TMP_ROOT,
    eval_logits_stats,
    stratified_bootstrap_ci95_fams,
)
from run_causal_relay03 import unit_rows  # noqa: E402
from run_causal_relay04_stitching import EXPECTED_OOT_SHA, OOT_CACHE_NPZ, OOT_FAMILIES, ORACLE_CACHE_NPZ  # noqa: E402
from run_causal_relay05_l24_lowrank import (  # noqa: E402
    BATCH_SIZE,
    FIXED_EPOCHS,
    GATE_CLAMP,
    KL_BETA,
    LOG_S_CLAMP,
    LORA_LR_END,
    LORA_LR_START,
    LORA_RANK,
    LORA_SCALE,
    LORA_WD,
    LoRAStitcher,
    build_leak_free_w_lex_v5,
    cosine_lr,
    partial_fwd_bwd_last_kl,
)
from run_causal_relay06_residual_stitch import EXPECTED_NEUTRAL_SHA, WCTX_MAPS_NPZ, WCTX_META_JSON  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64, readout_logits  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_07_cache"
QWEN_LM_NPZ = CACHE_DIR / "qwen_lm_head_stats.npz"
QWEN_LM_META = CACHE_DIR / "qwen_lm_head_meta.json"
CKPT_DIR = TMP_ROOT / "causal_relay_07_ckpt"

SEEDS = [10101, 10102, 10103, 10104, 10105]
K_GRID = (1, 2, 5, 16, 64)
THRESHOLDS = {"H1": 0.15, "H2": 0.50, "H3": 0.05, "H4": 0.05}

# (arm_name, dst_layer, kind, zero_sender)
ARM_SPECS: List[Tuple[str, int, str, bool]] = [
    ("L30_hybrid_kl", 30, "hybrid", False),
    ("L30_hybrid_nosnd", 30, "hybrid", True),
    ("L30_wlex_kl", 30, "wlex", False),
    ("L24_hybrid_kl", 24, "hybrid", False),
    ("L24_wlex_kl", 24, "wlex", False),
]


def _chunked_qwen_logits_stats(
    h_norms: np.ndarray,
    raw_mm: np.memmap,
    base_offset: int,
    emb_meta: Mapping[str, object],
    q_to_s_q: np.ndarray,
    q_to_s_s: np.ndarray,
    target_q_ids: Sequence[int],
    alt_q_ids: Sequence[int],
    top_k: int = 64,
    chunk_rows: int = 16384,
) -> Dict[str, Any]:
    """Memory-safe exact Qwen2.5-0.5B tied `lm_head` log-probs, ceiling metrics & top-K shared map."""
    s, e = emb_meta["data_offsets"]  # type: ignore[misc]
    vocab_size, dim = (int(x) for x in emb_meta["shape"])  # type: ignore[misc]
    table_u16 = raw_mm[base_offset + int(s) : base_offset + int(e)].view(np.uint16).reshape(vocab_size, dim)
    n = h_norms.shape[0]
    # Compute full-vocab log-sum-exp via two-pass or online stable accumulation, plus top-K globally & target/alt logits
    max_l = np.full((n,), -np.inf, dtype=np.float64)
    sum_exp = np.zeros((n,), dtype=np.float64)
    tgt_l = np.zeros((n,), dtype=np.float64)
    alt_l = np.zeros((n,), dtype=np.float64)
    top_vals = np.full((n, top_k), -np.inf, dtype=np.float32)
    top_ids = np.zeros((n, top_k), dtype=np.int64)
    # Also store shared-vocab top-K (restricting strictly to Qwen IDs with exact SmolLM2 string match!)
    shared_mask = np.zeros((vocab_size,), dtype=bool)
    shared_q_to_s = np.full((vocab_size,), -1, dtype=np.int64)
    shared_mask[q_to_s_q] = True
    shared_q_to_s[q_to_s_q] = q_to_s_s
    s_top_vals = np.full((n, top_k), -np.inf, dtype=np.float32)
    s_top_sids = np.zeros((n, top_k), dtype=np.int64)

    tgt_arr = np.asarray(target_q_ids, dtype=np.int64)
    alt_arr = np.asarray(alt_q_ids, dtype=np.int64)

    for r0 in range(0, vocab_size, chunk_rows):
        r1 = min(vocab_size, r0 + chunk_rows)
        w_blk = (table_u16[r0:r1].astype(np.uint32) << 16).view(np.float32)
        lg = (h_norms @ w_blk.T).astype(np.float64)  # [N, chunk]
        blk_max = np.max(lg, axis=1)
        new_max = np.maximum(max_l, blk_max)
        sum_exp = sum_exp * np.exp(max_l - new_max) + np.sum(np.exp(lg - new_max[:, None]), axis=1)
        max_l = new_max

        # Target/alt logits
        for i in range(n):
            if r0 <= tgt_arr[i] < r1:
                tgt_l[i] = lg[i, tgt_arr[i] - r0]
            if r0 <= alt_arr[i] < r1:
                alt_l[i] = lg[i, alt_arr[i] - r0]

        # Global top-K merge
        lg32 = lg.astype(np.float32)
        cand_v = np.concatenate([top_vals, lg32], axis=1)
        cand_i = np.concatenate([top_ids, np.broadcast_to(np.arange(r0, r1, dtype=np.int64)[None, :], (n, r1 - r0))], axis=1)
        idx_k = np.argpartition(-cand_v, top_k, axis=1)[:, :top_k]
        top_vals = np.take_along_axis(cand_v, idx_k, axis=1)
        top_ids = np.take_along_axis(cand_i, idx_k, axis=1)

        # Shared-vocab top-K merge
        sm_blk = shared_mask[r0:r1]
        if np.any(sm_blk):
            s_cols = np.where(sm_blk)[0]
            s_lg = lg32[:, s_cols]
            s_ids_blk = shared_q_to_s[r0 + s_cols]
            sc_v = np.concatenate([s_top_vals, s_lg], axis=1)
            sc_i = np.concatenate([s_top_sids, np.broadcast_to(s_ids_blk[None, :], (n, len(s_cols)))], axis=1)
            sk = min(top_k, sc_v.shape[1])
            s_idx = np.argpartition(-sc_v, sk, axis=1)[:, :sk]
            s_top_vals = np.take_along_axis(sc_v, s_idx, axis=1)
            s_top_sids = np.take_along_axis(sc_i, s_idx, axis=1)

    lse = max_l + np.log(sum_exp)
    # Sort descending
    ord_g = np.argsort(-top_vals, axis=1)
    top_vals = np.take_along_axis(top_vals, ord_g, axis=1)
    top_ids = np.take_along_axis(top_ids, ord_g, axis=1)
    ord_s = np.argsort(-s_top_vals, axis=1)
    s_top_vals = np.take_along_axis(s_top_vals, ord_s, axis=1)
    s_top_sids = np.take_along_axis(s_top_sids, ord_s, axis=1)

    tgt_lp = tgt_l - lse
    alt_lp = alt_l - lse
    s_top_lp = s_top_vals.astype(np.float64) - lse[:, None]
    g_top_lp = top_vals.astype(np.float64) - lse[:, None]
    return {
        "tgt_lp": tgt_lp.astype(np.float64),
        "alt_lp": alt_lp.astype(np.float64),
        "g_top_ids": top_ids,
        "g_top_lp": g_top_lp.astype(np.float32),
        "s_top_sids": s_top_sids,
        "s_top_lp": s_top_lp.astype(np.float32),
    }


def extract_qwen_logits() -> int:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    s_map: Dict[str, int] = {}
    for i in range(len(s_tok.vocab)):
        txt = s_tok.decode_token(i)
        if txt and txt not in s_map:
            s_map[txt] = i
    qq, ss = [], []
    for j in range(151936):
        txt = q_tok.decode_token(j)
        if txt in s_map:
            qq.append(j)
            ss.append(s_map[txt])
    q_to_s_q = np.asarray(qq, dtype=np.int64)
    q_to_s_s = np.asarray(ss, dtype=np.int64)

    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    eps = float(cfg["rms_norm_eps"])
    hdr, base_offset, raw_mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    final_norm = bf16_bytes_to_f32(raw_mm, base_offset, hdr["model.norm.weight"])

    caps = np.load(ORACLE_CACHE_NPZ)
    oot_caps = np.load(OOT_CACHE_NPZ)
    out_arrs: Dict[str, np.ndarray] = {}
    meta: Dict[str, Any] = {
        "shared_vocab_count": int(len(qq)),
        "smollm2_vocab_size": int(len(s_tok.vocab)),
        "splits": {},
    }

    for tag, h_raw, tasks, pairs in (
        ("ho", caps["ho_L24"].astype(np.float32), v2["heldout_tasks"], v2["heldout_pairs"]),
        ("oot", oot_caps["oot_L24"].astype(np.float32), oot["tasks"], oot["pairs"]),
    ):
        h_n = np.stack([rmsnorm(h_raw[i : i + 1], final_norm, eps)[0] for i in range(h_raw.shape[0])], axis=0)
        t_ids = [int(q_tok.encode(" " + t["target"])[0]) for t in tasks]
        a_ids = [int(q_tok.encode(" " + t["alt_target"])[0]) for t in tasks]
        st = _chunked_qwen_logits_stats(h_n, raw_mm, base_offset, emb_meta, q_to_s_q, q_to_s_s, t_ids, a_ids, top_k=64)
        for k, v in st.items():
            out_arrs[f"{tag}_{k}"] = v

        # Compute exact Qwen sender ceiling stats
        id_to_idx = {t["id"]: i for i, t in enumerate(tasks)}
        pm = {a: b for a, b in pairs} | {b: a for a, b in pairs}
        t1 = sum(1 for i, tid in enumerate(t_ids) if int(st["g_top_ids"][i, 0]) == tid)
        t5 = sum(1 for i, tid in enumerate(t_ids) if tid in set(st["g_top_ids"][i, :5].tolist()))
        t16 = sum(1 for i, tid in enumerate(t_ids) if tid in set(st["g_top_ids"][i, :16].tolist()))
        t64 = sum(1 for i, tid in enumerate(t_ids) if tid in set(st["g_top_ids"][i, :64].tolist()))
        bin_ok = sum(1 for i in range(len(tasks)) if st["tgt_lp"][i] > st["alt_lp"][i])
        ds_list = []
        for i, t in enumerate(tasks):
            p_idx = id_to_idx[pm[t["id"]]]
            ds_list.append(symmetric_swap_contrast(st["tgt_lp"][i], st["alt_lp"][i], st["tgt_lp"][p_idx], st["alt_lp"][p_idx]))
        fams = FAMILIES if tag == "ho" else OOT_FAMILIES
        pf = {
            f: {
                "top1_pct": round(100.0 * sum(1 for i, t in enumerate(tasks) if t["family"] == f and int(st["g_top_ids"][i, 0]) == t_ids[i]) / sum(1 for t in tasks if t["family"] == f), 2),
                "top5_pct": round(100.0 * sum(1 for i, t in enumerate(tasks) if t["family"] == f and t_ids[i] in set(st["g_top_ids"][i, :5].tolist())) / sum(1 for t in tasks if t["family"] == f), 2),
                "bin_acc_pct": round(100.0 * sum(1 for i, t in enumerate(tasks) if t["family"] == f and st["tgt_lp"][i] > st["alt_lp"][i]) / sum(1 for t in tasks if t["family"] == f), 2),
                "logp": round(float(np.mean([st["tgt_lp"][i] for i, t in enumerate(tasks) if t["family"] == f])), 3),
                "delta_sym": round(float(np.mean([ds_list[i] for i, t in enumerate(tasks) if t["family"] == f])), 3),
            }
            for f in fams
        }
        meta["splits"][tag] = {
            "n": len(tasks),
            "top1_pct": round(t1 * 100.0 / len(tasks), 4),
            "top5_pct": round(t5 * 100.0 / len(tasks), 4),
            "top16_pct": round(t16 * 100.0 / len(tasks), 4),
            "top64_pct": round(t64 * 100.0 / len(tasks), 4),
            "binary_pair_acc_pct": round(bin_ok * 100.0 / len(tasks), 4),
            "mean_target_logp": round(float(np.mean(st["tgt_lp"])), 5),
            "mean_delta_sym": round(float(np.mean(ds_list)), 5),
            "per_family": pf,
        }
        print(
            f"  [Qwen Ceiling {tag}] T1={meta['splits'][tag]['top1_pct']:.1f}% T5={meta['splits'][tag]['top5_pct']:.1f}% "
            f"T16={meta['splits'][tag]['top16_pct']:.1f}% bin={meta['splits'][tag]['binary_pair_acc_pct']:.1f}% "
            f"logP={meta['splits'][tag]['mean_target_logp']:+.2f} d={meta['splits'][tag]['mean_delta_sym']:+.3f}",
            flush=True,
        )
        for f, fv in pf.items():
            print(f"    {f:<16}: T1={fv['top1_pct']:5.1f}% T5={fv['top5_pct']:5.1f}% bin={fv['bin_acc_pct']:5.1f}% logP={fv['logp']:+6.2f} d={fv['delta_sym']:+.2f}", flush=True)

    np.savez(QWEN_LM_NPZ, **out_arrs)
    meta["extract_seconds"] = round(time.perf_counter() - t0, 2)
    write_strict_json(QWEN_LM_META, meta)
    print(f"Saved {QWEN_LM_NPZ} ({meta['extract_seconds']}s)", flush=True)
    return 0


class DualBasisLoRAStitcher:
    """Dual-basis stitcher fusing W_lex_v5 (tied lm_head) + W_ctx_orth (residual scaffold) + LoRA-r8."""

    def __init__(
        self,
        W_lex: np.ndarray,
        W_orth: np.ndarray,
        norm_dst: float,
        seed: int,
        rank: int = LORA_RANK,
        scale: float = LORA_SCALE,
        init_gate: float = 0.0,
        init_gamma_logit: float = 0.0,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.W_lex = W_lex.astype(np.float32)
        self.W_orth = W_orth.astype(np.float32)
        self.d_in, self.d_out = self.W_lex.shape
        self.norm_dst = np.float32(norm_dst)
        self.alpha_r = np.float32(scale / float(rank))
        self.A = (rng.standard_normal((self.d_in, rank)) / math.sqrt(self.d_in)).astype(np.float32)
        self.B = np.zeros((rank, self.d_out), dtype=np.float32)
        self.g = np.array([init_gate], dtype=np.float32)
        self.log_s = np.array([0.0], dtype=np.float32)
        self.logit_gamma = np.array([init_gamma_logit], dtype=np.float32)
        self.names: Tuple[str, ...] = ("A", "B", "g", "log_s", "logit_gamma")
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.names}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.names}
        self.t = 0

    def n_params(self) -> int:
        return int(sum(getattr(self, k).size for k in self.names))

    def _unit(self, vec: np.ndarray) -> np.ndarray:
        return vec / np.sqrt(np.sum(vec * vec) + np.float32(1e-8))

    def forward(self, x_lex: np.ndarray, x_ctx: np.ndarray, h_dst_orig: np.ndarray) -> Tuple[np.ndarray, dict]:
        u_lex = self._unit(x_lex @ self.W_lex)
        u_orth = self._unit(x_ctx @ self.W_orth)
        lg_raw = float(self.logit_gamma[0])
        lg_clip = max(-GATE_CLAMP, min(GATE_CLAMP, lg_raw))
        gam = np.float32(1.0 / (1.0 + math.exp(-lg_clip)))
        base = (np.float32(1.0) - gam) * u_lex + gam * u_orth

        z_lo = x_lex @ self.A
        raw = base + self.alpha_r * (z_lo @ self.B)
        rn = np.sqrt(np.sum(raw * raw) + np.float32(1e-8))
        u = raw / rn

        ls_raw = float(self.log_s[0])
        ls_clip = max(-LOG_S_CLAMP, min(LOG_S_CLAMP, ls_raw))
        s32 = np.float32(math.exp(ls_clip))
        inj = u * (self.norm_dst * s32)

        g_raw = float(self.g[0])
        g_clip = max(-GATE_CLAMP, min(GATE_CLAMP, g_raw))
        a32 = np.float32(1.0 / (1.0 + math.exp(-g_clip)))
        out = (np.float32(1.0) - a32) * h_dst_orig + a32 * inj
        cache = {
            "x_lex": x_lex, "u_lex": u_lex, "u_orth": u_orth, "gam": gam,
            "z_lo": z_lo, "rn": rn, "u": u, "s32": s32, "inj": inj, "h0": h_dst_orig, "a32": a32,
            "ls_ok": (-LOG_S_CLAMP < ls_raw < LOG_S_CLAMP),
            "g_ok": (-GATE_CLAMP < g_raw < GATE_CLAMP),
            "gam_ok": (-GATE_CLAMP < lg_raw < GATE_CLAMP),
        }
        return out, cache

    def backward(self, d_out: np.ndarray, cache: dict) -> Dict[str, np.ndarray]:
        a32 = cache["a32"]
        inj = cache["inj"]
        h0 = cache["h0"]
        d_alpha = np.sum(d_out * (inj - h0))
        dg = d_alpha * a32 * (np.float32(1.0) - a32) if cache["g_ok"] else np.float32(0.0)
        d_log_s = np.sum(d_out * a32 * inj) if cache["ls_ok"] else np.float32(0.0)

        d_inj = d_out * a32 * (self.norm_dst * cache["s32"])
        u = cache["u"]
        rn = cache["rn"]
        d_raw = (d_inj - u * np.sum(d_inj * u)) / rn

        gam = cache["gam"]
        d_gam = np.sum(d_raw * (cache["u_orth"] - cache["u_lex"]))
        dlg = d_gam * gam * (np.float32(1.0) - gam) if cache["gam_ok"] else np.float32(0.0)

        d_lo = self.alpha_r * d_raw
        return {
            "A": np.outer(cache["x_lex"], d_lo @ self.B.T),
            "B": np.outer(cache["z_lo"], d_lo),
            "g": np.array([dg], dtype=np.float32),
            "log_s": np.array([d_log_s], dtype=np.float32),
            "logit_gamma": np.array([dlg], dtype=np.float32),
        }

    def step_adamw(self, grads: Mapping[str, np.ndarray], lr: float, wd: float = LORA_WD) -> None:
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        lr_t = lr * math.sqrt(1.0 - b2 ** self.t) / (1.0 - b1 ** self.t)
        for k in self.names:
            p = getattr(self, k)
            gr = np.clip(grads[k], -2.0, 2.0)
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * gr
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (gr * gr)
            decay = 0.0 if k in ("g", "log_s", "logit_gamma") else wd
            p -= lr_t * (self.m[k] / (np.sqrt(self.v[k]) + eps) + decay * p)
        self.g[0] = np.float32(np.clip(self.g[0], -GATE_CLAMP, GATE_CLAMP))
        self.log_s[0] = np.float32(np.clip(self.log_s[0], -LOG_S_CLAMP, LOG_S_CLAMP))
        self.logit_gamma[0] = np.float32(np.clip(self.logit_gamma[0], -GATE_CLAMP, GATE_CLAMP))


def verify_hybrid_grads(
    engine: SmolLM2Full30LayerEngine,
    W_lex: np.ndarray,
    W_orth: np.ndarray,
    norm_dst: float,
    x_lex: np.ndarray,
    x_ctx: np.ndarray,
    h24: np.ndarray,
    tid: int,
) -> Dict[str, float]:
    errs: Dict[str, float] = {}
    _, lp0, _ = partial_fwd_bwd_last_kl(engine, h24, 24, tid)
    p0 = np.exp(lp0).astype(np.float32)
    net = DualBasisLoRAStitcher(W_lex, W_orth, norm_dst=norm_dst, seed=123, rank=LORA_RANK, scale=LORA_SCALE)
    rng = np.random.default_rng(456)
    net.B = (rng.standard_normal(net.B.shape) * 0.05).astype(np.float32)
    hc = h24.copy()
    hc[-1], cache = net.forward(x_lex, x_ctx, h24[-1])
    _, _, dh = partial_fwd_bwd_last_kl(engine, hc, 24, tid, soft_prior=p0, kl_beta=KL_BETA)
    grads = net.backward(dh, cache)
    for pname, eps_p in (("g", 2e-2), ("log_s", 1e-2), ("logit_gamma", 2e-2), ("B", 5e-2), ("A", 5e-2)):
        arr = getattr(net, pname)
        dv = (grads[pname] / (np.linalg.norm(grads[pname]) + 1e-12)).astype(np.float32)
        orig = arr.copy()
        arr[:] = orig + np.float32(eps_p) * dv
        hp = h24.copy(); hp[-1], _ = net.forward(x_lex, x_ctx, h24[-1])
        lp_p, _, _ = partial_fwd_bwd_last_kl(engine, hp, 24, tid, soft_prior=p0, kl_beta=KL_BETA)
        arr[:] = orig - np.float32(eps_p) * dv
        hm = h24.copy(); hm[-1], _ = net.forward(x_lex, x_ctx, h24[-1])
        lp_m, _, _ = partial_fwd_bwd_last_kl(engine, hm, 24, tid, soft_prior=p0, kl_beta=KL_BETA)
        arr[:] = orig
        fd = (lp_p - lp_m) / (2.0 * eps_p)
        an = float(np.sum(grads[pname] * dv))
        rel = abs(fd - an) / max(1e-4, abs(fd) + abs(an))
        errs[f"hybrid_{pname}_rel_err"] = round(rel, 6)
        if rel > 0.01:
            raise AssertionError(f"Hybrid grad check failed for {pname}: ana={an:.6f} fd={fd:.6f} rel={rel:.6f}")
    return errs


def eval_arm(
    engine: SmolLM2Full30LayerEngine,
    net: Any,
    items: Sequence[dict],
    pm: Mapping[str, str],
    X_lex: np.ndarray,
    X_ctx: np.ndarray,
    bnds: Sequence[Dict[int, np.ndarray]],
    ld: int,
    is_hybrid: bool,
    zero_s: bool,
) -> Dict[str, Any]:
    id_to_it = {it["id"]: it for it in items}
    xl_map = {it["id"]: (np.zeros_like(X_lex[i]) if zero_s else X_lex[i]) for i, it in enumerate(items)}
    xc_map = {it["id"]: (np.zeros_like(X_ctx[i]) if zero_s else X_ctx[i]) for i, it in enumerate(items)}
    lp_g, lp_d = {}, {}
    for i, it in enumerate(items):
        iid, pid = it["id"], pm[it["id"]]
        hg = bnds[i][ld].copy()
        hd = bnds[i][ld].copy()
        if is_hybrid:
            hg[-1], _ = net.forward(xl_map[iid], xc_map[iid], hg[-1])
            hd[-1], _ = net.forward(xl_map[pid], xc_map[pid], hd[-1])
        else:
            hg[-1], _ = net.forward(xl_map[iid], hg[-1])
            hd[-1], _ = net.forward(xl_map[pid], hd[-1])
        lg_g = readout_logits(engine, hg[-1]) if ld == 30 else forward_hooked(engine, hg, start_layer=ld, end_layer=30)[0]
        lg_d = readout_logits(engine, hd[-1]) if ld == 30 else forward_hooked(engine, hd, start_layer=ld, end_layer=30)[0]
        lp_g[iid] = log_softmax_f64(lg_g)
        lp_d[iid] = log_softmax_f64(lg_d)
    ds, glp = [], []
    pair_ok = sw = 0
    for it in items:
        iid, pid = it["id"], pm[it["id"]]
        yi, yp = it["target_id"], id_to_it[pid]["target_id"]
        ds.append(symmetric_swap_contrast(lp_g[iid][yi], lp_d[iid][yi], lp_g[pid][yp], lp_d[pid][yp]))
        glp.append(float(lp_g[iid][yi]))
        pair_ok += int(lp_g[iid][yi] > lp_g[iid][yp])
        sw += int(int(np.argmax(lp_g[iid])) != int(np.argmax(lp_d[iid])))
    st = eval_logits_stats([lp_g[it["id"]] for it in items], [it["target_id"] for it in items])
    out = {
        **st,
        "binary_pair_acc_pct": round(pair_ok * 100.0 / len(items), 4),
        "answer_switch_rate_pct": round(sw * 100.0 / len(items), 4),
        "delta_sym": ds,
        "gold_target_logp": glp,
        "learned_alpha": round(float(1.0 / (1.0 + math.exp(-float(np.clip(net.g[0], -10.0, 10.0))))), 4),
        "learned_gamma": round(float(1.0 / (1.0 + math.exp(-float(np.clip(net.logit_gamma[0], -10.0, 10.0))))), 4) if is_hybrid else 0.0,
    }
    return out


def compute_pareto_frontier(
    engine: SmolLM2Full30LayerEngine,
    qlm: Mapping[str, np.ndarray],
    items: Sequence[dict],
    pm: Mapping[str, str],
    bnds: Sequence[Dict[int, np.ndarray]],
    dst_norm_30: float,
    tag: str,
) -> Dict[str, Any]:
    """Compare sparse top-K Qwen shared-vocab prob blend & p_Q^(K)@E_S zero-shot embedding stitch."""
    id_to_idx = {it["id"]: i for i, it in enumerate(items)}
    s_recv_lp = [log_softmax_f64(readout_logits(engine, bnds[i][30][-1])) for i in range(len(items))]
    s_recv_p = [np.exp(lp) for lp in s_recv_lp]
    s_top_sids = qlm[f"{tag}_s_top_sids"]
    s_top_lp = qlm[f"{tag}_s_top_lp"].astype(np.float64)
    vocab_sz = len(engine.embed_tokens)

    prob_blend: Dict[str, Any] = {}
    emb_stitch: Dict[str, Any] = {}
    for K in K_GRID:
        # 1. Sparse prob blend p_mix = 0.5*p_S + 0.5*p_Q^(K) (renormalized over top-K shared!)
        lps_g, lps_d = [], []
        z_vecs = []
        for i in range(len(items)):
            ids_k = s_top_sids[i, :K]
            lpk = s_top_lp[i, :K]
            lpk = lpk - np.max(lpk)
            pk = np.exp(lpk); pk /= np.sum(pk)
            q_full = np.zeros((vocab_sz,), dtype=np.float64)
            q_full[ids_k] = pk
            pmix = 0.5 * s_recv_p[i] + 0.5 * q_full
            lps_g.append(np.log(np.maximum(pmix, 1e-30)))
            emb_v = pk.astype(np.float32) @ engine.embed_tokens[ids_k]
            z_vecs.append(emb_v / (np.linalg.norm(emb_v) + 1e-8))
        for i, it in enumerate(items):
            p_i = id_to_idx[pm[it["id"]]]
            ids_k = s_top_sids[p_i, :K]
            lpk = s_top_lp[p_i, :K]; lpk -= np.max(lpk)
            pk = np.exp(lpk); pk /= np.sum(pk)
            q_full = np.zeros((vocab_sz,), dtype=np.float64)
            q_full[ids_k] = pk
            pmix = 0.5 * s_recv_p[i] + 0.5 * q_full
            lps_d.append(np.log(np.maximum(pmix, 1e-30)))
        st_b = eval_logits_stats(lps_g, [it["target_id"] for it in items])
        bin_b = sum(1 for i, it in enumerate(items) if lps_g[i][it["target_id"]] > lps_g[i][it["alt_target_id"]])
        ds_b = [
            symmetric_swap_contrast(lps_g[i][it["target_id"]], lps_d[i][it["target_id"]], lps_g[id_to_idx[pm[it["id"]]]][items[id_to_idx[pm[it["id"]]]]["target_id"]], lps_d[id_to_idx[pm[it["id"]]]][items[id_to_idx[pm[it["id"]]]]["target_id"]])
            for i, it in enumerate(items)
        ]
        prob_blend[f"K{K}"] = {
            "K": K, "bytes_compact": 4 + 4 * K,
            **st_b,
            "binary_pair_acc_pct": round(bin_b * 100.0 / len(items), 4),
            "mean_delta_sym": round(float(np.mean(ds_b)), 5),
        }

        # 2. Zero-shot embedding stitch `0.5*h_30 + 0.5*dst_norm*norm(p_Q^(K)@E_S)`
        el_g, el_d = [], []
        for i, it in enumerate(items):
            p_i = id_to_idx[pm[it["id"]]]
            hg = np.float32(0.5) * bnds[i][30][-1] + np.float32(0.5 * dst_norm_30) * z_vecs[i]
            hd = np.float32(0.5) * bnds[i][30][-1] + np.float32(0.5 * dst_norm_30) * z_vecs[p_i]
            el_g.append(log_softmax_f64(readout_logits(engine, hg)))
            el_d.append(log_softmax_f64(readout_logits(engine, hd)))
        st_e = eval_logits_stats(el_g, [it["target_id"] for it in items])
        bin_e = sum(1 for i, it in enumerate(items) if el_g[i][it["target_id"]] > el_g[i][it["alt_target_id"]])
        ds_e = [
            symmetric_swap_contrast(el_g[i][it["target_id"]], el_d[i][it["target_id"]], el_g[id_to_idx[pm[it["id"]]]][items[id_to_idx[pm[it["id"]]]]["target_id"]], el_d[id_to_idx[pm[it["id"]]]][items[id_to_idx[pm[it["id"]]]]["target_id"]])
            for i, it in enumerate(items)
        ]
        emb_stitch[f"K{K}"] = {
            "K": K, "bytes_compact": 4 + 4 * K,
            **st_e,
            "binary_pair_acc_pct": round(bin_e * 100.0 / len(items), 4),
            "mean_delta_sym": round(float(np.mean(ds_e)), 5),
        }
    return {"sparse_prob_blend": prob_blend, "sparse_embed_stitch_L30": emb_stitch}


def compute_run_signature() -> str:
    payload = {
        "script_sha256": file_sha256(Path(__file__)),
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "seeds": SEEDS,
        "fixed_epochs": FIXED_EPOCHS,
        "thresholds": THRESHOLDS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def render_chart_07(rep: dict, out_png: Path) -> str:
    W, H = 1560, 920
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    fms = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 11)

    d.text((28, 14), "CAUSAL-RELAY-07 -- DUAL-BASIS HYBRID, QWEN SENDER CEILING & SPARSE-PROB PARETO FRONTIER", fill=(238, 244, 255), font=fb(19))
    d.text((28, 42), "64 held-out pairs + 24 OOT passive/paraphrase | 5 seeds 10101..10105 | Fixed ep=8 | 39,234 shared tokens | External repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: Confirmatory H1-H4
    d.rounded_rectangle([24, 70, 770, 444], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Dual-Basis Hypotheses at ep=8 (nats)", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 L30 hyb - wlex (logP) >0.15", "H1_L30_hyb_minus_wlex_logp", 0.15, rep["hypotheses"]["H1"]["supported"]),
        ("H2 L30 hyb - nosnd       >0.50", "H2_L30_hyb_minus_nosnd", 0.50, rep["hypotheses"]["H2"]["supported"]),
        ("H3 L30 hyb - wlex (dsym) >0.05", "H3_L30_hyb_minus_wlex_dsym", 0.05, rep["hypotheses"]["H3"]["supported"]),
        ("H4 L24 hyb - wlex (dsym) >0.05", "H4_L24_hyb_minus_wlex_dsym", 0.05, rep["hypotheses"]["H4"]["supported"]),
        ("Exp L30 hyb d_sym", "EXP_L30_hyb_dsym", None, None),
        ("Exp L24 hyb d_sym", "EXP_L24_hyb_dsym", None, None),
    ]
    vals = [-0.2, 0.6]
    for _, k, thr, _ in rows:
        sc, bc = aggs[k]["seed_t_ci95"], aggs[k]["item_bootstrap_ci95"]
        vals.extend([sc["low"], sc["high"], bc["low"], bc["high"]])
        if thr is not None:
            vals.append(thr)
    vmin, vmax = min(vals) * 1.12, max(vals) * 1.14
    x0, x1 = 278, 738
    mx = lambda v: x0 + int((v - vmin) / max(1e-9, vmax - vmin) * (x1 - x0))  # noqa: E731
    d.line([mx(0.0), 116, mx(0.0), 406], fill=(100, 116, 139), width=2)
    for i, (lbl, k, thr, ok) in enumerate(rows):
        y = 144 + i * 44
        sc, bc = aggs[k]["seed_t_ci95"], aggs[k]["item_bootstrap_ci95"]
        col = (148, 163, 184) if ok is None else ((52, 211, 153) if ok else (248, 113, 113))
        d.text((38, y - 7), lbl, fill=(224, 235, 255), font=fms)
        if thr is not None:
            d.line([mx(thr), y - 13, mx(thr), y + 13], fill=(251, 191, 36), width=2)
        d.line([mx(sc["low"]), y, mx(sc["high"]), y], fill=col, width=4)
        d.line([mx(bc["low"]), y - 6, mx(bc["low"]), y + 6], fill=(56, 189, 248), width=2)
        d.line([mx(bc["high"]), y - 6, mx(bc["high"]), y + 6], fill=(56, 189, 248), width=2)
        d.ellipse([mx(sc["mean"]) - 5, y - 5, mx(sc["mean"]) + 5, y + 5], fill=col)
        txt = f"{sc['mean']:+.3f} [{sc['low']:+.3f},{sc['high']:+.3f}]"
        tx_lbl = mx(sc["high"]) + 8 if mx(sc["high"]) < 520 else max(x0 + 4, mx(bc["low"]) - 188)
        d.text((tx_lbl, y + 10), txt, fill=(180, 200, 230), font=fms)
    d.text((40, 416), "green=pass  red=fail  grey=exploratory  yellow=threshold  blue ticks=10k boot CI", fill=(143, 165, 212), font=fms)

    # Panel 2: Qwen2.5-0.5B Sender Ceiling (v2 & OOT)
    d.rounded_rectangle([792, 70, 1536, 444], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((812, 84), "2. Qwen2.5-0.5B Sender Ceiling (Exact Tied lm_head)", fill=(56, 189, 248), font=fb(14))
    qm = rep["qwen_sender_ceiling"]["splits"]
    qh, qo = qm["ho"], qm["oot"]
    lines = [
        f"IN-TEMPLATE v2 (64 items): T1={qh['top1_pct']:5.1f}%  T5={qh['top5_pct']:5.1f}%  T16={qh['top16_pct']:5.1f}%  Bin={qh['binary_pair_acc_pct']:5.1f}%  d={qh['mean_delta_sym']:+.2f}",
    ]
    for f in FAMILIES:
        fv = qh["per_family"][f]
        lines.append(f"  {f:<16}: T1={fv['top1_pct']:5.1f}%  T5={fv['top5_pct']:5.1f}%  Bin={fv['bin_acc_pct']:5.1f}%  logP={fv['logp']:+6.2f}  d={fv['delta_sym']:+.2f}")
    lines.append("")
    lines.append(f"OOT PASSIVE/PARA (24): T1={qo['top1_pct']:5.1f}%  T5={qo['top5_pct']:5.1f}%  T16={qo['top16_pct']:5.1f}%  Bin={qo['binary_pair_acc_pct']:5.1f}%  d={qo['mean_delta_sym']:+.2f}")
    for f in OOT_FAMILIES:
        fv = qo["per_family"][f]
        lines.append(f"  {f:<16}: T1={fv['top1_pct']:5.1f}%  T5={fv['top5_pct']:5.1f}%  Bin={fv['bin_acc_pct']:5.1f}%  logP={fv['logp']:+6.2f}  d={fv['delta_sym']:+.2f}")
    lines.append("")
    b0 = rep["reference_baselines"]
    lines.append(f"Receiver B0 oracle text : T1={b0['B0_top1_pct']:5.1f}%  T5={b0['B0_top5_pct']:5.1f}%  logP={b0['B0_logp']:+6.2f}")
    lines.append(f"OOT B0 oracle text      : T1={b0['B0_oot_top1_pct']:5.1f}%  T5={b0['B0_oot_top5_pct']:5.1f}%  logP={b0['B0_oot_logp']:+6.2f}")
    for i, ln in enumerate(lines):
        col = (56, 189, 248) if i in (0, 6) else ((251, 191, 36) if i >= 11 else (224, 235, 255))
        d.text((812, 120 + i * 24), ln, fill=col, font=fms)

    # Panel 3: Rate-Accuracy Pareto Table (SparseProb vs SparseEmbed vs Continuous LoRA)
    d.rounded_rectangle([24, 464, 968, 898], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 478), "3. Rate-Accuracy Comparison: Sparse Top-K vs Continuous Dual-Basis (64 held-out)", fill=(167, 139, 250), font=fb(14))
    hdr = f"{'Method':<26} {'Bytes':>6} {'T1%':>5} {'T5%':>5} {'Bin%':>5} {'logP':>6} {'d_sym':>6} {'gamma':>6} {'OOT_B':>5}"
    d.text((40, 512), hdr, fill=(143, 165, 212), font=fms)
    pb = rep["pareto_ho"]["sparse_prob_blend"]
    es = rep["pareto_ho"]["sparse_embed_stitch_L30"]
    pbo = rep["pareto_oot"]["sparse_prob_blend"]
    eso = rep["pareto_oot"]["sparse_embed_stitch_L30"]
    am = rep["arm_summary_5seed"]
    tbl = [
        ("SparseProb K=1 (blend)", "8", pb["K1"]["top1_pct"], pb["K1"]["top5_pct"], pb["K1"]["binary_pair_acc_pct"], pb["K1"]["mean_target_logp"], pb["K1"]["mean_delta_sym"], None, pbo["K1"]["binary_pair_acc_pct"], (148, 163, 184)),
        ("SparseProb K=5 (blend)", "24", pb["K5"]["top1_pct"], pb["K5"]["top5_pct"], pb["K5"]["binary_pair_acc_pct"], pb["K5"]["mean_target_logp"], pb["K5"]["mean_delta_sym"], None, pbo["K5"]["binary_pair_acc_pct"], (148, 163, 184)),
        ("SparseProb K=64 (blend)", "260", pb["K64"]["top1_pct"], pb["K64"]["top5_pct"], pb["K64"]["binary_pair_acc_pct"], pb["K64"]["mean_target_logp"], pb["K64"]["mean_delta_sym"], None, pbo["K64"]["binary_pair_acc_pct"], (56, 189, 248)),
        ("p_Q^(K=5)@E_S L30 (0p)", "24", es["K5"]["top1_pct"], es["K5"]["top5_pct"], es["K5"]["binary_pair_acc_pct"], es["K5"]["mean_target_logp"], es["K5"]["mean_delta_sym"], None, eso["K5"]["binary_pair_acc_pct"], (251, 191, 36)),
        ("p_Q^(K=64)@E_S L30 (0p)", "260", es["K64"]["top1_pct"], es["K64"]["top5_pct"], es["K64"]["binary_pair_acc_pct"], es["K64"]["mean_target_logp"], es["K64"]["mean_delta_sym"], None, eso["K64"]["binary_pair_acc_pct"], (251, 191, 36)),
        ("L30_wlex_kl (11.8k)", "76/1.8k", am["L30_wlex_kl"]["top1_pct"]["mean"], am["L30_wlex_kl"]["top5_pct"]["mean"], am["L30_wlex_kl"]["binary_pair_acc_pct"]["mean"], am["L30_wlex_kl"]["mean_target_logp"]["mean"], am["L30_wlex_kl"]["delta_sym_mean"]["mean"], 0.0, am["L30_wlex_kl"]["oot_pair_acc_pct"]["mean"], (224, 235, 255)),
        ("L30_hybrid_kl * (11.8k)", "76/1.8k", am["L30_hybrid_kl"]["top1_pct"]["mean"], am["L30_hybrid_kl"]["top5_pct"]["mean"], am["L30_hybrid_kl"]["binary_pair_acc_pct"]["mean"], am["L30_hybrid_kl"]["mean_target_logp"]["mean"], am["L30_hybrid_kl"]["delta_sym_mean"]["mean"], am["L30_hybrid_kl"]["learned_gamma"]["mean"], am["L30_hybrid_kl"]["oot_pair_acc_pct"]["mean"], (52, 211, 153)),
        ("L30_hybrid_nosnd (x=0)", "0", am["L30_hybrid_nosnd"]["top1_pct"]["mean"], am["L30_hybrid_nosnd"]["top5_pct"]["mean"], am["L30_hybrid_nosnd"]["binary_pair_acc_pct"]["mean"], am["L30_hybrid_nosnd"]["mean_target_logp"]["mean"], am["L30_hybrid_nosnd"]["delta_sym_mean"]["mean"], am["L30_hybrid_nosnd"]["learned_gamma"]["mean"], am["L30_hybrid_nosnd"]["oot_pair_acc_pct"]["mean"], (248, 113, 113)),
        ("L24_wlex_kl (11.8k)", "76/1.8k", am["L24_wlex_kl"]["top1_pct"]["mean"], am["L24_wlex_kl"]["top5_pct"]["mean"], am["L24_wlex_kl"]["binary_pair_acc_pct"]["mean"], am["L24_wlex_kl"]["mean_target_logp"]["mean"], am["L24_wlex_kl"]["delta_sym_mean"]["mean"], 0.0, am["L24_wlex_kl"]["oot_pair_acc_pct"]["mean"], (224, 235, 255)),
        ("L24_hybrid_kl (11.8k)", "76/1.8k", am["L24_hybrid_kl"]["top1_pct"]["mean"], am["L24_hybrid_kl"]["top5_pct"]["mean"], am["L24_hybrid_kl"]["binary_pair_acc_pct"]["mean"], am["L24_hybrid_kl"]["mean_target_logp"]["mean"], am["L24_hybrid_kl"]["delta_sym_mean"]["mean"], am["L24_hybrid_kl"]["learned_gamma"]["mean"], am["L24_hybrid_kl"]["oot_pair_acc_pct"]["mean"], (52, 211, 153)),
    ]
    for i, (nm, by, t1, t5, ba, lp, ds, gm, ob, col) in enumerate(tbl):
        y = 540 + i * 31
        gstr = "   -- " if gm is None else f"{gm:6.3f}"
        d.text((40, y), f"{nm:<26} {by:>7} {t1:5.1f} {t5:5.1f} {ba:5.1f} {lp:+6.2f} {ds:+6.2f} {gstr} {ob:5.1f}", fill=col, font=fms)
        bx0 = 754
        d.rounded_rectangle([bx0, y + 3, bx0 + 188, y + 13], radius=2, fill=(24, 34, 58))
        d.rounded_rectangle([bx0, y + 3, bx0 + max(2, int(max(0.0, min(100.0, ba)) * 1.88)), y + 13], radius=2, fill=col)
    d.text((40, 862), "* primary | Bytes: 4K+4 compact fp16 top-K vs 76B NTP v0.4 / 1792B raw BF16 vector", fill=(143, 165, 212), font=fms)

    # Panel 4: Per-family contrast (context_anchor watch!) + SparseProb K curve summary
    d.rounded_rectangle([990, 464, 1536, 898], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((1010, 478), "4. Per-Family d_sym (L30_hyb / L30_wlex / Qwen)", fill=(251, 191, 36), font=fb(14))
    pf_h = aggs["EXP_L30_hyb_dsym"]["per_family_means"]
    pf_w = aggs["EXP_L30_wlex_dsym"]["per_family_means"]
    p4_lines = ["In-template v2 Delta_sym (nats):"]
    for f in FAMILIES:
        p4_lines.append(f"  {f:<16}: {pf_h[f]:+.2f} / {pf_w[f]:+.2f} / {qh['per_family'][f]['delta_sym']:+.2f}")
    p4_lines.append("")
    p4_lines.append("Learned hybrid gamma (0=W_lex, 1=W_orth):")
    p4_lines.append(f"  L30_hybrid_kl: {am['L30_hybrid_kl']['learned_gamma']['mean']:.4f} +/- {am['L30_hybrid_kl']['learned_gamma']['std']:.4f}")
    p4_lines.append(f"  L24_hybrid_kl: {am['L24_hybrid_kl']['learned_gamma']['mean']:.4f} +/- {am['L24_hybrid_kl']['learned_gamma']['std']:.4f}")
    p4_lines.append("")
    p4_lines.append("Recovery vs Qwen Sender Ceiling (bin acc %):")
    q_bin = qh["binary_pair_acc_pct"]
    p4_lines.append(f"  Qwen Ceiling     : {q_bin:5.1f}% (T5={qh['top5_pct']:4.1f}%)")
    p4_lines.append(f"  L30_wlex_kl      : {am['L30_wlex_kl']['binary_pair_acc_pct']['mean']:5.1f}% ({100.0*am['L30_wlex_kl']['binary_pair_acc_pct']['mean']/max(1e-6,q_bin):.0f}% of ceil)")
    p4_lines.append(f"  L30_hybrid_kl    : {am['L30_hybrid_kl']['binary_pair_acc_pct']['mean']:5.1f}% ({100.0*am['L30_hybrid_kl']['binary_pair_acc_pct']['mean']/max(1e-6,q_bin):.0f}% of ceil)")
    p4_lines.append(f"  SparseProb K=64  : {pb['K64']['binary_pair_acc_pct']:5.1f}% ({100.0*pb['K64']['binary_pair_acc_pct']/max(1e-6,q_bin):.0f}% of ceil)")
    for i, ln in enumerate(p4_lines):
        col = (56, 189, 248) if i in (0, 6, 10) else (224, 235, 255)
        d.text((1010, 514 + i * 24), ln, fill=col, font=fms)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG", optimize=True)
    return file_sha256(out_png)


def run_one_arm(
    engine: SmolLM2Full30LayerEngine,
    W_lex: np.ndarray,
    wctx: Mapping[str, np.ndarray],
    tr_items: Sequence[dict],
    ho_items: Sequence[dict],
    oot_items: Sequence[dict],
    pm_ho: Mapping[str, str],
    pm_oot: Mapping[str, str],
    X_lex: Tuple[np.ndarray, np.ndarray, np.ndarray],
    X_ctx: Tuple[np.ndarray, np.ndarray, np.ndarray],
    tr_bnds: Sequence[Dict[int, np.ndarray]],
    ho_bnds: Sequence[Dict[int, np.ndarray]],
    oot_bnds: Sequence[Dict[int, np.ndarray]],
    dst_med_norm: Mapping[int, float],
    p_zs_map: Mapping[Tuple[int, str], List[np.ndarray]],
    sd: int,
    a_idx: int,
    spec: Tuple[str, int, str, bool],
) -> dict:
    arm_name, ld, kind, zero_s = spec
    t0 = time.perf_counter()
    is_hyb = kind == "hybrid"
    if is_hyb:
        net: Any = DualBasisLoRAStitcher(W_lex, wctx[f"W_orth_L{ld}"], norm_dst=dst_med_norm[ld], seed=derive_stream_seed(sd, 900 + a_idx), rank=LORA_RANK, scale=LORA_SCALE, init_gamma_logit=0.0)
    else:
        net = LoRAStitcher(W_lex, norm_dst=dst_med_norm[ld], seed=derive_stream_seed(sd, 900 + a_idx), rank=LORA_RANK, scale=LORA_SCALE)

    Xl_tr = np.zeros_like(X_lex[0]) if zero_s else X_lex[0]
    Xc_tr = np.zeros_like(X_ctx[0]) if zero_s else X_ctx[0]
    p_zs_list = p_zs_map[(ld, kind)]
    rng = derive_stream_rng(sd, 1000 + a_idx)

    for ep in range(FIXED_EPOCHS):
        order = rng.permutation(len(tr_items))
        lr = cosine_lr(ep, FIXED_EPOCHS, LORA_LR_START, LORA_LR_END)
        for bs in range(0, len(tr_items), BATCH_SIZE):
            b_ids = order[bs : bs + BATCH_SIZE]
            g_acc = {k: np.zeros_like(getattr(net, k)) for k in net.names}
            for idx in b_ids:
                ii = int(idx)
                it = tr_items[ii]
                hb = tr_bnds[ii][ld].copy()
                if is_hyb:
                    hb[-1], cache = net.forward(Xl_tr[ii], Xc_tr[ii], hb[-1])
                else:
                    hb[-1], cache = net.forward(Xl_tr[ii], hb[-1])
                _, _, dh = partial_fwd_bwd_last_kl(engine, hb, ld, it["target_id"], soft_prior=p_zs_list[ii], kl_beta=KL_BETA)
                gi = net.backward(dh, cache)
                for k in net.names:
                    g_acc[k] += gi[k] / float(len(b_ids))
            net.step_adamw(g_acc, lr=lr, wd=LORA_WD)

    ev_ho = eval_arm(engine, net, ho_items, pm_ho, X_lex[1], X_ctx[1], ho_bnds, ld, is_hyb, zero_s)
    ev_oot = eval_arm(engine, net, oot_items, pm_oot, X_lex[2], X_ctx[2], oot_bnds, ld, is_hyb, zero_s)
    return {
        "seed": sd, "arm": arm_name, "dst_layer": ld, "kind": kind, "zero_sender": zero_s,
        "n_params": net.n_params(), "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "ho": ev_ho, "oot": ev_oot,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CAUSAL-RELAY-07 dual-basis, sender ceiling & Pareto study.")
    ap.add_argument("--extract-qwen-logits-only", action="store_true")
    ap.add_argument("--grad-check-only", action="store_true")
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    if args.extract_qwen_logits_only:
        return extract_qwen_logits()

    t0 = time.perf_counter()
    sig = compute_run_signature()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Stage 1/5] Loading splits, caches, W_lex_v5, W_ctx_orth, Qwen lm_head stats (sig={sig})...", flush=True)
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    caps = np.load(ORACLE_CACHE_NPZ)
    oot_caps = np.load(OOT_CACHE_NPZ)
    wctx_d = np.load(WCTX_MAPS_NPZ)
    wctx = {k: wctx_d[k] for k in wctx_d.files}
    wctx_meta = json.loads(WCTX_META_JSON.read_text(encoding="utf-8"))
    assert wctx_meta.get("corpus_sha256") == EXPECTED_NEUTRAL_SHA
    qlm_d = np.load(QWEN_LM_NPZ)
    qlm = {k: qlm_d[k] for k in qlm_d.files}
    qlm_meta = json.loads(QWEN_LM_META.read_text(encoding="utf-8"))

    W_lex, n_lex_rows, oot_removed = build_leak_free_w_lex_v5(v2, oot)
    tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    engine = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))

    def compile_set(tasks: Sequence[Mapping[str, Any]]) -> List[dict]:
        return [
            {
                "id": t["id"], "family": t["family"],
                "target_id": int(tok.encode(" " + t["target"])[0]),
                "alt_target_id": int(tok.encode(" " + t["alt_target"])[0]),
                "recv_emb": engine.embed_tokens[tok.encode(t["receiver_prefix"] + t["receiver_bridge"])].astype(np.float32),
                "oracle_emb": engine.embed_tokens[tok.encode(t["oracle_text"])].astype(np.float32),
            }
            for t in tasks
        ]

    tr_items = compile_set(v2["train_tasks"])
    ho_items = compile_set(v2["heldout_tasks"])
    oot_items = compile_set(oot["tasks"])
    pm_ho = {a: b for a, b in v2["heldout_pairs"]} | {b: a for a, b in v2["heldout_pairs"]}
    pm_oot = {a: b for a, b in oot["pairs"]} | {b: a for a, b in oot["pairs"]}

    mu24_tr = caps["tr_L24"].astype(np.float64).mean(0, keepdims=True)
    X_lex = (
        unit_rows(caps["tr_L24"].astype(np.float64) - mu24_tr),
        unit_rows(caps["ho_L24"].astype(np.float64) - mu24_tr),
        unit_rows(oot_caps["oot_L24"].astype(np.float64) - mu24_tr),
    )
    mu_Q = wctx["mu_Q"].astype(np.float64)[None, :]
    c_Q = float(wctx["c_Q"][0])
    X_ctx = (
        ((caps["tr_L24"].astype(np.float64) - mu_Q) / c_Q).astype(np.float32),
        ((caps["ho_L24"].astype(np.float64) - mu_Q) / c_Q).astype(np.float32),
        ((oot_caps["oot_L24"].astype(np.float64) - mu_Q) / c_Q).astype(np.float32),
    )

    print("[Stage 2/5] Capturing boundaries & verifying DualBasisLoRA gradients...", flush=True)
    tr_bnds = [forward_hooked(engine, it["recv_emb"], capture_boundaries=True)[2] for it in tr_items]
    dst_med_norm = {l: float(np.median([np.linalg.norm(b[l][-1]) for b in tr_bnds])) for l in (24, 30)}
    grad_errs = verify_hybrid_grads(
        engine, W_lex, wctx["W_orth_L24"], dst_med_norm[24],
        X_lex[0][0], X_ctx[0][0], tr_bnds[0][24], tr_items[0]["target_id"],
    )
    print(f"  DualBasisLoRA grad checks PASSED (<0.01): {grad_errs}", flush=True)
    if args.grad_check_only:
        print(json.dumps({"grad_check_only": True, "grad_checks": grad_errs}, indent=2))
        return 0

    ho_bnds = [forward_hooked(engine, it["recv_emb"], capture_boundaries=True)[2] for it in ho_items]
    oot_bnds = [forward_hooked(engine, it["recv_emb"], capture_boundaries=True)[2] for it in oot_items]

    # Step-0 zero-shot KL priors
    p_zs_map: Dict[Tuple[int, str], List[np.ndarray]] = {}
    for _, ld, kind, _ in ARM_SPECS:
        key = (ld, kind)
        if key in p_zs_map:
            continue
        is_hyb = kind == "hybrid"
        zn: Any = DualBasisLoRAStitcher(W_lex, wctx[f"W_orth_L{ld}"], norm_dst=dst_med_norm[ld], seed=0, init_gamma_logit=0.0) if is_hyb else LoRAStitcher(W_lex, norm_dst=dst_med_norm[ld], seed=0, cal_only=True, init_gate=0.0)
        priors = []
        for ii in range(len(tr_items)):
            hb = tr_bnds[ii][ld].copy()
            hb[-1], _ = zn.forward(X_lex[0][ii], X_ctx[0][ii], hb[-1]) if is_hyb else zn.forward(X_lex[0][ii], hb[-1])
            lg = readout_logits(engine, hb[-1]) if ld == 30 else forward_hooked(engine, hb, start_layer=ld, end_layer=30)[0]
            priors.append(np.exp(log_softmax_f64(lg)).astype(np.float32))
        p_zs_map[key] = priors

    print("[Stage 3/5] Computing Sparse-Prob & p_Q^(K)@E_S Pareto frontiers + B0...", flush=True)
    b0_ho = eval_logits_stats([forward_hooked(engine, it["oracle_emb"])[0] for it in ho_items], [it["target_id"] for it in ho_items])
    b0_oot = eval_logits_stats([forward_hooked(engine, it["oracle_emb"])[0] for it in oot_items], [it["target_id"] for it in oot_items])
    pareto_ho = compute_pareto_frontier(engine, qlm, ho_items, pm_ho, ho_bnds, dst_med_norm[30], "ho")
    pareto_oot = compute_pareto_frontier(engine, qlm, oot_items, pm_oot, oot_bnds, dst_med_norm[30], "oot")
    for K in (1, 5, 64):
        pb = pareto_ho["sparse_prob_blend"][f"K{K}"]
        es = pareto_ho["sparse_embed_stitch_L30"][f"K{K}"]
        print(f"  Pareto K={K:<2}: ProbBlend T1={pb['top1_pct']:4.1f}% T5={pb['top5_pct']:4.1f}% bin={pb['binary_pair_acc_pct']:5.1f}% logP={pb['mean_target_logp']:+6.2f} d={pb['mean_delta_sym']:+.3f} | Emb@L30 T1={es['top1_pct']:4.1f}% T5={es['top5_pct']:4.1f}% bin={es['binary_pair_acc_pct']:5.1f}% d={es['mean_delta_sym']:+.3f}", flush=True)

    if not args.aggregate_only:
        seed_list = [args.only_seed] if args.only_seed is not None else SEEDS
        print(f"[Stage 4/5] Running {len(seed_list)} seeds x {len(ARM_SPECS)} arms (fixed ep={FIXED_EPOCHS})...", flush=True)
        for sd in seed_list:
            for a_idx, spec in enumerate(ARM_SPECS):
                nm = spec[0]
                cp = CKPT_DIR / f"s{sd}_{nm}.json"
                if cp.exists():
                    ex = json.loads(cp.read_text(encoding="utf-8"))
                    if ex.get("run_signature") == sig:
                        print(f"  [SKIP] s={sd} {nm}: T1={ex['ho']['top1_pct']:.1f}% bin={ex['ho']['binary_pair_acc_pct']:.1f}% d={np.mean(ex['ho']['delta_sym']):+.3f}", flush=True)
                        continue
                rec = run_one_arm(
                    engine, W_lex, wctx, tr_items, ho_items, oot_items, pm_ho, pm_oot,
                    X_lex, X_ctx, tr_bnds, ho_bnds, oot_bnds, dst_med_norm, p_zs_map, sd, a_idx, spec,
                )
                rec["run_signature"] = sig
                write_strict_json(cp, rec)
                print(
                    f"  s={sd} {nm:<18} ({rec['elapsed_seconds']:4.1f}s): "
                    f"T1={rec['ho']['top1_pct']:4.1f}% T5={rec['ho']['top5_pct']:4.1f}% bin={rec['ho']['binary_pair_acc_pct']:5.1f}% "
                    f"logP={rec['ho']['mean_target_logp']:+6.2f} d={np.mean(rec['ho']['delta_sym']):+.3f} "
                    f"gam={rec['ho']['learned_gamma']:.3f} OOT_d={np.mean(rec['oot']['delta_sym']):+.3f}",
                    flush=True,
                )
        if args.only_seed is not None:
            return 0

    print("[Stage 5/5] Aggregating 5x5 checkpoints & rendering Pareto chart...", flush=True)
    arm_records: Dict[str, List[dict]] = {spec[0]: [] for spec in ARM_SPECS}
    for spec in ARM_SPECS:
        nm = spec[0]
        for sd in SEEDS:
            cp = CKPT_DIR / f"s{sd}_{nm}.json"
            rec = json.loads(cp.read_text(encoding="utf-8"))
            if rec.get("run_signature") != sig:
                raise ValueError(f"sig mismatch in {cp}")
            arm_records[nm].append(rec)

    item_fams = [it["family"] for it in ho_items]
    def p_diff(a: str, b: str, field: str) -> List[List[float]]:
        return [[x - y for x, y in zip(r1["ho"][field], r2["ho"][field])] for r1, r2 in zip(arm_records[a], arm_records[b])]

    eff_specs = {
        "H1_L30_hyb_minus_wlex_logp": (p_diff("L30_hybrid_kl", "L30_wlex_kl", "gold_target_logp"), item_fams, FAMILIES),
        "H2_L30_hyb_minus_nosnd": (p_diff("L30_hybrid_kl", "L30_hybrid_nosnd", "gold_target_logp"), item_fams, FAMILIES),
        "H3_L30_hyb_minus_wlex_dsym": (p_diff("L30_hybrid_kl", "L30_wlex_kl", "delta_sym"), item_fams, FAMILIES),
        "H4_L24_hyb_minus_wlex_dsym": (p_diff("L24_hybrid_kl", "L24_wlex_kl", "delta_sym"), item_fams, FAMILIES),
        "EXP_L30_hyb_dsym": ([r["ho"]["delta_sym"] for r in arm_records["L30_hybrid_kl"]], item_fams, FAMILIES),
        "EXP_L30_wlex_dsym": ([r["ho"]["delta_sym"] for r in arm_records["L30_wlex_kl"]], item_fams, FAMILIES),
        "EXP_L24_hyb_dsym": ([r["ho"]["delta_sym"] for r in arm_records["L24_hybrid_kl"]], item_fams, FAMILIES),
    }
    holm_keys = ["H1_L30_hyb_minus_wlex_logp", "H2_L30_hyb_minus_nosnd", "H3_L30_hyb_minus_wlex_dsym", "H4_L24_hyb_minus_wlex_dsym"]
    aggregates: Dict[str, Any] = {}
    raw_ps: Dict[str, float] = {}
    for e_idx, (k, (mat, fvec, fnames)) in enumerate(eff_specs.items()):
        s_means = [float(np.mean(row)) for row in mat]
        item_avg = np.mean(np.asarray(mat, dtype=np.float64), axis=0).tolist()
        sci = student_t_ci95(s_means)
        bci = stratified_bootstrap_ci95_fams(item_avg, fvec, effect_index=700 + e_idx, n_resamples=10_000)
        fam_m = {f: round(float(np.mean([v for v, fm in zip(item_avg, fvec) if fm == f])), 6) for f in fnames}
        ent: Dict[str, Any] = {"seed_means": s_means, "seed_t_ci95": sci, "item_bootstrap_ci95": bci, "per_family_means": fam_m, "positive_seeds": int(sum(1 for x in s_means if x > 0.0))}
        if k in holm_keys:
            sf = sign_flip_pvalue(item_avg, hypothesis_index=70 + holm_keys.index(k), n_draws=20_000)
            ent["sign_flip"] = sf
            raw_ps[k] = sf["p_value"]
        aggregates[k] = ent
    for k, hp in zip(holm_keys, holm_adjust([raw_ps[k] for k in holm_keys])):
        aggregates[k]["holm_p_value"] = float(hp)

    hypotheses = {
        hk: evaluate_decision_rule(aggregates[mk]["seed_means"], aggregates[mk]["seed_t_ci95"], aggregates[mk]["item_bootstrap_ci95"], THRESHOLDS[hk], aggregates[mk]["holm_p_value"])
        for hk, mk in (
            ("H1", "H1_L30_hyb_minus_wlex_logp"), ("H2", "H2_L30_hyb_minus_nosnd"),
            ("H3", "H3_L30_hyb_minus_wlex_dsym"), ("H4", "H4_L24_hyb_minus_wlex_dsym"),
        )
    }
    arm_summary = {
        nm: {
            "n_params": recs[0]["n_params"],
            "top1_pct": student_t_ci95([r["ho"]["top1_pct"] for r in recs]),
            "top5_pct": student_t_ci95([r["ho"]["top5_pct"] for r in recs]),
            "mean_target_logp": student_t_ci95([r["ho"]["mean_target_logp"] for r in recs]),
            "binary_pair_acc_pct": student_t_ci95([r["ho"]["binary_pair_acc_pct"] for r in recs]),
            "answer_switch_rate_pct": student_t_ci95([r["ho"]["answer_switch_rate_pct"] for r in recs]),
            "delta_sym_mean": student_t_ci95([float(np.mean(r["ho"]["delta_sym"])) for r in recs]),
            "learned_alpha": student_t_ci95([r["ho"]["learned_alpha"] for r in recs]),
            "learned_gamma": student_t_ci95([r["ho"]["learned_gamma"] for r in recs]),
            "oot_top1_pct": student_t_ci95([r["oot"]["top1_pct"] for r in recs]),
            "oot_top5_pct": student_t_ci95([r["oot"]["top5_pct"] for r in recs]),
            "oot_pair_acc_pct": student_t_ci95([r["oot"]["binary_pair_acc_pct"] for r in recs]),
            "oot_delta_sym_mean": student_t_ci95([float(np.mean(r["oot"]["delta_sym"])) for r in recs]),
        }
        for nm, recs in arm_records.items()
    }

    report = {
        "schema": "causal-relay-audit/7.0",
        "study_id": "CAUSAL-RELAY-07",
        "run_signature": sig,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "evidence_class": "internal_self_reported",
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "design": {"in_template_sha256": EXPECTED_SPLIT_SHA, "oot_paraphrase_sha256": EXPECTED_OOT_SHA, "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA, "w_lex_clean_rows": n_lex_rows, "w_lex_additional_oot_removed": oot_removed, "seeds": SEEDS, "fixed_epochs": FIXED_EPOCHS, "thresholds_nats": THRESHOLDS},
        "gradient_checks": grad_errs,
        "qwen_sender_ceiling": qlm_meta,
        "reference_baselines": {"B0_top1_pct": b0_ho["top1_pct"], "B0_top5_pct": b0_ho["top5_pct"], "B0_logp": b0_ho["mean_target_logp"], "B0_oot_top1_pct": b0_oot["top1_pct"], "B0_oot_top5_pct": b0_oot["top5_pct"], "B0_oot_logp": b0_oot["mean_target_logp"]},
        "pareto_ho": pareto_ho,
        "pareto_oot": pareto_oot,
        "arm_summary_5seed": arm_summary,
        "aggregates": aggregates,
        "hypotheses": hypotheses,
        "limitations": [
            "Single base-model pair (Qwen2.5-0.5B -> SmolLM2-135M), white-box receiver access, 64 in-template + 24 OOT pairs.",
            "SparseProb_K requires sender vocab decoding + 39,234/49,152 exact string intersection; byte estimates count fp16 prob + uint16 ID + 4B header (no compression/framing overhead).",
            "Sender ceiling, Pareto curves, and learned gamma are exploratory diagnostics; H1-H4 evaluate strictly at fixed ep=8.",
            "Author-run, self-reported; external independent reproductions remain 0.",
        ],
        "artifacts": {"command": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay07_dualbasis_and_ceiling.py", "report_path": "bench/causal_relay_07_report.json", "figure_path": "assets/causal_relay_07_dualbasis_pareto.png"},
    }
    fig_path = ASSETS_DIR / "causal_relay_07_dualbasis_pareto.png"
    report["artifacts"]["figure_sha256"] = render_chart_07(report, fig_path)
    rep_path = BENCH_DIR / "causal_relay_07_report.json"
    rep_sha = write_strict_json(rep_path, report)
    print(json.dumps({
        "done": True, "run_signature": sig, "runtime_seconds": report["runtime_seconds"],
        "report_sha256": rep_sha, "figure_sha256": report["artifacts"]["figure_sha256"],
        "hypotheses": {h: {"supported": hypotheses[h]["supported"], "mean": round(aggregates[mk]["seed_t_ci95"]["mean"], 4), "failed": hypotheses[h]["failed_criteria"]} for h, mk in (("H1", "H1_L30_hyb_minus_wlex_logp"), ("H2", "H2_L30_hyb_minus_nosnd"), ("H3", "H3_L30_hyb_minus_wlex_dsym"), ("H4", "H4_L24_hyb_minus_wlex_dsym"))},
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
