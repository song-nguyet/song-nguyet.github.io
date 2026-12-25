#!/usr/bin/env python3
"""CAUSAL-RELAY-02: Contextual-sender cross-family causal relay audit.

Sender:  REAL 24-layer `Qwen/Qwen2.5-0.5B` (BF16 layer-streaming, Q/K/V biases, RoPE theta=1e6).
Receiver: REAL 30-layer `HuggingFaceTB/SmolLM2-135M`.
Split:   Frozen `bench/splits/relay_contextual_audit_v1.json` (64 train / 64 held-out minimal pairs / 192 bg).

Tests whether contextual hidden states (`L24` primary, `L18` secondary) carry causal multi-word
information (negation polarity, 2-entity role binding, temporal overwrite, opposite anchor) beyond:
  - static last-token `L0` embedding (identical `.` across every minimal pair -> theoretical 0.0)
  - static `content_anchor` word embedding
  - raw unaligned `L24`
  - leak-free SVD Orthogonal Procrustes (`B2`, fit on 192 disjoint background contextual states)
  - real 24-layer Qwen greedy text (`B3-Top1` oracle-prompted, `B3-Blind4` receiver-blind)
Plus exploratory 5-layer Procrustes sweep (`L0, L6, L12, L18, L24`) and dual-role blind-sender probe.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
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

JKO_REPO = _sibling_repo("NEURALESE_JKO_DIR", "jko-neuralese", "https://github.com/song-nguyet/jko-neuralese.git")
JKO_PY = JKO_REPO / "python"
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
    stratified_bootstrap_ci95,
    student_t_ci95,
    symmetric_swap_contrast,
    write_strict_json,
)
from full_30layer_latent_cot_benchmark import (  # noqa: E402
    ExactBPETokenizer,
    SmolLM2Full30LayerEngine,
    ensure_cached,
)
from qwen25_streaming import extract_qwen25_hidden_and_greedy  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402
from train_cross_family_safetensors_bridge import ResidualSiLUBridge, l2_norm, ridge_warmstart  # noqa: E402
from train_qwen_to_smollm2_30layer_relay import CrossFamily30LayerRelay  # noqa: E402
from train_smollm2_30layer_latent_cot import forward_and_backward_30layers  # noqa: E402

FAMILIES = ("neg_polarity", "role_binding", "update_overwrite", "context_anchor")
EXPECTED_SPLIT_SHA = "9cf086557cd68b9eb46d9ae53fe980e686392d24dde53593547091cda8bc6bc0"
EXPECTED_QWEN_SHAS = {
    "config.json": "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "model.safetensors": "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
}
TMP_ROOT = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
QWEN_DIR = TMP_ROOT / "qwen25_05b_safetensors_cache"
CTX_CACHE_DIR = TMP_ROOT / "causal_relay_02_cache"
CTX_CACHE_NPZ = CTX_CACHE_DIR / "qwen_ctx_cache.npz"
CTX_CACHE_META = CTX_CACHE_DIR / "qwen_ctx_meta.json"


def verify_pins() -> Dict[str, Any]:
    sp_path = SPLITS_DIR / "relay_contextual_audit_v2.json"
    split = json.loads(sp_path.read_text(encoding="utf-8"))
    canon_sha = canonical_json_sha256(split)
    if canon_sha != EXPECTED_SPLIT_SHA:
        raise RuntimeError(f"Split SHA mismatch: {canon_sha} != {EXPECTED_SPLIT_SHA}")
    sums = (SPLITS_DIR / "SHA256SUMS").read_text(encoding="utf-8")
    if f"{canon_sha}  {sp_path.name}" not in sums:
        raise RuntimeError("relay_contextual_audit_v1.json missing from SHA256SUMS")
    q_hashes = {}
    for fname, expected in EXPECTED_QWEN_SHAS.items():
        p = QWEN_DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing pinned Qwen2.5-0.5B file: {p}")
        got = file_sha256(p)
        if got != expected:
            raise RuntimeError(f"Qwen SHA mismatch for {fname}: {got} != {expected}")
        q_hashes[fname] = got
    return {
        "split_canonical_sha256": canon_sha,
        "qwen25_05b_sha256": q_hashes,
        "jko_commit": subprocess.check_output(["git", "-C", str(JKO_REPO), "rev-parse", "HEAD"], text=True).strip(),
        "smollm2_model_sha256": file_sha256(Path(ensure_cached("model.safetensors"))),
    }


def extract_or_load_qwen_cache(split: Mapping[str, Any], force: bool = False) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    if not force and CTX_CACHE_NPZ.exists() and CTX_CACHE_META.exists():
        meta = json.loads(CTX_CACHE_META.read_text(encoding="utf-8"))
        if meta.get("split_canonical_sha256") == EXPECTED_SPLIT_SHA:
            data = np.load(CTX_CACHE_NPZ)
            return {k: data[k] for k in data.files}, meta

    CTX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    train_tasks = split["train_tasks"]
    heldout_tasks = split["heldout_tasks"]
    bg_prompts = split["background_prompts"]
    capture_layers = tuple(int(x) for x in split["capture_layers"])

    # 1. Contextual hidden states for ALL 320 sender prompts (train 64 + heldout 64 + bg 192)
    all_sender_prompts = [t["sender_prompt"] for t in train_tasks] + [t["sender_prompt"] for t in heldout_tasks] + list(bg_prompts)
    all_sender_ids = [q_tok.encode(p) for p in all_sender_prompts]
    print(f"[Qwen extract 1/3] Contextual states {capture_layers} on {len(all_sender_ids)} prompts...", flush=True)
    t0 = time.perf_counter()
    res_ctx = extract_qwen25_hidden_and_greedy(QWEN_DIR, all_sender_ids, capture_layers=capture_layers, greedy_steps=0, verbose=True)

    # 2. Fair B3-Top1: Qwen 24-layer greedy 1-token prediction on 64 held-out oracle_text prompts
    oracle_ids = [q_tok.encode(t["oracle_text"]) for t in heldout_tasks]
    print(f"[Qwen extract 2/3] B3-Top1 oracle-prompted greedy (1 tok) on {len(oracle_ids)} held-out...", flush=True)
    res_b3_top1 = extract_qwen25_hidden_and_greedy(QWEN_DIR, oracle_ids, capture_layers=(), greedy_steps=1, verbose=False)
    b3_top1_texts = [q_tok.decode_token(g[0]).strip() for g in res_b3_top1["greedy_next_ids"]]

    # 3. Blind B3-Blind4: Qwen 24-layer greedy 4-token continuation after sender_prompt (blind to receiver query)
    ho_sender_ids = [q_tok.encode(t["sender_prompt"]) for t in heldout_tasks]
    print(f"[Qwen extract 3/3] B3-Blind4 continuation (4 tok) on {len(ho_sender_ids)} held-out...", flush=True)
    res_b3_b4 = extract_qwen25_hidden_and_greedy(QWEN_DIR, ho_sender_ids, capture_layers=(), greedy_steps=4, verbose=False)
    b3_blind4_texts = ["".join(q_tok.decode_token(tid) for tid in g).replace("Ċ", " ").strip() for g in res_b3_b4["greedy_next_ids"]]

    # 4. Static content_anchor L0 embeddings (for comparison against contextual L18/L24!)
    anchor_words = [t["content_anchor"] for t in train_tasks] + [t["content_anchor"] for t in heldout_tasks]
    anchor_ids = [q_tok.encode(" " + w) for w in anchor_words]
    res_anc = extract_qwen25_hidden_and_greedy(QWEN_DIR, anchor_ids, capture_layers=(0,), greedy_steps=0, verbose=False)

    n_tr = len(train_tasks)
    n_ho = len(heldout_tasks)
    arrays: Dict[str, np.ndarray] = {}
    for L in capture_layers:
        mat = res_ctx["hidden_last"][L].astype(np.float32)  # type: ignore[index]
        arrays[f"train_L{L}"] = mat[:n_tr]
        arrays[f"heldout_L{L}"] = mat[n_tr : n_tr + n_ho]
        arrays[f"bg_L{L}"] = mat[n_tr + n_ho :]
    anc_mat = res_anc["hidden_last"][0].astype(np.float32)  # type: ignore[index]
    arrays["train_L0_anchor"] = anc_mat[:n_tr]
    arrays["heldout_L0_anchor"] = anc_mat[n_tr:]

    tmp_npz = CTX_CACHE_NPZ.with_suffix(".npz.tmp")
    np.savez(tmp_npz, **arrays)
    # np.savez appends .npz if missing; handle cleanly
    actual_tmp = tmp_npz if tmp_npz.exists() else Path(str(tmp_npz) + ".npz")
    actual_tmp.replace(CTX_CACHE_NPZ)

    meta = {
        "schema": "causal-relay-02-qwen-cache/1.0",
        "split_canonical_sha256": EXPECTED_SPLIT_SHA,
        "extract_wall_seconds": round(time.perf_counter() - t0, 2),
        "capture_layers": list(capture_layers),
        "b3_top1_texts": b3_top1_texts,
        "b3_blind4_texts": b3_blind4_texts,
        "b3_top1_exact_match_pct": round(
            sum(1 for pred, t in zip(b3_top1_texts, heldout_tasks) if pred.lower() == t["target"].lower()) * 100.0 / n_ho, 4
        ),
        "qwen_config": res_ctx["config"],
    }
    write_strict_json(CTX_CACHE_META, meta)
    print(f"  Qwen cache saved ({meta['extract_wall_seconds']}s), B3-Top1 Qwen exact={meta['b3_top1_exact_match_pct']:.2f}%", flush=True)
    return arrays, meta


def orth_procrustes(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(X.astype(np.float64).T @ Y.astype(np.float64), full_matrices=False)
    return (u @ vt).astype(np.float32)


def eval_logits_stats(logits_list: Sequence[np.ndarray], target_ids: Sequence[int]) -> dict:
    h1 = h5 = 0
    probs, lps = [], []
    for lg, tid in zip(logits_list, target_ids):
        lp = log_softmax_f64(lg)
        top5 = np.argsort(lp)[-5:][::-1]
        h1 += int(int(top5[0]) == tid)
        h5 += int(tid in top5)
        probs.append(math.exp(float(lp[tid])) * 100.0)
        lps.append(float(lp[tid]))
    n = len(target_ids)
    return {
        "top1_pct": round(h1 * 100.0 / n, 4),
        "top5_pct": round(h5 * 100.0 / n, 4),
        "mean_target_prob_pct": round(float(np.mean(probs)), 4),
        "mean_target_logp": round(float(np.mean(lps)), 6),
    }


def stratified_bootstrap_ci95_fams(
    item_effects: Sequence[float],
    item_families: Sequence[str],
    effect_index: int,
    n_resamples: int = 10_000,
    seed_root: int = 20261224,
) -> Dict[str, Any]:
    eff = np.asarray(item_effects, dtype=np.float64)
    groups = {
        fam: eff[[i for i, f in enumerate(item_families) if f == fam]]
        for fam in FAMILIES
        if any(f == fam for f in item_families)
    }
    n_total = float(sum(len(v) for v in groups.values()))
    if n_total != float(len(eff)):
        raise ValueError(f"Family mismatch: matched {n_total} of {len(eff)} items")
    rng = np.random.default_rng([int(seed_root), int(effect_index)])
    totals = np.zeros(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, 2000):
        end = min(n_resamples, start + 2000)
        b = end - start
        acc = np.zeros(b, dtype=np.float64)
        for vals in groups.values():
            k = vals.shape[0]
            picks = rng.integers(0, k, size=(b, k))
            acc += vals[picks].sum(axis=1)
        totals[start:end] = acc / n_total
    lo, hi = np.percentile(totals, [2.5, 97.5])
    return {
        "mean": float(np.mean(eff)),
        "low": float(lo),
        "high": float(hi),
        "resamples": int(n_resamples),
        "seed": [int(seed_root), int(effect_index)],
    }


def make_sspj_basis(X_unit: np.ndarray, rank: int = 128) -> np.ndarray:
    # Center & take top-r SVD directions on leak-free background vectors (r <= min(n, d)).
    # If rows have zero variance (e.g. L0 static '.' across all prompts), use uncentered SVD
    # so the shared direction is preserved cleanly instead of projecting onto a null subspace.
    r = min(rank, X_unit.shape[0] - 1, X_unit.shape[1])
    mu = X_unit.mean(axis=0, keepdims=True)
    centered = X_unit - mu
    src = centered if float(np.max(np.abs(centered))) > 1e-5 else X_unit
    _, _, vt = np.linalg.svd(src, full_matrices=False)
    return vt[:r].T.astype(np.float32)


def proj_unit(vec: np.ndarray, V: np.ndarray) -> np.ndarray:
    u = vec.astype(np.float32)
    u = u / (np.linalg.norm(u) + 1e-8)
    p = V @ (V.T @ u)
    pn = float(np.linalg.norm(p))
    return (p / pn).astype(np.float32) if pn > 1e-6 else u


def train_and_eval_layer_seed(
    engine: SmolLM2Full30LayerEngine,
    tok: ExactBPETokenizer,
    split: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    layer: int,
    seed: int,
    native_smol_norm: float,
    train_items: Sequence[dict],
    heldout_items: Sequence[dict],
    partner_map: Mapping[str, str],
    run_ko_and_dual: bool,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    X_tr_raw = arrays[f"train_L{layer}"].astype(np.float64)
    X_ho_raw = arrays[f"heldout_L{layer}"].astype(np.float64)
    X_bg_raw = arrays[f"bg_L{layer}"].astype(np.float64)

    X_bg_u = l2_norm(X_bg_raw)
    V_bg = make_sspj_basis(X_bg_u, rank=128)
    X_bg_san = np.stack([proj_unit(x, V_bg) for x in X_bg_u], axis=0).astype(np.float32)
    X_tr_san = np.stack([proj_unit(x, V_bg) for x in X_tr_raw], axis=0).astype(np.float32)
    X_ho_san = np.stack([proj_unit(x, V_bg) for x in X_ho_raw], axis=0).astype(np.float32)

    # Target anchor embeddings in SmolLM2 space for warm-start ridge on train/target-independent bg
    # Since background sentences have distinct subjects, extract receiver target emb of `train_items` ONLY for relay supervision;
    # warm-start uses SVD Orthogonal Procrustes from bg Qwen -> SmolLM2 last-token sentence embeddings!
    bg_smol_embs = []
    for bp in split["background_prompts"]:
        bids = tok.encode(bp)
        bg_smol_embs.append(engine.embed_tokens[bids[-1]].astype(np.float64))
    S_bg_u = l2_norm(np.stack(bg_smol_embs, axis=0))
    W_proc = ridge_warmstart(X_bg_san.astype(np.float64), S_bg_u, reg=12.0)

    br_seed = derive_stream_seed(seed, 101 + layer)
    rng_bg = derive_stream_rng(seed, 202 + layer)
    rng_tr = derive_stream_rng(seed, 303 + layer)

    bridge = ResidualSiLUBridge(W_proc, hidden_dim=256, seed=br_seed)
    n_bg = X_bg_san.shape[0]
    S_bg_u32 = S_bg_u.astype(np.float32)
    tau = np.float32(0.08)
    for ep_b in range(6):
        perm = rng_bg.permutation(n_bg)
        lr_b = 0.003 * (0.90 ** ep_b)
        for s_i in range(0, n_bg, 64):
            idx_b = perm[s_i : s_i + 64]
            xb, yb = X_bg_san[idx_b], S_bg_u32[idx_b]
            pred_b, b_cache = bridge.forward(xb)
            lg = (pred_b @ yb.T) / tau
            lg -= np.max(lg, axis=1, keepdims=True)
            ex = np.exp(lg)
            pr = ex / np.sum(ex, axis=1, keepdims=True)
            bs = len(idx_b)
            pr[np.arange(bs), np.arange(bs)] -= np.float32(1.0)
            dy = (pr @ yb) / (tau * np.float32(bs)) - (np.float32(0.4 / bs) * yb)
            bridge.backward_and_step(dy, b_cache, lr=lr_b)

    relay = CrossFamily30LayerRelay(bridge, base_norm=native_smol_norm)
    epoch_nll: List[float] = []
    for ep in range(8):
        order = rng_tr.permutation(len(train_items))
        lr_ep = 0.025 * (0.86 ** ep)
        ep_losses = []
        for b_start in range(0, len(train_items), 8):
            b_ids = order[b_start : b_start + 8]
            grads_acc = {k: np.zeros_like(getattr(relay, k)) for k in relay.names}
            for idx in b_ids:
                it = train_items[int(idx)]
                c0, r_cache = relay.forward(X_tr_san[int(idx)])
                seq = np.concatenate([it["pfx_emb"], c0[None, :], it["sfx_emb"]], axis=0)
                nll_val, _, d_seq = forward_and_backward_30layers(engine, seq, it["target_id"])
                ep_losses.append(float(nll_val))
                g_item = relay.grad_single(d_seq[it["s_pos"]], r_cache)
                for k in relay.names:
                    grads_acc[k] += g_item[k] / float(len(b_ids))
            relay.step_adamw(grads_acc, lr=lr_ep)
        epoch_nll.append(round(float(np.mean(ep_losses)), 6))
        if ep in (0, 3, 7):
            print(f"    [seed {seed} L{layer:02d}] ep {ep + 1}/8 NLL={epoch_nll[-1]:.3f} ({time.perf_counter() - t0:.1f}s)", flush=True)

    def make_seq(it: dict, c: np.ndarray) -> np.ndarray:
        return np.concatenate([it["pfx_emb"], c[None, :], it["sfx_emb"]], axis=0)

    slots = {it["id"]: relay.forward(X_ho_san[i])[0] for i, it in enumerate(heldout_items)}
    id_to_item = {it["id"]: it for it in heldout_items}

    lp_gold: Dict[str, np.ndarray] = {}
    lp_donor: Dict[str, np.ndarray] = {}
    lp_zero: Dict[str, np.ndarray] = {}
    lp_gold_mslot: Dict[str, np.ndarray] = {}
    lp_donor_mslot: Dict[str, np.ndarray] = {}
    lp_gold_mctrl: Dict[str, np.ndarray] = {}
    lp_donor_mctrl: Dict[str, np.ndarray] = {}
    zero_vec = np.zeros((engine.hidden_size,), dtype=np.float32)

    dual_hits_giver = 0
    dual_hits_both = 0
    dual_total = 0
    dual_margin_sum = 0.0

    for it in heldout_items:
        iid = it["id"]
        pid = partner_map[iid]
        lg_g = forward_hooked(engine, make_seq(it, slots[iid]))[0]
        lg_d = forward_hooked(engine, make_seq(it, slots[pid]))[0]
        lp_gold[iid] = log_softmax_f64(lg_g)
        lp_donor[iid] = log_softmax_f64(lg_d)
        if run_ko_and_dual:
            lp_zero[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, zero_vec))[0])
            s_pos = it["s_pos"]
            seq_len = it["pfx_emb"].shape[0] + 1 + it["sfx_emb"].shape[0]
            m_slot = {l: [(seq_len - 1, s_pos)] for l in range(30)}
            m_ctrl = {l: [(seq_len - 1, max(0, s_pos // 2))] for l in range(30)}
            lp_gold_mslot[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, slots[iid]), attn_knockout=m_slot)[0])
            lp_donor_mslot[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, slots[pid]), attn_knockout=m_slot)[0])
            lp_gold_mctrl[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, slots[iid]), attn_knockout=m_ctrl)[0])
            lp_donor_mctrl[iid] = log_softmax_f64(forward_hooked(engine, make_seq(it, slots[pid]), attn_knockout=m_ctrl)[0])

            # Dual-role blind-sender probe on role_binding (same single slot -> giver OR receiver query!)
            if it["family"] == "role_binding":
                g_seq = np.concatenate([it["dual_giver_pfx"], slots[iid][None, :], it["dual_giver_sfx"]], axis=0)
                g_tid = it["dual_giver_id"]
                g_alt = it["target_id"]
                lp_gv = log_softmax_f64(forward_hooked(engine, g_seq)[0])
                hit_gv = int(lp_gv[g_tid] > lp_gv[g_alt])
                hit_rc = int(lp_gold[iid][it["target_id"]] > lp_gold[iid][it["alt_target_id"]])
                dual_hits_giver += hit_gv
                dual_hits_both += int(hit_gv and hit_rc)
                dual_total += 1
                dual_margin_sum += float(lp_gv[g_tid] - lp_gv[g_alt])

    d_sym_list: List[float] = []
    d_drop_slot_list: List[float] = []
    d_drop_ctrl_list: List[float] = []
    d_spec_diff_list: List[float] = []
    gold_logp_list: List[float] = []
    switch_cnt = 0
    pair_correct_cnt = 0

    for it in heldout_items:
        iid = it["id"]
        pid = partner_map[iid]
        yi = it["target_id"]
        yp = id_to_item[pid]["target_id"]
        ds = symmetric_swap_contrast(lp_gold[iid][yi], lp_donor[iid][yi], lp_gold[pid][yp], lp_donor[pid][yp])
        d_sym_list.append(ds)
        gold_logp_list.append(float(lp_gold[iid][yi]))
        switch_cnt += int(int(np.argmax(lp_gold[iid])) != int(np.argmax(lp_donor[iid])))
        pair_correct_cnt += int(lp_gold[iid][yi] > lp_gold[iid][yp])
        if run_ko_and_dual:
            ds_ms = symmetric_swap_contrast(lp_gold_mslot[iid][yi], lp_donor_mslot[iid][yi], lp_gold_mslot[pid][yp], lp_donor_mslot[pid][yp])
            ds_mc = symmetric_swap_contrast(lp_gold_mctrl[iid][yi], lp_donor_mctrl[iid][yi], lp_gold_mctrl[pid][yp], lp_donor_mctrl[pid][yp])
            d_drop_slot_list.append(ds - ds_ms)
            d_drop_ctrl_list.append(ds - ds_mc)
            d_spec_diff_list.append((ds - ds_ms) - (ds - ds_mc))

    gold_stats = eval_logits_stats([lp_gold[it["id"]] for it in heldout_items], [it["target_id"] for it in heldout_items])
    donor_stats = eval_logits_stats([lp_donor[it["id"]] for it in heldout_items], [it["target_id"] for it in heldout_items])

    out: Dict[str, Any] = {
        "layer": int(layer),
        "epoch_nll": epoch_nll,
        "gold_stats": gold_stats,
        "donor_stats": donor_stats,
        "answer_switch_rate_pct": round(switch_cnt * 100.0 / len(heldout_items), 4),
        "binary_pair_acc_pct": round(pair_correct_cnt * 100.0 / len(heldout_items), 4),
        "delta_sym": d_sym_list,
        "gold_target_logp": gold_logp_list,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    if run_ko_and_dual:
        out["zero_stats"] = eval_logits_stats([lp_zero[it["id"]] for it in heldout_items], [it["target_id"] for it in heldout_items])
        out["drop_slot"] = d_drop_slot_list
        out["drop_ctrl"] = d_drop_ctrl_list
        out["spec_diff"] = d_spec_diff_list
        out["dual_role"] = {
            "count": dual_total,
            "giver_gt_receiver_pct": round(dual_hits_giver * 100.0 / max(1, dual_total), 4),
            "both_roles_simultaneous_pct": round(dual_hits_both * 100.0 / max(1, dual_total), 4),
            "mean_giver_margin_nats": round(dual_margin_sum / max(1, dual_total), 6),
        }
    return out


def render_chart_02(rep: dict, out_png: Path) -> str:
    W, H = 1480, 860
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 12)
    d.text((28, 14), "CAUSAL-RELAY-02 — CONTEXTUAL SENDER (24L QWEN2.5-0.5B -> 30L SMOLLM2-135M)", fill=(238, 244, 255), font=fb(20))
    d.text((28, 42), "Split: relay-contextual-audit-v2 (64 held-out / 32 minimal pairs, 5 seeds 5101..5105, identical last token '.') | Internal self-reported; external repro: 0", fill=(143, 165, 212), font=fm)

    # Panel 1: Confirmatory effects (H1-H4)
    d.rounded_rectangle([24, 70, 740, 440], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 84), "1. Confirmatory Hypotheses (nats): Seed-t 95% CI & Boot CI", fill=(52, 211, 153), font=fb(14))
    aggs = rep["aggregates"]
    rows = [
        ("H1 delta_sym(L24) (thr 0.20)", "H1_ctx_delta_sym", 0.20, rep["hypotheses"]["H1"]["supported"]),
        ("H2 L24 - L0 (thr 0.20)", "H2_ctx_vs_static_L0", 0.20, rep["hypotheses"]["H2"]["supported"]),
        ("H3 drop_slot (thr 0.10)", "H3_drop_slot", 0.10, rep["hypotheses"]["H3"]["supported"]),
        ("H3 drop_slot - ctrl (>0)", "H3_spec_diff", 0.0, rep["hypotheses"]["H3"]["co_primary_specificity_ok"]),
        ("H4 L24 - B3_top1 (thr 0.00)", "H4_vs_B3_top1_margin", 0.0, rep["hypotheses"]["H4"]["supported"]),
        ("Exp delta_sym(L18)", "EXP_L18_delta_sym", None, None),
    ]
    vals = [0.0, 0.25]
    for _, k, thr, _ in rows:
        sc, bc = aggs[k]["seed_t_ci95"], aggs[k]["item_bootstrap_ci95"]
        vals.extend([sc["low"], sc["high"], bc["low"], bc["high"]])
        if thr is not None:
            vals.append(thr)
    vmin, vmax = min(-0.5, min(vals) * 1.15), max(0.5, max(vals) * 1.15)
    x0, x1 = 248, 706
    mx_fn = lambda v: x0 + int((v - vmin) / max(1e-9, vmax - vmin) * (x1 - x0))  # noqa: E731
    d.line([mx_fn(0.0), 118, mx_fn(0.0), 406], fill=(100, 116, 139), width=2)
    for i, (lbl, k, thr, ok) in enumerate(rows):
        y = 140 + i * 44
        sc, bc = aggs[k]["seed_t_ci95"], aggs[k]["item_bootstrap_ci95"]
        col = (148, 163, 184) if ok is None else ((52, 211, 153) if ok else (248, 113, 113))
        d.text((38, y - 7), lbl, fill=(224, 235, 255), font=fm)
        if thr is not None:
            tx = mx_fn(thr)
            d.line([tx, y - 14, tx, y + 14], fill=(251, 191, 36), width=2)
        d.line([mx_fn(sc["low"]), y, mx_fn(sc["high"]), y], fill=col, width=4)
        d.line([mx_fn(bc["low"]), y - 7, mx_fn(bc["low"]), y + 7], fill=(56, 189, 248), width=2)
        d.line([mx_fn(bc["high"]), y - 7, mx_fn(bc["high"]), y + 7], fill=(56, 189, 248), width=2)
        d.ellipse([mx_fn(sc["mean"]) - 5, y - 5, mx_fn(sc["mean"]) + 5, y + 5], fill=col)
        txt = f"{sc['mean']:+.3f} [{sc['low']:+.3f},{sc['high']:+.3f}]"
        tx_lbl = mx_fn(sc["high"]) + 8 if mx_fn(sc["high"]) < 520 else max(x0 + 6, mx_fn(bc["low"]) - 180)
        d.text((tx_lbl, y + 10), txt, fill=(180, 200, 230), font=fm)
    d.text((40, 414), "green=pass  red=fail  grey=exploratory  yellow=threshold  blue ticks=boot CI", fill=(143, 165, 212), font=fm)

    # Panel 2: Pair Accuracy & Baselines (%)
    d.rounded_rectangle([762, 70, 1456, 440], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((780, 84), "2. Held-Out Top-1 / Top-5 & Baselines (64 items, %)", fill=(56, 189, 248), font=fb(14))
    bs = rep["baselines"]
    ls = rep["layer_summary_5seed"]
    bars = [
        ("B0 0-hop oracle text", bs["B0_direct_0hop_oracle"]["top1_pct"], bs["B0_direct_0hop_oracle"]["top5_pct"], (148, 163, 184)),
        ("B3-Top1 Qwen oracle 1-tok", bs["B3_qwen_oracle_top1"]["top1_pct"], bs["B3_qwen_oracle_top1"]["top5_pct"], (56, 189, 248)),
        ("B3-Blind4 Qwen 4-tok blind", bs["B3_qwen_blind_4tok"]["top1_pct"], bs["B3_qwen_blind_4tok"]["top5_pct"], (14, 165, 233)),
        ("B3-Content anchor word", bs["B3_content_word"]["top1_pct"], bs["B3_content_word"]["top5_pct"], (100, 116, 139)),
        ("Relay L24 contextual (5s)", ls["L24"]["top1_pct"]["mean"], ls["L24"]["top5_pct"]["mean"], (52, 211, 153)),
        ("Relay L18 contextual (5s)", ls["L18"]["top1_pct"]["mean"], ls["L18"]["top5_pct"]["mean"], (167, 139, 250)),
        ("Relay L0 static '.' (5s)", ls["L0"]["top1_pct"]["mean"], ls["L0"]["top5_pct"]["mean"], (248, 113, 113)),
        ("B2 Procrustes bg L24", bs["B2_proc_bg_L24"]["top1_pct"], bs["B2_proc_bg_L24"]["top5_pct"], (251, 191, 36)),
    ]
    for i, (lbl, t1, t5, col) in enumerate(bars):
        y = 116 + i * 38
        d.text((780, y), f"{lbl:<27} T1={t1:5.1f}% T5={t5:5.1f}%", fill=(224, 235, 255), font=fm)
        d.rounded_rectangle([1145, y + 2, 1145 + max(2, int(t1 * 2.8)), y + 11], radius=2, fill=col)
        d.rounded_rectangle([1145, y + 13, 1145 + max(2, int(t5 * 2.8)), y + 20], radius=2, fill=(56, 189, 248))

    # Panel 3: Per-family L24 vs L0 delta_sym
    d.rounded_rectangle([24, 460, 740, 836], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 474), "3. Per-Family Contextual Gain: delta_sym L24 vs L18 vs L0 (nats)", fill=(167, 139, 250), font=fb(14))
    fams = list(FAMILIES)
    f_l24 = aggs["H1_ctx_delta_sym"]["per_family_means"]
    f_l18 = aggs["EXP_L18_delta_sym"]["per_family_means"]
    f_l0 = aggs["EXP_L0_delta_sym"]["per_family_means"]
    fmax = max(0.5, max(max(f_l24.values()), max(f_l18.values()), max(f_l0.values()), 0.5) * 1.15)
    for i, fm_name in enumerate(fams):
        y = 530 + i * 72
        d.text((42, y - 6), fm_name, fill=(224, 235, 255), font=fm)
        for j, (tag, val, col) in enumerate((("L24", f_l24[fm_name], (52, 211, 153)), ("L18", f_l18[fm_name], (167, 139, 250)), ("L0", f_l0[fm_name], (248, 113, 113)))):
            by = y + 12 + j * 16
            bw = max(2, int(max(0.0, val) / fmax * 460))
            d.rounded_rectangle([195, by, 195 + bw, by + 11], radius=2, fill=col)
            d.text((662, by - 2), f"{tag} {val:+.2f}", fill=col, font=fm)

    # Panel 4: Exploratory 5-layer Procrustes sweep (L0..L24) & Dual-role note
    d.rounded_rectangle([762, 460, 1456, 836], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((780, 474), "4. Exploratory 5-Layer Qwen Procrustes Sweep (bg 192 -> 64 held-out)", fill=(251, 191, 36), font=fb(14))
    sw = rep["exploratory_layer_sweep_procrustes"]
    for i, row in enumerate(sw):
        y = 520 + i * 48
        d.text((784, y), f"L{row['layer']:02d}  T1={row['top1_pct']:5.1f}%  T5={row['top5_pct']:5.1f}%  logP={row['mean_target_logp']:+.2f}", fill=(224, 235, 255), font=fm)
        d.rounded_rectangle([1115, y + 2, 1115 + max(2, int(row["top5_pct"] * 3.1)), y + 15], radius=3, fill=(251, 191, 36))
    dr = rep["exploratory_dual_role_5seed"]
    d.text((784, 770), f"Dual-role (role_binding, 16 items, SAME single vector):", fill=(56, 189, 248), font=fm)
    d.text((784, 792), f"  L24 both roles={dr['both_roles_simultaneous_pct']['mean']:.1f}% | B3-Top1 1-tok cannot carry both entities", fill=(224, 235, 255), font=fm)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG", optimize=True)
    return file_sha256(out_png)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CAUSAL-RELAY-02 contextual-sender audit")
    p.add_argument("--extract-only", action="store_true", help="Only extract & cache Qwen2.5-0.5B hidden states")
    p.add_argument("--seed-dir", type=Path, default=None, help="Directory for atomic per-seed checkpoints")
    p.add_argument("--only-seed", type=int, default=None, help="Run and save one seed only (requires --seed-dir)")
    p.add_argument("--aggregate-only", action="store_true", help="Load all 5 checkpoints and aggregate Stage 6")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.only_seed is not None and args.seed_dir is None:
        raise ValueError("--only-seed requires --seed-dir")
    if args.aggregate_only and args.seed_dir is None:
        raise ValueError("--aggregate-only requires --seed-dir")

    t0 = time.perf_counter()
    print("[Stage 1/6] Verifying split & Qwen2.5-0.5B SHA-256 pins...", flush=True)
    pins = verify_pins()
    split = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    arrays, qmeta = extract_or_load_qwen_cache(split)
    if args.extract_only:
        print(json.dumps({"extract_only": True, "meta": qmeta}, indent=2))
        return 0

    tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    engine = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    native_smol_norm = float(np.median(np.linalg.norm(engine.embed_tokens[:16384].astype(np.float64), axis=1)))

    def compile_items(raw_list: Sequence[Mapping[str, Any]]) -> List[dict]:
        out = []
        for t in raw_list:
            pfx_ids = tok.encode(t["receiver_prefix"])
            sfx_ids = tok.encode(t["receiver_bridge"]) if t["receiver_bridge"] else []
            tgt_id = tok.encode(" " + t["target"])[0]
            alt_id = tok.encode(" " + t["alt_target"])[0]
            o_ids = tok.encode(t["oracle_text"])
            item = {
                "id": t["id"], "family": t["family"],
                "receiver_prefix": t["receiver_prefix"],
                "receiver_bridge": t["receiver_bridge"],
                "content_anchor": t["content_anchor"],
                "target": t["target"], "target_id": int(tgt_id), "alt_target_id": int(alt_id),
                "s_pos": len(pfx_ids),
                "pfx_emb": engine.embed_tokens[pfx_ids].astype(np.float32),
                "sfx_emb": engine.embed_tokens[sfx_ids].astype(np.float32) if sfx_ids else np.zeros((0, engine.hidden_size), dtype=np.float32),
                "oracle_emb": engine.embed_tokens[o_ids].astype(np.float32),
            }
            if t["family"] == "role_binding":
                g_ids = tok.encode(t["dual_giver_prefix"])
                gs_ids = tok.encode(t["dual_giver_bridge"])
                item["dual_giver_pfx"] = engine.embed_tokens[g_ids].astype(np.float32)
                item["dual_giver_sfx"] = engine.embed_tokens[gs_ids].astype(np.float32)
                item["dual_giver_id"] = int(tok.encode(" " + t["dual_giver_target"])[0])
            out.append(item)
        return out

    train_items = compile_items(split["train_tasks"])
    heldout_items = compile_items(split["heldout_tasks"])
    partner_map: Dict[str, str] = {}
    for a, b in split["heldout_pairs"]:
        partner_map[a] = b
        partner_map[b] = a
    target_ids_ho = [it["target_id"] for it in heldout_items]

    # Baselines + 5-layer Procrustes sweep (computed on --aggregate-only or full sequential run)
    baselines: Dict[str, Any] = {}
    b3_top1_logp: List[float] = []
    sweep_rows: List[dict] = []
    if args.only_seed is None:
        print("[Stage 2/6] Evaluating baselines B0, B1, B2 (5-layer sweep), B3-Content, B3-Top1, B3-Blind4...", flush=True)
        b0_lg = [forward_hooked(engine, it["oracle_emb"])[0] for it in heldout_items]
        baselines["B0_direct_0hop_oracle"] = eval_logits_stats(b0_lg, target_ids_ho)

        # B3-Content: static anchor word placed at the slot position (mirrors C24 B3)
        b3c_lg = [
            forward_hooked(engine, engine.embed_tokens[tok.encode(f"{it['receiver_prefix']} {it['content_anchor']}{it['receiver_bridge']}")].astype(np.float32))[0]
            for it in heldout_items
        ]
        baselines["B3_content_word"] = {**eval_logits_stats(b3c_lg, target_ids_ho), "note": "static anchor word text placed at slot"}

        # B3-Top1: fair strong 24L Qwen greedy 1-token oracle-prompted answer placed at slot
        b3t_lg = []
        for it, txt in zip(heldout_items, qmeta["b3_top1_texts"]):
            mid = f" {txt}" if txt else ""
            ids = tok.encode(f"{it['receiver_prefix']}{mid}{it['receiver_bridge']}")
            lg = forward_hooked(engine, engine.embed_tokens[ids].astype(np.float32))[0]
            b3t_lg.append(lg)
            b3_top1_logp.append(float(log_softmax_f64(lg)[it["target_id"]]))
        baselines["B3_qwen_oracle_top1"] = {
            **eval_logits_stats(b3t_lg, target_ids_ho),
            "qwen_exact_match_pct": qmeta["b3_top1_exact_match_pct"],
            "note": "24L Qwen greedy 1-token prediction on oracle_text, placed at slot for SmolLM2",
        }

        # B3-Blind4: 24L Qwen greedy 4-token continuation after sender_prompt (blind to receiver query), placed at slot
        b3b_lg = []
        for it, txt in zip(heldout_items, qmeta["b3_blind4_texts"]):
            mid = f" {txt}" if txt else ""
            ids = tok.encode(f"{it['receiver_prefix']}{mid}{it['receiver_bridge']}")
            b3b_lg.append(forward_hooked(engine, engine.embed_tokens[ids].astype(np.float32))[0])
        baselines["B3_qwen_blind_4tok"] = {
            **eval_logits_stats(b3b_lg, target_ids_ho),
            "note": "24L Qwen greedy 4-token continuation after sender_prompt (blind to query), placed at slot",
        }

        # B1 raw L24
        b1_lg = []
        for i, it in enumerate(heldout_items):
            r = arrays["heldout_L24"][i, :576].astype(np.float32)
            r = (r / (np.linalg.norm(r) + 1e-8)) * np.float32(native_smol_norm)
            b1_lg.append(forward_hooked(engine, np.concatenate([it["pfx_emb"], r[None, :], it["sfx_emb"]], axis=0))[0])
        baselines["B1_raw_L24"] = eval_logits_stats(b1_lg, target_ids_ho)

        # 5-layer leak-free SVD Orthogonal Procrustes sweep (L0, L6, L12, L18, L24)
        bg_smol_u = l2_norm(np.stack([engine.embed_tokens[tok.encode(bp)[-1]].astype(np.float64) for bp in split["background_prompts"]], axis=0))
        for L in split["capture_layers"]:
            X_bg_u = l2_norm(arrays[f"bg_L{L}"].astype(np.float64))
            W_p = orth_procrustes(X_bg_u, bg_smol_u)
            lgs = []
            for i, it in enumerate(heldout_items):
                xv = arrays[f"heldout_L{L}"][i].astype(np.float32)
                xv = xv / (np.linalg.norm(xv) + 1e-8)
                sv = xv @ W_p
                sv = (sv / (np.linalg.norm(sv) + 1e-8)) * np.float32(native_smol_norm)
                lgs.append(forward_hooked(engine, np.concatenate([it["pfx_emb"], sv[None, :], it["sfx_emb"]], axis=0))[0])
            st = eval_logits_stats(lgs, target_ids_ho)
            sweep_rows.append({"layer": int(L), **st})
            if L in (0, 18, 24):
                baselines[f"B2_proc_bg_L{L}"] = st
        print(
            f"  B0={baselines['B0_direct_0hop_oracle']['top1_pct']:.1f}% "
            f"B3-Top1={baselines['B3_qwen_oracle_top1']['top1_pct']:.1f}% "
            f"B3-Blind4={baselines['B3_qwen_blind_4tok']['top1_pct']:.1f}% "
            f"B2-L24={baselines['B2_proc_bg_L24']['top1_pct']:.1f}%",
            flush=True,
        )

    seeds = list(split["seeds"])
    if args.seed_dir is not None:
        args.seed_dir.mkdir(parents=True, exist_ok=True)
    per_seed_records: List[dict] = []

    for sd_idx, sd in enumerate(seeds):
        if args.only_seed is not None and sd != args.only_seed:
            continue
        ckpt_path = args.seed_dir / f"seed_{sd}.json" if args.seed_dir is not None else None
        if ckpt_path is not None and ckpt_path.exists():
            rec = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if rec.get("split_canonical_sha256") != EXPECTED_SPLIT_SHA or rec.get("seed") != sd:
                raise RuntimeError(f"Checkpoint mismatch: {ckpt_path}")
            per_seed_records.append(rec)
            print(f"[Stage 3-5/6] Seed {sd} ({sd_idx + 1}/5) loaded from {ckpt_path.name}", flush=True)
            if args.only_seed is not None:
                return 0
            continue
        if args.aggregate_only:
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

        ts = time.perf_counter()
        print(f"[Stage 3-5/6] Seed {sd} ({sd_idx + 1}/5) training L24, L18, L0...", flush=True)

        def run_or_load_layer(L: int, run_ko_and_dual: bool) -> Dict[str, Any]:
            l_ckpt = args.seed_dir / f"seed_{sd}_L{L}.json" if args.seed_dir is not None else None
            if l_ckpt is not None and l_ckpt.exists():
                print(f"    [seed {sd} L{L:02d}] loaded from {l_ckpt.name}", flush=True)
                return json.loads(l_ckpt.read_text(encoding="utf-8"))
            res_l = train_and_eval_layer_seed(engine, tok, split, arrays, L, sd, native_smol_norm, train_items, heldout_items, partner_map, run_ko_and_dual=run_ko_and_dual)
            if l_ckpt is not None:
                tmp_l = l_ckpt.with_suffix(".json.tmp")
                write_strict_json(tmp_l, res_l)
                tmp_l.replace(l_ckpt)
            return res_l

        res_24 = run_or_load_layer(24, run_ko_and_dual=True)
        res_18 = run_or_load_layer(18, run_ko_and_dual=False)
        res_0 = run_or_load_layer(0, run_ko_and_dual=False)
        rec = {
            "schema": "causal-relay-02-seed-ckpt/1.0",
            "split_canonical_sha256": EXPECTED_SPLIT_SHA,
            "seed": sd,
            "L24": res_24,
            "L18": res_18,
            "L0": res_0,
            "seed_wall_seconds": round(time.perf_counter() - ts, 2),
        }
        if ckpt_path is not None:
            tmp_p = ckpt_path.with_suffix(".json.tmp")
            write_strict_json(tmp_p, rec)
            tmp_p.replace(ckpt_path)
        per_seed_records.append(rec)
        print(
            f"  seed {sd} done ({rec['seed_wall_seconds']}s): "
            f"L24 H1={np.mean(res_24['delta_sym']):+.3f} (T1={res_24['gold_stats']['top1_pct']:.1f}%) | "
            f"L18={np.mean(res_18['delta_sym']):+.3f} | L0={np.mean(res_0['delta_sym']):+.3f} | "
            f"dual={res_24['dual_role']['both_roles_simultaneous_pct']:.1f}%",
            flush=True,
        )
        if args.only_seed is not None:
            return 0

    # Stage 6: Aggregate across all 5 seeds
    print("[Stage 6/6] Aggregating CAUSAL-RELAY-02 statistics & rendering figure...", flush=True)
    item_fams = [it["family"] for it in heldout_items]
    eff_mats: Dict[str, List[List[float]]] = {
        "H1_ctx_delta_sym": [r["L24"]["delta_sym"] for r in per_seed_records],
        "H2_ctx_vs_static_L0": [
            [a - b for a, b in zip(r["L24"]["delta_sym"], r["L0"]["delta_sym"])] for r in per_seed_records
        ],
        "H3_drop_slot": [r["L24"]["drop_slot"] for r in per_seed_records],
        "H3_drop_ctrl": [r["L24"]["drop_ctrl"] for r in per_seed_records],
        "H3_spec_diff": [r["L24"]["spec_diff"] for r in per_seed_records],
        "H4_vs_B3_top1_margin": [
            [lg - b3 for lg, b3 in zip(r["L24"]["gold_target_logp"], b3_top1_logp)] for r in per_seed_records
        ],
        "EXP_L18_delta_sym": [r["L18"]["delta_sym"] for r in per_seed_records],
        "EXP_L0_delta_sym": [r["L0"]["delta_sym"] for r in per_seed_records],
    }

    aggregates: Dict[str, Any] = {}
    holm_keys = ["H1_ctx_delta_sym", "H2_ctx_vs_static_L0", "H3_drop_slot", "H4_vs_B3_top1_margin"]
    raw_ps: Dict[str, float] = {}
    for e_idx, (k, mat) in enumerate(eff_mats.items()):
        s_means = [float(np.mean(row)) for row in mat]
        item_avg = np.mean(np.asarray(mat, dtype=np.float64), axis=0).tolist()
        sci = student_t_ci95(s_means)
        bci = stratified_bootstrap_ci95_fams(item_avg, item_fams, effect_index=e_idx, n_resamples=10_000)
        fam_means = {f: round(float(np.mean([v for v, fm in zip(item_avg, item_fams) if fm == f])), 6) for f in FAMILIES}
        entry: Dict[str, Any] = {
            "seed_means": s_means,
            "seed_t_ci95": sci,
            "item_bootstrap_ci95": bci,
            "per_family_means": fam_means,
            "positive_seeds": int(sum(1 for x in s_means if x > 0.0)),
        }
        if k in holm_keys:
            sf = sign_flip_pvalue(item_avg, hypothesis_index=holm_keys.index(k), n_draws=20_000)
            entry["sign_flip"] = sf
            raw_ps[k] = sf["p_value"]
        aggregates[k] = entry

    hps = holm_adjust([raw_ps[k] for k in holm_keys])
    for k, hp in zip(holm_keys, hps):
        aggregates[k]["holm_p_value"] = float(hp)

    thr = split["confirmatory_thresholds_nats"]
    h1_dec = evaluate_decision_rule(aggregates["H1_ctx_delta_sym"]["seed_means"], aggregates["H1_ctx_delta_sym"]["seed_t_ci95"], aggregates["H1_ctx_delta_sym"]["item_bootstrap_ci95"], thr["H1_ctx_delta_sym"], aggregates["H1_ctx_delta_sym"]["holm_p_value"])
    h2_dec = evaluate_decision_rule(aggregates["H2_ctx_vs_static_L0"]["seed_means"], aggregates["H2_ctx_vs_static_L0"]["seed_t_ci95"], aggregates["H2_ctx_vs_static_L0"]["item_bootstrap_ci95"], thr["H2_ctx_vs_static_L0"], aggregates["H2_ctx_vs_static_L0"]["holm_p_value"])
    h3_prim = evaluate_decision_rule(aggregates["H3_drop_slot"]["seed_means"], aggregates["H3_drop_slot"]["seed_t_ci95"], aggregates["H3_drop_slot"]["item_bootstrap_ci95"], thr["H3_drop_slot"], aggregates["H3_drop_slot"]["holm_p_value"])
    h3_spec_ok = (
        aggregates["H3_spec_diff"]["seed_t_ci95"]["low"] > 0.0
        and aggregates["H3_spec_diff"]["item_bootstrap_ci95"]["low"] > 0.0
        and aggregates["H3_spec_diff"]["positive_seeds"] >= 4
    )
    h3_dec = {
        **h3_prim,
        "co_primary_specificity_ok": bool(h3_spec_ok),
        "supported": bool(h3_prim["supported"] and h3_spec_ok),
        "failed_criteria": list(h3_prim["failed_criteria"]) + ([] if h3_spec_ok else ["co_primary_slot_specificity_diff"]),
    }
    h4_dec = evaluate_decision_rule(aggregates["H4_vs_B3_top1_margin"]["seed_means"], aggregates["H4_vs_B3_top1_margin"]["seed_t_ci95"], aggregates["H4_vs_B3_top1_margin"]["item_bootstrap_ci95"], thr["H4_vs_B3_top1_margin"], aggregates["H4_vs_B3_top1_margin"]["holm_p_value"])
    hypotheses = {"H1": h1_dec, "H2": h2_dec, "H3": h3_dec, "H4": h4_dec}

    layer_summary = {}
    for Lname in ("L24", "L18", "L0"):
        layer_summary[Lname] = {
            "top1_pct": student_t_ci95([r[Lname]["gold_stats"]["top1_pct"] for r in per_seed_records]),
            "top5_pct": student_t_ci95([r[Lname]["gold_stats"]["top5_pct"] for r in per_seed_records]),
            "mean_target_logp": student_t_ci95([r[Lname]["gold_stats"]["mean_target_logp"] for r in per_seed_records]),
            "answer_switch_rate_pct": student_t_ci95([r[Lname]["answer_switch_rate_pct"] for r in per_seed_records]),
            "binary_pair_acc_pct": student_t_ci95([r[Lname]["binary_pair_acc_pct"] for r in per_seed_records]),
        }

    dual_summary = {
        "giver_gt_receiver_pct": student_t_ci95([r["L24"]["dual_role"]["giver_gt_receiver_pct"] for r in per_seed_records]),
        "both_roles_simultaneous_pct": student_t_ci95([r["L24"]["dual_role"]["both_roles_simultaneous_pct"] for r in per_seed_records]),
        "mean_giver_margin_nats": student_t_ci95([r["L24"]["dual_role"]["mean_giver_margin_nats"] for r in per_seed_records]),
    }

    report = {
        "schema": "causal-relay-audit/2.0",
        "study_id": "CAUSAL-RELAY-02",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(sum(float(r["seed_wall_seconds"]) for r in per_seed_records), 2),
        "evidence_class": "internal_self_reported",
        "source_pins": pins,
        "qwen_cache_meta": qmeta,
        "environment": {
            "os": f"{platform.system()} ({platform.release()})",
            "cpu": platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "split": {
            "split_id": split["split_id"],
            "canonical_sha256": EXPECTED_SPLIT_SHA,
            "train_count": split["train_count"],
            "heldout_count": split["heldout_count"],
            "background_count": split["background_count"],
            "seeds": seeds,
            "confirmatory_thresholds_nats": thr,
        },
        "baselines": baselines,
        "layer_summary_5seed": layer_summary,
        "exploratory_layer_sweep_procrustes": sweep_rows,
        "exploratory_dual_role_5seed": dual_summary,
        "aggregates": aggregates,
        "hypotheses": hypotheses,
        "per_seed": [
            {
                "seed": r["seed"],
                "seed_wall_seconds": r["seed_wall_seconds"],
                "L24": {"gold": r["L24"]["gold_stats"], "donor": r["L24"]["donor_stats"], "zero": r["L24"]["zero_stats"], "switch_pct": r["L24"]["answer_switch_rate_pct"], "pair_acc_pct": r["L24"]["binary_pair_acc_pct"], "delta_sym_mean": round(float(np.mean(r["L24"]["delta_sym"])), 6), "drop_slot_mean": round(float(np.mean(r["L24"]["drop_slot"])), 6), "dual_role": r["L24"]["dual_role"]},
                "L18": {"gold": r["L18"]["gold_stats"], "pair_acc_pct": r["L18"]["binary_pair_acc_pct"], "delta_sym_mean": round(float(np.mean(r["L18"]["delta_sym"])), 6)},
                "L0": {"gold": r["L0"]["gold_stats"], "pair_acc_pct": r["L0"]["binary_pair_acc_pct"], "delta_sym_mean": round(float(np.mean(r["L0"]["delta_sym"])), 6)},
            }
            for r in per_seed_records
        ],
        "limitations": [
            "Single model pair (Qwen2.5-0.5B 24L BF16 -> SmolLM2-135M 30L); 64 held-out minimal pairs on 4 synthetic template families (lexical items disjoint from train, templates shared).",
            "B3-Top1 uses Qwen2.5-0.5B base-model greedy completion on oracle_text; base models without instruction tuning may underperform instruct models on templated cues.",
            "Layer-streaming Qwen extraction caches pre-final-norm residual states at last token `.` across all minimal pairs; L0 is strictly identical within each pair, serving as the zero-context control.",
            "Author-run, self-reported; external independent reproductions remain 0.",
        ],
        "artifacts": {
            "command": "python3 bench/run_causal_relay02.py",
            "report_path": "bench/causal_relay_02_report.json",
            "figure_path": "assets/causal_relay_02.png",
        },
    }

    fig_path = ASSETS_DIR / "causal_relay_02.png"
    report["artifacts"]["figure_sha256"] = render_chart_02(report, fig_path)
    rep_path = BENCH_DIR / "causal_relay_02_report.json"
    rep_sha = write_strict_json(rep_path, report)
    print(json.dumps({
        "done": True,
        "report_sha256": rep_sha,
        "figure_sha256": report["artifacts"]["figure_sha256"],
        "runtime_seconds": report["runtime_seconds"],
        "hypotheses": {
            k: {"supported": v["supported"], "mean": round(aggregates[mk]["seed_t_ci95"]["mean"], 4), "failed": v["failed_criteria"]}
            for k, mk in (
                ("H1", "H1_ctx_delta_sym"),
                ("H2", "H2_ctx_vs_static_L0"),
                ("H3", "H3_drop_slot"),
                ("H4", "H4_vs_B3_top1_margin"),
            )
            for v in [hypotheses[k]]
        },
        "dual_role_both_pct": round(dual_summary["both_roles_simultaneous_pct"]["mean"], 2),
        "b3_top1_pct": baselines["B3_qwen_oracle_top1"]["top1_pct"],
        "L24_top1_pct": round(layer_summary["L24"]["top1_pct"]["mean"], 2),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
