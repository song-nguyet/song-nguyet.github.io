#!/usr/bin/env python3
"""Extract & cache assets for `CAUSAL-RELAY-35` (C58): Bidirectional 3-Family Zero-Text
2-Hop Cycle via a `70M GPT-NeoX` Bottleneck (`SmolLM2-135M L18 -> 2L Pythia-70M [L2..L3,
0 text] -> 10L Qwen2.5-0.5B L14`) + Neutral-Corpus Spectral Effective-Rank (`erank`) Diagnostics.

PARITY DISCLOSURE: `pytorch_reference_parity_verified: false` (PyTorch/Transformers/Safetensors
absent on Android Termux; pinned manifest at `bench/dev/pythia70m_checkpoint_manifest.json`).

Zero-dictionary, zero-overlap neutral-corpus construction (`relay-neutral-align-v1`):
  1. Fits `SmolLM2-135M L18 -> Pythia-70M L2` (`W_orth_S18_to_P2`, `W_ridge_S18_to_P2`) and
     `Pythia-70M L2 -> Qwen2.5-0.5B L14` (`W_ridge_P2_to_Q14`, for the `0L` rank-512 linear
     2-hop control), and loads `W_ridge_P4_to_Q14` (`CR27`) and `W_orth_S18_to_Q14` (`CR24`).
  2. Executes TRUE 3-family zero-text Hop-1 propagation through `2` frozen parallel-residual
     `Pythia-70M` (`GPT-NeoX`) layers (`L2, L3` -> boundary `L4`) with ZERO text tokens:
       - Ridge Hop-1: `p2_r = mu_P2 + (s18_k4 - mu_S18) @ W_ridge_S18_to_P2`
         `[sink_P2; p2_r]` (`[5, 512]`) -> `Pythia L2..L3` -> `p4_r = h_out[1:5]` (`[4, 512]`)
       - Orth Hop-1 (RMS-matched `s_orth * W_orth_S18_to_P2`):
         `p2_o = mu_P2 + (s18_k4 - mu_S18) @ (s_orth * W_orth_S18_to_P2)`
         `[sink_P2; p2_o]` (`[5, 512]`) -> `Pythia L2..L3` -> `p4_o = h_out[1:5]` (`[4, 512]`)
       - Linear `0L` Hop-1 control (`p2_r`, bypassing `Pythia L2..L3` entirely!)
     across ALL `64` `v2` train, `64` `v2` heldout, and `24` `OOT` tasks.
  3. Computes zero-leakage neutral-validation Shannon spectral effective rank `erank(X_val_c @ W)`
     (Roy & Vetterli 2007) for all 30 1-hop 3-family maps (`S<->Q, P->Q, P->S, Q->P, S->P`).
"""
from __future__ import annotations

import gc
import json
import math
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

import extract_causal_relay24_sq_fine_grid as cr24_ext  # noqa: E402
import extract_causal_relay27_pythia as cr27_ext  # noqa: E402
from causal_relay_stats import canonical_json_sha256  # noqa: E402
from extract_causal_relay15_neutral_maps import fit_maps_for_layer  # noqa: E402
from extract_causal_relay17_oot_prefix import strip_oot_cue  # noqa: E402
from extract_causal_relay27_pythia import (  # noqa: E402
    PYTHIA_DIR,
    PYTHIA_REV,
    _byte_spans,
)
from extract_causal_relay33_into_pythia import _ensure_pinned_pythia  # noqa: E402
from full_30layer_latent_cot_benchmark import (  # noqa: E402
    ExactBPETokenizer,
    SmolLM2Full30LayerEngine,
    ensure_cached,
)
from gpt_neox_streaming import (  # noqa: E402
    Pythia70MEngine,
    _apply_partial_rope,
    _gelu_exact_approx,
    _layer_norm,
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
from run_causal_relay12_k4_dualbasis import select_k4_slots  # noqa: E402
from run_causal_relay_audit import forward_hooked  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_35_cache"
CR24_NPZ = TMP_ROOT / "causal_relay_24_cache" / "sq_fine_grid_and_maps.npz"
CR27_NPZ = TMP_ROOT / "causal_relay_27_cache" / "pythia70m_to_qwen_maps.npz"
CR27_META = TMP_ROOT / "causal_relay_27_cache" / "meta.json"


def _aligned_indices(sa: List[Tuple[int, int]], sb: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    b_map = {sp: j for j, sp in enumerate(sb) if j > 0}
    return [(i, b_map[sp]) for i, sp in enumerate(sa) if i > 0 and sp in b_map]


def _shannon_erank(Z_centered: np.ndarray) -> float:
    """Roy & Vetterli (2007) Shannon spectral effective rank `exp(H(sigma^2 / sum(sigma^2)))`."""
    sv = np.linalg.svd(Z_centered.astype(np.float64), full_matrices=False, compute_uv=False)
    e = sv * sv
    tot = float(np.sum(e))
    if tot <= 1e-18:
        return 1.0
    p = e[e > 1e-18] / tot
    return float(np.exp(-np.sum(p * np.log(p))))


def _pythia_subblock_forward(eng: Pythia70MEngine, h_init: np.ndarray, start_l: int, end_l: int) -> np.ndarray:
    """Propagate `h_init [T, 512]` through frozen `Pythia-70M` layers `[start_l, end_l)`."""
    h = h_init.astype(np.float32).copy()
    seq_len = h.shape[0]
    cos = eng.cos[:seq_len]
    sin = eng.sin[:seq_len]
    causal = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)
    scale = np.float32(1.0 / math.sqrt(eng.head_dim))
    for l_idx in range(start_l, end_l):
        lw = eng.layers[l_idx]
        x_ln = _layer_norm(h, lw["in_w"], lw["in_b"], eng.layer_norm_eps)
        qkv = (x_ln @ lw["qkv_w"].T + lw["qkv_b"]).reshape(seq_len, eng.num_heads, 3, eng.head_dim)
        q = _apply_partial_rope(np.transpose(qkv[:, :, 0, :], (1, 0, 2)), cos, sin, eng.rotary_dim)
        k = _apply_partial_rope(np.transpose(qkv[:, :, 1, :], (1, 0, 2)), cos, sin, eng.rotary_dim)
        v = np.transpose(qkv[:, :, 2, :], (1, 0, 2))
        sc = (q @ np.transpose(k, (0, 2, 1))) * scale + causal[None, :, :]
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr /= np.sum(pr, axis=-1, keepdims=True)
        ctx = np.transpose(pr @ v, (1, 0, 2)).reshape(seq_len, eng.hidden_size)
        attn = ctx @ lw["attn_w"].T + lw["attn_b"]

        m_ln = _layer_norm(h, lw["post_w"], lw["post_b"], eng.layer_norm_eps)
        m_act = _gelu_exact_approx(m_ln @ lw["mlp_in_w"].T + lw["mlp_in_b"])
        mlp = m_act @ lw["mlp_out_w"].T + lw["mlp_out_b"]
        h = h + attn + mlp
    return h


def _tail4(seq: np.ndarray) -> np.ndarray:
    core = seq[:-1] if seq.shape[0] > 1 else seq
    if core.shape[0] >= 4:
        return core[-4:].astype(np.float32)
    pad = np.repeat(core[:1], 4 - core.shape[0], axis=0)
    return np.concatenate([pad, core], axis=0).astype(np.float32)


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_pinned_pythia()
    if not CR24_NPZ.is_file():
        cr24_ext.main()
    if not (CR27_NPZ.is_file() and CR27_META.is_file()):
        cr27_ext.main()

    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    p_tok = ExactBPETokenizer(str(PYTHIA_DIR / "tokenizer.json"))
    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))

    # 1. Neutral multi-layer states for SmolLM2 {12,18,24}, Pythia {2,4,5}, Qwen {12,14,16,18,20}
    print("[CR35 extract 1/3] Extracting SmolLM2 L{12,18,24} neutral + v2/OOT L18 tail4...", flush=True)
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    s_neu: Dict[int, List[np.ndarray]] = {12: [], 18: [], 24: []}
    s_spans: List[List[Tuple[int, int]]] = []
    for r in neu["sentences"]:
        ids, sp_s = _byte_spans(s_tok, r["text"])
        s_spans.append(sp_s)
        _, _, bnds = forward_hooked(s_eng, s_eng.embed_tokens[ids].astype(np.float32), capture_boundaries=True)
        for L in (12, 18, 24):
            s_neu[L].append(bnds[L].astype(np.float32))

    s18_task_k4: Dict[str, np.ndarray] = {}
    for sk, tasks, is_oot in (("tr", v2["train_tasks"], False), ("ho", v2["heldout_tasks"], False), ("oot", oot["tasks"], True)):
        rows = []
        for it in tasks:
            sp_txt = strip_oot_cue(it) if is_oot else it["sender_prompt"]
            ids = s_tok.encode(sp_txt)
            _, _, bnds = forward_hooked(s_eng, s_eng.embed_tokens[ids].astype(np.float32), capture_boundaries=True)
            rows.append(select_k4_slots(bnds[18].astype(np.float32), "tail4"))
        s18_task_k4[sk] = np.stack(rows, axis=0).astype(np.float32)
    del s_eng
    gc.collect()

    print("[CR35 extract 2/3] Extracting Pythia-70M L{2,4,5} neutral & running zero-text Hop-1 [L2..L3]...", flush=True)
    p_eng = Pythia70MEngine(PYTHIA_DIR, max_sequence_length=512, release_mmap=True)
    p_neu: Dict[int, List[np.ndarray]] = {2: [], 4: [], 5: []}
    p_spans: List[List[Tuple[int, int]]] = []
    p2_sinks_fit = []
    for r in neu["sentences"]:
        ids, sp_p = _byte_spans(p_tok, r["text"])
        p_spans.append(sp_p)
        bnds, _ = p_eng.forward(ids, capture_layers=(2, 4, 5), capture_all_positions=True)
        for L in (2, 4, 5):
            p_neu[L].append(bnds[L].astype(np.float32))
        if r["split"] == "fit":
            p2_sinks_fit.append(bnds[2][0].astype(np.float64))
    sink_p2 = np.mean(np.stack(p2_sinks_fit, axis=0), axis=0).astype(np.float32)

    # Fit S18 -> P2 on byte-exact neutral pairs
    sf18_sp, sv18_sp, pf2_sp, pv2_sp = [], [], [], []
    for r, ss, ps, hs18, hp2 in zip(neu["sentences"], s_spans, p_spans, s_neu[18], p_neu[2]):
        pairs = _aligned_indices(ss, ps)
        for is_, ip_ in pairs:
            if r["split"] == "fit":
                sf18_sp.append(hs18[is_])
                pf2_sp.append(hp2[ip_])
            else:
                sv18_sp.append(hs18[is_])
                pv2_sp.append(hp2[ip_])
    Sf18 = np.stack(sf18_sp, axis=0).astype(np.float64)
    Sv18 = np.stack(sv18_sp, axis=0).astype(np.float64)
    Pf2 = np.stack(pf2_sp, axis=0).astype(np.float64)
    Pv2 = np.stack(pv2_sp, axis=0).astype(np.float64)

    mu_s18 = Sf18.mean(axis=0)
    c_s18 = float(np.median(np.linalg.norm(Sf18 - mu_s18, axis=1)))
    Sf18_n = (Sf18 - mu_s18) / c_s18
    Sv18_n = (Sv18 - mu_s18) / c_s18
    rms_s18 = float(np.sqrt(np.mean(np.sum(Sf18_n * Sf18_n, axis=1))))

    arr_sp, meta_s18_p2 = fit_maps_for_layer(Sf18_n, Sv18_n, Pf2, Pv2, 18)
    w_orth_s18_p2 = arr_sp["W_orth_S18"]
    w_ridge_s18_p2 = arr_sp["W_ridge_S18"]
    mu_p2_sp = Pf2.mean(axis=0).astype(np.float32)
    rms_pf2_c = float(np.sqrt(np.mean(np.sum((Pf2 - Pf2.mean(0)) ** 2, axis=1))))
    s_orth_p2 = np.float32(rms_pf2_c / (rms_s18 + 1e-12))

    # Propagate SmolLM2 L18 tail4 -> Pythia L2 -> [L2, L3] (0 text tokens) -> P4
    hop_out: Dict[str, np.ndarray] = {}
    hop_norms: Dict[str, Dict[str, float]] = {}
    for sk in ("tr", "ho", "oot"):
        arr_s = s18_task_k4[sk]
        sn = ((arr_s - mu_s18.astype(np.float32)[None, None, :]) / np.float32(c_s18)).astype(np.float32)
        p2_r_list, p4_r_list, p4_o_list = [], [], []
        for i in range(sn.shape[0]):
            p2_r = mu_p2_sp[None, :] + sn[i] @ w_ridge_s18_p2
            p2_o = mu_p2_sp[None, :] + sn[i] @ (s_orth_p2 * w_orth_s18_p2)
            h_r = _pythia_subblock_forward(p_eng, np.concatenate([sink_p2[None, :], p2_r], axis=0), 2, 4)
            h_o = _pythia_subblock_forward(p_eng, np.concatenate([sink_p2[None, :], p2_o], axis=0), 2, 4)
            p2_r_list.append(p2_r)
            p4_r_list.append(h_r[1:5].copy())
            p4_o_list.append(h_o[1:5].copy())
        hop_out[f"{sk}_p2_lin"] = np.stack(p2_r_list, axis=0).astype(np.float32)
        hop_out[f"{sk}_p4_ridge"] = np.stack(p4_r_list, axis=0).astype(np.float32)
        hop_out[f"{sk}_p4_orth"] = np.stack(p4_o_list, axis=0).astype(np.float32)
        hop_norms[sk] = {
            "p2_ridge_med_norm": round(float(np.median(np.linalg.norm(hop_out[f"{sk}_p2_lin"], axis=-1))), 3),
            "p4_ridge_med_norm": round(float(np.median(np.linalg.norm(hop_out[f"{sk}_p4_ridge"], axis=-1))), 3),
            "p4_orth_med_norm": round(float(np.median(np.linalg.norm(hop_out[f"{sk}_p4_orth"], axis=-1))), 3),
        }
    del p_eng
    gc.collect()

    print("[CR35 extract 3/3] Streaming Qwen2.5-0.5B L{12,14,16,18,20} neutral for P2->Q14 & 30-cell spectral erank...", flush=True)
    q_neu: Dict[int, List[np.ndarray]] = {12: [], 14: [], 16: [], 18: [], 20: []}
    q_spans: List[List[Tuple[int, int]]] = []
    neu_q_ids: List[List[int]] = []
    for r in neu["sentences"]:
        qi, sp_q = _byte_spans(q_tok, r["text"])
        neu_q_ids.append(qi)
        q_spans.append(sp_q)

    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    hdr, bo, mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    cos, sin = _rope_tables(max(len(s) for s in neu_q_ids), head_dim, rope_theta)
    hs_q = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in neu_q_ids]
    for l_idx in range(20):
        if l_idx in q_neu:
            q_neu[l_idx] = [h.copy() for h in hs_q]
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        hs_q = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in hs_q]
        del lw
    q_neu[20] = [h.copy() for h in hs_q]
    del hs_q, mm
    gc.collect()

    # Fit P2 -> Q14 for 0L linear 2-hop control
    pf2_pq, pv2_pq, qf14_pq, qv14_pq = [], [], [], []
    for r, ps, qs, hp2, hq14 in zip(neu["sentences"], p_spans, q_spans, p_neu[2], q_neu[14]):
        for ip_, iq_ in _aligned_indices(ps, qs):
            if r["split"] == "fit":
                pf2_pq.append(hp2[ip_])
                qf14_pq.append(hq14[iq_])
            else:
                pv2_pq.append(hp2[ip_])
                qv14_pq.append(hq14[iq_])
    Pf2_q = np.stack(pf2_pq, axis=0).astype(np.float64)
    Pv2_q = np.stack(pv2_pq, axis=0).astype(np.float64)
    Qf14_p = np.stack(qf14_pq, axis=0).astype(np.float64)
    Qv14_p = np.stack(qv14_pq, axis=0).astype(np.float64)

    mu_p2_pq = Pf2_q.mean(axis=0)
    c_p2_pq = float(np.median(np.linalg.norm(Pf2_q - mu_p2_pq, axis=1)))
    Pf2_qn = (Pf2_q - mu_p2_pq) / c_p2_pq
    Pv2_qn = (Pv2_q - mu_p2_pq) / c_p2_pq
    arr_pq, meta_p2_q14 = fit_maps_for_layer(Pf2_qn, Pv2_qn, Qf14_p, Qv14_p, 2)
    w_ridge_p2_q14 = arr_pq["W_ridge_S2"]

    # Compute strictly neutral-corpus Shannon spectral effective rank across all 30 1-hop 3-family cells
    banks = {"smollm2_135m": (s_neu, s_spans), "pythia70m": (p_neu, p_spans), "qwen25_05b": (q_neu, q_spans)}
    rep33 = json.loads((BENCH_DIR / "causal_relay_33_report.json").read_text(encoding="utf-8"))
    erank_by_pair: Dict[str, Dict[str, float]] = {}
    seen_pairs = sorted({(c["src_model"], int(c["src_layer"]), c["dst_model"], int(c["dst_layer"])) for c in rep33["mechanistic_atlas_lopo"]["cells"]})
    for sm, sL, dm, dL in seen_pairs:
        s_dict, s_sp = banks[sm]
        d_dict, d_sp = banks[dm]
        xf_l, xv_l, yf_l, yv_l = [], [], [], []
        for r, sp_a, sp_b, ha, hb in zip(neu["sentences"], s_sp, d_sp, s_dict[sL], d_dict[dL]):
            for ia, ib in _aligned_indices(sp_a, sp_b):
                if r["split"] == "fit":
                    xf_l.append(ha[ia])
                    yf_l.append(hb[ib])
                else:
                    xv_l.append(ha[ia])
                    yv_l.append(hb[ib])
        Xf_i = np.stack(xf_l, axis=0).astype(np.float64)
        Xv_i = np.stack(xv_l, axis=0).astype(np.float64)
        Yf_i = np.stack(yf_l, axis=0).astype(np.float64)
        Yv_i = np.stack(yv_l, axis=0).astype(np.float64)
        mu_i = Xf_i.mean(axis=0)
        c_i = float(np.median(np.linalg.norm(Xf_i - mu_i, axis=1)))
        Xf_in = (Xf_i - mu_i) / c_i
        Xv_in = (Xv_i - mu_i) / c_i
        arr_i, mm_i = fit_maps_for_layer(Xf_in, Xv_in, Yf_i, Yv_i, sL)
        wo_i = arr_i[f"W_orth_S{sL}"]
        wr_i = arr_i[f"W_ridge_S{sL}"]
        er_src = _shannon_erank(Xv_in - Xv_in.mean(0))
        er_dst = _shannon_erank(Yv_i - Yv_i.mean(0))
        er_orth = _shannon_erank((Xv_in - Xv_in.mean(0)) @ wo_i.astype(np.float64))
        er_ridge = _shannon_erank((Xv_in - Xv_in.mean(0)) @ wr_i.astype(np.float64))
        pkey = f"{sm}_L{sL}->{dm}_L{dL}"
        erank_by_pair[pkey] = {
            "erank_src_val": round(er_src, 4),
            "erank_dst_val": round(er_dst, 4),
            "erank_orth_val": round(er_orth, 4),
            "erank_ridge_val": round(er_ridge, 4),
            "orth_val_r2": mm_i["orth_val_r2_centered"],
            "ridge_val_r2": mm_i["ridge_val_r2_centered"],
        }
        print(f"  [erank] {pkey}: src={er_src:.1f} dst={er_dst:.1f} | XW_orth={er_orth:.1f} (R2={mm_i['orth_val_r2_centered']:+.3f}) | XW_ridge={er_ridge:.1f} (R2={mm_i['ridge_val_r2_centered']:+.3f})", flush=True)

    out_npz = CACHE_DIR / "cr35_smol_pythia_qwen_2hop.npz"
    tmp_npz = CACHE_DIR / "cr35_smol_pythia_qwen_2hop.tmp.npz"
    np.savez(
        tmp_npz,
        tr_s18_direct=s18_task_k4["tr"],
        ho_s18_direct=s18_task_k4["ho"],
        oot_s18_direct=s18_task_k4["oot"],
        mu_S_L18=mu_s18.astype(np.float32),
        c_S_L18=np.array([c_s18], dtype=np.float32),
        mu_P_L2=mu_p2_pq.astype(np.float32),
        c_P_L2=np.array([c_p2_pq], dtype=np.float32),
        sink_P2=sink_p2,
        W_orth_S18_to_P2=w_orth_s18_p2,
        W_ridge_S18_to_P2=w_ridge_s18_p2,
        W_ridge_P2_to_Q14=w_ridge_p2_q14,
        **hop_out,
    )
    tmp_npz.replace(out_npz)

    c27_meta = json.loads(CR27_META.read_text(encoding="utf-8"))
    meta = {
        "study_id": "CAUSAL-RELAY-35",
        "claim_id": "C58",
        "pythia_revision": PYTHIA_REV,
        "pytorch_reference_parity_verified": False,
        "sink_P2_norm": round(float(np.linalg.norm(sink_p2)), 4),
        "hop_norms": hop_norms,
        "neutral_maps": {
            "S18_to_P2": meta_s18_p2,
            "P2_to_Q14": meta_p2_q14,
            "P4_to_Q14_ridge_r2": c27_meta["maps"]["P4_to_Q14"]["ridge_val_r2_centered"],
        },
        "erank_by_pair_neutral_val": erank_by_pair,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[CR35 extract] Saved {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB) in {meta['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
