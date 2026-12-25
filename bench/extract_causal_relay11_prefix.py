#!/usr/bin/env python3
"""Extract & cache full-sequence Qwen2.5-0.5B blind `sender_prompt` hidden states (L0, L12, L18, L24)
plus plain-text blind ceilings for both SmolLM2-135M and Qwen2.5-0.5B and the v2 probe valence audit.

NOTE: Runs BEFORE any CAUSAL-RELAY-11 relay training or held-out prefix evaluation.
Saves strictly to `$TMPDIR/causal_relay_11_cache/`. Zero new model downloads.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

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

from causal_relay_stats import canonical_json_sha256, symmetric_swap_contrast  # noqa: E402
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
from run_causal_relay02 import EXPECTED_SPLIT_SHA, FAMILIES, QWEN_DIR, TMP_ROOT  # noqa: E402
from run_causal_relay08_reverse_w2s import _build_shared_vocab_map  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_11_cache"
CAP_LAYERS = (0, 12, 18, 24)


def pack_ragged(arrs: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    lens = np.asarray([a.shape[0] for a in arrs], dtype=np.int32)
    max_t = int(lens.max())
    d = arrs[0].shape[1]
    out = np.zeros((len(arrs), max_t, d), dtype=np.float32)
    for i, a in enumerate(arrs):
        out[i, : a.shape[0]] = a
    return out, lens


def blind_probe_with_null(
    tr_v: np.ndarray,
    ho_v: np.ndarray,
    tr_tasks: Sequence[dict],
    ho_tasks: Sequence[dict],
    tr_pairs: Sequence[Sequence[str]],
    ho_pairs: Sequence[Sequence[str]],
    n_perm: int = 200,
    seed: int = 14100,
) -> Dict[str, object]:
    def build_pair_deltas(vecs: np.ndarray, tasks: Sequence[dict], pairs: Sequence[Sequence[str]]):
        id_to_idx = {t["id"]: i for i, t in enumerate(tasks)}
        xs, ys, fs = [], [], []
        for a, b in pairs:
            ia, ib = id_to_idx[a], id_to_idx[b]
            xs.append(vecs[ia] - vecs[ib])
            ys.append(1.0)
            fs.append(tasks[ia]["family"])
            xs.append(vecs[ib] - vecs[ia])
            ys.append(-1.0)
            fs.append(tasks[ib]["family"])
        return np.stack(xs, axis=0).astype(np.float64), np.asarray(ys, dtype=np.float64), fs

    X_tr, y_tr, f_tr = build_pair_deltas(tr_v, tr_tasks, tr_pairs)
    X_ho, y_ho, f_ho = build_pair_deltas(ho_v, ho_tasks, ho_pairs)
    G = X_tr @ X_tr.T
    lam = float(np.mean(np.diag(G))) + 1e-6
    A = np.linalg.inv(G + lam * np.eye(G.shape[0]))
    K_ho = X_ho @ X_tr.T

    pred = K_ho @ (A @ y_tr)
    acc_all = 100.0 * float(np.mean(np.sign(pred) == y_ho))
    pf = {}
    for fam in FAMILIES:
        idxs = [i for i, f in enumerate(f_ho) if f == fam]
        pf[fam] = round(100.0 * float(np.mean(np.sign(pred[idxs]) == y_ho[idxs])), 2)

    # Pair-label sign-flip null (flip each minimal pair +1/-1 together)
    rng = np.random.default_rng(seed)
    null_accs = []
    n_pairs_tr = len(tr_pairs)
    for _ in range(n_perm):
        fl = rng.choice([-1.0, 1.0], size=n_pairs_tr)
        y_p = np.empty_like(y_tr)
        y_p[0::2] = fl
        y_p[1::2] = -fl
        pred_p = K_ho @ (A @ y_p)
        null_accs.append(100.0 * float(np.mean(np.sign(pred_p) == y_ho)))

    # Leave-one-family-out check (tests if A/B valence polarity transfers ACROSS families!)
    lofo = {}
    for held_fam in FAMILIES:
        tr_idx = [i for i, f in enumerate(f_tr) if f != held_fam]
        ho_idx = [i for i, f in enumerate(f_ho) if f == held_fam]
        G_sub = X_tr[tr_idx] @ X_tr[tr_idx].T
        lam_sub = float(np.mean(np.diag(G_sub))) + 1e-6
        alpha_sub = np.linalg.solve(G_sub + lam_sub * np.eye(len(tr_idx)), y_tr[tr_idx])
        pred_sub = (X_ho[ho_idx] @ X_tr[tr_idx].T) @ alpha_sub
        lofo[held_fam] = round(100.0 * float(np.mean(np.sign(pred_sub) == y_ho[ho_idx])), 2)

    return {
        "overall_pair_acc_pct": round(acc_all, 2),
        "per_family_acc_pct": pf,
        "lofo_cross_family_acc_pct": lofo,
        "null_mean_pct": round(float(np.mean(null_accs)), 2),
        "null_p95_pct": round(float(np.percentile(null_accs, 95)), 2),
    }


def eval_ceiling_summary(
    tasks: Sequence[dict],
    pairs: Sequence[Sequence[str]],
    lps: Mapping[str, np.ndarray],
    target_ids: Mapping[str, int],
    alt_ids: Mapping[str, int],
) -> Dict[str, object]:
    pm = {a: b for a, b in pairs} | {b: a for a, b in pairs}
    t1 = t5 = bin_ok = 0
    logps = []
    ds_all = []
    pf: Dict[str, Dict[str, float]] = {}
    for t in tasks:
        iid, pid = t["id"], pm[t["id"]]
        yi, ai, yp = target_ids[iid], alt_ids[iid], target_ids[pid]
        lp_i, lp_p = lps[iid], lps[pid]
        rank = int(np.sum(lp_i > lp_i[yi])) + 1
        t1 += int(rank == 1)
        t5 += int(rank <= 5)
        bin_ok += int(lp_i[yi] > lp_i[ai])
        logps.append(float(lp_i[yi]))
        ds_all.append(symmetric_swap_contrast(lp_i[yi], lp_p[yi], lp_p[yp], lp_i[yp]))
    for fam in FAMILIES:
        idxs = [i for i, t in enumerate(tasks) if t["family"] == fam]
        ft = [tasks[i] for i in idxs]
        ft1 = sum(1 for t in ft if int(np.sum(lps[t["id"]] > lps[t["id"]][target_ids[t["id"]]])) + 1 == 1)
        ft5 = sum(1 for t in ft if int(np.sum(lps[t["id"]] > lps[t["id"]][target_ids[t["id"]]])) + 1 <= 5)
        fb = sum(1 for t in ft if lps[t["id"]][target_ids[t["id"]]] > lps[t["id"]][alt_ids[t["id"]]])
        pf[fam] = {
            "top1_pct": round(100.0 * ft1 / len(ft), 2),
            "top5_pct": round(100.0 * ft5 / len(ft), 2),
            "bin_pct": round(100.0 * fb / len(ft), 2),
            "logp": round(float(np.mean([logps[i] for i in idxs])), 3),
            "delta_sym": round(float(np.mean([ds_all[i] for i in idxs])), 3),
        }
    n = len(tasks)
    non_anc = [ds_all[i] for i, t in enumerate(tasks) if t["family"] != "context_anchor"]
    return {
        "n": n,
        "top1_pct": round(100.0 * t1 / n, 4),
        "top5_pct": round(100.0 * t5 / n, 4),
        "bin_pct": round(100.0 * bin_ok / n, 4),
        "logp": round(float(np.mean(logps)), 4),
        "delta_sym": round(float(np.mean(ds_all)), 4),
        "delta_sym_3fam_no_anc": round(float(np.mean(non_anc)), 4),
        "per_family": pf,
    }


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA

    tok_q = ExactBPETokenizer(QWEN_DIR / "tokenizer.json")
    tok_s = ExactBPETokenizer(ensure_cached("tokenizer.json"))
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

    tr_tasks = v2["train_tasks"]
    ho_tasks = v2["heldout_tasks"]
    n_tr = len(tr_tasks)
    snd_seqs = [tok_q.encode(t["sender_prompt"]) for t in tr_tasks + ho_tasks]
    q_ceil_seqs = [tok_q.encode(t["sender_prompt"] + " " + t["receiver_prefix"] + t["receiver_bridge"]) for t in ho_tasks]
    all_seqs = snd_seqs + q_ceil_seqs
    max_len = max(len(s) for s in all_seqs)
    cos, sin = _rope_tables(max_len, head_dim, rope_theta)

    print(f"[CR11 extract] Streaming Qwen2.5-0.5B over {len(snd_seqs)} blind sender + {len(q_ceil_seqs)} ceiling prompts...", flush=True)
    states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in all_seqs]
    caps: Dict[int, List[np.ndarray]] = {0: [h.copy() for h in states[: len(snd_seqs)]]}
    for l_idx in range(num_layers):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in states]
        del lw
        if (l_idx + 1) in CAP_LAYERS:
            caps[l_idx + 1] = [h.copy() for h in states[: len(snd_seqs)]]
        if (l_idx + 1) % 6 == 0:
            print(f"  Qwen layer {l_idx + 1}/{num_layers} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Pack ragged sender token sequences
    npz_dict: Dict[str, np.ndarray] = {}
    q_sink_norms: Dict[str, Dict[str, float]] = {}
    for L in CAP_LAYERS:
        tr_arr, tr_lens = pack_ragged(caps[L][:n_tr])
        ho_arr, ho_lens = pack_ragged(caps[L][n_tr:])
        npz_dict[f"tr_L{L}"] = tr_arr
        npz_dict[f"ho_L{L}"] = ho_arr
        if L == 0:
            npz_dict["tr_lens"] = tr_lens
            npz_dict["ho_lens"] = ho_lens
        p0 = [float(np.linalg.norm(h[0])) for h in caps[L][n_tr:]]
        pr = [float(np.linalg.norm(x)) for h in caps[L][n_tr:] for x in h[1:]]
        q_sink_norms[f"L{L}"] = {"pos0_median": round(float(np.median(p0)), 2), "rest_median": round(float(np.median(pr)), 2)}
    np.savez_compressed(CACHE_DIR / "qwen_blind_prefix.npz", **npz_dict)
    print(f"  Saved qwen_blind_prefix.npz | Qwen sink norms: {q_sink_norms}", flush=True)

    # Qwen plain-text blind ceiling on 39,234 shared exact-byte tokens (chunked BF16, 0 extra mmap file)
    s_shared, q_shared = _build_shared_vocab_map(tok_s, tok_q)
    q_ho_norm = np.stack([rmsnorm(h[-1:], final_norm, eps)[0] for h in states[len(snd_seqs) :]], axis=0).astype(np.float32)
    s_emb_meta_s, s_emb_meta_e = emb_meta["data_offsets"]  # type: ignore[misc]
    qv, qd = (int(x) for x in emb_meta["shape"])  # type: ignore[misc]
    table_u16 = mm[bo + int(s_emb_meta_s) : bo + int(s_emb_meta_e)].view(np.uint16).reshape(qv, qd)
    # Only compute shared rows in chunks (39,234 rows)
    q_shared_logits = np.empty((len(ho_tasks), len(q_shared)), dtype=np.float32)
    for r0 in range(0, len(q_shared), 8192):
        r1 = min(len(q_shared), r0 + 8192)
        w_blk = (table_u16[q_shared[r0:r1]].astype(np.uint32) << 16).view(np.float32)
        q_shared_logits[:, r0:r1] = q_ho_norm @ w_blk.T
    s_to_sh = {int(s_id): idx for idx, s_id in enumerate(s_shared.tolist())}
    q_lps, q_tids, q_aids = {}, {}, {}
    for i, t in enumerate(ho_tasks):
        tid_s = int(tok_s.encode(" " + t["target"])[0])
        aid_s = int(tok_s.encode(" " + t["alt_target"])[0])
        q_lps[t["id"]] = log_softmax_f64(q_shared_logits[i])
        q_tids[t["id"]] = s_to_sh[tid_s]
        q_aids[t["id"]] = s_to_sh[aid_s]
    qwen_ceil = eval_ceiling_summary(ho_tasks, v2["heldout_pairs"], q_lps, q_tids, q_aids)
    print(f"  Qwen TEXT blind ceiling (39,234w): {qwen_ceil}", flush=True)

    # SmolLM2 plain-text blind ceiling & attention-sink norms
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    s_lps, s_tids, s_aids = {}, {}, {}
    s_sink_norms: Dict[str, Dict[str, float]] = {"L12": {}, "L18": {}, "L24": {}}
    s_p0: Dict[int, List[float]] = {12: [], 18: [], 24: []}
    s_pr: Dict[int, List[float]] = {12: [], 18: [], 24: []}
    for t in ho_tasks:
        tid_s = int(tok_s.encode(" " + t["target"])[0])
        aid_s = int(tok_s.encode(" " + t["alt_target"])[0])
        full_ids = tok_s.encode(t["sender_prompt"] + " " + t["receiver_prefix"] + t["receiver_bridge"])
        lg, _, _ = forward_hooked(s_eng, s_eng.embed_tokens[full_ids].astype(np.float32), capture_boundaries=False)
        s_lps[t["id"]] = log_softmax_f64(lg)
        s_tids[t["id"]] = tid_s
        s_aids[t["id"]] = aid_s
        rx_ids = tok_s.encode(t["receiver_prefix"] + t["receiver_bridge"])
        _, _, b = forward_hooked(s_eng, s_eng.embed_tokens[rx_ids].astype(np.float32), capture_boundaries=True)
        for ld in (12, 18, 24):
            s_p0[ld].append(float(np.linalg.norm(b[ld][0])))
            s_pr[ld].extend(float(np.linalg.norm(x)) for x in b[ld][1:])
    for ld in (12, 18, 24):
        s_sink_norms[f"L{ld}"] = {"pos0_median": round(float(np.median(s_p0[ld])), 2), "rest_median": round(float(np.median(s_pr[ld])), 2)}
    smol_ceil = eval_ceiling_summary(ho_tasks, v2["heldout_pairs"], s_lps, s_tids, s_aids)
    print(f"  SmolLM2 TEXT blind ceiling (49,152w): {smol_ceil}", flush=True)
    print(f"  SmolLM2 rx sink norms: {s_sink_norms}", flush=True)

    # Probe valence / LOFO / permutation-null audit on Qwen L0, L12, L18, L24 (last & mean)
    probe_audit = {}
    for L in CAP_LAYERS:
        tr_last = np.stack([h[-1] for h in caps[L][:n_tr]], axis=0)
        ho_last = np.stack([h[-1] for h in caps[L][n_tr:]], axis=0)
        tr_mean = np.stack([h.mean(0) for h in caps[L][:n_tr]], axis=0)
        ho_mean = np.stack([h.mean(0) for h in caps[L][n_tr:]], axis=0)
        probe_audit[f"last_L{L}"] = blind_probe_with_null(tr_last, ho_last, tr_tasks, ho_tasks, v2["train_pairs"], v2["heldout_pairs"])
        probe_audit[f"mean_L{L}"] = blind_probe_with_null(tr_mean, ho_mean, tr_tasks, ho_tasks, v2["train_pairs"], v2["heldout_pairs"])
        print(f"  Probe last_L{L}: {probe_audit[f'last_L{L}']['overall_pair_acc_pct']}% pf={probe_audit[f'last_L{L}']['per_family_acc_pct']} lofo={probe_audit[f'last_L{L}']['lofo_cross_family_acc_pct']} null95={probe_audit[f'last_L{L}']['null_p95_pct']}%", flush=True)
        print(f"  Probe mean_L{L}: {probe_audit[f'mean_L{L}']['overall_pair_acc_pct']}% pf={probe_audit[f'mean_L{L}']['per_family_acc_pct']} lofo={probe_audit[f'mean_L{L}']['lofo_cross_family_acc_pct']} null95={probe_audit[f'mean_L{L}']['null_p95_pct']}%", flush=True)

    meta = {
        "split_canonical_sha256": EXPECTED_SPLIT_SHA,
        "capture_layers": list(CAP_LAYERS),
        "shared_vocab_count": int(len(q_shared)),
        "qwen_sink_norms": q_sink_norms,
        "smollm2_sink_norms": s_sink_norms,
        "qwen_blind_text_ceiling": qwen_ceil,
        "smollm2_blind_text_ceiling": smol_ceil,
        "qwen_probe_valence_audit": probe_audit,
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR11 extract] DONE in {meta['extract_seconds']}s -> {CACHE_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
