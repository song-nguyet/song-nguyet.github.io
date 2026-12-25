#!/usr/bin/env python3
"""Extract & cache blind OOT (`relay-oot-paraphrase-v1`, 24 items) Qwen2.5 L12/L18 sender states,
SmolLM2 L24 receiver bounds, and plain-text blind OOT ceilings for both Qwen2.5 and SmolLM2.

Answer-cue stripping rule (100% deterministic, zero tuning):
  - `neg_polarity`:     split on ", so "   -> keep [0] + "."
  - `role_binding`:     split on ". "      -> keep [0] + "."
  - `update_overwrite`: split on ". "      -> keep [0] + "."

Saves strictly to `$TMPDIR/causal_relay_17_cache/`. Zero new HF downloads.
Runs BEFORE any CAUSAL-RELAY-17 training or held-out/OOT relay evaluation.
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

from causal_relay_stats import canonical_json_sha256, symmetric_swap_contrast  # noqa: E402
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
from run_causal_relay02 import QWEN_DIR, TMP_ROOT  # noqa: E402
from run_causal_relay04_stitching import EXPECTED_OOT_SHA, OOT_FAMILIES  # noqa: E402
from run_causal_relay08_reverse_w2s import _build_shared_vocab_map  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_17_cache"
CAP_LAYERS = (12, 18)


def strip_oot_cue(task: dict) -> str:
    txt = task["oracle_text"]
    fam = task["family"]
    if fam == "neg_polarity":
        assert ", so " in txt, task["id"]
        return txt.split(", so ", 1)[0].rstrip(".") + "."
    assert ". " in txt, task["id"]
    return txt.split(". ", 1)[0].rstrip(".") + "."


def eval_oot_ceiling(tasks, pairs, lps, tids, aids) -> dict:
    pm = {a: b for a, b in pairs} | {b: a for a, b in pairs}
    t1 = t5 = bin_ok = 0
    logps, ds = [], []
    pf = {}
    for t in tasks:
        iid, pid = t["id"], pm[t["id"]]
        yi, ai, yp = tids[iid], aids[iid], tids[pid]
        lp_i, lp_p = lps[iid], lps[pid]
        rk = int(np.sum(lp_i > lp_i[yi])) + 1
        t1 += int(rk == 1)
        t5 += int(rk <= 5)
        bin_ok += int(lp_i[yi] > lp_i[ai])
        logps.append(float(lp_i[yi]))
        ds.append(symmetric_swap_contrast(lp_i[yi], lp_p[yi], lp_p[yp], lp_i[yp]))
    for fam in OOT_FAMILIES:
        idxs = [i for i, t in enumerate(tasks) if t["family"] == fam]
        ft = [tasks[i] for i in idxs]
        pf[fam] = {
            "top1_pct": round(100.0 * sum(1 for t in ft if int(np.sum(lps[t["id"]] > lps[t["id"]][tids[t["id"]]])) + 1 == 1) / len(ft), 2),
            "top5_pct": round(100.0 * sum(1 for t in ft if int(np.sum(lps[t["id"]] > lps[t["id"]][tids[t["id"]]])) + 1 <= 5) / len(ft), 2),
            "bin_pct": round(100.0 * sum(1 for t in ft if lps[t["id"]][tids[t["id"]]] > lps[t["id"]][aids[t["id"]]]) / len(ft), 2),
            "logp": round(float(np.mean([logps[i] for i in idxs])), 3),
            "delta_sym": round(float(np.mean([ds[i] for i in idxs])), 3),
        }
    n = len(tasks)
    return {
        "n": n,
        "top1_pct": round(100.0 * t1 / n, 4),
        "top5_pct": round(100.0 * t5 / n, 4),
        "bin_pct": round(100.0 * bin_ok / n, 4),
        "logp": round(float(np.mean(logps)), 4),
        "delta_sym": round(float(np.mean(ds)), 4),
        "per_family": pf,
    }


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA
    tasks = oot["tasks"]
    blind_prompts = [strip_oot_cue(t) for t in tasks]
    for t, bp in zip(tasks[:3], blind_prompts[:3]):
        print(f"  [strip] {t['id']}: {bp!r}", flush=True)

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

    snd_seqs = [tok_q.encode(bp) for bp in blind_prompts]
    ceil_seqs = [tok_q.encode(bp + " " + t["receiver_prefix"] + t["receiver_bridge"]) for bp, t in zip(blind_prompts, tasks)]
    all_seqs = snd_seqs + ceil_seqs
    cos, sin = _rope_tables(max(len(s) for s in all_seqs), head_dim, rope_theta)

    print(f"[CR17 extract 1/2] Streaming Qwen2.5-0.5B over {len(snd_seqs)} blind OOT + {len(ceil_seqs)} ceiling prompts...", flush=True)
    states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in all_seqs]
    caps: Dict[int, List[np.ndarray]] = {}
    for l_idx in range(num_layers):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in states]
        del lw
        if (l_idx + 1) in CAP_LAYERS:
            caps[l_idx + 1] = [h.copy() for h in states[: len(snd_seqs)]]
        if (l_idx + 1) % 6 == 0:
            print(f"  Qwen layer {l_idx + 1}/{num_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)

    npz_d: Dict[str, np.ndarray] = {}
    for L in CAP_LAYERS:
        arr, lens = pack_ragged(caps[L])
        npz_d[f"oot_L{L}"] = arr
        if L == CAP_LAYERS[0]:
            npz_d["oot_lens"] = lens

    # Qwen plain-text OOT blind ceiling on 39,234 shared exact-byte tokens
    s_shared, q_shared = _build_shared_vocab_map(tok_s, tok_q)
    q_ho_norm = np.stack([rmsnorm(h[-1:], final_norm, eps)[0] for h in states[len(snd_seqs) :]], axis=0).astype(np.float32)
    s_off, e_off = emb_meta["data_offsets"]  # type: ignore[misc]
    qv, qd = (int(x) for x in emb_meta["shape"])  # type: ignore[misc]
    table_u16 = mm[bo + int(s_off) : bo + int(e_off)].view(np.uint16).reshape(qv, qd)
    q_logits = np.empty((len(tasks), len(q_shared)), dtype=np.float32)
    for r0 in range(0, len(q_shared), 8192):
        r1 = min(len(q_shared), r0 + 8192)
        w_blk = (table_u16[q_shared[r0:r1]].astype(np.uint32) << 16).view(np.float32)
        q_logits[:, r0:r1] = q_ho_norm @ w_blk.T
    s_to_sh = {int(si): idx for idx, si in enumerate(s_shared.tolist())}
    q_lps, q_tids, q_aids = {}, {}, {}
    for i, t in enumerate(tasks):
        q_lps[t["id"]] = log_softmax_f64(q_logits[i])
        q_tids[t["id"]] = s_to_sh[int(tok_s.encode(" " + t["target"])[0])]
        q_aids[t["id"]] = s_to_sh[int(tok_s.encode(" " + t["alt_target"])[0])]
    q_ceil = eval_oot_ceiling(tasks, oot["pairs"], q_lps, q_tids, q_aids)
    print(f"  Qwen OOT blind text ceiling (39,234w): {q_ceil}", flush=True)

    # SmolLM2 L24 OOT receiver bounds + plain-text OOT blind ceiling
    print("[CR17 extract 2/2] SmolLM2 L24 OOT bounds + plain-text OOT ceiling...", flush=True)
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    rx_bnds, s_lps, s_tids, s_aids = [], {}, {}, {}
    for bp, t in zip(blind_prompts, tasks):
        tid_s = int(tok_s.encode(" " + t["target"])[0])
        aid_s = int(tok_s.encode(" " + t["alt_target"])[0])
        full_ids = tok_s.encode(bp + " " + t["receiver_prefix"] + t["receiver_bridge"])
        lg, _, _ = forward_hooked(s_eng, s_eng.embed_tokens[full_ids].astype(np.float32), capture_boundaries=False)
        s_lps[t["id"]] = log_softmax_f64(lg)
        s_tids[t["id"]] = tid_s
        s_aids[t["id"]] = aid_s
        rx_ids = tok_s.encode(t["receiver_prefix"] + t["receiver_bridge"])
        _, _, b = forward_hooked(s_eng, s_eng.embed_tokens[rx_ids].astype(np.float32), capture_boundaries=True)
        rx_bnds.append(b[24].astype(np.float32).copy())
    rx_arr, rx_lens = pack_ragged(rx_bnds)
    npz_d["oot_rx_L24"] = rx_arr
    npz_d["oot_rx_lens"] = rx_lens
    s_ceil = eval_oot_ceiling(tasks, oot["pairs"], s_lps, s_tids, s_aids)
    print(f"  SmolLM2 OOT blind text ceiling (49,152w): {s_ceil}", flush=True)

    np.savez_compressed(CACHE_DIR / "oot_blind_qwen_smol.npz", **npz_d)
    meta = {
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "blind_prompts": {t["id"]: bp for t, bp in zip(tasks, blind_prompts)},
        "qwen_oot_blind_text_ceiling": q_ceil,
        "smollm2_oot_blind_text_ceiling": s_ceil,
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR17 extract] Done in {meta['extract_seconds']:.1f}s -> {CACHE_DIR / 'oot_blind_qwen_smol.npz'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
