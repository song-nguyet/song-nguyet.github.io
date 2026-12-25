#!/usr/bin/env python3
"""Extract & cache full-sequence SmolLM2-135M blind `sender_prompt` hidden states (L0, L18, L24, L30)
plus attention-sink norm audits (SmolLM2 sender & Qwen2.5 L20 receiver) and the v2 probe valence/null audit.

NOTE: Runs BEFORE any CAUSAL-RELAY-14 relay training or held-out prefix evaluation.
Saves strictly to `$TMPDIR/causal_relay_14_cache/`. Zero new model downloads.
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
from extract_causal_relay11_prefix import blind_probe_with_null, pack_ragged  # noqa: E402
from full_30layer_latent_cot_benchmark import (  # noqa: E402
    ExactBPETokenizer,
    SmolLM2Full30LayerEngine,
    ensure_cached,
)
from run_causal_relay02 import EXPECTED_SPLIT_SHA, TMP_ROOT  # noqa: E402
from run_causal_relay08_reverse_w2s import QWEN_RECV_NPZ  # noqa: E402
from run_causal_relay_audit import forward_hooked  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_14_cache"
CAP_LAYERS = (0, 18, 24, 30)


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA

    tok_s = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))

    tr_tasks = v2["train_tasks"]
    ho_tasks = v2["heldout_tasks"]
    n_tr = len(tr_tasks)
    all_tasks = tr_tasks + ho_tasks
    caps: Dict[int, List[np.ndarray]] = {L: [] for L in CAP_LAYERS}

    print(f"[CR14 extract] Forwarding SmolLM2-135M over {len(all_tasks)} blind sender_prompts...", flush=True)
    for i, t in enumerate(all_tasks):
        ids = tok_s.encode(t["sender_prompt"])
        h0 = s_eng.embed_tokens[ids].astype(np.float32)
        _, _, bnds = forward_hooked(s_eng, h0, capture_boundaries=True)
        for L in CAP_LAYERS:
            caps[L].append(bnds[L].astype(np.float32).copy())
        if (i + 1) % 32 == 0:
            print(f"  SmolLM2 {i + 1}/{len(all_tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    npz_dict: Dict[str, np.ndarray] = {}
    s_sink_norms: Dict[str, Dict[str, float]] = {}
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
        s_sink_norms[f"L{L}"] = {
            "pos0_median": round(float(np.median(p0)), 2),
            "rest_median": round(float(np.median(pr)), 2),
        }
    np.savez_compressed(CACHE_DIR / "smollm2_blind_prefix.npz", **npz_dict)
    print(f"  Saved smollm2_blind_prefix.npz | SmolLM2 snd norms: {s_sink_norms}", flush=True)

    # Qwen2.5 receiver sink norms from cached qwen_recv_bounds.npz
    qz = np.load(QWEN_RECV_NPZ)
    q_rx_norms: Dict[str, Dict[str, float]] = {}
    for L in (0, 12, 18, 20, 22, 24):
        arr, lens = qz[f"ho_L{L}"], qz["ho_lens"]
        p0 = [float(np.linalg.norm(arr[i, 0])) for i in range(len(lens))]
        pr = [float(np.linalg.norm(arr[i, t])) for i in range(len(lens)) for t in range(1, int(lens[i]))]
        pl = [float(np.linalg.norm(arr[i, int(lens[i]) - 1])) for i in range(len(lens))]
        q_rx_norms[f"L{L}"] = {
            "pos0_median": round(float(np.median(p0)), 2),
            "rest_median": round(float(np.median(pr)), 2),
            "last_median": round(float(np.median(pl)), 2),
        }
    print(f"  Qwen2.5 rx norms: {q_rx_norms}", flush=True)

    # Probe valence / LOFO / permutation-null audit on SmolLM2 L0, L18, L24, L30 (last & mean)
    probe_audit = {}
    for L in CAP_LAYERS:
        tr_last = np.stack([h[-1] for h in caps[L][:n_tr]], axis=0)
        ho_last = np.stack([h[-1] for h in caps[L][n_tr:]], axis=0)
        tr_mean = np.stack([h.mean(0) for h in caps[L][:n_tr]], axis=0)
        ho_mean = np.stack([h.mean(0) for h in caps[L][n_tr:]], axis=0)
        probe_audit[f"last_L{L}"] = blind_probe_with_null(tr_last, ho_last, tr_tasks, ho_tasks, v2["train_pairs"], v2["heldout_pairs"], seed=17100 + L)
        probe_audit[f"mean_L{L}"] = blind_probe_with_null(tr_mean, ho_mean, tr_tasks, ho_tasks, v2["train_pairs"], v2["heldout_pairs"], seed=17200 + L)
        pl = probe_audit[f"last_L{L}"]
        pm = probe_audit[f"mean_L{L}"]
        print(f"  Probe last_L{L:2d}: {pl['overall_pair_acc_pct']:5.2f}% pf={pl['per_family_acc_pct']} lofo={pl['lofo_cross_family_acc_pct']} null95={pl['null_p95_pct']}%", flush=True)
        print(f"  Probe mean_L{L:2d}: {pm['overall_pair_acc_pct']:5.2f}% pf={pm['per_family_acc_pct']} lofo={pm['lofo_cross_family_acc_pct']} null95={pm['null_p95_pct']}%", flush=True)

    meta = {
        "split_canonical_sha256": EXPECTED_SPLIT_SHA,
        "capture_layers": list(CAP_LAYERS),
        "smollm2_snd_norms": s_sink_norms,
        "qwen25_rx_norms": q_rx_norms,
        "probe_audit_200perm": probe_audit,
        "min_tr_len": int(npz_dict["tr_lens"].min()),
        "max_tr_len": int(npz_dict["tr_lens"].max()),
        "min_ho_len": int(npz_dict["ho_lens"].min()),
        "max_ho_len": int(npz_dict["ho_lens"].max()),
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR14 extract] Done in {meta['extract_seconds']:.1f}s -> {CACHE_DIR / 'meta.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
