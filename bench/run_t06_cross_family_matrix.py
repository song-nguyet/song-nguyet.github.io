#!/usr/bin/env python3
"""T06 — Cross-family bridge matrix across 8 open-weight models / 5 families.

Claim C23. On a frozen bank of shared single-token words across:
  Qwen2.5-0.5B / Qwen2.5-1.5B  (family Qwen2.5, 896 / 1536-D)
  GPT-2 / GPT-2-medium          (family GPT-2, 768 / 1024-D)
  SmolLM2-135M / SmolLM2-360M   (family SmolLM2, 576 / 960-D)
  Pythia-160M-deduped           (family Pythia, 768-D)
  TinyLlama-1.1B-Chat           (family Llama, 2048-D)

* 400 held-out words are frozen in `bench/splits/bridge_8model_v1.json`.
* For every directed pair of distinct models (56 pairs), strict SVD Orthogonal
  Procrustes (`W = U V^T`, `U`/`V` from SVD of `X_src^T X_tgt`; semi-orthogonal
  for rectangular maps) is fitted on a seed-sampled subset of 2,048 training
  words (seeds 301..305) and evaluated on the 400 held-out words and the full
  shared bank.
* B1 raw truncation/zero-padding is the unaligned control. B3 text is not
  applicable: surface word identity is a trivial 100% lookup, so this task
  measures embedding geometry only, not reasoning or end-task utility.

Outputs:
  bench/splits/bridge_8model_v1.json (+ SHA256SUMS)
  bench/t06_bridge_matrix_report.json
  assets/t06_cross_family_bridge_matrix.png

Usage:
  python3 bench/run_t06_cross_family_matrix.py --cache-dir /path/to/cache
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import struct
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"
SPLITS_DIR = BENCH_DIR / "splits"
ASSETS_DIR = HUB_ROOT / "assets"

T_CRIT_DF4 = 2.7764451051977987
SPLIT_ID = "bridge-8model-v1"
SPLIT_SEED = 20261217
HELDOUT_N = 400
SEEDS = [301, 302, 303, 304, 305]
TRAIN_SUBSET = 2048

MODELS = [
    dict(key="qwen25_05b", label="Qwen2.5-0.5B", repo="Qwen/Qwen2.5-0.5B", rev="060db6499f32faf8b98477b0a26969ef7d8b9987", family="Qwen2.5", params=494032768, dim=896, dtype="BF16", tensor="model.embed_tokens.weight", rows=16384, tok_prefix="Ġ"),
    dict(key="qwen25_15b", label="Qwen2.5-1.5B", repo="Qwen/Qwen2.5-1.5B", rev="8faed761d45a263340a0528343f099c05c9a4323", family="Qwen2.5", params=1543714304, dim=1536, dtype="BF16", tensor="model.embed_tokens.weight", rows=16384, tok_prefix="Ġ"),
    dict(key="gpt2", label="GPT-2", repo="openai-community/gpt2", rev="607a30d783dfa663caf39e06633721c8d4cfcd7e", family="GPT-2", params=137022720, dim=768, dtype="F32", tensor="wte.weight", rows=16384, tok_prefix="Ġ"),
    dict(key="gpt2_medium", label="GPT-2-medium", repo="openai-community/gpt2-medium", rev="6dcaa7a952f72f9298047fd5137cd6e4f05f41da", family="GPT-2", params=379988992, dim=1024, dtype="F32", tensor="wte.weight", rows=16384, tok_prefix="Ġ"),
    dict(key="smollm2_135m", label="SmolLM2-135M", repo="HuggingFaceTB/SmolLM2-135M", rev="93efa2f097d58c2a74874c7e644dbc9b0cee75a2", family="SmolLM2", params=134515008, dim=576, dtype="BF16", tensor="model.embed_tokens.weight", rows=16384, tok_prefix="Ġ"),
    dict(key="smollm2_360m", label="SmolLM2-360M", repo="HuggingFaceTB/SmolLM2-360M", rev="f8027fd0eaeea54caa13c31d31b9fdc459c38b49", family="SmolLM2", params=361821120, dim=960, dtype="BF16", tensor="model.embed_tokens.weight", rows=16384, tok_prefix="Ġ"),
    dict(key="pythia_160m", label="Pythia-160M", repo="EleutherAI/pythia-160m-deduped", rev="582159a2dfe3e712a8d47ae83dec95ae3bde8e7e", family="Pythia", params=212654688, dim=768, dtype="F16", tensor="gpt_neox.embed_in.weight", rows=50304, tok_prefix="Ġ"),
    dict(key="tinyllama_11b", label="TinyLlama-1.1B", repo="TinyLlama/TinyLlama-1.1B-Chat-v1.0", rev="fe8a4ea1ffedaf415f4da2f062534de366a451e6", family="Llama", params=1100048384, dim=2048, dtype="BF16", tensor="model.embed_tokens.weight", rows=32000, tok_prefix="▁"),
]
MODEL_BY_KEY = {m["key"]: m for m in MODELS}


def canonical_json_sha256(obj: dict) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def mean_ci95(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    half = T_CRIT_DF4 * sd / math.sqrt(max(1, len(arr)))
    return {"mean": round(m, 4), "std": round(sd, 4), "low": round(max(0.0, m - half), 4), "high": round(min(100.0, m + half), 4), "values": [round(float(v), 4) for v in vals]}


def mean_ci95_unbounded(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    half = T_CRIT_DF4 * sd / math.sqrt(max(1, len(arr)))
    return {"mean": round(m, 4), "std": round(sd, 4), "low": round(m - half, 4), "high": round(m + half, 4), "values": [round(float(v), 4) for v in vals]}


# ---------------------------------------------------------------------------
# Pinned downloads (only used when --cache-dir is empty)
# ---------------------------------------------------------------------------

def fetch_range(url: str, start: int, end: int, chunk: int = 8 * 1024 * 1024) -> bytes:
    out = bytearray()
    pos = start
    while pos <= end:
        nxt = min(pos + chunk - 1, end)
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={pos}-{nxt}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) != nxt - pos + 1:
                    raise IOError(f"short read {len(data)} != {nxt - pos + 1}")
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        out.extend(data)
        pos = nxt + 1
    return bytes(out)


def ensure_cache(cache_dir: Path, need_embeddings: bool = True) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for m in MODELS:
        tok_path = cache_dir / f"{m['key']}.tokenizer.json"
        if not tok_path.exists():
            url = f"https://huggingface.co/{m['repo']}/resolve/{m['rev']}/tokenizer.json"
            tok_path.write_bytes(urllib.request.urlopen(url, timeout=120).read())
        npy_path = cache_dir / f"{m['key']}_emb_f32.npy"
        if npy_path.exists() or not need_embeddings:
            continue
        url = f"https://huggingface.co/{m['repo']}/resolve/{m['rev']}/model.safetensors"
        prefix = fetch_range(url, 0, 262143, chunk=262144)
        hlen = struct.unpack("<Q", prefix[:8])[0]
        if 8 + hlen > len(prefix):
            prefix = fetch_range(url, 0, 8 + hlen - 1, chunk=8 + hlen)
        hdr = json.loads(prefix[8 : 8 + hlen])
        meta = hdr[m["tensor"]]
        shape, dtype = meta["shape"], meta["dtype"]
        assert dtype == m["dtype"] and shape[1] == m["dim"] and shape[0] >= m["rows"], (m["key"], shape, dtype)
        elemsize = {"F32": 4, "F16": 2, "BF16": 2}[dtype]
        nbytes = shape[1] * m["rows"] * elemsize
        abs_start = 8 + hlen + meta["data_offsets"][0]
        print(f"[fetch] {m['key']}: {nbytes / 1e6:.1f} MB", flush=True)
        raw = fetch_range(url, abs_start, abs_start + nbytes - 1)
        if dtype == "BF16":
            arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(m["rows"], shape[1]).copy()
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(m["rows"], shape[1])
        else:
            arr = np.frombuffer(raw, dtype="<f4").reshape(m["rows"], shape[1]).copy()
        np.save(npy_path, arr)


# ---------------------------------------------------------------------------
# Shared word bank + frozen split
# ---------------------------------------------------------------------------

def shared_bank(cache_dir: Path) -> Tuple[List[str], Dict[str, List[int]]]:
    per_model: Dict[str, Dict[str, int]] = {}
    for m in MODELS:
        vocab = json.loads((cache_dir / f"{m['key']}.tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
        pref = m["tok_prefix"]
        row_limit = m["rows"]
        bank = {}
        for tok, tid in vocab.items():
            if not tok.startswith(pref):
                continue
            word = tok[len(pref):]
            if len(word) >= 4 and word.isascii() and word.isalpha() and tid < row_limit:
                bank[word] = int(tid)
        per_model[m["key"]] = bank
    common = set.intersection(*[set(bank) for bank in per_model.values()])
    words = sorted(common, key=lambda w: (per_model["qwen25_05b"][w], w))
    ids = {m["key"]: [per_model[m["key"]][w] for w in words] for m in MODELS}
    return words, ids


def load_or_freeze_split(cache_dir: Path, words: List[str], ids: Dict[str, List[int]]) -> Tuple[dict, str, np.ndarray, np.ndarray]:
    path = SPLITS_DIR / "bridge_8model_v1.json"
    n = len(words)
    if path.exists():
        split_obj = json.loads(path.read_text(encoding="utf-8"))
        assert split_obj["split_id"] == SPLIT_ID and split_obj["total_shared_vocab"] == n, (split_obj.get("split_id"), split_obj.get("total_shared_vocab"), n)
        held_words = [x["word"] for x in split_obj["heldout_words"]]
        word_to_idx = {w: i for i, w in enumerate(words)}
        test_ids = np.array([word_to_idx[w] for w in held_words], dtype=np.int64)
    else:
        rng = np.random.default_rng(SPLIT_SEED)
        perm = rng.permutation(n)
        test_ids = np.sort(perm[n - HELDOUT_N:])
        train_count = n - HELDOUT_N
        split_obj = {
            "schema": 1,
            "split_id": SPLIT_ID,
            "claim": "C23",
            "task_family": "cross-family-bridge-matrix",
            "source": "song-nguyet.github.io/bench/run_t06_cross_family_matrix.py",
            "seed": SPLIT_SEED,
            "total_shared_vocab": n,
            "train_count": train_count,
            "heldout_count": HELDOUT_N,
            "selection": "Intersection of leading-space single-token ASCII alphabetic words (length >= 4) across all 8 tokenizers; sorted by Qwen2.5-0.5B token id; last 400 entries of a seeded permutation are held out.",
            "frozen_on": "2026-12-17",
            "frozen_before": "no tuning on these 400 held-out words",
            "models": [{"key": m["key"], "repo": m["repo"], "revision": m["rev"], "family": m["family"], "hidden_dim": m["dim"], "prefix": m["tok_prefix"]} for m in MODELS],
            "heldout_words": [
                {
                    "rank_in_split": int(k),
                    "word": words[int(i)],
                    "token_ids": {m["key"]: ids[m["key"]][int(i)] for m in MODELS},
                }
                for k, i in enumerate(test_ids)
            ],
        }
        path.write_text(json.dumps(split_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        recompute_sha256sums()
    all_ids = set(range(n))
    train_ids = np.array(sorted(all_ids - set(int(i) for i in test_ids)), dtype=np.int64)
    return split_obj, canonical_json_sha256(split_obj), train_ids, test_ids


def recompute_sha256sums() -> None:
    lines = []
    for sp in sorted(SPLITS_DIR.glob("*.json")):
        data = json.loads(sp.read_text(encoding="utf-8"))
        lines.append(f"{canonical_json_sha256(data)}  {sp.name}")
    (SPLITS_DIR / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_vectors(cache_dir: Path, ids: Dict[str, List[int]]) -> Dict[str, np.ndarray]:
    vectors = {}
    for m in MODELS:
        key = m["key"]
        arr = np.load(cache_dir / f"{key}_emb_f32.npy", mmap_mode="r")
        assert arr.shape[1] == m["dim"], (key, arr.shape, m["dim"])
        x = np.asarray(arr[np.asarray(ids[key], dtype=np.int64)], dtype=np.float64)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        vectors[key] = x.astype(np.float32)
    return vectors


# ---------------------------------------------------------------------------
# Linear-algebra / metric helpers
# ---------------------------------------------------------------------------

def unit_rows(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=True)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    return x


def orth_procrustes(x_src: np.ndarray, x_tgt: np.ndarray) -> np.ndarray:
    """Strict SVD Orthogonal Procrustes: W = U V^T from SVD(X_src^T X_tgt)."""
    u, _, vt = np.linalg.svd(x_src.T.astype(np.float32) @ x_tgt.astype(np.float32), full_matrices=False)
    return (u @ vt).astype(np.float32)


def eval_retrieval(pred: np.ndarray, bank: np.ndarray, gold: np.ndarray) -> Tuple[float, float, float, float]:
    sims = pred @ bank.T
    top5 = np.argpartition(-sims, min(5, sims.shape[1] - 1), axis=1)[:, :5]
    top10 = np.argpartition(-sims, min(10, sims.shape[1] - 1), axis=1)[:, :10]
    top1 = np.argmax(sims, axis=1)
    top1_acc = float(np.mean(top1 == gold)) * 100.0
    top5_acc = float(np.mean(np.any(top5 == gold[:, None], axis=1))) * 100.0
    top10_acc = float(np.mean(np.any(top10 == gold[:, None], axis=1))) * 100.0
    cos = float(np.mean(np.sum(pred * bank[gold], axis=1)))
    return top1_acc, top5_acc, top10_acc, cos


def raw_transfer(src: np.ndarray, dim_tgt: int) -> np.ndarray:
    d = min(src.shape[1], dim_tgt)
    out = np.zeros((src.shape[0], dim_tgt), dtype=np.float32)
    out[:, :d] = src[:, :d]
    return unit_rows(out)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_matrix(vectors: Dict[str, np.ndarray], train_ids: np.ndarray, test_ids: np.ndarray) -> dict:
    keys = [m["key"] for m in MODELS]
    test_gold = np.arange(len(test_ids), dtype=np.int64)
    subsets = {}
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        subsets[sd] = np.sort(rng.choice(train_ids, size=TRAIN_SUBSET, replace=False))

    pairs: List[dict] = []
    latencies: List[float] = []
    t_start = time.time()
    for s in keys:
        for t in keys:
            if s == t:
                continue
            ds, dt = vectors[s].shape[1], vectors[t].shape[1]
            src_te = vectors[s][test_ids]
            tgt_te = vectors[t][test_ids]
            tgt_full = vectors[t]
            # B1 raw transfer/truncation control (deterministic)
            raw_pred = raw_transfer(src_te, dt)
            b1_t1, b1_t5, b1_t10, b1_cos = eval_retrieval(raw_pred, tgt_te, test_gold)
            b1_ft1, b1_ft5, b1_ft10, _ = eval_retrieval(raw_pred, tgt_full, test_ids)
            seed_rows = []
            for sd in SEEDS:
                sub = subsets[sd]
                w = orth_procrustes(vectors[s][sub], vectors[t][sub])
                t0 = time.perf_counter()
                pred = unit_rows(src_te @ w)
                t1, t5, t10, cos = eval_retrieval(pred, tgt_te, test_gold)
                latencies.append((time.perf_counter() - t0) * 1000.0 / len(test_ids))
                ft1, ft5, ft10, _ = eval_retrieval(pred, tgt_full, test_ids)
                seed_rows.append({"seed": sd, "heldout_top1_pct": round(t1, 4), "heldout_top5_pct": round(t5, 4), "heldout_top10_pct": round(t10, 4), "full_bank_top1_pct": round(ft1, 4), "full_bank_top5_pct": round(ft5, 4), "full_bank_top10_pct": round(ft10, 4), "cosine": round(cos, 5)})
            pairs.append({
                "source": s,
                "target": t,
                "source_family": MODEL_BY_KEY[s]["family"],
                "target_family": MODEL_BY_KEY[t]["family"],
                "same_family": MODEL_BY_KEY[s]["family"] == MODEL_BY_KEY[t]["family"],
                "source_dim": ds,
                "target_dim": dt,
                "seed_rows": seed_rows,
                "heldout_top1": mean_ci95([r["heldout_top1_pct"] for r in seed_rows]),
                "heldout_top5": mean_ci95([r["heldout_top5_pct"] for r in seed_rows]),
                "heldout_top10": mean_ci95([r["heldout_top10_pct"] for r in seed_rows]),
                "full_bank_top1": mean_ci95([r["full_bank_top1_pct"] for r in seed_rows]),
                "full_bank_top5": mean_ci95([r["full_bank_top5_pct"] for r in seed_rows]),
                "full_bank_top10": mean_ci95([r["full_bank_top10_pct"] for r in seed_rows]),
                "cosine": mean_ci95_unbounded([r["cosine"] for r in seed_rows]),
                "B1_raw": {
                    "heldout_top1_pct": round(b1_t1, 4),
                    "heldout_top5_pct": round(b1_t5, 4),
                    "heldout_top10_pct": round(b1_t10, 4),
                    "full_bank_top1_pct": round(b1_ft1, 4),
                    "full_bank_top5_pct": round(b1_ft5, 4),
                    "full_bank_top10_pct": round(b1_ft10, 4),
                    "cosine": round(b1_cos, 5),
                },
            })
            last = pairs[-1]
            print(f"[pair {len(pairs):02d}/56] {s:12s}->{t:12s} heldout Top-1 {last['heldout_top1']['mean']:.2f}% (B1 {b1_t1:.2f}%) full {last['full_bank_top1']['mean']:.2f}%", flush=True)

    def aggregate(metric: str, subset: List[dict]) -> dict:
        per_seed = []
        for i in range(len(SEEDS)):
            per_seed.append(float(np.mean([p[metric]["values"][i] for p in subset])))
        return mean_ci95(per_seed)

    def aggregate_unbounded(metric: str, subset: List[dict]) -> dict:
        per_seed = []
        for i in range(len(SEEDS)):
            per_seed.append(float(np.mean([p[metric]["values"][i] for p in subset])))
        return mean_ci95_unbounded(per_seed)

    def block(subset: List[dict]) -> dict:
        out = {
            "n_directed_pairs": len(subset),
            "heldout_top1": aggregate("heldout_top1", subset),
            "heldout_top5": aggregate("heldout_top5", subset),
            "heldout_top10": aggregate("heldout_top10", subset),
            "full_bank_top1": aggregate("full_bank_top1", subset),
            "full_bank_top5": aggregate("full_bank_top5", subset),
            "full_bank_top10": aggregate("full_bank_top10", subset),
            "cosine": aggregate_unbounded("cosine", subset),
        }
        for k in ["heldout_top1_pct", "heldout_top5_pct", "heldout_top10_pct", "full_bank_top1_pct", "full_bank_top5_pct", "full_bank_top10_pct", "cosine"]:
            vals = [p["B1_raw"][k] for p in subset]
            out.setdefault("B1_raw_pair_mean", {})[k] = round(float(np.mean(vals)), 4)
            out.setdefault("B1_raw_pair_range", {})[k] = [round(float(np.min(vals)), 4), round(float(np.max(vals)), 4)]
        return out

    same = [p for p in pairs if p["same_family"]]
    cross = [p for p in pairs if not p["same_family"]]
    all_block = block(pairs)
    same_block = block(same)
    cross_block = block(cross)
    per_pool = []
    seed_level = [p["heldout_top1"]["values"] for p in pairs]
    for i, sd in enumerate(SEEDS):
        vals = [row[i] for row in seed_level]
        per_pool.append({
            "seed": sd,
            "train_subset_size": TRAIN_SUBSET,
            "train_subset_sha256": hashlib.sha256(np.asarray(subsets[sd], dtype=np.int64).tobytes()).hexdigest(),
            "heldout_top1_macro_all_pairs_pct": round(float(np.mean(vals)), 4),
            "heldout_top1_macro_same_family_pct": round(float(np.mean([p["heldout_top1"]["values"][i] for p in same])), 4),
            "heldout_top1_macro_cross_family_pct": round(float(np.mean([p["heldout_top1"]["values"][i] for p in cross])), 4),
        })
    wins = [sum(1 for p in pairs if p["heldout_top1"]["mean"] >= t) for t in (90.0, 80.0, 50.0)]
    return {
        "split_id": SPLIT_ID,
        "bank_size": len(vectors[keys[0]]),
        "heldout_size": len(test_ids),
        "train_pool_size": len(train_ids),
        "train_subset_size": TRAIN_SUBSET,
        "seeds": SEEDS,
        "n_models": len(keys),
        "n_families": len(set(m["family"] for m in MODELS)),
        "n_directed_pairs": len(pairs),
        "n_same_family_pairs": len(same),
        "n_cross_family_pairs": len(cross),
        "aggregate": {"all_pairs": all_block, "same_family": same_block, "cross_family": cross_block},
        "per_seed_macro": per_pool,
        "pairs_above_threshold_out_of_56": {"ge_90_pct": wins[0], "ge_80_pct": wins[1], "ge_50_pct": wins[2]},
        "latency_ms_per_word_heldout400_retrieval": round(float(np.mean(latencies)), 4),
        "wall_time_s": round(time.time() - t_start, 1),
        "pairs": pairs,
    }


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------

def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/system/fonts/DroidSans-Bold.ttf" if bold else "/system/fonts/DroidSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_chart(report: dict, out_png: Path) -> None:
    mtx = report.get("matrix", report)
    keys = [m["key"] for m in MODELS]
    labels = [f"{m['label']} ({m['dim']}D)" for m in MODELS]
    fams = [m["family"] for m in MODELS]
    pair_map = {(p["source"], p["target"]): p for p in mtx["pairs"]}
    W, H = 1660, 1150
    img = Image.new("RGB", (W, H), (10, 14, 24))
    d = ImageDraw.Draw(img)
    f_title = load_font(30, True)
    f_sub = load_font(17)
    f_h = load_font(19, True)
    f_lab = load_font(17, True)
    f_fam = load_font(13)
    f_val = load_font(17, True)
    f_small = load_font(14)

    d.text((44, 24), "T06 — Cross-family bridge matrix: 8 models, 5 model families (C23)", fill=(241, 245, 249), font=f_title)
    d.text((44, 68), "Strict SVD Orthogonal Procrustes, 2,048 train words/seed × 5 seeds; cell = full-bank Top-1 (400 held-out queries vs 3,798 targets); below: held-out-bank Top-1.", fill=(148, 163, 184), font=f_sub)
    d.text((44, 96), f"Pre-registered split {mtx['split_id']} · bank {mtx['bank_size']} words · public comment thread: Issue #2 · external reproductions: 0", fill=(100, 116, 139), font=f_small)

    grid_x, grid_y, cell = 300, 198, 108
    fam_color = {"Qwen2.5": (56, 189, 248), "GPT-2": (167, 139, 250), "SmolLM2": (52, 211, 153), "Pythia": (251, 191, 36), "Llama": (244, 114, 182)}

    # Column headers
    for j, (lab, fam) in enumerate(zip(labels, fams)):
        cx = grid_x + j * cell + cell // 2
        words = lab.split(" ")
        d.text((cx, grid_y - 46), words[0], fill=(226, 232, 240), font=f_small, anchor="ma")
        d.text((cx, grid_y - 27), " ".join(words[1:]), fill=(148, 163, 184), font=f_small, anchor="ma")
    d.text((grid_x + 4 * cell, grid_y - 78), "TARGET MODEL", fill=(100, 116, 139), font=f_small)
    # Row headers (right aligned)
    for i, (lab, fam) in enumerate(zip(labels, fams)):
        cy = grid_y + i * cell + cell // 2
        d.rectangle([44, cy - 18, 51, cy + 18], fill=fam_color[fam])
        d.text((62, cy - 19), lab, fill=(226, 232, 240), font=f_lab)
        d.text((62, cy + 2), fam, fill=fam_color[fam], font=f_fam)
    # Left rotated-ish label omitted; add simple caption
    d.text((44, grid_y - 78), "SOURCE MODEL", fill=(100, 116, 139), font=f_small)

    def color_for(v: float) -> Tuple[int, int, int]:
        t = max(0.0, min(1.0, v / 100.0))
        # dark slate -> teal -> green
        r = int(30 + (52 - 30) * min(1.0, t * 2) + (16 - 52) * max(0.0, t * 2 - 1))
        g = int(41 + (190 - 41) * min(1.0, t * 2) + (185 - 190) * max(0.0, t * 2 - 1))
        b = int(59 + (150 - 59) * min(1.0, t * 2) + (129 - 150) * max(0.0, t * 2 - 1))
        return r, g, b

    for i, s in enumerate(keys):
        for j, t in enumerate(keys):
            x0, y0 = grid_x + j * cell, grid_y + i * cell
            if s == t:
                d.rectangle([x0 + 1, y0 + 1, x0 + cell - 2, y0 + cell - 2], fill=(20, 27, 42), outline=(34, 45, 66))
                d.text((x0 + cell // 2, y0 + cell // 2), "—", fill=(71, 85, 105), font=f_val, anchor="mm")
                continue
            p = pair_map[(s, t)]
            fb = p["full_bank_top1"]["mean"]
            v = p["heldout_top1"]["mean"]
            c = color_for(fb)
            outline = (241, 245, 249) if p["same_family"] else (30, 41, 59)
            width = 3 if p["same_family"] else 1
            d.rectangle([x0 + 1, y0 + 1, x0 + cell - 2, y0 + cell - 2], fill=c, outline=outline, width=width)
            d.text((x0 + cell // 2, y0 + cell // 2 - 12), f"{fb:.1f}", fill=(241, 245, 249) if fb < 55 else (8, 22, 18), font=f_val, anchor="mm")
            d.text((x0 + cell // 2, y0 + cell // 2 + 17), f"held {v:.1f}", fill=(226, 232, 240) if fb < 55 else (8, 22, 18), font=f_small, anchor="mm")

    # Legend
    lx, ly = grid_x + 4 * cell + 24, grid_y + 6
    d.text((grid_x, grid_y + 8 * cell + 22), "White border = same model family (6 directed pairs). Cell: full-bank Top-1 (%); below: held-out-bank Top-1 (%). Values are 5-seed means.", fill=(148, 163, 184), font=f_small)

    # Right panel summary
    px = grid_x + 8 * cell + 38
    py = grid_y
    d.text((px, py - 30), "Macro summary (56 pairs)", fill=(226, 232, 240), font=f_h)
    agg = mtx["aggregate"]
    rows = [
        ("B2 all pairs", agg["all_pairs"]["heldout_top1"], (52, 211, 153)),
        ("B2 same family (6)", agg["same_family"]["heldout_top1"], (56, 189, 248)),
        ("B2 cross family (50)", agg["cross_family"]["heldout_top1"], (167, 139, 250)),
        ("B2 full bank (all)", agg["all_pairs"]["full_bank_top1"], (34, 197, 94)),
        ("B1 raw held-out", {"mean": agg["all_pairs"]["B1_raw_pair_mean"]["heldout_top1_pct"], "low": None, "high": None}, (248, 113, 113)),
        ("B1 raw full bank", {"mean": agg["all_pairs"]["B1_raw_pair_mean"]["full_bank_top1_pct"], "low": None, "high": None}, (239, 68, 68)),
    ]
    y = py + 8
    bar_x, bar_w = px + 150, 128
    for name, stat, color in rows:
        m = stat["mean"]
        d.text((px, y), name, fill=(203, 213, 225), font=f_small)
        d.rectangle([bar_x, y + 2, bar_x + bar_w, y + 18], fill=(24, 33, 52))
        d.rectangle([bar_x, y + 2, bar_x + int(bar_w * m / 100.0), y + 18], fill=color)
        d.text((bar_x + bar_w + 8, y), f"{m:.1f}%", fill=(241, 245, 249), font=f_small)
        if stat.get("low") is not None and stat.get("high") is not None:
            d.text((bar_x, y + 24), f"95% CI [{stat['low']:.1f}, {stat['high']:.1f}]", fill=(100, 116, 139), font=f_fam)
        y += 62
    # extra facts
    y += 6
    d.text((px, y), "Top-1 by family pair (held-out, 5-seed mean)", fill=(226, 232, 240), font=f_lab)
    y += 30
    fam_order = ["Qwen2.5", "GPT-2", "SmolLM2", "Pythia", "Llama"]
    # average heldout top1 for each family as source and target
    for fam in fam_order:
        src_vals = [p["heldout_top1"]["mean"] for p in mtx["pairs"] if p["source_family"] == fam]
        tgt_vals = [p["heldout_top1"]["mean"] for p in mtx["pairs"] if p["target_family"] == fam]
        d.rectangle([px, y + 5, px + 9, y + 15], fill=fam_color[fam])
        d.text((px + 16, y), f"{fam:9s} src {np.mean(src_vals):5.1f}%  tgt {np.mean(tgt_vals):5.1f}%", fill=(203, 213, 225), font=f_small)
        y += 27
    y += 12
    d.text((px, y), "B3 text: not applicable (surface lookup is trivially 100%).", fill=(148, 163, 184), font=f_small)
    d.text((px, y + 24), "Single-token lexical retrieval only; not sentence reasoning.", fill=(148, 163, 184), font=f_small)
    d.text((px, y + 48), f"Bank {mtx['bank_size']} words · seeds {SEEDS[0]}..{SEEDS[-1]} · train {mtx['train_subset_size']}/seed", fill=(100, 116, 139), font=f_small)
    d.text((px, y + 72), f"Author-run, self-reported. External reproductions: 0.", fill=(100, 116, 139), font=f_small)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default=os.environ.get("NEURALESE_BRIDGE8_CACHE", str(Path(tempfile.gettempdir()) / "neuralese_bridge8_cache")))
    parser.add_argument("--out-report", default=str(BENCH_DIR / "t06_bridge_matrix_report.json"))
    parser.add_argument("--out-chart", default=str(ASSETS_DIR / "t06_cross_family_bridge_matrix.png"))
    parser.add_argument("--split-only", action="store_true")
    parser.add_argument("--skip-chart", action="store_true")
    args = parser.parse_args()
    cache_dir = Path(args.cache_dir)
    ensure_cache(cache_dir, need_embeddings=not args.split_only)
    words, ids = shared_bank(cache_dir)
    print(f"[bank] {len(words)} shared single-token words across {len(MODELS)} models / {len(set(m['family'] for m in MODELS))} families", flush=True)
    split_obj, split_sha, train_ids, test_ids = load_or_freeze_split(cache_dir, words, ids)
    print(f"[split] {SPLIT_ID} train={len(train_ids)} heldout={len(test_ids)} sha256={split_sha}", flush=True)
    if args.split_only:
        return 0
    vectors = load_vectors(cache_dir, ids)
    matrix = run_matrix(vectors, train_ids, test_ids)
    report = {
        "schema": "neuralese-t06-bridge-matrix-report/1.0",
        "claim": "C23",
        "task_id": "T06",
        "date": "2026-12-17",
        "split_id": SPLIT_ID,
        "split_sha256": split_sha,
        "command": "python3 bench/run_t06_cross_family_matrix.py --cache-dir <pinned cache>",
        "models": [
            {"key": m["key"], "label": m["label"], "repo": m["repo"], "revision": m["rev"], "family": m["family"], "params": m["params"], "hidden_dim": m["dim"], "embedding_dtype": m["dtype"], "embedding_tensor": m["tensor"], "tokenizer_prefix": m["tok_prefix"], "rows_used": m["rows"]}
            for m in MODELS
        ],
        "protocol": {
            "alignment": "strict SVD Orthogonal Procrustes W = U V^T from SVD(X_src^T X_tgt), unit-normalized embeddings",
            "train_pool_size": len(train_ids),
            "train_subset_size": TRAIN_SUBSET,
            "seeds": SEEDS,
            "heldout_size": len(test_ids),
            "bank_size": len(words),
            "retrieval": "nearest neighbour by inner product; Top-1/Top-5/Top-10 against the 400-word held-out bank and the full shared bank",
            "B1_raw": "source embedding truncated or zero-padded to target dimension, unit-normalized, no training",
            "B3_text": "not applicable: surface word identity is trivially 100% lookup",
        },
        "environment": {"os": f"{platform.system()} {platform.release()}", "machine": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "matrix": matrix,
    }
    out_report = Path(args.out_report)
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[report] {out_report} ({out_report.stat().st_size} bytes) sha256={hashlib.sha256(out_report.read_bytes()).hexdigest()}", flush=True)
    if not args.skip_chart:
        out_chart = Path(args.out_chart)
        render_chart(report, out_chart)
        print(f"[chart] {out_chart} ({out_chart.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
