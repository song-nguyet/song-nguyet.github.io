#!/usr/bin/env python3
"""Extract & cache dynamically byte-span-aligned zero-dict neutral maps
`Pythia-70M L{4,5} -> SmolLM2-135M L{18,24}` for CAUSAL-RELAY-29 (C52).

Reuses pinned `EleutherAI/pythia-70m` @ `a39f36b100fe8a5377810d56c3f4789b9c53ac42`
(`$TMPDIR/pythia_70m/`), cached `SmolLM2-135M`, cached `CR27` `tail4` features,
cached `CR23` `SmolLM2 L{18,24}` receiver bounds, and cached `CR08` `Qwen2.5 L16`
receiver bounds. Zero Qwen streaming needed!

PARITY DISCLOSURE: `pytorch_reference_parity_verified: false` (PyTorch/Transformers/
Safetensors absent on Android Termux; pinned manifest written to
`bench/dev/pythia70m_checkpoint_manifest.json` for external parity run).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
from extract_causal_relay27_pythia import PYTHIA_DIR, PYTHIA_REV, PYTHIA_SHAS, _byte_spans  # noqa: E402
from full_30layer_latent_cot_benchmark import (  # noqa: E402
    ExactBPETokenizer,
    SmolLM2Full30LayerEngine,
    ensure_cached,
)
from gpt_neox_streaming import Pythia70MEngine  # noqa: E402
from run_causal_relay02 import TMP_ROOT  # noqa: E402
from run_causal_relay06_residual_stitch import EXPECTED_NEUTRAL_SHA  # noqa: E402
from run_causal_relay_audit import forward_hooked  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_29_cache"
SRC_LAYERS = (4, 5)
DST_LAYERS = (18, 24)


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for fn, exp_sha in PYTHIA_SHAS.items():
        fp = PYTHIA_DIR / fn
        assert fp.is_file(), f"Missing {fp}"
        assert file_sha256(fp) == exp_sha, f"SHA mismatch for {fn}"

    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA

    p_tok = ExactBPETokenizer(str(PYTHIA_DIR / "tokenizer.json"))
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))

    align_rows: List[Tuple[dict, List[int], List[int], List[Tuple[int, int]]]] = []
    n_fit = n_val = 0
    for r in neu["sentences"]:
        pi, ps = _byte_spans(p_tok, r["text"])
        si, ss = _byte_spans(s_tok, r["text"])
        assert len(si) == r["s_len"], r["id"]
        p_map = {sp: j for j, sp in enumerate(ps) if j > 0}
        pairs = [(i, p_map[sp]) for i, sp in enumerate(ss) if i > 0 and sp in p_map]
        align_rows.append((r, si, pi, pairs))
        if r["split"] == "fit":
            n_fit += len(pairs)
        else:
            n_val += len(pairs)
    print(f"[CR29 extract] Byte-exact SmolLM2<->Pythia alignments: fit={n_fit}, val={n_val}", flush=True)

    # 1. Pythia-70M L{4,5} over 128 neutral sentences
    print("[CR29 extract 1/3] Pythia-70M L{4,5} neutral...", flush=True)
    p_eng = Pythia70MEngine(PYTHIA_DIR, max_sequence_length=512, release_mmap=True)
    pf_rows: Dict[int, List[np.ndarray]] = {L: [] for L in SRC_LAYERS}
    pv_rows: Dict[int, List[np.ndarray]] = {L: [] for L in SRC_LAYERS}
    for r, _si, pi, pairs in align_rows:
        caps, _ = p_eng.forward(pi, capture_layers=SRC_LAYERS, capture_all_positions=True)
        dst = pf_rows if r["split"] == "fit" else pv_rows
        for _sp, pp in pairs:
            for L in SRC_LAYERS:
                dst[L].append(caps[L][int(pp)])
    del p_eng
    gc.collect()

    # 2. SmolLM2-135M L{18,24} over 128 neutral sentences
    print("[CR29 extract 2/3] SmolLM2-135M L{18,24} neutral...", flush=True)
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    sf_rows: Dict[int, List[np.ndarray]] = {L: [] for L in DST_LAYERS}
    sv_rows: Dict[int, List[np.ndarray]] = {L: [] for L in DST_LAYERS}
    for r, si, _pi, pairs in align_rows:
        _, _, bnds = forward_hooked(s_eng, s_eng.embed_tokens[si].astype(np.float32), capture_boundaries=True)
        dst = sf_rows if r["split"] == "fit" else sv_rows
        for sp, _pp in pairs:
            for L in DST_LAYERS:
                dst[L].append(bnds[L][int(sp)])
    del s_eng
    gc.collect()

    # 3. Fit P4->S18, P4->S24, P5->S24 maps
    print("[CR29 extract 3/3] Fitting Pythia L{4,5} -> SmolLM2 L{18,24} neutral maps...", flush=True)
    out_npz: Dict[str, np.ndarray] = {}
    maps_meta: Dict[str, dict] = {}
    for sL, dL in ((4, 18), (4, 24), (5, 24)):
        Pf = np.stack(pf_rows[sL], axis=0).astype(np.float64)
        Pv = np.stack(pv_rows[sL], axis=0).astype(np.float64)
        Sf = np.stack(sf_rows[dL], axis=0).astype(np.float64)
        Sv = np.stack(sv_rows[dL], axis=0).astype(np.float64)
        arrs, m = fit_maps_for_layer(Pf, Pv, Sf, Sv, sL)
        out_npz[f"mu_P_L{sL}"] = arrs[f"mu_S_L{sL}"]
        out_npz[f"c_P_L{sL}"] = arrs[f"c_S_L{sL}"]
        out_npz[f"W_orth_P{sL}_to_S{dL}"] = arrs[f"W_orth_S{sL}"]
        out_npz[f"W_ridge_P{sL}_to_S{dL}"] = arrs[f"W_ridge_S{sL}"]
        maps_meta[f"P{sL}_to_S{dL}"] = m
        print(
            f"  P{sL}_to_S{dL}: orth R2={m['orth_val_r2_centered']:.4f} cos_c={m['orth_val_cos_centered']:.4f} | "
            f"ridge(m={m['ridge_best_mult']}) R2={m['ridge_val_r2_centered']:.4f} cos_c={m['ridge_val_cos_centered']:.4f}",
            flush=True,
        )

    out_path = CACHE_DIR / "pythia70m_to_smollm2_maps.npz"
    np.savez_compressed(out_path, **out_npz)
    meta = {
        "pythia_repo": "EleutherAI/pythia-70m",
        "pythia_revision": PYTHIA_REV,
        "pythia_sha256": PYTHIA_SHAS,
        "pytorch_reference_parity_verified": False,
        "parity_disclosure": "PyTorch/Transformers/Safetensors absent on Android Termux; pinned manifest at bench/dev/pythia70m_checkpoint_manifest.json.",
        "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "n_fit_aligned_pairs": n_fit,
        "n_val_aligned_pairs": n_val,
        "maps": maps_meta,
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR29 extract] Done in {meta['extract_seconds']:.1f}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
