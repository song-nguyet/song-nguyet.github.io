#!/usr/bin/env python3
"""Build and run a real-model development-only Relay Atlas pilot on the frozen neutral corpus.

Uses only cached Qwen2.5-0.5B (BF16 layer-streaming) and SmolLM2-135M (pure NumPy) checkpoints
over `bench/splits/relay_neutral_align_v1.json` (1,424 fit / 204 val aligned pairs). Extracts
fresh layer activations, writes per-cell fit/val `.npz` blocks, and invokes
`bench/relay_atlas_core.py` to emit a `neuralese-big-bet-result-v1` envelope.

Development-only: no task/receiver logP evaluation, no hidden split, no confirmatory claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
HUB_ROOT = BENCH_DIR.parent
SPLITS_DIR = BENCH_DIR / "splits"
_SAFE_PAIR_KEY = re.compile(r"^[A-Za-z0-9_-]+$")

if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import relay_atlas_core as core
    from .causal_relay_stats import canonical_json_sha256, write_strict_json
except ImportError:  # executed as a script
    import relay_atlas_core as core  # type: ignore
    from causal_relay_stats import canonical_json_sha256, write_strict_json  # type: ignore


def _sibling_repo(env_var: str, name: str, url: str) -> Path:
    raw = os.environ.get(env_var)
    repo = Path(raw).expanduser().resolve() if raw else BENCH_DIR.parents[1] / name
    if not repo.is_dir():
        raise FileNotFoundError(
            f"Missing sibling repo '{name}' at {repo}. Clone {url} or set {env_var}=/path/to/{name}."
        )
    return repo


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_ridge_mult(
    fit_source: Any,
    fit_target: Any,
    *,
    ridge_grid: Sequence[float] = core.RIDGE_MULT_GRID,
    inner_fraction: float = 0.2,
) -> float:
    """Select ridge_mult on an inner split of the fit block only (never the split val block)."""
    src = np.asarray(fit_source, dtype=np.float64)
    tgt = np.asarray(fit_target, dtype=np.float64)
    if src.ndim != 2 or tgt.ndim != 2:
        raise ValueError("fit_source/fit_target must be 2D")
    if src.shape[0] != tgt.shape[0]:
        raise ValueError("fit_source/fit_target row mismatch")
    if not np.all(np.isfinite(src)) or not np.all(np.isfinite(tgt)):
        raise ValueError("fit_source/fit_target contains non-finite values")
    if isinstance(inner_fraction, bool) or not isinstance(inner_fraction, (int, float)):
        raise ValueError("inner_fraction must be a number in (0, 1)")
    frac = float(inner_fraction)
    if not (0.0 < frac < 1.0):
        raise ValueError("inner_fraction must be in (0, 1)")
    n = int(src.shape[0])
    inner_n = max(2, int(round(n * frac)))
    train_n = n - inner_n
    if train_n < 2 or inner_n < 2:
        raise ValueError("need at least 2 inner-train rows and 2 inner-validation rows")
    fit = core.fit_atlas_map(
        "ridge",
        src[:train_n],
        tgt[:train_n],
        val_source=src[train_n:],
        val_target=tgt[train_n:],
        ridge_grid=ridge_grid,
    )
    chosen = fit.metadata.get("ridge_mult")
    if chosen is None:
        raise RuntimeError("ridge inner selection did not record ridge_mult")
    return float(chosen)


def build_payload(
    pair_specs: Sequence[Mapping[str, Any]],
    *,
    split_id: str,
    source_commit: str,
    model_manifest: Any,
    seeds: Sequence[int],
    map_classes: Sequence[str],
    ridge_grid: Sequence[float],
    out_dir: Path,
    artifacts: Sequence[str] | None = None,
) -> Dict[str, Any]:
    """Write per-cell npz arrays under `out_dir/cells` and return the atlas dev-input payload."""
    out_dir = Path(out_dir)
    cells_dir = out_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    payload_pairs: List[Dict[str, Any]] = []
    for spec in pair_specs:
        pair_key = spec.get("pair_key")
        if not isinstance(pair_key, str) or not _SAFE_PAIR_KEY.fullmatch(pair_key):
            raise ValueError("pair_key must contain only letters, digits, underscores, or hyphens")
        sender = dict(spec["sender"])
        receiver = dict(spec["receiver"])
        for key in ("hidden_dim",):
            if not isinstance(sender.get(key), int) or isinstance(sender.get(key), bool) or sender[key] < 1:
                raise ValueError(f"sender.{key} must be a positive int")
            if not isinstance(receiver.get(key), int) or isinstance(receiver.get(key), bool) or receiver[key] < 1:
                raise ValueError(f"receiver.{key} must be a positive int")
        cells: List[Dict[str, Any]] = []
        for cell in spec["cells"]:
            src_layer = int(cell["src_layer"])
            dst_layer = int(cell["dst_layer"])
            fit_src = np.asarray(cell["fit_source"], dtype=np.float32)
            fit_tgt = np.asarray(cell["fit_target"], dtype=np.float32)
            val_src = np.asarray(cell["val_source"], dtype=np.float32)
            val_tgt = np.asarray(cell["val_target"], dtype=np.float32)
            for name, arr, dim in (
                ("fit_source", fit_src, sender["hidden_dim"]),
                ("val_source", val_src, sender["hidden_dim"]),
                ("fit_target", fit_tgt, receiver["hidden_dim"]),
                ("val_target", val_tgt, receiver["hidden_dim"]),
            ):
                if arr.ndim != 2 or arr.shape[1] != dim:
                    raise ValueError(f"{name} must be 2D with {dim} columns, got {arr.shape}")
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"{name} contains non-finite values")
            if fit_src.shape[0] != fit_tgt.shape[0] or val_src.shape[0] != val_tgt.shape[0]:
                raise ValueError("fit/val row counts must match between source and target")
            if fit_src.shape[0] < 2 or val_src.shape[0] < 2:
                raise ValueError("need at least 2 fit rows and 2 val rows")
            rel_path = f"cells/{pair_key}_l{src_layer}_to_l{dst_layer}.npz"
            np.savez(
                out_dir / rel_path,
                fit_source=fit_src,
                fit_target=fit_tgt,
                val_source=val_src,
                val_target=val_tgt,
            )
            cell_payload: Dict[str, Any] = {
                "src_layer": src_layer,
                "dst_layer": dst_layer,
                "arrays_npz": rel_path,
            }
            fixed_ridge_mult = cell.get("ridge_mult")
            if fixed_ridge_mult is not None:
                if isinstance(fixed_ridge_mult, bool) or not isinstance(fixed_ridge_mult, (int, float)):
                    raise ValueError("cell.ridge_mult must be a finite number > 0")
                fixed_ridge_mult = float(fixed_ridge_mult)
                if not np.isfinite(fixed_ridge_mult) or fixed_ridge_mult <= 0.0:
                    raise ValueError("cell.ridge_mult must be a finite number > 0")
                cell_payload["ridge_mult"] = fixed_ridge_mult
            cells.append(cell_payload)
        payload_pairs.append({
            "pair_id": str(spec["pair_id"]),
            "direction": str(spec["direction"]),
            "sender": sender,
            "receiver": receiver,
            "cells": cells,
        })
    payload: Dict[str, Any] = {
        "schema": core.ATLAS_INPUT_SCHEMA,
        "split_id": split_id,
        "source_commit": source_commit,
        "model_manifest": model_manifest,
        "seeds": [int(s) for s in seeds],
        "map_classes": list(map_classes),
        "ridge_grid": [float(x) for x in ridge_grid],
        "pairs": payload_pairs,
    }
    if artifacts:
        payload["artifacts"] = list(artifacts)
    return payload


def extract_neutral_features(
    *,
    qwen_layers: Sequence[int] = (12, 18),
    smol_layers: Sequence[int] = (18, 24, 30),
    progress=print,
) -> Dict[str, Any]:
    """Extract fresh aligned fit/val activation blocks from cached Qwen2.5 and SmolLM2."""
    jko_py = _sibling_repo(
        "NEURALESE_JKO_DIR", "jko-neuralese", "https://github.com/song-nguyet/jko-neuralese.git"
    ) / "python"
    if str(jko_py) not in sys.path:
        sys.path.insert(0, str(jko_py))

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
        bf16_rows_to_f32,
    )
    from run_causal_relay06_residual_stitch import EXPECTED_NEUTRAL_SHA  # noqa: E402
    from run_causal_relay_audit import forward_hooked  # noqa: E402
    from run_causal_relay02 import QWEN_DIR  # noqa: E402

    t0 = time.perf_counter()
    split_path = SPLITS_DIR / "relay_neutral_align_v1.json"
    neu = json.loads(split_path.read_text(encoding="utf-8"))
    actual_sha = canonical_json_sha256(neu)
    if actual_sha != EXPECTED_NEUTRAL_SHA:
        raise RuntimeError(f"neutral split SHA mismatch: {actual_sha} != {EXPECTED_NEUTRAL_SHA}")
    sentences = neu["sentences"]
    smol_model_path = Path(ensure_cached("model.safetensors"))
    smol_tokenizer_path = Path(ensure_cached("tokenizer.json"))
    expected_files = {
        "qwen_model": (QWEN_DIR / "model.safetensors", "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"),
        "qwen_tokenizer": (QWEN_DIR / "tokenizer.json", "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
        "smol_model": (smol_model_path, "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"),
        "smol_tokenizer": (smol_tokenizer_path, "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
    }
    file_manifest: Dict[str, Dict[str, Any]] = {}
    for name, (path, expected_sha) in expected_files.items():
        actual_file_sha = file_sha256(path)
        if actual_file_sha != expected_sha:
            raise RuntimeError(f"{name} SHA-256 mismatch: {actual_file_sha} != {expected_sha}")
        file_manifest[name] = {
            "path_name": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": actual_file_sha,
        }

    smol_by_layer: Dict[int, Dict[str, List[np.ndarray]]] = {
        int(layer): {"fit": [], "val": []} for layer in smol_layers
    }
    s_tok = ExactBPETokenizer(str(smol_tokenizer_path))
    s_eng = SmolLM2Full30LayerEngine(str(smol_model_path))
    progress(f"[atlas-pilot] SmolLM2-135M neutral corpus ({len(sentences)} sentences) ...")
    for sentence in sentences:
        ids = s_tok.encode(sentence["text"])
        if len(ids) != sentence["s_len"]:
            raise RuntimeError(f"SmolLM2 token length mismatch for {sentence.get('id')!r}")
        emb = s_eng.embed_tokens[ids].astype(np.float32)
        _, _, boundaries = forward_hooked(s_eng, emb, capture_boundaries=True)
        for layer in smol_layers:
            bucket = smol_by_layer[int(layer)]
            for pair in sentence["aligned_pairs"]:
                bucket[sentence["split"]].append(
                    np.asarray(boundaries[int(layer)][int(pair[1])], dtype=np.float32)
                )
    del s_eng
    progress(f"[atlas-pilot] SmolLM2 done ({time.perf_counter() - t0:.1f}s)")

    qwen_by_layer: Dict[int, Dict[str, List[np.ndarray]]] = {
        int(layer): {"fit": [], "val": []} for layer in qwen_layers
    }
    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    seqs = [q_tok.encode(sentence["text"]) for sentence in sentences]
    for sentence, seq in zip(sentences, seqs):
        if len(seq) != sentence["q_len"]:
            raise RuntimeError(f"Qwen token length mismatch for {sentence.get('id')!r}")
    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    hdr, base_offset, raw_mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    cos, sin = _rope_tables(max(len(seq) for seq in seqs), head_dim, rope_theta)
    progress(f"[atlas-pilot] Qwen2.5-0.5B BF16 streaming through L{max(qwen_layers)} ...")
    states = [bf16_rows_to_f32(raw_mm, base_offset, emb_meta, seq) for seq in seqs]
    wanted = set(int(layer) for layer in qwen_layers)
    for layer_idx in range(max(qwen_layers)):
        lw = _load_qwen_layer(hdr, base_offset, raw_mm, layer_idx)
        states = [
            _layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps)
            for h in states
        ]
        del lw
        if (layer_idx + 1) in wanted:
            layer = layer_idx + 1
            bucket = qwen_by_layer[layer]
            for sentence, state in zip(sentences, states):
                for pair in sentence["aligned_pairs"]:
                    bucket[sentence["split"]].append(
                        np.asarray(state[int(pair[0])], dtype=np.float32)
                    )
        if (layer_idx + 1) % 6 == 0:
            progress(f"[atlas-pilot]   Qwen layer {layer_idx + 1}/{max(qwen_layers)} ({time.perf_counter() - t0:.1f}s)")

    def stack(by_layer: Mapping[int, Mapping[str, List[np.ndarray]]], side: str, layer: int) -> np.ndarray:
        rows = by_layer[int(layer)][side]
        if not rows:
            raise RuntimeError(f"no {side} rows extracted for layer {layer}")
        return np.stack(rows, axis=0)

    out = {
        "qwen": {
            int(layer): (stack(qwen_by_layer, "fit", layer), stack(qwen_by_layer, "val", layer))
            for layer in qwen_layers
        },
        "smol": {
            int(layer): (stack(smol_by_layer, "fit", layer), stack(smol_by_layer, "val", layer))
            for layer in smol_layers
        },
        "neutral_sha256": actual_sha,
        "n_fit": sum(len(s["aligned_pairs"]) for s in sentences if s["split"] == "fit"),
        "n_val": sum(len(s["aligned_pairs"]) for s in sentences if s["split"] == "val"),
        "extract_seconds": round(time.perf_counter() - t0, 2),
        "model_files": file_manifest,
    }
    return out


QWEN_MODEL = {
    "id": "Qwen/Qwen2.5-0.5B",
    "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
    "hidden_dim": 896,
    "layers": 24,
    "params": 494032768,
    "dtype": "BF16",
}
SMOL_MODEL = {
    "id": "HuggingFaceTB/SmolLM2-135M",
    "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "hidden_dim": 576,
    "layers": 30,
    "params": 136425986,
    "dtype": "BF16",
}


def run_pilot(
    *,
    out_input: Path,
    out_result: Path,
    source_commit: str,
    seeds: Sequence[int] = (7, 11, 13),
    map_classes: Sequence[str] = core.VALID_MAP_CLASSES,
    ridge_grid: Sequence[float] = core.RIDGE_MULT_GRID,
    features: Mapping[str, Any] | None = None,
    progress=print,
) -> Dict[str, Any]:
    out_input = Path(out_input)
    out_result = Path(out_result)
    out_input.parent.mkdir(parents=True, exist_ok=True)
    out_result.parent.mkdir(parents=True, exist_ok=True)
    feats = features if features is not None else extract_neutral_features(progress=progress)
    qwen = feats["qwen"]
    smol = feats["smol"]
    q_layers = sorted(qwen)
    s_layers = sorted(smol)

    pair_specs: List[Dict[str, Any]] = []
    use_nested_ridge = "ridge" in list(map_classes)
    q_to_s_cells = []
    for ql in q_layers:
        qf, qv = qwen[ql]
        for sl in s_layers:
            sf, sv = smol[sl]
            cell = {
                "src_layer": ql,
                "dst_layer": sl,
                "fit_source": qf,
                "fit_target": sf,
                "val_source": qv,
                "val_target": sv,
            }
            if use_nested_ridge:
                cell["ridge_mult"] = select_ridge_mult(qf, sf, ridge_grid=ridge_grid)
            q_to_s_cells.append(cell)
    pair_specs.append({
        "pair_key": "qwen_to_smol",
        "pair_id": "qwen25-05b->smollm2-135m",
        "direction": "qwen_to_smol",
        "sender": QWEN_MODEL,
        "receiver": SMOL_MODEL,
        "cells": q_to_s_cells,
    })
    s_to_q_cells = []
    for sl in s_layers:
        sf, sv = smol[sl]
        for ql in q_layers:
            qf, qv = qwen[ql]
            cell = {
                "src_layer": sl,
                "dst_layer": ql,
                "fit_source": sf,
                "fit_target": qf,
                "val_source": sv,
                "val_target": qv,
            }
            if use_nested_ridge:
                cell["ridge_mult"] = select_ridge_mult(sf, qf, ridge_grid=ridge_grid)
            s_to_q_cells.append(cell)
    pair_specs.append({
        "pair_key": "smol_to_qwen",
        "pair_id": "smollm2-135m->qwen25-05b",
        "direction": "smol_to_qwen",
        "sender": SMOL_MODEL,
        "receiver": QWEN_MODEL,
        "cells": s_to_q_cells,
    })
    split_id = f"relay-atlas-dev-neutral-{str(feats['neutral_sha256'])[:12]}"
    manifest = [
        {**QWEN_MODEL, "files": {
            "model": feats["model_files"]["qwen_model"],
            "tokenizer": feats["model_files"]["qwen_tokenizer"],
        }},
        {**SMOL_MODEL, "files": {
            "model": feats["model_files"]["smol_model"],
            "tokenizer": feats["model_files"]["smol_tokenizer"],
        }},
        {"id": "relay-neutral-align-v1", "revision": str(feats["neutral_sha256"]), "role": "split"},
    ]
    payload = build_payload(
        pair_specs,
        split_id=split_id,
        source_commit=source_commit,
        model_manifest=manifest,
        seeds=seeds,
        map_classes=map_classes,
        ridge_grid=ridge_grid,
        out_dir=out_input.parent,
        artifacts=[
            "bench/build_relay_atlas_dev_pilot.py",
            "bench/results/relay_atlas_dev_pilot_neutral_v1.json",
            "bench/RELAY_ATLAS_DEV_PILOT.md",
        ],
    )
    payload["pilot_meta"] = {
        "neutral_split": "bench/splits/relay_neutral_align_v1.json",
        "neutral_sha256": feats["neutral_sha256"],
        "n_fit_pairs": int(feats["n_fit"]),
        "n_val_pairs": int(feats["n_val"]),
        "extract_seconds": float(feats.get("extract_seconds", 0.0)),
        "ridge_selection": "fixed per-cell ridge_mult chosen on inner 20% of fit rows only; split validation rows untouched",
        "note": "development-only alignment pilot on fresh neutral-corpus activations; no receiver logP/observed_delta_sym",
    }
    write_strict_json(out_input, payload)
    report = core.run_atlas_sweep(payload, base_dir=out_input.parent)
    write_strict_json(out_result, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-input", type=Path, required=True)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 13])
    args = parser.parse_args(argv)
    report = run_pilot(
        out_input=args.out_input,
        out_result=args.out_result,
        source_commit=args.source_commit,
        seeds=args.seeds,
    )
    print(json.dumps({
        "out_result": str(args.out_result),
        "rows": report["metrics"]["row_count"],
        "split_sha256": report["split"]["split_sha256"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
