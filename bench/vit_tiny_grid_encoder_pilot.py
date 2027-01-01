#!/usr/bin/env python3
"""U6 pretrained ViT-Tiny visual-grid encoder feasibility pilot (development-only, v3).

Follow-up to the U6 CPU vision/video audit v2 (which found no cached pretrained vision encoder
weights): downloads the pinned tiny Vision Transformer `WinKawaks/vit-tiny-patch16-224`
(22.9 MB safetensors) into the local cache, implements pure-NumPy ViT inference (12 layers,
192-D CLS embedding), and measures whether a fixed linear probe can recover synthetic 4×4
palette grid cell tokens from the pretrained embedding at several payload budgets
(768/384/32/16 bytes per frame). Compares against a deterministic patch-token baseline and PNG
bytes; reports per-frame CPU latency and readout parameter counts.

Development-only; JEPA track separate; no planner model, no multimodal/robotics claim, no hidden
split, and no confirmatory claim or CLAIMS.md/Baseline 2026 change.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
import struct
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import cpu_vision_video_audit as cv
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import environment_snapshot
except ImportError:  # executed as a script
    import cpu_vision_video_audit as cv  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
STUDY_ID = "U6-COUNTERFACTUAL-WORLD-MODEL"
SPLIT_ID = "u6-pretrained-vit-tiny-grid-encoder-v3"
HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
MODEL_ID = "WinKawaks/vit-tiny-patch16-224"
MODEL_REVISION = "77d1485af66b34d4ed0fe95dbb0c60c7496f950b"
CONFIG_SHA256 = "7e5aeb1add0a832153071a858bb18145cafb809e54e7fea4e5dc1183c82078f5"
PREPROC_SHA256 = "90d1ae427c27d2b9dcb01f6a62ba96aa67aac2de1697c59cd212055b5035c4a2"
MODEL_SHA256 = "a9146f3ee7cf6de399190132627e4aef1aeddd13692f5b333f24629dd36c37b0"
TMP_ROOT = Path("/data/user/0/ai.antigem/files/usr/tmp")
DEFAULT_CACHE_DIR = TMP_ROOT / "encoder_weights_cache"
IMAGENET_MEAN = 0.5
IMAGENET_STD = 0.5
IMAGE_SIZE = 224
PATCH_SIZE = 16
HIDDEN_SIZE = 192
NUM_LAYERS = 12
NUM_HEADS = 3
TRAIN_SPLIT_SEED = 20261230
TEST_SPLIT_SEED = 20261231
DEFAULT_TRAIN_ITEMS = 120
DEFAULT_TEST_ITEMS = 40
DEFAULT_GRID_SIZE = 4
DEFAULT_CELL_SIZE = 16
PROBE_LAMBDA = 1.0
CONDITIONS: Tuple[str, ...] = (
    "vit_raw_fp32",
    "vit_raw_fp16",
    "vit_pca16_fp16",
    "vit_pca8_fp16",
)
DEFAULT_MODEL_MANIFEST = [
    {
        "id": MODEL_ID,
        "revision": MODEL_REVISION,
        "hidden_size": HIDDEN_SIZE,
        "layers": NUM_LAYERS,
        "runtime": "pure-numpy-vit-fp32",
        "config_sha256": CONFIG_SHA256,
        "preprocessor_sha256": PREPROC_SHA256,
        "checkpoint_sha256": MODEL_SHA256,
        "note": (
            "tiny Vision Transformer (patch16-224, 12 layers, 192-D CLS embedding), "
            "pure-NumPy inference over the pinned safetensors checkpoint"
        ),
    }
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_model_files(cache_dir: Path) -> None:
    expected = {
        "config.json": CONFIG_SHA256,
        "preprocessor_config.json": PREPROC_SHA256,
        "model.safetensors": MODEL_SHA256,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    for filename, sha in expected.items():
        path = cache_dir / filename
        if not path.is_file():
            url = (
                f"https://huggingface.co/{MODEL_ID}/resolve/main/{filename}"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "Neuralese"})
            with urllib.request.urlopen(req, timeout=180) as r, path.open("wb") as f:
                while True:
                    chunk = r.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
        actual = _sha256_file(path)
        if actual != sha:
            raise ValueError(f"{filename} SHA-256 mismatch: {actual} != {sha}")


class VitTinyEncoder:
    """Pure-NumPy forward pass for WinKawaks/vit-tiny-patch16-224 CLS embeddings."""

    hidden_size = HIDDEN_SIZE
    image_size = IMAGE_SIZE
    patch_size = PATCH_SIZE
    num_layers = NUM_LAYERS
    num_heads = NUM_HEADS

    def __init__(self, cache_dir: Path | str | None = None) -> None:
        self.cache_dir = (
            Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        )
        _ensure_model_files(self.cache_dir)
        st_path = self.cache_dir / "model.safetensors"
        with st_path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise ValueError("truncated safetensors header")
            header_len = struct.unpack("<Q", raw_len)[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
            raw = f.read()
        self._header = header
        self._raw = raw

        def tensor(name: str) -> np.ndarray:
            meta = header[name]
            start, end = meta["data_offsets"]
            arr = np.frombuffer(raw[start:end], dtype="<f4").reshape(meta["shape"])
            return arr.astype(np.float32, copy=True)

        self._pos = tensor("vit.embeddings.position_embeddings")[0]
        self._cls = tensor("vit.embeddings.cls_token")[0, 0]
        self._proj_w = tensor(
            "vit.embeddings.patch_embeddings.projection.weight"
        ).reshape(HIDDEN_SIZE, -1).T
        self._proj_b = tensor(
            "vit.embeddings.patch_embeddings.projection.bias"
        )
        self._final_ln_w = tensor("vit.layernorm.weight")
        self._final_ln_b = tensor("vit.layernorm.bias")
        self._layers = []
        for layer_idx in range(NUM_LAYERS):
            prefix = f"vit.encoder.layer.{layer_idx}."
            self._layers.append({
                "ln1_w": tensor(prefix + "layernorm_before.weight"),
                "ln1_b": tensor(prefix + "layernorm_before.bias"),
                "q_w": tensor(prefix + "attention.attention.query.weight"),
                "q_b": tensor(prefix + "attention.attention.query.bias"),
                "k_w": tensor(prefix + "attention.attention.key.weight"),
                "k_b": tensor(prefix + "attention.attention.key.bias"),
                "v_w": tensor(prefix + "attention.attention.value.weight"),
                "v_b": tensor(prefix + "attention.attention.value.bias"),
                "o_w": tensor(prefix + "attention.output.dense.weight"),
                "o_b": tensor(prefix + "attention.output.dense.bias"),
                "ln2_w": tensor(prefix + "layernorm_after.weight"),
                "ln2_b": tensor(prefix + "layernorm_after.bias"),
                "i_w": tensor(prefix + "intermediate.dense.weight"),
                "i_b": tensor(prefix + "intermediate.dense.bias"),
                "out_w": tensor(prefix + "output.dense.weight"),
                "out_b": tensor(prefix + "output.dense.bias"),
            })

    @staticmethod
    def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(var + 1e-12) * w + b

    @staticmethod
    def _gelu(x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (
            1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3))
        )

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(frame, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("frame must be [H, W, 3] uint8")
        image = Image.fromarray(arr).resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR
        )
        pixels = np.asarray(image, dtype=np.float32) / np.float32(255.0)
        pixels = (pixels - IMAGENET_MEAN) / IMAGENET_STD
        grid = IMAGE_SIZE // PATCH_SIZE
        patches = (
            pixels.reshape(grid, PATCH_SIZE, grid, PATCH_SIZE, 3)
            .transpose(0, 2, 4, 1, 3)
            .reshape(grid * grid, 3 * PATCH_SIZE * PATCH_SIZE)
        )
        x = np.concatenate(
            [self._cls[None, :], patches @ self._proj_w + self._proj_b], axis=0
        ) + self._pos
        seq_len = x.shape[0]
        head_dim = HIDDEN_SIZE // NUM_HEADS
        for layer in self._layers:
            h = self._layer_norm(x, layer["ln1_w"], layer["ln1_b"])
            q = h @ layer["q_w"].T + layer["q_b"]
            k = h @ layer["k_w"].T + layer["k_b"]
            v = h @ layer["v_w"].T + layer["v_b"]
            q = q.reshape(seq_len, NUM_HEADS, head_dim).transpose(1, 0, 2)
            k = k.reshape(seq_len, NUM_HEADS, head_dim).transpose(1, 0, 2)
            v = v.reshape(seq_len, NUM_HEADS, head_dim).transpose(1, 0, 2)
            scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(head_dim)
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            context = (probs @ v).transpose(1, 0, 2).reshape(seq_len, HIDDEN_SIZE)
            x = x + context @ layer["o_w"].T + layer["o_b"]
            h = self._layer_norm(x, layer["ln2_w"], layer["ln2_b"])
            h = self._gelu(h @ layer["i_w"].T + layer["i_b"])
            x = x + h @ layer["out_w"].T + layer["out_b"]
        return self._layer_norm(x[0], self._final_ln_w, self._final_ln_b)

    def encode_frames(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        if not frames:
            return np.zeros((0, HIDDEN_SIZE), dtype=np.float32)
        return np.stack([self(frame) for frame in frames], axis=0).astype(
            np.float32
        )


def _generate_grid_tokens(seed: int, n: int, grid_size: int) -> List[List[List[int]]]:
    rng = random.Random(seed)
    return [
        [[rng.randrange(5) for _ in range(grid_size)] for _ in range(grid_size)]
        for _ in range(n)
    ]


def _render_tokens(tokens: Sequence[Sequence[int]], cell_size: int) -> np.ndarray:
    size = len(tokens)
    frame = np.empty((size * cell_size, size * cell_size, 3), dtype=np.uint8)
    for r in range(size):
        for c in range(size):
            color = cv.PALETTE[int(tokens[r][c])].astype(np.uint8)
            frame[
                r * cell_size : (r + 1) * cell_size,
                c * cell_size : (c + 1) * cell_size,
                :,
            ] = color
    return frame


def _fit_ridge_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_tr = np.asarray(x_train, dtype=np.float64)
    x_te = np.asarray(x_test, dtype=np.float64)
    mean = x_tr.mean(axis=0, keepdims=True)
    std = x_tr.std(axis=0, keepdims=True)
    std = np.where(std > 1e-12, std, 1.0)
    a_tr = np.concatenate([(x_tr - mean) / std, np.ones((len(x_tr), 1))], axis=1)
    a_te = np.concatenate([(x_te - mean) / std, np.ones((len(x_te), 1))], axis=1)
    reg = lam * np.eye(a_tr.shape[1])
    W = np.linalg.solve(a_tr.T @ a_tr + reg, a_tr.T @ np.asarray(y_train, dtype=np.float64))
    return a_te @ W, mean, W


def _pca_basis(x_train: np.ndarray, dim: int) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(x_train, dtype=np.float64)
    mean = arr.mean(axis=0, keepdims=True)
    centered = arr - mean
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    return vt[:dim].T, mean  # [d_in, dim], [1, d_in]


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = (7,),
    encoder: Any = None,
    train_items: int = DEFAULT_TRAIN_ITEMS,
    test_items: int = DEFAULT_TEST_ITEMS,
    grid_size: int = DEFAULT_GRID_SIZE,
    cell_size: int = DEFAULT_CELL_SIZE,
    artifacts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if not isinstance(source_commit, str) or not HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not seeds or any(
        isinstance(s, bool) or not isinstance(s, int) for s in seeds
    ):
        raise ValueError("seeds must be a non-empty list of ints")
    if model_manifest is not None and (
        not model_manifest or not isinstance(model_manifest, (dict, list))
    ):
        raise ValueError("model_manifest must be a non-empty object or list")
    for name, value in (("train_items", train_items), ("test_items", test_items)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive int")
    if isinstance(grid_size, bool) or grid_size not in (4, 5, 6):
        raise ValueError("grid_size must be 4, 5, or 6")
    cell = cv._validate_cell_size(cell_size)
    if encoder is None:
        encoder = VitTinyEncoder()
    if not callable(getattr(encoder, "encode_frames", None)):
        raise ValueError("encoder must provide encode_frames")
    hidden_size = getattr(encoder, "hidden_size", None)
    if (
        isinstance(hidden_size, bool)
        or not isinstance(hidden_size, int)
        or hidden_size < 1
    ):
        raise ValueError("encoder must expose a positive int hidden_size")

    t0 = time.perf_counter()
    train_tokens = _generate_grid_tokens(TRAIN_SPLIT_SEED, train_items, grid_size)
    test_tokens = _generate_grid_tokens(TEST_SPLIT_SEED, test_items, grid_size)
    train_frames = [_render_tokens(t, cell) for t in train_tokens]
    test_frames = [_render_tokens(t, cell) for t in test_tokens]
    latencies_ms: List[float] = []
    train_embs: List[np.ndarray] = []
    test_embs: List[np.ndarray] = []

    def encode_one(frame: np.ndarray) -> np.ndarray:
        start = time.perf_counter()
        out = np.asarray(encoder.encode_frames([frame]), dtype=np.float64)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        if out.shape != (1, hidden_size):
            raise ValueError("encoder returned unexpected embedding shape")
        if not np.all(np.isfinite(out)):
            raise ValueError("encoder embedding must be finite")
        return out[0]

    for frame in train_frames:
        train_embs.append(encode_one(frame))
    for frame in test_frames:
        test_embs.append(encode_one(frame))
    X_train = np.stack(train_embs, axis=0)
    X_test = np.stack(test_embs, axis=0)

    rows: List[Dict[str, Any]] = []
    # raw fp32
    logits32, _, W32 = _fit_ridge_probe(
        X_train,
        _one_hot_train(train_tokens, grid_size),
        X_test,
        lam=PROBE_LAMBDA,
    )
    rows.append(
        _score_with_logits(
            "vit_raw_fp32",
            X_test,
            logits32,
            test_tokens,
            grid_size,
            bytes_per_item=hidden_size * 4,
            readout_parameter_bytes=int((hidden_size + 1) * grid_size * grid_size * 5 * 4),
        )
    )
    x_train_fp16 = X_train.astype(np.float16).astype(np.float64)
    x_test_fp16 = X_test.astype(np.float16).astype(np.float64)
    logits16, _, _ = _fit_ridge_probe(
        x_train_fp16,
        _one_hot_train(train_tokens, grid_size),
        x_test_fp16,
        lam=PROBE_LAMBDA,
    )
    rows.append(
        _score_with_logits(
            "vit_raw_fp16",
            x_test_fp16,
            logits16,
            test_tokens,
            grid_size,
            bytes_per_item=hidden_size * 2,
            readout_parameter_bytes=int((hidden_size + 1) * grid_size * grid_size * 5 * 4),
        )
    )
    for dim, name in ((16, "vit_pca16_fp16"), (8, "vit_pca8_fp16")):
        basis, mean = _pca_basis(X_train, dim)
        z_train = (X_train - mean) @ basis
        z_test = (X_test - mean) @ basis
        z_train_q = z_train.astype(np.float16).astype(np.float64)
        z_test_q = z_test.astype(np.float16).astype(np.float64)
        logits, _, _ = _fit_ridge_probe(
            z_train_q,
            _one_hot_train(train_tokens, grid_size),
            z_test_q,
            lam=PROBE_LAMBDA,
        )
        rows.append(
            _score_with_logits(
                name,
                z_test_q,
                logits,
                test_tokens,
                grid_size,
                bytes_per_item=dim * 2,
                readout_parameter_bytes=int(
                    (dim + 1) * grid_size * grid_size * 5 * 4
                ),
            )
        )

    png_bytes = [len(cv.encode_png_bytes(frame)) for frame in test_frames]
    patch_bits = grid_size * grid_size * 3
    patch_bytes = int(math.ceil(patch_bits / 8))
    raw_bytes = int(test_frames[0].nbytes)
    latency_arr = np.asarray(latencies_ms, dtype=np.float64)
    metrics = {
        "row_count": len(rows),
        "rows": rows,
        "split": {
            "train_seed": int(TRAIN_SPLIT_SEED),
            "test_seed": int(TEST_SPLIT_SEED),
            "train_items": int(train_items),
            "test_items": int(test_items),
            "grid_size": int(grid_size),
            "cell_size": int(cell),
            "frame_size_px": int(grid_size * cell),
            "palette_classes": 5,
            "token_sampling": "uniform iid classes 0..4 per grid cell",
        },
        "encoder": {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "hidden_size": int(hidden_size),
            "num_layers": NUM_LAYERS,
            "num_heads": NUM_HEADS,
            "image_size": IMAGE_SIZE,
            "patch_size": PATCH_SIZE,
            "preprocessing": "uniform palette frame rendered at cell_size then PIL bilinear resize to 224x224; mean/std 0.5",
            "embedding": "CLS token after final LayerNorm",
            "runtime": "pure-numpy-vit-fp32",
            "checkpoint_sha256": MODEL_SHA256,
            "config_sha256": CONFIG_SHA256,
            "preprocessor_sha256": PREPROC_SHA256,
            "checkpoint_bytes": 22892422,
            "pytorch_parity_checked": False,
        },
        "probe": {
            "method": "ridge regression one-vs-rest linear probe from embedding to grid-cell token one-hot; argmax per cell",
            "lambda": PROBE_LAMBDA,
            "standardization": "train-split feature mean/std",
            "target": f"{grid_size}x{grid_size} cells x 5 classes",
        },
        "budgets": {
            "raw_frame_bytes": raw_bytes,
            "png_bytes_mean": float(np.mean(png_bytes)),
            "png_bytes_min": int(np.min(png_bytes)),
            "png_bytes_max": int(np.max(png_bytes)),
            "patch_tokens_baseline": {
                "encoding": f"{grid_size * grid_size} cells x 3 bits = {patch_bytes} bytes/item",
                "bytes_per_item": patch_bytes,
                "exact_reconstruction_accuracy": 1.0,
                "note": "deterministic palette cell-token decoder baseline, not a learned encoder",
            },
            "vit_payload_bytes": {
                row["condition"]: row["bytes_per_item"] for row in rows
            },
        },
        "latency_ms": {
            "n_frames_timed": int(latency_arr.size),
            "median": float(np.median(latency_arr)),
            "mean": float(np.mean(latency_arr)),
            "p95": float(np.quantile(latency_arr, 0.95)),
        },
        "environment": environment_snapshot(),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    if model_manifest is None:
        manifest: Any = copy.deepcopy(DEFAULT_MODEL_MANIFEST)
    else:
        manifest = copy.deepcopy(model_manifest)
    split_payload = {
        "split_id": SPLIT_ID,
        "train_seed": int(TRAIN_SPLIT_SEED),
        "test_seed": int(TEST_SPLIT_SEED),
        "train_items": int(train_items),
        "test_items": int(test_items),
        "grid_size": int(grid_size),
        "cell_size": int(cell),
        "palette_classes": 5,
        "conditions": list(CONDITIONS),
        "probe_lambda": PROBE_LAMBDA,
    }
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": STUDY_ID,
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {
            "split_id": SPLIT_ID,
            "split_sha256": hashlib.sha256(
                json.dumps(
                    split_payload,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest(),
        },
        "model_manifest": manifest,
        "seeds": [int(s) for s in seeds],
        "metrics": metrics,
        "uncertainties": {
            "method": (
                "deterministic synthetic 4x4 palette grids rendered to RGB frames; pure-NumPy "
                "ViT-Tiny CLS embeddings; train-split stochastic/ridge linear probe to recover "
                "cell tokens; per-frame CPU latency measured sequentially"
            ),
            "note": (
                "one small synthetic 4x4 grid distribution, one pretrained checkpoint, no "
                "fine-tuning; linear probe is trained on 120 grids and tested on 40 held-out "
                "grids; no planner model or video encoder run"
            ),
        },
        "deviations": [],
        "artifacts": list(artifacts)
        if artifacts is not None
        else [
            "bench/vit_tiny_grid_encoder_pilot.py",
            "bench/results/wave5_u6_vit_tiny_grid_encoder_v3.json",
            "bench/COUNTERFACTUAL_CROSS_MODAL_PILOT_V3.md",
        ],
        "limits": (
            "Development-only U6 pretrained vision encoder feasibility pilot on synthetic 4x4 "
            "uniform-palette grids with WinKawaks/vit-tiny-patch16-224: pure-NumPy ViT-Tiny "
            "forward pass (no PyTorch reference parity check), train-split ridge linear probe, "
            "single seed, no fine-tuning, no video encoder run, no planner model, no multimodal "
            "or robotics claim, JEPA track separate, no hidden split, no confirmatory claim, and "
            "no CLAIMS.md or Baseline 2026 change."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def _one_hot_train(
    tokens: Sequence[Sequence[Sequence[int]]], grid_size: int
) -> np.ndarray:
    n = len(tokens)
    ncells = grid_size * grid_size
    y = np.zeros((n, ncells * 5), dtype=np.float64)
    for i, grid in enumerate(tokens):
        flat = [int(v) for row in grid for v in row]
        for cell_idx, token in enumerate(flat):
            y[i, cell_idx * 5 + token] = 1.0
    return y


def _score_with_logits(
    condition: str,
    x_test: np.ndarray,
    logits: np.ndarray,
    test_tokens: Sequence[Sequence[Sequence[int]]],
    grid_size: int,
    *,
    bytes_per_item: int,
    readout_parameter_bytes: int,
) -> Dict[str, Any]:
    n_test = len(test_tokens)
    ncells = grid_size * grid_size
    pred = np.asarray(logits, dtype=np.float64).reshape(n_test, ncells, 5).argmax(axis=2)
    truth = np.asarray(
        [[int(v) for row in tokens for v in row] for tokens in test_tokens],
        dtype=np.int64,
    )
    correct_cells = int(np.sum(pred == truth))
    total_cells = int(n_test * ncells)
    exact = int(np.sum(np.all(pred == truth, axis=1)))
    return {
        "condition": condition,
        "feature_dim": int(x_test.shape[1]),
        "bytes_per_item": int(bytes_per_item),
        "readout_parameter_bytes": int(readout_parameter_bytes),
        "n_train": None,
        "n_test": int(n_test),
        "cell_correct": correct_cells,
        "cell_total": total_cells,
        "cell_accuracy": float(correct_cells / total_cells),
        "exact_grid_correct": exact,
        "exact_grid_accuracy": float(exact / n_test),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--train-items", type=int, default=DEFAULT_TRAIN_ITEMS)
    parser.add_argument("--test-items", type=int, default=DEFAULT_TEST_ITEMS)
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE)
    parser.add_argument("--cell-size", type=int, default=DEFAULT_CELL_SIZE)
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        seeds=args.seeds,
        train_items=args.train_items,
        test_items=args.test_items,
        grid_size=args.grid_size,
        cell_size=args.cell_size,
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "summary": [
            {
                "condition": row["condition"],
                "bytes": row["bytes_per_item"],
                "cell_acc": round(row["cell_accuracy"], 4),
                "exact_grid": round(row["exact_grid_accuracy"], 4),
            }
            for row in report["metrics"]["rows"]
        ],
        "latency_ms": report["metrics"]["latency_ms"],
        "budgets": report["metrics"]["budgets"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
