#!/usr/bin/env python3
"""U6 CPU vision/video encoder feasibility audit (development-only).

Audits the local CPU-only stack available for encoding synthetic visual-grid frames and short
videos: Pillow PNG stills and ffmpeg libx264 MP4 clips, plus a deterministic cell-patch tokenizer
baseline. Measures encode/decode latency, encoded bytes, exact patch-token reconstruction, and
performs a name-based scan for cached pretrained vision/video encoder weights.

No pretrained vision/video encoder is run; no multimodal, robotics, hidden-split, or confirmatory
claim is made; the JEPA synthetic track stays separate.
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import counterfactual_cross_modal as cm
    from . import counterfactual_pilot as cp
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import environment_snapshot, summarize_latencies_ns
except ImportError:  # executed as a script
    import counterfactual_cross_modal as cm  # type: ignore
    import counterfactual_pilot as cp  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot, summarize_latencies_ns  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
STUDY_ID = "U6-COUNTERFACTUAL-WORLD-MODEL"
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
import os

TMP_ROOT = Path(os.environ.get("TMPDIR") or "/data/user/0/ai.antigem/files/usr/tmp")

TOKEN_FREE = 0
TOKEN_OBSTACLE = 1
TOKEN_KEY = 2
TOKEN_START = 3
TOKEN_GOAL = 4
PALETTE = np.asarray(
    [
        [240, 240, 240],  # free
        [20, 20, 20],     # obstacle
        [240, 200, 20],   # key
        [20, 200, 20],    # start
        [20, 20, 220],    # goal
    ],
    dtype=np.float64,
)
VARIANTS = ("png_still", "mp4_video")


def grid_token_map(task: Mapping[str, Any]) -> List[List[int]]:
    spec = task["spec"]
    grid = spec["grid"]
    size = len(grid)
    start = (int(spec["start"][0]), int(spec["start"][1]))
    goal = (int(spec["goal"][0]), int(spec["goal"][1]))
    key_spec = spec.get("key")
    key = (int(key_spec[0]), int(key_spec[1])) if key_spec is not None else None
    tokens: List[List[int]] = []
    for r in range(size):
        row: List[int] = []
        for c in range(size):
            if int(grid[r][c]) == 1:
                token = TOKEN_OBSTACLE
            elif key is not None and (r, c) == key:
                token = TOKEN_KEY
            elif (r, c) == start:
                token = TOKEN_START
            elif (r, c) == goal:
                token = TOKEN_GOAL
            else:
                token = TOKEN_FREE
            row.append(token)
        tokens.append(row)
    return tokens


def _validate_cell_size(cell_size: Any) -> int:
    if (
        isinstance(cell_size, bool)
        or not isinstance(cell_size, int)
        or cell_size < 4
        or cell_size % 2 != 0
    ):
        raise ValueError("cell_size must be an even int >= 4")
    return int(cell_size)


def render_grid_frame(task: Mapping[str, Any], cell_size: int = 16) -> np.ndarray:
    cell = _validate_cell_size(cell_size)
    tokens = grid_token_map(task)
    size = len(tokens)
    frame = np.empty((size * cell, size * cell, 3), dtype=np.uint8)
    for r in range(size):
        for c in range(size):
            color = PALETTE[tokens[r][c]].astype(np.uint8)
            frame[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell, :] = color
    return frame


def decode_patch_tokens(
    frame: np.ndarray, size: int, cell_size: int
) -> List[List[int]]:
    cell = _validate_cell_size(cell_size)
    if (
        isinstance(size, bool)
        or not isinstance(size, int)
        or size < 1
        or size * cell > 4096
    ):
        raise ValueError("invalid size")
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] != size * cell or arr.shape[1] != size * cell:
        raise ValueError("frame must have shape [size*cell_size, size*cell_size, 3]")
    margin = cell // 4
    tokens: List[List[int]] = []
    for r in range(size):
        row: List[int] = []
        for c in range(size):
            cell_patch = arr[
                r * cell + margin : (r + 1) * cell - margin,
                c * cell + margin : (c + 1) * cell - margin,
                :,
            ]
            mean_rgb = cell_patch.reshape(-1, 3).astype(np.float64).mean(axis=0)
            dists = np.sum((PALETTE - mean_rgb[None, :]) ** 2, axis=1)
            row.append(int(np.argmin(dists)))
        tokens.append(row)
    return tokens


def encode_png_bytes(frame: np.ndarray) -> bytes:
    try:
        from PIL import Image  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("Pillow is required for PNG encoding") from exc
    arr = np.asarray(frame, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("frame must be RGB uint8")
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def decode_png_bytes(data: bytes) -> np.ndarray:
    try:
        from PIL import Image  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("Pillow is required for PNG decoding") from exc
    with Image.open(io.BytesIO(data)) as image:
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return arr.copy()


def _ffmpeg_debug_version() -> Optional[str]:
    binary = shutil.which("ffmpeg")
    if binary is None:
        return None
    proc = subprocess.run(
        [binary, "-version"], capture_output=True, text=True, timeout=15
    )
    if proc.returncode != 0:
        return None
    lines = proc.stdout.splitlines()
    return lines[0] if lines else "ffmpeg (version unknown)"


def _pil_version() -> Optional[str]:
    try:
        import PIL  # type: ignore
        return str(PIL.__version__)
    except Exception:
        return None


def encode_mp4_bytes(
    frames: Sequence[np.ndarray], *, width: int, height: int, fps: int = 4
) -> bytes:
    binary = shutil.which("ffmpeg")
    if binary is None:
        raise RuntimeError("ffmpeg is required for MP4 encoding")
    frame_list = [np.asarray(f, dtype=np.uint8) for f in frames]
    if not frame_list:
        raise ValueError("frames must be non-empty")
    for frame in frame_list:
        if frame.shape != (height, width, 3):
            raise ValueError("every frame must have shape [height, width, 3]")
    raw = b"".join(frame.tobytes() for frame in frame_list)
    with tempfile.TemporaryDirectory(prefix="u6_audit_") as tmp:
        out_path = Path(tmp) / "clip.mp4"
        cmd = [
            binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(int(fps)),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-preset",
            "ultrafast",
            "-crf",
            "28",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(out_path),
        ]
        proc = subprocess.run(
            cmd,
            input=raw,
            capture_output=True,
            timeout=60,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                "ffmpeg encode failed: " + proc.stderr.decode("utf-8", errors="replace")[:500]
            )
        return out_path.read_bytes()


def decode_mp4_frames(data: bytes, *, width: int, height: int) -> List[np.ndarray]:
    binary = shutil.which("ffmpeg")
    if binary is None:
        raise RuntimeError("ffmpeg is required for MP4 decoding")
    if not data:
        raise ValueError("empty MP4 data")
    frame_bytes = width * height * 3
    with tempfile.TemporaryDirectory(prefix="u6_audit_") as tmp:
        in_path = Path(tmp) / "clip.mp4"
        in_path.write_bytes(data)
        cmd = [
            binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(in_path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-fps_mode",
            "passthrough",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(
                "ffmpeg decode failed: " + proc.stderr.decode("utf-8", errors="replace")[:500]
            )
        raw = proc.stdout
    if len(raw) == 0 or len(raw) % frame_bytes != 0:
        raise RuntimeError(
            f"decoded rawvideo length {len(raw)} not a positive multiple of {frame_bytes}"
        )
    frames: List[np.ndarray] = []
    for offset in range(0, len(raw), frame_bytes):
        arr = np.frombuffer(raw, dtype=np.uint8, count=frame_bytes, offset=offset)
        frames.append(arr.reshape(height, width, 3).copy())
    return frames


def scan_local_vision_caches(tmp_root: Path | str) -> Dict[str, Any]:
    root = Path(tmp_root)
    terms = (
        "clip",
        "siglip",
        "vit",
        "vision",
        "resnet",
        "convnext",
        "blip",
        "videomae",
        "imageencoder",
        "videoencoder",
        "jepa",
    )
    weight_exts = (".safetensors", ".onnx", ".pt", ".pth", ".bin", ".tflite", ".gguf", ".h5")
    candidates: List[Dict[str, Any]] = []

    def _matches(name: str) -> bool:
        tokens = [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]
        return any(token.startswith(term) for token in tokens for term in terms)

    if root.is_dir():
        for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if not _matches(entry.name):
                continue
            weight_files: List[str] = []
            if entry.is_dir():
                try:
                    for child in sorted(entry.rglob("*")):
                        if child.is_file() and child.suffix.lower() in weight_exts:
                            weight_files.append(child.relative_to(root).as_posix())
                except OSError:
                    pass
            elif entry.suffix.lower() in weight_exts:
                weight_files.append(entry.name)
            candidates.append({
                "name": entry.name,
                "kind": "dir" if entry.is_dir() else "file",
                "weight_files": weight_files,
                "has_weights": bool(weight_files),
            })
    return {
        "scanned_root": str(root),
        "search_terms": list(terms),
        "weight_extensions": list(weight_exts),
        "candidates": candidates,
        "pretrained_vision_encoder_cache_found": any(
            c["has_weights"] for c in candidates
        ),
        "scan_scope": (
            "name-based top-level TMPDIR scan for vision/encoder-like names containing model "
            "weight files; not an exhaustive device scan"
        ),
    }


def _measure_variant(
    tasks: Sequence[Mapping[str, Any]],
    *,
    variant: str,
    size: int,
    cell_size: int,
    frames_per_item: int,
    repeats: int,
) -> Dict[str, Any]:
    encode_ns: List[int] = []
    decode_ns: List[int] = []
    encoded_bytes: List[int] = []
    successes = 0
    total_frames = 0
    expected_frames = 1 if variant == "png_still" else int(frames_per_item)
    width = size * cell_size
    height = width
    for repeat in range(repeats):
        for task in tasks:
            expected = grid_token_map(task)
            frame = render_grid_frame(task, cell_size=cell_size)
            frames = [frame for _ in range(expected_frames)]
            t0 = time.perf_counter_ns()
            if variant == "png_still":
                data = encode_png_bytes(frame)
            elif variant == "mp4_video":
                data = encode_mp4_bytes(frames, width=width, height=height, fps=4)
            else:  # pragma: no cover
                raise ValueError(f"unknown variant {variant!r}")
            t1 = time.perf_counter_ns()
            if variant == "png_still":
                decoded_frames = [decode_png_bytes(data)]
            else:
                decoded_frames = decode_mp4_frames(data, width=width, height=height)
            recon = [
                decode_patch_tokens(decoded_frame, size, cell_size=cell_size)
                for decoded_frame in decoded_frames
            ]
            t2 = time.perf_counter_ns()
            encode_ns.append(t1 - t0)
            decode_ns.append(t2 - t1)
            encoded_bytes.append(len(data))
            for tokens in recon:
                total_frames += 1
                if tokens == expected:
                    successes += 1
    raw_bytes_per_item = expected_frames * width * height * 3
    encode_summary = summarize_latencies_ns(encode_ns)
    decode_summary = summarize_latencies_ns(decode_ns)
    mean_encoded = statistics.mean(encoded_bytes)
    return {
        "grid_size": int(size),
        "cell_size": int(cell_size),
        "variant": variant,
        "n_items": len(tasks),
        "frames_per_item": expected_frames,
        "repeats": int(repeats),
        "pixel_width": width,
        "pixel_height": height,
        "raw_bytes_per_item": int(raw_bytes_per_item),
        "encoded_bytes_per_item": float(mean_encoded),
        "encoded_total_bytes": int(sum(encoded_bytes)),
        "compression_ratio_encoded_over_raw": float(mean_encoded / raw_bytes_per_item),
        "encode_ms_per_item": encode_summary["median_ms"],
        "encode_p95_ms": encode_summary["p95_ms"],
        "decode_ms_per_item": decode_summary["median_ms"],
        "decode_p95_ms": decode_summary["p95_ms"],
        "patch_token_accuracy": successes / total_frames if total_frames else 0.0,
    }


def _validate_inputs(
    *,
    source_commit: Any,
    model_manifest: Any,
    seeds: Any,
    sizes: Any,
    repeats: Any,
    items_per_family: Any,
    cell_size: Any,
    frames_per_item: Any,
) -> Tuple[List[int], List[int], int, int]:
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    if (
        not isinstance(seeds, (list, tuple))
        or not seeds
        or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds)
    ):
        raise ValueError("seeds must be a non-empty list of ints")
    if (
        not isinstance(sizes, (list, tuple))
        or not sizes
        or any(
            isinstance(s, bool) or not isinstance(s, int) or s < 4
            for s in sizes
        )
    ):
        raise ValueError("sizes must be a non-empty sequence of ints >= 4")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive int")
    if (
        isinstance(items_per_family, bool)
        or not isinstance(items_per_family, int)
        or items_per_family < 1
    ):
        raise ValueError("items_per_family must be a positive int")
    if (
        isinstance(frames_per_item, bool)
        or not isinstance(frames_per_item, int)
        or frames_per_item < 1
    ):
        raise ValueError("frames_per_item must be a positive int")
    cell = _validate_cell_size(cell_size)
    return [int(s) for s in seeds], [int(s) for s in sizes], cell, int(frames_per_item)


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any,
    seeds: Sequence[int] = (7,),
    sizes: Sequence[int] = (4, 5, 6),
    repeats: int = 3,
    items_per_family: int = 2,
    cell_size: int = 16,
    frames_per_item: int = 4,
) -> Dict[str, Any]:
    seed_list, size_list, cell, frames = _validate_inputs(
        source_commit=source_commit,
        model_manifest=model_manifest,
        seeds=seeds,
        sizes=sizes,
        repeats=repeats,
        items_per_family=items_per_family,
        cell_size=cell_size,
        frames_per_item=frames_per_item,
    )
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for the CPU vision/video audit")
    if _pil_version() is None:
        raise RuntimeError("Pillow is required for the CPU vision/video audit")

    rows: List[Dict[str, Any]] = []
    item_ids: List[str] = []
    for size in size_list:
        tasks = cp.generate_size_tasks(size, items_per_family=items_per_family)
        item_ids.extend(task["id"] for task in tasks)
        for variant in VARIANTS:
            rows.append(
                _measure_variant(
                    tasks,
                    variant=variant,
                    size=size,
                    cell_size=cell,
                    frames_per_item=frames,
                    repeats=repeats,
                )
            )
    split_id = "u6-cpu-vision-video-encoder-audit-v2"
    split_payload = {
        "split_id": split_id,
        "grid_sizes": size_list,
        "items_per_family": int(items_per_family),
        "cell_size": cell,
        "frames_per_item": frames,
        "item_ids": item_ids,
    }
    split_sha = cm.canonical_json_sha256(split_payload)
    cache_audit = scan_local_vision_caches(TMP_ROOT)
    ffmpeg_version = _ffmpeg_debug_version()
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": STUDY_ID,
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {"split_id": split_id, "split_sha256": split_sha},
        "model_manifest": copy.deepcopy(model_manifest),
        "seeds": seed_list,
        "metrics": {
            "row_count": len(rows),
            "rows": rows,
            "environment": environment_snapshot(),
            "toolchain": {
                "python": environment_snapshot().get("python"),
                "pillow": _pil_version(),
                "ffmpeg": ffmpeg_version,
                "video_codec": "libx264 (ultrafast, crf=28, yuv420p, threads=1, fps=4)",
                "image_codec": "PNG via Pillow",
            },
            "patch_tokenizer": {
                "classes": {
                    "free": TOKEN_FREE,
                    "obstacle": TOKEN_OBSTACLE,
                    "key": TOKEN_KEY,
                    "start": TOKEN_START,
                    "goal": TOKEN_GOAL,
                },
                "method": (
                    "uniform cell colors rendered per grid class; decoded by central-half cell "
                    "mean RGB nearest-palette classification"
                ),
            },
            "cache_audit": cache_audit,
            "grid_sizes": size_list,
            "items_per_family": int(items_per_family),
            "cell_size": cell,
            "frames_per_item": frames,
        },
        "uncertainties": {
            "method": (
                "deterministic synthetic grid frames; single-run mean bytes per item; encode/decode "
                "sample median/p95 over repeats without confidence intervals"
            ),
            "note": (
                "single-device CPU wall-clock timings are noisy; ffmpeg/Pillow are external local "
                "tools; patch tokenizer is a deterministic color baseline, not a learned encoder"
            ),
        },
        "deviations": [],
        "artifacts": [
            "bench/cpu_vision_video_audit.py",
            "bench/results/wave5_u6_cpu_vision_video_audit_v2.json",
            "bench/COUNTERFACTUAL_CROSS_MODAL_PILOT_V2.md",
        ],
        "limits": (
            "Development-only CPU feasibility audit on synthetic visual-grid frames: Pillow PNG and "
            "ffmpeg libx264 MP4 encoding/decoding plus deterministic patch-token reconstruction; "
            "no pretrained vision/video encoder weights found in top-level TMPDIR name scan and none "
            "run, no semantic/multimodal/robotics claim, no energy telemetry, no hidden split or "
            "confirmatory claim; JEPA synthetic track remains separate; no CLAIMS.md or Baseline "
            "2026 change."
        ),
        "development_only": True,
        "confirmatory_claim": False,
        "jepa_track_separate": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 5, 6])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--items-per-family", type=int, default=2)
    parser.add_argument("--cell-size", type=int, default=16)
    parser.add_argument("--frames-per-item", type=int, default=4)
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        model_manifest=[{
            "id": "cpu-codec-patch-encoder-audit",
            "revision": "v2-dev",
            "runtime": "python-numpy+Pillow+ffmpeg",
            "note": "no pretrained vision/video encoder; deterministic patch-token baseline",
        }],
        seeds=args.seeds,
        sizes=args.sizes,
        repeats=args.repeats,
        items_per_family=args.items_per_family,
        cell_size=args.cell_size,
        frames_per_item=args.frames_per_item,
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "cache_found": report["metrics"]["cache_audit"]["pretrained_vision_encoder_cache_found"],
        "rows_summary": [
            {
                "grid_size": row["grid_size"],
                "variant": row["variant"],
                "raw_bytes_per_item": row["raw_bytes_per_item"],
                "encoded_bytes_per_item": round(row["encoded_bytes_per_item"], 2),
                "patch_token_accuracy": row["patch_token_accuracy"],
                "encode_ms_per_item": round(row["encode_ms_per_item"], 3),
                "decode_ms_per_item": round(row["decode_ms_per_item"], 3),
            }
            for row in report["metrics"]["rows"]
        ],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
