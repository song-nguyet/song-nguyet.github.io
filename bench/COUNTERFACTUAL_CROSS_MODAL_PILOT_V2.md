# U6 Counterfactual Cross-Modal — CPU vision/video encoder feasibility audit

**Status:** development-only pilot · 2026-12-30
**Follow-up:** [`COUNTERFACTUAL_CROSS_MODAL_PILOT_V3.md`](COUNTERFACTUAL_CROSS_MODAL_PILOT_V3.md)
downloads and runs pinned ViT-Tiny (`WinKawaks/vit-tiny-patch16-224`) in pure NumPy: median
168.6 ms/frame, 192-D CLS embedding, linear-probe cell accuracy 0.355 (PCA-16 fp16 32 B) vs
chance 0.20, exact grid 0.00; deterministic patch tokens 6 B exact 1.0.
**Runner commit:** `0a548ae` (`bench/cpu_vision_video_audit.py`)
**Result artifact:** `bench/results/wave5_u6_cpu_vision_video_audit_v2.json`
**Result SHA-256:** `d19964515ab0777d85ede39bb46c359756953da5d44d9b9a6ed1ae4f67573836`
**Split hash:** `500335cf65269d667d63e043c56817f25e41fc516a477728e958297c162e0177`

Follow-up to [`COUNTERFACTUAL_CROSS_MODAL_PILOT.md`](COUNTERFACTUAL_CROSS_MODAL_PILOT.md): audits
whether the local CPU-only stack can render, encode, decode, and patch-tokenize synthetic
visual-grid frames and short videos, and checks the cache for pretrained vision/video encoders.
`jepa_track_separate = true`; no pretrained vision encoder, planner, or multimodal claim.

## Toolchain and cache audit

- Device: Android aarch64 CPU, Python `3.14.10`, Pillow `13.0.0`, ffmpeg `9.1` with local
  `libx264` (encode settings: `ultrafast`, `crf=28`, `yuv420p`, `threads=1`, fps=4) and PNG via
  Pillow.
- **Pretrained vision/video encoder cache scan:** top-level `TMPDIR` name scan over terms
  `clip, siglip, vit, vision, resnet, convnext, blip, videomae, imageencoder, videoencoder, jepa`
  and weight extensions `.safetensors/.onnx/.pt/.pth/.bin/.tflite/.gguf/.h5` matched 8 JEPA
  documents/tools (PDF, C/WASM/JSON/object files) but **no weight files**:
  `pretrained_vision_encoder_cache_found = false`. Scan scope is name-based top-level `TMPDIR`,
  not an exhaustive device scan.
- **Deterministic patch tokenizer baseline:** each grid cell is rendered as a uniform palette
  color (free/obstacle/key/start/goal, 5 classes) at 16 px/cell; decoding takes the central-half
  cell mean RGB and assigns the nearest palette class. This is a color baseline, not a learned
  semantic encoder.
- Split: deterministic grid tasks for sizes 4/5/6, 3 families × 2 items each (6 items/size,
  18 total), 3 repeats, 4 frames/item for MP4, 1 frame/item for PNG.

## Results (median per item; 3 repeats × 6 items/size)

| Grid | Variant | Raw bytes/item | Encoded bytes/item | Enc/Raw | Encode ms | Encode p95 ms | Decode ms | Decode p95 ms | Patch-token accuracy |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4×4 | PNG still | 12,288 | 204.00 | 0.0166 | 0.321 | 35.109 | 0.737 | 1.230 | 1.0000 |
| 4×4 | MP4 (4 frames) | 49,152 | 1,609.33 | 0.0327 | 61.367 | 70.461 | 72.200 | 83.007 | 1.0000 |
| 5×5 | PNG still | 19,200 | 226.67 | 0.0118 | 0.410 | 1.154 | 0.947 | 2.449 | 1.0000 |
| 5×5 | MP4 (4 frames) | 76,800 | 1,603.83 | 0.0209 | 59.914 | 64.684 | 67.387 | 79.724 | 1.0000 |
| 6×6 | PNG still | 27,648 | 316.67 | 0.0115 | 0.487 | 1.415 | 1.241 | 2.846 | 1.0000 |
| 6×6 | MP4 (4 frames) | 110,592 | 1,614.67 | 0.0146 | 61.595 | 101.166 | 71.979 | 83.133 | 1.0000 |

- **CPU feasibility:** PNG stills encode/decode in sub-millisecond to ~1 ms per item at these tiny
  sizes; MP4 clips encode/decode in ~60–72 ms per item including ffmpeg process startup, with
  encoded sizes ~1.6 KB per 4-frame item. Reconstructed patch-token grids matched the exact task
  grid in all rows (accuracy 1.0, including lossy yuv420p H.264 frames).
- The 4×4 PNG encode p95 is dominated by a first-call Pillow initialization outlier; later PNG
  rows show p95 ≤ 1.5 ms. MP4 timing includes subprocess spawn/teardown.
- Encoded bytes are far smaller than raw RGB; this is synthetic uniform-cell content, not evidence
  about natural-image/video compression or a learned visual encoder.

## Limits and non-claims

- Development-only synthetic uniform-color grid frames: deterministic palette patch tokenizer,
  Pillow PNG, and ffmpeg libx264; no pretrained vision/video encoder was found in the scoped cache
  scan or run; no semantic understanding, multimodal, robotics, or JEPA claim
  (`jepa_track_separate = true`).
- Single-device CPU wall-clock timings without confidence intervals or energy/thermal telemetry;
  ffmpeg/Pillow are external local tools and timing includes process startup.
- No hidden split, no `CLAIMS.md` or Baseline 2026 change, no confirmatory claim; envelope
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/cpu_vision_video_audit.py \
  --out-result bench/results/wave5_u6_cpu_vision_video_audit_v2.json \
  --source-commit 0a548ae --seeds 7 --sizes 4 5 6 --repeats 3 \
  --items-per-family 2 --cell-size 16 --frames-per-item 4

python3 bench/big_bets/validate_result.py bench/results/wave5_u6_cpu_vision_video_audit_v2.json
python3 -m unittest bench.test_cpu_vision_video_audit bench.test_counterfactual_pilot bench.test_counterfactual_cross_modal -v
```
