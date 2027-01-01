# U6 Counterfactual Cross-Modal — pretrained ViT-Tiny grid-encoder feasibility v3

**Status:** development-only pilot · 2027-01-01
**Runner commit:** `8256b75` (`bench/vit_tiny_grid_encoder_pilot.py`)
**Result artifact:** `bench/results/wave5_u6_vit_tiny_grid_encoder_v3.json`
**Result SHA-256:** `29819a5dde5a161eedf92d3995ecbf8d3682383142a3fb9a5cb1fe6e71ab13fc`
**Split hash:** `24c1525383d0f7d1a3fc1828255885c96ea0e37e3cf6404ffca9149b70d0da49`

Follow-up to [`COUNTERFACTUAL_CROSS_MODAL_PILOT_V2.md`](COUNTERFACTUAL_CROSS_MODAL_PILOT_V2.md):
the v2 cache scan found no vision encoder weights; v3 downloads the pinned tiny pretrained
Vision Transformer `WinKawaks/vit-tiny-patch16-224` (22.9 MB safetensors, revision
`77d1485a…`, file SHA-256 `a9146f3e…`) into the local cache and runs a pure-NumPy ViT forward
pass (12 layers, 192-D CLS embedding, no PyTorch reference parity check locally).
Development-only; JEPA track separate; no planner/multimodal/robotics claim, no video encoder
run, no hidden split, no confirmatory claim.

## Harness

- **Frames:** deterministic 4×4 synthetic grids with iid cell classes 0–4 (5-color palette),
  rendered at 16 px/cell (64×64), resized bilinearly to 224×224 and mean/std-normalized (0.5).
  Train seed `20261230` (120 grids), held-out test seed `20261231` (40 grids); one seed `[7]`.
- **Encoder:** pure-NumPy ViT-Tiny forward pass; CLS token after final LayerNorm (192-D).
- **Readout:** train-split ridge linear probe (λ=1.0, feature standardization) from the
  embedding to 16×5 cell-token one-hot targets; argmax per cell; reported cell accuracy and
  exact 4×4 grid accuracy on held-out grids.
- **Budgets compared:** raw frame 12,288 B; PNG still mean 218.6 B; deterministic 3-bit patch
  tokens 6 B (exact reconstruction ceiling 1.0, not learned); ViT payloads 768 B (fp32), 384 B
  (fp16), 32 B (PCA-16 fp16), 16 B (PCA-8 fp16).

## Results (40 held-out 4×4 grids = 640 cells)

| Condition | Feature dim | Payload bytes/item | Readout params bytes | Cell accuracy | Exact grid accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `vit_raw_fp32` | 192 | 768 | 61,760 | 0.3047 (195/640) | 0.00 (0/40) |
| `vit_raw_fp16` | 192 | 384 | 61,760 | 0.3031 (194/640) | 0.00 (0/40) |
| `vit_pca16_fp16` | 16 | 32 | 5,440 | **0.3547 (227/640)** | 0.00 (0/40) |
| `vit_pca8_fp16` | 8 | 16 | 2,880 | 0.3078 (197/640) | 0.00 (0/40) |

- **Latency:** pure-NumPy ViT-Tiny forward median **199.0 ms/frame**, mean 190.7 ms, p95
  **218.8 ms** over 160 frames (matches earlier one-frame probe ~0.2 s on this device).
- **Budgets:** PNG still mean 218.6 B (201–229 B) vs ViT payload 16–768 B; deterministic
  patch-token baseline is 6 B with exact reconstruction 1.0 (a palette decoder, not a learned
  semantic encoder); ViT is far slower than PNG/patch-token CPU baselines.

## Findings

- **Pretrained vision encoder is now runnable on-device in pure NumPy:** checkpoint downloads
  and SHA-256-verifies; the ViT-Tiny forward runs in ~0.20 s/frame (median) with finite 192-D
  CLS embeddings; no PyTorch parity check was available locally.
- **Weak but above-chance linear cell recovery:** 4×4 cell-token accuracy is 0.303–0.355 vs
  chance 0.20 across budgets; PCA-16 fp16 (32 B) is the best condition (0.3547), slightly
  above raw fp32 (0.3047), and fp16 quantization barely changes raw accuracy
  (0.3047→0.3031). Exact 4×4 grid accuracy is 0/40 for every condition.
- **Budget tradeoff:** a 16–32 B PCA-compressed ViT embedding fits below the ~219 B PNG still
  budget and above the 6 B deterministic token code, but the deterministic patch-token decoder
  is exact while the frozen-ViT linear probe only partially recovers cell tokens; this is a
  feasibility baseline for semantic encoders, not evidence of a usable planner or multimodal
  system.

## Limits and non-claims

- Development-only: one tiny pretrained ViT (`WinKawaks/vit-tiny-patch16-224`), pure-NumPy
  inference without PyTorch parity check or fine-tuning, synthetic uniform-palette 4×4 grids,
  120 train / 40 held-out grids, one seed, ridge linear probe at fixed λ=1.0, no video encoder
  run, no planner model, no JEPA/multimodal/robotics claim, no hidden split, no confirmatory
  claim, and no `CLAIMS.md` or Baseline 2026 change; envelope `development_only = true`,
  `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/vit_tiny_grid_encoder_pilot.py \
  --out-result bench/results/wave5_u6_vit_tiny_grid_encoder_v3.json \
  --source-commit f36a7a8 --seeds 7

python3 bench/big_bets/validate_result.py bench/results/wave5_u6_vit_tiny_grid_encoder_v3.json
python3 -m unittest bench.test_vit_tiny_grid_encoder_pilot -v
```
