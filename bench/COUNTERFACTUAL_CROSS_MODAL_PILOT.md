# U6 Counterfactual Cross-Modal — grid-size CPU feasibility pilot

**Status:** development-only pilot · 2026-12-30
**Follow-up:** [`COUNTERFACTUAL_CROSS_MODAL_PILOT_V2.md`](COUNTERFACTUAL_CROSS_MODAL_PILOT_V2.md)
audits local CPU vision/video encoding (Pillow PNG, ffmpeg libx264 MP4) and deterministic
patch-token reconstruction, and scans for cached pretrained vision encoders (none found).
**Runner commit:** `86c9e9f` (`bench/counterfactual_pilot.py`)
**Result artifact:** `bench/results/wave5_u6_counterfactual_cpu_pilot_v1.json`
**Result SHA-256:** `008ca9e0b46fa0f9a90c7a2a1c0ebe919a32e7f6c1fd3f05b6346dbc0000bf9d`
**Split hash:** `10556eb36cc0be5920c4fecf08b89b5d30b2b2e6958dabc81e33130d708ca79d`

## Harness

Deterministic 4×4, 5×5, and 6×6 counterfactual grids (3 families × 2 items each = 6 items/size),
20 latency repeats/mode; exact latent-state BFS vs coarse caption baseline vs no-sender control.
Measures verifier success, median/p95 wall-clock latency, and tracemalloc peak Python allocations.

## Results

| Grid | Mode | Success | Median ms/item | p95 ms/item | Peak Python bytes |
| :---: | :--- | ---: | ---: | ---: | ---: |
| 4×4 | `latent_relay` | 1.0000 | 0.0360 | 0.0772 | 4,096 |
| 4×4 | `text_caption` | 0.1667 | 0.0041 | 0.0043 | 1,726 |
| 4×4 | `no_sender` | 0.0000 | 0.0006 | 0.0006 | 64 |
| 5×5 | `latent_relay` | 1.0000 | 0.0593 | 0.1193 | 4,184 |
| 5×5 | `text_caption` | 0.1667 | 0.0043 | 0.0044 | 1,726 |
| 5×5 | `no_sender` | 0.0000 | 0.0006 | 0.0006 | 64 |
| 6×6 | `latent_relay` | 1.0000 | 0.0880 | 0.1715 | 4,376 |
| 6×6 | `text_caption` | 0.1667 | 0.0045 | 0.0048 | 2,046 |
| 6×6 | `no_sender` | 0.0000 | 0.0006 | 0.0006 | 64 |

Latent state BFS stays exact (1.0) and sub-0.1 ms/item median on this device while scaling with
grid size; caption baseline stays at 1/6 because its fixed Manhattan path ignores obstacles/key
positions by construction.

## Limits and non-claims

- Development-only synthetic grid harness: no pretrained vision/video encoder, no planner model,
  no multimodal or robotics claim; `jepa_track_separate = true`.
- Single-device CPU wall-clock and tracemalloc peaks are noisy; no confidence interval, hidden
  split, or confirmatory claim; no `CLAIMS.md`/Baseline 2026 change.
- Grid sizes stop at 6×6 with one deterministic obstacle/key layout per family.

## Reproduce

```bash
python3 bench/counterfactual_pilot.py \
  --out-result bench/results/wave5_u6_counterfactual_cpu_pilot_v1.json \
  --source-commit 86c9e9f --seeds 7 --sizes 4 5 6 --repeats 20

python3 bench/big_bets/validate_result.py bench/results/wave5_u6_counterfactual_cpu_pilot_v1.json
python3 -m unittest bench.test_counterfactual_pilot bench.test_counterfactual_cross_modal -v
```
