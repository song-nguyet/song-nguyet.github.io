# U8 Privacy–Utility–Detectability — expanded six-seed calibration pooling v19

**Status:** development-only pilot · 2027-01-01
**Runner commit:** `ad4c730` (`bench/privacy_calibration_expanded_pooling_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_calibration_expanded_pooling_threat_model_v19.json`
**Threat-model SHA-256:** `0e2581cefbbdfd46989d8d734672e338003476566d7b89f9cbe7ea98d5945446`
**Result artifact:** `bench/results/wave5_u8_privacy_calibration_expanded_pooling_v19.json`
**Result SHA-256:** `a25568ab09516885921916e510a61631b9b0e8e9a2c7995a1d657d8b06ae0d0e`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V18.md`](PRIVACY_FRONTIER_PILOT_V18.md): v18 showed
systematic residual under-coverage for `student_t_df5_d5_c025` at floor 0.03 (mean validation
0.9275 across 4 seeds) despite pooled-two-seed calibration 0.965. v19 compares the same
pooled-two-seed rule against **pooled-six-seed** calibration (seeds `20270101`, `20270103`,
`20270111`–`20270114`) using four fresh validation seeds (`20270115`–`20270118`, disjoint from
v18) across the same seven non-Gaussian synthetic channels plus the real SmolLM2-135M
mean-token-embedding channel. Frozen parameters used exactly (empty `deviations`).

## Results (selected floor / calibration / validation mean (min) / seeds met / width)

| Channel | Pooled 2-seed floor / cal / val mean (min) / met / width | Pooled 6-seed floor / cal / val mean (min) / met / width |
| :--- | :--- | :--- |
| `student_t_df3_d5_c025` | 0.08 / 0.985 / 0.9825 (0.97) / 4 / 0.1619 | **0.08 / 0.985 / 0.9825 (0.97) / 4 / 0.1619** |
| `student_t_df4_d5_c025` | 0.05 / 0.990 / 0.9925 (0.98) / 4 / 0.1171 | **0.05 / 0.988 / 0.9925 (0.98) / 4 / 0.1171** |
| `student_t_df5_d5_c025` | 0.03 / 0.965 / **0.9275 (0.89) / 2 / 0.0940** | **0.05 / 1.000 / 0.9850 (0.95) / 4 / 0.1012** |
| `student_t_df5_d8_c000` | 0.05 / 0.985 / 0.9925 (0.98) / 4 / 0.1133 | **0.03 / 0.950 / 0.9675 (0.96) / 4 / 0.1080** |
| `student_t_df6_d5_c025` | 0.03 / 0.980 / 0.9750 (0.96) / 4 / 0.0814 | **0.03 / 0.975 / 0.9750 (0.96) / 4 / 0.0814** |
| `laplace_d5_c025` | 0.05 / 0.985 / 0.9950 (0.99) / 4 / 0.1210 | **0.05 / 0.993 / 0.9950 (0.99) / 4 / 0.1210** |
| `uniform_d5_c025` | 0.01 / 1.000 / 0.9975 (0.99) / 4 / 0.0301 | **0.01 / 1.000 / 0.9975 (0.99) / 4 / 0.0301** |
| `real_mean_token_embedding` | 0.015 / 0.960 / 0.9550 (0.94) / 3 / 0.0596 | **0.015 / 0.977 / 0.9550 (0.94) / 3 / 0.0596** |

Tolerant single-seed reference (floor / val mean): df3 0.05 / 0.8875 (0/4), df4 0.05 / 0.9925,
df5-d5 0.03 / 0.9275 (2/4), df5-d8 0.03 / 0.9675, df6 0.03 / 0.9750, Laplace 0.05 / 0.9950,
uniform 0.01 / 0.9975, embedding 0.015 / 0.9550 (3/4).

## Findings

- **Six-seed pooling fixes the v17/v18 df5 (5-D) residual failure without over-correcting the
  real embedding channel:** df5-d5 moves floor 0.03→0.05, validation mean 0.9275→**0.9850**
  (min 0.89→0.95, seeds met 2/4→**4/4**), width 0.0940→0.1012 (+7.7%); embedding stays at
  floor **0.015** (width 0.0596 unchanged) with calibration 0.96→0.977 and validation mean
  0.9550 (3/4, min 0.94) — no strict-style over-correction.
- **Other channels are stable:** df3, df4, df6, Laplace, uniform select identical floors with
  validation means 0.9825/0.9925/0.9750/0.9950/0.9975 (all 4/4 seeds met). df5 (8-D) selects
  floor 0.03 under six-seed calibration (cal 0.950) and still meets target on all 4 fresh
  seeds (mean 0.9675, min 0.96), slightly narrower than two-seed floor 0.05 (mean 0.9925).
- **Fresh validation seeds reproduce the pattern:** tolerant df3 (0.8875, 0/4) and tolerant /
  two-seed df5-d5 (0.9275, 2/4) still fail on the fresh 20270115–20270118 seeds, while
  six-seed pooling clears every channel with ≥4/4 seeds met except embedding (3/4, mean 0.955).
- **Practical finding:** pooling more independent calibration seeds reduces calibration
  coverage noise enough to catch the df5 5-D failure while preserving the low-width embedding
  floor; minimum-halfwidth calibration remains a heuristic finite-sample correction, not a
  formal coverage guarantee.

## Limits and non-claims

- Development-only: seven synthetic non-Gaussian channels + real mean-token-embedding channel;
  no contextual hidden-state channel in this step (v17); six calibration seeds / four fresh
  validation seeds, 100 replicates/seed (120/60); minimum-halfwidth correction is heuristic,
  not a formal guarantee; no privacy/security proof, hidden split, confirmatory claim,
  `CLAIMS.md` change, or Baseline 2026 change; envelope `development_only = true`,
  `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_calibration_expanded_pooling_pilot.py \
  --out-result bench/results/wave5_u8_privacy_calibration_expanded_pooling_v19.json \
  --source-commit ad4c730 \
  --threat-model bench/splits/u8_privacy_calibration_expanded_pooling_threat_model_v19.json \
  --doc bench/PRIVACY_FRONTIER_PILOT_V19.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_calibration_expanded_pooling_v19.json
python3 -m unittest bench.test_privacy_calibration_expanded_pooling_pilot -v
```
