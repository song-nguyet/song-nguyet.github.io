# U8 Privacy–Utility–Detectability — multi-validation-seed pooled selection v18

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V19.md`](PRIVACY_FRONTIER_PILOT_V19.md) pools six
calibration seeds across four fresh validation seeds: df5 (5-D) floor 0.03→0.05 gives validation
0.9275→0.985 (4/4), embedding stays floor 0.015 (mean 0.955, 3/4, width 0.0596), other channels
≥4/4 met.
**Runner commit:** `62afeea` (`bench/privacy_calibration_multi_validation_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_calibration_multi_validation_threat_model_v18.json`
**Threat-model SHA-256:** `4c68bf98d0ec0987d6e9e014e25de17874dea30a41758b19106eff95b7cd0fb5`
**Result artifact:** `bench/results/wave5_u8_privacy_calibration_multi_validation_v18.json`
**Result SHA-256:** `f945ddf6dc5974284de735c3988af7455da468d8d7b93f2aa6ba14c301da3ee2`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V16.md`](PRIVACY_FRONTIER_PILOT_V16.md) and
[`PRIVACY_FRONTIER_PILOT_V17.md`](PRIVACY_FRONTIER_PILOT_V17.md): scores the same floor rules
(tolerant single-seed 0.01, strict single-seed 0.00, pooled two-seed strict 0.00) across seven
non-Gaussian synthetic channels plus the real SmolLM2-135M mean-token-embedding channel on
**four independent validation seeds** (`20270102`, `20270104`, `20270105`, `20270106`;
calibration seeds `20270101` + `20270103`). This tests whether v17's single-seed under-coverage
was validation noise or systematic. Frozen parameters used exactly (empty `deviations`).

## Results (pooled-strict selected floor; mean/min coverage across 4 validation seeds)

| Channel | Ref AUC | Tolerant floor / val mean (min) | Strict floor / val mean (min) | Pooled floor / cal / val mean (min) / seeds met / width |
| :--- | ---: | :--- | :--- | :--- |
| `student_t_df3_d5_c025` | 0.9253 | 0.05 / 0.9100 (0.89) | 0.08 / 0.9875 (0.98) | **0.08 / 0.985 / 0.9875 (0.98) / 4/4 / 0.1621** |
| `student_t_df4_d5_c025` | 0.9493 | 0.05 / 0.9900 (0.97) | 0.05 / 0.9900 (0.97) | **0.05 / 0.990 / 0.9900 (0.97) / 4/4 / 0.1204** |
| `student_t_df5_d5_c025` | 0.9633 | 0.03 / 0.9275 (0.91) | 0.03 / 0.9275 (0.91) | **0.03 / 0.965 / 0.9275 (0.91) / 1/4 / 0.0940** |
| `student_t_df5_d8_c000` | 0.9634 | 0.03 / 0.9575 (0.92) | 0.03 / 0.9575 (0.92) | **0.05 / 0.985 / 0.9925 (0.98) / 4/4 / 0.1133** |
| `student_t_df6_d5_c025` | 0.9688 | 0.03 / 0.9700 (0.95) | 0.03 / 0.9700 (0.95) | **0.03 / 0.980 / 0.9700 (0.95) / 4/4 / 0.0807** |
| `laplace_d5_c025` | 0.9534 | 0.05 / 0.9950 (0.99) | 0.05 / 0.9950 (0.99) | **0.05 / 0.985 / 0.9950 (0.99) / 4/4 / 0.1201** |
| `uniform_d5_c025` | 0.9901 | 0.01 / 1.0000 (1.00) | 0.01 / 1.0000 (1.00) | **0.01 / 1.000 / 1.0000 (1.00) / 4/4 / 0.0288** |
| `real_mean_token_embedding` | 0.9900 | 0.015 / 0.9650 (0.94) | 0.10 / 0.9875 (0.97) | **0.015 / 0.960 / 0.9650 (0.94) / 3/4 / 0.0567** |

Per-seed pooled validation coverages: df3 `[0.99, 0.99, 0.98, 0.99]`; df4
`[1.00, 1.00, 0.99, 0.97]`; df5 d5 `[0.91, 0.91, 0.94, 0.95]`; df5 d8
`[1.00, 0.99, 1.00, 0.98]`; df6 `[0.97, 0.95, 0.99, 0.97]`; Laplace
`[0.99, 1.00, 1.00, 0.99]`; uniform all `1.00`; embedding `[0.97, 0.98, 0.97, 0.94]`.

## Findings

- **Two systematic under-coverages are confirmed, not single-seed noise:** tolerant df3 at
  floor 0.05 averages only **0.9100** across 4 validation seeds (0.89–0.93), and df5 (5-D,
  coupling 0.25) at floor 0.03 averages **0.9275** (0.91–0.95) with only 1/4 seeds meeting
  0.95 under all three rules — including pooled (pooled calibration 0.965).
- **Pooled selection fixes df3 and df5 (8-D):** df3 floor 0.08 gives mean 0.9875 (4/4 seeds);
  df5 (8-D, coupling 0) floor 0.05 gives mean 0.9925 (4/4 seeds) versus tolerant/strict floor
  0.03 mean 0.9575 (min 0.92).
- **Real embedding channel favors tolerant/pooled:** pooled keeps floor 0.015 at width 0.0567
  with mean validation 0.9650 (3/4 seeds; one seed 0.94), while strict over-corrects to floor
  0.100 / width 0.1232 for mean 0.9875.
- **df4, df6, Laplace, uniform stable across all four validation seeds** (means 0.99, 0.97,
  0.995, 1.00; all 4/4 seeds met).
- **Implication:** multi-validation evaluation clarifies that the pooled two-seed
  minimum-halfwidth rule has channel-dependent residual failures (df5 5-D 0.9275, embedding
  3/4 seeds) and still lacks a finite-sample coverage guarantee.

## Limits and non-claims

- Development-only synthetic non-Gaussian + mean-token-embedding audit; no contextual channel
  in this step (v17 covers boundary 6); four validation seeds × 100 replicates (120/60);
  large-sample reference from the same generators; minimum-halfwidth correction is heuristic,
  not a formal guarantee.
- No privacy/security proof, hidden split, confirmatory claim, `CLAIMS.md` change, or Baseline
  2026 change; envelope `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_calibration_multi_validation_pilot.py \
  --out-result bench/results/wave5_u8_privacy_calibration_multi_validation_v18.json \
  --source-commit 62afeea \
  --threat-model bench/splits/u8_privacy_calibration_multi_validation_threat_model_v18.json \
  --doc bench/PRIVACY_FRONTIER_PILOT_V18.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_calibration_multi_validation_v18.json
python3 -m unittest bench.test_privacy_calibration_multi_validation_pilot -v
```
