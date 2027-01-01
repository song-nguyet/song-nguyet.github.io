# U8 Privacy–Utility–Detectability — non-Gaussian calibration robustness v13

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V14.md`](PRIVACY_FRONTIER_PILOT_V14.md) replaces the
0.01 calibration tolerance with strict ≥0.95 selection: Student-t df=3 floor 0.05→0.08 and
validation coverage 0.89→0.99; other distributions unchanged.
**Runner commit:** `295b8c4` (`bench/privacy_calibration_nongaussian_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_calibration_nongaussian_threat_model_v13.json`
**Threat-model SHA-256:** `98b4233adc1610d147774ba540d149b40e042c48d9fed341da86ec4d7552cf8e`
**Result artifact:** `bench/results/wave5_u8_privacy_calibration_nongaussian_v13.json`
**Result SHA-256:** `8a0b9602e5f5d636203eb3a62645499b47f2a28eae158348c27db9d4d8594b7b`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V12.md`](PRIVACY_FRONTIER_PILOT_V12.md): extends the
calibration robustness check to **non-Gaussian** feature noise — Student-t heavy-tail (df=3 and
df=5), Laplace, and uniform — using the same calibration seed `20270101`, validation seed
`20270102`, 100 replicates (120/60), and 2,000-row reference per distribution. Frozen parameters
used exactly (empty `deviations`).

## Results by distribution (validation coverage; mean width in parentheses)

| Distribution | Ref AUC | Selected floor | Percentile | BCa | Smoothed σ=0.25 | Min-halfwidth cal / val |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `student_t_df3_d5_c025` | 0.9253 | 0.050 | 0.84 (0.1355) | 0.88 (0.1461) | 0.85 (0.1479) | 0.94 / **0.89** (0.1480) |
| `student_t_df5_d8_c000` | 0.9634 | 0.030 | 0.86 (0.0993) | 0.85 (0.1105) | 0.90 (0.1090) | 0.97 / **0.98** (0.1076) |
| `laplace_d5_c025` | 0.9534 | 0.050 | 0.88 (0.1070) | 0.87 (0.1190) | 0.91 (0.1165) | 0.99 / **0.99** (0.1195) |
| `uniform_d5_c025` | 0.9901 | 0.010 | 0.84 (0.0284) | 0.86 (0.0359) | 0.96 (0.0482) | 1.00 / **1.00** (0.0303) |

## Findings

- **Calibration transfers to 3 of 4 non-Gaussian distributions:** Student-t df=5 (validation
  0.98), Laplace (0.99), and uniform (1.00) reach the 0.95 target with the selected floor;
  percentile (0.84–0.88), BCa (0.85–0.87), and smoothed σ=0.25 (0.85–0.96) under-cover or barely
  reach it depending on distribution.
- **Heavy-tailed Student-t df=3 is a negative transfer case:** the selected floor 0.05 gives
  calibration coverage 0.94 (meeting the 0.95−0.01 tolerance), but independent validation
  coverage is only **0.89**; percentile 0.84, BCa 0.88, smoothed 0.85 all fail too. Heavy tails
  inflate interval widths (0.135–0.148) and the calibration seed overestimates transfer.
- **Widths track noise family:** uniform has the smallest intervals (~0.030) and heavy-tail
  Student-t the largest (~0.148); Laplace/Student-t df=5 are intermediate (~0.108–0.120).
- **Robustness is not universal:** channel-specific floor calibration is not a formal guarantee;
  calibration-to-validation transfer can fail under heavy-tailed distributions even when the
  calibration split meets the tolerance.

## Limits and non-claims

- Development-only synthetic non-Gaussian robustness audit (Student-t, Laplace, uniform);
  no real embedding/contextual features in this step; 100 replicates per seed with 120/60 rows;
  large-sample reference from the same generator; minimum-halfwidth correction is heuristic.
- No privacy/security proof, hidden split, confirmatory claim, `CLAIMS.md` change, or Baseline
  2026 change; envelope `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_calibration_nongaussian_pilot.py \
  --out-result bench/results/wave5_u8_privacy_calibration_nongaussian_v13.json \
  --source-commit 295b8c4 \
  --threat-model bench/splits/u8_privacy_calibration_nongaussian_threat_model_v13.json \
  --doc bench/PRIVACY_FRONTIER_PILOT_V13.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_calibration_nongaussian_v13.json
python3 -m unittest bench.test_privacy_calibration_nongaussian_pilot bench.test_privacy_calibration_robustness_pilot -v
```
