# U8 Privacy–Utility–Detectability — calibration robustness across distributions v12

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V13.md`](PRIVACY_FRONTIER_PILOT_V13.md) tests
non-Gaussian distributions: Student-t df=5 0.98, Laplace 0.99, uniform 1.00 validate above
target, but heavy-tailed Student-t df=3 calibration 0.94 validates at only 0.89.
**Runner commit:** `5aa31d0` (`bench/privacy_calibration_robustness_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_calibration_robustness_threat_model_v12.json`
**Threat-model SHA-256:** `a310a7950fc261ef54a46d5f90e4df5b420af8f2782565b55510e2765b62b2f5`
**Result artifact:** `bench/results/wave5_u8_privacy_calibration_robustness_v12.json`
**Result SHA-256:** `d798ca643da2eca9182c03a11052c12187db15a20e36c47088960832921e1317`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V11.md`](PRIVACY_FRONTIER_PILOT_V11.md): checks whether
minimum-halfwidth interval calibration generalizes across synthetic Gaussian distributions with
different feature dimensions and label coupling. Frozen parameters used exactly (empty
`deviations`).

## Harness

- **Distributions:** `gaussian_d5_c025` (5-D, coupling 0.25), `gaussian_d5_c000` (5-D,
  independent labels), `gaussian_d8_c025` (8-D), `gaussian_d3_c025` (3-D); utility/private/shared
  feature generator as v2 with balanced y and s.
- **Reference:** independent 2,000/2,000 draw per distribution, seed `20261231`; reference NB
  AUCs **0.9889, 0.9899, 0.9896, 0.9869**.
- **Calibration/validation:** 100 replicate datasets per seed (120/60, 100 bootstrap resamples);
  calibration seed `20270101`, validation seed `20270102`.
- **Methods:** percentile, BCa, smoothed bootstrap (`sigma = 0.25`), min-halfwidth percentile
  (`floor_grid = 0.005–0.15`, target 0.95 ± 0.01).

## Results by distribution (validation coverage; mean width in parentheses)

| Distribution | Ref AUC | Selected floor | Percentile | BCa | Smoothed σ=0.25 | Min-halfwidth |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gaussian_d5_c025` | 0.9889 | 0.015 | 0.81 (0.0305) | 0.88 (0.0394) | 0.97 (0.0474) | **1.00 (0.0336)** |
| `gaussian_d5_c000` | 0.9899 | 0.015 | 0.81 (0.0337) | 0.82 (0.0421) | 0.97 (0.0512) | **1.00 (0.0371)** |
| `gaussian_d8_c025` | 0.9896 | 0.015 | 0.85 (0.0378) | 0.87 (0.0471) | 0.96 (0.0537) | **1.00 (0.0406)** |
| `gaussian_d3_c025` | 0.9869 | 0.015 | 0.83 (0.0361) | 0.90 (0.0447) | 0.97 (0.0531) | **0.99 (0.0386)** |

Calibration coverage for the selected floor: 1.00, 1.00, 0.99, 1.00 respectively; the same floor
0.015 is selected in all four distributions.

## Findings

- **Floor calibration is stable across feature dimension and label coupling:** all four
  distributions select the same minimum half-width floor (0.015) and reach validation coverage
  **0.99–1.00** (calibration 0.99–1.00), while percentile (0.81–0.85) and BCa (0.82–0.90)
  under-cover.
- **Width comparison:** calibrated intervals (0.0336–0.0406) are narrower than transferred
  smoothed bootstrap (0.0474–0.0537) and BCa (0.0394–0.0471) while achieving higher coverage;
  smoothed σ=0.25 itself reaches 0.96–0.97 validation coverage at wider widths.
- **Over-coverage and heuristic caveat:** the calibrated method over-covers the 0.95 target in
  this grid (99–100%) and is a finite-sample empirical correction on synthetic Gaussians, not a
  formal guarantee or a real-channel validation.

## Limits and non-claims

- Development-only synthetic Gaussian robustness audit; no real embedding/contextual features in
  this step; 100 replicate datasets per seed with 120/60 rows; large-sample reference from the
  same generator; minimum-halfwidth correction is heuristic.
- No privacy/security proof, hidden split, confirmatory claim, `CLAIMS.md` change, or Baseline
  2026 change; envelope `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_calibration_robustness_pilot.py \
  --out-result bench/results/wave5_u8_privacy_calibration_robustness_v12.json \
  --source-commit 5aa31d0 \
  --threat-model bench/splits/u8_privacy_calibration_robustness_threat_model_v12.json \
  --doc bench/PRIVACY_FRONTIER_PILOT_V12.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_calibration_robustness_v12.json
python3 -m unittest bench.test_privacy_calibration_robustness_pilot bench.test_privacy_calibration_pilot -v
```
