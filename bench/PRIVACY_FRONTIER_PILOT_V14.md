# U8 Privacy–Utility–Detectability — strict calibration selection pilot v14

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V15.md`](PRIVACY_FRONTIER_PILOT_V15.md) applies the same
strict rule to the real mean-token-embedding channel: tolerant floor 0.015 already validates at
0.97, strict floor 0.100 gives 0.99 at double width — strict over-corrects when tolerant passes.
**Runner commit:** `2a7e939` (`bench/privacy_calibration_strict_selection_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_calibration_strict_selection_threat_model_v14.json`
**Threat-model SHA-256:** `962f015251e4919ba8501c4354eaa36a69c2e602f977bf2b06c3b1392c80bbba`
**Result artifact:** `bench/results/wave5_u8_privacy_calibration_strict_selection_v14.json`
**Result SHA-256:** `0d451aba71f8a704b079324e107cc3707169b97c9a54f28119cc2b3e5597ee49`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V13.md`](PRIVACY_FRONTIER_PILOT_V13.md): v13 found a
heavy-tail negative transfer (Student-t df=3: calibration 0.94, validation 0.89). This pilot
compares the tolerant floor rule (`calibration ≥ target − 0.01`) with a **strict rule**
(`calibration ≥ target`), using the same 4 non-Gaussian distributions, reference seed, 100
calibration/validation replicates (120/60), and floor grid extended to 0.20. Frozen parameters
used exactly (empty `deviations`).

## Results (validation coverage; mean width in parentheses)

| Distribution | Rule | Floor | Calibration | Validation | Width |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `student_t_df3_d5_c025` | tolerant 0.01 | 0.05 | 0.94 | 0.89 | 0.1480 |
| `student_t_df3_d5_c025` | **strict 0.00** | **0.08** | **0.98** | **0.99** | 0.1581 |
| `student_t_df5_d8_c000` | tolerant 0.01 | 0.03 | 0.97 | 0.98 | 0.1076 |
| `student_t_df5_d8_c000` | strict 0.00 | 0.03 | 0.97 | 0.98 | 0.1076 |
| `laplace_d5_c025` | tolerant 0.01 | 0.05 | 0.99 | 0.99 | 0.1195 |
| `laplace_d5_c025` | strict 0.00 | 0.05 | 0.99 | 0.99 | 0.1195 |
| `uniform_d5_c025` | tolerant 0.01 | 0.01 | 1.00 | 1.00 | 0.0303 |
| `uniform_d5_c025` | strict 0.00 | 0.01 | 1.00 | 1.00 | 0.0303 |

## Findings

- **Strict selection fixes the heavy-tail failure:** for Student-t df=3, requiring calibration
  coverage ≥ 0.95 (rather than ≥ 0.94) moves the selected floor from 0.05 to **0.08**, raises
  calibration coverage from 0.94 to 0.98, and lifts independent validation coverage from
  **0.89 to 0.99**; width grows modestly from 0.1480 to 0.1581.
- **No change for the other three distributions:** Student-t df=5 (floor 0.03, validation 0.98),
  Laplace (floor 0.05, 0.99), and uniform (floor 0.01, 1.00) have the same selected floor and
  coverage under both rules; the tolerant rule was already effectively strict there.
- **Practical takeaway:** the 0.01 calibration tolerance was the cause of the v13 heavy-tail
  transfer failure; strict target selection is a better default for this interval family, at the
  cost of slightly wider intervals on the heavy-tail case. Still a heuristic finite-sample
  correction, not a formal guarantee.

## Limits and non-claims

- Development-only synthetic non-Gaussian audit (Student-t df=3/5, Laplace, uniform); no real
  embedding/contextual features in this step; 100 replicates per seed with 120/60 rows; reference
  from the same generator; minimum-halfwidth correction is heuristic.
- No privacy/security proof, hidden split, confirmatory claim, `CLAIMS.md` change, or Baseline
  2026 change; envelope `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_calibration_strict_selection_pilot.py \
  --out-result bench/results/wave5_u8_privacy_calibration_strict_selection_v14.json \
  --source-commit 2a7e939 \
  --threat-model bench/splits/u8_privacy_calibration_strict_selection_threat_model_v14.json \
  --doc bench/PRIVACY_FRONTIER_PILOT_V14.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_calibration_strict_selection_v14.json
python3 -m unittest bench.test_privacy_calibration_strict_selection_pilot bench.test_privacy_calibration_nongaussian_pilot -v
```
