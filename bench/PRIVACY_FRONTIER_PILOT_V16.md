# U8 Privacy–Utility–Detectability — pooled two-seed calibration selection v16

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V17.md`](PRIVACY_FRONTIER_PILOT_V17.md) extends pooled
selection to Student-t df 3–6 and contextual boundary-6: df3 val 0.89→0.99, contextual floor
0.005 / val 1.000, but df5 (5-D) still validates at 0.91 despite pooled calibration 0.965.
**Runner commit:** `b44795e` (`bench/privacy_calibration_pooled_selection_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_calibration_pooled_selection_threat_model_v16.json`
**Threat-model SHA-256:** `0c650b2e3c062991e93d6be191a1bfa565d08f5df5d7e2bd14dd34e4864046a6`
**Result artifact:** `bench/results/wave5_u8_privacy_calibration_pooled_selection_v16.json`
**Result SHA-256:** `a96812b1907a02868b4cf50b5c6c8cfa6efa6f2bd5abf4e6e5f0f3328faa79e7`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V14.md`](PRIVACY_FRONTIER_PILOT_V14.md) and
[`PRIVACY_FRONTIER_PILOT_V15.md`](PRIVACY_FRONTIER_PILOT_V15.md): v14's strict rule fixed heavy-tail
Student-t df3 but v15 showed it over-corrects the real embedding channel (floor 0.100, width
0.1236). This pilot compares tolerant single-seed (seed `20270101`, ≥target−0.01), strict
single-seed (seed `20270101`, ≥target), and **pooled two-seed calibration** (mean coverage over
seeds `20270101` and `20270103`, ≥target), validated on independent seed `20270102`, across four
non-Gaussian synthetic distributions plus the real mean-token-embedding channel. Frozen
parameters used exactly (empty `deviations`).

## Results (calibration / validation coverage; validation width)

| Channel | Tolerant 0.01 floor/val | Strict 0.00 floor/val | Pooled-strict floor / pooled-cal / val (width) |
| :--- | :--- | :--- | :--- |
| `student_t_df3_d5_c025` | 0.05 / 0.89 (0.1480) | 0.08 / 0.99 (0.1581) | **0.08 / 0.985 / 0.99 (0.1581)** |
| `student_t_df5_d8_c000` | 0.03 / 0.98 (0.1076) | 0.03 / 0.98 (0.1076) | **0.05 / 0.985 / 1.00 (0.1130)** |
| `laplace_d5_c025` | 0.05 / 0.99 (0.1195) | 0.05 / 0.99 (0.1195) | **0.05 / 0.985 / 0.99 (0.1195)** |
| `uniform_d5_c025` | 0.01 / 1.00 (0.0303) | 0.01 / 1.00 (0.0303) | **0.01 / 1.00 / 1.00 (0.0303)** |
| `real_mean_token_embedding` | 0.015 / 0.97 (0.0575) | 0.10 / 0.99 (0.1236) | **0.015 / 0.96 / 0.97 (0.0575)** |

## Findings

- **Pooled two-seed selection fixes both failure modes:** on heavy-tail Student-t df3 it selects
  floor 0.08 (pooled calibration 0.985) and reaches validation **0.99**, fixing the tolerant
  under-coverage (0.89); on the real mean-token-embedding channel it keeps floor 0.015 (pooled
  calibration 0.96) and validation **0.97** at width 0.0575, avoiding strict single-seed's
  over-correction to floor 0.10 / width 0.1236.
- **Small conservative shift on Student-t df5:** pooled selection raises floor 0.03→0.05 and
  validation 0.98→1.00 with width 0.1076→0.1130; Laplace and uniform are unchanged.
- **Practical rule:** pool at least two independent calibration seeds when selecting the
  minimum-halfwidth floor; single-seed calibration is noisy enough to under-cover heavy tails
  (tolerant) or over-correct stable channels (strict). The pooled rule still over-covers the
  0.95 target in several channels and remains a heuristic finite-sample correction.

## Limits and non-claims

- Development-only synthetic non-Gaussian + mean-token-embedding audit; no contextual hidden
  state channel in this step; 100 replicates per seed (120/60); large-sample reference from the
  same generators; minimum-halfwidth correction is heuristic, not a formal guarantee.
- No privacy/security proof, hidden split, confirmatory claim, `CLAIMS.md` change, or Baseline
  2026 change; envelope `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_calibration_pooled_selection_pilot.py \
  --out-result bench/results/wave5_u8_privacy_calibration_pooled_selection_v16.json \
  --source-commit b44795e \
  --threat-model bench/splits/u8_privacy_calibration_pooled_selection_threat_model_v16.json \
  --doc bench/PRIVACY_FRONTIER_PILOT_V16.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_calibration_pooled_selection_v16.json
python3 -m unittest bench.test_privacy_calibration_pooled_selection_pilot -v
```
