# U8 Privacy–Utility–Detectability — contextual boundary-6 interval calibration v11

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V12.md`](PRIVACY_FRONTIER_PILOT_V12.md) checks
distribution robustness across 3/5/8-D Gaussians and coupling 0.0/0.25: floor 0.015 selected in
all four, validation coverage 0.99–1.00.
**Runner commit:** `49e74dd` (`bench/privacy_embedding_interval_calibration_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_contextual_interval_calibration_threat_model_v11.json`
**Threat-model SHA-256:** `3662de1a58a1d09b3a7d4f4ad873d288f7ea40c47dc651d48c23548de4d35711`
**Result artifact:** `bench/results/wave5_u8_privacy_contextual_interval_calibration_v11.json`
**Result SHA-256:** `17c61472a8851fc1a668bf4406a2c85904149606f9251363190532ab9140ed8f`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V8.md`](PRIVACY_FRONTIER_PILOT_V8.md): validates the
channel-specific minimum-halfwidth interval calibration on a **mid-layer contextual hidden-state
channel** using early-stop SmolLM2 forward through layers 0–5 (boundary 6), mean-pooled over all
17 prompt tokens and L2-normalized (576-D). Boundary 6 contextual states retain strong sensitive
signal (exploratory NB AUC ~0.99) while running ~5× faster than full 30-layer states, making
independent replicate coverage feasible. Frozen parameters used exactly (empty `deviations`).

## Harness

- **Channel:** SmolLM2-135M boundary-6 contextual hidden states (after layers 0–5,
  mean-pooled over 17 tokens, L2-normalized).
- **Reference:** independent 400/400 contextual draw, seed `20261231`, reference NB AUC =
  **0.998450**.
- **Calibration replicates:** 40 independent datasets (50 train / 30 held-out), base seed
  `20270101`, 100 bootstrap resamples.
- **Validation replicates:** 40 independent datasets, base seed `20270102`.
- **Methods:** percentile, BCa, smoothed bootstrap (`sigma = 0.25`), and minimum-halfwidth
  percentile (`floor` grid `0.005–0.15`, target `0.95 ± 0.01`).

## Floor calibration search (calibration seed, 40 replicates)

| Floor | Calibration coverage | Mean CI width |
| ---: | ---: | ---: |
| **0.005** | **0.975** | **0.0570** |
| 0.010 | 0.975 | 0.0591 |
| 0.015 | 0.975 | 0.0613 |
| 0.020 | 0.975 | 0.0635 |
| 0.030 | 0.975 | 0.0686 |
| 0.050 | 0.975 | 0.0806 |
| 0.080 | 0.975 | 0.1038 |
| 0.100 | 0.975 | 0.1211 |
| 0.150 | 1.000 | 0.1693 |

Selected floor = **0.005** (smallest grid floor; calibration coverage 0.975 ≥ 0.94 threshold).

## Method comparison (calibration vs independent validation)

| Method | Floor / sigma | Calibration coverage | Calibration width | Validation coverage | Validation width |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `percentile` | — | 0.475 | 0.0538 | 0.550 | 0.0612 |
| `bca` | — | 0.400 | 0.0714 | 0.450 | 0.0797 |
| `smoothed_percentile` | σ=0.25 | 0.850 | 0.0801 | 0.825 | 0.0887 |
| `min_halfwidth_percentile` | floor=0.005 | **0.975** | 0.0570 | **1.000** | 0.0641 |

## Findings

- **Minimum-halfwidth floor calibration transfers to the contextual channel:** on the
  boundary-6 contextual channel, percentile/BCa coverage is only 0.55/0.45 and transferred
  smoothed bootstrap 0.825; the calibrated floor (0.005, smallest grid value meeting the
  calibration threshold) reaches **1.000 validation coverage** (40/40) with mean width 0.0641
  (vs percentile 0.0612, BCa 0.0797, smoothed 0.0887).
- **Boundary reference is high and degenerate intervals dominate the failure:** reference AUC
  0.99845 with n_test=30/seed makes ordinary percentile/BCa intervals miss high; expanding
  symmetric interval radius to a small minimum floor fixes coverage at low width cost.
- **Over-coverage and grid-boundary caveat:** calibration 0.975 and validation 1.000 exceed the
  0.95 target; floor 0.005 is the smallest grid point, so a smaller floor might also suffice and
  the calibration is coarse (40 replicates, n_test=30). This is heuristic channel-specific
  calibration on templated synthetic text, not a formal coverage guarantee.

## Limits and non-claims

- Development-only pilot: boundary-6 contextual hidden states of one small model on templated
  synthetic text, 40 replicate datasets per seed with 50/30 rows, large-sample reference from the
  same generator; early-stop boundary 6 states are mid-layer contextual features, not full
  30-layer states.
- Heuristic minimum-halfwidth correction; no privacy/security proof, hidden split,
  confirmatory claim, `CLAIMS.md` change, or Baseline 2026 change; envelope
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_embedding_interval_calibration_pilot.py \
  --out-result bench/results/wave5_u8_privacy_contextual_interval_calibration_v11.json \
  --source-commit 49e74dd \
  --threat-model bench/splits/u8_privacy_contextual_interval_calibration_threat_model_v11.json \
  --channel contextual --doc bench/PRIVACY_FRONTIER_PILOT_V11.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_contextual_interval_calibration_v11.json
python3 -m unittest bench.test_privacy_contextual_interval_calibration_pilot bench.test_privacy_embedding_interval_calibration_pilot -v
```
