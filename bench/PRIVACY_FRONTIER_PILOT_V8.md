# U8 Privacy–Utility–Detectability — channel-specific embedding interval calibration v8

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V9.md`](PRIVACY_FRONTIER_PILOT_V9.md) tests combined
cluster+PCA defenses on the same channel: `cluster_8_pca_8` kNN 0.4914 (utility 0.9519),
`cluster_8_pca_12` NB 0.5091 / kNN 0.5175 (utility 0.9630).
**Contextual follow-up:** [`PRIVACY_FRONTIER_PILOT_V11.md`](PRIVACY_FRONTIER_PILOT_V11.md)
validates the minimum-halfwidth floor on boundary-6 contextual hidden states: floor 0.005
reaches validation coverage 1.000 (width 0.0641) vs percentile 0.550 / BCa 0.450 / smoothed
σ=0.25 0.825.
**Runner commit:** `527663d` (`bench/privacy_embedding_interval_calibration_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_embedding_interval_calibration_threat_model_v8.json`
**Threat-model SHA-256:** `d06258bb90aa189cf49acd0a3ed1280aec002a503b9e5aad189b77b0bac362f1`
**Result artifact:** `bench/results/wave5_u8_privacy_embedding_interval_calibration_v8.json`
**Result SHA-256:** `810b31d15c12bf013e55c39ecffb1b074a33668ca8879c1c850c79884e222bd9`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V7.md`](PRIVACY_FRONTIER_PILOT_V7.md): v7 showed that
synthetic-calibrated smoothing did not transfer to the real embedding channel (coverage 0.80 at
target 0.95). This pilot calibrates a **channel-specific minimum half-width floor** on the real
embedding channel's own calibration replicates and validates on an independent replicate seed.
Frozen parameters were used exactly (empty `deviations`).

## Harness

- **Channel:** cached `HuggingFaceTB/SmolLM2-135M` mean-pooled token embeddings (576-D,
  L2-normalized) on templated text; NB attacker on raw embeddings.
- **Reference:** independent 2,000 train / 2,000 held-out draw, seed `20261231`,
  `reference_auc = 0.989984`.
- **Calibration replicates:** 100 datasets (120 train / 60 held-out), base seed `20270101`
  (`replicate_seed = base_seed*10000 + 2*rep + 1`), 100 bootstrap resamples.
- **Validation replicates:** same size/count, independent base seed `20270102`.
- **Methods:** percentile, BCa, smoothed bootstrap (`sigma = 0.25`), and minimum-halfwidth
  percentile: expand each percentile interval to a symmetric radius `max(point−lo, hi−point,
  floor)` around the point AUC, clipped to `[0,1]`.
- **Calibration rule:** choose the smallest floor in `[0.005, 0.01, 0.015, 0.02, 0.03, 0.05,
  0.08, 0.1, 0.15]` whose calibration coverage is at least `target − tolerance = 0.95 − 0.01`.

## Floor calibration search (calibration seed)

| Floor | Calibration coverage | Mean CI width |
| ---: | ---: | ---: |
| 0.005 | 0.80 | 0.0622 |
| 0.010 | 0.84 | 0.0629 |
| **0.015** | **0.94** | **0.0640** |
| 0.020 | 0.94 | 0.0654 |
| 0.030 | 0.94 | 0.0696 |
| 0.050 | 0.94 | 0.0816 |
| 0.080 | 0.94 | 0.1074 |
| 0.100 | 0.98 | 0.1277 |
| 0.150 | 1.00 | 0.1781 |

Selected floor = **0.015** (smallest meeting 0.94 calibration threshold).

## Method comparison (calibration vs independent validation)

| Method | Floor / sigma | Calibration coverage | Calibration width | Validation coverage | Validation width |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `percentile` | — | 0.71 | 0.0587 | 0.71 | 0.0527 |
| `bca` | — | 0.64 | 0.0677 | 0.65 | 0.0626 |
| `smoothed_percentile` | σ=0.25 | 0.72 | 0.0757 | 0.78 | 0.0706 |
| `min_halfwidth_percentile` | floor=0.015 | **0.94** | 0.0640 | **0.97** | 0.0575 |

## Findings

- **Channel-specific floor calibration reaches the validation target:** validation coverage
  rises from 0.71 (percentile), 0.65 (BCa), and 0.78 (transferred smoothed bootstrap) to **0.97**
  with the calibrated minimum half-width floor 0.015, at a modest width increase (0.0575 vs
  0.0527 for percentile, ~9% wider; narrower than BCa 0.0626 and smoothed 0.0706).
- **Calibration data split matters:** the floor grid is selected on seed `20270101` using the
  0.95−0.01 tolerance (0.015 gives calibration coverage 0.94); independent validation seed
  `20270102` confirms 0.97 coverage. Larger floors (0.10+) also meet the target but widen
  intervals substantially (0.1277+), so the smallest sufficient floor is preferred.
- **Still heuristic, still synthetic-text embedding channel:** this is an empirical finite-sample
  calibration for the templated mean-token-embedding channel, not a formal coverage guarantee;
  it has not been validated on contextual hidden states or other data distributions, and the
  over-coverage on validation (0.97 vs 0.95) reflects the coarse 0.01 tolerance/floor grid.

## Limits and non-claims

- Development-only pilot on mean-pooled SmolLM2 token embeddings of templated synthetic text;
  100 replicate datasets per split; NB AUC metric; large-sample reference from the same synthetic
  text generator; heuristic minimum-halfwidth correction, not differential privacy or a formal
  interval theorem.
- No contextual-channel validation, no privacy/security proof, no hidden split, no confirmatory
  claim, no `CLAIMS.md` or Baseline 2026 change; envelope `development_only = true`,
  `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_embedding_interval_calibration_pilot.py \
  --out-result bench/results/wave5_u8_privacy_embedding_interval_calibration_v8.json \
  --source-commit 527663d \
  --threat-model bench/splits/u8_privacy_embedding_interval_calibration_threat_model_v8.json \
  --doc bench/PRIVACY_FRONTIER_PILOT_V8.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_embedding_interval_calibration_v8.json
python3 -m unittest bench.test_privacy_embedding_interval_calibration_pilot bench.test_privacy_embedding_calibration_pilot -v
```
