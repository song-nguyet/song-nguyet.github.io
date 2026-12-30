# U8 Privacy–Utility–Detectability — adaptive-attacker sweep with frozen threat model

**Status:** development-only pilot · 2026-12-30
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V3.md`](PRIVACY_FRONTIER_PILOT_V3.md) replaces the
synthetic feature channel with real mean-pooled SmolLM2-135M token embeddings, adds logistic and
kNN adaptive attackers, and reports a bootstrap calibration-coverage check (0.7667 coverage at
nominal 0.95).
**Runner commit:** `b8bc165` (`bench/privacy_adaptive_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_adaptive_threat_model_v2.json`
**Threat-model SHA-256:** `2154cbb18525e4ed751dc518afd66d606cebb195d6ca08f0a9bf4b3a6a9c12c3`
**Result artifact:** `bench/results/wave5_u8_privacy_adaptive_sweep_v2.json`
**Result SHA-256:** `e2bbda20a7b75b716aed49e08e2d2a63ef3c319f0556f73563bcf1d2ccfcb70c`

## Frozen threat model

The threat model is pinned in `bench/splits/u8_privacy_adaptive_threat_model_v2.json` and listed
in `bench/splits/SHA256SUMS`. It fixes:

- **Data:** synthetic 5-D Gaussian-like feature rows (`utility_signal`, `private_signal`,
  `shared_utility`, `noise_a`, `noise_b`), 240 train / 120 held-out rows, three seeds
  `[7, 11, 13]`; utility label `y` is balanced, sensitive label `s` equals `y` with probability
  0.25 and is otherwise an independent balanced label.
- **Defense:** multiply the `private_signal` column by `(1 - strength)` for strengths
  `[0.0, 0.25, 0.5, 0.75, 0.9, 1.0]`; wire budget 256 bytes (constant synthetic).
- **Fixed attacker:** nearest-centroid attribute inference on raw defended features (same
  counterpart as v1).
- **Adaptive primary attacker:** diagonal Gaussian naive Bayes trained on the defended training
  rows and applied to held-out rows (`leakage_adaptive_auc`).
- **Adaptive secondary attacker:** train-standardized ridge linear regression (lambda 1.0)
  trained on the defended training rows (`leakage_adaptive_ridge_auc`).
- **Detector:** synthetic channel-vs-clean score AUC; descriptive only.
- **Intervals:** 400-resample percentile bootstrap over held-out rows per seed (AUC resampling
  stratified by sensitive label), pooled across seeds; confidence 0.95.

The CLI run uses the frozen parameters exactly (empty `deviations` in the result envelope).

## Results (mean over 3 seeds; 95% percentile bootstrap CI)

| Strength | Utility | Fixed AUC | Adaptive NB AUC | Adaptive ridge AUC | Detectability AUC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.9722 [0.933, 1.000] | 0.9806 [0.947, 0.997] | 0.9904 [0.965, 1.000] | 0.9898 [0.959, 1.000] | 0.5139 [0.495, 0.532] |
| 0.25 | 0.9861 [0.958, 1.000] | 0.9550 [0.907, 0.985] | 0.9904 [0.966, 1.000] | 0.9898 [0.959, 1.000] | 0.6425 [0.611, 0.694] |
| 0.50 | 0.9889 [0.967, 1.000] | 0.8723 [0.792, 0.932] | 0.9904 [0.966, 1.000] | 0.9898 [0.960, 1.000] | 0.8001 [0.782, 0.822] |
| 0.75 | 0.9889 [0.958, 1.000] | 0.7117 [0.610, 0.801] | 0.9904 [0.966, 1.000] | 0.9898 [0.958, 1.000] | 0.8669 [0.834, 0.901] |
| 0.90 | 0.9889 [0.958, 1.000] | 0.6447 [0.535, 0.751] | 0.9904 [0.966, 1.000] | 0.9898 [0.957, 1.000] | 0.9290 [0.924, 0.934] |
| 1.00 | 0.9889 [0.958, 1.000] | 0.6303 [0.515, 0.738] | 0.6088 [0.465, 0.730] | 0.6242 [0.511, 0.741] | 0.9243 [0.919, 0.928] |

Pareto frontier (maximize utility; minimize adaptive NB leakage, fixed leakage, detectability,
bytes): `0.00, 0.25, 0.50, 0.75, 1.00`. Strength `0.90` is dominated by `1.00` (same utility,
lower leakage and slightly lower detectability). Utility stays statistically flat across the
sweep (overlapping intervals).

## Findings

- **Adaptive attackers neutralize partial scrubbing.** For strengths 0.00–0.90, both the
  Gaussian NB and ridge-linear attackers keep held-out attribute-inference AUC at ~0.990 by
  rescaling the shrunken `private_signal` column; the fixed nearest-centroid attacker alone
  would misleadingly suggest leakage dropping to 0.645 at strength 0.90.
- **Only complete removal reduces adaptive leakage, and not to chance.** At strength 1.00
  (`private_signal` zeroed), adaptive NB AUC drops to 0.609 and ridge to 0.624; residual >0.5
  leakage is expected because `s` is coupled to `y` 25% of the time and the shared utility signal
  remains observable.
- **Detectability rises with scrub strength** (0.514 → 0.924) in the synthetic detector model,
  and utility accuracy is preserved (slightly higher at nonzero strengths within overlapping
  CIs). There is no single dominating point across utility, leakage, detectability, and bytes.

## Limits and non-claims

- Development-only synthetic feature channel: hand-built data, finite attacker family, synthetic
  detector. Not a real latent model or deployed protocol, and not a proof against arbitrary
  adaptive adversaries.
- Bootstrap intervals are descriptive only; no hidden split; no significance-test or
  confirmatory claim; envelope `development_only=true`, `confirmatory_claim=false`.
- No `CLAIMS.md` or Baseline 2026 change, and no production privacy/security guarantee.

## Reproduce

```bash
python3 bench/privacy_adaptive_pilot.py \
  --out-result bench/results/wave5_u8_privacy_adaptive_sweep_v2.json \
  --source-commit b8bc165 --seeds 7 11 13 --n-train 240 --n-test 120 \
  --bootstrap-resamples 400

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_adaptive_sweep_v2.json
python3 -m unittest bench.test_privacy_adaptive_pilot -v
```
