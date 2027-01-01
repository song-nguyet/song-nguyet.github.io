# U8 Privacy–Utility–Detectability — calibration/smoothed-bootstrap audit v6

**Status:** development-only pilot · 2026-12-31
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V7.md`](PRIVACY_FRONTIER_PILOT_V7.md) tests transfer to a
real embedding channel: sigma=0.25 smoothed bootstrap reaches validation coverage 0.800 vs
percentile 0.740 / BCa 0.660 on mean SmolLM2 embeddings (target 0.95 not met), while
`pca_16_truncate`/`cluster_8_scrub` reduce kNN/linear leakage.
**Runner commit:** `23fa0de` (`bench/privacy_calibration_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_calibration_threat_model_v6.json`
**Threat-model SHA-256:** `6b28d431cbd1942f38098656a9e651f35836d6e6b86eeaee3115b0f7ba0f3745`
**Result artifact:** `bench/results/wave5_u8_privacy_calibration_audit_v6.json`
**Result SHA-256:** `17322baa8c6eaa1272dae01540fb9e2fbf04296c3e363e8a81bfc71df41112b9`

Follow-up to the calibration warnings in [`PRIVACY_FRONTIER_PILOT_V4.md`](PRIVACY_FRONTIER_PILOT_V4.md)
and [`PRIVACY_FRONTIER_PILOT_V5.md`](PRIVACY_FRONTIER_PILOT_V5.md): audits percentile, BCa, and
a **smoothed (jittered) bootstrap** on the v2 synthetic 5-D Gaussian benchmark, choosing the
smoothing parameter `sigma` on one calibration seed and evaluating on an independent validation
seed. Frozen parameters were used exactly (empty `deviations`).

## Problem diagnosed

On 200 calibration replicates (120 train / 60 held-out, 100 bootstrap resamples; independent
2,000-row reference NB AUC = **0.984947**), ordinary percentile coverage was **0.765** and BCa
**0.800** at nominal 95%. All misses were intervals whose lower bound exceeded the reference
AUC (0 misses high), and 18/200 bootstraps were degenerate at AUC = 1.0 — ordinary resampling
cannot move away from a boundary where scores perfectly separate classes.

## Method

- **Smoothed bootstrap:** each bootstrap resample draws positive/negative scores with replacement
  and adds independent Gaussian score jitter of scale `sigma × std(scores)` before AUC
  computation (vectorized, deterministic per replicate seed).
- **Calibration/validation split:** calibration replicates seed `20261230`; validation
  replicates seed `20261231`; both 200 replicates, 120/60 rows, 100 bootstrap resamples,
  reference rows 2,000, target coverage 0.95.
- **Selection rule:** smallest `sigma` in the frozen grid whose calibration coverage is at least
  the target.

## Sigma calibration search (calibration seed)

| Sigma | Calibration coverage | Mean CI width |
| ---: | ---: | ---: |
| 0.05 | 0.775 | 0.0348 |
| 0.10 | 0.800 | 0.0368 |
| 0.15 | 0.880 | 0.0404 |
| 0.20 | 0.930 | 0.0457 |
| **0.25** | **0.980** | **0.0519** |
| 0.30 | 0.990 | 0.0592 |
| 0.35 | 0.985 | 0.0679 |
| 0.40 | 0.965 | 0.0766 |
| 0.45 | 0.880 | 0.0861 |
| 0.50 | 0.780 | 0.0961 |

Selected sigma = **0.25** (first grid point with calibration coverage ≥ 0.95).

## Method comparison (calibration vs independent validation)

| Method | Sigma | Calibration coverage | Calibration width | Validation coverage | Validation width |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `percentile` | — | 0.765 | 0.0339 | 0.775 | 0.0366 |
| `bca` | — | 0.800 | 0.0420 | 0.855 | 0.0458 |
| `smoothed_percentile` | 0.25 | **0.980** | 0.0519 | **0.975** | 0.0536 |

## Findings

- **Smoothed bootstrap fixes the boundary under-coverage on the synthetic benchmark:**
  validation coverage rises from **0.775** (percentile) and **0.855** (BCa) to **0.975** at
  nominal 0.95 with independent validation replicates; selected sigma 0.25 was calibrated on a
  separate seed.
- **Cost is wider intervals:** validation mean width grows from 0.0366 (percentile) / 0.0458
  (BCa) to 0.0536 (smoothed), ~47% wider than percentile. Validation coverage slightly
  over-covers (0.975 vs 0.95), and very large sigma (>0.4) degrades coverage again because
  intervals become overly wide.
- **Scope is synthetic only:** the method is a heuristic boundary-aware interval correction on the
  v2 Gaussian generator; it has not yet been validated on the real embedding/contextual privacy
  channels and is not a formal finite-sample coverage guarantee.

## Limits and non-claims

- Development-only interval-calibration audit on the synthetic 5-D Gaussian attribute-inference
  benchmark; no neural model or real channel is run; smoothed bootstrap is heuristic, not
  differential privacy or a formal coverage theorem.
- No hidden split, no privacy/security proof, no confirmatory claim, no `CLAIMS.md` or Baseline
  2026 change; envelope `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_calibration_pilot.py \
  --out-result bench/results/wave5_u8_privacy_calibration_audit_v6.json \
  --source-commit 23fa0de \
  --threat-model bench/splits/u8_privacy_calibration_threat_model_v6.json \
  --doc bench/PRIVACY_FRONTIER_PILOT_V6.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_calibration_audit_v6.json
python3 -m unittest bench.test_privacy_calibration_pilot bench.test_privacy_contextual_pilot bench.test_privacy_embedding_pilot -v
```
