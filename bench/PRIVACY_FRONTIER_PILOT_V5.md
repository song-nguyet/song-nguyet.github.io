# U8 Privacy–Utility–Detectability — expanded contextual hidden-state pilot v5

**Status:** development-only pilot · 2026-12-30
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V6.md`](PRIVACY_FRONTIER_PILOT_V6.md) audits interval
calibration on the synthetic benchmark: sigma-calibrated smoothed bootstrap reaches validation
coverage 0.975 (width 0.0536) vs percentile 0.775 / BCa 0.855 at nominal 95%.
**Runner commit:** `7945097` (`bench/privacy_contextual_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_contextual_threat_model_v5.json`
**Threat-model SHA-256:** `ace3a6a034e89c348340d6fb9fec30120fb0e2e361a3e5211f514051976597f2`
**Result artifact:** `bench/results/wave5_u8_privacy_contextual_pilot_v5.json`
**Result SHA-256:** `a1c6b4f5bca0ca977706896bbeb69bfcee2181eca39fc2fe0a7220f8e613c579`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V4.md`](PRIVACY_FRONTIER_PILOT_V4.md): doubles the
held-out suite (120 train / 60 held-out per seed, seeds `[7, 11, 13]`), adds a `cluster_16_scrub`
defense condition, raises bootstrap resamples to 200 and coverage replicates to 200. Frozen
parameters were used exactly (empty `deviations`).

## Harness

- **Channel:** cached `HuggingFaceTB/SmolLM2-135M` final-layer contextual hidden states (boundary
  30, pre-final RMSNorm), mean-pooled over all 17 prompt tokens and L2-normalized (576-D).
- **Data:** padded-template text records, 120 train / 60 held-out rows per seed, seeds
  `[7, 11, 13]`, independent balanced utility `y` and sensitive `s` labels.
- **Conditions:** `raw`, `linear_erasure`, `cluster_8_scrub` (global linear erasure + k=8
  cluster-local sensitive-direction erasure), `cluster_16_scrub` (same with k=16), and
  `pca_16_truncate` (global linear erasure + PCA to 16 components).
- **Attackers:** fixed nearest centroid plus defense-aware diagonal Gaussian NB, ridge linear
  (λ=1.0), L2 logistic regression (λ=1.0), and k=5 cosine kNN.
- **Intervals:** 200-resample percentile bootstrap pooled across seeds plus per-seed BCa
  intervals (`ci95_bca` aggregates per-seed BCa bounds by mean).
- **Coverage check:** 200 synthetic 5-D Gaussian replicates comparing percentile and BCa coverage
  of the independent 2,000-row reference NB AUC (0.9849).

## Results (mean over 3 seeds; 95% percentile CIs in result)

| Condition | Dim | Utility | Fixed AUC | NB AUC | Ridge AUC | Logistic AUC | kNN AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | 576 | 0.8611 | 0.9974 | 0.9974 | 1.0000 | 1.0000 | 0.9211 |
| `linear_erasure` | 576 | 0.8611 | 0.5746 | 0.5056 | 0.5969 | 0.4500 | 0.6963 |
| `cluster_8_scrub` | 576 | 0.8389 | 0.3607 | 0.3607 | 0.3315 | 0.4296 | 0.5978 |
| `cluster_16_scrub` | 576 | 0.8556 | 0.4122 | 0.4122 | 0.4622 | 0.4796 | 0.7137 |
| `pca_16_truncate` | 16 | 0.8611 | 0.5076 | 0.5600 | 0.5874 | 0.6207 | 0.6237 |

Selected 95% percentile CIs: raw NB [0.980, 1.000]; linear_erasure NB [0.467, 0.533] and kNN
[0.506, 0.898]; cluster_8 NB [0.206, 0.564], ridge [0.200, 0.485], kNN [0.384, 0.790]; cluster_16
kNN [0.520, 0.894]; pca_16 kNN [0.403, 0.872]. Utility CIs remain wide (e.g., raw [0.667, 0.983],
cluster_8 [0.583, 0.983]).

Pareto frontier (maximize utility; minimize all leakage AUCs): `linear_erasure`, `cluster_8_scrub`,
`cluster_16_scrub`, `pca_16_truncate`; `raw` is dominated.

## Calibration coverage comparison (200 replicates)

| Interval method | Coverage of reference NB AUC (0.9849) | Mean CI width |
| :--- | ---: | ---: |
| Percentile bootstrap | 153/200 = 0.7650 | 0.0339 |
| BCa bootstrap | 160/200 = 0.8000 | 0.0420 |

The larger replicate count confirms the v4 calibration warning: percentile coverage is 0.7650
and BCa 0.8000 at nominal 0.95, so both interval methods under-cover by ~15–18.5 percentage points
on this synthetic check.

## Findings

- **Sensitive-label leakage is near-perfect at `raw`** (fixed/NB 0.9974, ridge/logistic 1.0000,
  cosine kNN 0.9211) while utility accuracy is 0.8611 on the larger held-out suite.
- **`cluster_8_scrub` gives the strongest leakage reduction**, lowering fixed/NB to 0.3607,
  ridge to 0.3315, logistic to 0.4296, and kNN to 0.5978, at a modest utility decrease to 0.8389
  (CIs overlap). Increasing to `cluster_16_scrub` does not improve kNN (0.7137) and is slightly
  worse on most attackers; it is not a better operating point here.
- **`pca_16_truncate` preserves utility 0.8611 and brings linear attackers to 0.51–0.62**, with
  kNN 0.6237 and much lower dimensionality (16-D), remaining on the frontier; `linear_erasure`
  keeps utility 0.8611 but leaves kNN 0.6963.
- **No method removes all leakage:** kNN remains 0.60–0.71 across defended conditions, and wide
  utility/leakage CIs reflect the small held-out sample (60 rows/seed) and finite attacker family.

## Limits and non-claims

- Development-only pilot: one small model, final-layer mean-pooled contextual hidden states of
  templated synthetic text, 120/60 rows per seed × 3 seeds; finite attacker family; linear,
  cluster, and PCA defenses are not differential privacy or formal guarantees.
- Aggregate `ci95_bca` averages per-seed BCa bounds; coverage check is on synthetic Gaussian
  replicates, not the contextual channel; both interval methods under-cover nominal 95%.
- No hidden split, no `CLAIMS.md` or Baseline 2026 change, no confirmatory claim; envelope
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_contextual_pilot.py \
  --out-result bench/results/wave5_u8_privacy_contextual_pilot_v5.json \
  --source-commit 7945097 \
  --threat-model bench/splits/u8_privacy_contextual_threat_model_v5.json \
  --doc bench/PRIVACY_FRONTIER_PILOT_V5.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_contextual_pilot_v5.json
python3 -m unittest bench.test_privacy_contextual_expanded_pilot bench.test_privacy_contextual_pilot bench.test_privacy_embedding_pilot -v
```
