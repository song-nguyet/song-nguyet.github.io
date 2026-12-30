# U8 Privacy–Utility–Detectability — contextual hidden-state pilot v4

**Status:** development-only pilot · 2026-12-30
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V5.md`](PRIVACY_FRONTIER_PILOT_V5.md) expands to 120
train / 60 held-out per seed, adds `cluster_16_scrub`, and confirms interval under-coverage over
200 replicates (percentile 0.7650, BCa 0.8000 at nominal 95%).
**Runner commit:** `e7ec36f` (`bench/privacy_contextual_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_contextual_threat_model_v4.json`
**Threat-model SHA-256:** `ea66d6a0defce0eed09c471e5f8ddeb6150162ed793da584fdf196b9435a0b76`
**Result artifact:** `bench/results/wave5_u8_privacy_contextual_pilot_v4.json`
**Result SHA-256:** `ba903a5b9ad864c03d6e9e9c87c1c5bec4faff6d3a159328123d03736ac06fd1`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V3.md`](PRIVACY_FRONTIER_PILOT_V3.md): replaces
mean-pooled token embeddings with **final-layer contextual hidden states**, compares a nonlinear
cluster-scrub and PCA-truncation defense against linear erasure, and evaluates percentile vs BCa
bootstrap intervals in the calibration coverage check. Frozen parameters were used exactly
(empty `deviations`).

## Harness

- **Channel:** cached `HuggingFaceTB/SmolLM2-135M` final-layer contextual hidden states (boundary
  30, pre-final RMSNorm), mean-pooled over all 17 prompt tokens and L2-normalized (576-D). Padded
  3-digit index (`Case 007: an application from France was approved by the review board.`) keeps
  every template prompt at 17 tokens across all country/status combinations.
- **Data:** 60 train / 30 held-out rows per seed, seeds `[7, 11, 13]`, independent balanced
  utility `y` and sensitive `s` labels.
- **Defense conditions:**
  - `raw` — no defense;
  - `linear_erasure` — train-fit unit sensitive mean-difference direction projection removal;
  - `cluster_8_scrub` — global linear erasure followed by deterministic k-means (k=8) on defended
    train embeddings and per-cluster sensitive-direction erasure;
  - `pca_16_truncate` — global linear erasure followed by train-fit PCA truncation to 16
    components.
- **Attackers:** fixed nearest centroid plus defense-aware diagonal Gaussian NB, ridge linear
  (λ=1.0), L2 logistic regression (λ=1.0, 300 gradient steps), and k=5 cosine kNN.
- **Intervals:** 100-resample percentile bootstrap pooled across seeds; per-seed BCa intervals
  also computed (aggregate `ci95_bca` is the mean of per-seed BCa bounds, descriptive only).
- **Coverage check:** 60 synthetic 5-D Gaussian replicates (120/60, 100 resamples) comparing
  percentile and BCa coverage of the independent 2,000-row reference NB AUC (0.9849).

## Results (mean over 3 seeds; small held-out n=30/seed → wide CIs in result)

| Condition | Dim | Utility | Fixed AUC | NB AUC | Ridge AUC | Logistic AUC | kNN AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | 576 | 0.9889 | 0.9689 | 0.9689 | 1.0000 | 1.0000 | 0.9052 |
| `linear_erasure` | 576 | 0.9556 | 0.5659 | 0.5222 | 0.6119 | 0.5481 | 0.7007 |
| `cluster_8_scrub` | 576 | 0.9778 | 0.4222 | 0.4222 | 0.4237 | 0.5481 | 0.6104 |
| `pca_16_truncate` | 16 | 0.9556 | 0.2948 | 0.4622 | 0.3185 | 0.2948 | 0.6844 |

Selected 95% percentile CIs: raw NB [0.840, 1.000]; linear_erasure kNN [0.427, 0.898];
cluster_8_scrub NB [0.127, 0.787] and kNN [0.298, 0.858]; pca_16_truncate fixed [0.111, 0.496]
and kNN [0.487, 0.862]. BCa intervals are broader (coverage check mean width 0.0408 vs 0.0328 for
percentile) and remain wide given only 30 held-out rows per seed.

Pareto frontier (maximize utility; minimize all leakage AUCs): `raw`, `cluster_8_scrub`,
`pca_16_truncate`; `linear_erasure` is dominated.

## Calibration coverage comparison

| Interval method | Coverage of reference NB AUC (0.9849) | Mean CI width |
| :--- | ---: | ---: |
| Percentile bootstrap | 46/60 = 0.7667 | 0.0328 |
| BCa bootstrap | 48/60 = 0.8000 | 0.0408 |

BCa improves coverage slightly (+3.3 pp) at the cost of wider intervals, but both remain well
below the nominal 0.95 on this check; intervals in this pilot are descriptive and not calibrated
for confirmatory use.

## Findings

- **Contextual hidden states replicate strong sensitive-label leakage:** at `raw`, utility is
  0.9889 while NB AUC is 0.9689, ridge/logistic are 1.0000, and cosine kNN is 0.9052.
- **Nonlinear cluster scrub dominates linear erasure in this pilot:** it keeps higher utility
  (0.9778 vs 0.9556) while lowering NB (0.4222 vs 0.5222), ridge (0.4237 vs 0.6119), and kNN
  (0.6104 vs 0.7007) AUCs; logistic is equal at 0.5481. Residual kNN leakage remains above 0.5.
- **PCA-16 truncation lowers several linear-attacker AUCs (0.29–0.46) with utility 0.9556**, but
  cosine kNN remains 0.6844; results are on small held-out samples with wide intervals.
- **Interval calibration remains below nominal:** percentile 0.7667 → BCa 0.8000 coverage at
  nominal 0.95 on the synthetic replicate check; no calibrated-interval claim is made.

## Limits and non-claims

- Development-only pilot: one small model, final-layer mean-pooled contextual hidden states of
  templated synthetic text, 60/30 rows per seed × 3 seeds, finite attacker family, and linear/
  cluster/PCA defenses; none is differential privacy or a formal privacy/security guarantee.
- Wide finite-sample CIs; aggregate BCa bounds are averages of per-seed BCa bounds, not a formal
  pooled BCa interval; coverage check is on synthetic Gaussian replicates, not the contextual
  channel.
- No hidden split, no `CLAIMS.md` or Baseline 2026 change, no confirmatory claim; envelope
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_contextual_pilot.py \
  --out-result bench/results/wave5_u8_privacy_contextual_pilot_v4.json \
  --source-commit e7ec36f

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_contextual_pilot_v4.json
python3 -m unittest bench.test_privacy_contextual_pilot bench.test_privacy_embedding_pilot bench.test_privacy_adaptive_pilot -v
```
