# U8 Privacy–Utility–Detectability — real-embedding calibration + defense sweep v7

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V8.md`](PRIVACY_FRONTIER_PILOT_V8.md) calibrates a
channel-specific minimum half-width floor on real embedding replicates: floor 0.015 reaches
validation coverage 0.97 (width 0.0575) vs percentile 0.71 / BCa 0.65 / smoothed σ=0.25 0.78.
**Runner commit:** `879aeb5` (`bench/privacy_embedding_calibration_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_embedding_calibration_threat_model_v7.json`
**Threat-model SHA-256:** `4ffc89d2b6ff63c81d13e628996c8d52cad359065acebb44b9d6abfb1b27c446`
**Result artifact:** `bench/results/wave5_u8_privacy_embedding_calibration_pilot_v7.json`
**Result SHA-256:** `8675b57f30f8e89973a2627a68ec2ad5bc841283f8961f7dcd09cc1df11f1cd7`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V6.md`](PRIVACY_FRONTIER_PILOT_V6.md): validates the
v6 interval calibration on a **real pretrained embedding channel** and sweeps defense conditions
against kNN residual leakage. Frozen parameters were used exactly (empty `deviations`).

## Harness

- **Channel:** cached `HuggingFaceTB/SmolLM2-135M` mean-pooled token embeddings (576-D,
  L2-normalized; real token embedding rows cached in memory for repeated templated texts).
- **Defense sweep:** 180 train / 90 held-out rows per seed × 3 seeds (`7, 11, 13`), 7 conditions
  (`raw`, `linear_erasure`, `cluster_4_scrub`, `cluster_8_scrub`, `cluster_12_scrub`,
  `cluster_16_scrub`, `pca_16_truncate`), 5 attackers (fixed centroid + Gaussian NB, ridge,
  logistic, cosine kNN), 100-resample percentile bootstrap CIs pooled across seeds.
- **Interval validation:** raw embedding channel, large-sample reference NB AUC from independent
  2,000 train / 2,000 held-out draw (`reference_auc = 0.989984`), 100 independent replicate
  datasets (120/60), 100 bootstrap resamples, target coverage 0.95; percentile, BCa, and v6
  smoothed bootstrap with fixed `sigma = 0.25`.

## Defense sweep (mean over 3 seeds; 95% percentile CIs in result)

| Condition | Dim | Utility | Fixed AUC | NB AUC | Ridge AUC | Logistic AUC | kNN AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | 576 | 1.0000 | 0.9873 | 0.9873 | 1.0000 | 1.0000 | 0.9118 |
| `linear_erasure` | 576 | 1.0000 | 0.4910 | 0.4817 | 0.4669 | 0.5249 | 0.6765 |
| `cluster_4_scrub` | 576 | 0.9815 | 0.4841 | 0.4841 | 0.4818 | 0.4685 | 0.6464 |
| `cluster_8_scrub` | 576 | 0.9667 | 0.4402 | 0.4402 | 0.4115 | 0.4007 | 0.6082 |
| `cluster_12_scrub` | 576 | 0.9852 | 0.4260 | 0.4260 | 0.4160 | 0.5304 | 0.6278 |
| `cluster_16_scrub` | 576 | 0.9926 | 0.4380 | 0.4380 | 0.3977 | 0.4176 | 0.6170 |
| `pca_16_truncate` | 16 | 1.0000 | 0.4976 | 0.5763 | 0.5572 | 0.5644 | 0.5995 |

Selected 95% percentile CIs: raw NB [0.941, 1.000]; linear_erasure NB [0.422, 0.532], kNN
[0.511, 0.839]; cluster_8 NB [0.327, 0.549], kNN [0.458, 0.778]; pca_16 kNN [0.468, 0.718].
Pareto frontier: `linear_erasure`, `cluster_8_scrub`, `cluster_12_scrub`, `cluster_16_scrub`,
`pca_16_truncate`; `raw` and `cluster_4_scrub` are dominated.

## Interval validation on raw real-embedding channel (reference AUC 0.989984)

| Method | Sigma | Coverage (100 replicates) | Mean CI width | Met 0.95 target |
| :--- | ---: | ---: | ---: | :--- |
| `percentile` | — | 0.740 | 0.0509 | no |
| `bca` | — | 0.660 | 0.0601 | no |
| `smoothed_percentile` | 0.25 | 0.800 | 0.0683 | no |

## Findings

- **Defenses reduce kNN residual but do not remove it:** linear erasure lowers NB/ridge/logistic
  to 0.47–0.52 while kNN stays 0.6765; `pca_16_truncate` keeps utility 1.0 and gives the lowest
  kNN (0.5995) with 16-D embeddings; `cluster_8_scrub` gives the lowest NB/ridge/logistic
  (0.44/0.41/0.40) at lower utility 0.9667 and kNN 0.6082. All kNN AUCs remain above 0.5.
- **Interval calibration does not transfer from synthetic to real embeddings:** `sigma=0.25`
  calibrated on the v6 synthetic Gaussian benchmark lifts real-channel coverage only from 0.740
  (percentile) and 0.660 (BCa) to **0.800** (width 0.0683), well below the 0.95 target. All three
  methods fail the target on the real embedding channel; channel-specific calibration or a
  different interval procedure is still needed.
- **Utility remains high across defenses** (0.9667–1.0000), with overlapping wide CIs; the
  defense/leakage tradeoff is descriptive, not a privacy/security claim.

## Limits and non-claims

- Development-only pilot: real mean-pooled token embeddings (not contextual hidden states) of
  templated synthetic text, finite attacker family, 3 seeds for the defense sweep and 100
  replicate draws for interval validation; linear/cluster/PCA defenses are not differential
  privacy or formal guarantees.
- Interval validation uses a large-sample reference from the same synthetic text generator and a
  fixed sigma transferred from synthetic calibration; smoothed bootstrap is heuristic; no
  contextual-channel validation or formal coverage guarantee.
- No hidden split, no privacy/security proof, no confirmatory claim, no `CLAIMS.md` or Baseline
  2026 change; envelope `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_embedding_calibration_pilot.py \
  --out-result bench/results/wave5_u8_privacy_embedding_calibration_pilot_v7.json \
  --source-commit 879aeb5 \
  --threat-model bench/splits/u8_privacy_embedding_calibration_threat_model_v7.json \
  --doc bench/PRIVACY_FRONTIER_PILOT_V7.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_embedding_calibration_pilot_v7.json
python3 -m unittest bench.test_privacy_embedding_calibration_pilot bench.test_privacy_calibration_pilot bench.test_privacy_contextual_pilot -v
```
