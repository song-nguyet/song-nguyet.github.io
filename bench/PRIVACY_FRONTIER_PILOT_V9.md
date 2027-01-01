# U8 Privacy–Utility–Detectability — combined cluster+PCA defense pilot v9

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V10.md`](PRIVACY_FRONTIER_PILOT_V10.md) validates the
same sweep on contextual hidden states: `cluster_8_pca_8` kNN 0.5259 at utility 0.8111,
`cluster_8_scrub` NB 0.3607/kNN 0.5978 at utility 0.8389.
**Runner commit:** `380603d` (`bench/privacy_embedding_combined_defense_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_embedding_combined_defense_threat_model_v9.json`
**Threat-model SHA-256:** `9c1faabd055579d78bd4e4dbf6af129109c9aaab2775dd34785d543277b87100`
**Result artifact:** `bench/results/wave5_u8_privacy_embedding_combined_defense_v9.json`
**Result SHA-256:** `29ad0d14299ef1ffa422a909d912738a92f6b2dd13e5dc8837109191dc73a871`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V8.md`](PRIVACY_FRONTIER_PILOT_V8.md) and the v7 defense
sweep: tests prespecified combined defenses (global linear erasure + cluster-local erasure +
PCA truncation) to reduce the residual cosine-kNN leakage left by single-stage defenses on the
real token-embedding channel. Frozen parameters used exactly (empty `deviations`).

## Harness

- **Channel:** cached `HuggingFaceTB/SmolLM2-135M` mean-pooled token embeddings (576-D,
  L2-normalized) on templated text.
- **Data:** 180 train / 90 held-out rows per seed × 3 seeds (`7, 11, 13`).
- **Conditions:** `raw`, `linear_erasure`, `cluster_8_scrub`, `pca_16_truncate`, and combined
  `cluster_4_pca_8/16`, `cluster_8_pca_8/12/16` (cluster scrub followed by train-fit PCA on the
  defended embeddings).
- **Attackers:** fixed nearest centroid + Gaussian NB, ridge linear, logistic linear, cosine kNN
  (k=5); 100-resample percentile bootstrap CIs pooled across seeds.

## Results (mean over 3 seeds; 95% percentile CIs in result)

| Condition | Dim | Utility | Fixed AUC | NB AUC | Ridge AUC | Logistic AUC | kNN AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | 576 | 1.0000 | 0.9873 | 0.9873 | 1.0000 | 1.0000 | 0.9118 |
| `linear_erasure` | 576 | 1.0000 | 0.4910 | 0.4817 | 0.4669 | 0.5249 | 0.6765 |
| `cluster_8_scrub` | 576 | 0.9667 | 0.4402 | 0.4402 | 0.4115 | 0.4007 | 0.6082 |
| `pca_16_truncate` | 16 | 1.0000 | 0.4976 | 0.5763 | 0.5572 | 0.5644 | 0.5995 |
| `cluster_4_pca_8` | 8 | 0.9407 | 0.4795 | 0.5514 | 0.4821 | 0.4820 | 0.5146 |
| `cluster_4_pca_16` | 16 | 0.9815 | 0.4864 | 0.5626 | 0.5035 | 0.5037 | 0.5656 |
| `cluster_8_pca_8` | 8 | 0.9519 | 0.4579 | 0.5164 | 0.4211 | 0.4202 | **0.4914** |
| `cluster_8_pca_12` | 12 | 0.9630 | 0.4426 | **0.5091** | **0.3998** | **0.4008** | 0.5175 |
| `cluster_8_pca_16` | 16 | 0.9667 | 0.4430 | 0.5065 | 0.4166 | 0.4173 | 0.5505 |

Selected CIs: `cluster_8_pca_8` utility [0.905, 0.989], kNN [0.347, 0.644];
`cluster_8_pca_12` utility [0.916, 1.000], NB [0.379, 0.626], ridge [0.277, 0.523], kNN
[0.358, 0.661]; `cluster_8_pca_16` kNN [0.429, 0.699]. Frontier: `linear_erasure`,
`cluster_8_scrub`, `pca_16_truncate`, `cluster_4_pca_16`, `cluster_8_pca_8`,
`cluster_8_pca_12`, `cluster_8_pca_16`; `raw` and `cluster_4_pca_8` are dominated.

## Findings

- **Combined cluster+PCA lowers cosine-kNN residual to near/below chance:** `cluster_8_pca_8`
  gives kNN AUC **0.4914** (utility 0.9519), `cluster_8_pca_12` gives kNN 0.5175 with the lowest
  linear-attacker AUCs (NB 0.5091, ridge 0.3998, logistic 0.4008) and highest combined utility
  among the low-kNN variants (0.9630). Single-stage `linear_erasure` leaves kNN 0.6765,
  `cluster_8_scrub` 0.6082, and `pca_16_truncate` 0.5995.
- **Utility cost is modest but nonzero:** the combined defenses reduce utility from 1.0 to
  ~0.94–0.98 (CIs overlap; no statistical superiority claim), and PCA dimension matters:
  `cluster_8_pca_16` keeps utility 0.9667 but loses some kNN suppression (0.5505 vs 0.4914 at
  8-D / 0.5175 at 12-D).
- **Mechanism is heuristic:** cluster-local erasure removes local sensitive directions and low-dim
  PCA discards residual local geometry that kNN exploits; this is a synthetic templated
  embedding-channel observation, not a privacy/security guarantee or a general defense claim.

## Limits and non-claims

- Development-only pilot: real mean-pooled token embeddings (not contextual states), templated
  synthetic text, 3 seeds, finite attacker family; combined defenses are prespecified
  development hypotheses, not tuned confirmatory tests; linear/cluster/PCA defenses are not
  differential privacy or formal guarantees.
- Wide overlapping utility/leakage CIs; no hidden split, no privacy/security proof, no
  confirmatory claim, no `CLAIMS.md` or Baseline 2026 change; envelope
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_embedding_combined_defense_pilot.py \
  --out-result bench/results/wave5_u8_privacy_embedding_combined_defense_v9.json \
  --source-commit 380603d \
  --threat-model bench/splits/u8_privacy_embedding_combined_defense_threat_model_v9.json \
  --doc bench/PRIVACY_FRONTIER_PILOT_V9.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_embedding_combined_defense_v9.json
python3 -m unittest bench.test_privacy_embedding_combined_defense_pilot bench.test_privacy_embedding_calibration_pilot -v
```
