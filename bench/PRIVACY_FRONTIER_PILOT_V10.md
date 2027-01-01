# U8 Privacy–Utility–Detectability — contextual-channel combined defense pilot v10

**Status:** development-only pilot · 2027-01-01
**Runner commit:** `64dda11` (`bench/privacy_embedding_combined_defense_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_contextual_combined_defense_threat_model_v10.json`
**Threat-model SHA-256:** `350e43262f9e48e7ecced380c11b965baa62edcf8a2c08271b789dbde95c7aa2`
**Result artifact:** `bench/results/wave5_u8_privacy_contextual_combined_defense_v10.json`
**Result SHA-256:** `d2c37d53a106b84b310e2cc9e8debddc2c66ca86107ce6f12ebb6d76534cf567`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V9.md`](PRIVACY_FRONTIER_PILOT_V9.md): validates the
combined cluster+PCA defense sweep on the **contextual hidden-state channel** (final-layer
SmolLM2 hidden states, mean-pooled over all 17 prompt tokens, L2-normalized) at 120 train / 60
held-out × 3 seeds (`7, 11, 13`). Frozen parameters used exactly (empty `deviations`).

## Results (mean over 3 seeds; 95% percentile CIs in result)

| Condition | Dim | Utility | Fixed AUC | NB AUC | Ridge AUC | Logistic AUC | kNN AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | 576 | 0.8611 | 0.9974 | 0.9974 | 1.0000 | 1.0000 | 0.9211 |
| `linear_erasure` | 576 | 0.8611 | 0.5746 | 0.5056 | 0.5969 | 0.4500 | 0.6963 |
| `cluster_8_scrub` | 576 | 0.8389 | 0.3607 | **0.3607** | **0.3315** | 0.4296 | 0.5978 |
| `pca_16_truncate` | 16 | 0.8611 | 0.5076 | 0.5600 | 0.5874 | 0.6207 | 0.6237 |
| `cluster_4_pca_8` | 8 | 0.8444 | 0.4048 | 0.4281 | 0.4326 | 0.4326 | 0.6467 |
| `cluster_4_pca_16` | 16 | 0.8500 | 0.4037 | 0.4281 | 0.4100 | 0.4104 | 0.6793 |
| `cluster_8_pca_8` | 8 | 0.8111 | 0.3685 | 0.4430 | 0.3637 | 0.3637 | **0.5259** |
| `cluster_8_pca_12` | 12 | 0.8389 | 0.3630 | 0.4389 | 0.3619 | 0.3630 | 0.5907 |
| `cluster_8_pca_16` | 16 | 0.8389 | 0.3604 | 0.4370 | 0.3670 | 0.3678 | 0.5952 |

Selected CIs: raw utility [0.683, 0.983], NB [0.980, 1.000]; linear_erasure utility [0.583, 1.000],
kNN [0.505, 0.897]; cluster_8_scrub utility [0.600, 0.983], NB [0.210, 0.576], kNN [0.379, 0.783];
cluster_8_pca_8 utility [0.575, 0.967], kNN [0.299, 0.720]; pca_16 utility [0.600, 1.000], kNN
[0.404, 0.882]. Frontier: all eight defended conditions; `raw` is dominated.

## Findings

- **Combined defense reduces contextual kNN residual, but with a larger utility cost than on
  mean-token embeddings:** `cluster_8_pca_8` gives the lowest kNN AUC (**0.5259**) versus
  `cluster_8_scrub` 0.5978, `pca_16_truncate` 0.6237, and `linear_erasure` 0.6963, but utility
  falls to **0.8111** (vs 0.8611 for linear/pca16; CIs overlap widely due to n=60/seed).
- **Single-stage `cluster_8_scrub` remains strongest for linear attackers** (NB 0.3607, ridge
  0.3315, logistic 0.4296) at utility 0.8389; `cluster_8_pca_12`/`pca_16` are similar
  (NB ~0.437–0.439, kNN ~0.59).
- **Qualitative context across channels:** combined cluster+PCA suppressed kNN toward chance on
  both mean-token embeddings (v9: 0.4914 at utility 0.9519) and contextual states (v10: 0.5259
  at utility 0.8111), but the contextual channel pays a larger utility cost and all CIs are wide.
  Still heuristic defense tradeoff, not a privacy/security guarantee.

## Limits and non-claims

- Development-only pilot: contextual hidden states of one small model on templated synthetic text,
  120/60 × 3 seeds, finite attacker family; combined conditions prespecified development
  hypotheses; linear/cluster/PCA defenses are not differential privacy or formal guarantees.
- Wide overlapping utility/leakage CIs; no hidden split, no privacy/security proof, no
  confirmatory claim, no `CLAIMS.md` or Baseline 2026 change; envelope
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_embedding_combined_defense_pilot.py \
  --out-result bench/results/wave5_u8_privacy_contextual_combined_defense_v10.json \
  --source-commit 64dda11 \
  --threat-model bench/splits/u8_privacy_contextual_combined_defense_threat_model_v10.json \
  --channel contextual --doc bench/PRIVACY_FRONTIER_PILOT_V10.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_contextual_combined_defense_v10.json
python3 -m unittest bench.test_privacy_contextual_combined_defense_pilot bench.test_privacy_embedding_combined_defense_pilot -v
```
