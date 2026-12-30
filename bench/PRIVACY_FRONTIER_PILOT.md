# U8 Privacy–Utility–Detectability — synthetic defense sweep pilot

**Status:** development-only pilot · 2026-12-30
**Runner commit:** `76506f3` (`bench/privacy_pilot.py`)
**Result artifact:** `bench/results/wave5_u8_privacy_defense_sweep_v1.json`
**Result SHA-256:** `c8de5e3cd3e8c0b38fa9ef655056547035ec04969e6bfa68bf3f34c47d4f924e`
**Split hash:** `337be957582456526da213a6d4c1fc340ef9d20e39836ca58f3daf0ef32e20ff`

## Harness

Synthetic 4-D Gaussian feature channel (`utility_signal`, `private_signal`, `shared_utility`,
`noise`) with independent smooth utility label `y` and sensitive label `s`; 160 train / 80 held-out
rows. Defense multiplies `private_signal` by `(1 - strength)` and sweeps strength
`0.00, 0.25, 0.50, 0.75, 0.90, 1.00`. Metrics are computed on held-out rows:
- utility = nearest-centroid class accuracy for `y`;
- leakage = nearest-centroid attribute-inference ROC AUC for `s`;
- detectability = ROC AUC of synthetic channel-vs-clean detector scores;
- bytes = 256 constant synthetic wire budget.

## Results

| Strength | Utility | Leakage AUC | Detectability AUC |
| ---: | ---: | ---: | ---: |
| 0.00 | 0.9875 | 1.0000 | 0.4395 |
| 0.25 | 0.9750 | 0.9994 | 0.6578 |
| 0.50 | 0.9750 | 0.9969 | 0.8014 |
| 0.75 | 0.9750 | 0.9331 | 0.8463 |
| 0.90 | 0.9750 | 0.6719 | 0.8888 |
| 1.00 | 0.9750 | 0.5713 | 0.9364 |

All six points lie on the Pareto frontier: scrubbing reduces leakage at almost no utility cost in
this construction, while the synthetic detector becomes more confident at higher scrub strength;
no single point dominates on all objectives. The residual ~0.57 leakage at strength 1.0 is a
finite-sample artifact (small train/test association between `y` and `s`/leftover utility signal),
which is itself a reminder that synthetic attacker AUC is not a privacy proof.

## Limits and non-claims

- Development-only synthetic sandbox: hand-built Gaussian features, nearest-centroid attacker and
  utility classifier, synthetic detector scores; not a real latent channel, adaptive red-team,
  confidence interval, or production privacy/security claim.
- No model embeddings, hidden split, `CLAIMS.md`/Baseline 2026 change, or confirmatory claim.
- Envelope `development_only=true`, `confirmatory_claim=false`.

## Reproduce

```bash
python3 bench/privacy_pilot.py \
  --out-result bench/results/wave5_u8_privacy_defense_sweep_v1.json \
  --source-commit 76506f3 --seeds 7 \
  --strengths 0.0 0.25 0.5 0.75 0.9 1.0 --n-train 160 --n-test 80

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_defense_sweep_v1.json
python3 -m unittest bench.test_privacy_pilot bench.test_privacy_frontier -v
```
