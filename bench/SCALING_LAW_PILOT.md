# U1 Information Scaling Law — geometry-proxy development pilot

**Status:** development-only pilot · 2026-12-30
**Runner commit:** `1977229` (`bench/scaling_law_pilot.py`)
**Result artifact:** `bench/results/wave5_u1_scaling_geometry_proxy_v1.json`
**Result SHA-256:** `318a7c8bc53fca89e679117560c6c546668d8f221f8c188cdfe9a3226b705e95`
**Split hash:** `1ce12484c608c106106bbda22f711fe2f22c72fe08190f41eab453b487b8a76c`

## Proxy design

Uses the committed U2 geometry-probe neutral result (`bench/results/geometry_probe_neutral_pilot_v1.json`):
- `rho` = `mean_canonical_correlation` from the cell's fit block;
- `observed_delta_sym` = orthogonal-map validation centered R² (alignment proxy, **not** task utility);
- deterministic split: lexicographic first 6 cells (`qwen_to_smol` direction) = pilot, remaining
  6 (`smol_to_qwen` direction) = held-out.

One scalar `a` is fitted on pilot `a * I(rho)`; held-out predictions compare against
linear-rho and constant-pilot-mean baselines.

## Held-out results (n = 6, smol→qwen direction)

| Predictor | MAE | Constant-baseline MAE | MAE improvement | Spearman ρ |
| :--- | ---: | ---: | ---: | ---: |
| `mi_scalar` (`a=0.3611`) | **0.1097** | 0.1223 | +0.0126 | 0.4286 |
| `linear_rho` | 0.5931 | 0.1223 | −0.4709 | 0.4286 |
| `constant_pilot_mean` | 0.1182 | 0.1223 | +0.0040 | 0.0 |

## Interpretation and limits

- **Weak/inconclusive:** `a * I(rho)` gives a small MAE gain over constant (+0.0126) and moderate
  rank correlation (0.429) on six directional cells, while linear-rho mis-scales badly. This is
  far from a scaling law and is directional (qwen→smol pilot vs smol→qwen held-out).
- Proxy mismatch: `rho` is a geometry canonical correlation and the outcome is alignment R², not
  real relay task utility `Δ_sym`; only 2 models and 12 cells; no task families.
- No hidden split, no confirmatory claim, no `CLAIMS.md`/Baseline 2026 change; envelope has
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/scaling_law_pilot.py \
  --geometry-report bench/results/geometry_probe_neutral_pilot_v1.json \
  --out-result bench/results/wave5_u1_scaling_geometry_proxy_v1.json \
  --source-commit 1977229 --seeds 7 11 13

python3 bench/big_bets/validate_result.py bench/results/wave5_u1_scaling_geometry_proxy_v1.json
python3 -m unittest bench.test_scaling_law_pilot bench.test_scaling_law -v
```
