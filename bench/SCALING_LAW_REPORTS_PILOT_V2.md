# U1 Information Scaling Law — expanded committed-reports pilot (v2)

**Status:** development-only pilot · 2026-12-30
**Runner commit:** `b543f1c` (`bench/scaling_law_reports_pilot.py`)
**Result artifact:** `bench/results/wave5_u1_scaling_reports_proxy_v2.json`
**Result SHA-256:** `bbd5a553bd99c765701c412407ede267495001ba29658b9995041cb610f683ed`
**Split hash:** `8702d9e8fb3457f2f273acf92fccd1b55e49b899ace2b67b67b589d52b0f54c4`

## Expansion over v1

Adds committed report arms from C14 (L30 orth/ridge), C15 (S18/S24 orth/ridge), C22 (S18→Q16),
C24 (S18→Q14/Q18), and C26 (S18→Qwen-Instruct QI14/QI16/QI18) alongside C16/C17/C23:
- pilot: 18 in-template/v2 arms;
- held-out: 11 OOT arms (including Qwen-Instruct arms);
- `rho` = validation centered map cosine; `observed_delta_sym` = reported `delta_sym_mean`.

## Held-out results (n = 11 OOT arms)

| Predictor | MAE | Constant-baseline MAE | MAE improvement | Spearman ρ |
| :--- | ---: | ---: | ---: | ---: |
| `mi_scalar` (`a=2.1180`) | 0.6014 | 0.2877 | −0.3137 | −0.4273 |
| `linear_rho` | 0.3034 | 0.2877 | −0.0157 | −0.4273 |
| `constant_pilot_mean` | 0.6143 | 0.2877 | −0.3266 | 0.0 |

## Interpretation and limits

- **Negative result confirmed on larger report set:** `a·I(rho)` is substantially worse than the
  constant baseline and rank ordering is negative (Spearman −0.43); linear-rho also misses the
  constant baseline. Validation map cosine does not support a simple scalar scaling law for
  reported `Δ_sym` across these reports.
- Caveats: cosine is not MI; `delta_sym_mean` is internal self-reported; C22/C23/C24/C26 map
  cosines are shared between their v2 pilot and OOT rows (not sequestered); OOT is not a hidden
  split; 18/11 rows reused as development data.
- No confirmatory claim, no `CLAIMS.md`/Baseline 2026 change; envelope has
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/scaling_law_reports_pilot.py \
  --reports-dir bench \
  --out-result bench/results/wave5_u1_scaling_reports_proxy_v2.json \
  --source-commit b543f1c --seeds 7 11 13

python3 bench/big_bets/validate_result.py bench/results/wave5_u1_scaling_reports_proxy_v2.json
python3 -m unittest bench.test_scaling_law_reports_pilot -v
```
