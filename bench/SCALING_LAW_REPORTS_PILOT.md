# U1 Information Scaling Law — committed-reports pilot

**Status:** development-only pilot · 2026-12-30
**Runner commit:** `8810237` (`bench/scaling_law_reports_pilot.py`)
**Result artifact:** `bench/results/wave5_u1_scaling_reports_proxy_v1.json`
**Result SHA-256:** `a866592af60a17d59907a6dc1152a67d2d72a7c33b825dc58e1fe2d4f6667235`
**Split hash:** `01118e10ab744951e8ad0b606b7da8e5d987bcdc6b0aadfb76bdc87e9c98384f`

## Proxy design

Extracted from committed relay reports (`bench/causal_relay_16_report.json`,
`causal_relay_17_report.json`, `causal_relay_23_report.json`):
- `rho` = validation centered cosine of the fitted map from report metadata;
- `observed_delta_sym` = reported `delta_sym_mean`;
- pilot = 6 in-template/v2 arms (C16: Q12/Q18 orth/ridge; C23 v2: Q12 ridge → S12/S18);
- held-out = 5 OOT arms (C17 OOT: Q12/Q18 orth + Q12 ridge; C23 OOT: Q12 ridge → S12/S18).

## Held-out results (n = 5 OOT arms)

| Predictor | MAE | Constant-baseline MAE | MAE improvement | Spearman ρ |
| :--- | ---: | ---: | ---: | ---: |
| `mi_scalar` (`a=1.5949`) | 0.5320 | 0.3340 | −0.1980 | −0.8000 |
| `linear_rho` | 0.3797 | 0.3340 | −0.0457 | −0.8000 |
| `constant_pilot_mean` | 0.5165 | 0.3340 | −0.1826 | 0.0 |

## Interpretation and limits

- **Negative result:** the single-scalar `a * I(rho)` model does worse than the constant baseline
  on OOT arms (MAE 0.532 vs 0.334) and rank ordering is reversed (Spearman −0.80). Linear-rho also
  misses the constant baseline. This does not support using validation map cosine as a proxy for
  reported `Δ_sym` under this simple scaling form.
- Proxy/split caveats: cosine is not MI, `delta_sym_mean` is internal self-reported, C23 map cosine
  is shared across its v2/OOT rows (not sequestered), only 5 OOT rows and 2 models. Report numbers
  are reused as development data, not a hidden test.
- No confirmatory claim, no `CLAIMS.md`/Baseline 2026 change; envelope has
  `development_only = true`, `confirmatory_claim = false`.

An expanded C14/C15/C22/C24/C26 pilot is documented in
[`SCALING_LAW_REPORTS_PILOT_V2.md`](SCALING_LAW_REPORTS_PILOT_V2.md).

## Reproduce

```bash
python3 bench/scaling_law_reports_pilot.py \
  --reports-dir bench \
  --out-result bench/results/wave5_u1_scaling_reports_proxy_v1.json \
  --source-commit 8810237 --seeds 7 11 13

python3 bench/big_bets/validate_result.py bench/results/wave5_u1_scaling_reports_proxy_v1.json
python3 -m unittest bench.test_scaling_law_reports_pilot -v
```
