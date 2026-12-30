# Information Scaling Law — U1 development scaffold

`bench/scaling_law.py` provides Gaussian latent-channel formal proxies and a one-scalar
held-out prediction scaffold:

- `I(rho) = -0.5 * log2(1 - rho^2)` bits (`|rho| < 1`);
- `C(SNR) = 0.5 * log2(1 + SNR)` bits/channel-use (`SNR >= 0`);
- `D(var, R) = var * 2^(-2R)` (`var > 0`, `R >= 0`).

`fit_mi_scalar(rows)` fits one scalar `a` on pilot rows for `Δ_sym_pred = a * I(rho)`.
`evaluate_scaling_law(...)` predicts held-out rows and compares against `linear_rho`,
`cosine_rho` (`rho` raw), and constant-pilot-mean via `bench.relay_atlas_core.evaluate_prediction`,
emitting a `U1-INFORMATION-SCALING` development envelope (`development_only=true`,
`confirmatory_claim=false`).

Development-only: synthetic rows/formal proxies only; not empirical neuralese, entanglement/
physics, or security evidence.

A geometry-proxy pilot on the 12 neutral cells is documented in
[`SCALING_LAW_PILOT.md`](SCALING_LAW_PILOT.md): weak/inconclusive held-out result (MAE 0.1097 vs
constant 0.1223, Spearman 0.429; alignment R² proxy only). A committed-reports OOT pilot is
documented in [`SCALING_LAW_REPORTS_PILOT.md`](SCALING_LAW_REPORTS_PILOT.md): negative result
(MAE 0.532 vs constant 0.334, Spearman −0.80); the expanded C14/C15/C22/C24/C26 set in
[`SCALING_LAW_REPORTS_PILOT_V2.md`](SCALING_LAW_REPORTS_PILOT_V2.md) confirms the negative
result (MAE 0.601 vs constant 0.288, Spearman −0.43). Tests:

```bash
python3 -m unittest bench.test_scaling_law bench.test_scaling_law_pilot -v
```
