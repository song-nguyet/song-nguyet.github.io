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
physics, or security evidence. Tests:

```bash
python3 -m unittest bench.test_scaling_law -v
```
