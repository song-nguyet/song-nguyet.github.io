# Info Theory development scaffold (`DRAFT-INFO-THEORY`)

`bench/info_theory.py` gives the Wave-3 formal definitions and one-scalar prediction test scaffold
for `bench/prereg/DRAFT-INFO-THEORY.md`. Physics/category analogies are motivation only; synthetic
unit fixtures are not empirical neuralese evidence, entanglement evidence, or a security proof.

## Formal objects

For a Gaussian latent-channel proxy with correlation `|rho| < 1`:

- Gaussian mutual information: `I(rho) = -0.5 * log2(1 - rho^2)` bits.
- Gaussian channel capacity: `C(SNR) = 0.5 * log2(1 + SNR)` bits/channel-use (`SNR >= 0`).
- Gaussian rate–distortion bound: `D(R, var) = var * 2^(-2R)` (`R >= 0`, `var > 0`).

These are explicit definitions about the proxy model, not physical claims.

## Prediction and baselines

Primary prediction (one pilot-fitted scalar, no task-fitted free parameters beyond it):

```text
delta_sym_pred = a * I(rho),  a fitted only on disjoint pilot pairs by least squares
```

Controls computed by `evaluate_info_theory(pilot_pairs, heldout_pairs, ...)`:

- `linear_interpolation`: one scalar slope fit to `rho` on pilot only;
- `cosine_identity`: raw held-out `rho`;
- constant pilot-mean baseline.

Metrics on held-out pairs: MAE, constant-baseline MAE, and Spearman rank correlation via
`bench.relay_atlas_core.evaluate_prediction`. `fit_pilot_scalar` rejects degenerate all-zero basis
or fewer than two pilot records; `evaluate_info_theory` validates `|rho| < 1` and finite inputs.

The output is a `neuralese-big-bet-result-v1` envelope with `study_id="DRAFT-INFO-THEORY"`,
`fitted_scalar`, held-out metrics, rows, `development_only=true`, and `confirmatory_claim=false`.

## Tests

```bash
python3 -m unittest bench.test_info_theory -v
```

Four tests cover MI/capacity/rate-distortion formulas, scalar-fit degeneracy validation, synthetic
held-out prediction beating baselines, and validation errors.
