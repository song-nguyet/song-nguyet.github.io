# Geometry Probe — U2 development scaffold

`bench/geometry_probe.py` is the Wave-5 scaffold for testing whether measurable geometry of
aligned latent activation blocks predicts a held-out relay outcome (for example a validation
alignment score or future task-utility contrast).

Development-only: synthetic/dev cells, no hidden split, no task-utility measurement itself, and no
confirmatory claim.

## Metrics (`compute_geometry(source, target)`)

All metrics are classical covariance/subspace proxies over aligned rows (fit/val arrays):

- `source_participation_ratio`, `target_participation_ratio` — effective rank (participation ratio
  of covariance eigenvalues);
- `source_fisher_trace`, `target_fisher_trace` — trace of the empirical covariance (classical
  Gaussian Fisher proxy, not a physical quantity);
- `source_anisotropy`, `target_anisotropy` — largest eigenvalue divided by mean eigenvalue;
- `mean_canonical_correlation`, `mean_canonical_r2`, `principal_angle_mean_rad` — whitened
  cross-covariance singular values and their principal angles.

## Prediction and envelope

`evaluate_feature_predictions(rows)` performs leave-one-cell-out OLS prediction of an outcome
per feature and multivariately, reporting MAE, constant-baseline MAE, and Spearman ρ via
`bench.relay_atlas_core.evaluate_prediction`.

`run_geometry_probe(cells, split_id=..., source_commit=..., model_manifest=..., seeds=...)`
computes features for each cell (`cell_id`, `source`, `target`, `outcome`) and returns a
`neuralese-big-bet-result-v1` envelope with `study_id = "U2-GEOMETRY-PROBE"`,
`development_only = true`, and `confirmatory_claim = false`.

## Tests

```bash
python3 -m unittest bench.test_geometry_probe -v
```

Four tests cover isotropic and rank-deficient metric behavior, validation errors, leave-one-out
prediction against a constant baseline, and validator-clean envelope emission.

A real-activation development pilot on 12 neutral Relay-Atlas cells is documented in
[`GEOMETRY_PROBE_PILOT.md`](GEOMETRY_PROBE_PILOT.md) with result artifact
`bench/results/geometry_probe_neutral_pilot_v1.json` (alignment R² proxy only; mostly negative/
inconclusive; still no task-utility or confirmatory claim).
