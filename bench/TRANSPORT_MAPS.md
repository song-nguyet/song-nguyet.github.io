# Anchor-Free Latent Transport — U3 development scaffold

`bench/transport_maps.py` provides label-free, distribution-level transport baselines for testing
whether cross-tokenizer/cross-family latent translation is possible without paired anchors.

Development-only: synthetic checks and alignment diagnostics; no cross-tokenizer empirical claim,
no hidden split, and no confirmatory claim.

## Methods

- `fit_gaussian_ot_map(source, target, ridge=1e-5)` — Bures–Wasserstein Gaussian optimal-transport
  affine map from equal-dimension unpaired activation rows. `GaussianOTMap.apply` maps vectors;
  `evaluate_map` reports centered R²/cosine against paired validation rows.
- `squared_distance_cost(source, target)` and `sinkhorn_plan(cost, epsilon=0.5, max_iter=200)` —
  entropic optimal transport coupling with uniform marginals for discrete unpaired samples.

## Identifiability warning

Without anchors, rotations inside isotropic subspaces are unidentifiable: two spaces with the same
isotropic covariance cannot be distinguished by any distribution-level map. This is an explicit
falsification target: a negative result for anchor-free translation is informative and must be
published as such, not hidden behind a favorable synthetic rotation.

## Tests

```bash
python3 -m unittest bench.test_transport_maps -v
```

Tests cover axis-scaling recovery on anisotropic data, covariance matching under a rotated target,
unpaired permutation invariance, validation errors, and Sinkhorn marginal constraints.

A real neutral-cell development pilot comparing anchor-free Gaussian OT with paired baselines is
documented in [`TRANSPORT_PILOT.md`](TRANSPORT_PILOT.md): it is a negative result for anchor-free
transport in this setup (result `bench/results/transport_pilot_neutral_v1.json`).
