# U2 Geometry Probe — neutral-cell development pilot

**Status:** development-only pilot · 2026-12-29
**Runner commit:** `193d13e` (`bench/geometry_probe_pilot.py`, `bench/geometry_probe.py`)
**Result artifact:** `bench/results/geometry_probe_neutral_pilot_v1.json`
**Result SHA-256:** `44a5441f5425d4d4632cda8106c846a389703c089d0af24662f553326e4f0bcb`
**Split hash:** `a98c7d139e6ae473d5eb414034f0f7b035031b521d01dbc657c06408bd4e6734`

This is a real-activation development pilot for U2: 12 neutral-corpus activation cells from the
Relay Atlas pilot (Qwen2.5-0.5B L12/L18 ↔ SmolLM2-135M L18/L24/L30, both directions). Geometry
features are computed from each cell's fit block (`fit_source`, `fit_target`); the outcome is the
orthogonal-map validation centered R² on the unseen validation block of that cell. It is an
**alignment proxy**, not task utility, and no confirmatory claim is made.

## Pinned inputs

- Cells: 12 `.npz` blocks generated on `relay-neutral-align-v1` (1,424 fit / 204 val aligned
  pairs per cell; see `bench/RELAY_ATLAS_DEV_PILOT.md`).
- Models: `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987` (896-D) and
  `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (576-D).
- Seeds: `[7, 11, 13]` (deterministic geometry features/outcomes; prediction is leave-one-cell-out).
- Outcome range: −0.0055 to 0.4224; best cell `qwen_to_smol_l12_to_l18` (0.4224), weakest
  `smol_to_qwen_l30_to_l12` (−0.0055).

## Leave-one-cell-out prediction (12 cells, 11 features)

Multivariate LOO OLS is **skipped** (`status = "insufficient_cells"`, required cells = 13):
with 12 cells, each LOO training set has 11 rows for 12 parameters (11 features + intercept), which
is underdetermined and would give a misleading perfect fit. Per-feature results:

| Feature | MAE | Constant MAE | MAE improvement | Spearman ρ |
| :--- | ---: | ---: | ---: | ---: |
| `source_fisher_trace` | 0.0994 | 0.1191 | +0.0197 | 0.133 |
| `principal_angle_mean_rad` | 0.1027 | 0.1191 | +0.0164 | 0.406 |
| `mean_canonical_r2` | 0.1039 | 0.1191 | +0.0153 | 0.406 |
| `mean_canonical_correlation` | 0.1042 | 0.1191 | +0.0150 | 0.406 |
| `source_anisotropy` | 0.1091 | 0.1191 | +0.0100 | 0.126 |
| `target_anisotropy` | 0.1102 | 0.1191 | +0.0089 | 0.434 |
| `source_participation_ratio` | 0.1179 | 0.1191 | +0.0012 | 0.098 |
| `target_fisher_trace` | 0.1252 | 0.1191 | −0.0061 | −0.259 |
| `source_dim` | 0.1406 | 0.1191 | −0.0214 | −0.420 |
| `target_dim` | 0.1406 | 0.1191 | −0.0214 | −0.420 |
| `target_participation_ratio` | 0.1411 | 0.1191 | −0.0220 | −0.888 |

## Interpretation and limits

- **Inconclusive / mostly negative:** with only 12 cells, single geometry features give weak MAE
  improvements over the constant baseline (best +0.0197 nats-R² units) and weak or unstable rank
  correlations. `target_participation_ratio` has the strongest absolute Spearman magnitude
  (−0.888) but its MAE is *worse* than constant, so it is not a useful predictor as specified.
- This is not evidence that geometry fails in general: the sample is 2 models × 6 layer pairs,
  has a covariate `source_dim`/`target_dim` constant within model direction, and the outcome is
  alignment R² rather than task utility `Δ_sym`.
- Next preregistered step needs more model families/pairs and a task-utility outcome; the
  multivariate model requires ≥13 cells or regularization/feature selection frozen before outcome
  access.
- No hidden split, no confirmatory claim, no `CLAIMS.md`/Baseline 2026 change. Envelope has
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

The script consumes the per-cell `.npz` blocks from the Relay Atlas neutral pilot (PR #12):

```bash
python3 bench/geometry_probe_pilot.py \
  --cells-dir "$TMPDIR/neuralese-review/wave4-atlas-pilot/cells" \
  --out-result bench/results/geometry_probe_neutral_pilot_v1.json \
  --source-commit 193d13e --seeds 7 11 13

python3 bench/big_bets/validate_result.py bench/results/geometry_probe_neutral_pilot_v1.json
python3 -m unittest bench.test_geometry_probe bench.test_geometry_probe_pilot -v
```
