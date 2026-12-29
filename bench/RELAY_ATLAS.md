# Relay Atlas development scaffold (`DRAFT-RELAY-ATLAS`)

`bench/run_relay_atlas.py` is a pure-NumPy development sweep scaffold for
`bench/prereg/DRAFT-RELAY-ATLAS.md`. It does **not** run model inference, open a hidden split, or
produce confirmatory claims. It fits label-free map classes on development fit blocks, reports
centered alignment diagnostics on development validation blocks, and joins `observed_delta_sym`
values only when supplied by a separate development-only receiver run.

## Usage

```bash
python3 bench/run_relay_atlas.py \
  --input path/to/dev_input.json \
  --out bench/results/relay_atlas_dev_report.json
```

Input cells may carry inline JSON arrays or reference a relative `.npz` file via `arrays_npz` with
keys `fit_source`, `fit_target`, `val_source`, `val_target`.

## Input schema (`neuralese.relay-atlas.dev-input.v1`)

```json
{
  "schema": "neuralese.relay-atlas.dev-input.v1",
  "split_id": "relay-atlas-dev-v1",
  "source_commit": "abcdef1",
  "model_manifest": [
    {"id": "sender-model", "revision": "pinned-rev", "hidden_dim": 576, "layers": 30},
    {"id": "receiver-model", "revision": "pinned-rev", "hidden_dim": 896, "layers": 24}
  ],
  "seeds": [7],
  "map_classes": ["raw", "orthogonal", "ridge", "cca", "random_orthogonal", "wrong_direction"],
  "ridge_grid": [0.01, 0.1, 0.5, 1.0, 5.0, 20.0],
  "pairs": [
    {
      "pair_id": "sender->receiver",
      "direction": "sender_to_receiver",
      "sender": {"id": "sender-model", "revision": "pinned-rev", "hidden_dim": 576, "layer": 18},
      "receiver": {"id": "receiver-model", "revision": "pinned-rev", "hidden_dim": 896, "layer": 16},
      "cells": [
        {
          "src_layer": 18,
          "dst_layer": 16,
          "arrays_npz": "cells/sender_l18_to_receiver_l16.npz"
        }
      ]
    }
  ]
}
```

Map classes:

- `orthogonal`: Procrustes `W_orth` with RMS scaling matching CAUSAL-RELAY extractors (C15/C24/C44).
- `ridge`: centered ridge matching CAUSAL-RELAY `W_ridge` scaling (`mult * mean_var`), grid selected
  on development validation R² when `ridge_mult` is omitted.
- `cca`: regularized CCA regression-style map (exploratory map class).
- `raw`: identity pad/trim baseline.
- `random_orthogonal`: seeded Haar orthonormal baseline scaled to target RMS.
- `wrong_direction`: reverse-fitted orthogonal map transposed.

## Output

A `neuralese-big-bet-result-v1` result envelope with `study_id = "DRAFT-RELAY-ATLAS"`,
`status = "pilot"`, `evidence_class = "internal_self_reported"`, `source_commit`, `split`
(`split_id` + canonical SHA-256 binding pair metadata and SHA-256 of every loaded fit/val array
block), `model_manifest`, `seeds`, `metrics.rows` (one per pair × direction × layer cell × map
class × seed; every row records its `seed`), `metrics.summary.by_map_class`, `uncertainties`,
`deviations`, `artifacts`, `limits`, `development_only = true`, and `confirmatory_claim = false`.
If the input supplies `split_sha256`, it must equal the computed split+array hash or the run fails;
changing inline arrays or `.npz` contents changes the computed hash.

All rows are labelled `development_exploratory`; no hidden split, confirmatory seed block, or
headline claim is produced by this scaffold. `evaluate_prediction()` implements MAE / constant
baseline MAE / Spearman ρ for the later pilot prediction calibration.

## Tests

```bash
python3 -m unittest bench.test_relay_atlas -v
```

Eight synthetic tests cover orthogonal recovery, all map classes, prediction metrics, observed-metric
joining, multi-seed rows/random-map variation, split+array hash binding and `.npz` tamper detection,
`.npz` loading, and CLI roundtrip. No empirical results are included in the scaffold tests.

A subsequent real-model development-only alignment pilot on fresh neutral-corpus activations is
documented in [`RELAY_ATLAS_DEV_PILOT.md`](RELAY_ATLAS_DEV_PILOT.md) with result artifact
`bench/results/relay_atlas_dev_pilot_neutral_v1.json` (still no task/receiver logP claim).
