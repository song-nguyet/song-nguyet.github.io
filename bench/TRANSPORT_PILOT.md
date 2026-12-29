# U3 Anchor-Free Transport — neutral-cell development pilot

**Status:** development-only pilot · 2026-12-29
**Runner commit:** `7bae185` (`bench/transport_pilot.py`, `bench/transport_maps.py`)
**Result artifact:** `bench/results/transport_pilot_neutral_v1.json`
**Result SHA-256:** `69f97962ef32ce6dbadbfc33b7de1aa8a2018967f9844e6b38f7a044e43eefe9`
**Split hash:** `ef4ac519c8724116ef5e6c3c730220378f92869c0f26df6d778ef2e5be8aadb4`

## Design

12 neutral-corpus activation cells from the Relay Atlas pilot (Qwen2.5-0.5B L12/L18 ↔ SmolLM2-135M
L18/L24/L30, both directions). Each side is projected independently to a common PCA rank
`k = 32` (no pairing used for PCA), then validation centered R²/cosine compares:

- `anchor_free_gaussian_ot` — Bures–Wasserstein Gaussian OT fit on unpaired fit rows;
- `paired_orthogonal`, `paired_ridge_fixed` — paired-row baselines;
- `random_orthogonal`, `raw_identity` — negative controls.

Seeds `[7, 11, 13]` → 12 cells × 5 methods × 3 seeds = 180 rows.

## Results

| Method | Mean centered R² | Mean centered cosine |
| :--- | ---: | ---: |
| `paired_ridge_fixed` | **0.6061** | **0.8216** |
| `paired_orthogonal` | 0.5978 | 0.8000 |
| `anchor_free_gaussian_ot` | −0.9242 | 0.0462 |
| `random_orthogonal` | −0.9996 | −0.0005 |
| `raw_identity` | −348.3284 | 0.0463 |

Contrast: `anchor_free_gaussian_ot − paired_orthogonal` = **−1.5220** centered R².

## Interpretation and limits

- **Negative/inconclusive result for anchor-free transport in this setup:** Gaussian OT fitted
  without paired anchors behaves near the random-orthogonal control and far below paired maps.
  This is consistent with the isotropic/rotation identifiability warning in `TRANSPORT_MAPS.md`:
  distribution-level covariance matching does not identify the paired alignment needed for
  validation transfer.
- Independent PCA bases and rank 32 can discard fine structure; this is a dev proxy using
  validation alignment, not cross-tokenizer task utility. Only two models, 12 cells.
- No hidden split, no confirmatory claim, no `CLAIMS.md`/Baseline 2026 change; envelope has
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/transport_pilot.py \
  --cells-dir "$TMPDIR/neuralese-review/wave4-atlas-pilot/cells" \
  --out-result bench/results/transport_pilot_neutral_v1.json \
  --source-commit 7bae185 --seeds 7 11 13 --max-dim 32

python3 bench/big_bets/validate_result.py bench/results/transport_pilot_neutral_v1.json
python3 -m unittest bench.test_transport_pilot bench.test_transport_maps -v
```
