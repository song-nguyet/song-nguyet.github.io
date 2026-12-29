# Relay Atlas real development pilot — neutral-corpus alignment (`DRAFT-RELAY-ATLAS`)

**Status:** development-only pilot · 2026-12-29
**Runner commit:** `4a22287` (`bench/build_relay_atlas_dev_pilot.py`, `bench/relay_atlas_core.py`)
**Result artifact:** `bench/results/relay_atlas_dev_pilot_neutral_v1.json`
**Result SHA-256:** `3bc8cd385d9b615f0e0ec4d0b1bb3e47cba15ea8b3eea97a5d675bd38c6bb5a0`
**Split hash:** `748a3086a6384d06533eef36c549cc0d5dafa4665076a79aca1cf3e5b9dad5b9`

This is a real-model development pilot, not a synthetic scaffold. It extracts fresh aligned
activation blocks from cached `Qwen/Qwen2.5-0.5B` and `HuggingFaceTB/SmolLM2-135M` checkpoints on
the frozen `relay-neutral-align-v1` corpus (128 neutral sentences, 1,424 fit / 204 validation
aligned pairs) and sweeps the six label-free map classes in `relay_atlas_core.py`.

No task prompts, receiver log-probability evaluation, `observed_delta_sym`, hidden split, or
confirmatory claim is included. This pilot does not establish task utility and does not change
`CLAIMS.md`.

## Pinned inputs

| Item | Value |
| :--- | :--- |
| Neutral corpus | `bench/splits/relay_neutral_align_v1.json` (canonical SHA in split ID `884a52a97be0`) |
| Qwen model | `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987`, 896-D, 24 layers |
| Qwen weights | `model.safetensors` SHA-256 `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342` (988,097,824 bytes) |
| Qwen tokenizer | `tokenizer.json` SHA-256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| SmolLM2 model | `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, 576-D, 30 layers |
| SmolLM2 weights | `model.safetensors` SHA-256 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` (269,060,552 bytes) |
| SmolLM2 tokenizer | `tokenizer.json` SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` |

Model file hashes and revisions are embedded in the result envelope's `model_manifest`. The runner
verifies these hashes and the neutral corpus canonical hash before extracting features.

## Design

- Two directions: `qwen_to_smol` and `smol_to_qwen`.
- Layers: Qwen L12/L18 × SmolLM2 L18/L24/L30 → 6 layer cells per direction, 12 cells total.
- Seeds: `7, 11, 13` (random-orthogonal baseline varies per seed; deterministic maps repeat).
- Map classes: `raw`, `orthogonal`, `ridge`, `cca`, `random_orthogonal`, `wrong_direction`.
- 12 cells × 3 seeds × 6 map classes = **216 rows** in `metrics.rows`.
- Fit on 1,424 neutral pairs; evaluate centered R²/cosine on 204 validation pairs. Ridge `ridge_mult` is selected per cell on an inner 20% split of the fit rows only (1,139 inner-train / 285 inner-validation); the 204 split validation rows are untouched by hyperparameter selection.

## Observed alignment summary (development exploratory)

Means over all cells/seeds (n = 36 rows per map class):

| Map class | Mean centered R² | Mean centered cosine |
| :--- | ---: | ---: |
| `raw` | −244.2416 | −0.0064 |
| `orthogonal` | 0.2658 | 0.6403 |
| `ridge` | **0.5432** | **0.7389** |
| `cca` | 0.1999 | 0.6293 |
| `random_orthogonal` | −0.8229 | 0.0011 |
| `wrong_direction` | −312392.8006 | 0.6403 |

Direction breakdown for the main map classes (centered R² / centered cosine):

| Direction | `orthogonal` | `ridge` | `cca` |
| :--- | ---: | ---: | ---: |
| `qwen_to_smol` | 0.2973 / 0.6481 | 0.5879 / 0.7678 | 0.1552 / 0.6217 |
| `smol_to_qwen` | 0.2342 / 0.6325 | 0.4985 / 0.7100 | 0.2446 / 0.6369 |

Within `ridge`, the best cell was Qwen L12 → SmolLM2 L18 (R² 0.6262, ridge mult 0.5) and the
weakest was SmolLM2 L30 → Qwen L12 (R² 0.3940, ridge mult 0.5). Each ridge map serializes to
2,070,272 bytes (`float32` matrix plus source/target means) in the result row's `map.bytes`.

The randomized-orthogonal control is near zero cosine and negative R², while wrong-direction
transposition stays high in cosine but collapses in centered R² because the transposed map has the
wrong scale. Fixed per-cell inner selection chose `ridge_mult = 0.5` for 27 rows and `1.0` for 9
rows; because the split validation block is not used for selection, these ridge validation scores
are honest for the inner-selected multiplier (though still one development corpus).

## Limits and non-claims

- Development-only alignment pilot: **no task prompts, receiver logP, or task utility**; rows carry
  `observed_delta_sym = null`. No held-out pair prediction or confirmatory inference is performed.
- Only two small checkpoints and one neutral corpus; no scaling-law claim and no new model family.
- The neutral corpus has fit/validation aligned pairs only; there is no sequestered test split here.
- Seed variation affects only `random_orthogonal`; deterministic maps repeat across seeds. The
  ridge multiplier is chosen on an inner fit split, but the corpus/model matrix remains narrow
  (two checkpoints, one neutral corpus).
- No independent reproduction exists. `CLAIMS.md` and Baseline 2026 `v5.0.0` are untouched.
- Report envelope is `development_only = true`, `confirmatory_claim = false`, and passes
  `bench/big_bets/validate_result.py` structurally; that does not make it evidence.

## Reproduce

```bash
python3 bench/build_relay_atlas_dev_pilot.py \
  --out-input "$TMPDIR/relay_atlas_pilot/input.json" \
  --out-result bench/results/relay_atlas_dev_pilot_neutral_v1.json \
  --source-commit 4a22287 \
  --seeds 7 11 13

python3 bench/big_bets/validate_result.py bench/results/relay_atlas_dev_pilot_neutral_v1.json
python3 -m unittest bench.test_relay_atlas_dev_pilot bench.test_relay_atlas -v
```

The runner expects the frozen sibling `jko-neuralese` checkout (`NEURALESE_JKO_DIR` or sibling
directory) and the cached model directories under `$TMPDIR/qwen25_05b_safetensors_cache/` and
`$TMPDIR/smollm2_safetensors_cache/`. In the recorded Android CPU run, SmolLM2 extraction took
23.4 s and Qwen streaming through L18 finished at 71.1 s; sweep wall time was not separately logged.
