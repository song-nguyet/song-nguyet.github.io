# DRAFT-RELAY-ATLAS — Development Pilot Note

**Status (2026-12-29):** development pilot **complete on a reduced grid**; not frozen; confirmatory blocked. The real two-family pilot ran (`bench/relay_atlas_pilot_report.json`, 120 rows, `validate_result` PASS) with a recorded deviation `reduced_grid_first_run`: source layers `(18, 22)` x destination layer `(22,)`, all 6 map classes, 5 seeds, because the full 4x4 grid exceeded this device/harness runtime bound and remains pending. `bench/relay_atlas_freeze_gate.json` was regenerated from the audit + report (pending blocker dropped).

**Evidence class:** development-exploratory only (`status: pilot`, `evidence_class: internal_self_reported`, `development_only: true`, `confirmatory_claim: false`). There is no hidden or confirmatory split for this study. Hypotheses in `bench/prereg/DRAFT-RELAY-ATLAS.md` are unchanged; no scaling law is claimed.

## Artifacts and hashes

| Artifact | SHA-256 |
|---|---|
| Dev suite file `bench/relay_atlas_dev_suite_v1.json` | `28f2d687670bf73dca3fa294be8d36bbf29548ba309c08f277022ec190d459bc` |
| Dev suite canonical (`canonical_json_sha256`, as recorded in report artifacts) | `6248cf790b1baf6afdacadde88abfa43d2577773262de47cd063ba4b9956c57b` |
| Resource audit `bench/relay_atlas_resource_audit.json` | `2d5e86515eda2a489f0a6335e10bc3c7aa065bc2160582560cfe55c95ff02927` |
| Pilot report `bench/relay_atlas_pilot_report.json` | `5e1f694e639ab5cd5fab444482e52e06d8bc70631f90adcbec99964a01c0221f` (file SHA-256; `validate_result` PASS, 120 rows, reduced grid) |
| Freeze gate `bench/relay_atlas_freeze_gate.json` | regenerated from audit + report; see blockers below |

Suite history note: weekday answer words were capitalized (`monday`→`Monday`, etc.) in the Task 2 generator under controller ruling, because lowercase forms are not single tokens in either tokenizer while Capitalized forms are (verified in both cached tokenizers; regression tests in `bench/test_relay_atlas_dev_data.py`). Prompts, counts, and pair structure were unchanged by that fix.

## Models (resource audit)

- **Eligible (2):**
  - `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` — 576 hidden dim, 30 layers; weights + tokenizer verified.
  - `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987` — 896 hidden dim, 24 layers; weights + tokenizer + config verified.
- **Reserved (1):** `EleutherAI/pythia-70m` — held for the active C50/C51 workstream; excluded from this pilot.
- **Unavailable (1):** `openai-community/gpt2` — full model weights not cached (embeddings only).
- **Explicit deviation — `two_family_pilot`:** only 2 of the minimum 3 eligible families required for freeze are available, so `resource_gate_ready: false` and `freeze_ready: false`. This is a recorded deviation, not a freeze.

## Task families and sample counts

- Task families: `compass_turn`, `season_cycle`, `color_mix`, `weekday_next`.
- Dev suite: 32 items, 16 scenarios (2 items per scenario, answer-swapped), seed `20261227`; alignment rows: 96 fit / 32 val.
- Measurement design (committed defaults): ordered pairs = both directions across the 2 families; source and destination layers `(6, 12, 18, 22)` → 16 cells per direction; 5 pilot seeds (`20261227`–`20261231`); map classes `raw`, `orthogonal`, `ridge`, `cca`, `random_orthogonal`, `wrong_direction` → 960 sweep rows expected in the eventual report.
- Contamination: suite screened against local splits at generation (0 exact / 0 near matches). No guarantee against pretraining contamination is claimed.

## Controls

Zero-shot measurement controls (committed `relay_atlas_measure`): `text` (receiver reads sender clue text, no latent prefix), `no_sender` (receiver prompt only), `shuffled_sender` (cross-item latent permutation through the reference map), and `random_map` (random-orthogonal map, per-seed). Map-class baselines `raw` and `wrong_direction` are also swept. All relay outcomes are paired symmetric swap contrasts (`Δ_sym`) on the development suite only.

## Held-out pair prediction

**Measured on the reduced grid (4 ordered model/layer-pair keys: 3 fit / 1 holdout; heldout key `HuggingFaceTB/SmolLM2-135M->Qwen/Qwen2.5-0.5B|L22->L22`; n=6 heldout observations):** MAE `0.011173`, constant-mean baseline MAE `0.008943`, MAE improvement vs constant `-0.002229` (worse than constant), Spearman rho `-0.028571`. Bootstrap 95% intervals (2000 resamples, per seed): MAE mean `0.011065`–`0.011347` with low `0.003141`–`0.003539` / high `0.021493`–`0.021924`; Spearman rho interval `[-1.0, 1.0]` at every seed. With only one held-out pair key the rank correlation is uninformative; the predictor does **not** beat the constant baseline in this pilot, and the full 16-cell grid is required before any freeze decision.

## Freeze gate — complete blocker list

`bench/check_relay_atlas_freeze.py` evaluates metadata only (it never opens a split file and never creates a manifest). Current gate output against the 2-family audit + reduced-grid report with no release metadata:

```json
{
  "freeze_ready": false,
  "blockers": [
    "fewer_than_three_eligible_families",
    "owner_approval_missing",
    "prereg_sha256_missing",
    "hidden_split_not_frozen",
    "custodian_missing",
    "reveal_rule_missing",
    "external_reviewer_contact_missing"
  ]
}
```

The study is **not frozen** and no confirmatory claim is authorized. Every blocker requires new evidence or owner action (a third eligible family, owner approval, preregistration and hidden-split hashes, a named custodian, a recorded reveal rule, and an external reviewer contact). The `reduced_grid_first_run` deviation and the worse-than-constant predictor mean freeze stays blocked.

## Reproduce

```bash
python3 -m unittest bench.test_relay_atlas bench.test_relay_atlas_audit bench.test_relay_atlas_dev_data bench.test_relay_atlas_prediction bench.test_relay_atlas_probe bench.test_relay_atlas_measure bench.test_run_relay_atlas_pilot bench.test_relay_atlas_freeze -v
python3 bench/relay_atlas_audit.py --out bench/relay_atlas_resource_audit.json
python3 bench/run_relay_atlas_pilot.py --suite bench/relay_atlas_dev_suite_v1.json --audit bench/relay_atlas_resource_audit.json --out bench/relay_atlas_pilot_report.json --tmp-root .relay_atlas_dev_cache
python3 bench/big_bets/validate_result.py bench/relay_atlas_pilot_report.json
python3 bench/check_relay_atlas_freeze.py --audit bench/relay_atlas_resource_audit.json --report bench/relay_atlas_pilot_report.json --out bench/relay_atlas_freeze_gate.json
```

The pilot command is CPU-heavy on this host (streaming Qwen receiver forwards); it is run detached and the report is written only on successful completion.
