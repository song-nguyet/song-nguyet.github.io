# `bench/dev/` — Development Pool Archive (`v0.1`–`v0.3`)

> **Provenance note (2026-12-25):** `causal_relay18_dev_pool_v0.1.json` and its generator, validator, and manifest were created on 2026-12-25 under draft ID **`C41 / CAUSAL-RELAY-18`** *before* the unrun matched-budget study was temporarily labelled `C43 / CAUSAL-RELAY-20` and then de-numbered to permanent slug **`DRAFT-K4-BUDGET`** (next free `Cxx / CAUSAL-RELAY-xx` ID assigned only at preregistration freeze; `C41/CR-18`, `C42/CR-19`, and `C43/CR-20` are taken and `CR-21` is staged). All four `causal_relay18_dev_*` v0.1 files are retained byte-for-byte unchanged to preserve every verified SHA-256 below. The current development pool is v0.3 under the number-free DRAFT-K4-BUDGET slug.

## Preserved `v0.1` SHA-256 Checksums

| File | SHA-256 | Role |
| :--- | :--- | :--- |
| `build_causal_relay18_dev_pool.py` | `2ff2529da02a75bbb8e092d3b4f6ba0e9852ef0f41b4ee309b7c4d9addcd2904` | Deterministic generator |
| `validate_causal_relay18_dev_pool.py` | `6a7e8683fb2ff75ccd491eac8d1dd0bb4569d303c50f8480e32bdfb3e852ec2a` | Independent semantic/hash validator |
| `causal_relay18_dev_pool_v0.1.json` | `782b8568c415d7b46421ef8adcd18d3ada5d88b37a2f37c9d00fae07ed3b3362` | Dev-only pool (80 pairs / 160 prompts; `canonical_sha256`: `7827846886a5735e2fba0b56dde273c9cfa2f19b0aa699709fd0bd8fb7b1ed93`) |
| `causal_relay18_dev_manifest_v0.1.json` | `1177943495af44ae7a7dbe7409ab57fa02603309aeeaab8f4b2b49ba07abad23` | Integrity manifest pinning the 3 files above |

## Known `v0.1` Defect & Confirmatory Restriction

- **Development-only (`not_for_confirmatory_evaluation: true`):** These four exposed task mechanics (`set_intersection`, `injective_assignment`, `boolean_circuit`, `weighted_route_choice`) must **not** be reused as `DRAFT-K4-BUDGET` confirmatory material. Cross-split check against all 11 `bench/splits/*.json` files (`C01–C40`) found zero task contamination (`6gram_hits = 0`, `entity_hits = 0`, `target_label_hits = []`; only the trivial bridge token `"code"`).
- **Duplicate `sender_prompt` bug in `development_train` (`124/128` unique):** `validate_causal_relay18_dev_pool.py` checks unique task `id`s but does not enforce unique normalized `sender_prompt` strings. Four duplicate pairs exist in `development_train` (`development_validation` is `32/32` unique):
  1. `D104_A` == `D110_A` (`set_intersection`)
  2. `D104_B` == `D110_B` (`set_intersection`)
  3. `D300_A` == `D306_B` (`boolean_circuit`)
  4. `D310_A` == `D314_A` (`boolean_circuit`)
- **Resolution in `v0.2`:** v0.1 remains immutable as the historical artifact. The new DRAFT-K4-BUDGET generator, pool, validator, and manifest use `causal_relay_draft_k4_budget_*` filenames and the number-free study/claim slug. The validator now requires `100%` unique normalized `sender_prompt` strings (NFKC, casefold, collapsed whitespace).

See [`DRAFT_K4_BUDGET_TASK_FAMILY_AUDIT_2026-12-25.md`](../../DRAFT_K4_BUDGET_TASK_FAMILY_AUDIT_2026-12-25.md) and [`bench/PREREG_DRAFT_K4_BUDGET.md`](../PREREG_DRAFT_K4_BUDGET.md).


## Archived development pool (`v0.2`)

v0.2 fixed the four duplicate prompts in v0.1, but the deeper pair audit found imbalanced target codes, Boolean pivots, and unequal route margins. Keep it for provenance; do not use it as the current pilot pool.

## Current development pool (`v0.3`)

The DRAFT-K4-BUDGET pool is archived under its number-free study slug:

| File | Role |
| :--- | :--- |
| `causal_relay_draft_k4_budget_pool_v0.3.json` | 80 paired examples / 160 prompts; development only |
| `build_causal_relay_draft_k4_budget_v0.3.py` | Deterministic generator with balanced code, pivot, and margin schedules |
| `validate_causal_relay_draft_k4_budget_v0.3.py` | Independent answer-key, hash, uniqueness, and code-balance validator |
| `audit_draft_k4_budget_pool_v0.3.py` | Pair-level minimal-edit and local split-contamination audit |
| `draft_k4_budget_v0.3_deep_audit.json` | Full pair, balance, and local corpus-scan results |
| `causal_relay_draft_k4_budget_manifest_v0.3.json` | File hashes, schedule summary, and generation metadata |
| `draft_k4_budget_power_sensitivity.py` | Reproducible planning-only normal and cluster-design sensitivity calculator |
| `draft_k4_budget_power_sensitivity.json` | Assumptions and generated sensitivity values; no model outcomes |

v0.3 has **160/160 unique normalized prompts**. Every family has 8 targets per code in development training and 2 per code in validation; role A and B are balanced separately. Circuit pivot and pair-role output schedules are balanced within templates. Route pairs reverse the winner at the same absolute margin on both sides (`d = 2, 3, 4, 5`). The independent semantic validator and pair-level audit pass. The generator reproduced the identical pool file byte-for-byte. v0.1 and v0.2 remain immutable history; neither is the current pilot pool. All three versions are ineligible for confirmatory evaluation.


## Estimand and power audit (2026-12-25)

The [`DRAFT-K4-BUDGET estimand and power audit`](../../DRAFT_K4_BUDGET_POWER_AUDIT_2026-12-25.md) identifies a mismatch between the current composite success rule and the phrase “90% power at the minimum effect,” and distinguishes pair-stratified resampling from family-cluster resampling. The sensitivity script and JSON use explicit assumed SD/ICC values only. They are not a pilot estimate, final power calculation, or authorization to use v0.3 for confirmation.


## Operating-characteristic simulation (2026-12-25)

The [simulator](draft_k4_budget_operating_characteristics.py) and [results JSON](draft_k4_budget_operating_characteristics.json) compare the composite rule with a practical-superiority lower-bound rule under two assumed crossed variance structures. The simulation finds that the composite rule can pass under a subthreshold mean and that a percentile family bootstrap undercovers with few families. It is a planning stress screen only: no model/pilot data, final CI method, or confirmatory sample size is selected.


## Family-level interval calibration (2026-12-25)

The [calibration audit](../../DRAFT_K4_BUDGET_INTERVAL_CALIBRATION_2026-12-25.md), [simulator](draft_k4_budget_interval_calibration.py), and [results JSON](draft_k4_budget_interval_calibration.json) compare a family-level t interval with a percentile bootstrap over family means. The t interval is a candidate conditional on fixed model-pair and seed blocks; it does not reach 90% power in the simulated 80-pair grid. All variance and family-distribution inputs are assumptions.


## Family-count and sample-size design sensitivity (2026-12-25)

The [design audit](../../DRAFT_K4_BUDGET_SAMPLE_SIZE_DESIGN_AUDIT_2026-12-25.md), [simulator](draft_k4_family_power_design.py), and [results JSON](draft_k4_family_power_design.json) search family counts and pairs per family under the candidate family-level t interval. The grid shows how independent family count dominates power under the assumed scenarios. All outputs are planning sensitivities, not a pilot or final sample-size recommendation.
