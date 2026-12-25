# `bench/dev/` — Pre-De-numbering Development Pool (`v0.1`)

> **Provenance note (2026-12-25):** `causal_relay18_dev_pool_v0.1.json` and its generator, validator, and manifest were created on 2026-12-25 under draft ID **`C41 / CAUSAL-RELAY-18`** *before* the unrun matched-budget study was temporarily labelled `C43 / CAUSAL-RELAY-20` and then de-numbered to permanent slug **`DRAFT-K4-BUDGET`** (next free `Cxx / CAUSAL-RELAY-xx` ID assigned only at preregistration freeze; `C41/CR-18`, `C42/CR-19`, and `C43/CR-20` are taken and `CR-21` is staged). All four `causal_relay18_dev_*` files are retained byte-for-byte unchanged to preserve every verified SHA-256 below.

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
- **Planned `v0.2` fix:** Any future development pool emitted for **`DRAFT-K4-BUDGET`** should be written alongside `v0.1` under `causal_relay_draft_k4_budget_*` filenames (or the ID frozen at preregistration) with `"claim_id": "DRAFT-K4-BUDGET"` (or the frozen `Cxx`), `"study_id": "DRAFT-K4-BUDGET"` (or the frozen `CAUSAL-RELAY-xx`), and a validator assertion requiring `100%` unique normalized `sender_prompt` strings.

See [`DRAFT_K4_BUDGET_TASK_FAMILY_AUDIT_2026-12-25.md`](../../DRAFT_K4_BUDGET_TASK_FAMILY_AUDIT_2026-12-25.md) and [`bench/PREREG_DRAFT_K4_BUDGET.md`](../PREREG_DRAFT_K4_BUDGET.md).
