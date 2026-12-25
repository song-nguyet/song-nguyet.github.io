# DRAFT-K4-BUDGET Task-Family Audit and Development Pool (2026-12-25)

> **ID note (2026-12-25):** De-numbered from draft `C41 / CAUSAL-RELAY-18` and draft `C43 / CAUSAL-RELAY-20` to permanent number-free slug **`DRAFT-K4-BUDGET`** (unrun *matched-budget K=4 vs repeated-K1 disjoint families* draft). **ID assignment rule:** assign the next free `Cxx / CAUSAL-RELAY-xx` ID only at preregistration freeze (`C41 / CR-18` and `C42 / CR-19` are shipped, `C43 / CR-20` is pre-registered in commit `540d07a`, and `CR-21` is staged in `bench/extract_causal_relay21_sq_l12_maps.py`).

**Status:** provisional task-family and answer-key audit. This is development material, not a frozen preregistration or confirmatory benchmark. No DRAFT-K4-BUDGET model forward pass has run.

## Decision

Replace the earlier DRAFT-K4-BUDGET candidate list (multi-source aggregation, temporal partial order, and counterfactual table composition) with four explicit development prototypes: set intersection, injective assignment, Boolean circuits, and weighted route choice. The earlier temporal candidate was too close to the project's existing temporal/update work; the proposed counterfactual/table composition also risked overlap with update and transitive-comparison studies.

The current split inventory has explicit causal families `opposite`, `past`, `capital`, and `category` in `relay_causal_audit_v1`; `neg_polarity`, `role_binding`, `update_overwrite`, and `context_anchor` in contextual audits; and the same three contextual families in `relay_oot_paraphrase_v1` (C41 and pre-registered C42 reuse the existing `v2`/`OOT` splits). `adapter_12_v1` is a transitive-height comparison task. `superposition_16_v1` and `ucb_16_v1` are analogy/lexical composition sets. The C15 cognitive-bus corpus is also largely analogy-pair tasks across domains. This makes the four prototypes different in their explicit task mechanics from the enumerated source families. It does **not** certify that every prompt and generator in all C01–C42 artifacts is semantically independent; the family-disjointness review and exact/near-duplicate scan must be repeated against the full frozen corpus before preregistration.

| Prototype | Required operation | Nearest existing work and overlap risk |
|---|---|---|
| `set_intersection` | Intersect three membership lists and return the only common code. | No exact labelled family found in the audited split inventory. Generic category lookup is adjacent; the task should be described as compositional membership, not broad reasoning. |
| `injective_assignment` | Infer a unique all-different assignment from eight exclusions; the queried entity has no direct clue. | Conceptually adjacent to `role_binding`, but it requires global constraint satisfaction rather than mapping one sentence-level role. Treat as a moderate family-overlap risk pending full corpus scan. |
| `boolean_circuit` | Evaluate a four-input, three-gate circuit with a single pivotal-input change across paired items. | No circuit family found in the audited inventory. Boolean calculation is still a narrow synthetic operation; it does not by itself test general reasoning. |
| `weighted_route_choice` | Sum two edge costs on each of two routes and choose the strict minimum. | Adjacent to transitive comparison and arithmetic facts, but uses additive path composition. Treat as a moderate overlap risk and report it narrowly. |

## Development pool (`v0.1`, pre-de-numbering filenames retained)

`bench/dev/causal_relay18_dev_pool_v0.1.json` contains 80 paired examples / 160 prompts: 16 development-training pairs and 4 development-validation pairs per family. **Provenance:** these four `causal_relay18_dev_*` files were generated under draft ID `C41 / CAUSAL-RELAY-18` prior to de-numbering to `DRAFT-K4-BUDGET` and are kept byte-untouched to preserve all verified SHA-256s; see [`bench/dev/README.md`](bench/dev/README.md). Train and validation use different prompt templates and disjoint answer-code sets (A-D versus E-H). The set-intersection pair toggles one decisive membership; assignment pairs transpose two code labels across the exclusion clues; circuit pairs flip exactly one pivotal input; route pairs change one edge cost so the unique winner switches. Pair members must remain together in every split and analysis.

An initial circuit prompt used sensor names as inputs while the formula referred to P/Q/R/S. The generator now explicitly pairs each variable with its alias (`P (sensor amber)=...`); the regenerated pool is the version whose hashes appear below. Receiver cues end with a space before the one-letter answer, so the intended continuation is an isolated code token.

The [generator](bench/dev/build_causal_relay18_dev_pool.py), [independent validator](bench/dev/validate_causal_relay18_dev_pool.py), and [file manifest](bench/dev/causal_relay18_dev_manifest_v0.1.json) are archived with the pool. The validator reparses the prompts and independently recomputes all 160 answer keys: list intersection, exhaustive legal assignments, parsed gate evaluation, and route-cost sums. It also checks pair swaps, pool counts, split separation, and the canonical and generator hashes. The audit passed for every item. This is answer-key/data-integrity validation only; it is not a model evaluation, power analysis, or test suite. **Known `v0.1` defect (retained historically):** QA found 4 duplicate `sender_prompt` pairs in `development_train` (`124/128` unique: `D104_A==D110_A`, `D104_B==D110_B`, `D300_A==D306_B`, `D310_A==D314_A`). The v0.1 validator checks unique IDs but not prompt uniqueness. v0.1 remains byte-unchanged and is not the current development pool.

## Hashes (`v0.1`)

- Generator SHA-256: `2ff2529da02a75bbb8e092d3b4f6ba0e9852ef0f41b4ee309b7c4d9addcd2904`
- Independent validator SHA-256: `6a7e8683fb2ff75ccd491eac8d1dd0bb4569d303c50f8480e32bdfb3e852ec2a`
- Canonical pool SHA-256: `7827846886a5735e2fba0b56dde273c9cfa2f19b0aa699709fd0bd8fb7b1ed93`
- Pool file SHA-256: `782b8568c415d7b46421ef8adcd18d3ada5d88b37a2f37c9d00fae07ed3b3362`
- Seed: `20261225`

## Limits and next gates

- Four validation pairs per family are only enough to check format and answer-key behavior. They cannot estimate family variance, power the primary contrast, or support confirmatory generalization.
- The development families and prompts are now exposed. Do not reuse these four task mechanics, their templates, their paired items, or pilot-selected variants as DRAFT-K4-BUDGET confirmatory material. DRAFT-K4-BUDGET confirmation needs at least four newly designed and sequestered task families, with a new split/hash and a pre-access power analysis.
- These synthetic code tasks may be easy for text-only models. Before interpreting a latent-communication result, compare matched text, repeated-K1, single-K1, no-sender, random-slot, and slot-order controls under equal bytes and receiver compute.
- The local one-token code check is provisional: Qwen2.5 and SmolLM2 tokenizers and a cached Pythia-160M tokenizer map the space-prefixed A-H strings to one token. This is not verification of the pinned Pythia-70M tokenizer or of model behavior. The exact Pythia-70M tokenizer remains unavailable locally.
- The GPT-NeoX NumPy engine and parity checker have not been run against weights/reference outputs. There are no Pythia-70M weights in the device cache; no architecture or relay result is established.
- The current four-by-four family/template construction is deliberately small and hand-shaped. A human/domain review should check ambiguity and realism before any model pilot. If a family fails, replace it using another development family and keep all of its failed items archived as a deviation.


## Archived development pool (`v0.2`, DRAFT-K4-BUDGET slug)

The new files use the permanent number-free study slug and preserve v0.1 byte-for-byte. v0.2 has the same four prototype families and 80-pair / 160-prompt layout, but generation resamples deterministic candidate pairs when a normalized prompt collides with an earlier item. Normalization is NFKC, casefold, then whitespace collapse.

The independent validator passed: **80 pairs, 160 prompts, 160/160 normalized prompts unique**, with all 160 answer keys recomputed from prompt semantics. Counts remain 16 development-training and 4 development-validation pairs per family. The pool is still exposed, development-only, too small for power, and not eligible for confirmation.

- Generator SHA-256: `bcca9c73216c930ba06945fcfbabedb88f9602f1a3b787230c953e606d78a797`
- Independent validator SHA-256: `36d6daefd54149b0d97fdf5cd70b51c84e5c823d76df04da62ecfe86926a5961`
- Canonical pool SHA-256: `86411b6e8617249b3e75775997dd21edd97ca104a87c7f209f558fedcb4033b9`
- Pool file SHA-256: `477df1afef05b9af955228f9496d9859b8d305615ed5347f22d38710c30d0e18`
- Manifest SHA-256: `e68cef8bd6bf4b8c51f5a88ceeb111e97dcd6128ea9de7afbb8467a36360a5f0`
- Seed: `20261225`

Archived v0.2 artifacts: [generator](bench/dev/build_causal_relay_draft_k4_budget_v0.2.py), [validator](bench/dev/validate_causal_relay_draft_k4_budget_v0.2.py), [pool](bench/dev/causal_relay_draft_k4_budget_pool_v0.2.json), and [manifest](bench/dev/causal_relay_draft_k4_budget_manifest_v0.2.json).


## Deep structural audit and current pool (`v0.3`)

A second design audit of v0.2 found three paired-design imbalances before any model run: target-code counts varied by family (validation had one code with zero correct targets in two families), Boolean pivots were `P/Q/R/S = 4/8/3/5`, and all 20 route-B items had margin 1 while route-A margins varied from 4 to 12. These can make a small development pilot sensitive to token priors, one gate location, or unequal item difficulty. v0.2 is retained as provenance but is no longer the current development pool.

v0.3 is generated under the number-free DRAFT-K4-BUDGET slug. The schedule now gives each code exactly 8 targets per family in training and 2 in validation; target codes are also balanced by pair role. Boolean training templates each use every input variable twice, with pair-A output 0/1 balanced 4/4. Validation uses every pivot once across the two validation templates and keeps pair-A output 0/1 at 2/2 overall. Route pairs change one edge and reverse the winner while preserving the same absolute margin on both pair members; margin values 2, 3, 4, and 5 are equally represented by family/split schedule. The set-intersection and assignment distractor-code roles are also balanced (4 occurrences per label per role in training; 1 in validation).

Independent semantic validation and pair-level structural audit passed across all 80 pairs: one membership flip, unique indirect assignment, exactly one pivotal Boolean input flip, and one changed route edge with equal margins and reversed winner. The target/code balance, normalized-prompt uniqueness, and pair-role balance are exact by construction and independently checked. A second generator run reproduced the exact pool file SHA-256.

The local contamination screen scanned all 11 `bench/splits/*.json` files (6,369 string leaves), whose individual SHA-256s are in the audit JSON. It found zero exact `sender_prompt` matches and zero shared six-token n-grams under the documented NFKC/casefold/whitespace normalization and `[a-z0-9]+` tokenization. This is a local repository split screen only; it does not inspect model pretraining corpora, private data, or every C01–C42 source generator.

- Generator SHA-256: `7c24c0607f69646ec6734f5725213a0a06bc561a35e0dc1ceadfb06d58e18b2c`
- Validator SHA-256: `12331e5336d68157a0c7f80867350ed9b58940ec3de1cf385943b90547d00118`
- Deep audit script SHA-256: `8898848c4aa27eb5e44f03c10cbb18edea06fcea1ced8a61e182c9a3c5f0f623`
- Pool file SHA-256: `0639eda1c84f2d5bc1e69940a4be842f6e2bfb56eb219b549ff8c4ebfd3ed187`
- Canonical pool SHA-256: `091fbaccc13892913bc435450ff0eb677119a5df259d8b6c0105d5a9a471152c`
- Deep audit JSON SHA-256: `0127b9ab2334724e5fc999a75f783c58e784ac8c012bb50db3f80b3889a19fbc`
- Manifest SHA-256: `350442bbd0ac6bed048dd551dab9d8678d0b827ea03fd564175426b887f55d83`

Artifacts: [generator](bench/dev/build_causal_relay_draft_k4_budget_v0.3.py), [validator](bench/dev/validate_causal_relay_draft_k4_budget_v0.3.py), [pair and contamination auditor](bench/dev/audit_draft_k4_budget_pool_v0.3.py), [audit results](bench/dev/draft_k4_budget_v0.3_deep_audit.json), [pool](bench/dev/causal_relay_draft_k4_budget_pool_v0.3.json), and [manifest](bench/dev/causal_relay_draft_k4_budget_manifest_v0.3.json).

**Interpretation limit:** exact balance improves prototype comparability; it does not make 4 validation pairs per family statistically powered. The families remain artificial, exposed development material. No model forward pass, pilot-effect estimate, or external/pretraining contamination evaluation has run.
