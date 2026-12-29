# DRAFT-RELAY-ATLAS Development Pilot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a reproducible, development-only `DRAFT-RELAY-ATLAS` pilot that measures real cross-family latent relay alignment and utility from fresh data, fits a held-out pair predictor against a constant baseline, emits schema-valid pilot artifacts, and blocks freeze until the resource and approval gates are met.

**Architecture:** Keep `bench/relay_atlas_core.py` as the pure-NumPy map-fitting/sweep core. Add focused modules for read-only model audit, fresh development data and contamination checks, pair-prediction statistics, model adapters over existing SmolLM2/Qwen2.5 engines, and zero-shot prefix-relay measurement. A CLI runner assembles the core input envelope and final report; a separate gate checker emits blockers without creating or reading a hidden split.

**Tech Stack:** Python 3.12+, standard library, NumPy 2.5.5, `unittest`; existing pure-NumPy model helpers only. No downloads, PyTorch, Transformers, pytest, or new claims.

**Spec:** `docs/superpowers/specs/2026-12-27-next-big-science-design.md`

## Global Constraints

- Preserve Baseline 2026 `v5.0.0`, all existing measurements, reports, figures, artifacts, hashes, claims, and audit snapshots.
- Do not edit `CLAIMS.md` or add a claim row. Every artifact produced here is `pilot` / `development_exploratory` and `internal_self_reported`; no confirmatory claim.
- External independent reproductions = 0, external expert reviews = 0, security audits = 0, and Phase 0 remains incomplete. C39–C47 remain `internal_self_reported`; in particular C44 gains no evidence-status change.
- Do not create, open, or access a hidden confirmatory split. Freeze and confirmatory work require a later preregistration, recorded custodian/reveal rule, and explicit owner approval.
- Do not modify or stage active C50/C51 (Pythia/C48b) or C15 synthetic/residual files: modified `docs/research/PREREG_DRAFT_C15_RESIDUAL_ATTACK_2026-12-26.md` and the untracked C15 scripts/JSON/Markdown under `bench/` and `docs/research/`, plus unrelated `artifacts/` and `docs/superpowers/specs/2026-12-27-next-big-science-design.md`. Stage explicit paths only; never use `git add -A` or `git add .`.
- **Explicit Track A scope deviation:** no downloads are approved. This plan audits **Qwen2.5-0.5B and SmolLM2-135M as the only eligible families**, records Pythia-70M as reserved to the active C50/C51 workstream, and runs a **2-family development-only pilot**. Label this deviation in the audit and report (`scope_deviation: "two_family_pilot"`). The freeze gate must block until at least 3 independently runnable eligible families exist; extending later requires an explicit owner decision and a rerun of the audit.
- Pilot data, neutral alignment sentences, prompts, item IDs, activation caches, and fitted maps must be newly generated. Do not reuse C01–C49 evaluated items, prefixes, `causal_relay_*` caches, or fitted maps.
- Use five seeds `PILOT_SEEDS = (20261227, 20261228, 20261229, 20261230, 20261231)` for random maps, shuffled controls, and prediction bootstrap uncertainty.
- Run tests offline with `python3 -m unittest ... -v`. Do not use pytest. Read actual CI logs before claiming CI success.
- Stage explicit paths; fetch/rebase only after confirming unrelated dirty files are preserved, and never stash or stage another workstream's files.

## Review Focus

- **Missing or corrupt model cache:** `audit_models` must mark a family unavailable with its reason and the runner must refuse to substitute or download anything. Tested in Tasks 1 and 6.
- **Contamination or ID reuse:** newly generated prompts or IDs that collide with any existing `bench/splits/*.json` row or repeat within the suite must fail before model extraction. Tested in Task 2.
- **Tokenizer/slot/shape mismatch:** non-single-token answer words, prompts shorter than the 4-slot prefix, wrong hidden dimensions, or non-finite activations must raise an actionable error rather than truncate, pad, or coerce. Tested in Tasks 2, 4, and 5.
- **Prediction leakage:** a model-pair key present in both train and held-out development groups, or fitting on held-out labels, must be rejected. Tested in Tasks 3 and 6.
- **Freeze-gate bypass:** fewer than 3 eligible families, a confirmatory flag, wrong evidence/status, or missing custodian/reveal rule/owner approval must keep `freeze_ready == false`. Tested in Task 7.

---

## File Map

- Modify `bench/relay_atlas_core.py`: expose `cell_seed(seed, key)`; no math/schema changes.
- Create `bench/relay_atlas_audit.py`, `bench/relay_atlas_dev_data.py`, `bench/relay_atlas_prediction.py`, `bench/relay_atlas_probe.py`, `bench/relay_atlas_measure.py`, `bench/run_relay_atlas_pilot.py`, `bench/check_relay_atlas_freeze.py`.
- Create tests `bench/test_relay_atlas_audit.py`, `bench/test_relay_atlas_dev_data.py`, `bench/test_relay_atlas_prediction.py`, `bench/test_relay_atlas_probe.py`, `bench/test_relay_atlas_measure.py`, `bench/test_run_relay_atlas_pilot.py`, `bench/test_relay_atlas_freeze.py`.
- Create generated artifacts `bench/relay_atlas_dev_suite_v1.json`, `bench/relay_atlas_resource_audit.json`, `bench/relay_atlas_pilot_report.json`, `bench/relay_atlas_freeze_gate.json`, and `docs/research/RELAY_ATLAS_PILOT.md`.
- Modify `bench/prereg/DRAFT-RELAY-ATLAS.md` only to record pilot status/blockers, never to mark it frozen.
- Modify `.github/workflows/evidence.yml` to run the new model-free tests.

### Task 1: Read-only model and resource audit

**Files:**
- Modify: `bench/relay_atlas_core.py`
- Create: `bench/relay_atlas_audit.py`
- Test: `bench/test_relay_atlas_audit.py`

**Interfaces:**
- Consumes: existing model files in `$TMPDIR/smollm2_safetensors_cache` and `$TMPDIR/qwen25_05b_safetensors_cache`.
- Produces: `audit_models(tmp_root: Path, *, pins: Optional[Mapping[str, Mapping[str, Any]]] = None, reserved: Optional[Sequence[Mapping[str, Any]]] = None) -> dict` and `main(argv: Optional[Sequence[str]] = None) -> int`.
- Produces in `relay_atlas_core`: `cell_seed(seed: int, key: str) -> int` (same digest as current `_cell_seed`; `_cell_seed` delegates to it).

- [ ] **Step 1: Write the failing audit tests**

Add tests that construct small temporary model files and explicit `pins` entries with `{id, revision, hidden_dim, num_layers, files: {logical_name: {"path", "size", "sha256"}}}`. Assert:
```python
audit = relay_atlas_audit.audit_models(td, pins=pins, reserved=reserved)
assert [m["id"] for m in audit["eligible"]] == ["family-a", "family-b"]
assert audit["eligible_count"] == 2 and audit["freeze_ready"] is False
assert audit["scope_deviation"] == "two_family_pilot"
assert audit["reserved"][0]["reason"] == "active C50/C51 workstream"
```
Corrupt one byte of a pinned file and assert that family moves to `unavailable` with `"sha256_mismatch"`; remove a file and assert `"missing_file"`. Patch `urllib.request.urlopen` to raise and assert the audit still completes without network access.

- [ ] **Step 2: Run the test and verify failure**

Run: `python3 -m unittest bench.test_relay_atlas_audit -v`  
Expected: FAIL because `bench.relay_atlas_audit` does not exist.

- [ ] **Step 3: Implement audit and `cell_seed`**

`audit_models` checks only local files, computes SHA-256/size, reads free disk and available memory without writing, and returns:
```python
{
  "schema": "neuralese.relay-atlas-resource-audit.v1",
  "eligible": [...], "unavailable": [...], "reserved": [...],
  "eligible_count": int, "minimum_eligible_for_freeze": 3,
  "scope_deviation": "two_family_pilot", "freeze_ready": False,
  "downloads_attempted": False, "tmp_root": str(tmp_root),
}
```
Use the exact known revisions `Qwen/Qwen2.5-0.5B @ 060db6499f32faf8b98477b0a26969ef7d8b9987` and `HuggingFaceTB/SmolLM2-135M @ 93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, with hidden dimensions 896 and 576. Record GPT-2 as absent/unavailable and Pythia as reserved. Refactor `_cell_seed` in `relay_atlas_core.py` to call public `cell_seed`; add no other core changes. CLI supports `--tmp-root` and `--out`.

- [ ] **Step 4: Run tests**

Run: `python3 -m unittest bench.test_relay_atlas_audit bench.test_relay_atlas -v`  
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add bench/relay_atlas_core.py bench/relay_atlas_audit.py bench/test_relay_atlas_audit.py
git commit -m "feat(atlas): audit cached models without downloads"
```

### Task 2: Fresh development suite and contamination scanner

**Files:**
- Create: `bench/relay_atlas_dev_data.py`
- Test: `bench/test_relay_atlas_dev_data.py`
- Generated artifact: `bench/relay_atlas_dev_suite_v1.json`

**Interfaces:**
- Consumes: no model files; reads `bench/splits/*.json` only for contamination checks.
- Produces: `build_dev_suite(seed: int = 20261227) -> dict`, `scan_against_existing(suite: Mapping[str, Any], splits_dir: Path, threshold: float = 0.9) -> dict`, and `assert_clean_suite(suite, splits_dir) -> None`.

- [ ] **Step 1: Write failing suite tests**

Assert exact structure and counts:
```python
suite = relay_atlas_dev_data.build_dev_suite()
assert suite["schema"] == "neuralese.relay-atlas.dev-suite.v1"
assert suite["task_families"] == ["compass_turn", "season_cycle", "color_mix", "weekday_next"]
assert len(suite["alignment"]["fit"]) == 96 and len(suite["alignment"]["val"]) == 32
assert len(suite["items"]) == 32 and len({i["id"] for i in suite["items"]}) == 32
assert len({i["scenario_id"] for i in suite["items"]}) == 16
```
Assert deterministic equality across two builds. Create a temporary split JSON containing one exact normalized sender prompt and assert `scan_against_existing(... )["exact_matches"]` is non-empty and `assert_clean_suite` raises `ValueError`. Add an in-suite duplicate test and a near-duplicate Jaccard threshold test.

- [ ] **Step 2: Run tests and verify failure**

Run: `python3 -m unittest bench.test_relay_atlas_dev_data -v`  
Expected: FAIL because the module does not exist.

- [ ] **Step 3: Implement generator and scanner**

Each family has 4 scenario pairs; each scenario has two sender prompt variants sharing one receiver prompt and yielding two distinct answer words from that family's answer set. Items contain `id`, `scenario_id`, `family`, `variant`, `sender_prompt`, `receiver_prompt`, `target`, and `alternate`. Prefix IDs with `atlas-dev-`. Generate fresh neutral alignment sentences from independent declarative templates; do not copy any prior corpus. Reuse `bench.big_bets.contamination.extract_rows`, `normalize`, `tokens`, and `jaccard`; compare both sender and receiver prompts against every JSON file under `splits_dir` (all nested row lists) and within the suite. Reject blank prompts, duplicate IDs, duplicate normalized prompts, exact matches, and Jaccard `>= threshold`.

- [ ] **Step 4: Generate and verify the frozen suite**

Add CLI `--out`; run:
```bash
python3 bench/relay_atlas_dev_data.py --out bench/relay_atlas_dev_suite_v1.json
python3 -m unittest bench.test_relay_atlas_dev_data -v
```
Expected: generator reports zero exact/near matches and tests PASS. Add a test that the checked-in suite equals `build_dev_suite()` and its canonical JSON digest is stored in the report later.

- [ ] **Step 5: Commit**

```bash
git add bench/relay_atlas_dev_data.py bench/test_relay_atlas_dev_data.py bench/relay_atlas_dev_suite_v1.json
git commit -m "feat(atlas): add fresh development suite and contamination scan"
```

### Task 3: Held-out development pair predictor

**Files:**
- Create: `bench/relay_atlas_prediction.py`
- Test: `bench/test_relay_atlas_prediction.py`

**Interfaces:**
- Consumes: per-seed atlas rows with `pair_id`, sender/receiver descriptors, `src_layer`, `dst_layer`, `map_class`, and `observed_delta_sym`.
- Produces: `split_model_pairs(pair_keys, *, seed=20261227, holdout_fraction=0.25) -> dict[str, str]`, `build_observations(atlas_report, pair_split) -> list[dict]`, `fit_pair_predictor(train_observations, *, l2=1e-6) -> dict`, and `evaluate_pair_prediction(model, heldout_observations, *, seeds) -> dict`.

- [ ] **Step 1: Write failing prediction tests**

Create synthetic train observations with a known linear target and 8 held-out pair keys per group. Assert:
```python
split = relay_atlas_prediction.split_model_pairs(keys)
assert set(split.values()) == {"fit", "holdout"} and len(split) == len(keys)
model = relay_atlas_prediction.fit_pair_predictor(train_obs, l2=1e-9)
assert set(model["train_pair_keys"]) == {o["pair_key"] for o in train_obs}
assert set(model["train_pair_keys"]).isdisjoint({o["pair_key"] for o in heldout_obs})
eval_out = relay_atlas_prediction.evaluate_pair_prediction(model, heldout_obs, seeds=PILOT_SEEDS)
assert eval_out["metrics"]["n"] == len(heldout_obs)
assert set(eval_out["metrics"]) >= {"mae", "constant_baseline_mae", "mae_improvement_vs_constant", "spearman_rho"}
```
Add tests that shared pair keys and `split != "fit"` input to `fit_pair_predictor` raise `ValueError`, and that `evaluate_pair_prediction` raises `ValueError` when any held-out `pair_key` appears in `model["train_pair_keys"]`. Assert repeated evaluation is identical for identical seeds and that bootstrap summaries vary deterministically with different seeds.

- [ ] **Step 2: Run tests and verify failure**

Run: `python3 -m unittest bench.test_relay_atlas_prediction -v`  
Expected: FAIL because the module does not exist.

- [ ] **Step 3: Implement deterministic split, linear fit, and evaluation**

Pair identity is `f"{sender_id}->{receiver_id}|L{src}->L{dst}"`. `split_model_pairs` sorts keys by `sha256(f"{seed}|{key}")` and puts the first `round(fraction * n)` keys in `holdout`, the rest in `fit`. Aggregate per-seed rows to one mean `delta_sym` per `(pair_key, map_class)`.

Feature vector keys are fixed: `src_depth_frac`, `dst_depth_frac`, `layer_offset`, `dim_ratio`, one-hot `dir=<sender_id>__<receiver_id>`, and one-hot `map=<map_class>`. Fit an unpenalized/lightly L2-regularized affine model with `np.linalg.solve`; store feature names, coefficients, intercept, `train_pair_keys`, and `feature_schema`. `evaluate_pair_prediction` rejects any train/held-out pair-key overlap, calls `relay_atlas_core.evaluate_prediction`, computes finite bootstrap 95% intervals for MAE and Spearman over held-out observations for each supplied seed (`n_resamples=2000`), and reports per-seed values.

- [ ] **Step 4: Run tests**

Run: `python3 -m unittest bench.test_relay_atlas_prediction -v`  
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add bench/relay_atlas_prediction.py bench/test_relay_atlas_prediction.py
git commit -m "feat(atlas): add held-out pair prediction analysis"
```

### Task 4: Family adapters over existing model engines

**Files:**
- Create: `bench/relay_atlas_probe.py`
- Test: `bench/test_relay_atlas_probe.py`

**Interfaces:**
- Consumes: an audit descriptor (`id`, `revision`, `hidden_dim`, `num_layers`, model directory) and existing read-only tokenizer/engine code.
- Produces: `require_single_token(tokenizer, word: str) -> int`, `open_family_model(descriptor, tmp_root: Path) -> AtlasFamilyModel`, and class `AtlasFamilyModel` with:
  - `token_id(word: str) -> int`
  - `last_token_states(texts: Sequence[str], layers: Sequence[int]) -> dict[int, np.ndarray]`
  - `boundary(text: str, layer: int) -> np.ndarray` (full token sequence at the residual boundary before `layer`)
  - `logprobs_from_boundary(boundary: np.ndarray, layer: int, prefix_slots: Optional[np.ndarray] = None) -> np.ndarray`

- [ ] **Step 1: Write failing adapter-helper tests**

Use a fake tokenizer whose `encode(" alpha")` returns `[1]` and `encode(" beta")` returns `[1, 2]`. Assert `require_single_token(fake, "alpha") == 1` and `ValueError` for `"beta"`. Assert `open_family_model` with a missing model file raises `FileNotFoundError` before any model allocation and never calls a URL opener. Add a shape test for a synthetic slot matrix: a non-4-row or wrong-width prefix passed to the boundary helper raises `ValueError`; non-finite arrays are rejected.

- [ ] **Step 2: Run tests and verify failure**

Run: `python3 -m unittest bench.test_relay_atlas_probe -v`  
Expected: FAIL because the module does not exist.

- [ ] **Step 3: Implement adapters**

For SmolLM2, wrap `ExactBPETokenizer`, `SmolLM2Full30LayerEngine`, `forward_hooked`, `splice_after_sink`, and `forward_prefix_batch_lps`; obtain boundaries through `forward_hooked(..., capture_boundaries=True)` and final log-probabilities from `log_softmax_f64`. For Qwen2.5, wrap `ExactBPETokenizer`, `_load_header`, `_load_qwen_layer`, `_layer_forward_single`, `QwenReceiverEngine`, `forward_qwen_prefix_batch_lps`, and `log_softmax_f64`; build the Qwen embedding memmap only inside `tmp_root / "relay_atlas_dev_cache"` from the pinned model file. Do not read any `causal_relay_*` cache, fitted map, task split, or existing report. `logprobs_from_boundary` inserts `prefix_slots` only when provided; the no-sender path uses the unmodified boundary sequence. Validate single-token answer IDs and all output finiteness.

- [ ] **Step 4: Run tests**

Run: `python3 -m unittest bench.test_relay_atlas_probe -v`  
Expected: all tests PASS. No test downloads weights or reads C01–C49 caches.

- [ ] **Step 5: Commit**

```bash
git add bench/relay_atlas_probe.py bench/test_relay_atlas_probe.py
git commit -m "feat(atlas): wrap cached model engines for pilot probes"
```

### Task 5: Zero-shot prefix-relay measurement and controls

**Files:**
- Create: `bench/relay_atlas_measure.py`
- Test: `bench/test_relay_atlas_measure.py`

**Interfaces:**
- Consumes: the Task 2 suite, two `AtlasFamilyModel` objects keyed by family ID, `relay_atlas_core.fit_atlas_map`, and `relay_atlas_core.cell_seed`.
- Produces: `measure_pilot(suite, models, *, seeds=PILOT_SEEDS, source_layers=(6, 12, 18, 21), dest_layers=(6, 12, 18, 20), map_classes=VALID_MAP_CLASSES, ridge_grid=RIDGE_MULT_GRID) -> dict` returning `{"payload": <relay-atlas dev input>, "controls": {...}}`. Module constants `SOURCE_LAYERS = (6, 12, 18, 21)` and `DEST_LAYERS = (6, 12, 18, 20)` (all `< 24`, valid boundary indices for both eligible families; 2 ordered directions × 4×4 layer combos = 32 pair keys, matching Task 6). Adapters must reject any layer `>= num_layers`.

- [ ] **Step 1: Write failing measurement tests**

Use two fake `AtlasFamilyModel`s with deterministic finite vectors and log-probabilities over a tiny vocabulary; dims must match the descriptors. Call `measure_pilot` with one source layer, one destination layer, map classes including `orthogonal` and `random_orthogonal`, and two seeds. Assert:
```python
assert out["payload"]["schema"] == relay_atlas_core.ATLAS_INPUT_SCHEMA
assert len(out["payload"]["pairs"]) == 2
assert len(out["payload"]["pairs"][0]["cells"]) == 1
cell = out["payload"]["pairs"][0]["cells"][0]
assert cell["observed_delta_sym"].keys() == set(map_classes)
assert all(math.isfinite(v) for v in cell["observed_delta_sym"].values())
assert {"text", "no_sender", "shuffled_sender", "random_map"} <= set(out["controls"])
```
Add tests that invalid target tokens, a prompt with fewer than 5 tokenized positions, or a mismatched model dimension raise `ValueError`, and that identical fitted matrices reuse cached receiver evaluations without changing outputs.

- [ ] **Step 2: Run tests and verify failure**

Run: `python3 -m unittest bench.test_relay_atlas_measure -v`  
Expected: FAIL because the module does not exist.

- [ ] **Step 3: Implement map fitting and receiver evaluation**

For every ordered eligible family pair and every source/destination layer combination:
1. Extract last-token neutral states for the 96 alignment-fit and 32 alignment-validation sentences at the chosen layers; these are the only arrays used for map fitting.
2. Fit each map class with `core.fit_atlas_map(..., val_source=..., val_target=..., ridge_grid=..., seed=core.cell_seed(seed, cell_key))`; validate all matrices/means are finite.
3. For each item, take the last 4 residual tokens at the source layer, map each slot with `AtlasMap.apply`, and inject those 4 slots into the receiver boundary at the destination layer. Evaluate receiver vocab log-probabilities for each item.
4. For each two-item scenario pair `(a, b)`, compute the mean of `causal_relay_stats.symmetric_swap_contrast` over own-vs-partner prefix swaps using actual target IDs, then average over 16 scenarios for the cell’s `observed_delta_sym[map_class]`.
5. Cache receiver boundaries per `(family, item, destination_layer)` and reuse evaluations when fitted matrix bytes and slot predictions are identical across seeds.
6. Record controls: `text` (receiver reads the sender clue text, no latent prefix), `no_sender` (receiver prompt only), `shuffled_sender` (deterministic cross-item latent permutation), and `random_map` (seeded `random_orthogonal`; already present in map rows). Each control reports mean target log-probability and target-minus-alternate margin with its sample count.

Serialize payload cells with inline arrays or relative `.npz` paths inside the cache, plus `observed_delta_sym` for every map class. Include model descriptors (`id`, `revision`, `hidden_dim`, `num_layers`) so the predictor can build all features.

- [ ] **Step 4: Run tests**

Run: `python3 -m unittest bench.test_relay_atlas_measure -v`  
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add bench/relay_atlas_measure.py bench/test_relay_atlas_measure.py
git commit -m "feat(atlas): measure zero-shot relay cells and controls"
```

### Task 6: Pilot CLI, schema-valid report, and first development run

**Files:**
- Create: `bench/run_relay_atlas_pilot.py`
- Test: `bench/test_run_relay_atlas_pilot.py`
- Generated artifacts: `bench/relay_atlas_resource_audit.json`, `bench/relay_atlas_pilot_report.json`

**Interfaces:**
- Consumes: Task 1 audit, Task 2 suite, Task 3 prediction, Task 4 adapters, Task 5 measurements, `relay_atlas_core.run_atlas_sweep`, `bench.big_bets.validate_result.validate_result`.
- Produces: `run_pilot(*, audit, suite, models, seeds=PILOT_SEEDS, source_commit: str, measure_fn=measure_pilot) -> dict` and CLI `main(argv=None) -> int`.

- [ ] **Step 1: Write failing runner tests**

With tiny fake models and the one-layer, one-destination test configuration, assert the returned report has `schema_version == "neuralese-big-bet-result-v1"`, `study_id == "DRAFT-RELAY-ATLAS"`, `status == "pilot"`, `evidence_class == "internal_self_reported"`, `development_only is True`, `confirmatory_claim is False`, and every row has `label == "development_exploratory"`. Assert `validate_result(report) == []`, `report["metrics"]["pair_prediction"]` exists, `report["deviations"]` contains the exact code `two_family_pilot`, and report artifacts contain the suite SHA-256. Add a test that an audit with fewer than 2 eligible families makes `run_pilot` return no report and raise `ValueError`.

- [ ] **Step 2: Run tests and verify failure**

Run: `python3 -m unittest bench.test_run_relay_atlas_pilot -v`  
Expected: FAIL because the runner module does not exist.

- [ ] **Step 3: Implement runner and report assembly**

Call `core.run_atlas_sweep(payload)`, then attach:
- `metrics["controls"]` from measurement;
- `metrics["pair_prediction"]` built from the 32 ordered model/layer-pair keys and `split_model_pairs`, fitting only on `"fit"` observations and evaluating `"holdout"` observations across five bootstrap seeds;
- `uncertainties` with per-cell seed ranges, prediction bootstrap intervals, and the narrow scope note;
- `deviations` containing `two_family_pilot` and the reserved Pythia note;
- `limits` stating exploratory status, two families only, zero-shot maps, no pretraining contamination guarantee, and no confirmatory claim;
- `artifacts` with hashes/relative paths for the suite, audit, runner, measurement module, and cache manifest (never raw cache file contents).

Set `source_commit` to the explicit `--source-commit` value, verify it against `git rev-parse HEAD` unless `--allow-dirty-unrelated` is supplied for unrelated pre-existing files, and write strict JSON. CLI order: write audit first, then run pilot and write report.

- [ ] **Step 4: Run tests and execute the development pilot**

Run:
```bash
python3 -m unittest bench.test_run_relay_atlas_pilot -v
python3 bench/relay_atlas_audit.py --out bench/relay_atlas_resource_audit.json
python3 bench/run_relay_atlas_pilot.py --suite bench/relay_atlas_dev_suite_v1.json --audit bench/relay_atlas_resource_audit.json --out bench/relay_atlas_pilot_report.json --tmp-root .relay_atlas_dev_cache
python3 bench/big_bets/validate_result.py bench/relay_atlas_pilot_report.json
```
Expected: unit tests PASS, audit shows 2 eligible/1 reserved, pilot completes with all rows finite and `development_exploratory`, and `validate_result` prints `PASS` with zero errors. If the real pilot cannot run because a cached model fails the audit, commit only the implementation/tests, record the blocker in the audit, and do not fabricate a report.

- [ ] **Step 5: Commit pilot code and actual artifacts only**

After confirming the report is schema-valid and contains no fabricated values:
```bash
git add bench/run_relay_atlas_pilot.py bench/test_run_relay_atlas_pilot.py bench/relay_atlas_resource_audit.json bench/relay_atlas_pilot_report.json
git commit -m "feat(atlas): run two-family development pilot"
```
Do not add `.relay_atlas_dev_cache` or generated raw cache arrays.

### Task 7: Freeze-gate checker, pilot note, and CI wiring

**Files:**
- Create: `bench/check_relay_atlas_freeze.py`
- Test: `bench/test_relay_atlas_freeze.py`
- Generated: `bench/relay_atlas_freeze_gate.json`
- Create: `docs/research/RELAY_ATLAS_PILOT.md`
- Modify: `bench/prereg/DRAFT-RELAY-ATLAS.md`
- Modify: `.github/workflows/evidence.yml`

**Interfaces:**
- Consumes: audit JSON, pilot report, and a metadata-only `release` mapping.
- Produces: `evaluate_freeze_gate(audit, report, release=None) -> dict` with `freeze_ready`, `blockers`, and copied metadata; CLI exits 0 when the gate is evaluated (even when blocked) and 2 on invalid input.

- [ ] **Step 1: Write failing gate tests**

Assert a fully populated valid fixture yields `freeze_ready is True` and `blockers == []`. For each of the following, mutate one field and assert `freeze_ready is False` with a matching blocker code: `eligible_count < 3`, `report["confirmatory_claim"] is True`, `report["status"] != "pilot"`, `evidence_class != "internal_self_reported"`, missing `owner_approval`, missing `prereg_sha256`, missing `hidden_split_sha256`, missing `custodian`, missing `reveal_rule`, or missing `external_reviewer_contact`. Assert the function never opens a split file and never creates a manifest.

- [ ] **Step 2: Run tests and verify failure**

Run: `python3 -m unittest bench.test_relay_atlas_freeze -v`  
Expected: FAIL because the module does not exist.

- [ ] **Step 3: Implement gate check and current blocked artifact**

Required release metadata keys are `owner_approval: true`, 64-hex `prereg_sha256` and `hidden_split_sha256`, non-empty `custodian`, `reveal_rule`, and `external_reviewer_contact`. `eligible_count` must be at least 3. Evaluate them only as metadata; no hidden data path is accepted. Write the gate report for the current 2-family audit with no release metadata, producing blockers including `fewer_than_three_eligible_families`, `owner_approval_missing`, and `hidden_split_not_frozen`.

- [ ] **Step 4: Write the pilot research note and wire CI tests**

`docs/research/RELAY_ATLAS_PILOT.md` must record the actual suite/report hashes, eligible/reserved families, task-family names, sample counts, controls, prediction MAE/Spearman versus constant baseline with bootstrap uncertainty, explicit two-family deviation, and the complete freeze blocker list. Update `bench/prereg/DRAFT-RELAY-ATLAS.md` status to `development pilot complete; not frozen; confirmatory blocked` without changing its hypotheses or claiming a scaling law. Add this CI step after existing evidence tests:
```yaml
      - name: Run Relay Atlas pilot tests
        run: python3 -m unittest bench.test_relay_atlas bench.test_relay_atlas_audit bench.test_relay_atlas_dev_data bench.test_relay_atlas_prediction bench.test_relay_atlas_probe bench.test_relay_atlas_measure bench.test_run_relay_atlas_pilot bench.test_relay_atlas_freeze -v
```

- [ ] **Step 5: Run final local verification**

Run:
```bash
python3 -m unittest bench.test_relay_atlas bench.test_relay_atlas_audit bench.test_relay_atlas_dev_data bench.test_relay_atlas_prediction bench.test_relay_atlas_probe bench.test_relay_atlas_measure bench.test_run_relay_atlas_pilot bench.test_relay_atlas_freeze -v
python3 bench/check_relay_atlas_freeze.py --audit bench/relay_atlas_resource_audit.json --report bench/relay_atlas_pilot_report.json --out bench/relay_atlas_freeze_gate.json
python3 bench/big_bets/validate_result.py bench/relay_atlas_pilot_report.json
```
Expected: all tests PASS, report validation PASS, gate output has `freeze_ready: false` with the expected blockers.

- [ ] **Step 6: Commit explicit paths**

```bash
git add bench/check_relay_atlas_freeze.py bench/test_relay_atlas_freeze.py bench/relay_atlas_freeze_gate.json docs/research/RELAY_ATLAS_PILOT.md bench/prereg/DRAFT-RELAY-ATLAS.md .github/workflows/evidence.yml
git commit -m "docs(atlas): record two-family pilot and freeze blockers"
```

## Completion Handoff

Do not push or open a public call from this plan alone. After owner approval, fetch/rebase while preserving unrelated dirty files, push only the commits containing the explicit paths above, read the actual Evidence/Paper/Pages CI logs, and report failures or skips verbatim. External reproduction, expert review, and security-audit counts remain zero.
