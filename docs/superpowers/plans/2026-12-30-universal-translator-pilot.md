# DRAFT-UNIVERSAL-TRANSLATOR Development Pilot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a reproducible, development-only `DRAFT-UNIVERSAL-TRANSLATOR` pilot that measures whether R1 (vocabulary-frozen embedding) and R2 (neutral-corpus) maps retain the R3 task-fitted swap-contrast advantage on a fresh dev suite, with matched controls, and blocks freeze until resource/approval gates are met.

**Architecture:** Pure-NumPy `bench/translator_maps.py` for the three map regimes and retention statistics. A fresh dev suite generator (`bench/translator_dev_data.py`) and contamination scanner. A measurement module (`bench/translator_measure.py`) reuses the committed Atlas model adapters (`bench/relay_atlas_probe.py`) and symmetric swap contrast (`bench/causal_relay_stats.py`) without touching Atlas files. A CLI runner (`bench/run_translator_pilot.py`) emits a schema-valid Big-Bet envelope; a metadata-only freeze gate (`bench/check_translator_freeze.py`) blocks until a genuinely unseen model pair/family and all approval inputs exist.

**Tech Stack:** Python 3.12+, stdlib, NumPy 2.5.5, `unittest`. No downloads, no PyTorch/Transformers, no new claims.

**Spec:** `bench/prereg/DRAFT-UNIVERSAL-TRANSLATOR.md`; program design `docs/superpowers/specs/2026-12-26-neuralese-big-bets-design.md` (bet #2).

## Global Constraints

- Preserve Baseline 2026 `v5.0.0`, all existing reports/figures/artifacts/claims; never edit `CLAIMS.md`. All outputs are `pilot` / `development_exploratory` / `internal_self_reported`.
- External independent reproductions = 0, expert review = 0, security audit = 0, Phase 0 incomplete. No confirmatory claim, no hidden split, no "universal translator"/"any-to-any" wording.
- Do not modify/stage active C50/C51 (Pythia/C48b) or C15 files, Atlas files (`bench/relay_atlas_*`, `bench/run_relay_atlas_pilot.py`), or sibling repos. Stage explicit paths only; `unittest` only; fetch/rebase before push; verify actual CI logs.
- **Resource scope (2026-12-30 audit):** cached weights exist only for SmolLM2-135M and Qwen2.5-0.5B; Pythia-70M has only config/tokenizer (`$TMPDIR/pythia_70m`, 2.1 MB, no weights); GPT-2 has embeddings only. No downloads are approved. Run a **two-family development-only pilot** on new layer pairs and a fresh dev suite, and label `scope_deviation: "two_family_no_unseen_pair"`. The freeze gate must block until an unseen model pair/family (or owner-approved download) plus all approval inputs exist.
- Use seeds `PILOT_SEEDS = (20261230, 20261231, 20260101, 20260102, 20260103)`; no reuse of C01–C49 or Atlas dev-suite items, evaluation caches, or fitted maps. Neutral corpus for R2 may reuse the frozen `bench/splits/relay_neutral_align_v1.json` (canonical SHA `884a52a9…fe8ab1`) because it is label-free; record that choice.

## Review Focus

- **Vocabulary leakage into R2/R1:** R1 must use only paired vocabulary embeddings and R2 only neutral alignment rows; task targets/answers must never reach their fitting functions. Tested in Tasks 2 and 3.
- **Matched-budget / matched-endpoint comparison:** all regimes evaluated on the same items, layers, endpoint, seeds, and receiver calls; `R = (M_R2 − M_raw)/(M_R3 − M_raw)` must guard zero/negative denominators. Tested in Task 3.
- **Contamination or ID reuse:** new suite prompts/IDs colliding with `bench/splits/*.json` or the Atlas dev suite must fail before model extraction. Tested in Task 2.
- **Scope deviation and freeze bypass:** fewer than 3 families, an unseen-pair flag false, missing owner/prereg/hidden-split/custodian/reveal/reviewer metadata, or confirmatory_claim not exactly False must keep `freeze_ready == false`. Tested in Task 5.
- **No model-gated test in CI:** CI tests are model-free/fast; no downloads or hidden-split access. Tested in Tasks 4–5.

---

## File Map

- Create: `bench/translator_maps.py`, `bench/translator_dev_data.py`, `bench/translator_dev_suite_v1.json`, `bench/translator_measure.py`, `bench/run_translator_pilot.py`, `bench/check_translator_freeze.py`
- Create tests: `bench/test_translator_maps.py`, `bench/test_translator_dev_data.py`, `bench/test_translator_measure.py`, `bench/test_run_translator_pilot.py`, `bench/test_translator_freeze.py`
- Create generated artifacts: `bench/translator_resource_audit.json`, `bench/universal_translator_pilot_report.json`, `bench/translator_freeze_gate.json`, `docs/research/UNIVERSAL_TRANSLATOR_PILOT.md`
- Modify: `bench/prereg/DRAFT-UNIVERSAL-TRANSLATOR.md` (status/blockers only), `.github/workflows/evidence.yml` (one model-free test step)

### Task 1: Read-only resource audit and scope record

**Files:**
- Create: `bench/translator_resource_audit.json` (generated), `bench/test_run_translator_pilot.py` (only the audit test for now)
- Modify: `bench/prereg/DRAFT-UNIVERSAL-TRANSLATOR.md` (status line only)

**Interfaces:**
- Produces: `audit_translator_models(tmp_root: Path) -> dict` in `run_translator_pilot.py` returning `{schema, eligible[], unavailable[], scope_deviation, unseen_pair_available: False, freeze_ready: False, downloads_attempted: False, tmp_root}`. Reuse `bench/relay_atlas_audit.py` file checks (read-only) for the two cached families; record Pythia/GPT-2 unavailability reasons and `pythia_reserved`.

- [ ] **Step 1:** Write failing test using temp cache fixtures: 2 verified families ⇒ `eligible_count == 2`, `scope_deviation == "two_family_no_unseen_pair"`, `unseen_pair_available is False`, `freeze_ready is False`, no network. Run `python3 -m unittest bench.test_run_translator_pilot -v` (expected FAIL: module missing).
- [ ] **Step 2:** Implement audit; run the audit CLI/output `python3 bench/run_translator_pilot.py --audit-only --out bench/translator_resource_audit.json` against the real `$TMPDIR`; assert 2 eligible + reasons; commit explicit paths `bench/run_translator_pilot.py bench/test_run_translator_pilot.py bench/translator_resource_audit.json`.

### Task 2: Fresh development suite + contamination scan

**Files:**
- Create: `bench/translator_dev_data.py`, `bench/test_translator_dev_data.py`, `bench/translator_dev_suite_v1.json`

**Interfaces:**
- Produces: `build_suite(seed: int = 20261230) -> dict`, `scan_existing(suite, splits_dir: Path, atlas_suite: Path, threshold: float = 0.9) -> dict`, `assert_clean(suite, splits_dir, atlas_suite) -> None`. Suite schema `neuralese.translator-dev-suite.v1` with 4 fresh task families (not `compass_turn|season_cycle|color_mix|weekday_next`), 32 items / 16 scenarios, every answer word single-token in both cached tokenizers (use `relay_atlas_probe.require_single_token`; a test may skip tokenizer-only check if caches absent, but generator itself must be deterministic).

- [ ] **Step 1:** Failing tests: exact counts/families, deterministic rebuild, duplicate ID/normalized prompt rejection, exact/near match against a temp split and against `bench/relay_atlas_dev_suite_v1.json` rejected, every answer word passes single-token in both cached tokenizers when present.
- [ ] **Step 2:** Implement generator + scanner reusing `bench/big_bets/contamination.py`; regenerate `bench/translator_dev_suite_v1.json`; verify zero matches; commit explicit paths.

### Task 3: Map regimes R1/R2/R3 and retention statistics

**Files:**
- Create: `bench/translator_maps.py`, `bench/test_translator_maps.py`

**Interfaces:**
- Produces:
  - `fit_vocab_map(source_emb, target_emb, *, shared_rows, method="orthogonal"|"ridge", ridge_mult=0.1) -> AtlasMap`-shaped object (`apply`, `matrix`, `source_mean`, `target_mean`, `metadata`) using only paired vocabulary embeddings (R1).
  - `fit_neutral_map(src_fit, tgt_fit, src_val, tgt_val, *, method, seed) -> AtlasMap`-shaped (R2; wraps `relay_atlas_core.fit_atlas_map`).
  - `fit_task_map(src_fit, tgt_fit, src_val, tgt_val, *, method, seed)` (R3; same fitter, explicitly separate call path).
  - `retention_ratio(m_raw, m_r2, m_r3) -> dict` (`value`, `denominator`, `defined: bool`) — `defined` only when `m_r3 - m_raw` is finite and > `1e-9`; otherwise `value=None`; never divides by zero.
  - `fit_random_map(shape, *, seed)`, `fit_wrong_direction_map(...)` controls.

- [ ] **Step 1:** Failing tests: synthetic aligned spaces recover orthogonal map (`cosine_centered > 0.95`); R1/R2 fit reject non-finite/empty/row-mismatch; retention ratio zero/negative denominator has `defined=False`; R2 rejects inputs containing task labels (API accepts arrays only, test ensures task-answer arrays never passed in runner call order — runner test in Task 4).
- [ ] **Step 2:** Implement using `relay_atlas_core.fit_atlas_map` / `orth_procrustes` formulas without modifying core; run `python3 -m unittest bench.test_translator_maps -v`; commit explicit paths.

### Task 4: Pilot measurement + schema-valid report runner

**Files:**
- Create: `bench/translator_measure.py`, `bench/run_translator_pilot.py` (extend Task 1 CLI), tests `bench/test_translator_measure.py`, `bench/test_run_translator_pilot.py`, generated `bench/universal_translator_pilot_report.json`

**Interfaces:**
- `measure_translator(suite, models, *, seeds=PILOT_SEEDS, source_layers, dest_layers, cache_dir=None, checkpoint_dir=None) -> dict` returning cells per (direction, src, dst, regime ∈ {raw, r1_vocab, r2_neutral, r3_task, random_orthogonal, wrong_direction}) with per-seed `delta_sym` derived from actual receiver log-probs via `symmetric_swap_contrast`; controls `text`, `no_sender`, `shuffled_sender`; R1 embeddings loaded from pinned cached `$TMPDIR/cross_family_safetensors_v2/{matched3_16384.json,qwen25_05b_emb_16384.npy,smollm2_135m_emb_16384.npy}` (SHA-pinned by `repro/baseline_v5_metrics.json`; no forward pass).
- `run_pilot(*, audit, suite, models, seeds=PILOT_SEEDS, source_commit, source_layers=(18,), dest_layers=(22,), cache_dir=None, checkpoint_dir=None) -> dict` emits `neuralese-big-bet-result-v1`, `study_id="DRAFT-UNIVERSAL-TRANSLATOR"`, `status="pilot"`, `evidence_class="internal_self_reported"`, `development_only=True`, `confirmatory_claim=False`, deviations `two_family_no_unseen_pair`, limits including R1 restricted to 16,384 shared rows and no unseen-pair claim; validates via `bench/big_bets/validate_result.py`.

- [ ] **Step 1:** Failing tests with deterministic fake models: all regimes share items/layers/seeds/endpoints and the same receiver call count; payload schema valid; `validate_result == []`; `<=1` eligible family raises; missing/incorrect pinned embedding SHA raises before fit.
- [ ] **Step 2:** Implement measurement with checkpoint reuse (atomic JSON checkpoints under `checkpoint_dir`) and batched logprob caching mirroring `relay_atlas_measure`; run unit tests (model-free). Real reduced-grid run uses source layer 18, destination layer 22, both directions (fast Qwen receiver path; expected ≤~10 min). If real run fails/too slow, record blocker and commit code/tests only — never fabricate. On success validate with `python3 bench/big_bets/validate_result.py bench/universal_translator_pilot_report.json` and commit report + audit only. Do not commit caches.

### Task 5: Freeze gate, pilot note, CI

**Files:**
- Create: `bench/check_translator_freeze.py`, `bench/test_translator_freeze.py`, `bench/translator_freeze_gate.json`, `docs/research/UNIVERSAL_TRANSLATOR_PILOT.md`
- Modify: `.github/workflows/evidence.yml` (append one step running the 5 translator test modules), `bench/prereg/DRAFT-UNIVERSAL-TRANSLATOR.md` (status line: `development pilot complete; not frozen; confirmatory blocked`)

**Interfaces:**
- `evaluate_translator_gate(audit, report, release=None) -> {freeze_ready, blockers, metadata_only}`. Required for `True`: `eligible_count >= 3`, `unseen_pair_available is True`, report status `pilot`/evidence `internal_self_reported`/`confirmatory_claim is False`/`development_only is True`, release `owner_approval is True`, 64-hex `prereg_sha256` + `hidden_split_sha256`, non-empty `custodian`, `reveal_rule`, `external_reviewer_contact`. Current audit-only or reduced-grid run yields blockers `fewer_than_three_eligible_families`, `no_unseen_model_pair`, `owner_approval_missing`, `prereg_sha256_missing`, `hidden_split_not_frozen`, `custodian_missing`, `reveal_rule_missing`, `external_reviewer_contact_missing`.

- [ ] **Step 1:** Failing gate tests for valid fixture and each single-field mutation (incl. `unseen_pair_available=False`, `confirmatory_claim` missing/None); assert the gate never opens a split file or creates a manifest.
- [ ] **Step 2:** Implement gate, generate `bench/translator_freeze_gate.json`, write the pilot note with actual report hashes/metrics/R-retention (or `pending/blocked` verbatim if no run), update prereg status line, append CI step, run the full 5-module suite, `validate_result`, gate CLI, and `git diff --check`; commit explicit paths.

## Completion Handoff

Do not post external calls or push any claim. After owner approval, push only explicit paths, read actual Evidence/Paper CI logs, and report failures verbatim. Closing state: external = 0, expert = 0, audit = 0, Phase 0 incomplete, no `CLAIMS.md` change, no hidden split, scope deviation recorded.
