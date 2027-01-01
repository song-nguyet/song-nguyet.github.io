# Bench-Agent Qwen2.5-0.5B Slot Encoder Pilot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the existing 16 B slot encoder–decoder pilot with frozen cached Qwen2.5-0.5B final-layer hidden features and emit a validated development-only report.

**Architecture:** Extend `bench/agent_slot_encoder_pilot.py` with a lazy `QwenHiddenEmbedder` wrapping `mechanistic_patching_pilot.QwenPatchingBackend`, grouping texts by token length and mean-pooling layer-24 states. Add `--sender-model {smol,qwen}` and model-specific deviation/manifest while keeping Smol default/artifact unchanged.

**Tech Stack:** Python 3 + existing NumPy cached Qwen backend, existing pilot/training/contract code, `unittest`, `bench/big_bets/validate_result.py`.

**Spec:** `docs/superpowers/specs/2027-01-01-bench-agent-qwen-slot-encoder-design.md`

## Global Constraints

- No change to contract, split IDs, train/test seeds, training hyperparameters, or existing Smol report.
- Qwen hidden size 896, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, cached files only, no downloads.
- Output artifact `bench/results/bench_agent_slot_encoder_qwen_pilot_v1.json`; deviations include `one_cached_sender_model_qwen25_05b`; same explicit non-claims/limits.
- Unit tests model-free via injected fake backend; no changes to existing splits/reports/audit/freeze/CLAIMS.

## Review Focus

- Qwen mean pooling must preserve input order across differing token lengths and reject non-finite/wrong-shape hidden states.
- Smol default path/report and existing tests remain unchanged; Qwen deviation/manifest cannot leak Smol label.
- Contract wire accounting/modes and report validity mirrored from Smol pilot.
- Real Qwen run must use cached checkpoint only and keep explicit non-claims.

---

### Task 1: Add Qwen embedder wrapper, CLI model selection, and model-free tests

**Files:**
- Modify: `bench/agent_slot_encoder_pilot.py`
- Modify: `bench/test_agent_slot_encoder_pilot.py`

- [ ] **Step 1: Write failing tests** with a fake Qwen backend providing `encode(text)`, `num_layers`, `hidden_size`, `capture_states(sequences, layers)` for mean-pool behavior across mixed sequence lengths/order, plus test `--sender-model qwen` model selection/deviation via injected fake embedder or helper `deviations_for_embedder`.
- [ ] **Step 2: Run `python3 -m unittest bench.test_agent_slot_encoder_pilot -v` and verify failure.**
- [ ] **Step 3: Implement `QwenHiddenEmbedder(backend=None)`**, length-grouped capture and mean-pool, `model_id`/revision/runtime attrs; add `--sender-model {smol,qwen}` CLI and model-aware deviation/manifest; keep Smol defaults unchanged.
- [ ] **Step 4: Run tests and verify pass; commit code/tests.**

### Task 2: Run real cached Qwen2.5-0.5B pilot and generate report

**Files:**
- Create: `bench/results/bench_agent_slot_encoder_qwen_pilot_v1.json`

- [ ] **Step 1: Commit code/tests, then run** `python3 -m bench.agent_slot_encoder_pilot --sender-model qwen --source-commit <commit> --out bench/results/bench_agent_slot_encoder_qwen_pilot_v1.json` with timeout; preserve exact/weak results.
- [ ] **Step 2: Validate report** with `bench/big_bets/validate_result.py`; verify existing Smol report unchanged; commit report.

### Task 3: Docs, full verification, and PR

**Files:**
- Modify: `bench/BENCH_AGENT.md`

- [ ] **Step 1: Record Qwen manifest, held-out metrics/controls, and explicit synthetic/one-family non-claims.**
- [ ] **Step 2: Run full relevant tests, validate both Smol/Qwen reports, verify protected artifacts unchanged.**
- [ ] **Step 3: Commit docs and open PR** from `feat/bench-agent-qwen-slot-encoder` to `main` with development-only scope.