# Bench-Agent SmolLM2 Slot Encoder–Decoder Pilot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train and run a real cached SmolLM2-135M feature encoder + small receiver on the frozen 16-byte float32 Bench-Agent slot contract for deterministic fragment-sum tasks.

**Architecture:** Add one pilot module (`bench/agent_slot_encoder_pilot.py`) plus tests. It generates train/held-out fragment-sum splits, extracts frozen SmolLM2 mean-pooled hidden states for unique fragment texts, trains a per-slot linear encoder to 4-D float32 (16 B) and a tanh MLP receiver to sum classes, evaluates all contract modes through `agent_transport` wire encoding, and emits a validated development-only report. Tests inject a fake embedder; only the final artifact uses cached SmolLM2.

**Tech Stack:** Python 3 stdlib orchestration + NumPy (already used by hub pilots), cached pure-NumPy `SmolContextualHiddenEmbedder`/SmolLM2-135M for real run, existing `agent_transport`, `agent_harness.wilson_ci95`, `bench/big_bets/validate_result.py`, `unittest`.

**Spec:** `docs/superpowers/specs/2027-01-01-bench-agent-slot-encoder-design.md`

## Global Constraints

- Deterministic split: train seed `20261230` (60 items), held-out seed `20270101` (40 items), 3 fragments/item, values `1..5`, answer sum `3..15`.
- Slot wire format: exactly 4 float32 = 16 B/slot via `agent_transport.encode_slot/decode_slot`; K=1=16 B, K=3=48 B; modes `latent_bus_k3`, `latent_k1`, `repeated_k1`, `slot_shuffle`, `random_slots`, `no_sender`.
- No modifications to `agent_transport.py`, existing splits/reports, model backend, resource audit, freeze gate, or `CLAIMS.md`.
- Report must be `development_only=true`, `confirmatory_claim=false`, with deviations `synthetic_fragment_sum_contract_only`, `one_cached_sender_model_smollm2`, `no_llm_text_receiver_baseline`, `small_trained_receiver_mlp`; limits explicitly deny Bench-Agent v2 JSON task/protocol superiority/hidden-split/confirmatory claims.
- Unit tests must not require SmolLM2/network and should stay fast.

## Review Focus

- Held-out split must be disjoint by seed and never used in training; split hash deterministic.
- Sender model features only from fragment texts; receiver sees only decoded contract slots + query; no oracle/spec access.
- Every evaluated mode must encode/decode through contract byte codec and report exact 16/48-byte accounting.
- Control modes must use the same trained receiver and be honest (no oracle leaks); no-sender must be zero slots/payload.
- Report must validate and existing 56 protected tests/artifacts must remain unchanged.

---

### Task 1: Implement split, training, contract inference, and report builder + fake-embedder tests

**Files:**
- Create: `bench/agent_slot_encoder_pilot.py`
- Create: `bench/test_agent_slot_encoder_pilot.py`

**Interfaces:**
- Produces `generate_fragment_sum_split(seed, items_per_family=60) -> dict` with deterministic items/`split_id`/`split_hash(...)`.
- Produces `run_pilot(*, source_commit, embedder=None, train_seed=20261230, test_seed=20270101, train_items=60, test_items=40, epochs=600, lr=0.01, seeds=(7,), artifacts=None) -> dict`; `build_report` alias/wrapper and CLI `--source-commit --out`.
- Produces `SmolHiddenEmbedder` lazy wrapper around `SmolContextualHiddenEmbedder` with `encode_texts(texts)` and `hidden_size`.

- [ ] **Step 1: Write failing tests** using `FakeEmbedder` (deterministic features encoding fragment index/value, `encode_texts`) for deterministic split/answer/hash, disjoint train/test IDs/textual features training only on train seed, contract modes/usage (K3=48 B, K1=16 B, no_sender=0 B), `run_pilot` validates with `validate_result`, deviations/limits/development flags, deterministic by seed, and exact K3 accuracy >= controls (not hardcode model result).
- [ ] **Step 2: Run `python3 -m unittest bench.test_agent_slot_encoder_pilot -v` and verify failure.**
- [ ] **Step 3: Implement `bench/agent_slot_encoder_pilot.py`** with fragment-sum generator, frozen-feature lookup (only unique fragment texts), linear slot encoder + tanh MLP receiver per seed trained by full-batch Adam cross-entropy over sum classes 3..15, contract codec at inference, control modes, Wilson CIs, MAE/correlation diagnostics, envelope + deviations/limits.
- [ ] **Step 4: Run unit tests and verify pass; commit module/tests.**

### Task 2: Run real cached SmolLM2-135M pilot and generate validated artifact

**Files:**
- Create: `bench/results/bench_agent_slot_encoder_pilot_v1.json`

- [ ] **Step 1: Verify cached SmolLM2 files exist** (`$TMPDIR/smollm2_safetensors_cache/model.safetensors`, `tokenizer.json`).
- [ ] **Step 2: Commit code/tests, then run CLI** `python3 -m bench.agent_slot_encoder_pilot --source-commit <commit> --out bench/results/bench_agent_slot_encoder_pilot_v1.json` with timeout; preserve whatever exact/control results occur (negative/weak results kept).
- [ ] **Step 3: Validate report** with `python3 bench/big_bets/validate_result.py bench/results/bench_agent_slot_encoder_pilot_v1.json`; commit report.

### Task 3: Document result, verify protected artifacts, and open PR

**Files:**
- Modify: `bench/BENCH_AGENT.md`

- [ ] **Step 1: Record real model/feature manifest, split seeds, slot bytes/modes, measured exact/MAE/correlation/control results, and explicit non-claims/limits.**
- [ ] **Step 2: Run full relevant tests** (`python3 -m unittest bench.test_agent_slot_encoder_pilot bench.test_agent_transport bench.test_bench_agent_model_backend bench.test_agent_harness_v2 bench.test_bench_agent_rule_baseline_v2 bench.test_agent_harness bench.test_bench_agent_split bench.test_bench_agent_rule_baseline bench.test_bench_agent_harness_pilot bench.test_bench_agent_freeze -q`), validate report, and verify protected artifacts unchanged vs `origin/main`.
- [ ] **Step 3: Commit docs and open PR** from `feat/bench-agent-slot-encoder-pilot` to `main` with development-only scope noted.