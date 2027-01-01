# DRAFT-BENCH-AGENT Latent Transport Contract Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Define and test a deterministic sender/receiver latent transport contract with K=1/K=3 slots, byte accounting, controls, and a synthetic-only development report.

**Architecture:** Add `bench/agent_transport.py` as a pure-stdlib protocol/codec/accounting module and `bench/agent_transport_pilot.py` for a deterministic synthetic sender/receiver run emitting a validator-clean development envelope. No model, C15 checkpoint, transformer splice, or existing split/report/audit/freeze changes.

**Tech Stack:** Python 3 standard library, existing `agent_harness` budgets/envelope, `bench/big_bets/validate_result.py`, `unittest`.

**Spec:** `docs/superpowers/specs/2027-01-01-bench-agent-latent-protocol-design.md`

## Global Constraints

- `SLOT_COUNT = {"latent_k1": 1, "latent_bus_k3": 3}`, `FOCUS_VALUES = 4`, `SLOT_BYTES = 16`; K=1=16 B, K=3=48 B ≤ existing 64 B latent budget.
- Pure stdlib, deterministic from seed, no numpy/model/network; no C15 checkpoint or splice.
- Controls `repeated_k1`, `random_slots`, `slot_shuffle`, `no_sender` preserve documented byte/slot semantics.
- No changes to existing splits, results, resource audit, freeze gate, `CLAIMS.md`, or `agent_harness.py` mode semantics.
- Report is synthetic transport only with explicit non-model/non-protocol-measurement limits and `development_only=true`, `confirmatory_claim=false`.

## Review Focus

- Encoding must preserve exact float32 slot bytes/digest and reject wrong dims/non-finite values.
- K=1/K=3/repeated-K1/random/shuffle/no-sender accounting must match budget rules and be deterministic by seed.
- Sender must never receive oracle/spec metadata.
- Synthetic report must validate and never imply real model or latent-bus benefit.
- Existing 43 Bench-Agent tests and historical artifacts must stay unchanged.

---

### Task 1: Implement `bench/agent_transport.py` contract + tests

**Files:**
- Create: `bench/agent_transport.py`
- Create: `bench/test_agent_transport.py`

**Interfaces:**
- Produces `SLOT_COUNT`, `FOCUS_VALUES=4`, `SLOT_BYTES=16`, `encode_slot(values) -> bytes`, `decode_slot(data) -> list[float]`, `slot_digest(slots) -> str`.
- Produces `fragment_slots(fragment_index, fragment_id, count, dim=FOCUS_VALUES, seed=0) -> list[list[float]]`, `repeated_k1_slots(slots, count)`, `random_slots(count, dim=FOCUS_VALUES, seed=0)`, `shuffle_slots(slots, seed=0)`.
- Produces `latent_usage(mode, payload_budget_bytes=64) -> dict` and `encode_slots(slots) -> bytes`.

- [ ] **Step 1: Write failing tests** for exact 16-byte float32 encode/decode roundtrip, invalid dim/non-finite/bytes rejection, deterministic digests, fragment slots reproducibility, repeated_k1 = K1 bytes ×3, random/shuffle determinism/seed variation, and `latent_usage` for `latent_k1`/`latent_bus_k3`/`no_sender` including budget rejection.
- [ ] **Step 2: Run `python3 -m unittest bench.test_agent_transport -v` and verify failure.**
- [ ] **Step 3: Implement `bench/agent_transport.py`** using `struct` float32 packing, canonical JSON hashing, deterministic `random.Random(seed)` values, and strict input validation.
- [ ] **Step 4: Run tests and verify pass; commit module/tests.**

### Task 2: Implement synthetic transport pilot report + tests

**Files:**
- Create: `bench/agent_transport_pilot.py`
- Modify: `bench/test_agent_transport.py`
- Output: `bench/results/bench_agent_transport_contract_v1.json`

**Interfaces:**
- Produces `build_report(*, source_commit: str, seeds: Sequence[int] = (0,)) -> dict`; synthetic sender takes only fragment text/index/id/seed, receiver takes query + slot bytes only.
- Emits `neuralese-big-bet-result-v1` with `study_id="DRAFT-BENCH-AGENT"`, synthetic deviations, exact synthetic vs lossy synthetic condition, validated envelope.

- [ ] **Step 1: Write failing tests** for deterministic synthetic split/report, sender never reads oracle/spec, exact synthetic sender/receiver solves all synthetic items, lossy synthetic condition scores lower than exact, report validates with `development_only=true`/`confirmatory_claim=false`, deviations include `synthetic_transport_only`, `no_real_model_splice`, `contract_scaffold_not_protocol_measurement`, and limits explicitly deny model/latent-bus measurement.
- [ ] **Step 2: Run tests and verify failure.**
- [ ] **Step 3: Implement `bench/agent_transport_pilot.py`** with a tiny deterministic 6–8 item fragment/query split, `ExactSyntheticReceiver` and `LossySyntheticReceiver` (mean of slots), measurement rows by transport condition, and validated report.
- [ ] **Step 4: Run tests and verify pass; generate report with concrete source commit and validate with `bench/big_bets/validate_result.py`; commit.**

### Task 3: Documentation and final verification

**Files:**
- Modify: `bench/BENCH_AGENT.md`

- [ ] **Step 1: Document contract, slot bytes, controls, synthetic-only status, and explicit non-claims.**
- [ ] **Step 2: Run full relevant tests** (`python3 -m unittest bench.test_agent_transport bench.test_bench_agent_model_backend bench.test_agent_harness_v2 bench.test_bench_agent_rule_baseline_v2 bench.test_agent_harness bench.test_bench_agent_split bench.test_bench_agent_rule_baseline bench.test_bench_agent_harness_pilot bench.test_bench_agent_freeze -q`) and validate report; protected artifacts unchanged.
- [ ] **Step 3: Commit docs and open PR** from `feat/bench-agent-latent-protocol` to `main` with development-only scope noted.