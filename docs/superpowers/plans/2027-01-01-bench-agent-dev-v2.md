# DRAFT-BENCH-AGENT dev split v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a deterministic harder development split v2 for `DRAFT-BENCH-AGENT` and prove the existing rule-text parser no longer hits the ceiling on it.

**Architecture:** Add `bench/agent_harness_v2.py` with four harder compositional task families and a templated oracle/verifier. `bench/agent_harness.py` delegates `verify_answer` to v2 only when a task carries `task_version="v2"`, keeping the existing harness/evaluate split API and v1 behavior unchanged. Add a v2 surface-parser baseline report and tests.

**Tech Stack:** Python 3 standard library, existing `bench/agent_harness.py` and `bench/big_bets/validate_result.py`, `unittest`.

**Spec:** `docs/superpowers/specs/2027-01-01-bench-agent-dev-v2-design.md`

## Global Constraints

- No model download/inference, latent-splice implementation, hidden split, confirmatory claim, `CLAIMS.md` change, or freeze-gate pass.
- Keep `bench/agent_dev_split_v1.json`, v1 reports, freeze gate, and resource audit byte-identical.
- Deterministic pure-stdlib generation; all v2 items have exact oracle/verifier; no oracle metadata in baseline parser.
- Existing tests and v1 report validation must continue to pass.
- v2 split: seed `20270101`, 8 items/family, 4 families, 32 items, `status="development_only_not_frozen"`.

## Review Focus

- Baseline parser must fail below ceiling on v2 because prompts require indirect resolution, not merely because an exception leaks uncaught into report construction.
- Oracle and verifier must agree for every v2 family and every item in the checked-in split.
- Existing v1 split hash `69e3b831744f451d09a5c1d16f9ac98db48c4ac4c58a83a42ee5ee7cd1b49f46` and v1 behavior remain unchanged.
- Generated v2 prompts must not duplicate existing split prompts or expose `spec` data directly as an answer.
- Report must validate with the existing `neuralese-big-bet-result-v1` validator and keep `development_only=true`, `confirmatory_claim=false`.

---

### Task 1: Add v2 task generator/oracle/verifier and checked-in split

**Files:**
- Create: `bench/agent_harness_v2.py`
- Modify: `bench/agent_harness.py` (`verify_answer` dispatch for `task_version="v2"`)
- Create: `bench/agent_dev_split_v2.json`
- Create: `bench/test_agent_harness_v2.py`

**Interfaces:**
- Produces `generate_dev_split(seed: int = 20270101, items_per_family: int = 8) -> dict`
- Produces `oracle_answer(task: Mapping[str, Any]) -> dict`
- Produces `verify_answer(task: Mapping[str, Any], answer: Any) -> dict`
- Produces `verify_answer` delegation in `agent_harness.py` when `task.get("task_version") == "v2"`.

- [ ] **Step 1: Write failing tests** in `bench/test_agent_harness_v2.py` for deterministic generation (4 families × n items), unique IDs/prompts, oracle passes every item, mutation fails, `evaluate_split` validates a v2 report, and checked-in `agent_dev_split_v2.json` matches `generate_dev_split(20270101, 8)`.
- [ ] **Step 2: Run tests and verify failure** (`python3 -m unittest bench.test_agent_harness_v2 -v`) with missing module.
- [ ] **Step 3: Implement `bench/agent_harness_v2.py`** with four compositional families:
  - `shared_memory_retrieval`: resolve role/slot via `ALIAS` lines, choose current record with max `revision`; stale/older revisions are distractors.
  - `tool_role_handoff`: resolve action alias via `CAPABILITY` table, ignore `REVOKED` permissions, return permitted tool + receiver.
  - `plan_repair`: parse requirements by action alias names, return valid topological order of step IDs.
  - `conflicting_reconciliation`: parse `timestamp=YYYY-MM-DDTHH:MM:SS±HH:MM`, ignore `status=superseded`, pick latest timestamp with documented priority tie-break.
- [ ] **Step 4: Add v1 `verify_answer` delegation** for `task_version="v2"` (lazy import to avoid circular imports).
- [ ] **Step 5: Emit checked-in split** with `python3 -m bench.agent_harness_v2 --emit-dev-split bench/agent_dev_split_v2.json --seed 20270101 --items-per-family 8`, using the CLI defined in the module.
- [ ] **Step 6: Run full relevant tests** (`python3 -m unittest bench.test_agent_harness_v2 bench.test_agent_harness bench.test_bench_agent_split -q`) and commit code/split/tests.

### Task 2: Add v2 rule-text baseline ceiling report

**Files:**
- Create: `bench/agent_rule_text_baseline_v2.py`
- Create: `bench/results/bench_agent_rule_text_baseline_v2.json`
- Create: `bench/test_bench_agent_rule_baseline_v2.py`

**Interfaces:**
- Consumes `agent_harness_v2` split, v1 `RuleTextBackend` (prompt-only, no spec access), and existing `evaluate_split`/`validate_result`.
- Produces a `neuralese-big-bet-result-v1` report with `deviations=["rule_text_parser_baseline_v1_on_v2"]`, `development_only=true`, `confirmatory_claim=false`, and `metrics.aggregate.text_relay.success_rate < 1.0`.

- [ ] **Step 1: Write failing tests** in `bench/test_bench_agent_rule_baseline_v2.py` for report validation, determinism, deviation string, and `success_rate < 1.0` on `bench/agent_dev_split_v2.json`.
- [ ] **Step 2: Run tests and verify failure.**
- [ ] **Step 3: Implement `bench/agent_rule_text_baseline_v2.py`** running the existing v1 `RuleTextBackend` over the v2 split via `evaluate_split`, with `model_manifest=[{"id":"rule-text-parser-v1-on-v2","revision":"calibration-only"}]` and explicit non-model limits.
- [ ] **Step 4: Generate report** using a concrete committed source commit string accepted by the validator (`--source-commit` CLI), validate via `validate_result`, and commit module/report/tests.
- [ ] **Step 5: Run relevant tests** (`python3 -m unittest bench.test_bench_agent_rule_baseline_v2 bench.test_bench_agent_rule_baseline bench.test_bench_agent_split -q`) and verify v1 report remains 32/32.

### Task 3: Update docs and verify freeze gate untouched

**Files:**
- Modify: `bench/BENCH_AGENT.md`
- Modify: `docs/research/BENCH_AGENT_PILOT.md`

- [ ] **Step 1: Document v2 split hash, seed, task hardening, and baseline result** (below ceiling, non-model, development-only).
- [ ] **Step 2: Verify existing freeze gate is unchanged** (`freeze_ready=false`, same blockers) and run `python3 bench/check_bench_agent_freeze.py --audit bench/bench_agent_resource_audit.json --out bench/bench_agent_freeze_gate.json` in a temp copy or compare output.
- [ ] **Step 3: Run full Bench-Agent test set** and commit docs.

### Task 4: Final verification and PR

- [ ] **Step 1: Run** `python3 -m unittest bench.test_agent_harness_v2 bench.test_bench_agent_rule_baseline_v2 bench.test_agent_harness bench.test_bench_agent_split bench.test_bench_agent_rule_baseline bench.test_bench_agent_harness_pilot bench.test_bench_agent_freeze -v`.
- [ ] **Step 2: Validate** both v2 report and v1 report with `bench/big_bets/validate_result.py`.
- [ ] **Step 3: Confirm** `git diff --exit-code origin/main -- bench/agent_dev_split_v1.json bench/results/bench_agent_harness_calibration_v1.json bench/results/bench_agent_rule_text_baseline_v1.json bench/bench_agent_freeze_gate.json bench/bench_agent_resource_audit.json`.
- [ ] **Step 4: Commit remaining changes and open PR** from `feat/bench-agent-dev-v2` to `main` with development-only scope noted.
