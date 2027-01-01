# DRAFT-BENCH-AGENT dev split v2 design

## Intent and why

The current `bench/agent_dev_split_v1.json` is fully solved by the non-model
`RuleTextBackend` (32/32, `bench_agent_rule_text_baseline_v1.json`). That makes the
development tasks a text-parser ceiling before any real model backend or latent-bus
comparison is meaningful. This change hardens the development task templates first,
while preserving v1 and every existing report as historical evidence.

## Goals

- Add a deterministic `agent_dev_split_v2` with the same four task families,
  8 items/family (32 items), a new seed, a new canonical SHA-256 and status
  `development_only_not_frozen`.
- Make the existing surface `RuleTextBackend` score below ceiling on v2 while the
  deterministic oracle verifier still passes every v2 item.
- Add a development-only v2 rule-text baseline report showing parser coverage is
  no longer 32/32.
- Keep the existing result envelope validator, budget accounting, and harness API
  compatible with v1 tests and artifacts.

## Non-goals and anti-goals

- No model download, model inference, latent-splice implementation, hidden split,
  confirmatory claim, `CLAIMS.md` change, or freeze-gate pass in this change.
- Do not alter `agent_dev_split_v1.json`, v1 reports, the freeze gate, or resource
  audit. Do not tune v2 prompts against a model or use oracle metadata in a baseline.
- Do not make tasks impossible or ambiguous without a deterministic solver; every v2
  prompt must still contain all information needed by the oracle verifier.

## Approaches considered

1. **Harden templates first, backend later (chosen).** Add v2 generator and rule-text
   baseline first; proves the ceiling is broken before spending time on model backend.
2. Add v2 templates and a real Qwen/SmolLM2 backend in one branch. Rejected for now:
   conflates task difficulty and model behavior; harder to attribute failures and
   requires separate backend work.
3. Add a model backend to v1 only. Rejected: v1 is already at parser ceiling.

## Constraints

- Pure standard-library Python, deterministic from a seed, self-contained in `bench/`.
- Keep `AGENT_SPLIT_SCHEMA = neuralese.bench-agent.split.v1` and the existing
  `neuralese-big-bet-result-v1` envelope; add a version field for the task template
  so v1 can still be loaded and verified.
- Each family keeps an exact deterministic verifier; answers remain JSON objects.
- Runtime stays quick on CPU; no model/network calls in tests or baseline.
- Existing v1 tests and reports must continue to pass unchanged.

## Design of v2 tasks

Add `bench/agent_harness_v2.py` (or an explicit `task_version="v2"` path in the
generator; prefer a separate module to avoid changing v1 behavior) with four
compositional families that require following indirect references/rules rather than
copying the answer from one surface line:

- `shared_memory_retrieval`: target role/slot is resolved through a slot-alias note
  and records have `revision` values; choose the current record with the highest
  revision (stale/old revisions remain distractors).
- `tool_role_handoff`: action is given through a capability alias table and
  permissions include an explicit revoked/expired entry; resolve the receiver's
  currently allowed tool via two rule lookups.
- `plan_repair`: step requirements use action names/aliases rather than direct step
  IDs; emit a valid topological order for the resolved step IDs.
- `conflicting_reconciliation`: reports use ISO-like time strings with explicit
  timezone offsets and a supersedes/invalidation marker; reconcile latest valid
  timestamp with the documented priority tie-break.

Exact prompt templates will be frozen in code and covered by unit tests. v2 items
continue to use unique IDs, randomized roles/values/timestamps, and the same JSON
answer conventions. The oracle remains the source of truth for verifier tests; no
model is called.

## Artifacts and tests

- `bench/agent_harness_v2.py`: v2 generator, `oracle_answer`, `verify_answer`,
  versioned split metadata.
- `bench/agent_dev_split_v2.json`: seed `20270101`, 8 items/family, 32 items,
  `status: development_only_not_frozen`; v1 stays byte-identical.
- `bench/agent_rule_text_baseline_v2.py`: runs the existing v1 surface parser
  against v2 prompts (without reading `spec`), reports parsed/verified success,
  and records `rule_text_parser_baseline_only` plus a v2 deviation/limits. A report
  with `< 1.0` success on text_relay is the expected evidence of breaking ceiling.
- `bench/results/bench_agent_rule_text_baseline_v2.json`: validation result envelope
  (or an explicitly documented v2 baseline report if the result envelope requires
  model_manifest; use the same envelope with a calibration-only manifest).
- Tests: v2 determinism/family counts/hash, oracle passes all v2 items, v1 RuleText
  baseline fails below ceiling on v2, v1 tests still pass, result envelope validates.
- Update only `bench/BENCH_AGENT.md` and `docs/research/BENCH_AGENT_PILOT.md` with the
  v2 status and ceiling result; freeze gate remains blocked.

## What's left to the builder

- Implement the exact v2 prompt templates and oracle/verifier logic, regenerate the
  v2 split, run the v1 rule-text parser as the ceiling probe, add tests and validate
  the report, then open a PR from this worktree.
