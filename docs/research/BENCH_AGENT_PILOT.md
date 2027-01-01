# DRAFT-BENCH-AGENT — development harness status

**Status (2026-12-31):** development scaffold + frozen dev split ready; **not frozen**, no model pilot yet, confirmatory blocked.
**Evidence class:** development-only (`internal_self_reported`); no claim assigned.

- Dev split artifact: `bench/agent_dev_split_v1.json` (seed `20261230`, 8 items/family × 4 families = 32 items; canonical SHA-256 `69e3b831…b49f46`; status `development_only_not_frozen`).
- Harness: `bench/agent_harness.py` — deterministic generators + verifiers + budget-matched modes (`oracle`, `text_relay`, `latent_k1`, `latent_bus_k3`, `no_sender`) + `neuralese-big-bet-result-v1` envelope. Tests use a scripted test-only backend; **no real model backend has been run**.
- Resource audit: `bench/bench_agent_resource_audit.json` — only 2 cached families (SmolLM2-135M, Qwen2.5-0.5B); Qwen2.5-1.5B and SmolLM2-360M weights not cached; Pythia reserved to C50/C51; `model_backend_implemented: false`; scope deviation `two_family_no_model_backend`.
- Freeze gate: `bench/check_bench_agent_freeze.py` → `bench/bench_agent_freeze_gate.json` — `freeze_ready: false`, blockers:
  `fewer_than_three_eligible_families`, `model_backend_not_implemented`, `pilot_report_pending`,
  `owner_approval_missing`, `prereg_sha256_missing`, `hidden_split_not_frozen`, `custodian_missing`,
  `reveal_rule_missing`, `external_reviewer_contact_missing`.
- No model inference, no hidden split, no downloads; `CLAIMS.md` untouched. Next required step: implement a
  real cached-model backend (text relay / no-sender / latent bus modes), run the development pilot on the
  frozen split, then re-evaluate the gate.


## Harness calibration report (scripted only, 2027-01-01)

`bench/bench_agent_harness_pilot.py` runs the frozen dev split through all five modes with a
**scripted prompt→oracle calibration backend** and writes
`bench/results/bench_agent_harness_calibration_v1.json` (20 family/mode rows, all modes 32/32 with
zero budget failures by construction). This is **harness calibration only** — not a model run,
not empirical agent performance, and not a latent-bus result. The real-model backend and
`model_backend_implemented` freeze blocker remain open.

```bash
python3 -m unittest bench.test_bench_agent_harness_pilot -v
python3 bench/big_bets/validate_result.py bench/results/bench_agent_harness_calibration_v1.json
```


## Rule-text parser baseline (non-model ceiling, 2027-01-01)

`bench/agent_rule_text_baseline.py` solves the four synthetic families by parsing the prompt text
alone (never reads task spec/oracle metadata) in `text_relay` mode with payload ≤64 bytes.
Result: **32/32 success, 0 budget failures** (`bench/results/bench_agent_rule_text_baseline_v1.json`,
deviation `rule_text_parser_baseline_only`). This is not a model or latent-bus result, but it shows
the current dev prompts are fully explicit/parseable: a deterministic text parser already hits the
ceiling, so the dev task templates need ambiguity/compression or a harder answer interface before a
model latent-bus advantage (H1) can be tested. Freeze blockers unchanged.

```bash
python3 -m unittest bench.test_bench_agent_rule_baseline -v
python3 bench/big_bets/validate_result.py bench/results/bench_agent_rule_text_baseline_v1.json
```


## Model-backend feasibility probe (2027-01-01)

A quick probe of cached `Qwen/Qwen2.5-0.5B` greedy decoding via
`qwen25_streaming.extract_qwen25_hidden_and_greedy` on one 182-token dev prompt produced 4 tokens
in **49.6 s** (`The role is the`) on the author CPU (~12 s/step extrapolated). A full 32-item ×
5-mode pilot is therefore infeasible without batched/faster decoding or an explicitly scoped
smaller pilot. The model backend remains unimplemented (`model_backend_implemented=false`);
`bench/bench_agent_resource_audit.json` records this probe and freeze blockers stay unchanged.

## Reproduce

```bash
python3 -m unittest bench.test_agent_harness bench.test_bench_agent_split bench.test_bench_agent_freeze -v
python3 bench/check_bench_agent_freeze.py --audit bench/bench_agent_resource_audit.json --out bench/bench_agent_freeze_gate.json
```


## Harder development split v2 (2027-01-01)

`bench/agent_harness_v2.py` adds harder compositional templates while keeping v1 artifacts untouched.
`bench/agent_dev_split_v2.json` (seed `20270101`, 32 items, status `development_only_not_frozen`,
canonical SHA-256 `5cddf8cbc5d2d1e44c21fb2928dfc4fe76f5d09d55551069122f74ae03c5f7a5`) requires alias/revision
resolution, capability/revocation handling, action-name dependency resolution, and timezone/supersede
reconciliation. The existing v1 surface rule-text parser scores **0/32** on v2
(`bench/results/bench_agent_rule_text_baseline_v2.json`, deviation
`rule_text_parser_baseline_v1_on_v2`), breaking the v1 parser ceiling in a non-model probe. This is
development-only; no real model backend was run and all freeze blockers remain unchanged.


## First real-model baseline: Qwen2.5-0.5B GGUF on v2 (2027-01-01)

A loopback `llama-server` backend (`bench/bench_agent_model_backend.py`) and pilot CLI
(`bench/bench_agent_model_pilot.py`) ran cached Qwen2.5-0.5B Instruct Q4_K_M GGUF greedily on the
v2 split in `text_relay` and `no_sender` only (seed `0`, max_tokens 160). Result envelope:
`bench/results/bench_agent_model_text_baseline_v1.json` — `text_relay` **7/32** (1 budget failure),
`no_sender` **7/32**; all successes are `plan_repair` 7/8, other three families 0/8.
Deviations `quantized_gguf_qwen25_05b_text_relay_no_sender_only` and
`single_family_cached_gguf_model`; no latent-bus/SmolLM2 result, no hidden split, no confirmatory
claim, and resource audit/freeze blockers remain unchanged.
