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

## Reproduce

```bash
python3 -m unittest bench.test_agent_harness bench.test_bench_agent_split bench.test_bench_agent_freeze -v
python3 bench/check_bench_agent_freeze.py --audit bench/bench_agent_resource_audit.json --out bench/bench_agent_freeze_gate.json
```
