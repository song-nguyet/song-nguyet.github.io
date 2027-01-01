# Bench-Agent development harness (`DRAFT-BENCH-AGENT`)

`bench/agent_harness.py` is the deterministic Wave-2 task generator, verifier, and budget-matched
mode harness scaffold for `bench/prereg/DRAFT-BENCH-AGENT.md`. It is development-only: no model
downloads/inference, no hidden split, and no confirmatory claims are included.

## Four new deterministic families

1. `shared_memory_retrieval` — role/slot memory ledger with stale distractors; exact `role/slot/item` JSON answer.
2. `tool_role_handoff` — sender/receiver role handoff; exact tool + receiver JSON answer constrained by permissions.
3. `plan_repair` — corrupted DAG order; verifier checks every step appears once and all `requires` precede dependents.
4. `conflicting_reconciliation` — per-key reports with timestamps and tie priority; exact final mapping answer.

`generate_dev_split(seed, items_per_family)` writes a canonical-hashable split with
`AGENT_SPLIT_SCHEMA = neuralese.bench-agent.split.v1`; the seed determines all prompts/answers.
Oracle stability is checked by `verify_answer(task, oracle_answer(task))`. A development split is
screened against existing `bench/splits/*.json` prompts via `bench.big_bets.contamination`.

## Modes and budget matching

`mode_budget(mode, payload_bytes=64, receiver_calls=1)` defines fixed ceilings:

| Mode | payload bytes | sender calls | receiver calls | slots |
| :--- | ---: | ---: | ---: | ---: |
| `oracle` | 0 | 0 | 0 | 0 |
| `text_relay` | 64 | 1 | 1 | 0 |
| `latent_k1` | 64 | 1 | 1 | 1 |
| `latent_bus_k3` | 64 | 1 | 1 | 3 |
| `no_sender` | 0 | 0 | 1 | 0 |

A backend implements:

```python
def solve(prompt: str, *, mode: str, budget: dict, seed: int) -> dict:
    return {
        "answer": "...",         # JSON string or dict
        "payload_bytes": 0,      # must be <= budget["payload_bytes"]
        "receiver_calls": 1,     # must be <= budget["receiver_calls"]
        "sender_calls": 0,       # must be <= budget["sender_calls"]
        "slots": 0,              # must be <= budget["slots"]
    }
```

The backend receives only the prompt and budget, never `task["spec"]`; model adapters must not read
oracle metadata. Any budget overrun or invalid answer fails the episode and is counted in
`budget_failures`.

## Result envelope

`evaluate_split(...)` runs all families × modes × seeds, emits a `neuralese-big-bet-result-v1`
result with:

- `study_id = "DRAFT-BENCH-AGENT"`, `status = "pilot"`, `evidence_class = "internal_self_reported"`;
- `split.split_sha256 = canonical_json_sha256(split)`;
- per-family/mode/seed rows with Wilson 95% CI (`success_rate`, `ci95`, mean usage);
- mode aggregates (`metrics.aggregate`);
- `development_only = true`, `confirmatory_claim = false`, limits noting no real model run/hidden split.

## Commands

```bash
# Emit deterministic development split JSON
python3 bench/agent_harness.py --emit-dev-split /tmp/bench_agent_dev.json \
  --seed 20261226 --items-per-family 4

# Tests
python3 -m unittest bench.test_agent_harness -v
```

The current tests use a scripted test-only backend to preserve oracle sanity and envelope schema;
they do not claim any empirical agent performance.

## Harder development split v2 (2027-01-01)

`bench/agent_harness_v2.py` adds compositional task templates on the same four family names:
indirect alias/revision resolution for `shared_memory_retrieval`, capability/revocation rules for
`tool_role_handoff`, action-name dependency resolution for `plan_repair`, and timezone-aware
timestamps with superseded reports for `conflicting_reconciliation`. The checked-in
`bench/agent_dev_split_v2.json` has seed `20270101`, 8 items/family = 32 items, status
`development_only_not_frozen`, canonical SHA-256
`5cddf8cbc5d2d1e44c21fb2928dfc4fe76f5d09d55551069122f74ae03c5f7a5`. The v1 split and all v1 reports
remain unchanged.

The v1 surface rule-text parser run on v2 scores **0/32** (`text_relay`,
`bench/results/bench_agent_rule_text_baseline_v2.json`, deviation
`rule_text_parser_baseline_v1_on_v2`): below ceiling and non-model evidence only. This is
development-only, with no model or confirmatory claim; freeze blockers remain unchanged.

```bash
python3 -m bench.agent_harness_v2 --emit-dev-split bench/agent_dev_split_v2.json --seed 20270101 --items-per-family 8
python3 -m unittest bench.test_agent_harness_v2 bench.test_bench_agent_rule_baseline_v2 -v
python3 bench/big_bets/validate_result.py bench/results/bench_agent_rule_text_baseline_v2.json
```
