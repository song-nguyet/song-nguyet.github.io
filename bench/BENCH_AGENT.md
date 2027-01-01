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

## First real-model baseline: Qwen2.5-0.5B GGUF on v2 (2027-01-01)

`bench/bench_agent_model_backend.py` implements a loopback `llama-server` chat backend supporting
only `text_relay` and `no_sender` (no latent-bus or oracle modes). `bench/bench_agent_model_pilot.py`
ran the cached `Qwen/Qwen2.5-0.5B` Instruct Q4_K_M GGUF (file
`qwen2.5-0.5b-instruct-q4_k_m.gguf`, runtime `llama-server`, greedy, seed `0`, max_tokens 160) on
`bench/agent_dev_split_v2.json` and wrote
`bench/results/bench_agent_model_text_baseline_v1.json`.

Measured aggregates (n=32 each): `text_relay` **7/32** (success 0.21875, 1 budget failure),
`no_sender` **7/32** (success 0.21875, 0 budget failures); all 7 successes are in `plan_repair`
(7/8), while `shared_memory_retrieval`, `tool_role_handoff`, and `conflicting_reconciliation`
are 0/8 in both modes. Deviations:
`quantized_gguf_qwen25_05b_text_relay_no_sender_only`, `single_family_cached_gguf_model`. This is
development-only, not latent-bus or SmolLM2 evidence, not a hidden split, and no confirmatory
claim; the resource audit/freeze gate were not changed and remain blocked.

```bash
python3 -m unittest bench.test_bench_agent_model_backend -v
python3 bench/big_bets/validate_result.py bench/results/bench_agent_model_text_baseline_v1.json
```

## Latent transport contract scaffold (2027-01-01)

`bench/agent_transport.py` defines the frozen slot wire contract: `latent_k1` = 1 slot,
`latent_bus_k3` = 3 slots, each slot 4 float32 values = 16 bytes (K=1 = 16 B, K=3 = 48 B,
both within the 64 B latent budget). It provides deterministic sender fragment slots,
`repeated_k1`, `random_slots`, `slot_shuffle`, `no_sender` accounting, and canonical slot
digests. Sender input is fragment text/index/id/seed only; receiver input is query + slot
bytes only.

`bench/agent_transport_pilot.py` runs a deterministic synthetic fragment-sum pilot
(`bench-agent-synthetic-fragment-sum-v1`, 6 items) and writes
`bench/results/bench_agent_transport_contract_v1.json`: synthetic exact K=3 and synthetic
text baseline 6/6, lossy mean receiver 0/6, K=1 0/6, repeated-K1 0/6, random slots 0/6,
slot-shuffle 6/6, no-sender 0/6. This is **synthetic transport only**: not a model run,
not a C15 splice, not a protocol measurement, no hidden split, and no confirmatory claim.
Freeze blockers/resource audit and historical splits/reports are unchanged.

```bash
python3 -m unittest bench.test_agent_transport -v
python3 bench/big_bets/validate_result.py bench/results/bench_agent_transport_contract_v1.json
```

## SmolLM2 slot encoder–decoder pilot on fragment-sum contract (2027-01-01)

`bench/agent_slot_encoder_pilot.py` trained a small linear slot encoder + tanh receiver
MLP on frozen cached **SmolLM2-135M** mean-pooled fragment hidden states (576-D, pure NumPy)
for a deterministic 3-fragment sum contract (values 1..5, train seed `20261230` 60 items,
held-out seed `20270101` 40 items; train on train seed only). Slot outputs are encoded/decoded
through `agent_transport` as 4×float32 = 16 B/slot; K=3 uses 48 B, K=1 16 B.

Held-out exact accuracy (n=40): `latent_bus_k3` **16/40 = 0.40** [0.263, 0.554], MAE 0.70,
corr 0.943; `slot_shuffle` 13/40 = 0.325; `no_sender` 5/40 = 0.125; `latent_k1` 3/40 = 0.075;
`repeated_k1` 2/40 = 0.05; `random_slots` 0/40 = 0.0. Report
`bench/results/bench_agent_slot_encoder_pilot_v1.json` validates. Deviations:
`synthetic_fragment_sum_contract_only`, `one_cached_sender_model_smollm2`,
`no_llm_text_receiver_baseline`, `small_trained_receiver_mlp`.

This is development-only synthetic fragment-sum contract evidence: **not** Bench-Agent v2
JSON-task performance, **not** a latent-bus superiority claim, no LLM text receiver baseline,
no hidden split, no confirmatory claim; splits/reports/audit/freeze gate/CLAIMS unchanged.

## Qwen2.5-0.5B slot encoder–decoder pilot (2027-01-01)

The same `bench/agent_slot_encoder_pilot.py` pipeline was run with `--sender-model qwen`
using frozen cached **Qwen2.5-0.5B** final-layer mean-pooled fragment hidden states (896-D,
pure NumPy, revision `060db649…`), same train seed `20261230` (60 items), held-out seed
`20270101` (40 items), epochs 600/lr 0.01/seed 7, 16 B float32 slots/K=3=48 B.

Held-out exact accuracy (n=40): `latent_bus_k3` **13/40 = 0.325** [0.201, 0.480], MAE 0.80,
corr 0.919; `slot_shuffle` 12/40 = 0.300; `no_sender` 5/40 = 0.125; `latent_k1` 4/40 = 0.100;
`repeated_k1` 4/40 = 0.100; `random_slots` 0/40 = 0.0. Report
`bench/results/bench_agent_slot_encoder_qwen_pilot_v1.json` validates (deviation
`one_cached_sender_model_qwen25_05b`). The K=3 vs slot-shuffle gap is small on this single
synthetic run; keep the weak/negative result without superiority claim. Development-only
synthetic fragment-sum contract evidence; not Bench-Agent v2 JSON tasks, not latent-bus
superiority, no LLM text receiver baseline, no hidden split/confirmatory claim; Smol report
and all protected artifacts unchanged.
