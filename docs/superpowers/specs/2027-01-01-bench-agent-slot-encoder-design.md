# Bench-Agent real model slot encoder–decoder pilot design

## Intent and why

The Bench-Agent transport contract now defines 16 B float32 slots, K=1/K=3
budgets, controls, and a synthetic-only fragment-sum pilot. The next honest step is
a real cached-model sender feature encoder and trained receiver on the same contract:
frozen SmolLM2-135M final-layer mean-pooled fragment hidden states → learned 4-D
float32 slots (16 B) → small learned receiver MLP. This tests whether real model
features can drive the contract, without claiming Bench-Agent v2 task performance,
latent-bus superiority, or any confirmatory result.

## Goals

- Generate deterministic fragment-sum train/held-out splits under the contract:
  fragment text `fragment {index} contributes value={v}`, values `1..5`, 3
  fragments/item, answer sum `3..15`. Train seed `20261230` (60 items), held-out
  seed `20270101` (40 items).
- Use frozen cached `HuggingFaceTB/SmolLM2-135M` (`93efa2f0…`, pure NumPy) to extract
  mean-pooled final-layer hidden states for unique fragment texts; L2-normalize.
- Train a separate linear slot encoder (`576+3 -> 4` per slot with slot one-hot) and
  tanh MLP receiver (`3×4 -> hidden 32 -> 13 sum classes`) by full-batch Adam.
- Evaluate modes on the held-out split: `latent_bus_k3`, `latent_k1` (first slot
  only), `repeated_k1` (contract repeated first slot), `slot_shuffle` (contract
  shuffled slots), `random_slots` (contract seeded random slots), and `no_sender`.
  Encode/decode slots through `agent_transport.encode_slots/decode_slot`.
- Emit a validator-clean development-only `neuralese-big-bet-result-v1` report with
  exact accuracy, MAE/correlation diagnostics, payload accounting, model manifest,
  deviations and explicit limits.

## Non-goals and anti-goals

- No Bench-Agent v2 JSON-task evaluation, no C15 checkpoint, no transformer splice, no
  LLM text receiver, no hidden split, no download, no `CLAIMS.md`/resource-audit/
  freeze-gate change, no multi-agent synergy or confirmatory claim.
- Do not modify existing splits, reports, protocol contract, or model backend code.
- Do not tune on the held-out seed items; train only on the train seed split.

## Approaches considered

1. **SmolLM2 features on fragment-sum contract (chosen).** Small, reusable from U4 v5
   training patterns, exercises exact 16 B float32 slots and protocol controls;
   stays honest that tasks are synthetic contract tasks, not Bench-Agent v2 JSON.
2. Train directly on Bench-Agent v2 JSON tasks with generator train/eval seeds.
   Much harder structured outputs (role/slot/item, tool/role, topological steps,
   timezone mappings) from tiny slots; high risk of low-signal result.
3. Reuse U4 v5 code unchanged. Already exists on main and is not tied to the new
   Bench-Agent transport contract; does not advance this contract.

## Design

### `bench/agent_slot_encoder_pilot.py`

- `generate_fragment_sum_split(seed, items_per_family=60)` deterministic 3-fragment
  items with `id`, `fragments=[{id,text,value}]`, `answer`, `query`; values 1..5;
  canonical split hash.
- `SmolHiddenEmbedder` wraps existing pure-NumPy cached SmolLM2-135M backend
  (`SmolContextualHiddenEmbedder`), exposes `encode_texts`, `hidden_size=576`,
  model id/revision. Tests inject a fake embedder (`encode_texts` returning
  deterministic features, optional `hidden_size`) and never load a model.
- `train_slot_bus(train_items, features, *, epochs=600, lr=0.01, seed=7)` returns
  params and training diagnostics; `predict_item(params, item, features, mode)` uses
  contract slot bytes (`encode_slots` + per-slot `decode_slot`) before receiver.
- `run_pilot(source_commit, embedder=None, train_seed=20261230, test_seed=20270101,
  train_items=60, test_items=40, epochs=600, seed=7)` builds report with rows per
  mode/seed and aggregate exact accuracy/MAE/correlation; `build_report`/CLI writes
  `bench/results/bench_agent_slot_encoder_pilot_v1.json` via `--source-commit`.
- Deviations: `synthetic_fragment_sum_contract_only`,
  `one_cached_sender_model_smollm2`, `no_llm_text_receiver_baseline`,
  `small_trained_receiver_mlp`. Limits explicitly deny Bench-Agent v2 task,
  protocol-superiority, hidden-split and confirmatory claims.

### Tests (`bench/test_agent_slot_encoder_pilot.py`)

- Deterministic split, values/answers, train/test disjoint seeds; fake embedder
  run gives valid report, exact K=3 above single/no-sender controls, contract bytes
  usage (16/48), deviations/limits, deterministic by seed, no model/network.
- Real CLI/report artifact generated after unit tests pass; validate with
  `bench/big_bets/validate_result.py`; verify no changes to protected artifacts.

## Constraints

- Pure stdlib orchestration + existing NumPy cached-model backend only for the real
  artifact; unit tests use fake embedder and stay fast.
- Keep report development-only (`development_only=true`, `confirmatory_claim=false`).
- No changes to `bench/agent_transport.py`, `bench/bench_agent_model_backend.py`,
  v1/v2 splits/reports, resource audit, freeze gate, or `CLAIMS.md`.

## What's left to the builder

Implement module/tests, run unit tests with fake embedder, run the real cached
SmolLM2-135M slot encoder–decoder pilot on CPU, validate report, document measured
result/non-claims in `bench/BENCH_AGENT.md`, then open a development-only PR.
