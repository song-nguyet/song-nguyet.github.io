# DRAFT-BENCH-AGENT latent-bus transport contract design

## Intent and why

`DRAFT-BENCH-AGENT` declares `latent_k1` and `latent_bus_k3` modes with matched budgets,
but no sender/receiver split, slot layout, byte accounting, or control protocol exists.
Running a model on latent modes before that contract exists would produce numbers nobody can
audit. This change defines the contract and a deterministic synthetic transport so the harness
can validate latent-mode plumbing now, before any real model splice is implemented.

## Goals

- Define a frozen, hashable task-level multi-sender contract: `sender_fragments` (1–3) plus a
  receiver query, and a canonical hash covering fragment/template layout.
- Define slots: `latent_k1` sends 1 slot, `latent_bus_k3` sends 3 distinct slots, with
  `4` focus values per slot and measured byte cost `slots × 4 × 4` (float32); K=1 = 16 B, K=3 = 48 B, both within the existing 64 B latent-mode budget.
- Define controls at matched budgets: `repeated_k1` (same K1 payload split across 3 slots),
  `random_slots` (deterministic seeded random slot vectors), `slot_shuffle`, `no_sender`.
- Express every mode as `sender_encoder(fragment) -> slot vectors` plus
  `receiver_solver(query, slots) -> answer`, so a real model backend can be added later without
  changing the mode/budget contract.
- Show the contract can be proved: oracle-backed synthetic senders/receivers reproduce verifier
  results, while a deliberately lossy sender shows a negative result. Both are labelled synthetic.
- Emit a development-only `neuralese-big-bet-result-v1` report for the synthetic contract.

## Non-goals and anti-goals

- No model inference, no C15 checkpoint loading, no slot splice at a transformer layer, no claim
  of latent-bus advantage, no hidden split, no `CLAIMS.md`/resource-audit/freeze-gate change.
- No changes to existing splits, existing reports, or `agent_harness.py` mode/budget semantics.
- Do not present the synthetic transport as a protocol measurement for real models.

## Approaches considered

1. **Contract + synthetic transport first (chosen).** Frozen protocol, deterministic synthetic
   senders/receivers, controls, byte accounting, tests and dev report. Cheapest honest step;
   makes launch conditions explicit for any real backend.
2. Wire the C15 K=3 trained checkpoint now. Requires re-defining v2 tasks as fragment/query
   inputs, GPT-2/Qwen sender encoding, and SmolLM2 splice; large and unverified for these tasks.
3. Untrained mean-hidden proxy on a new multi-sender split. Fast, but U4 v2–v4 already show
   near-chance results and it is not a trained latent bus.

## Design

### `bench/agent_transport.py`

- `SLOT_COUNT = {"latent_k1": 1, "latent_bus_k3": 3}`, `FOCUS_VALUES = 4`,
  `SLOT_BYTES = FOCUS_VALUES × 4 = 16`; K=3 payload = 48 B ≤ 64 B.
- `slot_bytes(mode) -> int` (0 for text/no_sender/oracle modes).
- `latent_usage(mode, payload_budget_bytes) -> dict` with `payload_bytes`, `receiver_calls`,
  `sender_calls`, `slots`; raises `ValueError` when `slot_bytes(mode) > budget` (payload bytes
  budget still governs text modes; latent modes are governed by slots × slot size ≤ budget).
- `fragment_slots(fragment_index: int, fragment_id: str, count: int, dim: int = FOCUS_VALUES,
  seed: int = 0) -> list[float]`: deterministic pseudo-vectors, one per slot.
- `repeated_k1_slots(slots, count)`: same 16 B K1 vector repeated `count` times (3 reports 48 B at equal bytes).
- `random_slots(count, dim, seed)`: seeded deterministic random vectors.
- `shuffle_slots(slots, seed)`: permutation.
- `slot_digest(slots) -> str`: canonical JSON hash for report/provenance.

### `bench/agent_transport_pilot.py`

- Synthetic sender encodes each fragment to slots; synthetic receiver either decodes exactly
  (oracle-like synthetic reference) or applies a documented lossy operator (mean of slots) that
  is deterministic and lossy. Both are labelled `synthetic_transport_only`.
- Runs modes `text_relay_equivalent_synthetic`, `latent_k1`, `latent_bus_k3`, `repeated_k1`,
  `random_slots`, `slot_shuffle`, `no_sender` on a small deterministic fragment/query split
  defined in the module (not the v1/v2 model splits).
- Report deviations: `synthetic_transport_only`, `no_real_model_splice`,
  `contract_scaffold_not_protocol_measurement`; limits state non-claims explicitly.

### Tests (`bench/test_agent_transport.py`)

- Determinism of slots, digests, and controls; repeated_k1 equals K1 payload repeated;
  random/shuffle/seed reproducibility; budget validation; no oracle metadata in sender input.
- Pilot report validates with `validate_result`, keeps `development_only=true`,
  `confirmatory_claim=false`, and shows the lossy synthetic condition below the exact one.

## Constraints

- Pure stdlib, no numpy required for the contract; deterministic from seeds; fast (<1 s tests).
- Existing 43 Bench-Agent tests and all splits/reports remain unchanged.
- Report is development-only with explicit non-model/non-protocol limits; freeze gate untouched.

## What's left to the builder

Implement the contract module, the synthetic pilot/report, and tests; update `BENCH_AGENT.md`
with the contract and the synthetic-only status; validate the report; open a development-only PR.
