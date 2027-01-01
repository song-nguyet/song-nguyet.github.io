# Bench-Agent Qwen2.5-0.5B slot encoder–decoder pilot design

## Intent and why

The SmolLM2-135M feature pilot now exercises the 16 B float32 slot contract on
deterministic fragment-sum tasks (`latent_bus_k3` 16/40; controls lower). To test whether
the same contract works with a second cached model family, run the same split/training/
evaluation pipeline using frozen **Qwen2.5-0.5B** final-layer mean-pooled hidden states.
No new architecture or contract change; report is development-only and synthetic.

## Goals

- Add a lazy `QwenHiddenEmbedder` to `bench/agent_slot_encoder_pilot.py` using existing
  pure-NumPy `QwenPatchingBackend`, capturing final layer 24 states, grouping texts by
  token length, mean-pooling over tokens, and returning 896-D feature rows.
- Add CLI option `--sender-model {smol,qwen}` (default `smol` unchanged) and select the
  matching deviation (`one_cached_sender_model_qwen25_05b` for Qwen) and manifest.
- Run the same train seed `20261230` (60 items) and held-out seed `20270101` (40 items),
  epochs 600/lr 0.01/seed 7, modes and contract wire codec; write
  `bench/results/bench_agent_slot_encoder_qwen_pilot_v1.json` without modifying the
  existing SmolLM2 artifact/report.

## Non-goals and anti-goals

- No contract changes, no Bench-Agent v2 JSON-task claim, no latent-bus superiority,
  no LLM text receiver, no hidden split, no downloads, no audit/freeze/CLAIMS changes.
- Do not overwrite `bench/results/bench_agent_slot_encoder_pilot_v1.json` or split IDs;
  model cache/feature extraction reads only cached local files.

## Design

- `QwenHiddenEmbedder(backend=None)` wraps `mpp.QwenPatchingBackend`; backend injection
  allows model-free unit tests of pooling (fake backend with `encode` and
  `capture_states`). Attributes: `hidden_size=896`, model id `Qwen/Qwen2.5-0.5B`,
  revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, runtime
  `pure-numpy-bf16-streaming-contextual-hidden-states`.
- `encode_texts(texts)`: tokenize each text; group by token length; call
  `backend.capture_states(sequences, [backend.num_layers])`; mean-pool final layer over
  sequence axis; restore original text order; validate finite rows.
- `run_pilot`/CLI model selection: existing Smol behavior unchanged by default; Qwen
  artifact generated with `--sender-model qwen --out bench/results/bench_agent_slot_encoder_qwen_pilot_v1.json`.
- Tests: unit test mean-pool/order on fake backend; existing fake-embedder tests pass;
  real Qwen CLI run validates with `validate_result`; docs record measured results and
  explicit same non-claims/limits including one-cached-model Qwen deviation.

## Constraints

- Reuse existing NumPy/cached Qwen checkpoint; no new deps/downloads.
- Report stays development-only, single synthetic fragment-sum contract, no
  confirmatory claim. Existing Smol report and all protected artifacts byte-identical.

## What's left to the builder

Implement wrapper/model selection/tests, run real cached Qwen pilot, validate report,
update `bench/BENCH_AGENT.md`, and open a development-only PR.
