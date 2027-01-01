# DRAFT-BENCH-AGENT first real-model backend design

## Intent and why

The harder v2 dev split is ready and the v1 rule-text parser now scores 0/32 on it.
The next development-only step is a real, cached-model baseline for `text_relay` and
`no_sender` modes so we can see how a real small model behaves before designing the
latent-bus transport. No hidden split, no model download, and no confirmatory claim.

## Goals

- Implement a pluggable model backend using the cached Qwen2.5-0.5B Instruct Q4_K_M
  GGUF through a loopback `llama-server` subprocess.
- Run the v2 split in `text_relay` and `no_sender` modes only, one deterministic greedy
  generation per item/seed, and emit a validator-clean `neuralese-big-bet-result-v1`
  report with honest runtime/model deviations and limits.
- Keep server lifecycle clean (start on `127.0.0.1`, stop in `finally`, no leftover
  process/PID file) and make unit tests runnable against a stub HTTP server with no
  real model.

## Non-goals and anti-goals

- No latent-bus/latent_k1 implementation, slot splicing, or claims that latent modes are
  implemented; those remain pending.
- No SmolLM2 runtime in this step (explicit one-family deviation), no downloads, no
  modification of v1/v2 split artifacts, `CLAIMS.md`, resource audit, or freeze gate.
- Do not fake model outputs or record oracle answers as model answers. Do not update
  `model_backend_implemented` in the frozen resource audit in this PR; freeze blockers
  stay unchanged pending full backend scope.

## Approaches considered

1. **Qwen GGUF via loopback `llama-server`, `text_relay` + `no_sender` (chosen).**
   Fastest real-model development baseline; reuses the already cached/working GGUF
   runtime, with explicit quantized/one-family/no-latent deviations.
2. Pure-NumPy safetensors for both cached families. Closer to the resource audit, but
   Qwen streaming generation is slow/complex and would delay the first real baseline.
3. Full latent-bus backend now. Separate large project; requires real slot communication
   design and cannot be honestly simulated with this backend API.

## Design

### `bench/bench_agent_model_backend.py`

- `LlamaChatClient(base_url: str, model: str, timeout: float = 120.0)` performs one
  `POST /v1/chat/completions` with the task prompt plus a strict JSON-only instruction,
  `temperature=0`, `max_tokens` configurable (default 160), returns answer text and
  request metadata.
- `LlamaServerProcess(model_path, port, ctx=2048, threads=4)` starts `llama-server`
  only on `127.0.0.1` with a free port, waits for `/health`, and stops it in
  `__exit__`. It never writes to the hub repo or leaves a PID file.
- `ModelBackend(client, *, model_manifest)` implements `solve(prompt, *, mode, budget,
  seed)`:
  - supports only `mode in {"text_relay", "no_sender"}`; raises for unsupported modes;
  - sends the prompt through the chat client once;
  - strips markdown fences; returns a JSON answer when possible, otherwise raw text so
    the existing verifier records a real format failure;
  - reports usage: `receiver_calls=1` when budget allows, `sender_calls=1` for
    `text_relay` (0 for `no_sender`), `payload_bytes=len(answer.encode())` for
    `text_relay` (0 for `no_sender`), `slots=0`; these match the existing v1
    text-relay budget convention.
- Default model path: `$HOME/models/qwen2.5-0.5b-instruct-q4_k_m.gguf` (override via
  `--model`); model manifest includes id `Qwen/Qwen2.5-0.5B`, quantization `Q4_K_M`,
  runtime `llama-server`, and local filename.

### `bench/bench_agent_model_pilot.py`

- CLI `--split bench/agent_dev_split_v2.json`, `--modes text_relay,no_sender`,
  `--seed 0`, `--source-commit`, `--model`, `--out`, `--port 0`/auto, `--max-tokens`.
- Runs `evaluate_split(...)` on the v2 split with modes `("text_relay", "no_sender")`,
  one seed; default output `bench/results/bench_agent_model_text_baseline_v1.json`.
- Adds `deviations=["quantized_gguf_qwen25_05b_text_relay_no_sender_only",
  "single_family_cached_gguf_model"]`,
  `limits` describing one Qwen GGUF model, greedy single-run development baseline, no
  SmolLM2/latent-bus/hidden-split/confirmatory claim, and artifact list.
- Validates report with `bench.big_bets.validate_result`; a real run is performed only
  after implementation/tests pass, with server lifecycle checked afterward.

### Tests (`bench/test_bench_agent_model_backend.py`)

- Stub `ThreadingHTTPServer` returning a valid or fenced JSON completion: verify
  `ModelBackend.solve` for `text_relay`/`no_sender` usage fields, JSON extraction, and
  rejection of unsupported modes.
- Test server process helper with a fake command or injected process boundary; no real
  model or `llama-server` needed in unit tests.
- Test report envelope validation and deviations using a scripted/fake backend, keeping
  the real model run as the CLI artifact step.
- Keep existing 33 Bench-Agent tests passing.

## Constraints

- Pure standard library + existing environment (`llama-server` present for the real
  run); no PyTorch/transformers/downloads.
- Do not touch `bench/agent_dev_split_v1.json`, `bench/agent_dev_split_v2.json`,
  `bench/results/bench_agent_rule_text_baseline_v1.json`,
  `bench/results/bench_agent_rule_text_baseline_v2.json`,
  `bench/bench_agent_resource_audit.json`, or `bench/bench_agent_freeze_gate.json`.
- Greedy/deterministic request (`temperature=0`), one seed `0`, explicit model manifest;
  treat model format failures as failures, never post-process answers against oracle
  metadata.

## What's left to the builder

Implement the client/server/backend/pilot modules and tests, run the real cached Qwen
pilot on v2, validate the report, verify no `llama-server` process remains, update
Bench-Agent docs with the measured baseline, then open a development-only PR.
