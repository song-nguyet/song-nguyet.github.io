# DRAFT-BENCH-AGENT Model Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add and run a real cached Qwen2.5-0.5B GGUF `llama-server` baseline for `text_relay` and `no_sender` on the harder Bench-Agent v2 dev split.

**Architecture:** Add a stdlib HTTP/process backend module and a pilot CLI module. Unit tests use a local stub HTTP server; the real cached GGUF run produces a validator-clean development-only result envelope with explicit one-family/quantized/no-latent deviations. Existing split, audit, freeze gate, and v1/v2 report artifacts stay unchanged.

**Tech Stack:** Python 3 standard library, `llama-server` (only for the real CLI run), existing `agent_harness.evaluate_split`, `bench/big_bets/validate_result.py`, `unittest`.

**Spec:** `docs/superpowers/specs/2027-01-01-bench-agent-model-backend-design.md`

## Global Constraints

- No downloads, no PyTorch/transformers, no hidden split, no latent-bus implementation, no claims/`CLAIMS.md` change, no resource-audit/freeze-gate edit.
- Do not touch `agent_dev_split_v1.json`, `agent_dev_split_v2.json`, v1/v2 rule-text reports, `bench_agent_resource_audit.json`, or `bench_agent_freeze_gate.json`.
- Real run uses loopback `127.0.0.1` only and must stop `llama-server` in `finally`; no PID/log files in the repo.
- Model request is greedy (`temperature=0`), one seed `0`, explicit model filename/quantization/runtime manifest; format failures are preserved as failures.
- Unit tests must run with no real model.

## Review Focus

- Backend must not read oracle `spec` or transform model output to the oracle answer; only strip code fences/extract JSON as a format parser.
- Budget accounting must distinguish `text_relay` (payload/sender calls) from `no_sender` (zero payload/sender calls).
- Server lifecycle must survive exceptions and never leave a `llama-server` process.
- Real pilot report must validate and preserve `development_only=true`, `confirmatory_claim=false`, and explicit deviations/limits.
- Existing 33 Bench-Agent tests and historical splits/reports must remain unchanged.

---

### Task 1: Implement model backend client/server/backend with stub-client tests

**Files:**
- Create: `bench/bench_agent_model_backend.py`
- Create: `bench/test_bench_agent_model_backend.py`

**Interfaces:**
- Produces `LlamaChatClient(base_url: str, model: str, timeout: float = 120.0)` with `complete(prompt: str, *, max_tokens: int) -> str`.
- Produces `LlamaServerProcess(model_path: Path | str, port: int, *, ctx: int = 2048, threads: int = 4, log_path: Optional[Path] = None)` context manager.
- Produces `ModelBackend(client, *, model_manifest: Mapping[str, Any], max_tokens: int = 160)` with `solve(prompt, *, mode, budget, seed) -> dict`.

- [ ] **Step 1: Write failing tests** in `bench/test_bench_agent_model_backend.py` using a `ThreadingHTTPServer` stub returning a valid JSON chat completion and a fenced JSON completion. Assert `complete` parses content, `ModelBackend.solve` returns valid usage for `text_relay` vs `no_sender`, returns JSON answer string, and raises `ValueError` for `latent_bus_k3`/`oracle`/`latent_k1`. Include an invalid-answer response test preserving raw text.
- [ ] **Step 2: Run tests and verify failure** (`python3 -m unittest bench.test_bench_agent_model_backend -v`).
- [ ] **Step 3: Implement `bench/bench_agent_model_backend.py`**:
  - `LlamaChatClient.complete` posts to `{base_url}/v1/chat/completions` with messages `[{"role":"system","content":"Return only a valid JSON object. No markdown, no explanation."},{"role":"user","content":prompt}]`, `temperature=0`, `max_tokens`; raise clear `RuntimeError` on HTTP/URL failure.
  - JSON extraction helper removes optional markdown fences and tries `json.loads`; on failure returns raw stripped text (tests assert raw preservation).
  - `LlamaServerProcess` starts `llama-server -m <model> --host 127.0.0.1 --port <port> -c <ctx> -t <threads> -tb <threads>`; polls `/health`; terminates/waits/kills in `__exit__`; no PID file in repo.
  - `ModelBackend.solve` supports only `text_relay`/`no_sender`; usage: `receiver_calls=min(1,budget["receiver_calls"])`, `sender_calls=min(1,budget["sender_calls"])` for text and `0` for no_sender, `payload_bytes=len(answer.encode("utf-8"))` for text and `0` for no_sender, `slots=0`.
- [ ] **Step 4: Run backend tests and verify pass** (`python3 -m unittest bench.test_bench_agent_model_backend -v`).
- [ ] **Step 5: Commit** backend module/tests.

### Task 2: Add pilot report builder and CLI

**Files:**
- Create: `bench/bench_agent_model_pilot.py`
- Create/Modify: `bench/test_bench_agent_model_backend.py` (add report tests)
- Default report: `bench/results/bench_agent_model_text_baseline_v1.json`

**Interfaces:**
- Consumes `agent_harness.evaluate_split`, `agent_harness_v2` split, `ModelBackend`/`LlamaServerProcess`, `validate_result`.
- Produces `build_report(*, source_commit: str, split_path: Path = SPLIT, backend: Any = None, model_manifest: Mapping[str, Any] = DEFAULT_MODEL_MANIFEST, max_tokens: int = 160) -> dict`.

- [ ] **Step 1: Write failing tests** for `build_report` using an injected scripted backend (valid JSON + fenced JSON): assert v2 split used, modes are exactly `text_relay` and `no_sender`, one seed `0`, `validate_result` passes, `deviations` include `quantized_gguf_qwen25_05b_text_relay_no_sender_only` and `single_family_cached_gguf_model`, `development_only=true`, `confirmatory_claim=false`, report includes only two aggregate modes, and no server/network is touched.
- [ ] **Step 2: Run tests and verify failure.**
- [ ] **Step 3: Implement `bench/bench_agent_model_pilot.py`**:
  - `DEFAULT_MODEL_PATH = Path.home() / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"`, `DEFAULT_MODEL_MANIFEST = {"id":"Qwen/Qwen2.5-0.5B","revision":"local-gguf-q4_k_m","runtime":"llama-server","quantization":"Q4_K_M","file":"qwen2.5-0.5b-instruct-q4_k_m.gguf"}`.
  - `build_report` loads v2 split, calls `evaluate_split(... modes=("text_relay","no_sender"), seeds=[0], source_commit=source_commit, model_manifest=model_manifest, payload_budget_bytes=64, receiver_calls=1)`, adds deviations/limits/artifacts and validates.
  - CLI args `--split`, `--source-commit`, `--model`, `--out`, `--port` (default free port), `--threads`, `--max-tokens`, `--ctx`; starts `LlamaServerProcess` + `LlamaChatClient` + `ModelBackend`, calls `build_report`, writes JSON atomically, exits nonzero on validation/run errors, and prints one summary JSON line.
- [ ] **Step 4: Run report/backend tests and verify pass**; commit module/tests.

### Task 3: Run real cached Qwen GGUF pilot on v2 and validate artifact

**Files:**
- Create: `bench/results/bench_agent_model_text_baseline_v1.json`

- [ ] **Step 1: Confirm cached file exists** `$HOME/models/qwen2.5-0.5b-instruct-q4_k_m.gguf` and no pre-existing `llama-server` process; record its actual path in report metadata/manifest.
- [ ] **Step 2: Run** `python3 -m bench.bench_agent_model_pilot --source-commit <committed-code-sha> --split bench/agent_dev_split_v2.json --out bench/results/bench_agent_model_text_baseline_v1.json --port 8095` with timeout; preserve negative results.
- [ ] **Step 3: Validate** report with `python3 bench/big_bets/validate_result.py bench/results/bench_agent_model_text_baseline_v1.json`.
- [ ] **Step 4: Verify lifecycle** no `llama-server` process and no PID/log file in worktree; commit report.

### Task 4: Document pilot result and open PR

**Files:**
- Modify: `bench/BENCH_AGENT.md`
- Modify: `docs/research/BENCH_AGENT_PILOT.md`

- [ ] **Step 1: Record measured text_relay/no_sender success rates**, model GGUF manifest, seed, deviations/limits, and explicit non-claims (not latent-bus, not SmolLM2, not freeze-ready, audit/freeze blockers untouched).
- [ ] **Step 2: Run full relevant tests** (`python3 -m unittest bench.test_bench_agent_model_backend bench.test_agent_harness_v2 bench.test_bench_agent_rule_baseline_v2 bench.test_agent_harness bench.test_bench_agent_split bench.test_bench_agent_rule_baseline bench.test_bench_agent_harness_pilot bench.test_bench_agent_freeze -v`), validate both model report and protected artifacts unchanged (`git diff --exit-code origin/main -- ...v1/v2/audit/gate...`).
- [ ] **Step 3: Commit docs and open PR** from `feat/bench-agent-model-backend` to `main` with development-only scope noted.