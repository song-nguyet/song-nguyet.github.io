# Neuralese Big Bets 2027 — Preregistration Draft Index

**Status:** design drafts only · 2026-12-26
**Program design:** [`docs/superpowers/specs/2026-12-26-neuralese-big-bets-design.md`](../../docs/superpowers/specs/2026-12-26-neuralese-big-bets-design.md)
**Implementation plan:** [`docs/superpowers/plans/2026-12-26-neuralese-big-bets.md`](../../docs/superpowers/plans/2026-12-26-neuralese-big-bets.md)

These files are **not frozen preregistrations and assert no claims**. Each draft must pass a separate development pilot, model/data/resource audit, split-hash freeze, and owner approval before any confirmatory run. Candidate thresholds are planning placeholders and must be replaced or explicitly justified before freezing. No `Cxx` / `CAUSAL-RELAY-xx` ID is assigned until freeze.

| Slug | Bet | Draft |
| :--- | :--- | :--- |
| `DRAFT-RELAY-ATLAS` | Scaling map + held-out pair prediction for cross-family latent relay | [DRAFT-RELAY-ATLAS.md](DRAFT-RELAY-ATLAS.md) |
| `DRAFT-UNIVERSAL-TRANSLATOR` | Training-free / neutral-corpus maps vs task-fitted pair maps | [DRAFT-UNIVERSAL-TRANSLATOR.md](DRAFT-UNIVERSAL-TRANSLATOR.md) |
| `DRAFT-BENCH-AGENT` | Latent bus on multi-step agent tasks at matched budgets | [DRAFT-BENCH-AGENT.md](DRAFT-BENCH-AGENT.md) |
| `DRAFT-LATENT-SAFETY` | Frozen attack/defense benchmark for latent channels | [DRAFT-LATENT-SAFETY.md](DRAFT-LATENT-SAFETY.md) |
| `DRAFT-MEMORY-OS` | Holographic/sheaf-repaired latent memory vs RAG/text memory | [DRAFT-MEMORY-OS.md](DRAFT-MEMORY-OS.md) |
| `DRAFT-NTP-INTEROP` | Independent NTP v0.1–v0.4 implementation + conformance/fuzz | [DRAFT-NTP-INTEROP.md](DRAFT-NTP-INTEROP.md) |
| `DRAFT-CROSS-MODAL` | Vision/video encoder → LLM planner latent relay | [DRAFT-CROSS-MODAL.md](DRAFT-CROSS-MODAL.md) |
| `DRAFT-INFO-THEORY` | Rate–distortion–privacy/geometry prediction test | [DRAFT-INFO-THEORY.md](DRAFT-INFO-THEORY.md) |
| `DRAFT-ALIEN-TELEPATHY` | Zero-shared-tokenizer first-contact latent mapping prototype (synthetic only) | [DRAFT-ALIEN-TELEPATHY.md](DRAFT-ALIEN-TELEPATHY.md) |

## Common rules (apply to every draft)

- Follow [`bench/PREREGISTRATION_TEMPLATE.md`](../PREREGISTRATION_TEMPLATE.md); freeze the preregistration in a commit **before** evaluating the confirmatory set.
- Preserve Baseline 2026 `v5.0.0`; new work is a research series, not a new Decalogy layer.
- Report task utility, bytes, model calls, latency, memory/energy, and any privacy/security metric separately; never infer one from another.
- Freeze model revisions, tokenizer, precision, split hashes, baselines, analysis code, seed count, threshold/power rationale, custodian, and reveal procedure.
- Every run keeps raw per-seed results, aggregate JSON, figure, deviations, and external-reproduction status; failures and negative results are published.
- No headline claim until a `CLAIMS.md` candidate row exists with status, limits, and artifact hashes.
