# T01 — Concept relay (one token)

| Field | Value |
| :--- | :--- |
| **Task ID** | `T01` |
| **Family** | concept relay |
| **Claim** | C01 |
| **Split** | [`relay-12-heldout-v1`](../splits/relay_12_v1.json) · SHA-256 `36de4245ff4d8484c3f2004ede7871d79fe5fe7c6ff93dc6874e649bd879751e` |
| **Input** | a premise and a subject word, e.g. *“Hot is to cold, and day is to night, so … north”* |
| **Output** | one target token, e.g. *“ south”* |
| **Models** | source Qwen2.5-0.5B (896-D) → target SmolLM2-135M (576-D, 30 layers) |
| **Primary metric** | Top-1 and Top-5 accuracy; mean target probability |
| **Budget** | one CPU forward pass per task; report latency and bytes per thought |
| **Baselines** | B1 raw transfer, B2 linear Procrustes, B3 text CoT, B0 direct readout if defined |

## What counts as success

A learned relay is useful only if it beats **B1 raw transfer** by a margin larger than the seed noise, and if its cost is reported. It does **not** need to beat B3 text CoT — but if text wins, the result must say so.

Reference (v5.0, single run): learned relay **33.33% / 75.0%**, raw Qwen **8.33% / 8.33%**, text oracle **58.33% / 100%**. The oracle is not a B3 baseline.

## Non-goals

- Not sentence translation, free-form reasoning or multi-token generation.
- Not a claim about frontier models.
- Not a leaderboard row until the split is re-run by an independent reporter.

## Submission notes

Use the 12 frozen tasks exactly. Do not substitute synonyms. If a tokenizer maps a target to multiple tokens, record the first token and say so. Report all four baselines or mark `not_run` with a reason.
