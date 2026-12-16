# T03 — Latent reasoning (short deductive prompts)

| Field | Value |
| :--- | :--- |
| **Task ID** | `T03` |
| **Family** | latent reasoning |
| **Claim** | C03, C05, C15 |
| **Split** | [`adapter-12-heldout-v1`](../splits/adapter_12_v1.json) · SHA-256 `13a120124816d1db1ad4364a930488b63359f0a3bff9067d8a540be7d4321bd6` for the 12-task card; the 16-task C05/C15 set is **not yet frozen** here |
| **Input** | a short deductive or relational prompt, e.g. *“If Alice is taller than Bob and Bob is taller than Carol, the tallest person is …”* |
| **Output** | one target token |
| **Models** | SmolLM2-135M with a 30-layer latent adapter (C03); COCONUT-style single latent; K=3 bus (C15) |
| **Primary metric** | mean target probability; Top-1 and Top-5 |
| **Budget** | count the latent steps and the decode step separately; report latency per step and total |
| **Baselines** | B0 direct 0-hop readout, B1 raw single latent (COCONUT), B3 text CoT |

## What counts as success

The learned method must beat **B0 direct 0-hop** on at least one pre-declared primary metric, without losing on the others by more than the stated tolerance. In v5.0, C03 **ties** B0 on Top-1 and loses on Top-5 and mean probability. A submission that repeats that pattern is a valid negative result and must be reported as a tie, not a win.

Reference (v5.0): adapter **75.0% Top-1 / 91.67% Top-5 / 44.51% mean prob**; B0 **75.0% / 100% / 52.35%**; raw COCONUT **50.0% / 66.67%**. C05 K=4 **60.6%** mean prob vs direct **57.48%** and COCONUT **42.25%**. C15 bus **31.25% / 68.75% / 27.6%**.

## Non-goals

- No general chain-of-thought claim.
- No “reasoning” claim from a one-token answer.
- No comparison across different numbers of latent steps without a matched-compute column.

## Submission notes

Report the number of latent steps, the decode cost and the seed. A single-seed result is marked `single_seed` and cannot win the category. The 16-task set needs its own frozen hash before it can be used for a v2 row.
