# T02 — Multi-hop bridge (word retrieval)

| Field | Value |
| :--- | :--- |
| **Task ID** | `T02` |
| **Family** | multi-hop bridge |
| **Claim** | C04 (and C06/C09 for cross-family alignment) |
| **Split** | 4,015 shared BPE words: 3,615 train / 400 held-out. The 400-word split hash is **not yet frozen** in this directory. |
| **Input** | a word represented in the source model's embedding space |
| **Output** | the same word's representation in the target space, retrieved by nearest neighbour |
| **Models** | Qwen2.5-0.5B (896-D) ↔ GPT-2 (768-D) ↔ SmolLM2-135M (576-D) |
| **Primary metric** | 1-hop and 2-hop Top-1 / Top-10; mean cosine |
| **Budget** | one matrix multiply per hop; report latency and bytes per word |
| **Baselines** | B2 linear Procrustes, B1 raw transfer, B3 text CoT (not meaningful for single words; mark `not_applicable`), B0 direct if defined |

## What counts as success

The learned bridge must beat **B2 linear Procrustes** at the same hop count and the same 400 words. The full-bank result (3,615+400 words) is the harder number and must be reported alongside the held-out number when available.

Reference (v5.0): 1-hop learned **100% / 100% Top-10**, linear **48.0% / 69.5%**; 2-hop learned **99.75% / 100%**, linear **2.25% / 7.5%**. Cosine **0.7803** (1-hop) and **0.6762** (2-hop).

## Non-goals

- Not sentence translation, paraphrase or reasoning.
- Not evidence that the bridge generalizes beyond the shared vocabulary.
- The 100% held-out result must always be shown next to the 98.25% full-bank result.

## Submission notes

The 400-word split must be frozen with a canonical hash before any further tuning. Until it is in [`splits/`](../splits/), a T02 submission is a draft and cannot become an external row.
