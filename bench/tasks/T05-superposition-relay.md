# T05 — Multi-concept superposition relay (epistemic uncertainty, matched 1-pass budget)

| Field | Value |
| :--- | :--- |
| **Task ID** | `T05` |
| **Family** | multi-hypothesis / superposition relay |
| **Claim** | C19 |
| **Split** | [`superposition-16-heldout-v1`](../splits/superposition_16_v1.json) |
| **Input** | a premise plus an uncertain 2-concept mixture `(c1, c2, alpha)` in Qwen2.5-0.5B (`q_mix = alpha * q(c1) + (1 - alpha) * q(c2)`) |
| **Output** | induced target next-token distribution `p* = alpha * p_B(. | c1) + (1 - alpha) * p_B(. | c2)` in 30-layer SmolLM2-135M |
| **Models** | source Qwen2.5-0.5B (896-D) → target SmolLM2-135M (576-D, all 30 layers) |
| **Primary metric** | Dual-Target Top-5 Simultaneous Recall (`%` where **both** `y1` and `y2` appear in Top-5 from **one** 30-layer pass), Primary Top-1 (`%`), and `KL(p* || p_hat)` in bits |
| **Budget** | **1 receiver forward pass** (matched compute); also report a 2-pass text ensemble (`2×` receiver compute) as the B0/ceiling check |
| **Baselines** | `B1` raw mixture, `B2` SVD Orthogonal Procrustes mixture, `B3` 1-word greedy Text-CoT (1 pass), plus `B3-Top2-1Pass` (`"<w1> or <w2>"` text prompt in 1 pass) and `B0` 2-pass text ensemble (`2×` FLOPs) |

## Why T05 exists

In `T01` (`C16`), the sender holds a **single discrete word**, so greedy text decoding (`B3`) loses zero information and beats the continuous relay (`58.33%` vs `33.33%` Top-1). `T05` tests the specific regime where continuous vectors are theoretically motivated: **passing an uncollapsed probability mixture over competing hypotheses through one single receiver forward pass**, without paying `K×` receiver forward passes or forcing argmax collapse onto a single word.

## What counts as success

At **matched 1-pass receiver compute**, a continuous superposition relay succeeds only if it beats **both** `B1` raw transfer and `B3` 1-word greedy text discretization on **Dual-Target Top-5 Simultaneous Recall** and **KL divergence `KL(p* || p_hat)`** across 5 seeds (`95% CI`), AND is honestly compared against `B3-Top2-1Pass` (`"<w1> or <w2>"` in text) and the `2×`-compute 2-pass text ensemble ceiling.

## Non-goals

- Not a claim that text cannot represent uncertainty (a `2×`-compute JSON distribution + 2 receiver passes can always match `p*` at `2×` cost, and is reported explicitly).
- Not free-form multi-sentence reasoning or frontier-model scaling.
