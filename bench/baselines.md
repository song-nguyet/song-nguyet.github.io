# Baselines for NeuraleseBench v2

> A baseline is a fixed procedure, not a tuned model. If a submission changes the procedure, it is a new baseline and must be labelled as such.

## B1 — Raw transfer (no learned alignment)

**Procedure.** Take the source model's representation for the prompt/subject, truncate or project it to the target dimension with a fixed deterministic rule (zero-pad or first-*d* dimensions), and use it directly as the target model's input. No training on the task.

**Why it exists.** It is the “do nothing” control. A learned relay that cannot beat B1 is not evidence of a learned channel.

**Reference numbers (v5.0 artifacts).**

| Claim | Split | B1 result |
| :--- | :--- | :--- |
| C01 | 12 held-out one-token tasks | Top-1 **8.33%**, Top-5 **8.33%** (raw Qwen) |
| C15 | 16 unseen tasks | Blind bus **0.0%** Top-1, **6.25%** Top-5 (blind, not raw) |
| C23 | `bridge-8model-v1` (56 directed pairs, 5 seeds) | Held-out Top-1 **0.30%** / Top-5 **1.26%** / Top-10 **2.58%**, cosine 0.0012; full-bank Top-1 **0.04%** / Top-5 **0.19%** / Top-10 **0.34%** |

**Caveat.** C01's B1 is raw Qwen scored through the target readout; C15's is a blind baseline; C23's is the macro mean over 56 directed pairs of raw truncation/zero-padding to the target dimension, unit-normalized. They are different controls and must not be merged into one row.

## B2 — Linear Procrustes (closed form)

**Procedure.** Estimate an orthogonal map `W` minimizing `‖X_src W − X_tgt‖_F` on the training split only, with no gradient training (semi-orthogonal when `d_src ≠ d_tgt`, strictly SVD Orthogonal Procrustes `W = U Vᵀ`). Apply `W` to held-out items. Optionally add a scalar temperature fitted on the train split. Report both the orthogonal-only and affine variants if both are run.

**Why it exists.** It is the strongest cheap alignment baseline. If a nonlinear relay only marginally beats B2, the extra parameters are not earning their keep.

**Reference numbers (v5.0 artifacts).**

| Claim | Split | B2 result |
| :--- | :--- | :--- |
| C04 | 400 held-out words, 1-hop | Top-1 **48.0%**, Top-10 **69.5%** |
| C04 | 400 held-out words, 2-hop | Top-1 **2.25%**, Top-10 **7.5%** |
| C09 (Holo) | held-out Procrustes curve | Cosine **92.75%** at 220 anchors; **46.01%** at 64; **12.44%** at 16 |
| C23 | `bridge-8model-v1` (3,798 words, 400 held-out, 56 pairs, seeds 301..305) | Held-out Top-1 **98.91%** / Top-5 **99.86%** / Top-10 **99.92%**, cosine **0.5379**; full-bank Top-1 **82.56%** / Top-5 **98.78%** / Top-10 **99.39%**; same-family (6 pairs) 99.58% full-bank vs cross-family (50 pairs) 80.51% |

**Caveat.** The C09 numbers are an anchor-count curve, not a 400-word Top-1 result. They belong to T02 only after the same split and metric are applied. C23 is a single-token embedding-geometry matrix across 8 models / 5 families (2,048 train words per seed, no forward passes); its held-out Top-1 is measured on a 400-word bank (chance 0.25%) while full-bank Top-1 retrieves against all 3,798 targets. It is not sentence reasoning or an end-to-end relay.

## B3 — Text chain-of-thought (decode → reason → re-encode)

**Procedure.** Decode the source representation or prompt to text, let the target model (or a fixed text prompt) answer in text, then compare the decoded answer with the target token. No latent channel is used. Record tokens in/out, latency and bytes.

**Why it exists.** It is the honest “just use text” control. The roadmap's anti-goal forbids pretending text is obsolete; B3 is how the project reports where text wins.

**Reference numbers (`C16`, `relay-12-heldout-v1`).** Measured by `bench/run_phase2_scaling_and_redteam.py`:
- At `r=384` SSPJ: sender nearest-token decode over the 4,015-word Qwen bank recovers the exact word **100%** of the time, transmitting **96.9 bytes** of UTF-8 JSON and reaching **58.33% Top-1 / 100% Top-5** in **212.77 ms/thought** — **outperforming** the continuous 30-layer relay (**33.33% Top-1**, 240.94 ms/thought).
- At heavy `r=48` SSPJ truncation: sender word recovery drops to **41.67%** and B3 falls to **25.0% Top-1 / 50.0% Top-5**.

**Status:** implemented and measured on `T01` (`results/nb2-internal-t01-qwen-smollm2-5seed.json`). Also note `C17`'s correction on `B2`: strict SVD Orthogonal Procrustes ($W^\top W = I$) reaches **97.50% / 97.75% / 97.50%** on the full 4,015-word bank across 1/2/3 hops, fixing the non-orthogonal Ridge hubness collapse reported in `C04`.

**Not applicable to C23/T06.** The surface word is identical in the source and target tokenizers, so a text lookup would trivially reach 100% while measuring no embedding geometry. T06 therefore omits B3 by design.

## B0 — Direct 0-hop readout (diagnostic, not a competing method)

**Procedure.** Read the target model's next-token distribution directly from the prompt, with no latent relay. This measures how much of the task is solvable without any channel.

**Reference numbers.**

| Claim | Split | B0 result | Learned result |
| :--- | :--- | :--- | :--- |
| C03 | 12 held-out tasks | Top-1 **75.0%**, Top-5 **100%**, mean prob **52.35%** | adapter **75.0% / 91.67% / 44.51%** |
| C15 | 16 unseen tasks | Not reported as a separate 0-hop row | bus **31.25% / 68.75% / 27.6%** |
| C23 | `bridge-8model-v1` | Not defined: no 0-hop prompt in shared-word embedding retrieval | B2 held-out **98.91%** / full-bank **82.56%** Top-1 |

**Caveat.** B0 is not a baseline to beat at all costs; it is the ceiling check. C03's adapter ties B0 on Top-1 and loses on Top-5 and mean probability, and the ledger says so.

## Reporting rule

For every task card, report **B1, B2, B3 and B0 where defined**, each with the same split hash and seed policy. If a baseline is missing, write `"not_run"` and explain why. A missing baseline is not a zero.
