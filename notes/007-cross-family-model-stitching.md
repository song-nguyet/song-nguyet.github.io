# Note #7 — Cross-Family Model Stitching (`C27`): late-layer funnel, 6-layer refinement at `L24`, and overfitting at `L28`

*2026-12-23 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

After `C24–C26`, one puzzle stood out: why did `Qwen2.5-0.5B L24` aligned through leak-free `W_lex` (`3,957` words) hit **`71.9%`** binary cosine accuracy on unseen minimal pairs, yet yield only **`0.6%–1.6%` Top-1** when injected into `SmolLM2-135M` **Layer 0**?

Because we were forcing an **output-space `L24` vector** back through **30 mismatched layers** instead of stitching it into SmolLM2's **late reading funnel** (`L24–L30`).

## 1. Zero-shot `3×11` cross-family phase diagram (0 task-trained params)

Sweeping every `(Qwen source layer ∈ {12, 18, 24}) × (SmolLM2 destination layer ∈ {0, 6, 12, 18, 20, 22, 24, 26, 28, 29, 30})` with train-only centering `μ_tr` and leak-free `W_lex` (`α = 0.50`) lights up strictly in the **late-layer funnel**:

- `S L12`: flat noise `48.4%–54.7%` (`0%` Top-1) everywhere.
- `S L18`: rises to `60.9%–62.5%` at `D26..D30` (`3.1%` Top-1 at `D30`).
- **`S L24`**: **`48.4%` (`D00`) → `45.3%` (`D12`) → `53.1%` (`D22`) → `60.9%` (`D24/D26`) → `62.5%` (`D28`, `6.25% / 9.38%`) → `65.6%` (`D29`, `6.25% / 7.81%`) → `71.9%` (`D30`, `3.13% / 6.25%`)**.

On the `L24→L28` blend sweep, `α = 0.50–0.75` peaks at **`6.25% Top-1 / 10.94% Top-5 / 65.6% bin`** — **4× higher Top-1 than `C26`'s trained `K2` relay (`1.56%`) with zero gradient steps**.

![CAUSAL-RELAY-04](../assets/causal_relay_04_stitching.png)

## 2. Learned stitcher (`5` seeds `7101..7105`, verified partial backprop): why `H1–H4` failed on `S_L28` and why `S_L24` soared

Pre-registered analytical gradients passed finite-difference checks (`L30: 0.001455`, `L28: 0.015467`, `L24: 0.019106`).

- **All 4 pre-registered tests on `S_L28` (2 layers) failed honestly:** `H1` `+0.073 nats`, `H2` (`−no_sender`) `−2.525`, `H3` OOT passive `+0.107`, `H4` (`−S_L30`) `−0.712`. A 516k-param stitcher trained 16 epochs on 64 rows overfitted `L28` straight down to `logP −10.863`, erasing zero-shot `W_lex`'s `6.25%` Top-1.
- **Exploratory `S_L24` (6 real SmolLM2 layers `L24→L29`) stood out sharply:** **`+0.9665 nats`** (`[+0.8045, +1.1285]`, **5/5 seeds**!), with **`neg_polarity +2.597`**, **`role_binding +0.810`**, and **`update_overwrite +0.583`** (first positive overwrite result in `C25–C27`!), reaching **`61.88%`** in-template binary acc (`5.31%` Top-5) and **`61.67%`** on **unseen passive-voice / paraphrase OOT prompts** (`relay-oot-paraphrase-v1`, where Qwen base itself scored `0/8` on passive role binding!).
- **Honest discipline:** Because `S_L24` was exploratory rather than the preregistered primary arm `S_L28`, `H1–H4` remain **not supported**.

## Next hypothesis (`CAUSAL-RELAY-05`)

Test a **low-rank / early-stopped / KL-regularized stitcher specifically at `L24` (`6` refinement layers)** against zero-shot `W_lex` and multi-token text on a larger, instruct-evaluated benchmark.

Full ledger & rerun command: [`CLAIMS.md`](../CLAIMS.md) (`C27`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
