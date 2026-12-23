# Note #10 — `CAUSAL-RELAY-07` (`C30`): the sender ceiling revealed, dual-basis `+0.464 nats`, and the `SparseProb_K` Pareto frontier

*2026-12-23 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`a2da626`](https://github.com/song-nguyet/song-nguyet.github.io/commit/a2da626) (`sig=f73bdb8e0da0f158`, 5/5 `DualBasisLoRA` gradient checks `1.1e-5 – 6.9e-5`), **`CAUSAL-RELAY-07` (`C30`)** closes the seven-study `CAUSAL-RELAY-01..07` arc with three crisp measurements — **zero new model downloads**:

## 1. The `Qwen2.5-0.5B` sender ceiling reframes `C24–C29`

Evaluating `Qwen2.5-0.5B`'s own exact tied `lm_head` on `v2` (`64`) and `oot` (`24`, `5.57s`) shows that much of the apparent gap to `B0` (`48.4% / 78.1%`) came from **sender error, not channel loss**:
- **`v2` (`64` pairs):** `29.69% T1 / 43.75% T5 / 56.25% T16 / 79.69% T64 / 68.75% bin / logP −4.695 / d=+1.591`.
  - **`context_anchor`:** Qwen itself scores **`0.0% T1 / 0.0% T5 / 37.5% bin / logP −9.885 / d=−1.364`** — meaning `C28`'s `−0.50` and `C29`'s `−0.19` actually **beat the sender's own `lm_head` by `+0.86` to `+1.17 nats`!**
- **`oot` passive/paraphrase (`24` pairs):** `33.33% T1 / 37.50% T5 / 70.83% T16 / 100.0% T64 / 79.17% bin / logP −3.659 / d=+1.101`.
  - **`role_binding` passive:** Qwen itself scores **`0.0% T1 / 0.0% T5 / 50.0% bin / d=−0.007`** (chance!).

![CAUSAL-RELAY-07](../assets/causal_relay_07_dualbasis_pareto.png)

## 2. Dual-basis `+1` param (`logit_gamma`): `2/4` pass, best continuous `logP` (`−5.253`) & `T5` (`26.56%`)

Adding a single learnable mixing scalar `logit_gamma` blending `W_lex_v5` (tied `lm_head`) with `W_ctx_orth` (neutral-corpus orthogonal scaffold) — **`11,779` vs `11,778` params** (`fixed ep=8`, seeds `10101..10105`):
- **H1 (`L30_hybrid_kl − L30_wlex_kl`, `logP > 0.15`): PASS** — **`+0.4635 nats`** (`[+0.3197, +0.6073]`, `5/5`, Holm `p=0.0094`). `update_overwrite +0.897`, **`context_anchor +0.727`**, `neg_polarity +0.667` (vs `role_binding −0.437`). Reaches **`logP −5.253`**, **`26.56% T5`**, and **`79.17%` OOT binary** (**ties Qwen's OOT ceiling!**; `4.17% T1 / 8.33% T5`).
- **H2 (`L30_hybrid_kl − nosnd > 0.50`): PASS** — **`+4.4101 nats`** (`[+4.3578, +4.4624]`, `5/5`, Holm `p=0.0002`).
- **H3 (`L30_hybrid_kl − L30_wlex_kl`, `Δ_sym > 0.05`): FAIL** — **`−0.2162 nats`** (`0/5`; `γ=0.482` trades binary contrast `+0.993` vs `+1.209` for calibration & Top-5).
- **H4 (`L24_hybrid_kl − L24_wlex_kl`, `Δ_sym > 0.05`): FAIL** — **`−0.1898 nats`** (`0/5`; though `L24_hybrid_kl` nudged OOT `Δ_sym` `+0.875` vs `+0.807` and `bin` `65.9%` vs `64.7%`).

## 3. Rate–accuracy Pareto (`39,234 / 49,152` shared exact byte tokens)

- **Discrete `SparseProb_K` wins `Top-1` & `Δ_sym`:** `K=5` (`24 B` compact fp16): **`29.69% T1 / 37.50% T5 / 70.31% bin / logP −6.790 / d=+2.544`** (skips embedding compression!).
- **Continuous stitching wins calibration & binary discrimination at `K=64`:** `L30_hybrid_kl` (**`logP −5.253`**) edges past `SparseProb K=64` (`260 B`, `−5.293`), and **`L30_wlex_kl` (`74.38% bin`) beats both `SparseProb K=64` (`71.88%`) and Qwen's own `68.75%` ceiling (`108%`!)**.
- **Naive `p_Q^(K)@E_S` fails calibration badly** (`logP −53.3` to `−57.1 nats`, inflated `Δ_sym +11.2–11.9` from uncalibrated logit spikes) — you cannot simply inject averaged `E_S` embeddings into `L30`.

## Where the 7-study arc stands (`C24–C30`)

Across seven pre-registered 5-seed studies (zero external reproductions yet), the recipe is now clear: **tiny low-rank `LoRA-r8` (`~11.8k` params) + tied-`lm_head` `W_lex` + optional `+1`-param orthogonal `W_ctx_orth` dual-basis** recovers **`108%` of Qwen's binary ceiling** (`74.4%` vs `68.8%`), **`61%` of Qwen's `Top-5`** (`26.6%` vs `43.8%`), and beats `SparseProb K=64` on `logP` — while discrete `SparseProb K=5` (`24 B`) remains unbeatable on **`Top-1`** (`29.7%` vs `4.7%`) whenever sender `lm_head` access and shared vocab exist.

Full ledger & rerun command: [`CLAIMS.md`](../CLAIMS.md) (`C30`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
