# Note #16 — `CAUSAL-RELAY-13` (`C36`): confirmatory `2×2` matched-space double dissociation (`3/4` PASS, `p ≤ 0.0048`) & the `K=4` `W_ctx_ridge` reversal (`logP −6.36`)

*2026-12-24 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`3e10d92`](https://github.com/song-nguyet/song-nguyet.github.io/commit/3e10d92) (`sig=c9f1b6ce516f2cb5`, 10/10 steepest-direction gradient checks **`1e-6`–`6.4e-4`**, 0 new downloads or Qwen passes), **`CAUSAL-RELAY-13` (`C36`)** directly tests the `2×2` matched-space double dissociation discovered in `C35` (`{L0, L24} × {W_lex_v5, W_ctx_orth}`) at blind `K=4` `tail4 = [-5:-1]` (`7.2 KB` FP16, `11,778`p, `fixed ep=8`, **5 brand-new seeds `16101..16105`**) plus the 4th consecutive `R²` proxy-trap test (`W_ctx_ridge`, `R²=0.634`):

![CAUSAL-RELAY-13](../assets/causal_relay_13_double_dissociation.png)

## 1. Pre-registered confirmatory results (**`3/4` PASS**, `1/4` dramatic reversal)

- **H1 (`Δ_sym(L24_orth) > 0.20`, zero dictionary): PASS** — **`+0.3338 nats`** (`[+0.2676, +0.3999]`, boot `[+0.2088, +0.4688]`, **`5/5`**, Holm `p=0.0017`, **`57.8%` bin / `60.9%` peak**!). Exact fresh-seed confirmation of `C35` (`+0.357`).
- **H2 (`2×2` crossover `0.5*((L24_orth−L24_wlex)+(L0_wlex−L0_orth)) > 0.15`): PASS** — **`+0.3342 nats`** (`[+0.2772, +0.3913]`, boot `[+0.2356, +0.4376]`, **`5/5`**, Holm `p=0.0048`).
- **H3 (`logP(L24_orth − L24_ridge) > 0.15`, 4th `R²` trap test): FAIL — DRAMATICALLY REVERSED!** **`−0.5066 nats`** (`[−0.6034, −0.4099]`, **`0/5`**, Holm `p=0.0002`!).
- **H4 (`logP(L24_orth − L24_nosnd) > 0.50`): PASS** — **`+2.7906 nats`** (`[+2.7427, +2.8385]`, **`5/5`**, Holm `p=0.0002`).

## 2. The textbook `X`-shaped `2×2` & the `W_ctx_ridge` reversal

| Sender Layer | `W_lex_v5` (Embedding Map) | `W_ctx_orth` (Neutral Residual, 0 dict) |
| :--- | :--- | :--- |
| **`L0` (Static Emb)** | **MATCHED:** **`+0.372`** (`54.7%` bin, `6.9%` T5, `−7.34`, `sw 43.8%`, `shuf −0.173` `5/5`) | **MISMATCHED:** **`+0.000`** (`50.0%` bin, `3.1%` T5, `−8.20`, `sw 0.0%`) |
| **`L24` (Contextual)** | **MISMATCHED:** **`+0.037`** (`53.1%` bin, `4.4%` T5, `−7.48`, `sw 28.8%`) | **MATCHED:** **`+0.334`** (**`57.8%`** bin, `3.4%` T5, `−6.87`, **`sw 52.5%`**, `shuf −0.045` `5/5`) |

- **Why `C36` refines `C29`/`C31`/`C32` honestly:** Unconstrained neutral-corpus `W_ctx_ridge` (`R²=0.634`, 0 dictionary) lost **3/3 times** at `K=1` (`C29, C31, C32`), yet at **`K=4` blind `tail4`** it wins **calibration (`logP = −6.364` vs `−6.871`, `+0.507 nats`, `5/5`!)**, **Top-5 (`5.9%` vs `3.4%`)**, **`role_binding` (`+1.250`!)**, and **`update_overwrite` (`+0.851`!)**, matching `L24_orth` on `Δ_sym` (`+0.351` vs `+0.334`). Its singular-value shrinkage acts like **Wiener denoising** across 4 noisy contextual prefix vectors — whereas `L24_orth` retains higher `bin` (`57.8%` vs `54.4%`) and measurable word-order sensitivity (`+0.045`, `5/5` vs `+0.000`, `2/5` for `ridge`, and **`+0.173`, `5/5`** for static `L0_wlex`).
- **Both zero-dictionary contextual relays (`L24_orth` `+0.334 / 57.8%`, `L24_ridge` `+0.351 / 54.4% / −6.36`) beat `SmolLM2`'s own plain-text blind ceiling (`51.6% / −0.305`) on both binary accuracy and `Δ_sym`!**

Full ledger & rerun command: [`CLAIMS.md`](../CLAIMS.md) (`C36`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
