# Note #17 — `CAUSAL-RELAY-14` (`C37`): bidirectional `2×2` double dissociation (`S→Q L20`, `H2 +0.155`, `p=0.00075`), `L30` sink/probe bottleneck & `K=4` `W_ctx_ridge` nuance

*2026-12-24 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`a3e44a0`](https://github.com/song-nguyet/song-nguyet.github.io/commit/a3e44a0) (`sig=6ad9dd533919ff47`, flat-batch zero-padding Qwen2 `L20..L23` GEMM, `flat vs ref ≤ 1.13e-5`, 10/10 steepest-direction gradient checks **`1.2e-5`–`2.3e-3`**, zero new HF downloads), **`CAUSAL-RELAY-14` (`C37`)** mirrors `CAUSAL-RELAY-13` (`C36`, `Q→S L24`) in the **reverse weak-to-strong direction**: **`30L SmolLM2-135M` (`576-D`) `K=4` `tail4 = [-5:-1]` (`4,608 B` FP16!) → `24L Qwen2.5-0.5B L20`** (4 real Qwen2 layers deep, `1,738`-norm `pos 0` attention sink pinned vs `44.95` non-sink, `11,778` params, fixed `ep=8`, **5 fresh seeds `17101..17105`**):

![CAUSAL-RELAY-14](../assets/causal_relay_14_sq_double_dissociation.png)

## 1. Pre-registered confirmatory results (**`2/4` PASS, `2/4` FAIL**)

- **H1 (`Δ_sym(L30_orth) > 0.20`, zero dictionary): FAIL** — **`+0.0609 nats`** (`t-CI [+0.0334, +0.0884]`, `boot [−0.0221, +0.1429]`, `5/5`, Holm `p=0.3073`, `50.94%` bin, `logP −7.8847`).
- **H2 (`2×2` crossover `0.5*[(L30_orth−L30_wlex)+(L0_wlex−L0_orth)] > 0.15`): PASS** — **`+0.1549 nats`** (`t-CI [+0.1434, +0.1664]`, `boot [+0.0978, +0.2152]`, **`5/5`**, Holm **`p=0.00075`**!).
- **H3 (`logP(L30_ridge − L30_orth) > 0.15`, replicating `C36`'s `K=4` `W_ctx_ridge` win): FAIL** — **`+0.1443 nats`** (`t-CI [−0.0465, +0.3350]`, `boot [+0.0267, +0.2609]`, **`3/5`**, Holm `p=0.0407`; missed `0.15` by `0.0057 nats` with high seed variance).
- **H4 (`logP(L30_orth − L30_nosnd) > 0.50`): PASS** — **`+3.1826 nats`** (`t-CI [+3.0506, +3.3147]`, `boot [+2.8366, +3.5169]`, **`5/5`**, Holm **`p=0.0002`**; `nosnd logP −11.0674`).

## 2. Reverse `S→Q L20` `2×2` & why `L30` is weaker than `L24`/`L18`

| Sender Layer | `W_lex_v5_rev` (Embedding Map) | `W_ctx_orth_rev` (Neutral Residual, 0 dict) |
| :--- | :--- | :--- |
| **`L0` (Static Emb)** | **MATCHED:** **`+0.2613`** (`53.75%` bin, `1.88%` T5, `−8.343`, `shuf +0.0035` `2/5`) | **MISMATCHED:** **`+0.0000`** (`50.00%` bin, `1.56%` T5, `−9.301`, `sw 0.0%`) |
| **`L30` (Contextual)** | **MISMATCHED:** **`+0.0124`** (`50.31%` bin, `1.56%` T5, `−8.934`, `sw 25.62%`) | **MATCHED:** **`+0.0609`** (`50.94%` bin, `0.62%` T5, **`−7.885`**, `shuf +0.0195` `5/5`) |

- **Bidirectional law confirmed (`C36` + `C37`):** Even reversing from strong→weak (`Q→S L24`, **`+0.3342`**, `p=0.0048`) to weak→strong (`S→Q L20`, **`+0.1549`**, `p=0.00075`), embedding inputs **must** pair with `W_lex_v5` while contextual residuals **must** pair with `W_ctx` (`+1.0489 logP` over `L30_wlex`, `5/5`).
- **Pre-diagnosed `SmolLM2 L30` bottleneck:** Before running `C37`, our 200-permutation probe-null audit showed **`SmolLM2` `last_L30` (`59.38%` vs `null95 65.62%`) and `mean_L30` (`65.62%` vs `null95 75.0%`) both sit below `null95`**, and its `pos 0` sink collapses (`19,865 → 400.5`) between `L24` and `L30` — whereas **`mean_L18` hits `81.25%` (`null95 68.75%`)** and **`mean_L24` hits `78.12%` (`null95 71.88%`)**. Even at `L30`, `L30_orth` retains **`role_binding +0.488`**, **`update_overwrite +0.214`**, **`3fam +0.225`**, and measurable word-order sensitivity (`shuf drop +0.0195`, `5/5`, vs `+0.0035`, `2/5` for `L0_wlex`).
- **Nuanced `K=4` `W_ctx_ridge` spectrum:** `L30_ridge` (`val R²=0.514`, 0 dict) leans in the same direction as `C36` on calibration (`+0.1443 logP`, `boot > 0`, `bin 52.50%` vs `50.94%`, `shuf drop +0.0244`, `5/5`), yet misses the `0.15` threshold (`3/5` seeds) and loses on `Δ_sym` (`−0.0425`, `1/5`, `boot [−0.0797, −0.0047]`). Thus **`K=1` favors `W_ctx_orth` (3/3: `C29, C31, C32`), while `K=4` `tail4` tilts `logP` calibration toward `W_ctx_ridge` (`+0.507` `Q→S`, `+0.144` `S→Q`)**.
- **Comparison to receiver ceiling:** Unlike `C36` (which beat `SmolLM2`'s weak `51.6% / −0.305` blind ceiling), `SmolLM2 L30` blind `K=4` (`50.9–52.5%`) and `L0` (`53.8%`) fall well short of `Qwen2.5`'s stronger blind text ceiling (`62.50% / +0.6493 / −2.959`).

*Provenance:* all 30/30 checkpoints completed under pre-registered `sig=6ad9dd533919ff47` (`3239.4s`); report aggregation used a 2-line keyword-argument fix (`--resume-sig 6ad9dd533919ff47`) without retraining or touching any model/eval code. Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C37`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
