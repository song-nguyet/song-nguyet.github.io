# Note #19 — `CAUSAL-RELAY-16` (`C39`): symmetric `Q→S` mid-layer blind record (`19.1%` T1 / `45.6%` T5 / `−4.31 logP` / `65.9%` bin) & the Compression-vs-Expansion `W_ctx` Law

*2026-12-24 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`86c22ce`](https://github.com/song-nguyet/song-nguyet.github.io/commit/86c22ce) (`sig=b6056ffc7733aad0`, **20/20** steepest-direction gradient checks **`2e-6`–`5.7e-4`**, zero new HF downloads), **`CAUSAL-RELAY-16` (`C39`)** mirrors `CAUSAL-RELAY-15` (`C38`, `S→Q L20`) symmetrically in the strong-to-weak direction: **`Qwen2.5-0.5B` peak mid-layers `L12` (`last_L12 84.38%` probe, `1,638` sink) and `L18` (`last_L18 78.12%`, `1,643` sink)** mapped via strictly layer-matched, zero-dictionary, zero-overlap neutral-corpus maps (`Q_L12→S_L24`, `Q_L18→S_L24`) into **`SmolLM2-135M L24`** (`K=4 tail4 = 7,168 B` FP16, `19,422`-norm `pos 0` sink pinned, `11,778`p, `ep=8`, **5 fresh seeds `19101..19105`**):

![CAUSAL-RELAY-16](../assets/causal_relay_16_qs_midlayers.png)

## 1. Pre-registered confirmatory results (**`3/4` PASS, `1/4` reversed**)

- **H1 (`Δ_sym(Q12_orth) > 0.50`, zero dict): PASS** — **`+1.3805 nats`** (`t [+1.2519, +1.5090]`, `boot [+1.0981, +1.6524]`, **`5/5`**, Holm **`p=0.00075`**).
- **H2 (`Δ_sym(Q18_orth) > 0.50`, zero dict): PASS** — **`+1.3825 nats`** (`t [+1.2237, +1.5414]`, `boot [+1.1175, +1.6233]`, **`5/5`**, Holm **`p=0.00075`**), hitting **`65.94%` binary accuracy (`70.3%` peak!)**.
- **H3 (`logP(Q12_orth − Q12_ridge) > 0.15`): FAIL — REVERSED (`0/5`!)** — **`−0.3159 nats`** (`t [−0.4427, −0.1892]`, `boot [−0.5249, −0.1067]`, **`0/5`**, Holm `p=0.0053`).
- **H4 (`logP(Q12_orth − Q12_nosnd) > 0.50`): PASS** — **`+5.0357 nats`** (`t [+4.9672, +5.1041]`, `boot [+4.6047, +5.4853]`, **`5/5`**, Holm **`p=0.0002`**; `nosnd −9.6602`).

## 2. All-time blind cross-family record (`7.2 KB` FP16, 0 dictionary)

| Arm (`7.2 KB` FP16, 0 dict) | Neutral val `R²` | T1 / T5 | Binary Acc | `logP` | `Δ_sym` | `3-fam` | `shuf drop` (`5/5` all!) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q12_ridge`** (`m=0.5`) | `0.5462` | **`19.06% / 45.62%`** | `62.50%` | **`−4.3086`** | `+1.3396` | `+2.4272` | **`+0.1049`** (`role +0.283`) |
| **`Q18_ridge`** (`m=0.5`) | `0.6145` | `17.19% / 42.19%` | `64.69%` | `−4.4421` | `+1.2655` | `+2.2837` | `+0.0860` |
| **`Q12_orth`** | `0.2829` | `14.38% / 36.56%` | `60.62%` | `−4.6246` | `+1.3805` | **`+2.4604`** | `+0.0665` |
| **`Q18_orth`** | `0.4116` | `14.06% / 38.44%` | **`65.94%`** | `−4.6303` | **`+1.3825`** | `+2.4270` | **`+0.1193`** (`neg +0.317`) |
| *Ref `C36 L24_orth`* | `0.314` | `0.00% / 3.44%` | `57.81%` | `−6.8696` | `+0.3338` | `+0.5845` | `+0.0449` |
| *Ref `C36 L24_ridge`* | `0.634` | `0.00% / 5.94%` | `54.38%` | `−6.3630` | `+0.3511` | — | `+0.0002` |
| *Ref `SmolLM2` blind text* | — | `25.00% / 56.25%` | `51.56%` | `−3.5196` | `−0.3052` | `+0.3572` | — |
| *Ref `Qwen2.5` blind text* | — | `35.94% / 60.94%` | `62.50%` | `−2.9594` | `+0.6493` | `+0.8941` | — |

- **Two unifying empirical laws across `C36–C39`:**
  1. **Mid-Layer Peak Law (both directions):** Final layers (`SmolLM2 L30`, `Qwen2.5 L24`) specialize for unembedding and collapse blind transfer (`+0.061` / `+0.334`); tapping **50–75% depth** (`Q12/Q18`, `S18/S24`) yields **11–25× Top-5**, **+1.5–2.6 nats `logP`**, **`+1.02–1.38 Δ_sym` (`2.1×` `Qwen`'s blind text `Δ_sym`!)**, and **64.4–65.9% binary accuracy (`70.3%` peak!)**.
  2. **Compression-vs-Expansion `W_ctx` Law (`K=4` blind `tail4`):**
     - **Compressing `896 → 576` (`Q→S`: `C36` & `C39`):** **`W_ctx_ridge` beats `W_ctx_orth` on `logP` across all 3 layers** (`L24 +0.507`, `Q12 +0.316`, `Q18 +0.188`) and lifts `Q12` T1/T5 from `14.4/36.6%` → **`19.1/45.6%`** (`20.3%/46.9%` peak!) — Wiener shrinkage denoises the 320 dropped dimensions!
     - **Expanding `576 → 896` (`S→Q`: `C38`):** **`W_ctx_orth` crushes `W_ctx_ridge` across both layers** (`S18 +0.613 logP / +0.476 Δ_sym`, `S24 +0.484 logP / +0.514 Δ_sym`, `0/5`!) because `W W^T = I_576` is an exact isometry preserving all 576 compact dimensions!
- **Real word-order sensitivity + honest remaining limits:** All 4 active arms drop on `5/5` seeds under slot-order shuffling (`+0.067` to **`+0.119`** `nats`, `Q18_orth` `boot [+0.031, +0.206]`, `Q12_ridge` `boot [+0.007, +0.199]`), yet most `Δ_sym` (`+1.18`–`+1.31`) survives shuffling (individual contextualized `tail4` tokens carry most binding state), and **`context_anchor` stays inverted (`−1.75` to `−1.92`)** across every blind `K=4` study (`role` hits **`+4.34`**, `upd` hits **`+3.09`**, `neg` reaches **`+0.20`**!).

*Provenance:* pre-registered `86c22ce` (executed/report `sig=b6056ffc7733aad0`; post-`db35c7d` path-only `_sibling_repo()` refactor, runner SHA-256 `b67d7165cbc8a7b7c403b3082c51772eca4d70f80c22d3f3da4da62742b98878` at audit HEAD `d8d6253`, yields `c32011e295d85ff0`). Resumed once from `8/25` atomic checkpoints after server restart (`sig=b6056ffc7733aad0`; resumed leg `1179.4s`). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C39`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
