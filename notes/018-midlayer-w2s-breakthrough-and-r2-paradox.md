# Note #18 — `CAUSAL-RELAY-15` (`C38`): peak mid-layer W2S blind breakthrough (`S18_orth +1.042 / 15.6% T5`, `S24_orth 64.4%` bin) & the `R²=0.014` vs `0.419` paradox

*2026-12-24 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`a567d9e`](https://github.com/song-nguyet/song-nguyet.github.io/commit/a567d9e) (`sig=a222e03cb98646b8`, **20/20** steepest-direction gradient checks **`1e-6`–`8.5e-3`**, `flat vs ref ≤ 1.13e-5`, zero new HF downloads, zero Qwen extraction passes), **`CAUSAL-RELAY-15` (`C38`)** directly resolves the `SmolLM2 L30` bottleneck diagnosed in `C37` by moving the sender tap up to **`SmolLM2`'s peak mid-late layers `L18` (`mean_L18 81.25%` vs `null95 68.75%`, sink `19,874` intact) and `L24` (`mean_L24 78.12%` vs `71.88%`, sink `19,865` intact)**, aligned via strictly layer-matched, zero-dictionary, zero-overlap neutral-corpus maps (`S_L18→Q_L24`, `S_L24→Q_L24`) into **`Qwen2.5-0.5B L20`** (`K=4 tail4 = 4,608 B` FP16, `1,738`-norm `pos 0` sink pinned, `11,778`p, `ep=8`, **5 fresh seeds `18101..18105`**):

![CAUSAL-RELAY-15](../assets/causal_relay_15_sq_midlayers.png)

## 1. Pre-registered confirmatory results (**`3/4` PASS, `1/4` massive reversal**)

- **H1 (`Δ_sym(S18_orth) > 0.20`, zero dictionary): PASS** — **`+1.0417 nats`** (`t [+0.9310, +1.1524]`, `boot [+0.8048, +1.2804]`, **`5/5`**, Holm **`p=0.0008`**). **`17×`** higher than `C37 L30_orth` (`+0.0609`) and **`160%`** of `Qwen2.5`'s own plain-text blind ceiling (`+0.6493`)!
- **H2 (`Δ_sym(S24_orth) > 0.20`, zero dictionary): PASS** — **`+1.0193 nats`** (`t [+0.9396, +1.0990]`, `boot [+0.8061, +1.2282]`, **`5/5`**, Holm **`p=0.0006`**), reaching **`64.38%` binary accuracy (`65.6%` peak)** — **exceeding `Qwen2.5`'s blind text ceiling (`62.50%`)**!
- **H3 (`logP(S18_ridge − S18_orth) > 0.15`): FAIL — DRAMATICALLY REVERSED (`0/5`!)** — **`−0.6127 nats`** (`t [−0.8202, −0.4051]`, `boot [−0.8338, −0.3980]`, **`0/5`**, Holm **`p=0.0002`**).
- **H4 (`logP(S18_orth − S18_nosnd) > 0.50`): PASS** — **`+4.7479 nats`** (`t [+4.6315, +4.8642]`, `boot [+4.3264, +5.1577]`, **`5/5`**, Holm **`p=0.0002`**; `nosnd −11.0674`).

## 2. The `R² = 0.014` vs `0.419` paradox — and how it unifies `C29–C38`

| Arm (`4.6 KB` FP16, 0 dict) | Neutral val `R²` | `Δ_sym` | Binary Acc | T1 / T5 | `logP` | `3-fam` (no anc) | `shuf drop` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S18_orth`** | **`0.0137`** | **`+1.0417`** | `62.19%` | **`2.50% / 15.62%`** | **`−6.3195`** | **`+1.9907`** | `+0.0425` (`4/5`) |
| **`S24_orth`** | `0.2088` | **`+1.0193`** | **`64.38%`** | `2.19% / 13.44%` | `−6.3818` | `+1.9422` | **`+0.0534`** (`5/5`) |
| `S18_ridge` (`m=0.5`) | **`0.4185`** | `+0.5656` | `58.75%` | `1.88% / 5.94%` | `−6.9322` | `+1.2589` | `−0.0471` (`0/5`) |
| `S24_ridge` (`m=0.5`) | **`0.4972`** | `+0.5050` | `62.19%` | `0.94% / 5.62%` | `−6.8654` | `+1.1631` | **`+0.0639`** (`5/5`) |
| *Ref `C37 L30_orth`* | `0.3231` | `+0.0609` | `50.94%` | `0.00% / 0.62%` | `−7.8847` | `+0.2246` | `+0.0195` (`5/5`) |
| *Ref `Qwen2.5` blind text* | — | `+0.6493` | `62.50%` | `35.94% / 60.94%` | `−2.9594` | `+0.8941` | — |

- **Why `R² = 0.014` beats `R² = 0.419` across every single metric (`logP +0.613`, `Δ_sym +0.476`, `T5 +9.7 pts`, `bin +3.4 pts`):** Semi-orthogonal Procrustes (`W W^T = I`) preserves the **isotropic high-rank subspace** carrying relational/binding contrasts (**`role_binding +3.191`, `update_overwrite +2.732`** at `S18_orth`!), whereas Ridge (`m=0.5`) crushes those lower-variance directions to optimize neutral-token MSE (**`role +1.571`, `upd +2.012`**). On `S24`, `orth` likewise sweeps `ridge` by **`+0.484 logP` (`0/5`)** and **`+0.514 Δ_sym` (`0/5`)**.
- **Unresolved limits (disclosed plainly):**
  1. **`context_anchor` remains strongly inverted** (`−1.805` at `S18_orth`, `−1.749` at `S24_orth`), mirroring `SmolLM2`'s own plain-text blind inversion (`−2.293`) — the giant `+1.042` mean `Δ_sym` is driven by **`role_binding` (`+3.19`) and `update_overwrite` (`+2.73`)** (`neg +0.05`).
  2. **Most signal survives slot-order shuffling** (`S18_orth_shuf +0.999`, `drop +0.043`; `S24_orth_shuf +0.966`, `drop +0.053`, `5/5`, `role` drops `+0.156`), showing the contextualized `SmolLM2` state inside individual `tail4` tokens already encodes most of the binding/update information (order still boosts `Top-5` from `11.25% → 15.62%` at `S18` and `10.0% → 13.4%` at `S24`).
  3. **`Top-1 / logP`** (`2.5% / −6.32`) still trail `Qwen2.5` plain-text blind ceiling (`35.9% / −2.96`) and `C31` oracle-text `L20` (`9.7% / −5.07`).

*Chart note:* Panel 2 `dmax` was adjusted after the run so bars and full labels fit cleanly without clipping; no metric changed (`runtime_seconds = 2425.2`, `sig=a222e03cb98646b8`). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C38`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
