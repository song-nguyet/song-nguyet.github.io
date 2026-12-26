# Note #27 — `CAUSAL-RELAY-24` (`C47`): fine-grid `S18 → Q{14,16,18}` & scale-matched `W_ridge` vs `W_orth` at `Q16` — **`2/4` PASS**, `Q14` all-family semantic peak & `Q16` Ridge-vs-Orth trade-off

*2026-12-26 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`012691c`](https://github.com/song-nguyet/song-nguyet.github.io/commit/012691c) (`2026-12-26 09:00:11 +0700`, committed **before** neutral-corpus extraction at `09:03:06 +0700`, gradient check, and evaluation; zero timing caveat). `sig=1d259d7901d69053`, **20/20** steepest-direction gradient checks (`3e-6`–`3.722e-3`), zero new HF downloads, train-only `med||XW|| = 1.0000` scaling across all 4 arms (`Q16 W_ridge: 0.0912 → 1.0000`), zero dictionary, `4,608 B` FP16 `K=4 tail4`, `11,778`p, **5 fresh seeds `27101..27105`** (`3454.7s`).

![CAUSAL-RELAY-24](../assets/causal_relay_24_sq_fine_and_ridge.png)

## 1. Pre-registered confirmatory results (`012691c` / `1d259d79` — **`2/4` PASS**, directional pair-level Holm)

- **H1 (`logP_v2(S18_orth_Q16 − S18_ridge_Q16) > 0.25`, `n=64` / `32` pairs): FAIL (`threshold_met`)** — **`+0.1812 nats`** (`t [+0.0933, +0.2691]`, `pair boot [+0.0449, +0.3174]`, `5/5`, `mc ext=245/20000`, `pair Holm p=0.036898`; legacy item Holm `0.023199`). Real positive direction, below the pre-registered `0.25`-nat bar.
- **H2 (`Δ_sym_OOT(S18_orth_Q14 − S18_orth_Q16) > 0.20`, `n=24` / `12` exact pairs): PASS** — **`+0.7986 nats`** (`t [+0.6697, +0.9275]`, `pair boot [+0.4016, +1.1853]`, **`5/5`**, `exact ext=94/4096`, `raw p=0.022949`, **`pair Holm p=0.045898`**, legacy item Holm `0.007800`).
- **H3 (`Δ_sym_OOT(S18_orth_Q18 − S18_orth_Q16) > 0.20`, `n=24` / `12` exact pairs): FAIL (`holm_p_lt_0_05`)** — **`+0.6845 nats`** (`t [+0.5909, +0.7782]`, `pair boot [+0.2464, +1.1711]`, `5/5`, `exact ext=244/4096`, **`pair raw/Holm p=0.059570 > 0.05`**; legacy item Holm `0.023199`; **not relaxed**).
- **H4 (`logP_v2(S18_orth_Q16 − nosnd_Q16) > 2.00`, `n=64` / `32` pairs): PASS** — **`+8.0530 nats`** (`t [+7.9838, +8.1221]`, `pair boot [+7.4877, +8.6222]`, **`5/5`**, `mc ext=0/20000`, `pair Holm p=0.000200`, `nosnd_Q16 −10.967`).

## 2. Fine-grid `S18 → Q{14,16,18}` & scale-matched `W_ridge` vs `W_orth` (`5-seed` mean)

Neutral `relay-neutral-align-v1` `R²` (`0` dict): `S18→Q14` **`orth 0.3903`** (`cos_c 0.7020`, **new `S→Q` orth peak**; `ridge 0.5662`), `S18→Q16` `orth 0.3842` (`ridge 0.5790`), `S18→Q18` `orth 0.3154` (`ridge 0.5182`). Zero-shot `W_base` scores `0.0/0.0%` on all 4 arms (`logP −10.04..−10.32`, `bin 50.0–54.7%`).

| Arm (`4.6 KB` FP16, `0` dict, `med||XW||=1.0`) | `||ΔW||_F` | `v2` T1 / T5 | `v2` Bin% | `v2` `logP` | `v2` `Δ_sym` | `ALT>TGT` (`ΔlogP`) | `OOT` T1 / T5 | `OOT` Bin% | `OOT` `logP` | `OOT` `Δ_sym` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S18_orth_Q14`** (`10L`) | `2.411` | **`37.81%`** / `58.12%` | **`76.25%`** | `−3.351` | `+2.242` | **`41.25%`** (`−0.33`) | `8.33% / 16.67%` | **`68.33%`** | `−5.360` | **`+0.833`** |
| `S18_orth_Q16` (`8L`) | `2.960` | `36.88%` / **`76.56%`** | `70.31%` | **`−2.914`** | `+2.152` | `63.75%` (`+0.99`) | `14.17%` / **`35.83%`** | `50.00%` | **`−4.595`** | `+0.035` |
| `S18_ridge_Q16` (`8L`) | `2.650` | `35.00% / 67.50%` | `73.75%` | `−3.095` | **`+2.405`** | `60.00%` (`+0.69`) | **`15.83%`** / `32.50%` | `57.50%` | `−4.743` | `+0.349` |
| `S18_orth_Q18` (`6L`) | `2.772` | `22.81% / 49.06%` | `70.94%` | `−4.070` | `+1.553` | `66.25%` (`+0.67`) | `14.17% / 24.17%` | `60.00%` | `−4.963` | `+0.719` |
| `nosnd_Q16` (`0p`) | `0.000` | `0.00% / 0.00%` | `50.00%` | `−10.967` | `0.000` | `50.00%` (`−0.05`) | `0.00% / 0.00%` | `50.00%` | `−9.752` | `0.000` |

**Per-family `Δ_sym` (`5-seed` mean):**
- `S18_orth_Q14` (**7/7 positive!**): `v2:neg +0.597`, `v2:act +4.831`, `v2:upd +3.213`, **`v2:anc +0.327`** | `OOT:neg +0.631`, **`OOT:pas +0.458`**, `OOT:upd +1.412`.
- `S18_orth_Q16` (localized shortcut!): `v2:neg +0.318`, `v2:act +6.015`, `v2:upd +3.268`, **`v2:anc −0.994`** | `OOT:neg +0.010`, **`OOT:pas −1.589`**, `OOT:upd +1.684`.
- `S18_ridge_Q16`: `v2:neg +0.596`, **`v2:act +6.512`**, `v2:upd +3.206`, `v2:anc −0.694` | `OOT:neg +0.026`, `OOT:pas −0.862`, **`OOT:upd +1.883`**.
- `S18_orth_Q18`: `v2:neg +0.320`, `v2:act +3.885`, `v2:upd +2.677`, `v2:anc −0.670` | `OOT:neg +0.288`, **`OOT:pas +0.582`**, `OOT:upd +1.288`.

## 3. Core scientific findings

1. **`Q14` (`10L` left) eliminates `Q16`'s passive & anchor inversion:** Moving just 2 layers earlier from `Q16` to `Q14` flips `OOT:role_passive` from **`−1.589` to `+0.458`** (`H2 +0.7986`, `exact pair Holm p=0.04590`) and `v2:context_anchor` from **`−0.994` to `+0.327`** (making `Q14` the **only** arm with all 7/7 families positive across `v2` & `OOT`), cuts `ALT>TGT` from `63.75%` to `41.25%` (`ΔlogP −0.33`), lifts `v2` binary accuracy to **`76.25%`** and `OOT` binary accuracy to **`68.33%`**, and sets a new `S→Q` blind `v2` Top-1 mean record (**`37.81%`**, peak `39.06%`).
2. **Surface `logP`/`T5` peaks tightly at `Q16` (`45.3%` peak T1, `78.1%` peak T5, `−2.914 logP`):** `S18_orth_Q16` reproduces `C45` tightly — proving `Q16`'s `OOT:pas` inversion is a real, localized mid-depth artifact flanked on *both* sides (`Q14 +0.458`, `Q18 +0.582`).
3. **Once scale-matched (`med||XW||: 0.091 → 1.000`), `W_ridge` trades fluency for symmetry at `Q16`:** Contrary to raw unscaled intuition, `S18_ridge_Q16` (`R²=0.579`) beats `S18_orth_Q16` (`R²=0.384`) on `v2 Δ_sym` (`+2.405` vs `+2.152`), `v2` bin (`73.75%` vs `70.31%`), `OOT` bin (`57.50%` vs `50.00%`), `OOT Δ_sym` (`+0.349` vs `+0.035`), and `OOT` Top-1 (`15.83%` vs `14.17%`), while halving `OOT:pas` inversion (`−0.862` vs `−1.589`). `W_orth` wins `T5` (`76.56%` vs `67.50%` `v2`; `35.83%` vs `32.50%` `OOT`) and `logP` (`+0.1812 nats` `v2`, failing `H1`'s `0.25` threshold).
4. **Why strict pair-level Holm matters (`H3`):** `S18_orth_Q18 − S18_orth_Q16` on `OOT Δ_sym` hits `+0.6845` (`5/5`), passing legacy item-level Holm (`0.02320`) yet failing exact `2^12` pair-level Holm (`0.05957 > 0.05`). We report `H3` as **FAIL** without relaxing the threshold.

*Provenance:* pre-registered `012691c` (`2026-12-26 09:00:11 +0700`, `sig=1d259d7901d69053`, `runtime_seconds=3454.65`, `extract_seconds=165.44`, `cr21_mu_max_diff=0.0`, `qwen_rx_l16_max_diff=0.0`, 0 restarts). Report `bench/causal_relay_24_report.json` (`aa25271fb294d9634708b72712ad5da9c6ba58d71d1bf43357baab5512b48944`) · figure `assets/causal_relay_24_sq_fine_and_ridge.png` (`66faefdb2c1951e67b5f90d646d547c419dd222630ae32acfa06e3c578251647`). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C47`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
