# Note #24 — `CAUSAL-RELAY-21` (`C44`): cross-family depth restoration (`SmolLM2-135M L{12,18} → Qwen2.5-0.5B L12`) — **`4/4` PASS**, all-time weak-to-strong blind record (`26.6%` T1 / `80.0%` bin / `4.6 KB` FP16)

*2026-12-25 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`3736fe5`](https://github.com/song-nguyet/song-nguyet.github.io/commit/3736fe5) (`sig=d2004253ad8908f2`, **15/15** steepest-direction gradient checks `2.5e-5`–`5.35e-3`, zero new HF downloads, bug-free `kl_beta=0.50, wd=0.05, lr=0.006→0.001, ep=8`), **`CAUSAL-RELAY-21` (`C44`)** tests whether `C42`'s depth-restoration cure transfers **across model families** — from **135M `SmolLM2` (`576`-D, `L12` or `L18`) into 0.5B `Qwen2.5` `L12` (`896`-D, `12L`, skip `0`)** vs `C38`'s `S18 → Q20` (`4L`, skip `8`), using strictly zero-dictionary, zero-overlap neutral-corpus `W_orth` maps (`relay-neutral-align-v1`, `1,424` fit / `204` val pairs, **`4,608 B` FP16 `K=4 tail4`**, `11,778`p, **5 fresh seeds `24101..24105`**):

![CAUSAL-RELAY-21](../assets/causal_relay_21_sq_depth_restoration.png)

## 1. Pre-registered confirmatory results (**`4/4` PASS, `5/5` all; item Holm `p ≤ 0.00055`; pair-level exact `2^8`/`2^32` 2-sided Holm `p ≤ 0.02344`**)

- **H1 (`ctx_anc Δ_sym S18_orth_Q12 − S18_orth_Q20 > 1.00`, `n=16` items / `8` pairs): PASS** — **`+2.6842 nats`** (`t [+2.5378, +2.8305]`, item `boot [+2.0215, +3.3821]`, pair `boot [+1.7818, +3.6818]`, **`5/5`** seeds, **`8/8`** pairs, item Holm `p=0.00020`; exact pair `2^8` 2-sided **`p=0.0078125`** [`2/256`, `78.1×` larger] / Holm **`0.015625`**, greater `0.003906` / Holm `0.007813`).
- **H2 (`neg_pol Δ_sym S18_orth_Q12 − S18_orth_Q20 > 0.30`, `n=16` items / `8` pairs): PASS** — **`+0.3446 nats`** (`t [+0.1772, +0.5120]`, item `boot [+0.2028, +0.4882]`, pair `boot [+0.1462, +0.5419]`, **`5/5`** seeds [`3/5` individual seeds `<0.30`], **`7/8`** pairs, item Holm `p=0.00055`; exact pair `2^8` 2-sided **`p=0.0234375`** [`6/256`, `42.6×` larger] / Holm **`0.0234375`**, greater `0.011719` / Holm `0.011719`).
- **H3 (`v2 Δ_sym S12_orth_Q12 > 0.50`, `n=64` items / `32` pairs): PASS** — **`+1.4645 nats`** (`t [+1.2488, +1.6803]`, item `boot [+1.2549, +1.6670]`, pair `boot [+1.1619, +1.7613]`, **`5/5`** seeds, **`26/32`** pairs, item Holm `p=0.00020`; exact pair `2^32` 2-sided **`p=5.261e-6`** / Holm **`1.578e-5`**, greater `2.631e-6` / Holm `7.892e-6`).
- **H4 (`v2 logP S18_orth_Q12 − nosnd_Q12 > 1.00`, `n=64` items / `32` pairs, non-dup `r=0.602`): PASS** — **`+6.8687 nats`** (`t [+6.5619, +7.1754]`, item `boot [+6.3918, +7.3495]`, pair `boot [+6.3047, +7.4221]`, **`5/5`** seeds, **`32/32`** pairs, item Holm `p=0.00020`; exact pair `2^32` 2-sided **`p=4.657e-10`** / Holm **`1.863e-9`**, greater `2.328e-10` / Holm `9.313e-10`; `nosnd_Q12 −10.879`).

> *Pair-level audit note (2026-12-25):* `run_causal_relay21_sq_depth_restoration.py` passed duplicated item-level symmetric-pair `Δ_sym` vectors (`max |Δ_sym[a]−Δ_sym[b]| = 0.0`) to two-sided `sign_flip_pvalue` and item bootstrap, narrowing `H1..H3` CIs to `0.688–0.721×` (`~1/√2`). All `4/4` confirmatory verdicts hold under exact pair-collapsed `2^8`/`2^32` inference and pair bootstrap (`low > 0`). On negative exploratory contrast `EXP_oot_S18_Q12_minus_Q20_dsym`, two-sided item MC marked `holm_p_lt_0_05=true`, whereas exact pair-level `2^12` gives `p=0.100586` (`greater p=0.950`).

## 2. Neutral-corpus map alignment & 200-perm probe-null audit (`87.3s` extractor)

- `S12 → Q12` (layer-matched `12→12`): **`orth R²=0.3363`** (`cos_c 0.6804`), `ridge R²=0.5385` (`cos_c 0.7400`)
- `S18 → Q12` (`18→12`): **`orth R²=0.3813`** (`cos_c 0.6980`, **`28×` higher than `C38` `S18→Q24`'s `0.0137`!**), `ridge R²=0.5553` (`cos_c 0.7509`)
- `S12 → Q24` (mismatched control): `orth R²=−0.0730` (`cos_c 0.4864`), `ridge R²=0.3764`
- Probe-null audit (`200` perm): `last_L12 71.88%` (`null95 68.75%`), `mean_L12 84.38%` (`71.88%`), `last_L18 78.12%` (`65.62%`), `mean_L18 81.25%` (`71.88%`).

## 3. All-time cross-family weak-to-strong (`135M → 0.5B`) blind record (`5-seed` mean)

| Arm (`4.6 KB` FP16, `0` dict) | `||ΔW||_F` | `v2` T1 / T5 | `v2` Bin% | `v2` `logP` | `v2` `Δ_sym` | `v2` `sw%` | `ALT>TGT` (`ΔlogP`) | `OOT` T1 / T5 | `OOT` Bin% | `OOT` `logP` | `OOT` `Δ_sym` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S18_orth_Q12`** (`12L`) | **`1.847`** | **`26.56% / 46.25%`** | **`80.00%`** | **`−4.010`** | **`+2.316`** | **`68.12%`** | **`31.25%`** (`−0.94`) | `0.83% / 4.17%` | `62.50%` | `−6.977` | `+0.662` |
| **`S12_orth_Q12`** (`match`) | **`1.731`** | `14.69% / 35.00%` | `72.50%` | `−4.718` | `+1.465` | `51.88%` | `42.50%` (`−0.09`) | `0.00% / 0.00%` | **`66.67%`** | `−7.375` | `+0.470` |
| `S18_orth_Q20` (`4L`, `C38` ref) | `2.974` | `1.56% / 15.62%` | `62.50%` | `−6.360` | `+1.024` | `55.62%` | `80.00%` (`+1.74`) | **`4.17% / 7.50%`** | `63.33%` | **`−6.575`** | **`+0.927`** |
| `nosnd_Q12` | `0.000` | `0.00% / 0.00%` | `50.00%` | `−10.879` | `0.000` | `0.00%` | — | `0.00% / 0.00%` | `50.00%` | `−9.800` | `0.000` |

- **Per-family `v2 Δ_sym` (`neg / role_active / upd / ctx_anc`):**
  - `S18_orth_Q12`: **`+0.415 / +4.462 / +3.442 / +0.944`** (**4/4 positive**, peak seed `s=24104`: **`35.9% T1 / 51.6% T5 / 82.8% bin / −3.74 logP / ALT>TGT 25%`**!)
  - `S12_orth_Q12`: **`+0.332 / +2.307 / +3.126 / +0.094`** (**4/4 positive**)
  - `S18_orth_Q20`: `+0.071 / +3.083 / +2.682 / −1.740`
- **Per-family `OOT Δ_sym` (`neg / role_passive / upd`):**
  - `S18_orth_Q12`: **`+0.151 / +0.607 / +1.229`** (**3/3 positive!**)
  - `S12_orth_Q12`: **`+0.227 / +0.200 / +0.982`** (**3/3 positive!**)
  - `S18_orth_Q20`: `+0.143 / +0.649 / +1.987`
- **Honest `OOT` trade-off replicated cross-family:** `EXP_oot_S18_Q12_minus_Q20_dsym = −0.2644` (`0/5` seeds, `3/12` pairs, exact pair `2^12` *p* = **`0.1006`**) and `logP = −0.4022` (`0/5`, exact pair *p* = `0.2793`), driven almost entirely by `update_overwrite` (`−0.758`, where `Q20`'s recency bias rewards last-entity updates), while `neg_polarity` (`+0.008`) and passive `role_binding` (`−0.042`) hold flat.
- **Zero-shot `W_orth` (0 training steps):** all three arms sit at `0.0%/0.0%`, `−10.65..−10.91 logP`, `bin 48.4–51.6%` (`ALT>TGT 50–56%`), confirming the `11,778`p LoRA is causally necessary — and because `S18→Q12` achieves `28×` higher neutral `R²` (`0.3813` vs `0.0137`), it learns a **`38%` smaller** adaptation (`||ΔW||_F 1.847` vs `2.974`) while lifting `v2` Top-1 **`17×` (`1.56% → 26.56%`)** and binary accuracy **`+17.5 pts` above plain `Qwen2.5` blind English (`80.0%` vs `62.5%`)**!

*Provenance:* pre-registered `3736fe5` (`sig=d2004253ad8908f2`, `runtime_seconds=2577.05`, `extract_seconds=87.3`, 0 restarts). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C44`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
