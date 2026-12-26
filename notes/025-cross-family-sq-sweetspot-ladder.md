# Note #25 — `CAUSAL-RELAY-22` (`C45`): cross-family sweet-spot depth ladder (`SmolLM2-135M L18 → Qwen2.5-0.5B L{12,16,20}`) — **`3/4` PASS**, `33.8%` T1 / `73.8%` T5 `v2` & `14.2/33.3%` `OOT` (`4.6 KB` FP16, `0` dict)

*2026-12-26 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`b5c6cd5`](https://github.com/song-nguyet/song-nguyet.github.io/commit/b5c6cd5) (`sig=7439b2d7fa05614b`, **15/15** steepest-direction gradient checks `6e-6`–`8.307e-3` on `train_idx=1`; zero new HF downloads; exact `kl_beta=0.50, wd=0.05, lr=0.006→0.001, ep=8`), **`CAUSAL-RELAY-22` (`C45`)** fills the missing middle cell of the cross-family depth ladder — **`SmolLM2-135M L18 → Qwen2.5-0.5B L16`** (`8L`, skip `4`) against `Q12` (`12L`, skip `0`) and `Q20` (`4L`, skip `8`), using strictly zero-dictionary, zero-overlap neutral-corpus `W_orth` maps (`4,608 B` FP16 `K=4 tail4`, `11,778`p, **5 fresh seeds `25101..25105`**).

![CAUSAL-RELAY-22](../assets/causal_relay_22_sq_sweetspot.png)

## 1. Pre-registered confirmatory results (**`3/4` PASS, `5/5` all; directional pair-level Holm `p ≤ 0.00146` on H1/H2/H4, `H3` caught at `0.06641`**)

All four hypotheses used directional (`greater`) pair-level sign-flip inference (`mc_sign_flip` 20k draws at `n_pairs=32`, exact `2^12`/`2^8` at `n_pairs=12`/`8`) and 10k stratified pair bootstrap from Day 0:

- **H1 (`logP_v2(S18_orth_Q16 − S18_orth_Q20) > 1.00`, `n=64` / `32` pairs): PASS** — **`+3.2406 nats`** (`t [+3.0471, +3.4341]`, `pair boot [+2.7023, +3.7853]`, **`5/5`**, `ext=0/20000`, `pair Holm p=0.00020`, legacy item Holm `p=0.00020`). All 4/4 `v2` families gain `+2.81..+3.80 nats`.
- **H2 (`logP_OOT(S18_orth_Q16 − S18_orth_Q12) > 0.30`, `n=24` / `12` pairs): PASS** — **`+2.2350 nats`** (`t [+1.9319, +2.5381]`, `pair boot [+1.5999, +2.8896]`, **`5/5`**, `ext=3/4096`, `pair raw p=0.000732`, **`pair Holm p=0.001465`**, legacy item Holm `p=0.00020`). All 3/3 `OOT` families gain (`neg +2.843`, `role_p +0.613`, `upd +3.249`).
- **H3 (`Δ_sym_anc(S18_orth_Q16 − S18_orth_Q20) > 0.50`, `n=16` / `8` sym pairs): FAIL (`holm_p_lt_0_05`)** — **`+0.7756 nats`** (`t [+0.5168, +1.0343]`, `pair boot [+0.0201, +1.6754]`, `5/5`, `ext=17/256`, **`pair raw/Holm p=0.066406 > 0.05`**!). *Not relaxed:* legacy item-level Holm (`p=0.01795`) would have passed, illustrating why exact pair-level `2^8` inference is mandatory for `n=8` symmetric pairs.
- **H4 (`logP_v2(S18_orth_Q16 − nosnd_Q16) > 2.00`, `n=64` / `32` pairs): PASS** — **`+7.9762 nats`** (`t [+7.8297, +8.1227]`, `pair boot [+7.4222, +8.5329]`, **`5/5`**, `ext=0/20000`, `pair Holm p=0.00020`, `nosnd_Q16 −10.967`).

## 2. Neutral-corpus alignment cliff & `3`-depth cross-family ladder (`5-seed` mean)

- **Neutral-corpus `W_orth` `R²` (`relay-neutral-align-v1`, `1,424` fit / `204` val, `0` dict):**
  - `S18 → Q12`: `orth R² = 0.3813` (`cos_c 0.6980`), `ridge R² = 0.5553`
  - **`S18 → Q16`**: **`orth R² = 0.3842`** (`cos_c 0.7002`, peak!), **`ridge R² = 0.5790`** (`cos_c 0.7638`, `mu_diff = 0.00e+00`)
  - `S18 → Q24`: `orth R² = 0.0137` — the cross-family alignment cliff occurs *between `Q16` and `Q24`*.

| Arm (`4.6 KB` FP16, `0` dict) | `||ΔW||_F` | `v2` T1 / T5 | `v2` Bin% | `v2` `logP` | `v2` `Δ_sym` | `ALT>TGT` (`ΔlogP`) | `OOT` T1 / T5 | `OOT` Bin% | `OOT` `logP` | `OOT` `Δ_sym` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S18_orth_Q12`** (`12L`) | **`1.861`** | `25.94% / 48.75%` | **`77.19%`** | `−3.861` | **`+2.099`** | **`35.00%`** (`−0.79`) | `0.83% / 4.17%` | `58.33%` | `−6.809` | `+0.576` |
| **`S18_orth_Q16`** (`8L`, NEW) | `3.056` | **`33.75% / 73.75%`** | `67.81%` | **`−2.991`** | `+2.078` | `68.75%` (`+1.06`) | **`14.17% / 33.33%`** | `50.83%` | **`−4.574`** | `+0.081` |
| `S18_orth_Q20` (`4L`) | `2.946` | `1.56% / 15.31%` | `60.62%` | `−6.232` | `+1.113` | `86.25%` (`+1.84`) | `4.17% / 10.00%` | **`62.50%`** | `−6.526` | **`+0.983`** |
| `nosnd_Q16` (`0p`) | `0.000` | `0.00% / 0.00%` | `50.00%` | `−10.967` | `0.000` | — | `0.00% / 0.00%` | `50.00%` | `−9.752` | `0.000` |

## 3. Symmetric `Q16` sweet-spot & active-to-passive shortcut discovery

1. **New all-time weak-to-strong (`135M → 0.5B`) blind generation record at `Q16`:** From a **3.7× smaller model** in **`4.6 KB` FP16 with zero dictionary and zero text**, `S18_orth_Q16` reaches **`33.75%` Top-1 (`37.5%` peak `s=25102/25104`, ~94% of plain `Qwen2.5`'s `35.9%` blind English ceiling!)**, **`73.75%` Top-5 (`78.1%` peak — `+12.9` pts *above* `Qwen2.5`'s `60.9%`!)**, and **`−2.991 logP` (matching `Qwen2.5`'s `−2.96`)**. On unseen passive/paraphrase **`OOT`**, `Q16` hits **`14.17%` T1 (`20.8%` peak `s=25103`) / `33.33%` T5 (`37.5%` peak — `8×` `Q12`'s `4.17%` and `3.3×` `Q20`'s `10.0%`!) / `−4.574 logP` (`+2.24` vs `Q12`, `+1.95` vs `Q20`, `5/5`)**.
2. **Exact symmetry with `C42` (`same_L16`):** Across `Q20 → Q16 → Q12`, copy-head bias falls monotonically **`86.25% → 68.75% → 35.00%`** (mirroring `C42`'s **`100.0% → 66.25% → 26.25%`**!), while `v2` & `OOT` `logP` BOTH form a sharp inverted-V peak at **`Q16`**.
3. **Why `OOT Δ_sym` dips specifically at `Q16` (`+0.081` vs `Q12 +0.576` vs `Q20 +0.983`):** Per-family breakdown pins the exact mechanism — **`v2:role_active` surges to `+5.941`** at `Q16` (vs `+3.770` at `Q12`, `+3.426` at `Q20`), while **`OOT:role_passive` flips sharply negative to `−1.395`** (`EXP_oot_Q16_minus_Q20_dsym = −0.9024`, `0/5`; `Q16−Q12 = −0.4959`, `0/5`). The `L16` (`8L`) sweet-spot mirrors `C42 same_L16` (`OOT Δ_sym +0.056`, `Bin 54.2%`, `OOT T1/T5 45.0/75.8%`): strong active-voice syntactic specialization improves surface prediction (`logP`/T1/T5) across all families while inverting passive-voice contrast.
4. **Zero-shot `W_orth` (0 train steps):** `S18_orth_Q16` starts best (`−10.10 logP, +0.169 Δ_sym` vs `Q12 −10.65/+0.029`, `Q20 −10.91/+0.053`), yet still scores `0.0/0.0%`, confirming the `11,778`p LoRA is causally necessary.

*Provenance:* pre-registered `b5c6cd5` (`sig=7439b2d7fa05614b`; 14/15 seeds completed before a server restart, resumed cleanly via atomic checkpoints in `$TMPDIR/causal_relay_22_ckpt/`, `runtime_seconds=224.7` for final seed `S18_orth_Q20_s25105` + aggregation; original 14-seed segment `~2,100s`; `extract_seconds=119.2`). Timing disclosure: the neutral-corpus `S18→Q16` map cache was extracted `21:02:28 +07`, ~3.5 min before prereg commit `b5c6cd5` (`21:06:02 +07`); first seed checkpoint `21:11:49 +07`, so no `v2`/`OOT` evaluation ran before registration. Report `bench/causal_relay_22_report.json` (`aeeffc6be7f467e45f6a9b17dfc15a409e73261bc54c4920cb6cf85a30b1dce6`) · figure `assets/causal_relay_22_sq_sweetspot.png` (`2c150a6aae0efecebc93e8ebc995f9bb8c7c53a626afe4c5acb88889e93ca5c0`). Note on `grad_idx=1`: `Q16`'s `g`-derivative at `idx=0` (`0.00147`) sat in FP32 roundoff noise at `eps=0.02` (`rel=0.026`; `0.0070` at `eps=0.05`), so `idx=1` was used (`6e-6..8.307e-3`, all `< 0.01`). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C45`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
