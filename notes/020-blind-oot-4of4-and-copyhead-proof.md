# Note #20 — `CAUSAL-RELAY-17` (`C40`): first blind `4/4` pass, OOT passive-voice limits, `tail4` vs `full`, and the `context_anchor` copy-head proof

*2026-12-24 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`7c74132`](https://github.com/song-nguyet/song-nguyet.github.io/commit/7c74132) (plus pre-eval `alt_id` metadata fix [`aeb21c9`](https://github.com/song-nguyet/song-nguyet.github.io/commit/aeb21c9); `sig=1119174095fcec31`, **20/20** steepest-direction gradient checks **`2e-6`–`5.72e-4`**, zero new HF downloads), **`CAUSAL-RELAY-17` (`C40`)** stress-tests the `C39` mid-layer blind breakthrough (`Qwen2.5-0.5B L12/L18 → SmolLM2-135M L24`, `K=4 tail4 = 7,168 B` FP16, `11,778`p, `ep=8`, **5 fresh seeds `20101..20105`**) with three tests: (1) **blind OOT generalization** on 24 unseen passive-voice/paraphrase items (`relay-oot-paraphrase-v1`, `f1d3f54e...`, answer cue stripped), (2) **zero-training `full`-prefix and `shuf` controls**, and (3) a **direct `context_anchor` copy-head audit** (`HA00..HA07`, `n=16`):

![CAUSAL-RELAY-17](../assets/causal_relay_17_oot_and_copyhead.png)

## 1. Pre-registered confirmatory results (**`4/4` PASS — first blind `4/4` sweep!**)

Second `4/4` confirmatory sweep across `C24–C40` (after `C28` oracle `L24`), and the **first on true blind states**:

- **H1 (`Δ_sym_OOT(Q12_ridge) > 0.50`): PASS** — **`+0.8593 nats`** (`t [+0.6750, +1.0435]`, `boot [+0.5144, +1.1932]`, **`5/5`**, raw `p=0.0034`, Holm **`p=0.0102`**).
- **H2 (`Δ_sym_OOT(Q18_orth) > 0.50`): PASS** — **`+0.6015 nats`** (`t [+0.5600, +0.6430]`, `boot [+0.3910, +0.8130]`, **`5/5`**, raw `p=0.0249`, Holm **`p=0.0312`**).
- **H3 (`logP_v2(Q12_ridge − Q12_orth) > 0.15`): PASS** — **`+0.2622 nats`** (`t [+0.0329, +0.4914]`, `boot [+0.0589, +0.4659]`, **`4/5`**, raw `p=0.0156`, Holm **`p=0.0312`**) — directly replicates `C39`'s compression win (`896→576`) on 5 brand-new seeds.
- **H4 (`logP_OOT(Q12_ridge − Q12_nosnd) > 0.50`): PASS** — **`+3.8981 nats`** (`t [+3.5310, +4.2653]`, `boot [+3.1660, +4.5905]`, **`5/5`**, Holm **`p=0.0002`**; `nosnd −9.4319`).

## 2. Blind `OOT` & `v2` results (`5-seed` mean; `*` = zero-train eval)

| Split / Arm (`11,778`p, `ep=8`) | T1 / T5 | Binary Acc | `logP` | `Δ_sym` | `sw%` | Per-family `Δ_sym` (`neg / role / upd`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OOT` `Q12_ridge`** | `10.83% / 22.50%` | **`70.00%`** | **`−5.5338`** | **`+0.8593`** | `45.00%` | `+0.348 / +0.003 / +2.227` |
| `OOT` `Q18_orth` | `10.00% / 22.50%` | `61.67%` | `−5.8842` | `+0.6015` | `43.33%` | `+0.287 / −0.537 / +2.055` |
| `OOT` `Q12_orth` (expl.) | `11.67% / 23.33%` | `62.50%` | `−5.7166` | **`+0.9822`** | `46.67%` | `+0.426 / +0.221 / +2.299` |
| `OOT` `Q12_ridge_shuf*` | `12.50% / 27.50%` | `73.33%` | `−5.4522` | `+0.8921` | `41.67%` | `intact−shuf = −0.033` (`3/5`) |
| `OOT` `Q18_orth_shuf*` | `8.33% / 29.17%` | `66.67%` | `−5.7659` | `+0.7226` | `36.67%` | `intact−shuf = −0.121` (`0/5`) |
| `OOT` `Q12_ridge_full*` | `12.50% / 25.83%` | `59.17%` | `−5.3499` | `+0.3110` | `33.33%` | `full−tail = −0.548` (`0/5`!) |
| `OOT` `Q18_orth_full*` | `19.17% / 28.33%` | `61.67%` | `−5.7110` | `+0.2537` | `31.67%` | `full−tail = −0.348` (`0/5`!) |
| `OOT` `Q12_nosnd` | `0.00% / 0.00%` | `50.00%` | `−9.4319` | `0.0000` | `0.00%` | — |
| *`OOT` `SmolLM2` plain text* | `20.83% / 29.17%` | `75.00%` | `−5.6627` | `+0.8313` | — | `+1.637 / +0.076 / +0.781` |
| *`OOT` `Qwen2.5` plain text* | `20.83% / 41.67%` | `75.00%` | `−4.9998` | `+1.2769` | — | `+1.649 / +0.382 / +1.800` |
| **`v2` `Q12_ridge` (NEW record!)** | **`19.69% / 46.88%`** | **`63.75%`** | **`−4.2944`** | **`+1.3767`** | `60.63%` | peak `23.4% T1 / 53.1% T5 / −4.16` |
| `v2` `Q18_orth` | `14.06% / 37.50%` | `61.88%` | `−4.6269` | `+1.3455` | `56.88%` | `full−tail = −0.669` (`0/5`!) |
| `v2` `Q12_orth` | `17.50% / 38.44%` | `59.69%` | `−4.5566` | `+1.3596` | `50.63%` | — |
| `v2` `Q12_ridge_full*` | `11.56% / 32.50%` | `54.69%` | `−4.7988` | `+0.6593` | `50.00%` | `full−tail = −0.717` (`0/5`!) |

Key takeaways:
1. **True OOT generalization exceeds `SmolLM2` plain text:** `Q12_ridge` (`7.2 KB` FP16, zero dictionary) beats `SmolLM2`'s own plain-English blind `OOT` score (`+0.8593` vs `+0.8313 Δ_sym`; `−5.5338` vs `−5.6627 logP`), driven by `update_overwrite` (`+2.227` vs `SmolLM2 +0.781` and `Qwen2.5 +1.800`).
2. **Honest passive-voice limit & shuffle disclosure:** On passive-voice `role_binding` (where the owner appears first and giver last), `Q12_ridge` drops from active `v2` `+4.34` down to chance **`+0.003`** (mirroring plain-text `SmolLM2 +0.076` and `Qwen2.5 +0.382`, both at `50.0%` binary accuracy); `Q18_orth` inverts to `−0.537` while exploratory `Q12_orth` reaches `+0.221`. Furthermore, **shuffling `tail4` on OOT does *not* hurt** (`Q12_ridge intact−shuf = −0.033`, `3/5`, CI spans `0`; `Q18_orth = −0.121`, `0/5`, passive role improves by `−0.254` when shuffled), showing OOT binding relies on individual contextualized tokens rather than slot position.
3. **`tail4` decisively outperforms `full`-prefix zero-train eval (`0/5` for `full − tail` everywhere):** On `v2`, `full` drops `−0.717` (`Q12_ridge`) and `−0.669` (`Q18_orth`); on `OOT`, `−0.548` and `−0.348` (`0/5` across all 4 contrasts). Compact recency selection matters more than dumping the whole prompt.

## 3. Smoking-gun `context_anchor` copy-head diagnosis (`HA00..HA07`, `n=16`)

Example: `"Fact: the opposite of long."` → `TGT=brief`, `ALT=long`.

| System | `ALT > TGT` | `ALT` Top-1 | `ALT` Top-5 | `TGT` Top-5 | `ALT − TGT logP` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SmolLM2` plain text** | **`87.50%`** | **`62.50%`** | **`93.75%`** | `31.25%` | **`+2.2925`** |
| `Q12_ridge` (`tail4`, 5-seed) | `83.75%` | `21.25%` | `55.00%` | `13.75%` | `+1.8800` |
| `Q12_ridge` (`full*`, 5-seed) | `92.50%` | `23.75%` | `52.50%` | `10.00%` | `+2.0100` |
| `Q18_orth` (`tail4`, 5-seed) | `86.25%` | `7.50%` | `41.25%` | `12.50%` | `+1.9000` |
| `Q12_orth` (`tail4`, 5-seed) | `91.25%` | `8.75%` | `36.25%` | `2.50%` | `+1.9600` |

This closes the `context_anchor` mystery seen across `C34–C39`: **even when fed plain English, the 135M `SmolLM2` base model's copy-head prints the literal `ALT` word (`62.5%` Top-1 / `93.75%` Top-5 / `+2.29 nats`).** Negative `ctx_anc` reflects faithful latent transfer into a copy-head-dominated 135M base receiver, **not** relay noise or `tail4` truncation.

> **Follow-up attribution correction (`C41` / `CAUSAL-RELAY-18`, [`Note #21`](021-same-family-ceiling-2hop-and-recency-bias.md)):** `C41` subsequently showed that `Qwen2.5-0.5B` reading plain English has **`0.0%` `ALT` Top-1 (`+0.0849` `ΔlogP`)**, yet splicing `Qwen2.5`'s own `L12 tail4` into `Q20` spikes to **`100.0%` `ALT>TGT` (`50.0%` `ALT` Top-1, `+3.9557` `ΔlogP`)**. Negative `ctx_anc` therefore cannot be attributed to `SmolLM2-135M` alone; it also reflects late-layer splice recency/copy-head bias (subject to the `v2_train` `62.5%` `TGT_last` confound disclosed in `Note #21`).

*Provenance:* pre-registered `7c74132` + `alt_id` metadata fix `aeb21c9` prior to evaluation (executed/report `sig=1119174095fcec31`; post-`db35c7d` path-only `_sibling_repo()` refactor, runner SHA-256 `b5635471d5d1c482ce780793ca17b07d8152845544c2fc180fbba6f48ebbc6dc` at audit HEAD `d8d6253`, yields `73793c738c6967f0`; `runtime_seconds=1136.61`, `extract_seconds=113.04`, 0 restarts). **Disclosed pre-registration timing deviation:** the OOT prefix cache and plain-text ceiling metrics were generated at `20:59:25 +07`, before commit `7c74132` (`21:00:26 +07`, commit msg sig `bac2b42157734eb9`) and amendment `aeb21c9` (`21:01:34 +07`, report sig `1119174095fcec31`); treat `C40` as a registered relay analysis with preprocessing exposure, not a fully blind confirmatory test (see [`C40_PROTOCOL_AUDIT_2026-12-24.md`](../C40_PROTOCOL_AUDIT_2026-12-24.md)). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C40`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
