# Note #11 — `CAUSAL-RELAY-08` (`C31`): weak-to-strong reverse relay (`SmolLM2-135M → Qwen2.5-0.5B`) replicates the funnel, the `R²` trap, and hits `9.7%` Top-1 (`14.1%` peak)

*2026-12-23 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`afe4f26`](https://github.com/song-nguyet/song-nguyet.github.io/commit/afe4f26) / [`618e509`](https://github.com/song-nguyet/song-nguyet.github.io/commit/618e509) (`sig=bae25b3be6187e64`; 5 RNG/stats call signatures fixed and phase diagram cached before any trained seed ran; **15/15** finite-difference grad checks `2e-6 – 9.7e-5`; `L20→L24` forward parity `0.000e+00`), **`CAUSAL-RELAY-08` (`C31`)** completely reverses the `C24–C30` pair — a **135M `576`-D 30-layer sender (`SmolLM2-135M`)** steering a **3.7× larger 494M `896`-D 24-layer receiver (`Qwen2.5-0.5B`)** with **zero new downloads**:

![CAUSAL-RELAY-08](../assets/causal_relay_08_reverse_w2s.png)

## 1. Confirmatory results (`3/4` PASS at `5/5`, Holm `p=0.0002`, identical `C28/C30` thresholds)

Using the exact same frozen splits (`v2` `64/64`, `oot` `24`, `neutral` `128`), leak-free semi-orthogonal `W_lex_v5_rev` (`3,955` rows, `[576, 896]`, `W W^T = I_576`), `LoRA-r8` (`11,778`–`11,779` params), `fixed ep=8`, and 5 fresh seeds `11101..11105`:

- **H1 (`Δ_sym(L24_rev_wlex_kl) > 0.50`): PASS** — **`+0.9854 nats`** (`[+0.9628, +1.0080]`, `5/5`, Holm `p=0.0002`). Mirrors forward `C28` (`+0.9267`) — and **`context_anchor` flips from `−0.498` (`Q→S`) to `+1.457 nats` (`S→Q`)**!
- **H2 (`L24_rev_wlex_kl − nosnd > 0.50`): PASS** — **`+5.8188 nats`** (`[+5.7698, +5.8678]`, `5/5`, Holm `p=0.0002`; stronger than `C28`'s `+4.0921`).
- **H3 (`OOT passive Δ_sym > 0.25`): PASS** — **`+0.6839 nats`** (`[+0.6755, +0.6924]`, `5/5`, Holm `p=0.0002`).
- **H4 (`logP(L24_rev_hybrid_kl − L24_rev_wlex_kl) > 0.15`): FAIL** — **`−0.0522 nats`** (`[−0.1162, +0.0118]`, `0/5`, Holm `p=0.5996`). However, adding `+1` `logit_gamma` (`γ=0.4995`) **boosted in-template binary acc `+6.56` points (`67.5% → 74.06%`)**, OOT binary **`64.2% → 69.2%`**, and OOT `Top-1` `2.5% → 5.8%`, lifting `update_overwrite` (`+0.295`) and `context_anchor` (`+0.192`) while trading `neg_polarity` (`−0.381`), `role_binding` (`−0.315`), and `Δ_sym` (`+0.866` vs `+0.985`).

## 2. Three mechanisms replicate bidirectionally

1. **Late-layer funnel (`3×8` zero-shot phase diagram):** `S30 → D00..D24` climbs `51.6% (D12) → 57.8% (D16) → 59.4% (D18) → 62.5% (D20/D22) → 68.8% (D23) →` **`71.9% (D24)`** — matching `C27`'s `71.9%` to the tenth of a percent! Mid-late `S24` hits **`73.4%` bin at `D22`** and **`Δ_sym = +1.756` at `D24`**.
2. **`C29`'s `R²` proxy trap replicates cleanly in reverse:** `W_ctx_rev_ridge` reaches `R² = +0.514` (`cos_c=0.729, cos_m=0.873`) yet collapses to **`Δ_sym +0.183` / `logP −6.83` / `0.0% T1` / `58.4% bin`** (`−0.802` vs `W_lex_v5_rev`, `0/5`). Orthogonal `W_ctx_rev_orth` (`R²=+0.323`) **more than doubles `Δ_sym` (`+0.425`)** and beats Ridge by **`+0.480 nats logP` (`0/5`!)** and `+8.5` pts bin (`66.9%`).
3. **4-layer `Qwen2.5-0.5B` adaptation (`L20_rev_wlex_kl`) sets a new continuous record:** **`9.69% Top-1` (seed `11104` peaks at `14.1%`!)**, **`30.31% Top-5`** (`69%` of Qwen's `43.75%` `B0`!), **`logP −5.072`** (`+0.149` over `L24`, `5/5`), `OOT Top-5 25.83%` (`+0.752` vs `+0.684`) — reproducing the exact `L20` calibration/Top-1 vs `L24` contrast (`+0.680` vs `+0.985`) trade-off inside Qwen2.

## 3. Why `C24–C30` lagged `B0`: base `SmolLM2-135M` > base `Qwen2.5-0.5B` here

`SmolLM2-135M`'s own tied `lm_head` hits **`48.44% T1 / 78.13% T5 / 89.06% bin / −2.913 / +1.959`** (`context_anchor` **`81.3% T1 / 93.8% bin / +2.769`** vs Qwen's `−1.364`!). Consequently, discrete reverse **`SparseProb K=5` (`24 B`)** beats Qwen's `B0` oracle text (`29.69% / 43.75% / −4.695`) with **`34.38% T1 / 73.44% T5 / 82.81% bin / −3.913 / +4.620`**, and `K=64` (`260 B`) hits `89.06% bin / −3.454` — while naive `p_S^(K)@E_Q` collapses calibration to `−30.2 → −18.9 nats`.

Full ledger & rerun command: [`CLAIMS.md`](../CLAIMS.md) (`C31`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
