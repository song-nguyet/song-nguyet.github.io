# Note #12 — `CAUSAL-RELAY-09` (`C32`): the topic-routing illusion on true blind `"."` states (`H1` fails at `+0.005`, `H3` passes at `+1.617`, `neg_polarity` probe hits `100%`)

*2026-12-24 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`b5fee78`](https://github.com/song-nguyet/song-nguyet.github.io/commit/b5fee78) (`sig=d52a331088a0c06c`, 0 new downloads, 0 new Qwen forward passes; reusing exact cached `qwen_ctx_cache.npz` from `C25` and `w_ctx_maps.npz` from `C29`), **`CAUSAL-RELAY-09` (`C32`)** tests the single sharpest reviewer objection to `C26–C31`: **does `C28`'s `LoRA-r8 + W_lex_v5 + L24/L30` recipe rescue *true blind `"."`* communication (`C25`: `−0.045 nats`, sender sees no question cue), or did `C28–C31` rely on the `oracle_text` answer cue?**

![CAUSAL-RELAY-09](../assets/causal_relay_09_blind_rescue.png)

## 1. Confirmatory results (`2/4` PASS, `2/4` FAIL honestly, `fixed ep=8`, seeds `12101..12105`)

- **H1 (`Δ_sym(L24_blind_wlex_kl) > 0.20`): FAIL** — **`+0.0051 nats`** (`[−0.0105, +0.0207]`, `4/5`, Holm `p=0.9535`). Even `C28`'s winning `LoRA-r8 + W_lex_v5 + L24` recipe fails to rescue overall blind `"."` swap contrast (`bin = 51.25%`).
- **H2 (`logP(L24_blind_wlex_kl) − nosnd > 0.50`): PASS** — **`+3.6138 nats`** (`[+3.5525, +3.6751]`, `5/5`, Holm `p=0.0002`).
- **H3 (`logP(L24_blind_wlex_kl) − L0 '.' > 0.20`): PASS** — **`+1.6173 nats`** (`[+1.5752, +1.6595]`, `5/5`, Holm `p=0.0002`). Static non-zero `"."` at `L0` learns the optimal constant bias (`−7.509`, `0%` switch), so Qwen's contextual `L24` state really carries `+1.62 nats` of extra predictive signal!
- **H4 (`Δ_sym(L24_blind_wctx_orth_kl − wlex) > 0.05`): FAIL** — **`−0.0581 nats`** (`[−0.0746, −0.0415]`, `0/5`, Holm `p=0.8058`). Non-lexical blind `"."` does NOT flip the winner from `W_lex_v5` to `W_ctx_orth`.

## 2. The "topic-routing illusion" & the `100%` linear probe paradox

If you only inspected **`logP` (`−5.89` vs `−7.51` static `L0` vs `−9.51` `nosnd`)**, **`Top-5` (`17.8%` at `L30`!)**, or **`answer_switch_rate` (`43.1%` at `L24`, `49.4%` at `L30`)**, blind `"."` stitching would look like a triumph. In reality:

1. **Topic / family routing works** (narrowing `49,152` tokens down to `{hot, cold}` or `{Ann, Bob}` → `H3 +1.62 nats`, `L30 T5 17.8%`).
2. **Per-family minimal-pair binding cancels to zero:** inside `L24_blind_wlex_kl`, **`neg_polarity` reaches `+0.678 nats`** (and `L30`: `+0.547`) and **`role_binding` reaches `+0.267 nats`** (`L30`: `+0.343`), **but `update_overwrite` (`−0.249`) and `context_anchor` (`−0.676`, `L30: −0.836`) invert and cancel them out to `+0.005`!**
3. **Linear Ridge delta-probe inside Qwen's blind `L24` state:** **`68.75%` overall** — **`neg_polarity: 100.0%`**, `context_anchor: 75.0%`, `role_binding: 50.0%`, `update_overwrite: 50.0%`. So negation is *perfectly linearly separable* in blind `L24`, yet `W_ctx_orth` (`−0.053`), `W_ctx_ridge` (`−0.024`), and `hybrid` (`−0.138`) all miss it.
4. **3-for-3 `R²` proxy trap:** `W_ctx_ridge` again loses to `W_ctx_orth` on `logP` (`−0.1400 nats`, **`0/5`**, replicating `C29` `−0.378` and `C31` `−0.480` on blind `"."`!).
5. **6L `L24` > 0L `L30` on blind `"."`:** `L24_blind_wlex_kl` edges past `L30_blind_wlex_kl` on `logP` (`−5.89` vs `−6.11`), `bin` (`51.25%` vs `49.06%`), and `Δ_sym` (`+0.005` vs `−0.034`, `5/5`).

Full ledger & rerun command: [`CLAIMS.md`](../CLAIMS.md) (`C32`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
