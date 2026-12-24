# Note #14 — `CAUSAL-RELAY-11` (`C34`): multi-slot blind prefix stitching, attention-sink pinning, plain-text blind ceilings, and the `v2` probe-null audit

*2026-12-24 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`52c9da3`](https://github.com/song-nguyet/song-nguyet.github.io/commit/52c9da3) (`sig=12531934424a91ff`, 10/10 steepest-direction gradient checks **`9.4e-5`–`3.1e-3`**, 0 new downloads), **`CAUSAL-RELAY-11` (`C34`)** directly attacks the `K=1` blind `"."` bottleneck exposed in `C25`/`C32`/`C33` by splicing **`K` continuous `Qwen2.5-0.5B` `sender_prompt` prefix tokens** into `30L SmolLM2-135M L24` — while **pinning `SmolLM2`'s `19,422`-norm position-0 attention sink** (`54×` larger than non-sink tokens `359.8` at `L24`; `165×` at `L12`!) via `h_cat = [h_rx[0], p_0, ..., p_{K-1}, h_rx[1], ..., h_rx[T_r-1]]` (`PrefixLoRAStitcher`, `11,778` params, fixed `ep=8`, `5` fresh seeds `14101..14105`):

![CAUSAL-RELAY-11](../assets/causal_relay_11_blind_prefix.png)

## 1. Confirmatory results (`1/4` PASS, `3/4` FAIL honestly — `H3`/`H4` hit `5/5` & Holm `p < 0.05`!)

- **H1 (`Δ_sym(full_L24 − K=1 '.') > 0.20`): FAIL** — **`−0.0244 nats`** (`[−0.0781, +0.0292]`, `1/5`, Holm `p=0.6782`). Dumping all `7–12` tokens (`14.3 KB` median FP16) loses to `K=1` (`1.8 KB`: `2.5% T1 / 7.8% T5 / −7.06 logP / +0.065`) on overall contrast and calibration, improving only `context_anchor` (`+0.263`).
- **H2 (`logP(full_L24 − nosnd) > 0.50`): PASS** — **`+1.8197 nats`** (`[+1.4730, +2.1663]`, **`5/5`**, Holm `p=0.0002`).
- **H3 (`Δ_sym(full_L24 − full_L0 emb) > 0.15`): FAIL (threshold missed by `0.0087 nats`!)** — **`+0.1413 nats`** (`[+0.0902, +0.1924]`, boot `[+0.0594, +0.2227]`, **`5/5`**, Holm `p=0.0325`). Every non-threshold criterion passed: `Qwen`'s 24 contextual layers outperform uncontextualized `L0` soft-token embeddings (`−0.101`, `0/5`).
- **H4 (`Δ_sym(intact − shuffled L24) > 0.15`): FAIL (threshold missed by `0.0211 nats`!)** — **`+0.1289 nats`** (`[+0.0743, +0.1835]`, boot `[+0.0711, +0.1888]`, **`5/5`**, Holm `p=0.0006`). Permuting prefix order flips `L24` from `+0.041` to **`−0.088`** (`role −0.071 → −0.162`, `upd −0.162 → −0.368`, `neg +0.461 → +0.194`), whereas shuffling static **`L0`** has zero penalty (`L0 − L0_shuf = −0.021`, `1/5`).

We **do not relax `H3`/`H4` thresholds post hoc** — both remain **FAIL** on the pre-registered ledger.

## 2. Four diagnostic discoveries that reframe the whole blind arc (`C25, C32–C34`)

1. **Plain-text blind ceilings prove `context_anchor` inversion happens in *plain English*:**
   - **`SmolLM2-135M` (`49,152w`):** `25.00% T1 / 56.25% T5 / 51.56% bin / −3.520 logP / Δ_sym = −0.3052` (`3-fam` no-`ctx_anc`: `+0.3572`; **`ctx_anc = 12.5% bin / −2.293 nats`**!).
   - **`Qwen2.5-0.5B` (`39,234w`):** `35.94% T1 / 60.94% T5 / 62.50% bin / −2.959 logP / Δ_sym = +0.6493` (`3-fam`: `+0.8941`; `role 100.0% / +2.340`, `ctx_anc 43.75% / −0.085`).
   - This explains why `C32`/`C33` saw catastrophic `context_anchor` cancellation even when `neg_polarity`, `role_binding`, and `update_overwrite` transferred positively!
2. **`K=4` (`7.2 KB`, 4 evenly-spaced tokens) is the surprise blind multi-slot winner:** **`54.69%` bin (`5/5`), `Δ_sym = +0.1237 nats`** (`+0.1841` 3-fam; `neg_polarity = +0.809`) — beating `K=1` (`+0.065`), `full` (`+0.041`), **and `SmolLM2`'s own plain-text blind ceiling (`51.56%` bin / `−0.305`)** on both binary accuracy and `Δ_sym`!
3. **`W_ctx_orth` beats `W_lex_v5` on multi-slot blind calibration & relational transfer:** `L24_pfx_full_orth` reaches **`logP = −7.075`** vs `−7.888` (**`+0.813 nats`**), `T5 = 4.38%` vs `3.13%`, `bin = 51.56%` vs `50.63%`, `role +0.143` vs `−0.071`, `upd +0.245` vs `−0.162`, and `3-fam +0.136` vs `+0.076`. Meanwhile `L18` collapses completely (`50.0%` / `−0.001`, likely distorted by `Qwen L18`'s `1,643`-norm `pos0` sink vs `75.6` at `L24`), and dropping `"."` (`nodot`) slightly improves `full_wlex` (`+0.049` vs `+0.041`, `0/5` favoring intact).
4. **Honest audit of the `v2` linear probe (`C32`/`C33` caveat):** A 200-draw pair-label sign-flip null shows `mean_L0` static embeddings already score **`87.5%` on `context_anchor`** and `100.0%` on `neg_polarity` (lexical valence/markedness alignment in `v2`), and `Qwen last_L24` (`68.75%`) sits only slightly above the `95th`-percentile null (`65.62%`), whereas `last_L12` (`84.38%` vs `null95 71.88%`) genuinely clears the null.

Full ledger & rerun command: [`CLAIMS.md`](../CLAIMS.md) (`C34`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
