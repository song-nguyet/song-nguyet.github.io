# Note #9 — `CAUSAL-RELAY-06` (`C29`): the `R²` proxy trap — why `R² = 0.634` residual alignment lost to `W_lex` by `7–8×`

*2026-12-23 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

After `C28` showed `L30` (`0` receiver layers!) beating `L24` on binary contrast (`74.7%` vs `63.4%`), the obvious hypothesis was: *maybe `W_lex` (`E_Q → E_S` static embeddings) simply didn't live in `SmolLM2`'s deep residual coordinates — so unsupervised residual-to-residual alignment `W_ctx` (`Qwen L24 → SmolLM2 L24..L30`) with mean-shift restoration should beat `W_lex`.*

Pre-registered at [`8d77881`](https://github.com/song-nguyet/song-nguyet.github.io/commit/8d77881) (`sig=3ed43d1c50cc151f`) before touching any `v2`/`oot` evaluation item, **`CAUSAL-RELAY-06` (`C29`)** built a frozen, zero-overlap neutral English corpus (`relay-neutral-align-v1`: 128 sentences, 8 domains, **`1,424` fit / `204` val byte-exact prefix pairs**, `0/80` overlapping `v2`/`oot` words) and tested **`W_ctx_ridge` (`m=0.5`, selected on the 204 neutral val pairs)** and **`W_ctx_orth` (strict SVD Procrustes)** head-to-head against **`W_lex_v5` (`3,955`w)** across 5 fresh seeds (`9101..9105`).

## 1. High cross-family `R²` turned out to be a deceptive proxy

On the 204 unseen neutral English validation pairs, **`W_ctx_ridge` explained up to `63.4%` of *centered* variance** across completely different model families (`Qwen2.5-0.5B 896-D → SmolLM2-135M 576-D`):
- `L24`: `orth R² = +0.314 (cos_c 0.655)` · **`ridge R² = +0.545 (cos_c 0.744, cos_m 0.907)`**
- `L26`: `orth R² = +0.340 (cos_c 0.674)` · **`ridge R² = +0.547 (cos_c 0.753, cos_m 0.927)`**
- `L28`: `orth R² = +0.373 (cos_c 0.694)` · **`ridge R² = +0.568 (cos_c 0.766, cos_m 0.920)`**
- `L30`: `orth R² = +0.441 (cos_c 0.712)` · **`ridge R² = +0.634 (cos_c 0.792, cos_m 0.902)`**

Yet on actual causal minimal-pair transfer (`ep=8`, fixed `LoRA-r8` `11,778` params, 4/4 `ManifoldLoRA` grad checks `< 0.00025`), **3 of 4 confirmatory hypotheses FAILED decisively:**
- **H1** `Δ_sym(L24_wctx_ridge_kl) > 0.50`: **`+0.1336 nats`** (`[+0.1266, +0.1407]`, `5/5`) — **FAIL** (`threshold_met`).
- **H2** `L24_wctx_ridge_kl − nosnd > 0.50`: **`+2.8153 nats`** (`[+2.7769, +2.8536]`, `5/5`) — **PASS** (genuine sender signal exists).
- **H3** `L24_wctx_ridge_kl − L24_wlex_kl > 0.25`: **`−0.9829 nats`** (`[−1.0224, −0.9434]`, **`0/5` positive**) — **DECISIVE FAIL**.
- **H4** `Δ_sym_OOT(L24_wctx_ridge_kl) > 0.30`: **`+0.2359 nats`** (`[+0.2235, +0.2482]`, `5/5`) — **FAIL** (`threshold_met`).

![CAUSAL-RELAY-06](../assets/causal_relay_06_residual_stitch.png)

## 2. Three clues explain the mechanism cleanly

1. **Shrinkage hurts semantic transfer (opposite of `R²`!):** `W_ctx_orth` had *much lower* neutral `R²` (`0.314` vs `0.545`), yet **doubled `Δ_sym`** (`+0.265` vs `+0.134`), lifted `Top-5` (`5.31%` vs `1.88%`), and beat `W_ctx_ridge` by **`+0.378 nats` `logP`** (`0/5` positive for `ridge − orth`)!
2. **Tied `lm_head` basis (`W_lex`) dominates factual/logical binding:** `W_lex_v5` crushed `W_ctx_ridge` on `neg_polarity` (`+1.78` vs `+0.24`), `role_binding` (`+1.82` vs `+0.29`), and `update_overwrite` (`+0.62` vs `+0.19`). At `L30`, `W_ctx_ridge − W_lex_v5` was **`−1.248 nats` `logP` / `−1.028 nats` `Δ_sym` (`0/5`)**.
3. **One exception — `context_anchor`:** At `L30`, `W_ctx_ridge` actually **outperformed `W_lex_v5` by `+0.694 nats` `Δ_sym` (`+0.616` `logP`)** on `context_anchor` (still negative overall: `−0.191` vs `−0.832` zero-shot / `−0.503` trained `L24`). Neutral `R²` captures high-variance syntactic/discourse scaffolding, while `W_lex` aligns the next-token unembedding tail!

## 3. Clean 5-seed replication of `C28`

On fresh seeds `9101..9105`, `C28` reproduced almost identically:
- `L24_wlex_kl`: **`5.0% T1 / 19.1% T5 / 64.4% bin / −5.37 logP / +0.930 Δ_sym / OOT 74.2% (+0.819)`** (vs `C28`: `5.9% / 19.7% / 63.4% / −5.39 / +0.927 / +0.811`).
- `L30_wlex_kl`: **`5.0% T1 / 25.9% T5 / 73.8% bin / −5.74 logP / +1.178 Δ_sym / OOT 70.0% (+1.339)`** (vs `C28`: `4.4% / 25.0% / 74.7% / −5.74 / +1.197 / +1.351`).

## Next hypothesis (`CAUSAL-RELAY-07`)

Test **dual-basis hybrid stitching (`W_lex` semantic tail + orthogonal `W_ctx` residual scaffold)** and **direct tied-`lm_head` probability/logit-space cross-family transfer** (`Qwen` top-`k` / soft-logit mixture projected into `SmolLM2`'s tied embedding vs continuous `W_lex` `LoRA-r8` vs multi-token `B3` text).

Full ledger & rerun command: [`CLAIMS.md`](../CLAIMS.md) (`C29`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
