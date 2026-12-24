# Note #15 — `CAUSAL-RELAY-12` (`C35`): the matched-space double dissociation at `K=4` (`W_ctx_orth` `+0.357` vs static `L0+W_lex` `+0.344` vs mismatched `L24+W_lex` `+0.053`)

*2026-12-24 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`66160c3`](https://github.com/song-nguyet/song-nguyet.github.io/commit/66160c3) (`sig=680260ca193a9c09`, 12/12 steepest-direction gradient checks **`2e-6`–`1.7e-3`**, 0 new downloads, 0 new Qwen forward passes; reuses `qwen_blind_prefix.npz` from `C34`), **`CAUSAL-RELAY-12` (`C35`)** fixed `C34`'s `even4` subsampling blind spot (which dropped `"Bob"`, `"Ann"`, `"red"`, `"blue"`, `"opposite"`, `"long"`) using a task-agnostic causal recency window **`tail4 = [-5:-1]`** (`7.2 KB` FP16) plus a `+1`-param dual-basis stitcher (`11,779`p, `5` fresh seeds `15101..15105`, fixed `ep=8`):

![CAUSAL-RELAY-12](../assets/causal_relay_12_k4_dualbasis.png)

## 1. Pre-registered confirmatory results (`1/4` PASS, `3/4` FAIL honestly — thresholds NOT relaxed)

- **H1 (`Δ_sym(K4_tail_dual_D24) > 0.20`): FAIL** — **`+0.1662 nats`** (`[+0.1206, +0.2118]`, boot `[+0.0593, +0.2742]`, `5/5`, Holm `p=0.1507`). Why? `logit_gamma` only moved to `0.510`, so `W_lex_v5` dragged `dual` down by `−0.191 nats` (`0/5`) relative to pure `W_ctx_orth`!
- **H2 (`logP(K4_tail_dual_D24 − nosnd) > 0.50`): PASS** — **`+3.0225 nats`** (`[+2.8785, +3.1665]`, **`5/5`**, Holm `p=0.0002`; `−6.638` vs `−9.660`).
- **H3 (`Δ_sym(K4_tail_wlex_D24 − K4_tail_L0_D24) > 0.15`): FAIL (strongly inverted!)** — **`−0.2907 nats`** (`[−0.3502, −0.2313]`, `0/5`, Holm `p=0.2189`).
- **H4 (`Δ_sym(K4_tail_wlex_D24 − K4_even_wlex_D24) > 0.15`): FAIL** — **`−0.0609 nats`** (`[−0.1383, +0.0166]`, `1/5`, Holm `p=0.3498`). Fresh seeds `15101..15105` replicated `C34`'s `even4_wlex` within `0.01 nats` (`+0.114` / `55.9%` bin vs `C34` `+0.124` / `54.7%`).

## 2. The breakthrough exploratory finding: a **matched-space double dissociation**

Look across `{Qwen L0 static embeddings, Qwen L24 contextual residuals} × {W_lex_v5 embedding map, W_ctx_orth neutral residual map}` at `K=4` (`tail4`, `7.2 KB`, `SmolLM2 L24`, `5/5` seeds):

| Sender Space | Alignment Map | Match? | `T1/T5%` | `Bin%` | `logP` | `Δ_sym` | `3-fam` | `sw%` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen L0` (static emb) | `W_lex_v5` (emb) | ✅ | `2.2 / 6.6` | **`57.8%`** | `−7.29` | **`+0.344`** | **`+0.837`** | `50.0%` |
| `Qwen L24` (residual) | `W_lex_v5` (emb) | ❌ | `0.6 / 3.4` | `52.5%` | `−7.59` | `+0.053` | `+0.040` | `26.2%` |
| **`Qwen L24` (residual)** | **`W_ctx_orth` (residual, 0 dict)** | **✅** | `0.3 / 3.4` | **`56.2%`** | **`−6.81`** | **`+0.357`** | **`+0.587`** | **`59.4%`** |
| `SmolLM2` plain-text blind ceiling | (lossless English) | — | `25.0 / 56.3` | `51.6%` | `−3.52` | `−0.305` | `+0.357` | — |

Three mechanisms click into place:
1. **`W_ctx_orth` completely flips `C29` on true blind `sender_prompt`:** On answer-cue `oracle_text` (`C29–C31`), `W_lex_v5` crushed `W_ctx_orth`; on blind `tail4`, **`W_ctx_orth` (pure neutral-sentence residual Procrustes, zero dictionary!) crushes `W_lex_v5` (`+0.357` vs `+0.053`, `+0.773 logP` `5/5`, `role +0.955`, `upd +0.689`, `neg +0.119`, `ctx_anc −0.335`)** — exceeding `SmolLM2`'s own blind English ceiling on **`role_binding` (`+0.95` vs `+0.66`), `update_overwrite` (`+0.69` vs `+0.14`), and overall `Δ_sym` (`+0.357` vs `−0.305`)!**
2. **Causal word-order dissociation:** Shuffling static `L0` soft tokens cuts `Δ_sym` by **`+0.247 nats` (`5/5`, all 4 families positive: `neg +0.222, role +0.238, upd +0.119, ctx_anc +0.409`)**, proving `SmolLM2 L24..L29` genuinely composes uncontextualized word embeddings in order (`K4_tail_L0_D24` hits `60.9%` peak bin!). By contrast, shuffling already-contextualized `L24` dual vectors shows near-zero penalty (`−0.011`, `0/5`).
3. **Depth check (`D18` vs `D24`):** Doubling receiver depth to 12 layers (`K4_tail_dual_D18`: `+0.068`, `50.3%` bin, `4.3×` slower) hurts relative to 6-layer `D24` (`−0.098`, `1/5`).

**Key honest next test (`C36`):** Because `K4_tail_orth_D24` and `K4_tail_L0_D24` emerged as exploratory arms in `C35` (and `L0` matched `L24+W_ctx_orth`), a follow-up pre-registered study should confirm **`K4_tail_orth_D24 > 0.20 nats`** directly on fresh seeds (plus `orth` shuffle + **`S→Q` reverse `K4_tail_orth` into `Qwen2.5-0.5B L20`** where the receiver isn't inverted on `context_anchor`!).

Full ledger & rerun command: [`CLAIMS.md`](../CLAIMS.md) (`C35`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
