# Note #13 — `CAUSAL-RELAY-10` (`C33`): lexical-echo inversion on blind `"."`, why `S_L24` beats `S_L30` by `+0.364 nats` (`5/5`), and the `mean_L12` `84.4%` probe paradox

*2026-12-24 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`88d3c0c`](https://github.com/song-nguyet/song-nguyet.github.io/commit/88d3c0c) (`sig=2ba31e1b7fbed787`, 0 new downloads, 0 new Qwen forward passes; reusing `qwen_recv_bounds.npz` from `C31`), **`CAUSAL-RELAY-10` (`C33`)** closes the ten-study **`CAUSAL-RELAY-01..10` (`C24–C33`)** series with a clean `S→Q` `2×2` factorial (`{L24, L30} × {last '.', mean_pool}`, `5` fresh seeds `13101..13105`, `fixed ep=8`, `11,778` params):

![CAUSAL-RELAY-10](../assets/causal_relay_10_blind_2x2.png)

## 1. Confirmatory results (`2/4` PASS, `2/4` FAIL honestly)

- **H1 (`Δ_sym(last_L30) > 0.20`): FAIL** — **`−0.3562 nats`** (`[−0.3848, −0.3275]`, `0/5`, Holm `p=0.0230`). Even switching to the far stronger `SmolLM2-135M` sender does **not** rescue blind `"."` at `L30` — it turns *significantly negative* (`bin = 45.0%`)!
- **H2 (`logP(last_L30 − static L0 '.') > 0.20`): PASS** — **`+3.2583 nats`** (`[+3.1744, +3.3423]`, `5/5`, Holm `p=0.0002`; `+5.105` vs zero-sender `nosnd`!). An even starker **topic-routing illusion** than `C32`.
- **H3 (`Δ_sym(mean_L24 − last_L24) > 0.15`): FAIL** — **`−0.2882 nats`** (`[−0.3275, −0.2489]`, `0/5`, Holm `p=0.1031`).
- **H4 (`Δ_sym(last_L24 − last_L30) > 0.05`): PASS** — **`+0.3644 nats`** (`[+0.3114, +0.4174]`, **`5/5`**, Holm `p=0.0002`). Causally confirms `C31`'s `S24 > S30` observation: `L24` beats `L30` on **all four** families (`neg +0.096`, `role +0.762`, `upd +0.470`, `ctx_anc +0.130`)!

## 2. The smoking gun: lexical-echo inversion vs `84.4%` linear separability

1. **`last_L24` actually got 3 of 4 families *strongly positive* on true blind `"."`:** **`neg_polarity +0.514`**, **`role_binding +0.776`**, **`update_overwrite +0.598`** (mean **`+0.629 nats`**!) — **only `context_anchor` (`−1.855 nats`) pulled the 4-family average down to `+0.008` (`53.1%` bin)!**
2. **Why `mean_pool` failed `H3` despite fixing `context_anchor`:** `mean_L24` jumped `context_anchor` by **`+1.688 nats` (`−1.855 → −0.167`)**, yet collapsed `role_binding` (`−0.843`), `neg_polarity` (`−0.063`), and `update_overwrite` (`−0.047`) — and **`mean_L30` hit `−0.657 nats` (`−0.934` zero-shot!)** because averaging sentence tokens through `W_lex` **echoes the literal wrong surface word** (e.g., `"hot"` from `"is not hot."`).
3. **The `mean_L12` probe paradox:** Inside `SmolLM2`'s blind sentence states, a leak-free Ridge delta-probe reaches **`84.38%` at `mean_L12`** (`neg_pol: 100.0%`, `ctx_anc: 100.0%`, `upd: 87.5%`, `role: 50.0%`) and `81.25%` at `mean_L18` (`78.12%` at `last_L18` / `mean_L24`) — before falling to `59.38%` (`last_L30`) and `65.62%` (`mean_L30`).

## Where the 10-study arc (`C24–C33`) lands

Across ten pre-registered five-seed studies (**`0` external reproductions**):
- **Static embeddings (`C24`):** works strongly (`+4.64 nats`).
- **Answer-cue `oracle_text` (`C26–C31`):** works **bidirectionally** (`Q→S` `C28`: `+0.927`, `4/4` pass; `S→Q` `C31`: `+0.985`, `3/4` pass, **`L20` `9.7% T1` / `14.1%` peak**), **beats Qwen's `68.8%` binary ceiling (`74.4%`, `C30`)**, and exposes the **`R²` proxy trap 3-for-3 (`C29, C31, C32`)**.
- **True blind sentence summaries (`C25, C32, C33`):** `W_lex` Procrustes produces a **topic-routing illusion** (`H3/H2` `+1.62/+3.26 nats` over static `"."`), **lexical-echo inversion** at `L30` / `mean_pool` (`−0.356` / `−0.657`), and **per-family cancellation by `context_anchor`** (`−0.676` / `−1.855`) — even while mid-layer blind states remain **`84.4%`–`100%` linearly decodable**. Future work must move beyond single-vector `W_lex` maps to multi-token/KV-slice bridges or receiver-conditioned cross-attention.

Full ledger & rerun command: [`CLAIMS.md`](../CLAIMS.md) (`C33`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
