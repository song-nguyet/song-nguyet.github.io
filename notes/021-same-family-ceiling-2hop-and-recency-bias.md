# Note #21 — `CAUSAL-RELAY-18` (`C41`): same-family `Q12→Q20` ceiling, true 2-hop zero-text round-trip (`Q12→6L SmolLM2→Q20`), and the Skip-Layer Recency / Copy-Head Bias Law

*2026-12-25 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`4cce4d3`](https://github.com/song-nguyet/song-nguyet.github.io/commit/4cce4d3) (plus pre-eval RNG arg-order fix [`f539426`](https://github.com/song-nguyet/song-nguyet.github.io/commit/f539426); `sig=a2818780d083c461`, **20/20** steepest-direction gradient checks **`8e-6`–`3.33e-4`**, zero new HF downloads), **`CAUSAL-RELAY-18` (`C41`)** tests three post-`C40` questions inside **`Qwen2.5-0.5B L20`** (`1,738`-norm `pos 0` sink pinned, `ep=8`, **5 fresh seeds `21101..21105`**): (1) the **same-family skip-layer ceiling** `Q12 → Q20` (`I_896`, `14,338`p, zero cross-family error), (2) a **TRUE 2-hop zero-text blind round-trip** `Q12 → W_ridge_Q12_S18 → 6 real frozen SmolLM2-135M layers [L18..L23] → W_orth_S24_Q24 → Q20` (`11,778`p, zero text, zero question tokens inside `SmolLM2`), and (3) a **rank-576 linear-bottleneck control** (`896→576→896`, zero `SmolLM2` layers, `11,778`p):

![CAUSAL-RELAY-18](../assets/causal_relay_18_2hop_and_samefamily.png)

## 1. Pre-registered confirmatory results (**`3/4` PASS, `1/4` reversed**)

- **H1 (`Δ_sym_v2(Q12_same_Q20) > 0.50`): PASS** — **`+3.2577 nats`** (`t [+3.1729, +3.3424]`, item `boot [+2.8601, +3.6526]`, pair `n=32` `boot [+2.6894, +3.8161]`, **`5/5`**, item Holm `p=0.00075`, **pair Holm `p=0.0182`**).
- **H2 (`Δ_sym_v2(Q12_2hop_S_Q20) > 0.50`): PASS** — **`+1.7392 nats`** (`t [+1.6639, +1.8145]`, item `boot [+1.4390, +2.0167]`, pair `n=32` `boot [+1.3044, +2.1372]`, **`5/5`**, item Holm `p=0.00075`, **pair Holm `p=0.0202`**) — **`53.4%` retention** of the same-family `Δ_sym` ceiling across 6 real layers of a different 135M architecture, with **zero text decoded**!
- **H3 (`Δ_sym_v2(2hop_S − 2hop_lin) > 0.15`): FAIL — REVERSED (`0/5`)** — **`−0.6325 nats`** (`t [−0.7296, −0.5353]`, item `boot [−0.7586, −0.5025]`, pair `n=32` `boot [−0.8113, −0.4483]`, **`0/5`**, item Holm `p=0.00075`, **pair Holm `p=0.0202` reversed**; `logP −0.9357`, `0/5`).
- **H4 (`logP_v2(2hop_S − nosnd) > 0.50`): PASS** — **`+5.3758 nats`** (`t [+5.2342, +5.5175]`, item `boot [+4.9454, +5.7995]`, pair `n=32` `boot [+4.9089, +5.8619]`, **`5/5`**, item Holm `p=0.0002`, **pair Holm `p=0.00004`**; `nosnd −11.0674`).

> **Pair-level audit note:** `delta_sym` is identically duplicated across symmetric-swap pair members, so the runner's `n=64` sign-flip/bootstrap double-counts `32` independent pairs (`24×–40×` anti-conservative `p`-values and `29%–44%` narrower CIs on `H1–H3`). All four `H1–H4` decisions remain unchanged under pair-level `n=32` (100k sign-flip / Holm) testing above.

## 2. Same-family ceiling vs 2-hop cross-family vs linear bottleneck (`5-seed` mean)

| Split / Arm | Params | T1 / T5 | Bin% | `logP` | `Δ_sym` | `sw%` | `shuf drop` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2` `Q12_same_Q20`** | `14,338` | **`41.25% / 64.38%`** | `62.50%` | **`−3.0891`** | **`+3.2577`** | `65.00%` | `+0.0825` (`5/5`) |
| **`v2` `Q12_2hop_lin_Q20`** | `11,778` | `14.69% / 36.25%` | **`63.75%`** | `−4.7559` | `+2.3716` | `51.88%` | `+0.0602` (`4/5`) |
| **`v2` `Q12_2hop_S_Q20`** | `11,778` | `5.63% / 26.88%` | `60.31%` | `−5.6916` | `+1.7392` | `33.75%` | `+0.0169` (`3/5`) |
| `v2` `Q12_Q20_nosnd` | `11,778` | `0.00% / 0.00%` | `50.00%` | `−11.0674` | `0.0000` | `0.00%` | — |
| **`OOT` `Q12_same_Q20`** | `14,338` | **`41.67% / 65.00%`** | **`69.17%`** | **`−3.3339`** | **`+0.9988`** | `50.00%` | `+0.257` (`shuf +0.742`) |
| `OOT` `Q12_2hop_lin_Q20` | `11,778` | `5.83% / 25.83%` | `59.17%` | `−5.2580` | `+0.5748` | `33.33%` | **`−0.041` (`shuf +0.616` ↑)** |
| `OOT` `Q12_2hop_S_Q20` | `11,778` | `2.50% / 15.00%` | `56.67%` | `−6.0570` | `+0.5381` | `51.67%` | **`−0.019` (`shuf +0.557` ↑; `S−lin −0.037`, `3/5`)** |

- **Neutral extraction sanity:** `Q_L12 → S_L18` neutral-corpus alignment hits **`orth R²=0.4181` (`cos_c 0.7106`), `ridge(m=0.5) R²=0.6234` (`cos_c 0.7934`)** (`+0.077 R²` above `Q12→S24`!), and passing `Q12` through 6 real frozen `SmolLM2` layers preserves **`85.6%`** of manifold RMS norm (`s18 165.45 → s24 306.36` vs real `S24 357.74`, sink `19,488.3` pinned).
- **2-hop `v2` vs `OOT` nuance (including shuffle increase):** On `v2`, 6 frozen `SmolLM2` layers trail the pure linear `896→576→896` projection by `−0.6325 Δ_sym` (`0/5`) and `−0.9357 logP` (`0/5`). On `OOT`, `2hop_S` ties `2hop_lin` (`−0.0367 Δ_sym`, `3/5`, CI `[−0.324, +0.250]`), with `2hop_S` **`+0.409` less inverted** on passive `role_binding` (`−1.129` vs `−1.537`)! **Crucially, on `OOT`, shuffling `tail4` slightly *increases* `Δ_sym` for both 2-hop arms** (`2hop_S`: `+0.5381 → +0.5573`, drop `−0.019`; `2hop_lin`: `+0.5748 → +0.6159`, drop `−0.041`), consistent with bag-of-tokens / entity-recency cues rather than structured slot order.

## 3. Major self-correction to `C40` — The Skip-Layer Recency / Copy-Head Bias Law

| System | `ALT > TGT` | `ALT` T1 | `ALT` T5 | `TGT` T5 | `ALT − TGT logP` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5` plain text (`151,936w`)** | `56.25%` | **`0.00%`** | `12.50%` | `18.75%` | **`+0.0849`** |
| **`Q12_same_Q20` (`I_896`, 5-seed)** | **`100.00%`** | **`50.00%`** | **`95.00%`** | `6.25%` | **`+3.9557`** |
| `Q12_2hop_lin_Q20` (`896→576→896`) | `93.75%` | `12.50%` | `37.50%` | `0.00%` | `+3.5202` |
| `Q12_2hop_S_Q20` (`6L SmolLM2`) | `93.75%` | `12.50%` | `18.75%` | `0.00%` | `+2.6285` |
| *Ref `C40` `SmolLM2` plain text (`49,152w`)* | `87.50%` | `62.50%` | `93.75%` | `31.25%` | `+2.2925` |

*(Unrounded 5-seed `ALT − TGT logP` means shown above; `bench/causal_relay_18_report.json` `ctx_anc_copy_head_audit` rounds them to `+3.96`, `+3.52`, `+2.63`. On `context_anchor` `n=8` independent pairs, all `8/8` invert: exact `2^8` two-sided sign-flip **`p = 0.0078125`**.)*

**This directly corrects our `C40` interpretation.** In `C40`, seeing `SmolLM2` plain text print `ALT` (`87.5% / 62.5% T1`) suggested the 135M base receiver alone caused negative `context_anchor`. Yet here, **`Qwen2.5-0.5B` reading plain English gets `0.0% ALT T1` (`+0.085 ΔlogP`) — while splicing `Qwen2.5`'s *own* `L12 tail4` straight into `Qwen2.5 L20` (`I_896`, zero `SmolLM2`!) spikes to `100.0% ALT>TGT` (`50.0% ALT T1 / 95.0% ALT T5 / +3.9557 ΔlogP`!)**:

- `role_binding` (**active**, owner LAST): **`+11.841`** (`same`), `+8.883` (`2hop_lin`), `+6.239` (`2hop_S`)
- `update_overwrite` (new value LAST): **`+5.141`** (`same`, `OOT +3.469`!), `+4.002` (`2hop_lin`), `+3.258` (`2hop_S`)
- `neg_polarity` (polarity flip): **`+0.005`** (`same`, `OOT −0.104`), `+0.121` (`2hop_lin`), `+0.088` (`2hop_S`)
- `context_anchor` (`ALT` LAST): **`−3.956`** (`same`), `−3.520` (`2hop_lin`), `−2.629` (`2hop_S`)
- `OOT role_binding` (**passive**, giver LAST): **`−0.368`** (`same`), `−1.537` (`2hop_lin`), `−1.129` (`2hop_S`)

**Unified mechanism across `C34–C41` (with recency confound caveat):** splicing `K=4 tail4` into late layers (`L20`, 4 layers left) **bypasses `L13..L19`'s compositional negation/inversion/passive-role circuits** and preferentially triggers late-layer surface recency / copy-induction heads — massively amplifying whichever literal entity sits at the end of `tail4` (explaining both the soaring active scores and the `OOT` passive / `ctx_anc` inversions!). **Key confound:** `Q12_same_Q20` is a **trained** `14,338`p LoRA (not pure zero-shot), and `v2_train` (like `v2_heldout`) has **`40/64 = 62.50%` `TGT_last`** (`role_binding 16/16`, `update_overwrite 16/16`, `neg_polarity 8/16`, `context_anchor 0/16`); `Q12_same_Q20` hits **`62.50%` `bin%` (`std=0.00`)** on `v2` even when shuffled! Furthermore, `ctx_anc` comprises only `n=8` pairs from a single template.

*Provenance:* pre-registered `4cce4d3` + pre-eval RNG arg-order fix `f539426` (executed/report `sig=a2818780d083c461` at `f539426`/`8ce1255`, runner SHA-256 `fe7bee86c562af517df4827263aa019889090ade4ea84b010f676a40f129b86f`; `runtime_seconds=1615.68`, `extract_seconds=108.52`, resumed once from `1/20` atomic checkpoint after server restart). Portability commit `db35c7d` (`_sibling_repo()`, zero math change) shifted `run_signature` to `9ff778cf9862a82d` (runner SHA-256 `c8068780615350bd011a4498d0e7f071e0a1a6b2e48b29bdfe37ebf96cfd8ec8`); later `70081e2` font-fallback + write-JSON-before-chart hardening shifted it to `34d873552b09cae9` (runner SHA-256 `e96c5e82bb87693c6e38140c4259a276e125e503000c2fad78c114dd310557ae`, audit HEAD `d8d6253`), while report/checkpoints keep executed `a2818780d083c461`. The same `db35c7d` refactor shifted pre-registered `C42`/`CR-19` from `63fd306b036de603` at `059a5f4` to `2ccbea9e308abb7c` (runner SHA-256 `2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb`, audit HEAD `d8d6253`). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C41`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
