# Note #21 — `CAUSAL-RELAY-18` (`C41`): same-family `Q12→Q20` ceiling, true 2-hop zero-text round-trip (`Q12→6L SmolLM2→Q20`), and the Skip-Layer Recency / Copy-Head Bias Law

*2026-12-25 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`4cce4d3`](https://github.com/song-nguyet/song-nguyet.github.io/commit/4cce4d3) (plus pre-eval RNG arg-order fix [`f539426`](https://github.com/song-nguyet/song-nguyet.github.io/commit/f539426); `sig=a2818780d083c461`, **20/20** steepest-direction gradient checks **`8e-6`–`3.33e-4`**, zero new HF downloads), **`CAUSAL-RELAY-18` (`C41`)** tests three post-`C40` questions inside **`Qwen2.5-0.5B L20`** (`1,738`-norm `pos 0` sink pinned, `ep=8`, **5 fresh seeds `21101..21105`**): (1) the **same-family skip-layer ceiling** `Q12 → Q20` (`I_896`, `14,338`p, zero cross-family error), (2) a **TRUE 2-hop zero-text blind round-trip** `Q12 → W_ridge_Q12_S18 → 6 real frozen SmolLM2-135M layers [L18..L23] → W_orth_S24_Q24 → Q20` (`11,778`p, zero text, zero question tokens inside `SmolLM2`), and (3) a **rank-576 linear-bottleneck control** (`896→576→896`, zero `SmolLM2` layers, `11,778`p):

![CAUSAL-RELAY-18](../assets/causal_relay_18_2hop_and_samefamily.png)

## 1. Pre-registered confirmatory results (**`3/4` PASS, `1/4` reversed**)

- **H1 (`Δ_sym_v2(Q12_same_Q20) > 0.50`): PASS** — **`+3.2577 nats`** (`t [+3.1729, +3.3424]`, `boot [+2.8601, +3.6526]`, **`5/5`**, Holm **`p=0.00075`**).
- **H2 (`Δ_sym_v2(Q12_2hop_S_Q20) > 0.50`): PASS** — **`+1.7392 nats`** (`t [+1.6639, +1.8145]`, `boot [+1.4390, +2.0167]`, **`5/5`**, Holm **`p=0.00075`**) — **`53.4%` retention** of the same-family `Δ_sym` ceiling across 6 real layers of a different 135M architecture, with **zero text decoded**!
- **H3 (`Δ_sym_v2(2hop_S − 2hop_lin) > 0.15`): FAIL — REVERSED (`0/5`)** — **`−0.6325 nats`** (`t [−0.7296, −0.5353]`, `boot [−0.7586, −0.5025]`, **`0/5`**, Holm `p=0.00075`; `logP −0.9357`, `0/5`).
- **H4 (`logP_v2(2hop_S − nosnd) > 0.50`): PASS** — **`+5.3758 nats`** (`t [+5.2342, +5.5175]`, `boot [+4.9454, +5.7995]`, **`5/5`**, Holm **`p=0.0002`**; `nosnd −11.0674`).

## 2. Same-family ceiling vs 2-hop cross-family vs linear bottleneck (`5-seed` mean)

| Split / Arm | Params | T1 / T5 | Bin% | `logP` | `Δ_sym` | `sw%` | `shuf drop` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2` `Q12_same_Q20`** | `14,338` | **`41.25% / 64.38%`** | `62.50%` | **`−3.0891`** | **`+3.2577`** | `65.00%` | `+0.0825` (`5/5`) |
| **`v2` `Q12_2hop_lin_Q20`** | `11,778` | `14.69% / 36.25%` | **`63.75%`** | `−4.7559` | `+2.3716` | `51.88%` | `+0.0602` (`4/5`) |
| **`v2` `Q12_2hop_S_Q20`** | `11,778` | `5.63% / 26.88%` | `60.31%` | `−5.6916` | `+1.7392` | `33.75%` | `+0.0169` (`3/5`) |
| `v2` `Q12_Q20_nosnd` | `11,778` | `0.00% / 0.00%` | `50.00%` | `−11.0674` | `0.0000` | `0.00%` | — |
| **`OOT` `Q12_same_Q20`** | `14,338` | **`41.67% / 65.00%`** | **`69.17%`** | **`−3.3339`** | **`+0.9988`** | `50.00%` | (`shuf +0.742`) |
| `OOT` `Q12_2hop_lin_Q20` | `11,778` | `5.83% / 25.83%` | `59.17%` | `−5.2580` | `+0.5748` | `33.33%` | (`shuf +0.616`) |
| `OOT` `Q12_2hop_S_Q20` | `11,778` | `2.50% / 15.00%` | `56.67%` | `−6.0570` | `+0.5381` | `51.67%` | (`S−lin −0.037`, `3/5`) |

- **Neutral extraction sanity:** `Q_L12 → S_L18` neutral-corpus alignment hits **`orth R²=0.4181` (`cos_c 0.7106`), `ridge(m=0.5) R²=0.6234` (`cos_c 0.7934`)** (`+0.077 R²` above `Q12→S24`!), and passing `Q12` through 6 real frozen `SmolLM2` layers preserves **`85.6%`** of manifold RMS norm (`s18 165.45 → s24 306.36` vs real `S24 357.74`, sink `19,488.3` pinned).
- **2-hop `v2` vs `OOT` nuance:** On `v2`, 6 frozen `SmolLM2` layers trail the pure linear `896→576→896` projection by `−0.6325 Δ_sym` (`0/5`) and `−0.9357 logP` (`0/5`). On `OOT`, `2hop_S` ties `2hop_lin` (`−0.0367 Δ_sym`, `3/5`, CI `[−0.324, +0.250]`), with `2hop_S` **`+0.409` less inverted** on passive `role_binding` (`−1.129` vs `−1.537`)!

## 3. Major self-correction to `C40` — The Skip-Layer Recency / Copy-Head Bias Law

| System | `ALT > TGT` | `ALT` T1 | `ALT` T5 | `TGT` T5 | `ALT − TGT logP` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5` plain text (`151,936w`)** | `56.25%` | **`0.00%`** | `12.50%` | `18.75%` | **`+0.0849`** |
| **`Q12_same_Q20` (`I_896`, 5-seed)** | **`100.00%`** | **`50.00%`** | **`95.00%`** | `6.25%` | **`+3.9600`** |
| `Q12_2hop_lin_Q20` (`896→576→896`) | `93.75%` | `12.50%` | `37.50%` | `0.00%` | `+3.5200` |
| `Q12_2hop_S_Q20` (`6L SmolLM2`) | `93.75%` | `12.50%` | `18.75%` | `0.00%` | `+2.6300` |
| *Ref `C40` `SmolLM2` plain text (`49,152w`)* | `87.50%` | `62.50%` | `93.75%` | `31.25%` | `+2.2925` |

**This directly corrects our `C40` interpretation.** In `C40`, seeing `SmolLM2` plain text print `ALT` (`87.5% / 62.5% T1`) suggested the 135M base receiver alone caused negative `context_anchor`. Yet here, **`Qwen2.5-0.5B` reading plain English gets `0.0% ALT T1` (`+0.085 ΔlogP`) — while splicing `Qwen2.5`'s *own* `L12 tail4` straight into `Qwen2.5 L20` (`I_896`, zero `SmolLM2`!) spikes to `100.0% ALT>TGT` (`50.0% ALT T1 / 95.0% ALT T5 / +3.96 ΔlogP`!)**:

- `role_binding` (**active**, owner LAST): **`+11.841`** (`same`), `+8.883` (`2hop_lin`), `+6.239` (`2hop_S`)
- `update_overwrite` (new value LAST): **`+5.141`** (`same`, `OOT +3.469`!), `+4.002` (`2hop_lin`), `+3.258` (`2hop_S`)
- `neg_polarity` (polarity flip): **`+0.005`** (`same`, `OOT −0.104`), `+0.121` (`2hop_lin`), `+0.088` (`2hop_S`)
- `context_anchor` (`ALT` LAST): **`−3.956`** (`same`), `−3.520` (`2hop_lin`), `−2.629` (`2hop_S`)
- `OOT role_binding` (**passive**, giver LAST): **`−0.368`** (`same`), `−1.537` (`2hop_lin`), `−1.129` (`2hop_S`)

**Unified mechanism across `C34–C41`:** splicing `K=4 tail4` into late layers (`L20`, 4 layers left) **bypasses `L13..L19`'s compositional negation/inversion/passive-role circuits** and preferentially triggers late-layer surface recency / copy-induction heads — massively amplifying whichever literal entity sits at the end of `tail4` (explaining both the soaring active scores and the `OOT` passive / `ctx_anc` inversions!).

*Provenance:* pre-registered `4cce4d3` + pre-eval RNG arg-order fix `f539426` (`sig=a2818780d083c461`, `runtime_seconds=1615.68`, `extract_seconds=108.52`, resumed once from `1/20` atomic checkpoint after server restart). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C41`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
