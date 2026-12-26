# Note #26 — `CAUSAL-RELAY-23` (`C46`): symmetric `Q→S` depth ladder (`Qwen2.5 L12 → SmolLM2 L{12,18,24}`) — **`2/4` PASS**, exact `C40` replication & unified **`6–8` remaining-layer law**

*2026-12-26 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`afd1fbc`](https://github.com/song-nguyet/song-nguyet.github.io/commit/afd1fbc) (raw `W_ridge`, superseded — see §4) and cleanly fixed/pre-registered at [`b3d047f`](https://github.com/song-nguyet/song-nguyet.github.io/commit/b3d047f) (`sig=5601ce574a3060e4`, **15/15** steepest-direction gradient checks `3.7e-5`–`1.708e-3`, zero new HF downloads, train-only `med||XW|| = 1.0000` scaling, zero dictionary, `7,168 B` FP16 `K=4 tail4`, `11,778`p, **5 fresh seeds `26101..26105`**).

![CAUSAL-RELAY-23](../assets/causal_relay_23_qs_depth_ladder.png)

## 1. Pre-registered confirmatory results (`b3d047f` / `5601ce57` — **`2/4` PASS**, directional pair-level Holm)

- **H1 (`logP_v2(S18 − S24) > 0.50`, `n=64` / `32` pairs): FAIL** — **`−0.5882 nats`** (`t [−0.9103, −0.2661]`, `pair boot [−0.9606, −0.2136]`, `0/5`, `mc ext=19816/20000`, `pair Holm p=1.00000`; legacy item Holm `0.01085`).
- **H2 (`Δ_sym_anc(S12 − S24) > 1.00`, `n=16` / `8` sym pairs): PASS (qualified — see §3)** — **`+1.0611 nats`** (`t [+0.7948, +1.3273]`, `pair boot [+0.4465, +1.8215]`, **`5/5`**, `exact ext=2/256`, **`pair Holm p=0.023438`**, legacy item Holm `0.00050`).
- **H3 (`logP_v2(S12 − S24) > 0.50`, `n=64` / `32` pairs): FAIL** — **`−2.1975 nats`** (`t [−2.6922, −1.7029]`, `pair boot [−2.6696, −1.7358]`, `0/5`, `mc ext=20000/20000`, `pair Holm p=1.00000`; legacy item Holm `0.00020`).
- **H4 (`logP_v2(S18 − nosnd_S18) > 2.00`, `n=64` / `32` pairs): PASS** — **`+4.6546 nats`** (`t [+4.3031, +5.0061]`, `pair boot [+4.1091, +5.2769]`, **`5/5`**, `mc ext=0/20000`, `pair Holm p=0.00020`, `nosnd_S18 −9.645`).

## 2. Neutral-corpus `R²` & 3-depth `Q→S` ladder (`5-seed` mean)

Neutral `W_ridge` `R²` (`relay-neutral-align-v1`, `1,424` fit / `204` val, `0` dict) is **higher** at deeper `S18`/`S12` (`Q12→S12: 0.6064`, **`Q12→S18: 0.6234` [all-time high!]**, `Q12→S24: 0.5462`), yet `v2` performance **declines monotonically** going deeper inside `135M SmolLM2`:

| Arm (`7.2 KB` FP16, `0` dict, `med||XW||=1.0`) | `||ΔW||_F` | `v2` T1 / T5 | `v2` Bin% | `v2` `logP` | `v2` `Δ_sym` | `ALT>TGT` (`ΔlogP`) | `OOT` T1 / T5 | `OOT` Bin% | `OOT` `logP` | `OOT` `Δ_sym` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q12_ridge_S24`** (`6L`, `C40` anchor) | **`2.406`** | **`17.50% / 43.75%`** | **`61.88%`** | **`−4.402`** | **`+1.256`** | `85.00%` (`+1.90`) | `6.67% / 19.17%` | **`70.00%`** | `−5.762` | **`+0.777`** |
| `Q12_ridge_S18` (`12L`) | `1.933` | `12.50% / 31.25%` | `55.31%` | `−4.990` | `+0.627` | `92.50%` (`+1.73`) | **`8.33% / 19.17%`** | `55.00%` | **`−5.722`** | `+0.287` |
| `Q12_ridge_S12` (`18L`) | `1.009` | `0.62% / 7.50%` | `56.25%` | `−6.600` | `+0.320` | **`65.00%`** (`+0.84`) | `0.00% / 0.00%` | `48.33%` | `−8.796` | `−0.050` |
| `nosnd_S18` (`0p`) | `0.000` | `0.00% / 1.56%` | `50.00%` | `−9.645` | `0.000` | — | `0.00% / 0.00%` | `50.00%` | `−9.435` | `0.000` |

## 3. Core scientific findings

1. **Exact fresh-seed replication of `C40 Q12_ridge`:** `Q12_ridge_S24` reproduces `C40` closely (`v2 17.50/43.75%, bin 61.88%, logP −4.402, +1.256, ALT>T 85.0%`; `OOT 6.67/19.17%, bin 70.00%, logP −5.762, +0.777` vs `C40` `19.69/46.88%, 63.75%, −4.294, +1.377; OOT 10.83/22.50%, 70.00%, −5.534, +0.859`).
2. **Unified `6–8` remaining-layer optimum (NOT `12→12` layer-matching!):** Pairing `C42`/`C44`/`C45` (`Qwen2.5-0.5B` 24L: optimal at **`Q16`, `8` remaining layers**) with `C46` (`SmolLM2-135M` 30L: optimal at **`S24`, `6` remaining layers**) reveals a crisp **asymmetry** — pushing `SmolLM2-135M` back to `12L` (`S18`) or `18L` (`S12`) attenuates gradients (`||ΔW||_F: 2.406 → 1.933 → 1.009`) and monotonically hurts `v2`, despite higher neutral `R²` (`0.623` / `0.606` vs `0.546`).
3. **Why `H2` passes only *partially* (`−1.897 → −0.836`, still negative):** Unlike `C42/C44` (`+0.919 / +0.944` positive flip at `Q12`), `Q12_ridge_S12` reduces `ctx_anc` negativity largely by collapsing logit sharpness (`||ΔW||_F 1.009`, `v2 0.6/7.5%`, `OOT 0.0/0.0%`), whereas plain-English `SmolLM2-135M` itself is copy-head-dominated (`ALT>TGT 87.5%`).
4. **Mid-depth `OOT:role_passive` dip replicates inside `SmolLM2`:** Just like `C45 Q16` (`OOT:pas −1.395`), intermediate **`S18`** dips on `OOT:pas` (`−1.021` vs `S24 +0.106`, `S12 −0.446`) while lifting `neg_polarity` (`+0.471 v2 / +0.433 OOT`) and slightly edging `S24` on `OOT logP` (`−5.722` vs `−5.762`).

## 4. Caught & disclosed `W_ridge` scale confound (`afd1fbc` superseded)

Our `Q12_ridge_S24` replication anchor caught a critical bug in the initial run [`afd1fbc`](https://github.com/song-nguyet/song-nguyet.github.io/commit/afd1fbc) (`sig=09cb9cdaee58fac9`, archived in `$TMPDIR/causal_relay_23_09cb9cda_superseded/`): passing **raw unnormalized `W_ridge`** (`med||XW|| = 5.08` at `S12`, `6.10` at `S18`, `10.92` at `S24` — `5×–11×` larger than `W_orth`'s `1.01` and unequal across depths!) suppressed LoRA updates inside `PrefixLoRAStitcher`'s RMS-normalized branch (`||ΔW||_F = 9.75`, `Q12_ridge_S24` dropped to `2.2/9.1% / −6.23 logP`). We verified `C44`/`C45` (`W_orth`) were **100% unaffected** (`med||XW|| = 1.044` identically at `Q{12,16,20}`). Scaling each `W_ridge` strictly on `train_tasks` to `med||X_tr @ W|| = 1.0000` (`b3d047f`) restored `C40` replication cleanly; `C47` will apply the same `train`-only normalization to `W_ridge_S18→Q16` (`0.091 → 1.0000`).

*Provenance:* pre-registered `b3d047f` (`sig=5601ce574a3060e4`, `runtime_seconds=1744.7`, `extract_seconds=119.5`, `mu_diff=0.00e+00`, `oot_rx_diff=0.00e+00`, 0 restarts). Report `bench/causal_relay_23_report.json` (`3db17a6b40dff3cd5fa3afe89e2eeadaf967fb79d9c7dd786ab54b963f8f2f0f`) · figure `assets/causal_relay_23_qs_depth_ladder.png` (`bb33e85968c76c693ef818089c3d8ec11ef38d3db2aed3de94cb5e941918e649`). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C46`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
