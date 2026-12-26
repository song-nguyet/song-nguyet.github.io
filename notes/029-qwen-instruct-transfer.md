# Note #29 — `CAUSAL-RELAY-26` (`C49`): `Qwen2.5-0.5B-Instruct` transfer test (`S18 → QI{14,16,18}`) — **`1/4` PASS**, exact qualitative replication of `Q14` 7/7 peak, `Q16` shortcut & `W_ridge` competitiveness

*2026-12-26 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`3d70268`](https://github.com/song-nguyet/song-nguyet.github.io/commit/3d70268) (`2026-12-26 11:11:17 +0700`, committed **before** extraction, grad-checks, and eval; pre-eval `rmsnorm` extractor fix `17b8653`; `run_causal_relay26_qwen_instruct.py` untouched at `3d70268`, `sig=11a2f079b3e8b37f`, **20/20** steepest-direction gradient checks `1e-6`–`1.282e-3`).

Pinned instruction-tuned receiver: **`Qwen/Qwen2.5-0.5B-Instruct`** @ `7ae557604adf67be50417f59c2c2f167def9a775` (`tokenizer.json` byte-identical `c0382117...`; `config.json` `18e18afc...`; `model.safetensors` `fdf756fa...`, `942.3 MiB`; `pos 0` sink norms `1,687–1,690` vs base `~1,738`). Zero dictionary, zero overlap `relay-neutral-align-v1` maps (`QI14 orth/ridge 0.3822/0.5606`, `QI16 0.3889/0.5815`, `QI18 0.3283/0.5214`), train-only `med||XW||=1.0000` (`QI16 W_ridge: 0.087→1.0000`), `4,608 B` FP16 `K=4 tail4`, `11,778`p, **5 fresh seeds `29101..29105`** (`3557.2s`).

![CAUSAL-RELAY-26](../assets/causal_relay_26_qwen_instruct_transfer.png)

## 1. Pre-registered transfer hypotheses (`3d70268` / `11a2f079` — **`1/4` PASS**, directional pair-level Holm)

- **H1 (`OOT Δ_sym(QI14 − QI16) > 0.20`, `12` exact pairs): FAIL (`holm_p_lt_0_05`)** — **`+0.5146 nats`** (`t [+0.2811, +0.7481]`, `pair boot [+0.1452, +0.8842]`, **`5/5`**, `exact ext=85/4096`, `raw p=0.020752`, **`pair Holm p=0.062256 > 0.05`**; legacy item Holm `0.009900`; **not relaxed**). Same direction as base `C47 (+0.7986)`.
- **H2 (`v2 logP(QI16_orth − QI16_ridge) > 0.25`, `32` pairs): FAIL** — **`+0.0482 nats`** (`t [−0.0851, +0.1814]`, `pair boot [−0.0762, +0.1822]`, `3/5`, `mc ext=5288/20000`, `pair Holm p=0.264437`). Scale-matched `W_ridge` essentially ties `W_orth` on `logP`.
- **H3 (`OOT Δ_sym(QI18 − QI16) > 0.20`, `12` exact pairs): FAIL (`item_boot`, `holm`)** — **`+0.3451 nats`** (`t [+0.0671, +0.6230]`, `pair boot [−0.0490, +0.7781]`, **`5/5`**, `exact ext=532/4096`, `pair Holm p=0.259766`). Same `U`-shaped `OOT Δ_sym` curve as base `C47`.
- **H4 (`v2 logP(QI16_orth − nosnd_QI16) > 2.00`, `32` pairs): PASS** — **`+8.4086 nats`** (`t [+8.3090, +8.5083]`, `pair boot [+7.8813, +8.9426]`, **`5/5`**, `mc ext=0/20000`, `pair Holm p=0.000200`, `nosnd_QI16 −11.442`).

## 2. Plain-text `B0` & 4-arm matrix (`5-seed` mean)

| Arm (`4.6 KB` FP16, `0` dict, `med||XW||=1.0`) | `||ΔW||_F` | `v2` T1 / T5 | `v2` Bin% | `v2` `logP` | `v2` `Δ_sym` | `ALT>TGT` (`ΔlogP`) | `OOT` T1 / T5 | `OOT` Bin% | `OOT` `logP` | `OOT` `Δ_sym` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Instruct B0` plain text | text | `29.69% / 43.75%` | `62.50%` | `−4.530` | — | **`81.25%`** (`+1.60`) | **`33.33% / 41.67%`** | **`79.17%`** | **`−3.803`** | — |
| **`S18_orth_QI14`** (`10L`) | `2.226` | `24.38% / 43.12%` | **`75.00%`** | `−4.050` | `+1.932` | **`35.00%`** (`−0.94`) | `5.00% / 16.67%` | **`64.17%`** | `−5.511` | **`+0.725`** |
| `S18_orth_QI16` (`8L`) | `2.899` | `32.50% / 69.38%` | `70.62%` | **`−3.033`** | `+1.972` | `63.75%` (`+0.94`) | `14.17%` / **`40.00%`** | `52.50%` | **`−4.458`** | `+0.210` |
| `S18_ridge_QI16` (`8L`) | `2.705` | **`34.69% / 69.38%`** | `71.25%` | `−3.081` | **`+2.154`** | `61.25%` (`+0.76`) | **`15.00%`** / `35.00%` | `47.50%` | `−4.764` | `+0.199` |
| `S18_orth_QI18` (`6L`) | `2.648` | `18.12% / 38.44%` | `72.81%` | `−4.444` | `+1.252` | `47.50%` (`+0.01`) | `5.83% / 23.33%` | `60.83%` | `−5.367` | `+0.555` |
| `nosnd_QI16` (`0p`) | `0.000` | `0.00% / 0.00%` | `50.00%` | `−11.442` | `0.000` | — | `0.00% / 0.00%` | `50.00%` | `−9.707` | `0.000` |

**Per-family `Δ_sym` (`5-seed` mean):**
- `S18_orth_QI14` (**7/7 positive!**): `v2:neg +0.548`, `v2:act +3.506`, `v2:upd +2.734`, **`v2:anc +0.940`** | `OOT:neg +0.462`, **`OOT:pas +0.324`**, `OOT:upd +1.387`.
- `S18_orth_QI16`: `v2:neg +0.421`, `v2:act +5.437`, `v2:upd +2.975`, **`v2:anc −0.944`** | `OOT:neg +0.013`, **`OOT:pas −0.767`**, `OOT:upd +1.384`.
- `S18_ridge_QI16`: `v2:neg +0.646`, **`v2:act +5.955`**, `v2:upd +2.773`, `v2:anc −0.759` | `OOT:neg −0.124`, `OOT:pas −0.758`, **`OOT:upd +1.478`**.
- `S18_orth_QI18`: `v2:neg +0.398`, `v2:act +2.614`, `v2:upd +2.008`, `v2:anc −0.012` | `OOT:neg +0.382`, **`OOT:pas +0.259`**, `OOT:upd +1.024`.

## 3. What transfers beyond base models (Base `C47` vs Instruct `C49`)

1. **`Q14` (`10L`) remains the *only* 7/7 all-family positive depth after instruction tuning:** `v2:anc` climbs even higher (**`+0.940`** vs base `+0.327`), cutting `ALT>TGT` from `Instruct B0`'s **`81.25%`** down to **`35.00%`** (`ΔlogP −0.94`), lifting `v2` bin to **`75.00%`** (`+12.5 pts > Instruct B0` `62.5%`!), and putting `OOT:pas` at **`+0.324`** (`OOT` bin `64.17%`, `OOT Δ_sym +0.725`).
2. **`Q16`'s localized mid-depth shortcut persists in `Instruct`:** `QI16_orth` reproduces the exact dip (`v2:anc −0.944`, `OOT:pas −0.767`, `ALT>TGT 63.75%`), flanked on both sides by `QI14 (+0.324)` and `QI18 (+0.259)` — **while setting a new all-time `S→Q` `OOT` Top-5 record: `40.00%` (`45.83%` peak, almost tying `Instruct B0` `41.67%`!)**.
3. **Instruction tuning brings `W_ridge` even closer to `W_orth`:** At `QI16`, scale-matched `W_ridge` beats `W_orth` on `v2` T1 (`34.69%` vs `32.50%`), `v2` bin (`71.25%` vs `70.62%`), `v2 Δ_sym` (`+2.154` vs `+1.972`), and `OOT` T1 (`15.00%` vs `14.17%`), ties `v2` T5 (`69.38%`), and trails `v2 logP` by only `+0.0482 nats` (`3/5`). On `OOT`, `W_orth` still leads T5 (`40.00%` vs `35.00%`) and bin (`52.50%` vs `47.50%`).
4. **Instruction tuning does *not* remove plain-text passive or copy-head limits:** `Qwen2.5-0.5B-Instruct B0` still scores `81.25% ALT>TGT` on `v2 context_anchor` (`18.75%` bin) and `37.5%` bin (`−0.155`) on `OOT role_passive`.

*Provenance:* pre-registered `3d70268` (`2026-12-26 11:11:17 +0700`, `sig=11a2f079b3e8b37f`, `runtime_seconds=3557.2`, `extract_seconds=229.9`, `cr21_mu_max_diff=0.0`, `0` restarts). Report `bench/causal_relay_26_report.json` (`ea90ad48b4dabfeb95b3dd751ed201ead04459529daf224a94384fc48d07cecb`) · figure `assets/causal_relay_26_qwen_instruct_transfer.png` (`14b094305e85f4c13e12c075434c54d59770432502eb6696057a39499a1041c7`). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C49`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
