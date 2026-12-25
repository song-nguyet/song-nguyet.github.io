# Note #22 — `CAUSAL-RELAY-19` (`C42`): restoring `L12..L19` monotonically cures the skip-layer copy-head bias — and exposes an honest depth-vs-OOT overfitting trade-off

*2026-12-25 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`059a5f4`](https://github.com/song-nguyet/song-nguyet.github.io/commit/059a5f4) (with later path-only `_sibling_repo` refactor in [`db35c7d`](https://github.com/song-nguyet/song-nguyet.github.io/commit/db35c7d); zero math/seed/threshold changes, verified via `git show db35c7d -- bench/run_causal_relay19_depth_restoration.py`; `sig=63fd306b036de603`, **20/20** steepest-direction gradient checks **`1.6e-5`–`6.56e-3`**, zero new HF downloads), **`CAUSAL-RELAY-19` (`C42`)** tests the causal prediction of `C41` inside **`Qwen2.5-0.5B`**: holding the sender fixed at `Qwen2.5 L12 K=4 tail4` (`7,168 B` FP16, `I_896`, `14,338` params, `ep=8`, **5 fresh seeds `22101..22105`**), restore downstream Transformer depth monotonically from **`L20` (`4L`, skip `8`) → `L16` (`8L`, skip `4`) → `L12` (`12L`, skip `0`)** (non-sink RMS norms `{12: 15.8219, 16: 21.5947, 20: 44.9507}`):

![CAUSAL-RELAY-19](../assets/causal_relay_19_depth_restoration.png)

## 1. Pre-registered confirmatory results (**`3/4` PASS, `5/5` all; pair-level exact `2^8` / `n=32` Holm `p ≤ 0.02004`**)

- **H1 (`ctx_anc Δ_sym L12 − L20 > 1.50`, `n=16` items / `8` pairs): PASS** — **`+4.7788 nats`** (`t [+4.2152, +5.3424]`, `boot [+4.3245, +5.3201]`, **`5/5`**, item Holm `p=0.0002`; pair-level exact `2^8`: `8/8` pairs positive, two-sided `p=0.00781`, greater `0.00391`, Holm `0.02004`).
- **H2 (`neg_pol Δ_sym L12 − L20 > 0.50`, `n=16` items / `8` pairs): FAIL** — **`+0.4243 nats`** (`t [+0.2986, +0.5500]`, `boot [+0.3208, +0.5369]`, **`5/5`**, item Holm `p=0.0002`; pair-level exact `2^8`: `8/8` pairs positive, two-sided `p=0.00781`, Holm `0.02004`) — missed the pre-registered `0.50` threshold by `0.0757 nats`; **never relaxed**.
- **H3 (`v2 logP L12 − L20 > 0.30`, `n=64` items / `32` pairs): PASS** — **`+0.8103 nats`** (`t [+0.6966, +0.9240]`, `boot [+0.5712, +1.0478]`, **`5/5`**, item Holm `p=0.00045`; pair-level `n=32` MC 100k: `21/32` pairs positive, two-sided `p=0.00668`, greater `0.00352`, Holm `0.02004`).
- **H4 (`v2 logP L12 − nosnd_L12 > 1.00`, `n=64` items / `32` pairs): PASS** — **`+8.6000 nats`** (`t [+8.5172, +8.6827]`, `boot [+8.0864, +9.0989]`, **`5/5`**, item Holm `p=0.0002`; pair-level `n=32` MC 100k: `32/32`, `p=0.00001`, Holm `0.00004`; `nosnd_L12 −10.8785`).

*(Note: `delta_sym` is identically duplicated across symmetric swap-pair members (`max |M[a]−M[b]| = 0.000e+00`), so the pair-level tests above avoid double-counting `8` pairs as `n=16` or `32` pairs as `n=64`. All three PASS verdicts remain significant at `α = 0.05`.)*

## 2. Monotonic copy-head phase transition (`HA00..HA07`, `n=16`, `151,936w`)

| Arm / Depth | `skip` | `ALT > TGT` | `ALT` T1 | `ALT` T5 | `TGT` T5 | `ALT − TGT logP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`same_L20`** (`4L`) | `8` | `100.00%` | `50.00%` | `93.75%` | `6.25%` | **`+3.8600`** |
| **`same_L16`** (`8L`) | `4` | `66.25%` | `46.25%` | `100.00%` | `57.50%` | **`+0.9000`** |
| **`same_L12`** (`12L`) | `0` | **`26.25%`** | **`0.00%`** | **`23.75%`** | **`70.00%`** | **`−0.9200`** |
| `Qwen2.5` plain text (`151,936w`) | — | `56.25%` | `0.00%` | `12.50%` | `18.75%` | `+0.0849` |

Even with **zero training parameters** (`raw_L*`, un-centered raw `Q12` spliced directly), the same shift appears: `raw_L20 ALT>TGT 87.50% / ΔlogP +1.6103 / bin 53.13%` → `raw_L16 56.25% / +0.6075 / 62.50%` → **`raw_L12 56.25% / +0.3540 / 68.75%`** (`T1/T5 4.69%/4.69%`, `logP −6.8511`, `Δ_sym +1.5403` vs `raw_L16 +0.7222` / `raw_L20 +0.6762`).

## 3. Per-family `v2 Δ_sym`, `v2` summary & the honest depth-vs-OOT trade-off

| Arm | `neg_pol` | `role_active` | `upd_ow` | `ctx_anc` | `v2` T1 / T5 | `v2` Bin% | `v2` `logP` | `v2` `Δ_sym` | `v2` `sw%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`same_L20`** | `+0.0272` | **`+11.9286`** | `+5.1713` | `−3.8602` | `43.75% / 63.13%` | `62.50%` | `−3.0889` | `+3.3167` | `67.50%` |
| **`same_L16`** | `+0.2582` | `+9.0556` | `+4.6119` | `−0.8995` | `57.81% /` **`87.81%`** | `71.25%` | **`−1.9747`** | `+3.2566` | `66.25%` |
| **`same_L12`** | **`+0.4515`** | `+9.5003` | **`+5.4976`** | **`+0.9186`** | **`59.06%`** `/ 83.75%` | **`82.19%`** | `−2.2786` | **`+4.0920`** | **`73.75%`** |
| `nosnd_L12` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.00% / 0.00%` | `50.00%` | `−10.8785` | `0.0000` | `0.00%` |

**Honest negative trade-off on unseen `OOT` (`24` passive/paraphrase items, 5-seed mean):**

| Arm | `OOT` T1 / T5 | `OOT` Bin% | `OOT` `logP` | `OOT` `Δ_sym` | `OOT` `sw%` | `neg_pol` | `role_passive` | `upd_ow` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`same_L20`** | `41.67% / 66.67%` | **`66.67%`** | `−3.3283` | **`+0.9698`** | `55.00%` | `−0.1122` | **`−0.4406`** | **`+3.4621`** |
| **`same_L16`** | **`45.00% / 75.83%`** | `54.17%` | **`−2.9327`** | `+0.0563` | **`61.67%`** | `+0.0576` | `−2.6381` | `+2.7493` |
| **`same_L12`** | **`3.33% / 10.83%`** | `51.67%` | **`−5.9401`** | `+0.4842` | `38.33%` | **`+0.3236`** | `−1.2365` | `+2.3654` |
| `nosnd_L12` | `0.00% / 0.00%` | `50.00%` | `−9.7996` | `0.0000` | `0.00%` | `0.0000` | `0.0000` | `0.0000` |

- `EXP_OOT_L12_minus_L20_dsym`: **`−0.4856 nats`** (`t [−0.7421, −0.2291]`, `boot [−0.8585, −0.0637]`, **`0/5`**!) — while **`OOT neg_polarity` climbs monotonically (`−0.1122 → +0.0576 → +0.3236`, `+0.4358` at `L12−L20`)**!
- **Interpretation:** Restoring `L12..L19` causally eliminates the skip-layer copy-head bias (`ALT>TGT` `100% → 26.25%`, `ctx_anc` `−3.860 → +0.919`, `v2 bin` `62.5% → 82.19%`) and lifts negation polarity monotonically on both `v2` and `OOT`. Yet backpropagating `14,338` LoRA parameters through **12** unskipped Transformer layers on only `64` training sentences **overfits `v2` template syntax**, collapsing `OOT` generation (`45.0%/75.8%/−2.93` at `L16` → **`3.3%/10.8%/−5.94`** at `L12`). `L16` (`8L`) offers the sharpest in-distribution/OOT *calibration* balance (`87.8% v2 T5 / −1.97 v2 logP / 45.0% OOT T1 / 75.8% OOT T5 / −2.93 OOT logP`), though its `OOT Δ_sym` is only `+0.0563` (`54.17% bin`, vs `L20 +0.9698 / 66.67%` and `L12 +0.4842 / 51.67%`) — do not read `L16` calibration gains as stronger symmetric swap discrimination. This motivates **regularized `L12`** and **cross-family `SmolLM2 L12 → Qwen2.5 L12`** tests next.

*Provenance:* pre-registered `059a5f4` (plus path-only `_sibling_repo` refactor in `db35c7d`; `sig=63fd306b036de603`, `runtime_seconds=1074.0`, resumed cleanly from `7/20` atomic checkpoints after server restart using `--resume-sig 63fd306b036de603`). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C42`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
