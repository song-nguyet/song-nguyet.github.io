# Note #23 — `CAUSAL-RELAY-20` (`C43`): testing regularized `L12` depth restoration — why `ep2` and 2-param `cal2` fail on `OOT`, plus a disclosed `kl_beta=2.00` CE-inversion & LR-mismatch divergence audit

*2026-12-25 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`540d07a`](https://github.com/song-nguyet/song-nguyet.github.io/commit/540d07a) (`sig=f6ae738958d3accd`, **10/10** steepest-direction gradient checks `2.04e-4`–`6.56e-3`, zero new HF downloads, zero new extractions), **`CAUSAL-RELAY-20` (`C43`)** asks whether `C42`'s `L12` `OOT` collapse (`3.33% T1 / 10.83% T5 / −5.940 logP`, despite curing copy-head `ALT>TGT 26.25%` and `v2 bin 82.19%`) can be fixed by early stopping, stronger KL/weight-decay regularization, or 2-parameter capacity restriction (`g, log_s` only; `Qwen2.5 L12 K=4 tail4 (I_896) → Qwen2.5 L12`, **5 fresh seeds `23101..23105`**):

![CAUSAL-RELAY-20](../assets/causal_relay_20_reg_l12.png)

## 1. Pre-registered confirmatory results (**`1/4` mechanical PASS — scientifically `0/3` improvements!**)

- **H1 (`logP_OOT(L12_kl2 − L12_base) > 1.50`, `n=24` items / `12` pairs): FAIL** — **`−14.8054 nats`** (`t [−17.2537, −12.3570]`, item `boot [−15.8069, −13.7619]`, pair `boot [−15.6667, −14.0351]`, **`0/5`**, item Holm `p=0.00020`; pair-collapsed exact `2^12` 2-sided `p=0.000488` / Holm `0.001953`, directional `>` `p=1.0`).
- **H2 (`Δ_sym_OOT(L12_kl2 − L12_base) > 0.25`, `n=24` items / `12` pairs): FAIL** — **`−2.3940 nats`** (`t [−3.6226, −1.1654]`, item `boot [−2.8581, −1.9363]`, pair `boot [−3.0517, −1.7460]`, **`0/5`**, item Holm `p=0.00050`; pair-collapsed exact `2^12` 2-sided `p=0.01855` [`76/4096`, `37.1×` larger] / Holm `0.01855`, directional `>` Holm `1.0`).
- **H3 (`Δ_sym_anc(L12_kl2) > 0.20`, `n=16` items / `8` pairs): mechanical PASS — REJECTED as catastrophic-divergence artifact** — **`+3.9261 nats`** (`t [+1.0956, +6.7566]`, item `boot [+3.5468, +4.2841]`, pair `boot [+3.3690, +4.4208]`, `5/5`, item Holm `p=0.00020`; pair-collapsed exact `2^8` 2-sided `p=0.0078125` [`2/256`, `156.3×` larger] / Holm `0.015625`, directional `>` `p=0.00390625` / Holm `0.015625`). Under divergence (`v2 logP −32.567`, `bin 33.75%`, `role_binding −18.915`, `update_overwrite −11.652`), logits collapse away from the literal `ALT` token — mirroring `C25`'s `H4` prior artifact.
- **H4 (`logP_OOT(L12_cal2 − L12_base) > 1.50`, `n=24` items / `12` pairs): FAIL** — **`−3.5298 nats`** (`t [−3.9814, −3.0781]`, item `boot [−3.9825, −3.0687]`, pair `boot [−4.0299, −3.0318]`, **`0/5`**, item Holm `p=0.00020`; pair-collapsed exact `2^12` 2-sided `p=0.000488` / Holm `0.001953`, directional `>` `p=1.0`).

> **Disclosed pre-registration bugs in `540d07a` (`sig=f6ae738958d3accd`) — TWO root causes of `L12_kl2` divergence:**
> 1. **CE sign inversion (`kl_beta=2.00`, critical):** `540d07a` (`bench/run_causal_relay20_reg_l12.py:126`, training call line `484`) passed `kl_beta=2.00` into `partial_fwd_bwd_qwen_prefix_batch_kl` (`bench/run_causal_relay14_sq_double_dissoc.py:194-282`), which implements a **convex blend** rather than `CE + β·KL` (lines `274–276`):
>    ```python
>    losses.append((1.0 - kl_beta) * ce + kl_beta * kl)
>    dl = p - np.float32(kl_beta) * p0_f32
>    dl[tid] -= np.float32(1.0 - kl_beta)
>    ```
>    At `kl_beta=2.00`, `(1.0 − 2.00) = −1.00`, turning the minimized objective into **`−1.0·CE + 2.0·KL`** (**gradient ascent on target NLL!**; `dl[tid] = p[tid] − 2.0·p0[tid] + 1.0`). The pre-run finite-difference checks (`540d07a` lines `375–411`, `kl20_*`) passed only because they verified analytical vs finite-difference gradients of the *same* inverted loss.
> 2. **LR mismatch (`3.33×` / `2.0×` higher, high):** `LORA_LR_START = 0.006` / `LORA_LR_END = 0.001` (`bench/run_causal_relay05_l24_lowrank.py:114-115`), imported by `L12_base` (`540d07a:125`) and `L12_cal2` (`540d07a:127`), were misstated in `540d07a`'s docstring (lines `9, 13, 17`) as `0.05 → 0.005`. Hardcoding `lr = 0.02 → 0.002` in `L12_kl2` (`540d07a:126`) therefore gave it a **`3.33×` higher `lr_start` and `2.0×` higher `lr_end`** than `L12_base` — the opposite of a "gentler LR" — driving `||ΔW||_F` to explode (`6.149` vs `1.907`).
>
> *Additional statistical caveat on `540d07a`:* `H2`/`H3` (and all 13 `EXP_*_dsym`) passed duplicated item-level symmetric-pair `Δ_sym` vectors (`n=64/24/16`, `max |Δ_sym[a]−Δ_sym[b]| = 0.000e+00`) rather than collapsed pairs (`n=32/12/8`) to `sign_flip_pvalue` and `stratified_bootstrap_ci95_fams`, narrowing bootstrap CIs to `0.698–0.727×` (`~1/√2`); notably `EXP_oot_L12_base_dsym` (`+0.5854 nats`) has exact pair-level `p = 0.2114`. Also, `sign_flip_pvalue` is two-sided, so strongly negative `H1`/`H2`/`H4` were marked `holm_p_lt_0_05: true` despite directional `>` Holm `p = 1.0`. (`H1`/`H4` use non-duplicated `gold_target_logp`, though within-pair correlated.)
>
> **Preservation & fix commit:** The original `bench/causal_relay_20_report.json` (`sig=f6ae738958d3accd`, SHA-256 `1b224f43a59b07bab1beba394c88641a89500d62ab258b5a7d44b44289af484d`) is **preserved untouched** as the raw record of the pre-registered run; `L12_kl2` is completely invalid as a test of strong-KL regularization and is explicitly discounted (do **not** reuse `sig=f6ae738958d3accd` checkpoints). A corrected script was committed at [`f59c6cf`](https://github.com/song-nguyet/song-nguyet.github.io/commit/f59c6cf) (`sig=2dc69e0a3e552eb8`): `kl_beta=0.85` (`0.15·CE + 0.85·KL`, enforced by `0.0 <= kl_b <= 1.0` guard at lines `453–457`), aligned gentler LR `0.004 → 0.0005` (line `136`), pair-level exact/MC sign-flip tests (`pair_level_summary`), `_load_font` fallback, `GATE_CLAMP`/`LOG_S_CLAMP` clipping in `freeze_lora` (lines `521–522`), and JSON-first report save (lines `712–719`). `f59c6cf` has **not** yet been executed.

## 2. Clean mechanistic result (`L12_base` trajectory + `L12_cal2` 2-param control)

| Arm / Snapshot | Params | `||ΔW||_F` | `v2` T1 / T5 | `v2` Bin% | `v2` `logP` | `v2` `Δ_sym` | `ALT>TGT` (`ΔlogP`) | `OOT` T1 / T5 | `OOT` Bin% | `OOT` `logP` | `OOT` `Δ_sym` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L12_base`** (`ep8`) | `14,338` | `1.907` | **`63.44% / 85.94%`** | **`81.88%`** | **`−2.162`** | **`+4.022`** | **`27.50%`** (`−0.80`) | `0.00% / 6.67%` | **`55.00%`** | **`−6.044`** | **`+0.585`** |
| `L12_base_ep4` | `14,338` | `1.708` | `56.56% / 80.94%` | `79.06%` | `−2.486` | `+3.676` | `36.25%` (`−0.03`) | `0.00% / 4.17%` | `51.67%` | `−6.211` | `+0.443` |
| `L12_base_ep2` | `14,338` | `1.006` | `20.62% / 45.94%` | `70.62%` | `−4.506` | `+2.274` | `71.25%` (`+1.28`) | `0.00% / 0.00%` | `50.00%` | `−8.031` | `−0.099` |
| `L12_cal2` (`g, log_s`) | `2` | `0.000` | `0.00% / 0.00%` | `51.88%` | `−10.114` | `+0.087` | `56.25%` (`+0.21`) | `0.00% / 0.00%` | `45.83%` | `−9.574` | `−0.079` |
| `nosnd_L12` | `0` | `0.000` | `0.00% / 0.00%` | `50.00%` | `−10.879` | `0.000` | — | `0.00% / 0.00%` | `50.00%` | `−9.800` | `0.000` |
| *`L12_kl2` (`kl_beta=2.00`, `lr 0.02`)* | `14,338` | `6.149` | `0.00% / 0.00%` | `33.75%` | `−32.567` | `−6.682` | `13.75%` (`−3.93`) | `0.00% / 0.00%` | `34.17%` | `−20.850` | `−1.809` |
| *`L12_kl2_ep4` (CE inv. + LR bug)* | `14,338` | `5.690` | `0.00% / 0.00%` | `35.31%` | `−25.261` | `−3.051` | `30.00%` (`−2.02`) | `0.00% / 0.00%` | `36.67%` | `−17.757` | `−1.096` |

## 3. What `C43` actually teaches us

1. **Exact fresh-seed replication of `C42` `L12`:** `L12_base` reproduces `C42` tightly (`v2 63.44/85.94%`, `bin 81.88%`, `ctx_anc +0.803`, `neg_pol +0.557`, `ALT>T 27.50%`; `OOT 0.00/6.67%`, `−6.044 logP`, `OOT neg_pol +0.392`, `OOT role_binding −0.955`).
2. **Early stopping does *not* rescue `OOT` at `L12`:** `L12_base_ep2` (`||ΔW||_F=1.006`) scores **`0.00%/0.00%` `OOT` (`−8.031 logP`, `Δ_sym −0.099`)** while leaving `ALT>TGT` at `71.25%`. Both the copy-head cure (`ALT>T: 71% → 36% → 28%`, `ctx_anc: −1.282 → +0.026 → +0.803`) **and** `OOT` logP (`−8.03 → −6.21 → −6.04`) improve monotonically with training up to `||ΔW||_F ≈ 1.91`.
3. **Why `L12` struggles on `OOT`:** Centering `Q12` removes the mean offset needed by `L12`'s `15.8`-norm manifold (`L12_cal2`, `2` scalar params, `||ΔW||_F=0.000`, collapses to `−10.114 v2 / −9.574 OOT` vs `C42` un-centered `raw_L12` `−6.851 / 68.75% bin`). The `14,338`p LoRA must therefore learn a large `||ΔW||_F ≈ 1.9` rotation from just `64` in-template rows — enough to cure `v2` copy-head bias and lift `OOT neg_pol` (`+0.392`), but not enough to preserve fluent `OOT` token generation (`T1 0.00%`).

*Note on ledger numbering:* a parallel session committed a separate unexecuted draft `bench/PREREG_C43_DRAFT.md` in `70081e2` (later renamed to collision-proof `DRAFT-K4-BUDGET` / `DRAFT-DIR-MAP` slugs in `eb46556`/`2d27dc9`); that draft is distinct from this executed `C43` (`CAUSAL-RELAY-20`) study.

*Provenance:* pre-registered `540d07a` (`sig=f6ae738958d3accd`, `runtime_seconds=3689.12`, 0 restarts; raw `bench/causal_relay_20_report.json` preserved untouched). Fix commit (unrun): `f59c6cf` (`sig=2dc69e0a3e552eb8`, `kl_beta=0.85`, `lr=0.004→0.0005`). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C43`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
