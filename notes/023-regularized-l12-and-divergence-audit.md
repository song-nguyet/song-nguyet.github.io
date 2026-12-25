# Note #23 — `CAUSAL-RELAY-20` (`C43`, clean `f59c6cf` rerun / `sig=2dc69e0a`): Regularization slides `L12` backward along one 1-D `||ΔW||_F` curve (`0/4` PASS)

*2026-12-25 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered originally at [`540d07a`](https://github.com/song-nguyet/song-nguyet.github.io/commit/540d07a) (`sig=f6ae738958d3accd`, superseded in git history at [`66344f3`](https://github.com/song-nguyet/song-nguyet.github.io/commit/66344f3)), then patched in [`f59c6cf`](https://github.com/song-nguyet/song-nguyet.github.io/commit/f59c6cf) (`sig=2dc69e0a3e552eb8`) after catching a `kl_beta=2.00` CE sign-inversion bug in `L12_kl2` (`(1 - kl_beta)*CE + kl_beta*KL` → **`-1.0*CE + 2.0*KL`** + `lr=0.02→0.002`). The clean rerun at `f59c6cf` uses `kl_beta=0.85, wd=0.20, lr=0.004→0.0005` for `L12_kl2` (all **10/10** steepest-direction gradient checks `2.04e-4`–`6.56e-3`, zero new HF downloads, zero new extractions, 5 fresh seeds `23101..23105`).

![CAUSAL-RELAY-20 (clean f59c6cf rerun, sig=2dc69e0a)](../assets/causal_relay_20_reg_l12.png)

## 1. Pre-registered confirmatory results (`f59c6cf` / `2dc69e0a` — **`0/4` PASS**, `0/5` seeds on every hypothesis)

All four hypotheses fail **all five** pre-registered criteria (directional pair-level exact sign-flip `2^12` / `2^8` Holm *p* = `1.00000`; legacy item-level 2-sided Holm *p* shown strictly for traceability because reversed effects can look `< 0.05` two-sided):

- **H1 (`logP_OOT(L12_kl2 − L12_base) > 1.50`, `n=24` / `12` pairs): FAIL** — **`−2.1123 nats`** (`t [−2.6391, −1.5855]`, `pair boot [−2.4318, −1.7787]`, `0/5`, `ext=4096/4096`, `pair raw p=1.00000`, `pair Holm p=1.00000`, legacy item Holm `p=0.00020`).
- **H2 (`Δ_sym_OOT(L12_kl2 − L12_base) > 0.25`, `n=24` / `12` pairs): FAIL** — **`−0.5928 nats`** (`t [−0.9367, −0.2488]`, `pair boot [−0.8154, −0.3762]`, `0/5`, `ext=4024/4096`, `pair raw p=0.98242`, `pair Holm p=1.00000`, legacy item Holm `p=0.00470`).
- **H3 (`Δ_sym_anc(L12_kl2) > 0.20`, `n=16` / `8` pairs): FAIL** — **`−0.7850 nats`** (`t [−0.9102, −0.6598]`, `pair boot [−1.6826, +0.0452]`, `0/5`, `ext=239/256`, `pair raw p=0.93359`, `pair Holm p=1.00000`, legacy item Holm `p=0.02875`).
- **H4 (`logP_OOT(L12_cal2 − L12_base) > 1.50`, `n=24` / `12` pairs): FAIL** — **`−3.5298 nats`** (`t [−3.9814, −3.0781]`, `pair boot [−4.0299, −3.0318]`, `0/5`, `ext=4096/4096`, `pair raw p=1.00000`, `pair Holm p=1.00000`, legacy item Holm `p=0.00020`).

## 2. Clean 1-D `||ΔW||_F` curve at `Qwen2.5 L12` (5-seed means)

Ordered by Frobenius update norm `||ΔW||_F`, **every** regularization lever moves `L12` backward along a single monotonic curve:

| Arm / Snapshot | Params | `||ΔW||_F` | `v2` T1 / T5 | `v2` Bin% | `v2` `logP` | `v2` `Δ_sym` | `ALT>TGT` (`ΔlogP`) | `OOT` T1 / T5 | `OOT` Bin% | `OOT` `logP` | `OOT` `Δ_sym` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L12_base`** (`ep8`, `kl=0.50`) | `14,338` | `1.907` | **`63.44% / 85.94%`** | **`81.88%`** | **`−2.162`** | **`+4.022`** | **`27.50%`** (`−0.80`) | `0.00% / 6.67%` | **`55.00%`** | **`−6.044`** | **`+0.585`** |
| `L12_base_ep4` (`kl=0.50`) | `14,338` | `1.708` | `56.56% / 80.94%` | `79.06%` | `−2.486` | `+3.676` | `36.25%` (`−0.03`) | `0.00% / 4.17%` | `51.67%` | `−6.211` | `+0.443` |
| **`L12_kl2`** (`ep8`, `kl=0.85, wd=0.20`) | `14,338` | `1.116` | `13.44% / 42.19%` | `72.50%` | `−4.485` | `+2.965` | `61.25%` (`+0.79`) | `0.00% / 0.00%` | `45.00%` | `−8.157` | `−0.007` |
| `L12_base_ep2` (`kl=0.50`) | `14,338` | `1.006` | `20.62% / 45.94%` | `70.62%` | `−4.506` | `+2.274` | `71.25%` (`+1.28`) | `0.00% / 0.00%` | `50.00%` | `−8.031` | `−0.099` |
| `L12_kl2_ep4` (`kl=0.85, wd=0.20`) | `14,338` | `0.924` | `9.38% / 31.88%` | `71.56%` | `−5.124` | `+2.594` | `66.25%` (`+0.99`) | `0.00% / 0.00%` | `44.17%` | `−8.452` | `−0.116` |
| `L12_cal2` (`2p`, `kl=0.50`) | `2` | `0.000` | `0.00% / 0.00%` | `51.88%` | `−10.114` | `+0.087` | `56.25%` (`+0.21`) | `0.00% / 0.00%` | `45.83%` | `−9.574` | `−0.079` |
| `nosnd_L12` (`0p`) | `0` | `0.000` | `0.00% / 0.00%` | `50.00%` | `−10.879` | `0.000` | — | `0.00% / 0.00%` | `50.00%` | `−9.800` | `0.000` |

## 3. Core scientific takeaway

1. **Neither early stopping, strong KL+WD, nor 2-parameter calibration rescues `L12` `OOT` generation.** `L12_kl2` (`kl_beta=0.85, wd=0.20, lr=0.004→0.0005`, `||ΔW||_F=1.116`) lands almost identically on `L12_base_ep2` (`||ΔW||_F=1.006`): `OOT 0.00%/0.00%`, `−8.157` vs `−8.031 logP`, `Δ_sym −0.007` vs `−0.099`, and `ALT>TGT 61.25%` vs `71.25%`.
2. **Exact `C42` replication & 2-param collapse.** `L12_base` reproduces `C42` `same_L12` (`v2 63.44/85.94%`, `bin 81.88%`, `ctx_anc +0.803`, `neg +0.557`, `ALT>T 27.50%`; `OOT 0.00/6.67%`, `−6.044 logP`, `OOT role_passive −0.955`, `OOT neg +0.392`), while `L12_cal2` collapses (`−10.114 / −9.574 logP`) because centering `Q12` strips the mean offset needed by `L12`'s `15.8`-norm manifold.
3. **Only changing insertion depth jumps off the curve.** Compare `C42`'s `L16` (`8L`: `OOT 45.0%/75.8%`, `−2.933 logP`, `ALT>T 66.25%`) — motivating **`C45`** (cross-family `SmolLM2 L18 → Qwen2.5 L16` sweet-spot ladder).

## 4. Disclosed history & post-training aggregation fix

- **Superseded run (`540d07a` / `sig=f6ae738958d3accd`, preserved in commit `66344f3`):** `L12_kl2` had `kl_beta=2.00` (CE sign inversion **`−1.0*CE + 2.0*KL`** + `lr=0.02→0.002`), yielding `H1 −14.8054, H2 −2.3940, H3 +3.9261` (divergence artifact, rejected), `H4 −3.5298`. Old report SHA-256 `1b224f43a59b07bab1beba394c88641a89500d62ab258b5a7d44b44289af484d`, old figure `067b8059ec1ba781f1089c640e8c07ef433658302e63b2336c6b2a80fb161591` (archived in `$TMPDIR/causal_relay_20_f6ae7389_superseded/`).
- **Post-training aggregation bugfix (zero training/math/seed/threshold change):** After all 15/15 `f59c6cf` checkpoints completed (`ckpt_run_signature=2dc69e0a3e552eb8`), aggregation crashed at `bench/run_causal_relay20_reg_l12.py:661` because `pair_level_summary` called `collapse_symmetric_pairs` on already-collapsed pair averages for non-symmetric `H1`/`H4` `logP` contrasts. Fixed by duplicating each collapsed pair average into `pair_level_summary` with `assert pl["n_pairs"] == len(pvals)` (exact `n=12` `2^12` sign-flip & stratified pair bootstrap), plus Panel 2/3 chart label-offset polish. Resumed via `--resume-sig 2dc69e0a3e552eb8` (`runtime_seconds=96.42` for grad checks + `nosnd_L12` + aggregation/chart; committed script `compute_run_signature()=25376c458a924d32`). Note: the diagnostic `--check-grads` loop keeps `chk_lbl="kl20"` (`beta=2.0`) purely as an analytical finite-difference test.
- *Ledger numbering note:* separate unexecuted draft `bench/PREREG_C43_DRAFT.md` (commit `70081e2`) is distinct from this executed `C43` (`CAUSAL-RELAY-20`) study.

*Provenance:* report `bench/causal_relay_20_report.json` (`5ef808eaafa28bb93f4e71c3b399d3c2bd1506792eb3bd9c2c4308b5f68ce01b`) · figure `assets/causal_relay_20_reg_l12.png` (`edff552d199176085bbdcfdf3b1802db1d8a3f06b8fae63eb546b07a725e7334`). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C43`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
