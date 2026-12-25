# Note #23 — `CAUSAL-RELAY-20` (`C43`, run `540d07a` / `sig=f6ae7389`): `L12_base` replication, 2-param `cal2` collapse, and disclosed `kl_beta=2.0` CE sign-inversion bug (fixed in `f59c6cf`, rerun pending)

*2026-12-25 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`540d07a`](https://github.com/song-nguyet/song-nguyet.github.io/commit/540d07a) (`sig=f6ae738958d3accd`, **10/10** steepest-direction gradient checks `2.04e-4`–`6.56e-3`, zero new HF downloads, zero new extractions). Parallel commit [`f59c6cf`](https://github.com/song-nguyet/song-nguyet.github.io/commit/f59c6cf) subsequently caught a **pre-registration bug in `L12_kl2`** (`kl_beta=2.00` inside `(1 - kl_beta)*CE + kl_beta*KL` inverted CE to **`-1.0*CE + 2.0*KL`**, gradient ascent on CE, paired with `lr=0.02→0.002`, `3.3×` above `L12_base`'s `0.006→0.001`) and patched `bench/run_causal_relay20_reg_l12.py` to `kl_beta=0.85, wd=0.20, lr=0.004→0.0005` (`sig=2dc69e0a3e552eb8`). Below we preserve the raw `540d07a` run verbatim; **a clean rerun at `sig=2dc69e0a3e552eb8` is pending.**

![CAUSAL-RELAY-20 (540d07a, superseded L12_kl2)](../assets/causal_relay_20_reg_l12.png)

## 1. Pre-registered confirmatory results (`540d07a` / `f6ae7389`, **`1/4` mechanical PASS — scientifically `0/3` improvements**)

- **H1 (`logP_OOT(L12_kl2 − L12_base) > 1.50`, `n=24`): FAIL** — **`−14.8054 nats`** (`t [−17.2537, −12.3570]`, `boot [−15.8069, −13.7619]`, **`0/5`**, Holm `p=0.00020`).
- **H2 (`Δ_sym_OOT(L12_kl2 − L12_base) > 0.25`, `n=24`): FAIL** — **`−2.3940 nats`** (`t [−3.6226, −1.1654]`, `boot [−2.8581, −1.9363]`, **`0/5`**, Holm `p=0.00050`).
- **H3 (`Δ_sym_anc(L12_kl2) > 0.20`, `n=16`): mechanical PASS — REJECTED as CE-sign-inversion artifact** — **`+3.9261 nats`** (`t [+1.0956, +6.7566]`, `boot [+3.5468, +4.2841]`, `5/5`, Holm `p=0.00020`). Gradient ascent on CE collapsed logits (`v2 logP −32.567`, `bin 33.75%`, `role_binding −18.915`, `update_overwrite −11.652`).
- **H4 (`logP_OOT(L12_cal2 − L12_base) > 1.50`, `n=24`): FAIL** — **`−3.5298 nats`** (`t [−3.9814, −3.0781]`, `boot [−3.9825, −3.0687]`, **`0/5`**, Holm `p=0.00020`).

## 2. Valid bug-free arms (`L12_base` `kl=0.50` + `L12_cal2` `2p` `kl=0.50`) vs superseded `L12_kl2`

| Arm / Snapshot | Params | `||ΔW||_F` | `v2` T1 / T5 | `v2` Bin% | `v2` `logP` | `v2` `Δ_sym` | `ALT>TGT` (`ΔlogP`) | `OOT` T1 / T5 | `OOT` Bin% | `OOT` `logP` | `OOT` `Δ_sym` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L12_base`** (`ep8`, valid) | `14,338` | `1.907` | **`63.44% / 85.94%`** | **`81.88%`** | **`−2.162`** | **`+4.022`** | **`27.50%`** (`−0.80`) | `0.00% / 6.67%` | **`55.00%`** | **`−6.044`** | **`+0.585`** |
| `L12_base_ep4` (valid) | `14,338` | `1.708` | `56.56% / 80.94%` | `79.06%` | `−2.486` | `+3.676` | `36.25%` (`−0.03`) | `0.00% / 4.17%` | `51.67%` | `−6.211` | `+0.443` |
| `L12_base_ep2` (valid) | `14,338` | `1.006` | `20.62% / 45.94%` | `70.62%` | `−4.506` | `+2.274` | `71.25%` (`+1.28`) | `0.00% / 0.00%` | `50.00%` | `−8.031` | `−0.099` |
| `L12_cal2` (`2p`, valid) | `2` | `0.000` | `0.00% / 0.00%` | `51.88%` | `−10.114` | `+0.087` | `56.25%` (`+0.21`) | `0.00% / 0.00%` | `45.83%` | `−9.574` | `−0.079` |
| `nosnd_L12` (valid) | `0` | `0.000` | `0.00% / 0.00%` | `50.00%` | `−10.879` | `0.000` | — | `0.00% / 0.00%` | `50.00%` | `−9.800` | `0.000` |
| *`L12_kl2` (`540d07a` CE bug)* | `14,338` | `6.149` | `0.00% / 0.00%` | `33.75%` | `−32.567` | `−6.682` | `13.75%` (`−3.93`) | `0.00% / 0.00%` | `34.17%` | `−20.850` | `−1.809` |
| *`L12_kl2_ep4` (CE bug)* | `14,338` | `5.690` | `0.00% / 0.00%` | `35.31%` | `−25.261` | `−3.051` | `30.00%` (`−2.02`) | `0.00% / 0.00%` | `36.67%` | `−17.757` | `−1.096` |

## 3. What remains valid today (before the `f59c6cf` rerun)

1. **Exact fresh-seed replication of `C42` `L12`:** `L12_base` (`kl=0.50, lr=0.006→0.001`) reproduces `C42` tightly (`v2 63.44/85.94%`, `bin 81.88%`, `ctx_anc +0.803`, `neg_pol +0.557`, `ALT>T 27.50%`; `OOT 0.00/6.67%`, `−6.044 logP`, `OOT neg_pol +0.392`, `OOT role_passive −0.955`).
2. **Early stopping (`ep2`) does *not* rescue `OOT` at `L12`:** `L12_base_ep2` (`||ΔW||_F=1.006`) scores **`0.00%/0.00%` `OOT` (`−8.031 logP`, `Δ_sym −0.099`)** while leaving `ALT>TGT` at `71.25%`. Both copy-head cure and `OOT` logP climb monotonically with training up to `||ΔW||_F ≈ 1.91`.
3. **2-parameter `cal2` collapses:** Centering `Q12` removes the mean offset needed by `L12`'s `15.8`-norm manifold (`L12_cal2`, `||ΔW||_F=0.000`, `−10.114 v2 / −9.574 OOT`), forcing the `14,338`p LoRA to learn a large `||ΔW||_F ≈ 1.9` rotation from just `64` rows.
4. **Still untested:** proper strong-KL regularization (`kl_beta=0.85, wd=0.20, lr=0.004→0.0005`, patched in [`f59c6cf`](https://github.com/song-nguyet/song-nguyet.github.io/commit/f59c6cf), `sig=2dc69e0a3e552eb8`).

*Note on ledger numbering:* a parallel session committed a separate unexecuted draft `bench/PREREG_C43_DRAFT.md` in `70081e2`; that draft is distinct from this executed `C43` (`CAUSAL-RELAY-20`) study.

*Provenance:* run `540d07a` (`sig=f6ae738958d3accd`, `runtime_seconds=3689.12`, 0 restarts); fixed script at `f59c6cf` (`sig=2dc69e0a3e552eb8`, rerun pending). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C43`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
