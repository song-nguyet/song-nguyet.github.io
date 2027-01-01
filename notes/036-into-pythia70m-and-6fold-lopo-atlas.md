# Note #36 — `CAUSAL-RELAY-33` (`C56`): First Causal Stitching **INTO** `Pythia-70M` (`GPT-NeoX`, Completing `6/6` Directed 3-Family Pairs) & 6-Fold LOPO Mechanistic Relay Atlas — **`3/4` PASS**, Depth × Geometry Crossover inside `GPT-NeoX`, and `ρ = +0.424` (`34.0×` SNR Amplification)

*2026-12-31 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

> **Honesty & parity disclosure:** **`pytorch_reference_parity_verified: false`** locally (PyTorch/Transformers/Safetensors are not installed on Android Termux; pinned manifest [`bench/dev/pythia70m_checkpoint_manifest.json`](../bench/dev/pythia70m_checkpoint_manifest.json) + one-command clean-room host verifier [`repro/run_pythia70m_parity_cleanroom.sh`](../repro/run_pythia70m_parity_cleanroom.sh)). Author-run, self-reported; external independent reproductions: **0**.

Pre-registered at [`3eb26b5`](https://github.com/song-nguyet/song-nguyet.github.io/commit/3eb26b5) + pre-eval kwargs/gradcheck commits [`f757d45`](https://github.com/song-nguyet/song-nguyet.github.io/commit/f757d45), [`0f26c0c`](https://github.com/song-nguyet/song-nguyet.github.io/commit/0f26c0c), and [`ad6ae90`](https://github.com/song-nguyet/song-nguyet.github.io/commit/ad6ae90) (all committed & pushed **before** training/eval; **zero** post-eval edits; executed & `HEAD` `sig=5010c5d4d991f01d`; **40/40** double-precision FD gradient checks `7.0e-6`–`3.661e-3 < 0.01`).

![CAUSAL-RELAY-33](../assets/causal_relay_33_into_pythia_and_lopo_atlas.png)

## 1. Part A — First causal latent stitching INTO a parallel-residual `GPT-NeoX` receiver (`6/6` directed 3-family pairs complete)

Prior studies `C50` and `C52` used `EleutherAI/pythia-70m` (`GPT-NeoX`, 6L, 512-D, LayerNorm, parallel attention + GELU-MLP residual `h + attn(LN₁(h)) + mlp(LN₂(h))`, 25% partial RoPE `16/64`, untied `embed_out`) strictly as a **sender**, leaving `2/6` directed pairs (`Qwen2 → GPT-NeoX`, `Llama → GPT-NeoX`) untested because analytical backpropagation through parallel-residual `GPT-NeoX` layers had not yet been derived.

`C56` derives and double-precision-verifies (`40/40` checks `7e-6`–`3.66e-3`) exact analytical backpropagation through `Pythia-70M` layers `L{2,4}..L5` (`dst_norms = {L2: 10.5122, L4: 12.9944}`), fits leak-free byte-span neutral maps (`relay-neutral-align-v1`) **into** `Pythia-70M` (`S18→P2`: `orth R² +0.0605, ridge +0.6913`; `Q12→P2`: `orth +0.0208, ridge +0.6666`; `S18→P4`: **`orth −0.3062, ridge +0.9152`**; `Q12→P4`: **`orth −0.3350, ridge +0.9059`**), applies train-only `med‖XW‖ = 1.0000` (`S18_ridge_P2: 0.047 → 1.0000`, `S18_ridge_P4: 0.098 → 1.0000`), and trains 8 prospective cells (`{Q12, S18} × {W_ridge, W_orth} × Pythia L{2, 4}`, `11,266`p / `8,706`p, **5 fresh seeds `36101..36105`**, evaluated on all `31` single-token `v2` pairs / `62` items + `12` `OOT` pairs / `24` items).

### Confirmatory hypotheses (`3/4` PASS)

- **H1 (`v2 Δ_sym(Q12_ridge_P4) > +0.20`, `31` pairs): PASS** — **`+0.5766 nats`** (`t [+0.4825, +0.6708]`, `pair boot [+0.3289, +0.8286]`, **`5/5`**, `pair Holm p = 0.01300`; `neg +0.127, role +1.738, upd +1.134, ctx_anc −0.874`).
- **H2 (`v2 Δ_sym(S18_ridge_P4) > +0.15`, `31` pairs): PASS** — **`+0.6337 nats`** (`t [+0.6227, +0.6447]`, `pair boot [+0.4653, +0.8037]`, **`5/5`**, `pair Holm p = 0.00045`; `neg +0.055, role +1.657, upd +0.866, ctx_anc −0.141`).
- **H3 (`v2 logP(Q12_ridge_P4 − nosnd_P4) > +0.50`, `31` pairs): PASS** — **`+3.4973 nats`** (`t [+3.3952, +3.5995]`, `pair boot [+3.0734, +3.9507]`, **`5/5`**, `pair Holm p = 0.00020`, `4/4` families `+1.97..+4.80`).
- **H4 (`6-fold LOPO MAE(M_atlas_lin) − MAE(M_mech) > +0.05` across `30` 3-family cells): FAIL (`holm_p_lt_0_05`, `bootstrap_ci_above_zero`, `min_5_of_6_positive_folds`; not relaxed!)** — **`+0.0676 nats`** (`MAE 0.5820 → 0.5144`, `0.6042` const; `boot95 [−0.100, +0.231]`, `16/30` cells, `4/6` folds, `pair Holm p = 0.21609`; Spearman rank correlation jumps **`+0.1666 → +0.4242`**, `boot95 [+0.078, +0.677]`, and `−0.1598 → +0.4242` vs `0`-param `DRAFT-RELAY-ATLAS`!).

### Unexpected Depth × Geometry Crossover inside `Pythia-70M` (`5-seed` mean)

| Arm (`→ Pythia-70M`) | Neutral `R²` | `v2 T1 / T5` | `v2 Bin%` | `v2 logP` | `v2 Δ_sym` | `OOT T1 / T5` | `OOT Bin%` | `OOT Δ_sym` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pythia-70M B0` plain text | — | `1.61 / 19.35%` | `56.45%` | `−5.710` | — | `0.00 / 12.50%` | `54.17%` | — |
| `Q12_ridge_P4` (`2L` left) | `+0.9059` | `3.23 / 12.26%` | `60.32%` | `−6.437` | `+0.577` | `3.33 / 5.83%` | `55.00%` | `+0.007` |
| **`Q12_orth_P4`** (`2L` left) | **`−0.3350`** | **`8.06 / 19.68%`** (`5× B0`) | **`63.55%`** | **`−5.673`** | **`+0.840`** | **`12.50 / 16.67%`** | **`58.33%`** | **`+0.601`** |
| **`Q12_ridge_P2`** (`4L` left) | `+0.6666` | `1.29 / 9.35%` | `54.84%` | `−6.161` | **`+0.633`** | `0.00 / 3.33%` | `53.33%` | `+0.091` |
| `Q12_orth_P2` (`4L` left) | `+0.0208` | `2.58 / 3.87%` | `50.65%` | `−7.311` | `+0.129` | `4.17 / 4.17%` | `50.83%` | `+0.143` |
| `S18_ridge_P4` (`2L` left) | `+0.9152` | `1.61 / 7.42%` | `60.00%` | `−6.985` | `+0.634` | `0.00 / 0.83%` | `60.00%` | `+0.281` |
| **`S18_orth_P4`** (`2L` left) | **`−0.3062`** | **`8.06 / 25.16%`** (`5× B0`) | **`68.39%`** (`71.0%` pk) | `−5.259` | **`+1.010`** | **`7.50 / 18.33%`** | **`62.50%`** | **`+0.786`** |
| **`S18_ridge_P2`** (`4L` left) | `+0.6913` | **`6.45 / 28.71%`** (`33.9%` pk) | **`64.19%`** | **`−4.880`** (`+0.83 > B0`) | **`+1.083`** | `0.83 / 20.00%` | `55.00%` | **`+0.401`** |
| `S18_orth_P2` (`4L` left) | `+0.0605` | `1.61 / 3.87%` | `50.65%` | `−7.557` | `+0.064` | `0.83 / 5.00%` | `50.00%` | `+0.078` |
| `nosnd_P4` / `nosnd_P2` | — | `1.61 / 1.61%` | `50.00%` | `−9.935 / −9.800` | `0.000` | `0.00 / 0.00%` | `50.00%` | `0.000` |

**Mechanistic discovery — Depth × Anisotropy Crossover inside `GPT-NeoX`:**
1. **Weak-to-Weak & Strong-to-Weak receiver super-ceiling (`5×` `Pythia-70M B0` Top-1, `+11.9 pts` binary, `+0.83 nats` `logP`):** Injecting mid-layer `SmolLM2-135M L18` or `Qwen2.5-0.5B L12` latents into `Pythia-70M` lifts `Pythia-70M` **above its own plain-English `B0` ceiling** across every metric (`S18_orth_P4`: `8.06% T1, 68.39% v2 bin, 62.50% OOT bin` vs `B0` `1.61% T1, 56.45% v2 bin, 54.17% OOT bin`; `S18_ridge_P2`: `28.71% T5, −4.880 logP` vs `B0` `19.35% T5, −5.710 logP`).
2. **Exact `2×2` `{P2, P4} × {W_orth, W_ridge}` crossover (`R² = +0.915` loses by `−1.726 nats logP` to `R² = −0.306` at `P4`, then wins by `+2.677 nats logP` at `P2`!):**
   - At **`P4` (`2L` left)**, `Pythia-70M`'s residual stream is dominated by a single low-rank anisotropic common mode (`>90%` variance: `W_ridge` achieves `R² = +0.906..+0.915` while shrinking `raw med‖XW‖` to `0.098`, collapsing semantic rank when only `2` layers remain). Isometric `W_orth` (`R² = −0.335..−0.306`) preserves full directional rank into `LayerNorm`, beating `W_ridge` by **`+0.765` (`Q12→P4`, `5/5`) and `+1.726 nats logP` (`S18→P4`, `5/5`)** and lifting `OOT Δ_sym` `+0.007 → +0.601` (`Q12`) and `+0.281 → +0.786` (`S18`).
   - At **`P2` (`4L` left)**, `4` remaining parallel-residual blocks require on-manifold entry: `W_orth` (`R² = +0.02..+0.06`) collapses to `+0.064..+0.129 Δ_sym` (`50.6%` bin), whereas `W_ridge` (`R² = +0.667..+0.691`) surges to **`+1.083 Δ_sym / −4.880 logP` (`S18_ridge_P2`)** and **`+0.633 Δ_sym` (`Q12_ridge_P2`)**!

## 2. Part B — Complete `6/6` Directed 3-Family 6-Fold LOPO Mechanistic Atlas (`30` cells)

Combining all `22` protocol-homogeneous 5-seed cells from `S→Q`, `Q→S`, `P→Q`, `P→S` with the `8` prospective `Q→P`, `S→P` cells gives a complete **`30`-cell, `6`-directed-pair 3-family matrix** evaluated under **strict Leave-One-Directed-Pair-Out (LOPO)** (zero shared architecture pair between train and test folds; zero held-out leakage — `M_mech` uses ONLY neutral-corpus `R²`, `v2` **train-split-only** `B0_train` margins `{'pythia70m': 0.415, 'qwen25_05b': 1.872, 'smollm2_135m': 2.100}`, and relative depth):
1. **Why `DRAFT-RELAY-ATLAS` (`0`-param) had `ρ = −0.160` (`34.0×` causal SNR amplification):** Zero-shot geometric projection has `max|Δ_sym| = 0.0708` (`SD = 0.0225`), buried in pair-sampling noise; rank-8 adaptation amplifies causal signal range **`33.98×`** (`max|Δ_sym| = 2.4049`, `SD = 0.6282`).
2. **Out-of-pair ranking works (`ρ_mech = +0.4242`, `boot95 [+0.078, +0.677]`), while `H4` MAE fails honestly (`+0.0676`, `Holm p = 0.216`):** `M_mech` reduces 6-fold LOPO MAE on **`4/6` unseen family pairs** (`S→Q: 0.799→0.665`, `P→Q: 0.605→0.506`, `P→S: 0.618→0.456`, **`Q→P*: 0.307→0.181`**) and lifts prospective `→Pythia` Spearman `ρ` from `+0.095` to **`+0.381`**, failing `H4` specifically on `S→P*` (`0.349→0.506`) because additive `neutral_r2_clipped` could not anticipate the `P4` `R² = +0.915 vs −0.306` rank-collapse crossover discovered above!

*Provenance:* pre-registered `3eb26b5` + pre-eval `f757d45`/`0f26c0c`/`ad6ae90` (`sig=5010c5d4d991f01d`, zero post-eval edits, `runtime_seconds=2114.04`). Report `bench/causal_relay_33_report.json` (`daed901dd0f63a409b51a0bc50d4dbb8768714f331b4f11a1ca1e60ab23668c9`) · figure `assets/causal_relay_33_into_pythia_and_lopo_atlas.png` (`d615c2c2a994b04aee2ab5311b5edfbd95e17ffd2e1d25128b112c93f0bbf9b1`) · runner SHA-256 `7acb9b36fbc03a52d066fbfda1a99b244e38bca517440bebb1fceba2e815e6b0` · clean-room parity runner `repro/run_pythia70m_parity_cleanroom.sh`. Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C56`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
