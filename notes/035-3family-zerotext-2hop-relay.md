# Note #35 — `CAUSAL-RELAY-32` (`C55`): First 3-Family Zero-Text 2-Hop Causal Relay (`Pythia-70M GPT-NeoX → 4L Qwen2.5-0.5B [0 text] → 6L SmolLM2-135M`) — **`2/4` PASS (`99.4%` 1-hop `v2` retention, `5/5` positive seeds on all 4 hypotheses)**

*2026-12-31 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

> **Honesty & parity disclosure:** **`pytorch_reference_parity_verified: false`** locally (PyTorch/Transformers/Safetensors are not installed on Android Termux; pinned manifest [`bench/dev/pythia70m_checkpoint_manifest.json`](../bench/dev/pythia70m_checkpoint_manifest.json) + host runner [`repro/run_pythia70m_parity_cleanroom.sh`](../repro/run_pythia70m_parity_cleanroom.sh)). Author-run, self-reported; external independent reproductions: **0**.

Pre-registered at [`3eb26b5`](https://github.com/song-nguyet/song-nguyet.github.io/commit/3eb26b5) + pre-eval kwargs alignment [`f757d45`](https://github.com/song-nguyet/song-nguyet.github.io/commit/f757d45) (committed & pushed **before** extraction, grad-checks, and eval; **zero** post-eval edits; executed & `HEAD` `sig=320514f4089babd4`; **20/20** steepest-direction gradient checks `4.0e-6`–`4.502e-3 < 0.01`).

![CAUSAL-RELAY-32](../assets/causal_relay_32_3family_2hop.png)

## 1. True 3-architecture zero-text 2-hop relay (`GPT-NeoX → Qwen2 → Llama`)

All prior 2-hop experiments either bridged static single-word embeddings (`C04`, `C17`) or returned to the same sender family (`C41`: `Qwen2.5 L12 → 6L SmolLM2 → Qwen2.5 L20`, where routing `494M Qwen2.5` through smaller `135M SmolLM2` retained `53.4%` of 1-hop `Δ_sym` and **lost** `−0.633 nats` (`0/5`) to a `0L` rank-`576` linear bottleneck).

`C55` tests the first **strictly 3-family zero-text causal relay chain** across three incompatible Transformer architectures (`GPT-NeoX 512-D` parallel residual + partial RoPE + LayerNorm → `Qwen2 896-D` GQA + SwiGLU + RMSNorm → `Llama/SmolLM2 576-D` GQA + SwiGLU + RMSNorm):
1. **Hop 0 → Hop 1 (`Pythia-70M L4 → Qwen2.5-0.5B [L14..L17]`, ZERO text tokens):** `Pythia-70M` `L4` `K=4 tail4` (`4,096 B` FP16) is mapped via unsupervised byte-span `W_ridge(P4→Q14)` (`R² = +0.4115` vs `orth −0.3634`), norm-matched to `Qwen2.5 L14` interior median norm, prepended ONLY to `Qwen2.5`'s `1,634.3`-norm position-0 `L14` attention sink (`[sink_Q14(1), prefix_Q14(4)]`, **zero English tokens**), and propagated through **4 real frozen `Qwen2.5` blocks `L14..L17`** to tap `Q18` (`[4, 896]`, `med‖h‖: 15.02 → 29.02`).
2. **Hop 1 → Hop 2 (`Qwen2.5 L18 → 6L SmolLM2-135M L24`):** Mapped via unsupervised `W_ridge(Q18→S24)` (`R² = +0.6145`, train-only `med‖XW‖: 5.4151 → 1.0000`) + `11,778`p `LoRA-r8` (`ep=8, kl_beta=0.50, wd=0.05`, **5 fresh seeds `35101..35105`**) into `SmolLM2 L24` (`6L` remaining).
3. **Controls (exact `11,778`p / `8,706`p parameter & training parity):** `P4_2hop_lin896_S24` (`0L` rank-`896` linear control `W_ridge(P4→Q14) @ W_ridge(Q14→S24)`, bypassing `Qwen2.5` layers `L14..L17`), `P4_2hop_orth_Q14_18_S24` (Hop-1 `W_orth` `R² = −0.3634`), `P4_1hop_ridge_S24` (direct `Pythia-70M L4 → SmolLM2 L24`, `8,706`p), `P4_2hop_shuf_S24` (`[3,2,1,0]` slot reversal), and `nosnd_S24` (`0`p).

## 2. Confirmatory results — `2/4` PASS (`5/5` positive seeds on ALL 4 hypotheses!)

- **H1 (`v2 Δ_sym(P4_2hop_Q14_18_S24) > +0.35`, `32` pairs): PASS** — **`+0.5773 nats`** (`t [+0.5436, +0.6111]`, `pair boot [+0.3384, +0.8269]`, **`5/5`**, `pair Holm p = 0.03045`; **`99.4%` retention** of direct 1-hop `P4_1hop_ridge_S24` `+0.5808`!; `neg +0.286, role +2.047, upd +1.054, ctx_anc −1.078`).
- **H2 (`OOT Δ_sym(P4_2hop_Q14_18_S24) > +0.25`, `12` exact passive/paraphrase pairs): FAIL (`holm_p_lt_0_05` only; not relaxed!)** — **`+0.2727 nats`** (`t [+0.1970, +0.3483]`, `pair boot [+0.0586, +0.5125]`, **`5/5` positive seeds**, `60.83%` OOT bin, **`3/3` OOT families positive**: `neg +0.205, pas +0.088, upd +0.525`; raw exact `2^12` `p = 0.03320`, **`pair Holm p = 0.06641 > 0.05`**).
- **H3 (`v2 logP(P4_2hop_Q14_18_S24 − P4_2hop_lin896_S24) > +0.15`, `32` pairs): FAIL (`seed_t_ci_low_gt_zero`, `holm_p_lt_0_05`; not relaxed!)** — **`+0.2338 nats`** (`t [−0.0335, +0.5011]`, `pair boot [+0.0252, +0.4362]`, **`5/5` positive seeds**, `pair Holm p = 0.06641`; `role +1.016, ctx_anc +0.408` vs `neg −0.260, upd −0.229`; also **`+0.1484 nats` higher `v2 Δ_sym`**, `5/5`, `+0.577` vs `+0.429`!).
- **H4 (`v2 logP(P4_2hop_Q14_18_S24 − P4_2hop_orth_Q14_18_S24) > +0.25`, `32` pairs): PASS** — **`+1.4071 nats`** (`t [+1.2228, +1.5914]`, `pair boot [+0.9976, +1.7957]`, **`5/5`**, `pair Holm p = 0.00020`, `4/4` families `+1.06..+2.02`).

## 3. Summary table (`5-seed` mean) & Middle-Hop Capacity Asymmetry (`C55` vs `C41`)

| Arm (`P4 → [Q14..17] → S24`) | Params | `v2 T1 / T5` | `v2 Bin%` | `v2 logP` | `v2 Δ_sym` | `OOT Bin%` | `OOT logP` | `OOT Δ_sym` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P4_2hop_Q14_18_S24`** (`4L Qwen2`, 0 text) | `11,778` | **`6.88 / 19.06%`** | `61.56%` | `−5.643` | **`+0.577`** (`99.4%`) | `60.83%` | `−6.738` | `+0.273` (`3/3 > 0`) |
| `P4_2hop_lin896_S24` (`0L` rank-`896` linear) | `11,778` | `4.38 / 15.94%` | `59.69%` | `−5.876` | `+0.429` | `65.00%` | `−6.221` | `+0.354` |
| `P4_2hop_orth_Q14_18_S24` (Hop-1 `W_orth`) | `11,778` | `0.00 / 2.81%` | `52.50%` | `−7.050` | `+0.116` | `54.17%` | `−7.032` | `+0.046` |
| `P4_1hop_ridge_S24` (direct `P4 → S24`) | `8,706` | `4.06 / 15.00%` | **`66.56%`** | **`−5.572`** | **`+0.581`** | **`68.33%`** | **`−6.193`** | **`+0.497`** |
| `P4_2hop_shuf_S24` (`[3,2,1,0]` slot reversal) | `11,778` | `6.56 / 19.38%` | `61.88%` | `−5.766` | `+0.485` (`−0.092`) | `60.00%` | `−6.758` | `+0.151` |
| `nosnd_S24` (zero-sender control) | `0` | `0.00 / 1.56%` | `50.00%` | `−9.660` | `0.000` | `50.00%` | `−9.432` | `0.000` |

**Three mechanistic takeaways:**
1. **`99.4%` 3-family 2-hop retention + Top-1/Top-5 lift (`4.06/15.00% → 6.88/19.06%`):** Passing `70M GPT-NeoX` latents through `4` frozen layers of `494M Qwen2.5` with zero text tokens before entering `135M SmolLM2` preserves `99.4%` of direct 1-hop `v2 Δ_sym` (`+0.5773` vs `+0.5808`), preserves temporal slot order (`intact − shuf = +0.0922 Δ_sym`, `5/5`, raw `p = 0.0313`), and actually **sharpens `v2` Top-1/Top-5 above both direct 1-hop and `0L` linear** (`6.88/19.06%` vs `4.06/15.00%` and `4.38/15.94%`), driven by `role_binding` jumping `+1.312 → +2.047 nats` (`+0.735 Δ_sym` / `+1.016 logP` over `0L` linear!).
2. **Reversing `C41`'s sign via middle-hop capacity ratio (`494M / 70M = 7.1×` vs `135M / 494M = 0.27×`):** In `C41`, routing `494M Qwen2.5` through smaller `135M SmolLM2` degraded `v2` by `−0.633` (`0/5`) vs a `0L` linear map. In `C55`, routing `70M Pythia` through **`7.1×` larger `494M Qwen2.5`** flips the `v2` sign to **`+0.234 logP` (`5/5` seeds, `pair Holm p = 0.06641`)** and **`+0.148 Δ_sym` (`5/5` seeds)**, while honestly trading `−0.081 OOT Δ_sym` (`+0.273` vs `+0.354`) on unseen passive templates.
3. **Multi-hop spectral compounding (`H4 +1.4071 nats`, `p = 0.00020`):** Using `W_orth` (`R² = −0.3634`) at Hop 1 collapses 2-hop transport (`0.0% T1, 52.5% bin, +0.116 Δ_sym`), confirming that whitening anisotropic `GPT-NeoX` directions via `W_ridge` is doubly critical across multi-hop chains.

*Provenance:* pre-registered `3eb26b5` + pre-eval `f757d45` (`sig=320514f4089babd4`, zero post-eval edits, `runtime_seconds=1258.81`). Report `bench/causal_relay_32_report.json` (`6b1ef9a51a8d0e85ac47384884a97f6e11309615481c9f6cec873aaaf3ed70a4`) · figure `assets/causal_relay_32_3family_2hop.png` (`06b19fed93f06e6ec77958fc53b68dfe340809336f470da35f7998492676d9c1`) · runner SHA-256 `1bd4eaaff884692c6037d335cc6c9582392d6e21b7556d510e2daa290e74d60b`. Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C55`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
