# Note #30 — `CAUSAL-RELAY-27` (`C50`): 3rd architecture family transfer — `EleutherAI/pythia-70m` (`GPT-NeoX`, 6L, 512D) → `Qwen2.5-0.5B L{14,16}` — **`3/4` PASS**, `P4_ridge_Q14` hits `29.1%/46.6%` (`18×` `Pythia B0` Top-1!)

*2026-12-27 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

> **Parity disclosure (`pytorch_reference_parity_verified: false`):** PyTorch, Transformers, and Safetensors are absent in this Android Termux environment, so **no PyTorch reference parity check ran locally** (`jko-neuralese/python/check_pythia70m_parity.py` is available for execution on a PyTorch host). Local checks verify all 3 artifact SHA-256s, finite logits, factual/continuation sanity probes (`1,2,3,4,5, → ' 6'`, `January..April, → ' May'`, `The United States of → ' America'`, `quick brown fox..lazy → ' dog' #2`), and `Pythia-70M` plain-text `B0`.

Pre-registered at [`42a8ea5`](https://github.com/song-nguyet/song-nguyet.github.io/commit/42a8ea5) (committed **before** extraction, grad-checks, and eval; pre-eval extractor `strip_oot_cue` fix `73181cc` and `heldout_pairs` fix `5c61e8f`; executed checkpoints `sig=fcf8d44b2560deb7`; post-train chart-only label polish `sig=bce4d6fd3c044ff9`, zero retraining; **20/20** steepest-direction gradient checks `1e-5`–`2.411e-3`).

Pinned sender: **`EleutherAI/pythia-70m`** @ `a39f36b100fe8a5377810d56c3f4789b9c53ac42` (`GPT-NeoX`, 6L, 512D, 8H, parallel residual, partial RoPE `0.25`, LayerNorm, untied head; `config.json` `00205023...`, `tokenizer.json` `c24618a1...`, `model.safetensors` `ebfa4e2f...`). Dynamically byte-span-aligned zero-dict `relay-neutral-align-v1` maps (`1,355` fit / `197` val pairs, `pos > 0`), train-only `med‖XW‖=1.0000` (`P4_ridge_Q14: 0.5299→1.0000`), **`4,096 B` FP16 `K=4 tail4`**, `11,266`p, **5 fresh seeds `30101..30105`**.

![CAUSAL-RELAY-27](../assets/causal_relay_27_pythia70m_transfer.png)

## 1. Pre-registered hypotheses (`3/4` PASS, directional pair-level Holm)

- **H1 (`v2 Δ_sym(P4_orth_Q14) > 0.50`, `32` pairs): PASS** — **`+0.7150 nats`** (`t [+0.6288, +0.8013]`, `pair boot [+0.4220, +0.9908]`, **`5/5`**, `mc ext=139/20000`, `pair Holm p=0.01400`).
- **H2 (`OOT Δ_sym(P4_orth_Q14) > 0.25`, `12` exact pairs): PASS** — **`+0.5034 nats`** (`t [+0.3601, +0.6468]`, `pair boot [+0.2850, +0.7080]`, **`5/5`**, `exact ext=15/4096`, `pair Holm p=0.01099`).
- **H3 (`OOT Δ_sym(P4_orth_Q14 − P4_orth_Q16) > 0.20`, `12` exact pairs): FAIL (all 5 criteria)** — **`+0.1672 nats`** (`t [−0.0399, +0.3744]`, `pair boot [−0.0225, +0.3476]`, `3/5`, `exact ext=554/4096`, `pair Holm p=0.13525`).
- **H4 (`v2 logP(P4_orth_Q14 − nosnd_Q14) > 2.00`, `32` pairs): PASS** — **`+5.5654 nats`** (`t [+5.2813, +5.8495]`, `pair boot [+5.0469, +6.0817]`, **`5/5`**, `mc ext=0/20000`, `pair Holm p=0.00020`, `nosnd_Q14 −10.879`).

Exploratory contrasts: `v2 logP(P4_orth_Q14 − P4_ridge_Q14)` **`−1.4712 nats`** (`t [−1.8676, −1.0748]`, `0/5`); `v2 Δ_sym(P5 − P4)` **`−0.4214 nats`** (`0/5`); `OOT Δ_sym(P5 − P4)` **`−0.1442 nats`** (`0/5`).

## 2. Plain-text `Pythia-70M B0` & 4-arm matrix (`5-seed` mean)

| Arm (`4.0 KB` FP16, `0` dict, `med‖XW‖=1.0`) | Neutral `R²` | `‖ΔW‖_F` | `v2` T1 / T5 | `v2` Bin% | `v2` `logP` | `v2` `Δ_sym` | `ALT>T` | `OOT` T1 / T5 | `OOT` Bin% | `OOT` `logP` | `OOT` `Δ_sym` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pythia-70M B0` plain text (`n=62/64` v2) | text | — | `1.6% / 19.4%` | `56.5%` | `−5.710` | — | `71.4%` | `0.0% / 12.5%` | `54.2%` | `−6.153` | — |
| `P4_orth_Q14` (`10L`) | `−0.363` | `2.402` | `7.2% / 23.4%` | `57.8%` | `−5.314` | `+0.715` | `63.8%` | `5.0% / 10.0%` | **`60.8%`** | `−6.584` | **`+0.503`** |
| `P4_orth_Q16` (`8L`) | `−0.346` | `2.614` | `15.0% / 35.3%` | `65.0%` | `−4.568` | `+1.119` | `66.3%` | `10.0%` / **`23.3%`** | `58.3%` | **`−5.189`** | `+0.336` |
| **`P4_ridge_Q14`** (`10L`) | **`+0.411`** | `2.817` | **`29.1% / 46.6%`** | **`65.3%`** | **`−3.842`** | **`+1.272`** | **`58.8%`** | **`11.7%`** / `16.7%` | `60.0%` | `−5.398` | `+0.405` |
| `P5_orth_Q14` (`10L`) | `−0.248` | `2.155` | `4.4% / 13.1%` | `50.9%` | `−5.812` | `+0.294` | `60.0%` | `0.8% / 1.7%` | `51.7%` | `−6.779` | `+0.359` |
| `nosnd_Q14` (`0p`) | — | `0.000` | `0.0% / 0.0%` | `50.0%` | `−10.879` | `0.000` | — | `0.0% / 0.0%` | `50.0%` | `−9.662` | `0.000` |

**Per-family `Δ_sym` (`5-seed` mean):**
- `P4_orth_Q14`: `v2:neg +0.123`, `v2:act +1.805`, `v2:upd +1.986`, `v2:anc −1.054` | **`OOT` 3/3 positive:** `OOT:neg +0.175`, **`OOT:pas +0.347`**, `OOT:upd +0.989`.
- `P4_orth_Q16`: `v2:neg −0.004`, `v2:act +3.720`, `v2:upd +1.997`, `v2:anc −1.237` | `OOT:neg +0.139`, **`OOT:pas −0.287`**, `OOT:upd +1.156`.
- **`P4_ridge_Q14`**: `v2:neg +0.187`, `v2:act +3.024`, `v2:upd +2.111`, `v2:anc −0.233` | **`OOT` 3/3 positive:** `OOT:neg +0.444`, **`OOT:pas +0.065`**, `OOT:upd +0.705`.
- `P5_orth_Q14`: `v2:neg +0.076`, `v2:act +0.877`, `v2:upd +0.788`, `v2:anc −0.566` | `OOT:neg +0.390`, `OOT:pas +0.230`, `OOT:upd +0.458`.

## 3. Why `C50` is a milestone

1. **Cross-architecture causal transfer beyond Llama↔Qwen2:** A **70M-param, 6-layer `GPT-NeoX`** sender (parallel residual, partial RoPE `0.25`, LayerNorm, untied output head) drives real `v2` and `OOT` causal swaps inside **`Qwen2.5-0.5B`** (`6.5×` larger, sequential GQA, SwiGLU, RMSNorm, tied head) at `4.0 KB` FP16 with zero dictionary.
2. **`W_ridge` dominates when `W_orth` has negative centered `R²`:** Because `GPT-NeoX` LayerNorm/parallel-residual geometry is strongly anisotropic relative to `Qwen2.5` RMSNorm, `P4→Q14` `W_orth` drops to **`R² = −0.363`**, whereas train-scaled **`W_ridge` reaches `R² = +0.411`**, jumping **`+1.47 nats logP` (`0/5` orth>ridge), `+21.9 pts` T1 (`7.2%→29.1%`), `+23.1 pts` T5 (`23.4%→46.6%`)** — beating **`Pythia-70M` plain-text `B0` (`1.6%/19.4%, −5.710 logP, 56.5% bin`) by `18×` Top-1, `+27.2 pts` Top-5, `+1.87 nats` `logP`, and `+8.9 pts` binary accuracy**!
3. **The localized `Q16` `OOT:pas` dip replicates in a 3rd family:** `Q14` keeps `OOT:pas` positive (`+0.347 orth / +0.065 ridge`), whereas `Q16` dips to **`−0.287`** while peaking on `OOT` T5 (`23.3%` vs `10.0%`). Mid-depth `P4` (67%) decisively outperforms late `P5` (83%, `0/5` on both `v2` and `OOT`).

*Provenance:* pre-registered `42a8ea5` (`73181cc`/`5c61e8f` pre-eval fixes; executed `sig=fcf8d44b2560deb7`, post-train chart polish `sig=bce4d6fd3c044ff9`, `runtime_seconds=2530.89` train + `178.7` chart re-render). Report `bench/causal_relay_27_report.json` (`0cf2db6501495c9671b5951c9beb40f790235fe34ad53770247b95a9ad2ca7a8`) · figure `assets/causal_relay_27_pythia70m_transfer.png` (`1cc52bd09f9950e70a19c063ec9e97c16f5b40d8a7d6f91ebbe5f49e5e7bea24`). **PyTorch reference parity NOT verified locally.** Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C50`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
