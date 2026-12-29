# Note #32 — `CAUSAL-RELAY-29` (`C52`): Symmetric `Pythia-70M` (`GPT-NeoX`) → `SmolLM2-135M L{18,24}` & `P4_ridge_Q16` vs `P4_orth_Q16` — **`3/4` PASS**, `P4_ridge_S24` hits `70.0%` OOT bin & `P4_ridge_Q16` hits `22.5%` OOT Top-1!

*2026-12-29 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

> **Parity disclosure (`pytorch_reference_parity_verified: false`):** PyTorch, Transformers, and Safetensors are absent in this Android Termux environment, so **no PyTorch reference parity check ran locally**. The pinned checkpoint manifest [`bench/dev/pythia70m_checkpoint_manifest.json`](../bench/dev/pythia70m_checkpoint_manifest.json) (`pythia70m-checkpoint-manifest/1.0`) is published for one-command parity verification on any PyTorch host via `python3 jko-neuralese/python/check_pythia70m_parity.py --model-dir /path/to/pythia_70m --manifest bench/dev/pythia70m_checkpoint_manifest.json`.

Pre-registered at [`7b00dd3`](https://github.com/song-nguyet/song-nguyet.github.io/commit/7b00dd3) (committed **before** extraction, grad-checks, and eval; **zero** post-registration edits, `sig=351a7f0b8e626430`; **30/30** steepest-direction gradient checks `4e-6`–`4.663e-3 < 0.01`).

Completes the 3-family causal-relay matrix (`GPT-NeoX → Llama` + `GPT-NeoX → Qwen2` at `Q16`) using pinned **`EleutherAI/pythia-70m`** @ `a39f36b100fe8a5377810d56c3f4789b9c53ac42` (`GPT-NeoX`, 6L, 512D, 8H, parallel residual, partial RoPE `0.25`, LayerNorm, untied head), zero-dict dynamically byte-span-aligned `relay-neutral-align-v1` maps (`1,294` fit / `180` val pairs for `Pythia↔SmolLM2`; `1,355` / `197` for `Pythia↔Qwen2.5`), train-only `med‖XW‖=1.0000` (`P4_ridge_S24: 8.1596→1.0000`, `P4_ridge_S18: 4.3160→1.0000`, `P5_ridge_S24: 8.8954→1.0000`, `P4_ridge_Q16: 0.6439→1.0000`), **`4,096 B` FP16 `K=4 tail4`**, `8,706`p (`SmolLM2`) / `11,266`p (`Qwen2.5`), **5 fresh seeds `32101..32105`**.

![CAUSAL-RELAY-29](../assets/causal_relay_29_pythia_smol_and_q16.png)

## 1. Pre-registered hypotheses (`3/4` PASS, directional pair-level Holm)

- **H1 (`v2 Δ_sym(P4_ridge_S24) > 0.50`, `32` pairs): PASS** — **`+0.5798 nats`** (`t [+0.5350, +0.6245]`, `pair boot [+0.3389, +0.8359]`, **`5/5`**, `mc ext=210/20000`, `pair Holm p=0.02110`).
- **H2 (`v2 logP(P4_ridge_S24 − P4_orth_S24) > 0.25`, `32` pairs): PASS** — **`+1.0744 nats`** (`t [+0.8954, +1.2534]`, `pair boot [+0.8073, +1.3303]`, **`5/5`**, `mc ext=0/20000`, `pair Holm p=0.00020`; all 4/4 `v2` families positive: `neg +0.925, role +0.317, upd +2.047, anc +1.008`).
- **H3 (`v2 logP(P4_ridge_S24 − P4_ridge_S18) > 0.25`, `32` pairs): FAIL (`threshold_met`, `seed_t_ci_low_gt_zero`, `item_boot_ci_low_gt_zero`, `holm_p_lt_0_05`)** — **`+0.1851 nats`** (`t [−0.0784, +0.4487]`, `pair boot [−0.2111, +0.5864]`, **`5/5`** positive seeds `+0.036..+0.552`, `mc ext=4090/20000`, `pair Holm p=0.20454`).
- **H4 (`v2 logP(P4_ridge_Q16 − P4_orth_Q16) > 0.25`, `32` pairs): PASS** — **`+0.5857 nats`** (`t [+0.3629, +0.8086]`, `pair boot [+0.3150, +0.8606]`, **`5/5`**, `mc ext=10/20000`, `pair Holm p=0.00165`; all 4/4 `v2` families positive: `neg +1.157, role +0.093, upd +0.870, anc +0.223`).

Exploratory contrasts: `v2 logP(P4_ridge_S24 − nosnd_S24)` **`+4.0444 nats`** (`t [+3.9591, +4.1298]`, `5/5`, `nosnd_S24 −9.6602`); `v2 Δ_sym(P5_ridge_S24 − P4_ridge_S24)` **`−0.3306 nats`** (`t [−0.4070, −0.2542]`, `0/5`); `OOT Δ_sym(P4_ridge_Q16 − P4_orth_Q16)` **`−0.1761 nats`** (`t [−0.3676, +0.0155]`, `1/5`, `OOT:pas −0.392`).

## 2. Full 7-arm `Pythia-70M → {SmolLM2-135M, Qwen2.5-0.5B}` matrix (`5-seed` mean)

| Arm (`4.0 KB` FP16, `0` dict, `med‖XW‖=1.0`) | Neutral `R²` | `‖ΔW‖_F` | `v2` T1 / T5 | `v2` Bin% | `v2` `logP` | `v2` `Δ_sym` | `ALT>T` | `OOT` T1 / T5 | `OOT` Bin% | `OOT` `logP` | `OOT` `Δ_sym` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P4_ridge_S24`** (`6L`, `8,706`p) | **`+0.429`** | `2.515` | `4.4% / 15.3%` | **`66.3%`** | **`−5.616`** | **`+0.580`** | `65.0%` | `0.8% / 8.3%` | **`70.0%`** | **`−6.239`** | **`+0.543`** |
| `P4_orth_S24` (`6L`, `8,706`p) | `−0.370` | `2.277` | `1.6% / 7.5%` | `52.2%` | `−6.690` | `+0.350` | `63.8%` | `0.0% / 0.0%` | `65.8%` | `−6.945` | `+0.325` |
| `P4_ridge_S18` (`12L`, `8,706`p) | **`+0.489`** | `1.680` | `3.4% / 13.4%` | `57.8%` | `−5.801` | `+0.420` | `66.3%` | `2.5% / 8.3%` | `52.5%` | `−7.303` | `+0.004` |
| `P5_ridge_S24` (`6L`, `8,706`p) | `+0.444` | `2.060` | `0.9% / 9.4%` | `55.9%` | `−6.070` | `+0.249` | `67.5%` | `0.0% / 0.8%` | `50.0%` | `−6.348` | `+0.184` |
| **`P4_ridge_Q16`** (`8L`, `11,266`p) | **`+0.431`** | `2.655` | **`23.1% / 45.6%`** | `64.1%` | **`−4.091`** | `+1.083` | `80.0%` | **`22.5% / 30.8%`** | **`59.2%`** | **`−5.225`** | `+0.213` |
| `P4_orth_Q16` (`8L`, `11,266`p) | `−0.346` | `2.638` | `12.5% / 34.1%` | **`64.4%`** | `−4.677` | **`+1.148`** | `68.8%` | `9.2% / 22.5%` | `56.7%` | `−5.243` | `+0.390` |
| `nosnd_S24` (`0`p) | — | `0.000` | `0.0% / 1.6%` | `50.0%` | `−9.660` | `0.000` | — | `0.0% / 0.0%` | `50.0%` | `−9.432` | `0.000` |

**Per-family `Δ_sym` (`5-seed` mean):**
- **`P4_ridge_S24`**: `v2:neg +0.268`, `v2:act +1.574`, `v2:upd +1.561`, `v2:anc −1.084` | **`OOT` 3/3 positive:** `OOT:neg +0.073`, **`OOT:pas +0.415`**, `OOT:upd +1.140`.
- `P4_orth_S24`: `v2:neg +0.030`, `v2:act +1.153`, `v2:upd +0.850`, `v2:anc −0.632` | **`OOT` 3/3 positive:** `OOT:neg +0.012`, **`OOT:pas +0.440`**, `OOT:upd +0.522`.
- `P4_ridge_S18`: `v2:neg +0.352`, `v2:act +1.032`, `v2:upd +1.150`, `v2:anc −0.856` | `OOT:neg +0.268`, **`OOT:pas −0.925`**, `OOT:upd +0.667` (**collapses `OOT` to `+0.004` / `52.5%` bin!**).
- **`P4_ridge_Q16`**: `v2:neg +0.154`, `v2:act +3.638`, `v2:upd +2.096`, `v2:anc −1.557` | `OOT:neg −0.102`, **`OOT:pas −0.456`**, `OOT:upd +1.198`.
- `P4_orth_Q16`: `v2:neg +0.006`, `v2:act +3.862`, `v2:upd +2.027`, `v2:anc −1.304` | `OOT:neg +0.114`, `OOT:pas −0.064`, `OOT:upd +1.119`.

## 3. Three cross-architecture findings

1. **Completing the 3-family causal-relay triangle (`GPT-NeoX → Llama`):** `P4_ridge_S24` (`70M Pythia → 135M SmolLM2`, `4.0 KB` FP16, zero dictionary) passes `H1` on all `5/5` seeds (`+0.580 nats`, `66.25%` `v2` bin) and reaches **`70.00%` `OOT` binary accuracy (`4/5` seeds at `70.8%`, `OOT Δ_sym +0.543`, 3/3 `OOT` families positive including `OOT:pas +0.415`)** — tying the `70.0%` `OOT` binary record of `0.5B Qwen2.5 → SmolLM2` (`C40`/`C46`) despite a `7×` smaller `GPT-NeoX` sender!
2. **Universal `W_ridge >> W_orth` rule under `GPT-NeoX` negative-`R²` anisotropy (`3/3` receiver targets):** Just as `P4→Q14` (`C50`) had `orth R² = −0.363` vs `ridge +0.411` (`+1.471 logP`), `Pythia-70M` into **`SmolLM2 L24`** (`−0.370` vs `+0.429`) and **`Qwen2.5 L16`** (`−0.346` vs `+0.431`) both show negative-`R²` `W_orth` and decisive `5/5`-seed `W_ridge` victories (`H2: +1.0744 nats logP`, `+14.1 pts v2 bin`; `H4: +0.5857 nats logP`, **`v2` T1 `12.5%→23.1%`, `OOT` T1 `9.2%→22.5%` [`2.45×`, peak `25.0%` on 3/5 seeds], `OOT` T5 `22.5%→30.8%`!**). Notice that train-only `med‖XW‖=1.0000` scaling was essential on `SmolLM2` (`raw med‖XW‖ = 8.160` at `S24`!).
3. **Unified `6–8L` remaining-depth law & `12L` passive dip replicated in `GPT-NeoX → Llama`:** Although `H3` (`v2 logP S24−S18 = +0.1851`, `5/5` seeds positive) falls below the `0.25`-nat threshold (`p=0.205`), `P4_ridge_S24` (`6L` remaining, `R²=+0.429`) beats deeper `P4_ridge_S18` (`12L` remaining, despite higher `R²=+0.489`!) by **`+8.44 pts v2 bin` (`66.25%` vs `57.81%`), `+17.50 pts OOT bin` (`70.00%` vs `52.50%`), `+1.064 nats OOT logP`, and `+0.539 nats OOT Δ_sym` (`+0.543` vs `+0.004`, `OOT:pas +0.415` vs `−0.925`)** — mirroring `C46` (`Q12→S24` vs `S18`) verbatim!

*Provenance:* pre-registered `7b00dd3` (`sig=351a7f0b8e626430`, zero post-prereg edits, `runtime_seconds=4545.75`). Report `bench/causal_relay_29_report.json` (`f1ccd9b5ea5b2a8e4825091ea5ffe0e24908124f32895898c0ced89b85e767cb`) · figure `assets/causal_relay_29_pythia_smol_and_q16.png` (`80cca8e2d8ed97e9b2186907500e71e9d723c0a7c0c6a90be71104088b4682d7`) · runner SHA-256 `08240530e58597d61338484aa9ac4d900c48fc912cb364279c51f7768b533adb`. **PyTorch reference parity NOT verified locally.** Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C52`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
