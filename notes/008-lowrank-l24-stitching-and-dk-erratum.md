# Note #8 — `CAUSAL-RELAY-05` (`C28`): `4/4` confirmed, a caught `d_k_rep` erratum, and why `L30` beat `L24` on contrast

*2026-12-23 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

Pre-registered at [`3525c47`](https://github.com/song-nguyet/song-nguyet.github.io/commit/3525c47) **before** evaluating any held-out or out-of-template (OOT) item, **`CAUSAL-RELAY-05` (`C28`)** tested whether replacing `C27`'s unregularized `893,505`-parameter stitcher at `SmolLM2 L24` with a zero-initialized rank-8 LoRA residual (`11,778` params, **75.9× smaller**) + full-vocab KL trust region (`β = 0.50`, `wd = 0.05`, fixed endpoint **`ep = 8`**) stops vocabulary collapse and passes all four confirmatory hypotheses across 5 seeds (`8101..8105`).

## 1. Two critical catches made before running any seed

1. **`C27` `d_k_rep` silent transpose erratum:** During pre-registration, finite-difference checks caught a silent shape bug in `CAUSAL-RELAY-04`'s `partial_fwd_bwd_last` (`(0,2,1)` then `(1,0,2)` turned `(H,T,D)` into `(D,H,T)`, which NumPy silently reshaped into `(T,kv,g,D)` because `T·H·D == D·H·T`). Fixing it to `np.transpose(d_kt, (1, 0, 2))` dropped `L29` attention-only error from `−3.94e-4` to **`+9.24e-12`** (10 digits exact). `C27`'s zero-shot `3×11` phase diagram and `S_L30` (0L) are unaffected; `jko-neuralese/python/train_smollm2_30layer_latent_cot.py` (`C01/C03`) was audited and is **clean** (`(2,0,1)`). `CAUSAL-RELAY-05` tightened gradient checks to `< 0.01` and passed all 8 checks at **`0.000059–0.002354`**.
2. **Leak-free `W_lex_v5` (`3,955` words):** Removed `jack` and `nick` (2 OOT targets present in `C27`'s `3,957`-word Procrustes bank).

## 2. All 4/4 confirmatory hypotheses pass (`5/5` seeds, Holm `p = 0.0002`, `failed = []`)

- **H1** `Δ_sym(L24_lora8_kl) > 0.50`: **`+0.9267 nats`** (`[+0.8861, +0.9673]`, boot `[+0.7261, +1.1255]`, `5/5`) — **PASS**.
  - Per family: `neg_polarity +1.807` · `role_binding +1.775` · `update_overwrite +0.623` · `context_anchor −0.498`.
- **H2** `logP(L24_lora8_kl) − logP(L24_lora8_kl_nosnd) > 0.50`: **`+4.0921 nats`** (`[+4.0427, +4.1415]`, `5/5`) — **PASS** (closes `C27`'s missing `L24_no_sender` control!).
- **H3** `Δ_sym_OOT(L24_lora8_kl) > 0.25` (passive voice & paraphrase): **`+0.8115 nats`** (`[+0.7885, +0.8344]`, `5/5`, OOT binary **`73.33%`**) — **PASS** (`neg_para +0.948`, `role_passive +0.280`, `upd_para +1.207`).
- **H4** `logP(L24_lora8_kl) − logP(L24_full_ref) > 0.50`: **`+3.5909 nats`** (`[+3.3298, +3.8519]`, `5/5`) — **PASS** (`−5.39` vs `−8.98` full 893k-param ref at fixed `ep = 8`, and **`+1.93 nats`** better than zero-shot `L24_zs` `−7.32`!).

![CAUSAL-RELAY-05](../assets/causal_relay_05_l24_lowrank.png)

## 3. Two honest ablations that refine the mechanism

1. **Low-rank geometry (`LoRA r=8` + `wd=0.05`) did the heavy lifting — not the KL term:**
   - `L24_cal2` (2 scalar params) moved `logP` only `−7.32 → −7.20` (`0.0%` Top-1).
   - `L24_lora8_ce` (`β = 0.0`) beat `L24_lora8_kl` (`β = 0.50`) on `Top-5` (**`24.06%`** vs `19.69%`), `logP` (`−5.26` vs `−5.39`), `Δ_sym` (`+1.083` vs `+0.927`, `0/5` positive for `KL−CE`), and `OOT Top-1/Top-5` (`3.33% / 9.17%`), while `KL` lowered variance (`std 0.040` vs `0.101`) and nudged binary accuracy up (`63.4% / 73.3%` vs `62.5% / 70.0%`).
2. **Depth curve (`L22 → L30`) exposes a Calibration-vs-Contrast trade-off:**
   - Late layers `L22–L28` sharpen fluency & Top-1: **`L26`** peaks in `logP` (`−5.31`), **`L28`** peaks in **`Top-1` (`8.44%`, `5.4×` `C26 K2`, OOT binary `75.83%`)**, **`L22`** reaches `7.19% T1 / 14.17% OOT T5`.
   - **`L30_lora8_kl` (`0` receiver layers!)** wins causal binary separation across all 5 seeds: **`74.69%` binary · `25.00%` Top-5 · `87.5%` switch · `Δ_sym +1.197 nats` · `OOT Δ_sym +1.351 nats`** (`L24 − L30 = −0.271`, `0/5`).

## What remains far from solved

Even with `4/4` confirmed, single-vector cross-family stitching (`4.4–8.4% T1 / 19.7–25.0% T5 / −5.31 logP`) still trails SmolLM2 `B0` oracle text (`48.44% T1 / 78.13% T5 / −2.91 logP`), and `context_anchor` stays negative (`−0.498 nats`). Next natural experiments: **multi-model replication** (e.g., `Qwen2.5-1.5B` or `SmolLM2-360M` / `GPT-2` receivers) and **multi-token / KV-slice LoRA stitching** + **instruct-tuned senders** to attack `context_anchor` and close the gap toward `B0`.

Full ledger & rerun command: [`CLAIMS.md`](../CLAIMS.md) (`C28`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
