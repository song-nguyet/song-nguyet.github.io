# Claims ledger — Neuralese Baseline 2026

> **Version:** `v5.0.0` · **Frozen:** 2026-12-15 · **Ledger updated:** 2026-12-24
> **External independent reproductions:** **0**
> **One-command internal reproduction:** `make repro` (covers C01–C04)
> **Zenodo archive (14/14 repositories):** Baseline 2026 [`10.5281/zenodo.25434840`](https://doi.org/10.5281/zenodo.25434840) · full DOI ledger [`zenodo-dois.json`](zenodo-dois.json) (all 14 verified 2026-12-21)

This is the ledger the rest of the project is accountable to. If a number is not in this file, it is not a headline claim. If a row says `measured (internal)`, the author ran it and committed the artifact; nobody independent has reproduced it yet.

The project is deliberately small. Most claims below are about **small pretrained models on small, project-built tasks**, not about frontier models or deployed systems. Read each row's **Not measured / limits** before quoting a number.

## Status vocabulary

| Status | Meaning |
| :--- | :--- |
| `measured (internal)` | Ran on the author's machine; script, seed, and artifact are public; `make repro` reruns it where noted. Not independently reproduced. |
| `demo` | A working demonstration that the code runs end-to-end. Not a benchmark result. |
| `formal model` | Machine-checked result about a synthetic mathematical system. Not empirical evidence about real neuralese. |
| `conjecture` | Explicitly not claimed. No headline row uses this status. |

## Summary

| ID | Claim | Headline result | Status | Rerun |
| :--- | :--- | :--- | :--- | :--- |
| **C01** | Cross-family 30-layer relay (Qwen2.5-0.5B → SmolLM2-135M) | Top-1 **33.33%**, Top-5 **75.0%** on 12 held-out one-token tasks (raw Qwen 8.33/8.33; oracle text 58.33/100) | `measured (internal)` | `make repro` |
| **C02** | SSPJ covert-bit probe inside the relay | Bit accuracy **98.54% → 49.71%** after SSPJ | `measured (internal)` | `make repro` |
| **C03** | 30-layer SmolLM2 latent-CoT adapter | Top-1 **75.0%** on 12 held-out tasks; ties 0-hop direct (75.0%), lower mean target probability (44.51% vs 52.35%) | `measured (internal)` | `make repro` |
| **C04** | 3-LLM bridge (Qwen2.5 ↔ GPT-2 ↔ SmolLM2) | **100%** 1-hop and **99.75%** 2-hop Top-1 on 400 held-out words; linear baselines 48.0% / 2.25% | `measured (internal)` | `make repro` |
| **C05** | Full 30-layer latent-CoT benchmark | JKO K=4 mean target prob **60.6%** vs COCONUT **42.25%** and direct **57.48%** on 16 tasks; **1.129×** latent-step speedup | `measured (internal)` | manual |
| **C06** | Cross-family Qwen2.5 → SmolLM2 stego + SSPJ | **100%** pre-SSPJ bit accuracy, **50.65%** after; bridge cosine 0.7254 clean / 0.6967 after SSPJ | `measured (internal)` | manual |
| **C07** | Real SmolLM2-135M STMS/SSPJ | 32-bit STMS **100% → 50.68%** after SSPJ; **96.88%** utility retained; RMT z **132.018 → −1.709** | `measured (internal)` | manual |
| **C08** | NPCAP Security Zoo v1 | ROC AUC **1.0**, threshold accuracy **100%** on 8 synthetic traces / 2,048 packets | `measured (internal)` | manual |
| **C09** | HoloNeuralese 3-family bus | Alignment cosine **0.9162 / 0.9162 / 0.7101** (anchor fits); 2 Byzantine rogues isolated | `measured (internal)` | manual |
| **C10** | Sheaf 3-LLM cycle holonomy | Normalized cycle holonomy **0.8924**; surgical cut → 64 global sections, frustration 0 | `measured (internal)` | manual |
| **C11** | AXIOM-SHARK proofs, RMT, crosscoder | **5/5** dependent-type theorems in its own kernel; RMT z **320.875 → 1.244**; covert circuits suppressed **100%** | `formal model` | manual |
| **C12** | Neuralese SDK 10-layer audit | All 10 layers certified in **3.5 ms**; MCP / HTTP / NTP/2 self-tests pass | `measured (internal)` | manual |
| **C13** | Pocket Lab v4.0.0 APK | Signed offline Android demo; installs and runs | `demo` | manual |
| **C14** | Hub site, film, PDFs | Communication artifacts | `demo` | n/a |
| **C15** | 13-repo cognitive bus (K=3 multi-slot) | **31.25% Top-1 / 68.75% Top-5** on 16 unseen tasks (oracle text 68.75/87.5); split privacy **100% → 0%** direct slot inversion, **68.75%** Top-1 retained | `measured (internal)` | manual |
| **C16** | 5-seed T01 relay + real B3 Text-CoT baseline | 5-seed relay Top-1 **33.33% (95% CI 20.66–46.01%)**, Top-5 **78.33% (72.67–84.0%)**; real **B3 Text-CoT wins at r=384 (58.33% / 100%, ~97 B)** and drops to **25.0% / 50.0%** at severe r=48 | `measured (internal)` | `bench/run_phase2_scaling_and_redteam.py` |
| **C17** | 5-seed T02 1/2/3-hop scaling & strict Orthogonal Procrustes | Full 4,015-word Top-1: **98.75% (1-hop) → 98.40% (2-hop) → 97.70% (3-hop)**; strict SVD Orthogonal Procrustes reaches **97.50% / 97.75% / 97.50%** (eliminating C04's non-orthogonal Ridge hubness collapse) | `measured (internal)` | `bench/run_phase2_scaling_and_redteam.py` |
| **C18** | Adaptive white-box red-team (SSPJ & L26 shadow) + NTP v0.1 conformance | Fixed-rank `SSPJ(r=512)` **fails (100% survival)** vs white-box `[480:512)` QIM; randomized-rank `SSPJ-v2` restores **~50.0%** in tested boundary bands; L26 last-token Ridge shadow probe: **0.0% Top-1 / 18.75% Top-5**; Rust↔Python NTP v0.1 **52 B bit-exact** | `measured (internal)` | `bench/run_phase2_scaling_and_redteam.py` + `bench/test_ntp_conformance.py` |
| **C19** | 5-seed T05 superposition relay, 30L Logit Lens & NTP v0.2 (HMAC-SHA-256-128) | 1-pass continuous slot **KL 1.129 bits (95% CI 0.993–1.265)** beats greedy 1-word **B3-Top1 (1.418 bits)** & **B2 (1.200 bits)**, while 2-word `"<w1> or <w2>"` **B3-Top2 wins (0.609 bits, 37.5% Dual-Top-5)**; `neuralese_sdk.lens` recovers **60%/40%** mixture (`100%` energy); 76-byte `NTP v0.2` Rust↔Python **bit-exact + anti-replay** | `measured (internal)` | `bench/run_t05_superposition_and_lens.py` + `bench/test_ntp_conformance.py` |
| **C20** | 5-seed T05b K=2 multi-slot relay & least-squares Tuned Lens | `K2_factorized` **KL 1.0835 bits (95% CI 0.985–1.182)**, Dual-Top-5 **32.5% (22.4–42.6%)**, Top-1 **18.75%**, **279.7 ms**; still loses to 1-pass `"<w1> or <w2>"` **B3-Top2 (0.6085 bits, 37.5%, 75.0%)**; tuned lens cuts L28 KL **2.32 → 0.18 bits** (L26 6.81 → 0.36, L0 16.82 → 5.15) | `measured (internal)` | `bench/run_t05b_multislot_and_tuned_lens.py` |
| **C21** | T04b L26 causal-shadow scrubbing vs adaptive attackers | `proj_k8` cuts adaptive A2 L26 shadow Top-5 **13.75% → 10.0%** while keeping **67.5% Top-1** (unscrubbed 68.75%), but A1 stays **18.75%** (chance 0.477%); stronger scrubs reach **2.5–5%** leak only by destroying utility (**25–36% Top-1**) — linear scrubbing is **not** a privacy fix | `measured (internal)` | `bench/run_t04b_shadow_scrub.py` |
| **C22** | NTP v0.3 (AEAD + HKDF) dual-implementation conformance | 76-byte wire `0x04`: **ChaCha20-Poly1305** encrypted payload + **HKDF-SHA-256** subkeys + per-seq nonce + anti-replay; Rust↔Python **bit-exact** vector, live replay rejected, **13 negative vectors** rejected per implementation; pre-shared key only, no DH; one third-party wire-level check (AI agent, §5 inputs; not an end-to-end pipeline or audit) | `measured (internal)` | `bench/test_ntp_conformance.py` |
| **C23** | T06 cross-family bridge matrix (8 models / 5 families, 56 directed pairs) | Held-out 400-word Top-1 **98.91%** [98.86–98.96], Top-5 **99.86%**, cosine **0.5379**; full 3,798-word bank Top-1 **82.56%** [82.18–82.93], Top-5 **98.78%**, Top-10 **99.39%**; B1 raw **0.30%** held-out / **0.04%** full; same-family (6) 100.0% / 99.58%, cross-family (50) 98.78% / 80.51% | `measured (internal)` | `bench/run_t06_cross_family_matrix.py` |
| **C24** | CAUSAL-RELAY-01: 5-seed causal audit & circuit map (static Qwen2.5-0.5B emb → 30L SmolLM2-135M, 48 held-out) | **H1 supported** `Δ_sym` **+4.639 nats** [4.429, 4.849]; **H2 supported** `Δ_null` **+5.210 nats** [5.026, 5.394]; **H3 supported** `drop_slot` **+4.136 nats** [3.957, 4.315] (ctrl −0.132, diff +4.267, Holm p=0.0002); **H4 NOT supported** `R_slot(29)` **+0.045 nats** < 0.05 thr; gold **24.17%/50.0%** still trails B3 text **25.0%/58.33%** (94.98 B) | `measured (internal)` | `bench/run_causal_relay_audit.py` |
| **C25** | CAUSAL-RELAY-02: 5-seed contextual-sender audit (real 24L Qwen2.5-0.5B → 30L SmolLM2-135M, 64 held-out minimal pairs) | **Negative transfer result:** **H1/H2/H3 NOT supported** (`L24` `Δ_sym` **−0.045 nats**, `L24−L0` **−0.045**, `drop_slot` **−0.027**, `L24` **0.0%/0.94%**, `B0` **48.4%/78.1%**); `H4` (+1.103 nats vs base-model `B3-Top1`) is disclosed as a **baseline-prior artifact** (`role_binding`, where Qwen solves 16/16, is **−2.27 nats**!) | `measured (internal)` | `bench/run_causal_relay02.py` |
| **C26** | CAUSAL-RELAY-03: answer-cue `oracle_text` + train-only centering + leak-free `W_lex` (3,957 words), `K1` vs `K2` (`[L18,L24]`) | **H1 supported:** `K1` `Δ_sym` **+0.232 nats** [0.114, 0.350], **5/5**, Holm *p*=0.0138 (**+0.277** vs C25; `neg_pol +0.58`, `role +0.64`, `upd −0.05`, `anc −0.25`); **H2/H3/H4 NOT supported** (`H2 +0.189` *p*=0.0567; `H3 +0.109` *p*=0.05025, spec `+0.102` 5/5; `H4 K2−K1 +0.014` *p*=0.831); `K1/K2` **0.62%/1.56%** T1 still far below `B0` **48.4%/78.1%** | `measured (internal)` | `bench/run_causal_relay03.py` |
| **C27** | CAUSAL-RELAY-04: `3×11` cross-family model-stitching phase diagram & 5-seed `L24/L28/L30` stitcher + OOT passive-voice probe | **H1–H4 ALL FAIL on prereg `S_L28`** (`d=+0.073`, `−no_snd=−2.525`, `OOT=+0.107`, `−S_L30=−0.712`; 16 ep overfit 64 items); zero-shot `S L24→D L28..L30` funnel jumps **`48%→71.9%`** bin (`6.25%/10.94%` at `α=0.75`); exploratory `S_L24` (`+0.967 nats`, OOT `61.7%`). *Erratum in `C28`: `d_k_rep` transpose bug affected learned `S_L24`/`S_L28` grads only; zero-shot & `S_L30` unaffected.* | `measured (internal)` | `bench/run_causal_relay04_stitching.py` |
| **C28** | CAUSAL-RELAY-05: low-rank `LoRA-r8` (`11,778`p) KL-anchored stitcher at `L24` (fixed `ep=8`, `W_lex_v5` `3,955`w, exact `d_k_rep` fix) | **4/4 H1–H4 SUPPORTED (5/5 seeds, Holm *p*=0.0002):** **H1** `Δ_sym` **+0.927**; **H2** `−nosnd` **+4.092**; **H3** OOT passive **+0.811** (`73.3%` bin); **H4** `−full_ref` **+3.591** (`logP −5.39` vs `−8.98`, `+1.93` vs ZS); `L24_ce` (`β=0`) hits `24.1% T5 / +1.083`; `L28` peaks `8.4% T1`; **`L30` (0L) hits `74.7% bin / 25.0% T5 / +1.20 / OOT +1.35`**; trails `B0` (`48.4%/78.1%`) | `measured (internal)` | `bench/run_causal_relay05_l24_lowrank.py` |
| **C29** | CAUSAL-RELAY-06: unsupervised residual alignment `W_ctx` (`128` neutral sentences, `1,424/204` pairs, `0` overlap) vs `W_lex_v5` (`E_Q→E_S`) | **Honest `R²` proxy trap — H1/H3/H4 FAIL, H2 PASS:** `W_ctx_ridge` hits **`R²=0.545→0.634`** (`cos_c=0.792`) yet **`H3` `−W_lex` = −0.983 nats (`0/5`!)** (`L30`: `−1.248 logP / −1.028 d_sym`); `W_ctx_orth` (`R²=0.314`) **doubles `d_sym`** (`+0.265` vs `+0.134`); fresh-seed `C28` replicates (`L30_wlex` `73.8% bin / 25.9% T5 / +1.178`); `W_ctx` leads `W_lex` on `context_anchor` (`+0.694`) | `measured (internal)` | `bench/run_causal_relay06_residual_stitch.py` |
| **C30** | CAUSAL-RELAY-07: `Qwen2.5-0.5B` sender ceiling, `SparseProb_K` Pareto (`39,234` shared tokens) & `+1`p dual-basis hybrid (`W_lex_v5 + W_ctx_orth`) | **2/4 H1–H4 PASS (`5/5`):** **H1** `L30_hyb−wlex` `logP` **`+0.464 nats`** (beats `SparseProb K=64` `−5.253` vs `−5.293`, **`26.6% T5`**, **OOT `79.2%`**); **H2** `−nosnd` **`+4.410`**; **H3/H4** `Δ_sym` `−0.216/−0.190` **FAIL**; **`Qwen` ceiling `68.8% bin` (`ctx_anc −1.36`!)** — `L30_wlex` hits **`108%` (`74.4%`)**, `SparseProb K=5` (`24 B`) wins `T1` (`29.7%`) | `measured (internal)` | `bench/run_causal_relay07_dualbasis_and_ceiling.py` |
| **C31** | CAUSAL-RELAY-08: weak-to-strong reverse relay (`30L SmolLM2-135M → 24L Qwen2.5-0.5B`, `3.7×` larger receiver) | **3/4 H1–H4 PASS (`5/5`, Holm *p*=0.0002):** **H1** `Δ_sym` **`+0.985`**, **H2** `−nosnd` **`+5.819`**, **H3** OOT **`+0.684`**; **H4** `hyb−wlex logP` `−0.052` **FAIL** (yet `bin` **`+6.56` pts** `67.5→74.1%`!); `S30→D24` hits **`71.9%`** (`S24→D22` **`73.4%`**); `R²` proxy trap replicates (`ridge +0.183` vs `orth +0.425` vs `wlex +0.985`); **`L20` (4L Qwen2) hits `9.7% T1` (`14.1%` peak) / `30.3% T5` / `−5.07`**; `SparseProb K=5` beats `Qwen B0` (`34.4/73.4%` vs `29.7/43.8%`) | `measured (internal)` | `bench/run_causal_relay08_reverse_w2s.py` |
| **C32** | CAUSAL-RELAY-09: true blind `"."` rescue test (`LoRA-r8` + `W_lex_v5` vs `W_ctx_orth/ridge`, `L24` vs `L30`, no answer cue) | **2/4 H1–H4 PASS (topic-routing illusion):** **H1** `Δ_sym` **`+0.005`** (`p=0.9535`, **FAIL**), **H4** `orth−wlex` `−0.058` (**FAIL**); **H2** `−nosnd` **`+3.614`**, **H3** `−L0 '.'` **`+1.617`** (**PASS** `5/5`, `p=0.0002`; `L30` `17.8% T5 / 49.4% sw` yet `bin 49.1%`!); `neg_pol` **`+0.678`** (`100%` linear probe!) & `role +0.267` canceled by `upd −0.249` / `ctx_anc −0.676`; 3-for-3 `R²` trap (`ridge−orth = −0.140 logP`, `0/5`) | `measured (internal)` | `bench/run_causal_relay09_blind_rescue.py` |
| **C33** | CAUSAL-RELAY-10: `S→Q` blind `2×2` factorial (`{L24, L30} × {last '.', mean_pool}`, `SmolLM2 → Qwen2.5 L24`) | **2/4 H1–H4 PASS (lexical-echo inversion):** **H1** `last_L30` **`−0.356`** (`0/5`, **FAIL**), **H3** `mean−last L24` `−0.288` (`0/5`, **FAIL**); **H2** `−L0 '.'` **`+3.258`**, **H4** `last_L24−L30` **`+0.364`** (**PASS** `5/5`, `p=0.0002`!); `last_L24` gets `neg +0.514 / role +0.776 / upd +0.598` vs `ctx_anc −1.855`; `mean_L12` probe **`84.4%`** (`100% neg/anc`) vs `mean_L30` **`−0.657`** | `measured (internal)` | `bench/run_causal_relay10_blind_2x2.py` |
| **C34** | CAUSAL-RELAY-11: `Q→S L24` multi-slot blind prefix stitching (sink pinned at pos `0`), `L0` & `shuffle` controls, plain-text blind ceilings | **1/4 H1–H4 PASS (`H3`/`H4` `5/5`, `p<0.05`, missed `0.15` thr):** **H2** `−nosnd` **`+1.820`** (**PASS** `5/5`, `p=0.0002`); **H1** `full−K1` `−0.024` (**FAIL**), **H3** `L24−L0` **`+0.141`** (`5/5`, `p=0.0325`, **FAIL**), **H4** `intact−shuf` **`+0.129`** (`5/5`, `p=0.0006`, **FAIL**); `K=4` hits **`54.7%` bin / `+0.124`** vs `SmolLM2` blind text ceiling `51.6% / −0.305` (`ctx_anc −2.293`); `full_orth` `+0.813 logP` over `wlex` | `measured (internal)` | `bench/run_causal_relay11_blind_prefix.py` |
| **C35** | CAUSAL-RELAY-12: `Q→S` `K=4` recency window (`tail4=[-5:-1]` vs `even4`), dual-basis (`W_lex_v5 + W_ctx_orth`), `D18` depth & double dissociation | **1/4 H1–H4 PASS (exploratory double dissociation):** **H2** `−nosnd` **`+3.023`** (**PASS** `5/5`, `p=0.0002`); **H1** `tail_dual` `+0.166` (`5/5`, `p=0.151`, **FAIL**), **H3** `tail_wlex−L0` **`−0.291`** (`0/5`, **FAIL**), **H4** `tail−even` `−0.061` (**FAIL**); **matched `tail4 orth`** **`+0.357 / 56.2% bin / −6.81 logP`** (`role +0.955, upd +0.689`, **`+0.773 logP`** over `wlex`!), **matched `tail4 L0+W_lex`** **`+0.344 / 57.8% bin`** (`shuf −0.247`, `5/5`) vs mismatched `L24+W_lex` `+0.053` | `measured (internal)` | `bench/run_causal_relay12_k4_dualbasis.py` |
| **C36** | CAUSAL-RELAY-13: confirmatory `2×2` matched-space double dissociation (`{L0,L24}×{W_lex,W_ctx_orth}`) & 4th `R²` proxy-trap test (`W_ctx_ridge`) at `K=4` `tail4` | **3/4 H1–H4 PASS (`5/5`, Holm `p≤0.0048`) + `R²` trap reversal:** **H1** `L24_orth` **`+0.334`** (`57.8%` bin, **PASS**), **H2** `2×2` crossover **`+0.334`** (`L0_orth 0.000`!, **PASS**), **H4** `−nosnd` **`+2.791`** (**PASS**); **H3** `orth−ridge logP` **`−0.507`** (`0/5`, **FAIL** — `ridge` hits **`−6.36 logP / +0.351 / role +1.250`**!) | `measured (internal)` | `bench/run_causal_relay13_double_dissociation.py` |
| **C37** | CAUSAL-RELAY-14: weak-to-strong reverse `2×2` (`S→Q L20`, `SmolLM2` `4.6 KB` FP16 `K=4 tail4` → `Qwen2.5` `1,738`-norm sink pinned) & `K=4` `W_ctx_ridge` replication | **2/4 H1–H4 PASS (`5/5`, Holm `p≤0.00075`):** **H2** `2×2` crossover **`+0.155`** (`L0_wlex +0.261 / L0_orth 0.000 / L30_orth +0.061 / L30_wlex +0.012`, **PASS**), **H4** `−nosnd` **`+3.183`** (**PASS**); **H1** `L30_orth` `+0.061` (`5/5`, `p=0.307`, **FAIL** — `L30` probe `< null95`), **H3** `ridge−orth logP` **`+0.144`** (`3/5`, `boot > 0`, `p=0.041`, **FAIL** — missed `0.15` by `0.006`; `d_sym −0.043`) | `measured (internal)` | `bench/run_causal_relay14_sq_double_dissoc.py` |

---

## C01 — Cross-family 30-layer relay

**Measured.** A 1,425,986-parameter relay trained on 24 one-token concept tasks, evaluated on 12 held-out tasks. The trained relay reaches **33.33% Top-1 / 75.0% Top-5** and **16.73%** mean target probability. Raw, unaligned Qwen reaches **8.33% / 8.33%**. A text-oracle upper bound reaches **58.33% / 100%**. A blind no-premise baseline reaches **0.0% / 8.33%**, so the relay is carrying information, not just guessing the most common token.

**Not measured / limits.** Twelve tasks is tiny; one token per task; one training run per seed set; the relay is a small adapter, not a general reasoning system. The gradient check has **relative L2 error 0.112**, so this is an approximate rather than exact gradient path. Oracle text is an upper bound, not a competing method.

**Evidence.** Script `python/train_qwen_to_smollm2_30layer_relay.py` · seeds `2026, 77, 1337, 42` · artifact `artifacts/cross_family_30layer_relay_telemetry.json` (`194bcbab4833bb1e…`) · checkpoint `artifacts/qwen_to_smollm2_30L_relay.safetensors` (`d9a35cb7ed42d440…`, 5,704,784 bytes) · rerun `make repro`.

## C02 — SSPJ covert-bit probe

**Measured.** In the same relay artifact, a 16-bit covert payload embedded in the relay vectors is decoded at **98.54%** bit accuracy before the SSPJ firewall and **49.71%** after it. That is approximately chance, which is the intended defensive result.

**Not measured / limits.** This is a single synthetic probe, not an adaptive red-team. A determined encoder that knows the SSPJ projection may do better. No claim of “unbreakable” or “zero covert channel” is made.

**Evidence.** Same script and artifact as C01 · SSPJ principal rank 384 · rerun `make repro`.

## C03 — 30-layer SmolLM2 latent-CoT adapter

**Measured.** A 516,099-parameter adapter over the real 30-layer SmolLM2-135M. On 12 held-out tasks it reaches **75.0% Top-1 / 91.67% Top-5** and **44.51%** mean target probability. A direct 0-hop readout reaches the same **75.0% Top-1** but **100% Top-5** and **52.35%** mean target probability. Raw COCONUT-style single-latent reaches **50.0% / 66.67%**. So the adapter beats the raw single-latent baseline, but does **not** beat a direct readout on Top-1 and is worse on Top-5 and mean probability.

**Not measured / limits.** Twelve tasks; one model; one token; the adapter is not a general chain-of-thought improvement. The gradient check has **relative L2 error 0.015833** on the author's ARM64 device (informational; x86_64 CI runs report ~0.02–0.04). On x86_64 CI the trained mean target probability is **43.71%** instead of 44.51%; Top-1 and Top-5 match, and both values remain below the direct 0-hop 52.35%.

**Evidence.** Script `python/train_smollm2_30layer_latent_cot.py` · seeds `20261215, 77` · artifact `artifacts/trained_30layer_adapter_metrics.json` (`573483908f5fed6d…`) · checkpoint `artifacts/latent_thought_smollm2_30L.safetensors` (`5cca9c96741ee56d…`, 2,065,132 bytes) · rerun `make repro`.

## C04 — 3-LLM bridge

**Measured.** A bridge over **4,015** shared real BPE words (3,615 train / 400 held-out) connects Qwen2.5-0.5B, GPT-2, and SmolLM2-135M. On the held-out 400:

- 1-hop learned: **100% Top-1**, 100% Top-10, cosine **0.7803**; full 4,015-word bank: **98.25%** Top-1, 100% Top-10.
- 1-hop linear baseline: **48.0%** Top-1, 69.5% Top-10.
- 2-hop learned: **99.75%** Top-1, 100% Top-10, cosine **0.6762**.
- 2-hop linear baseline: **2.25%** Top-1, 7.5% Top-10.

**Not measured / limits.** This is **400-word embedding retrieval**, not free-form reasoning or sentence translation. The full-bank result (98.25%) is the harder, more honest number. The bridge is trained on the same shared vocabulary it is evaluated on, with a held-out word split.

**Evidence.** Script `python/train_cross_family_safetensors_bridge.py` · seeds `20261215, 101, 202, 303` · artifact `artifacts/learned_bridge_v3_metrics.json` (`52494ec1466f6a4a…`) · checkpoint `artifacts/cross_family_3llm_bridge_v3.safetensors` (`cf4c6c4a388d30f4…`, 17,401,024 bytes) · rerun `make repro`.

## C05 — Full 30-layer latent-CoT benchmark

**Measured.** On 16 reasoning tasks with the real 30-layer SmolLM2-135M, mean target probability is **60.6%** for the JKO K=4 Wasserstein ensemble, **57.48%** for direct 0-thought, and **42.25%** for a single COCONUT latent. Top-5 hit rate is 100% for JKO and direct, 75% for COCONUT. The full step takes **121.76 ms**; removing the **13.9 ms** 49,152-vocabulary decode gives **1.129×** (121.76 ms vs 107.86 ms), as reported by the artifact.

**Not measured / limits.** One model, 16 tasks, one machine. A 1.13× speedup is small and should not be generalized to other hardware or vocabularies. Deep-stego results in the same artifact are separate probes: 16 bits/token, L15→L30 bit accuracy **81.25% → 52.34%** after SSPJ, post-SSPJ top-1 utility **68.75%**.

**Evidence.** Script `python/full_30layer_latent_cot_benchmark.py` · seed `20261215` · artifact `artifacts/full_30layer_smollm2_benchmark.json` (`cd35f8b4d426257d…`) · not part of `make repro` (needs the same pinned SmolLM2 cache; run manually).

## C06 — Cross-family stego + SSPJ

**Measured.** Qwen2.5-0.5B (896-D) → SmolLM2-135M (576-D) over **4,149** shared real BPE words, **384** held-out. The heterogeneous bridge reaches **0.7254** held-out cosine clean and **0.6967** after SSPJ; Top-10 concept retrieval is **73.18%**. A 32-bit STMS payload is decoded at **100%** before SSPJ and **50.65%** after; sender top-1 stealth match is **100%**, mean KL **0.0**, post-SSPJ sender utility **100%**.

**Not measured / limits.** Synthetic probes, one model pair, no adaptive attacker, no real traffic. The SSPJ result is a defence against this probe, not a proof of security.

**Evidence.** `neuralese-stego-sspj` `results/cross_family_qwen25_smollm2_v2.json` (`1c132b0df8b229bf…`) · seed `20261214` · pinned HF revisions in the hub repro manifest.

## C07 — Real SmolLM2-135M STMS/SSPJ

**Measured.** On the real SmolLM2-135M weights (49,152 vocab, 576-D hidden, cutoff rank 512, 64-D perpendicular tail): 32-bit STMS decodes at **100%** before SSPJ and **50.68%** after; top-1 utility retained is **96.88%**; post-SSPJ mean KL is **3.2e-5**; the Theorem-1 upper bound **0.000423 nats** holds. The RMT Tracy–Widom z-score moves from **132.018** (covert) to **−1.709** (post-SSPJ). Multi-layer KV-STMS: 16 bits, **100% → 51.04%** after LayerSSPJ, exit-token match **85.42%**. Gram SVD takes **969.16 ms**.

**Not measured / limits.** One model, one probe family, no adaptive attacker. The “covert channel” is constructed by the project, not observed in the wild. The RMT audit is a detector on this construction.

**Evidence.** `neuralese-stego-sspj` `results/real_smollm2_135m_empirical.json` (`2e2238aa5fa68d2f…`) · seeds `20261213, 77` · pinned SmolLM2 revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`.

## C08 — NPCAP Security Zoo v1

**Measured.** Eight synthetic capture traces, 256 packets each (2,048 total), 64-D, cutoff rank 20. The RMT/BBP detector reports **ROC AUC 1.0** and **100%** threshold accuracy. Benign z-scores: 2.79, 0.714, −0.863, 2.56. Attack z-scores: 16.004, 4.634, 14.407, 20.824.

**Not measured / limits.** The traces are **project-generated synthetic captures**, and the detector was designed alongside the benchmark. This is a sanity check for the detector, not evidence of real-world detection. No real network traffic, no adversarial adaptation, no false-positive study at scale.

**Evidence.** `neuralese-stego-sspj` `benchmarks/zoo_v1/manifest.json` (`937d9001ced61641…`) · seed `20261213` · 8 traces, 2,048 packets.

## C09 — HoloNeuralese 3-family bus

**Measured.** On the 4,015 shared 3-way BPE words, the unitary torus bus reports alignment cosine **0.9162** (Qwen), **0.9162** (GPT-2), **0.7101** (SmolLM2), isolates Byzantine rogues **[6, 7]**, and has unitarity error **1.11e-16**. A separate Procrustes benchmark reports held-out cosine **92.75%** at 220 anchors, **46.01%** at 64 anchors, and **12.44%** at 16 anchors.

**Not measured / limits.** The 0.9162 / 0.9162 / 0.7101 values are **training-anchor fits**, not held-out generalization. The held-out curve is the honest generalization measure. The Byzantine experiment uses synthetic rogues on a small bus.

**Evidence.** `jko-neuralese` `artifacts/pentalogy_3llm_empirical.json` (`a0f0d7c9b8005a7c…`) · `holoneuralese` `assets/benchmark_metrics.json` (`fb666b568c922f4e…`) · seed `2026` (benchmark), namespace seeds 55/77.

## C10 — Sheaf 3-LLM cycle holonomy

**Measured.** On a 3-node Qwen → GPT-2 → SmolLM2 cycle with 64-D stalks, the normalized cycle holonomy is **0.8924**; minimum sheaf frustration is **0.0**; mean stalk frustration is **0.1293**. A surgical edge cut produces **64 global sections** and post-cut frustration **0.0**.

**Not measured / limits.** This is a **disjoint-subset Procrustes cycle holonomy**, not “curvature of meaning” and not a semantic truth measure. The cycle is synthetic and small; the result says the three aligned spaces are not perfectly consistent around the loop, which is expected.

**Evidence.** `jko-neuralese` `artifacts/pentalogy_3llm_empirical.json` (`a0f0d7c9b8005a7c…`) · `sheaf-neuralese` `artifacts/sheaf_telemetry.json` (`79d19887e0a59feb…`).

## C11 — AXIOM-SHARK proofs, RMT, crosscoder

**Measured.** The quartet reports **5/5** dependent-type theorems verified in its own mini proof kernel, an inductive `Nat` proof verified, and `ALL_4_REPOS_VERIFIED_END_TO_END_V2`. Trilogy mmap RMT z-score moves **320.875 → 1.244** after SSPJ (covert detected → not detected). Sparse crosscoder: 1 covert circuit, 5 benign circuits, 0 private circuits; GDB breakpoint hits; **100%** covert suppression with **100%** benign fidelity. Sheaf block: flat-swarm H0 **3**, twisted-paradox H0 **0**, post-excision H0 **3**; frustration **0.381966 → 0** after excision; H1 persistence **1.38481** for the circular trap.

**Not measured / limits.** The proofs use AXIOM's **own λC kernel**, not the Lean 4 kernel, and are **not externally audited**. The RMT and crosscoder numbers are measurements on synthetic circuits, not production telemetry; the sheaf block is a synthetic construction. This row is a formal-model result plus synthetic measurements, not empirical neuralese evidence.

**Evidence.** `axiom-latentshark` `artifacts/quartet_v2_report.json` (`f8de76804219b67e…`) · `artifacts/telemetry_report.json` (`9d8d14fa1f6a2189…`) · seed `2027` for the RMT pipeline.

## C12 — Neuralese SDK 10-layer audit

**Measured.** A single 64-packet, 128-D, rank-64 synthetic audit certifies all ten Decalogy layers in **3.5 ms**. MCP JSON-RPC, HTTP proxy v4, and NTP/2 binary protocol self-tests pass. Selected layer results: stego null energy **0.1764 → 0.002506** with principal cosine **1.0**; consensus cosine **0.999622** with 2 rogues isolated; JKO free-energy delta **−0.012671** with the H-theorem satisfied; Koopman spectral radius **0.94**; Lindblad CHSH **1.414214**; Yang–Mills gauge error **0.0** and UV stego suppression **100%**; MERA **16×** compression with boundary reconstruction error **1.784e-15**; 729 Heyting triples, 0 violations.

**Not measured / limits.** This is a **self-test on synthetic telemetry**, not a production deployment or an independent audit. The 3.5 ms runtime is a single machine measurement.

**Evidence.** `neuralese-sdk` `artifacts/sdk_telemetry.json` (`7c52442abe198bfc…`) · seed `20261215`.

## C13 — Pocket Lab v4.0.0 APK

**Demo.** A signed Android APK (`Neuralese_Pocket_Lab_v4.0.0.apk`, **637,776 bytes**, SHA-256 `e095aad4734accacbed80c1ecede66a6efed76ac4520aa3112d194f9c68eec01`) is built in CI and bundles the offline WebView-based demo of the cognitive bus plus the pure-JS offline `NTP` frame inspector v0.1–v0.3 (`assets/ntp_inspector.js`, 9 crypto test vectors). A lightweight check finds **no `INTERNET` permission string** in the manifest and **no `http(s)://` URLs** in `classes.dex`. The 2026-12-16 build was manually installed and run on a device; the 2026-12-20 rebuild is CI-built and archive-inspected but was **not** reinstalled on a physical device.

**Not measured / limits.** “60 FPS” in the README is a UI claim, **not measured in an artifact** by this ledger. No full network audit, no Play Store review, no security audit of the WebView bridge. Treat it as a demo, not a hardened app.

**Evidence.** GitHub release `v4.0.0` · APK hash above · 19 files, 2,101,526 bytes uncompressed. The 2026-12-16 build (`630,331` bytes, SHA-256 `a8c1e602bb1d5dfea3cfeec9ba7f6e617be6e9189f41caa71d5439929b79b708`, 18 files, 2,082,401 bytes uncompressed) was replaced in place at the same release asset on 2026-12-20.

## C14 — Hub site, film, PDFs

**Demo.** The hub site (`https://song-nguyet.github.io/`), film, and PDFs are communication artifacts. They explain the work; they are not evidence for any numerical claim. Links and screenshots on the site do not upgrade a row's status.

**Not measured / limits.** No analytics claim, no citation count, no “users” claim.

## C15 — 13-repo cognitive bus (K=3 multi-slot)

**Measured.** A 2,679,939-parameter K=3 multi-slot bus (GPT-2 + Qwen2.5-0.5B → 30-layer SmolLM2) trained on 20 tasks and evaluated on 16 unseen tasks. The artifact lists eight domain labels; the README groups them as “6 unseen domains”. The trained bus reaches **31.25% Top-1 / 68.75% Top-5** and **27.6%** mean target probability. Blind and unit-Procrustes baselines reach 0.0/0.0 and 0.0/6.25. A text-oracle upper bound reaches **68.75% / 87.5%**. The original report says post-induction prefix redaction reduced the tested 1,035-word subject-slot inversion from **100% to 0%** while retaining **68.75% Top-1** (Top-5 87.5% to 81.25%); two author reruns found **81.25% to 0%** inversion with the same Top-1 and Top-5 results.

**Not measured / limits.** Sixteen tasks and eight domain labels. The original artifact is one run. Two isolated author reruns on 2026-12-24 reproduce the bus utility and exact checkpoint hash, but both measure 81.25% raw inversion versus 100.0% in the original report; the original report did not hash its model/cache inputs, so the cause is unresolved. Prefix redaction explicitly zeros the tested subject slot, so 0% direct-slot inversion is not a privacy guarantee or a red-team result. See the [C28/C15 reproduction audit](REPRODUCTION_AUDIT_2026-12-24.md). The checkpoint is 10,721,132 bytes / 13 tensors.

**Evidence.** Original `universal-cognitive-bus` `artifacts/neuralesebench_v2_telemetry.json` (`8ca8349a75bc1348…`) · seeds `2026, 2027, 108` · checkpoint `multi_slot_3llm_cognitive_bus_v6.safetensors` · two author-rerun reports in the [UCB artifact directory](https://github.com/song-nguyet/universal-cognitive-bus/tree/main/artifacts) · full [C28/C15 reproduction audit](REPRODUCTION_AUDIT_2026-12-24.md) · not part of `make repro`.

## C16 — 5-seed T01 relay vs. real B3 Text-CoT baseline

**Measured.** Five independent training seeds (`2026..2030`) of the 30-layer `Qwen2.5-0.5B → SSPJ(r=384) → SmolLM2-135M` relay on the frozen `relay-12-heldout-v1` split (`36de4245…`) yield **33.33% Top-1** (std 10.21%, two-sided Student-*t* df=4 95% CI **[20.66%, 46.01%]**), **78.33% Top-5** (95% CI **[72.67%, 84.00%]**), mean target probability **13.95%**, and **240.94 ms/thought** on Android ARM64 CPU. Baselines on the same split: **B1** raw transfer **8.33% / 8.33%**; **B2** SVD Orthogonal Procrustes **8.33% / 8.33%** when fitted on the 24 train tasks (**33.33% / 41.67%** when fitted on 4,001 background anchor words); **B3** real Text-CoT (sender nearest-token decode over 4,015 Qwen words → ~96.9-byte UTF-8 JSON → 30-layer SmolLM2) reaches **58.33% Top-1 / 100% Top-5** at **212.77 ms/thought** for `r=384` (100% exact word recovery), and drops to **25.0% Top-1 / 50.0% Top-5** (41.67% exact word recovery) under heavy `r=48` SSPJ truncation.

**Not measured / limits.** Twelve single-token tasks on one model pair. **Negative/honest conclusion:** for single-word concepts at `r=384`, decoding to UTF-8 text (**B3**) beats the continuous 30-layer relay on accuracy, latency, and uncompressed byte size (96.9 B vs 2,304 B raw float32).

**Evidence.** `bench/run_phase2_scaling_and_redteam.py` · seeds `2026..2030` · artifact `bench/phase2_scaling_and_redteam_report.json` (`1b74aedb95dc28af…`) · schema-valid row `bench/results/nb2-internal-t01-qwen-smollm2-5seed.json`.

## C17 — 5-seed T02 1/2/3-hop scaling & strict Orthogonal Procrustes correction

**Measured.** Five seeds (`101..105`) of Residual SiLU-InfoNCE bridges across `Qwen2.5-0.5B`, `GPT-2`, and `SmolLM2-135M` on the frozen `multihop-400-heldout-v1` split (`9219335a…`) reach **100.0% / 99.75% / 99.75%** Top-1 on the 400-word split at 1, 2, and 3 hops, and **98.75% (95% CI 98.37–99.13%) → 98.40% (98.23–98.57%) → 97.70% (97.19–98.21%)** Top-1 on the full 4,015-word bank (cosine **0.8050 → 0.7477 → 0.7188**). Crucially, replacing C04's unconstrained Ridge baseline with **strict SVD Orthogonal Procrustes ($W^\top W = I$)** lifts the linear baseline to **100.0%** on the 400-word split and **97.50% / 97.75% / 97.50%** on the full 4,015-word bank (cosine **0.7073 / 0.6722 / 0.7073**).

**Not measured / limits.** Lexical single-word BPE embeddings only. **Important baseline correction to C04:** the dramatic 2-hop linear collapse in C04 (2.25%) was caused by non-orthogonal Ridge singular-value shrinkage (hubness), **not** an inherent failure of linear maps; against strict SVD Orthogonal Procrustes, the nonlinear SiLU bridge's true gain on the full 4,015-word bank is **+0.65 to +1.25 percentage points Top-1** and **+0.075 to +0.098 cosine**.

**Evidence.** `bench/run_phase2_scaling_and_redteam.py` · seeds `101..105` · artifact `bench/phase2_scaling_and_redteam_report.json` (`1b74aedb95dc28af…`) · schema-valid row `bench/results/nb2-internal-t02-multihop-5seed.json`.

## C18 — Adaptive white-box red-team (SSPJ & L26 shadow) and dual-implementation NTP v0.1 conformance

**Measured.** Across 5 seeds (`701..705`) on 400 held-out `SmolLM2-135M` 576-D vectors:
- **Fixed-rank `SSPJ(r=512)` fails against a white-box subspace-aware attacker:** placing 32 Lattice-QIM bits in surviving boundary principal modes `[480:512)` achieves **100.0%** pre-firewall stealth utility and **100.0%** post-firewall covert bit survival (vs **50.03%** for an oblivious `[512:544)` attacker).
- **Randomized-rank + boundary-dither `SSPJ-v2`** ($r_{\text{pkt}} \sim \mathrm{Unif}[r_{\min}, 512]$ plus $\sigma = 0.024$ dither on $[r_{\min}, 512)$) reduces white-box survival in `[480:512)` and `[r_min : r_min+32)` to **~49.6%–50.3%** while retaining **100.0%** (`r_min ≥ 256`) to **99.05%** (`r_min = 128`) 4,015-word retrieval Top-1 (`0.0%` RMT BBP false positives at $1.18\lambda_+$).
- **30-layer `L26` split-privacy shadow probe:** after zeroing prefix slots `0..subj_pos` at Layer 26, a white-box Ridge decoder trained on the surviving last-token state `h_L26[-1]` scores **0.0% Top-1** on 16 unseen subjects against a 1,049-word dictionary, **but 18.75% Top-5** (3/16 subjects vs 0.48% chance), showing a nonzero residual attention shadow at Top-5.
- **NTP frame v0.1 dual-implementation conformance:** pure-Python `neuralese_sdk.ntp2` (stdlib only, no Rust call) and Rust `ntp2_protocol.rs` match the 52-byte spec test vector (`4e545032021f…25d9b2f622`) byte-for-byte over live loopback HTTP (`1.27 ms` p50 pack / `1.27 ms` p50 verify) and both reject all 6 negative vectors (`tamper_1bit`, signed `NaN`, signed `+Inf`, reserved flag, missing `FLAG_MERA_16X`, reserved witness).

**Not measured / limits.** Both NTP v0.1 implementations are author-written (external third-party implementations: **0**). `SSPJ-v2` only jams `[r_min, 576)`; a white-box attacker willing to distort top semantic modes `< r_min` still faces a continuous stealth-vs-capacity trade-off rather than unconditional impossibility. And `18.75%` Top-5 shadow leakage at `L26` confirms that prefix zeroing alone is **not** formal differential privacy.

**Evidence.** `bench/run_phase2_scaling_and_redteam.py` & `bench/test_ntp_conformance.py` · artifacts `bench/phase2_scaling_and_redteam_report.json` (`1b74aedb95dc28af…`) and `demo/results/2026-12-16-android-aarch64-loopback.json` · schema-valid row `bench/results/nb2-internal-t04-adaptive-redteam-5seed.json`.

## C19 — 5-seed T05 superposition relay, 30-layer Logit Lens & NTP v0.2 (`HMAC-SHA-256-128`)

**Measured.**
- **Task `T05` (`superposition-16-heldout-v1`, SHA-256 `ed35dd5b…`, 5 seeds `3001..3005`):** On 16 unseen two-concept mixtures $q_{\text{mix}} \propto \alpha q(c_1) + (1-\alpha) q(c_2)$ evaluated against $p^* = \alpha p_B(\cdot \mid c_1) + (1-\alpha) p_B(\cdot \mid c_2)$ at a matched **1-pass** receiver budget:
  - Trained continuous superposition slot (5-seed mean): **$D_{\mathrm{KL}}(p^* \parallel \hat{p}) = 1.1292\text{ bits}$** (95% CI **[0.9930, 1.2653]**), Dual-Target Simultaneous Top-5 Recall **17.50%** (95% CI **[4.75%, 30.25%]**), Primary Top-1 **28.75%**, latency **160.04 ms/thought**.
  - `B1` raw mixture (1 pass): KL **3.6730 bits**, Dual-Top-5 **0.0%**.
  - `B2` 4,001-anchor SVD Orthogonal Procrustes mixture (1 pass): KL **1.2002 bits**, Dual-Top-5 **31.25%**.
  - `B3-Top1` greedy 1-word Text-CoT (1 pass, 90.8 B): KL **1.4180 bits**, Dual-Top-5 **25.0%**, Primary Top-1 **75.0%**.
  - `B3-Top2-1Pass` (`"<w1> or <w2>"` text prompt using top-2 words decoded by `neuralese_sdk.lens`, 1 pass, 118.8 B): KL **0.6085 bits**, Dual-Top-5 **37.5%**, Primary Top-1 **75.0%**.
  - `B0` 2-pass text ensemble (`2×` receiver compute, 337.03 ms): KL **0.0000 bits**, Dual-Top-5 **93.75%**.
- **30-Layer Human-Readable `Logit Lens` & Mixture Decomposition (`neuralese_sdk.lens`):** Non-negative orthogonal matching pursuit recovers `"France": 60.0%` + `"Germany": 40.0%` at **100.0% explained energy** on the sender vector; 30-layer Logit Lens tracing (`L0..L29`) shows punctuation/function-word gauge projections through `L0..L27` before final-layer (`L29`) semantic crystallization into `" Paris"` (`16.23%` single / `15.67%` mixture).
- **`NTP Frame v0.2` (`NTP-v0.2.md`, 76 bytes, wire `0x03`):** Zero-dependency Rust (`ntp_v02.rs`, `15.27 µs` roundtrip, verified on RFC 4231 HMAC-SHA-256 vector #2) and Python stdlib (`ntp02.py`) match the 76-byte `HMAC-SHA-256-128` + `kid` + `basis_id` + 64-packet sliding-window anti-replay test vector (`4e545032031f0100…558de2ac`) byte-for-byte and reject duplicate replay, wrong `kid`, wrong `basis_id`, 1-bit tamper, `seq_nonce=0`, and signed `NaN` frames over live HTTP.

**Not measured / limits.** Although a single continuous slot beats 1-word greedy text (`B3-Top1`) on full-posterior KL divergence (`1.129` vs `1.418` bits), **explicit 2-word text (`B3-Top2-1Pass` `"<w1> or <w2>"`) wins on both KL (`0.609` bits) and Dual-Top-5 (`37.5%` vs `17.5%`)**, because multi-token self-attention across two distinct token positions preserves competing hypotheses better than overloading a single Layer-0 vector position. `NTP v0.2` authenticates integrity and anti-replay (`HMAC-SHA-256-128`) under a pre-shared key, not payload encryption.

**Evidence.** `bench/run_t05_superposition_and_lens.py` & `bench/test_ntp_conformance.py` · artifacts `bench/t05_superposition_report.json` (`617f17de78e85284…`) and `bench/neuralese_lens_30layer_trace.json` (`16e1b62611ba1a1e…`) · schema-valid row `bench/results/nb2-internal-t05-superposition-5seed.json`.

## C20 — 5-seed T05b multi-slot (K=2) superposition relay & least-squares Tuned Lens

**Measured.**
- **Multi-slot `T05b` (`superposition-16-heldout-v1`, SHA-256 `ed35dd5b…`, 5 seeds `4001..4005`, matched 1-pass receiver budget):**
  - **`K2_factorized`** (sender factorizes the mixture into its top-2 non-negative OMP atoms, sends each atom's continuous vector through one shared relay into `[prefix, c1, " or", c2, bridge]`; 4,608 B/thought): **KL 1.0835 bits** (95% CI **[0.9853, 1.1816]**), Dual-Target Simultaneous Top-5 Recall **32.50%** (95% CI **[22.38%, 42.62%]**), Primary Top-1 **18.75%** (95% CI **[13.26%, 24.24%]**), mean pair probability mass **12.67%**, latency **279.70 ms/thought**.
  - **`K2_free`** (two independently initialised relays both read the full mixture): KL **1.1311 bits**, Dual-Top-5 **15.0%**, Primary Top-1 **8.75%**, latency **326.20 ms/thought**.
  - Against the C19 `K1_slot` 5-seed reference (KL **1.1292 bits**, Dual-Top-5 **17.5%**, Top-1 **28.75%**, **160.04 ms**), `K2_factorized` improves KL by **0.046 bits** and Dual-Top-5 by **+15.0 points**, but **loses 10.0 points Top-1** and costs **+119.7 ms/thought**.
  - Baselines recomputed in the same run: **`B3-Top2-1Pass`** (`"<w1> or <w2>"` text prompt, 1 pass, **268.67 ms**) reaches **KL 0.6085 bits**, Dual-Top-5 **37.5%**, Primary Top-1 **75.0%**, pair mass **22.95%**; **`B0`** 2-pass text ensemble (`2×` receiver compute) reaches **KL 0.0000 bits**, **93.75% / 93.75%**, pair mass 33.54%.
  - **Conclusion:** giving the continuous channel two Layer-0 slots narrows but does **not** close the gap; explicit 2-word text (`B3-Top2-1Pass`) still wins on KL, Primary Top-1, Dual-Top-5 and latency.
- **Least-squares affine Tuned Lens (`neuralese_sdk`-style 30-layer `SmolLM2-135M`):** For every layer `l ∈ 0..28`, ridge-fit `h_29 ≈ A_l [h_l; 1]` on **400 training prompts / 3,638 token positions** (subjects disjoint from held-out words) and decode through the model's final RMSNorm + tied unembedding; evaluate on **28 prompts / 112 positions**, position 0 excluded. At **L28**: KL **2.3173 → 0.1764 bits**, Top-1 agreement **82.14% → 93.75%**. At **L26**: KL **6.8138 → 0.3625 bits** (agreement 75.89% → 76.79%; function/punctuation Top-1 88.39% → 59.82%). At **L0**: KL **16.8198 → 5.1464 bits** (agreement 0.89% → 37.5%), and L4–L12 remain **2.32–2.63 bits**. The tuned lens makes early layers far more readable than raw Logit Lens, but low-layer distributions are still not semantically faithful to the final layer.

**Not measured / limits.** Internal single model, single receiver, 16 held-out mixtures, 5 seeds; the `" or"` connector is a text token shared by all K=2 rows. `K2_factorized` uses the sender's top-2 OMP atoms (the same sender atomization as `B3-Top2`). The tuned lens is the closed-form least-squares variant (Belrose et al., 2023 use KL-trained translators), covers 112 evaluation positions and does not model the 38.55 MB translator file (SHA-256 `69164e31…`, not committed). No external independent reproductions.

**Evidence.** `bench/run_t05b_multislot_and_tuned_lens.py` · artifact `bench/t05b_multislot_tuned_lens_report.json` (`3162287fc613da61…`) · chart `assets/t05b_multislot_and_tuned_lens.png` · schema-valid row `bench/results/nb2-internal-t05b-multislot-k2-5seed.json`.

## C21 — T04b L26 causal-shadow scrubbing vs adaptive attackers (honest negative trade-off)

**Measured.** On the frozen `ucb-16-heldout-v1` split (`6c8b7aa9…`, 5 seeds `801..805`), after L26 prefix redaction of the 30-layer split inference (C18), a defender-side linear scrub (removing top-`k` principal subject-variation directions per template position, fit on 300 background subjects disjoint from evaluation) or Gaussian noise is tested against **adaptive** Ridge attackers re-trained on the scrubbed states:
- **A1** (C18 protocol: Ridge on the 20 train items) reaches **18.75% Top-5** on 16 unseen subjects against a 1,049-word dictionary; it stays **18.75%** under every projection and noise setting except `noise_1.0` (15.0%).
- **A2** (stronger: Ridge on 300 extra background subjects) drops from **13.75%** (95% CI **[7.26%, 20.24%]**, median rank 76.4) with no defense to **10.0%** (95% CI **[3.06%, 16.94%]**, median rank 100.6) at **`proj_k8`**, at the cost of utility Top-1 **68.75% → 67.5%** (98.2% retained) and Top-5 **81.25% → 76.25%** (unredacted reference Top-1 68.75% / Top-5 87.5%).
- Aggressive settings reduce A2 Top-5 further — **8.75%** at `proj_k64` (utility Top-1 53.75%), **5.0%** at `proj_k128` (36.25%), **3.75%** at `proj_k32+noise_0.5` (42.5%), **2.5%** at `noise_1.0` (25.0%, A1 15.0%) — but all remain far above **0.477%** chance and destroy downstream utility.
- **Conclusion:** defender-side linear scrubbing **trades a small amount of leak for a disproportionate loss of utility**; no tested setting removes the L26 shadow at usable utility. This is evidence *against* treating prefix zeroing + linear scrub as a privacy guarantee.

**Not measured / limits.** Linear attackers only — a non-linear attacker could recover more; the defense is **not** differential privacy. Sixteen evaluation subjects, so one subject is 6.25 points; dictionary 1,049 words; single model, single layer (L26), single split; defender/attacker background sets are fixed at 300 subjects per seed. Self-reported internal run; external independent reproductions: **0**.

**Evidence.** `bench/run_t04b_shadow_scrub.py` · artifact `bench/t04b_shadow_scrub_report.json` (`1417ace8e9a00b9f…`) · chart `assets/t04b_shadow_scrub_pareto.png` · schema-valid row `bench/results/nb2-internal-t04b-shadow-scrub-5seed.json`.

## C22 — NTP frame v0.3 (`ChaCha20-Poly1305` AEAD + `HKDF-SHA-256`)

**Measured.**
- **`NTP Frame v0.3` (`NTP-v0.3.md`, 76 bytes, wire `0x04`):** same 44-byte header + 16-byte payload + 16-byte tag layout as v0.2, but the 16-byte MERA payload is **encrypted** with RFC 8439 `ChaCha20-Poly1305` (header authenticated as AAD; constant-time Poly1305 tag check before decryption) and subkeys (`aead_key`, `nonce_iv`, `commit_key`) are derived with RFC 5869 `HKDF-SHA-256` salted with `le16(kid) || le64(basis_id)`; per-frame nonce is `nonce_iv XOR (0^32 || le64(seq_nonce))`; 64-packet sliding replay window.
- **Dual implementation conformance:** zero-dependency Rust (`ntp_v03.rs`) and pure-Python stdlib (`ntp03.py`) both pass RFC 5869 / RFC 8439 known-answer tests and reproduce the 76-byte seq-1 test vector (`4e545032041f0100…e313a0`) byte-for-byte; the ciphertext differs from the v0.2 cleartext payload; Rust↔Python live HTTP interop (`/v2/ntp03-pack`, `/v2/ntp03-verify-unpack`) passes, including stateful replay rejection.
- **Negative vectors:** both implementations reject all **13** v0.3 vectors (duplicate replay of `seq_nonce=1`, 1-bit header tamper, 1-bit ciphertext tamper, 1-bit tag tamper, wrong `kid`, wrong `basis_id`, `seq_nonce=0`, reserved flag, missing `FLAG_MERA_16X`, reserved witness bit, signed `NaN` payload, signed `+Inf` payload, CHSH-policy witness violation). Combined v0.1/v0.2/v0.3 conformance runner rejects 25 audit events.
- **Third-party wire-level check (2026-12-17):** Pactrover (an AI agent; credited with consent) reports that it wrote an independent Python decoder from the draft at `0307e54` without reading either reference implementation or the conformance runner. It reproduced the 76-byte seq-1 vector, all three HKDF values and decrypted payload `8135983fd95dbbbe193cfe3bccccf93a`, and rejected all 608 single-bit mutations, replay, `seq_nonce=0`, and separately tagged frames with reserved flags/witness bits, CHSH/Heyting policy violations or `NaN`/`±Inf` payloads. Scope: it used the §5 decimal floats and `phase_commit` as inputs, so this verifies the wire framing/AEAD/negative policy, **not** an end-to-end MERA projection/phase-quantization derivation, and it is **not** a security audit or expert review. Evidence: [Issue #1 comment](https://github.com/song-nguyet/song-nguyet.github.io/issues/1#issuecomment-7798283389); the reported script was re-run by the maintainer on 2026-12-22 with `python3 -I` (PASS).

**Not measured / limits.** Pre-shared key only (no Diffie–Hellman, no forward secrecy); `nonce_iv` is deterministic from `(IKM, kid, basis_id)`, so the sender must never reuse `seq_nonce` under the same key or confidentiality breaks; the 44-byte header metadata remains cleartext; replay protection is a receiver-side in-memory 64-packet window; the witness is self-asserted; payload is fixed at 4 floats; the default internal IKM is a public test key; both reference implementations are author-written, and the single third-party wire check shares the §5-input limitation above; with no independent end-to-end implementation, formal verification or side-channel audit.

**Evidence.** [`NTP-v0.3.md`](NTP-v0.3.md) · `bench/test_ntp_conformance.py` · `neuralese-sdk` `crates/neuralese-sdk-core/src/ntp_v03.rs` + `python/neuralese_sdk/ntp03.py` · test vector above · [Issue #1 wire check](https://github.com/song-nguyet/song-nguyet.github.io/issues/1#issuecomment-7798283389).

## C23 — T06 cross-family bridge matrix (8 models, 5 families, 56 directed pairs)

**Measured.** On the frozen `bridge-8model-v1` split (`7f59682c…`: 3,798 shared single-token words, 3,398 train pool / 400 held-out), strict SVD Orthogonal Procrustes was fitted on 2,048 train words per seed (seeds `301..305`) for all 56 directed pairs among 8 open-weight embedding tables from 5 families: Qwen2.5-0.5B/1.5B (896/1536-D), GPT-2/GPT-2-medium (768/1024-D), SmolLM2-135M/360M (576/960-D), Pythia-160M-deduped (768-D), and TinyLlama-1.1B-Chat (2048-D).

- **Held-out 400-word bank** (5-seed macro mean over 56 pairs): Top-1 **98.9063%** (95% CI **[98.8556, 98.9569]**), Top-5 **99.8554%**, Top-10 **99.9214%**, cosine **0.5379**; pair range Top-1 **93.8–100.0%**. Same-family 6 pairs **100.0%** Top-1; cross-family 50 pairs **98.775%** (CI [98.7183, 98.8317]).
- **Full 3,798-word bank**: Top-1 **82.5571%** (CI **[82.1795, 82.9348]**), Top-5 **98.7839%**, Top-10 **99.3893%**; same-family **99.5833%** vs cross-family **80.514%** Top-1. Pair range **22.65–100.0%**; **29/56** pairs reach ≥90% Top-1, **42/56** ≥80%, **49/56** ≥50%. The seven pairs below 50% all target TinyLlama or Pythia (e.g. `qwen25_15b → tinyllama_11b` **22.65%** full-bank Top-1 but **97.85%** Top-5 and **98.05%** held-out Top-1); three pairs reach **100.0%** full-bank Top-1 (GPT-2 ↔ GPT-2-medium and SmolLM2-360M → SmolLM2-135M).
- **B1 raw control** (truncate/zero-pad, unit-normalized): held-out Top-1 **0.2991%**, Top-5 **1.2634%**, Top-10 **2.5804%**, cosine **0.0012**; full-bank Top-1 **0.0446%**, Top-5 **0.1875%**. **B2** is the main method above. **B3** is not applicable (the surface word is identical in both tokenizers, so text lookup would trivially reach 100% while measuring no geometry); **B0** is not defined.
- **Cost.** **0.1094 ms/word** for mapping + 400-word retrieval on CPU (Android 13 aarch64, Python 3.14.10, NumPy 2.5.5); full run **751.1 s** for 280 fits/evaluations. Fit time is excluded.

**Not measured / limits.** Embedding geometry only: no transformer forward pass, no sentence translation, no semantic composition, no 30-layer relay on the extra models, and no comparison to text reasoning. The bank is frequency-biased by construction (ASCII alphabetic single-token leading-space words length ≥4 shared by all 8 tokenizers); six models are sliced to embedding rows 0–16,383 while Pythia and TinyLlama use full tables. Held-out Top-1 is on a 400-word bank (chance 0.25%), while the full-bank Top-1 (82.56%) is the harder retrieval number; both are reported side by side. The five seeds vary only the 2,048-word fit subset on one frozen split, so the tight CIs describe subset sensitivity, not dataset variability. Same-family pairs are two sizes of the same model family and share tokenizer/training lineage; the 50 cross-family pairs are the cross-family evidence. Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/run_t06_cross_family_matrix.py` · split `bench/splits/bridge_8model_v1.json` (`7f59682cac28e69dff84f1cba30b87901b39daa92bfeb60a2ed7bec2057d44be`) · artifact `bench/t06_bridge_matrix_report.json` (`d334030a2870de3fcd0dbe8a5fdab277ef44e6fe13aaac7ae8072ad6ff5ea616`) · chart `assets/t06_cross_family_bridge_matrix.png` · result `bench/results/nb2-internal-t06-bridge-matrix-8model-5seed.json` · commit `e0975ef`.

## C24 — CAUSAL-RELAY-01: 5-seed causal audit & circuit map (static Qwen2.5-0.5B emb → 30L SmolLM2-135M)

**Measured.** On the frozen word-disjoint `relay-causal-audit-v1` split (`7296a9ec…`: 64 train / 48 held-out items across 4 relation families `opposite` 24, `past` 12, `capital` 6, `category` 6; 24 within-family pairs; 3,820 / 4,015 leak-free background rows; 5 seeds `4101..4105`), the continuous relay slot is tested via symmetric slot swaps, zero/Gaussian null controls, edge-level attention knockouts (`q=T-1 → k=slot` vs control key `s_pos // 2`), and layer-29 residual patching (`h_29[s]`):

- **Confirmatory hypotheses (Holm-adjusted sign-flip p-values across 4 tests; 10,000 stratified bootstrap resamples, 20,000 sign-flip draws):**
  - **H1 (`Δ_sym`, threshold `0.20` nats): SUPPORTED** — **+4.6391 nats** (std 0.1690, seed-*t* 95% CI **[+4.4292, +4.8489]**, item bootstrap CI **[+3.9144, +5.3060]**, 5/5 positive, Holm *p* = **0.0002**).
  - **H2 (`Δ_null`, threshold `0.25` nats): SUPPORTED** — **+5.2098 nats** (std 0.1482, seed-*t* **[+5.0257, +5.3939]**, boot **[+4.6311, +5.8233]**, 5/5 positive, Holm *p* = **0.0002**).
  - **H3 (`drop_slot`, threshold `0.10` nats + co-primary `drop_slot − drop_ctrl > 0`): SUPPORTED** — `drop_slot` **+4.1356 nats** (std 0.1442, seed-*t* **[+3.9565, +4.3147]**, boot **[+3.4674, +4.7631]**, 5/5 positive, Holm *p* = **0.0002**); control key `drop_ctrl` **−0.1316 nats** (0/5 positive); specificity diff **+4.2672 nats** (seed-*t* **[+4.0927, +4.4417]**, boot **[+3.5806, +4.9024]**, 5/5 positive).
  - **H4 (`R_slot(29)`, threshold `0.05` nats): NOT SUPPORTED** — **+0.0447 nats** (std 0.0121, seed-*t* **[+0.0296, +0.0597]**, boot **[+0.0183, +0.0719]**, 5/5 positive, Holm *p* = **0.00355**); fails `threshold_met` (0.0447 < 0.05; per-seed `+0.044, +0.028, +0.059, +0.038, +0.054`). Threshold was not relaxed post hoc.
- **Per-family heterogeneity (`H1` / `H2` / `H3` mean nats):** `opposite` **+6.788 / +6.720 / +6.036**; `past` **+3.706 / +5.310 / +3.370**; `category` **+2.452 / +2.336 / +2.087**; **`capital` +0.098 / +1.842 / +0.116** (weak identity swap sensitivity on capitals despite positive null contrast).
- **Reference conditions & baselines (48 held-out):** `gold` relay slot **24.17% Top-1** ([20.24, 28.09]) / **50.0% Top-5** ([47.41, 52.59]), mean prob **8.80%**; `donor` **0.83% / 7.50%** (0.94%); `zero` **0.0% / 2.08%** (0.12%); `gaussian_mean` **0.0% / 3.13%** (0.28%). Top-1 answer-switch rate **85.0%** ([73.67, 96.33]); gold beats donor rank **89.58%** ([87.75, 91.41]). Baselines: `B0` 0-hop text oracle **25.0% / 58.33%** (12.85%); `B3` text relay `r=384` **25.0% / 58.33%** (100% exact decode, **94.98 B**, 226.49 ms); `B2` background Procrustes (3,820 rows) **18.75% / 39.58%**; `B2` 64-train Procrustes **2.08% / 6.25%**; `B1` raw **0.0% / 2.08%**. Thus, **the slot is strongly causally read, yet still does not outperform 95-byte UTF-8 text (`B3`)**.
- **Exploratory circuit map (16-item subset, Holm-adjusted within each curve; subset `Δ_sym = +4.6266` nats) & cross-family swap:**
  - Residual patching shows a clean handoff: `R_slot(l)` stays near 100% (`~4.63` nats) through `L0–L18` (Holm *p* < 0.05 on `L0–L28`) and falls to `0.0625` (`L29`) and `0.0` (`L30`), while `R_final(l)` stays near `0.0` through `L18` and climbs across `L19–L30` (Holm *p* < 0.05 on all 12 layers `L19–L30`) to `4.588` (`99.2%`, `L29`) and `4.627` (`100.0%`, `L30`).
  - Single-layer attention knockout (`q=T-1 → k=slot`) identifies **6 Holm-significant positive layers `[11, 16, 20, 22, 23, 24]`**, peaking at **`L20` (+0.724 nats, 15.7%)**, **`L22` (+0.701, 15.1%)**, **`L23` (+0.621, 13.4%)**, and **`L24` (+0.464, 10.0%)** — converging on the same transition window as residual patching.
  - Cross-family exploratory contrast (§5.5 single-prompt): **+6.2113 nats** ([+5.9083, +6.5143]); secondary two-prompt variant: **+5.3953 nats** ([+5.1744, +5.6163]).
- **Verification checks:** All hook manipulation checks and subset-profile boundary identities (`R_slot(0)=Δ_sym`, `R_slot(30)=0`, `R_final(0)=0`, `R_final(30)=Δ_sym`, no-hook vs stock, partial continuation, full downstream KO) passed with **0.0** max absolute deviation (`tol = 1e-4`). Unit test suite `bench/test_causal_relay_audit.py`: **10/10 OK**.

**Not measured / limits.** Static Qwen2.5-0.5B token-embedding sender only (NO Qwen transformer layers run); 48 one-token held-out items sharing the same 4 prompt templates as train (only lexical items are disjoint, not relation types; `capital` swap effect is near zero); single model pair on Android ARM64 CPU; attention knockout can be off-distribution and residual patching does not establish circuit completeness/exclusivity. Two literal pseudocode deviations discovered in the frozen split prior to training/eval are disclosed in `report["protocol_deviations"]` (curated list pair order vs sorted greedy pairing; `rng.choice(..., replace=False)` vs `rng.permutation`). Restart-safe `--seed-dir/--only-seed/--aggregate-only` checkpointing ran the 5 independent seeds across two single-threaded `OPENBLAS_NUM_THREADS=1` workers (`runtime_seconds = 3757.52` summed seed wall time); `run1..run4` interruptions are disclosed in `report["provenance_note"]`. Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/run_causal_relay_audit.py` · spec `docs/superpowers/specs/2026-12-22-causal-relay-audit-design.md` · split `bench/splits/relay_causal_audit_v1.json` (`7296a9ec77ef74109407b5347fa620700feed0ada9d223fbe2b882274f2951c9`) · report `bench/causal_relay_audit_report.json` (`9e7c6ad8b1aec3e698be5b0f3b308575704ce32d9f1036d4aba603257f37171b`) · per-item `bench/causal_relay_audit_per_item.json` (`0989fb28af2ab71dd0ea0512f6ce4ebb2ad67578db4d858d6532dfbb61b812d7`) · figure `assets/causal_relay_audit.png` (`9fa3504ae20d79a96d6816bd35d223b10a5acd08ded69b948ad37e695a166199`).

## C25 — CAUSAL-RELAY-02: 5-seed contextual-sender audit (real 24L Qwen2.5-0.5B → 30L SmolLM2-135M, honest negative result)

**Measured.** Using a memory-safe BF16 layer-streaming extractor (`bench/qwen25_streaming.py`, verified exact Qwen2 Q/K/V biases, `rope_theta=1e6`, tied `lm_head`: `"The capital of France is" → " Paris"`, `"Bob gave the card to Ann. The card now belongs to" → " Ann"`), **all 24 real transformer layers** of `Qwen/Qwen2.5-0.5B` (`060db649…`, `model.safetensors` `88c14255…`) extracted last-token (`.`) contextual states (`L0, L6, L12, L18, L24`) across the frozen word-disjoint `relay-contextual-audit-v2` split (`9cf08655…`: 64 train / 64 held-out = 32 minimal pairs across `neg_polarity`, `role_binding`, `update_overwrite`, `context_anchor`; 192 disjoint background sentences; `L0` pair L2 diff **0.0000**, `L24` pair L2 diff **13.650** with cosine **0.9781**). Training the exact same `ResidualSiLUBridge + CrossFamily30LayerRelay` recipe across 5 seeds (`5101..5105`) **fails to transfer contextual minimal-pair bindings**:

- **Confirmatory hypotheses (Holm-adjusted sign-flip p-values across 4 tests; 10,000 stratified bootstrap resamples, 20,000 sign-flip draws):**
  - **H1 (`Δ_sym(L24)`, thr `0.20` nats): NOT SUPPORTED** — **−0.0453 nats** (seed-*t* **[−0.0723, −0.0183]**, boot **[−0.0719, −0.0217]**, **0/5** positive, Holm *p* = 0.0004). Per-family: `neg_polarity` −0.027, `role_binding` +0.004, `update_overwrite` −0.040, `context_anchor` −0.118.
  - **H2 (`Δ_sym(L24) − Δ_sym(L0)`, thr `0.20` nats): NOT SUPPORTED** — **−0.0453 nats** (**0/5** positive; `L0` static `.` is exact **+0.0000 nats**, switch **0.00%**).
  - **H3 (`drop_slot(L24)`, thr `0.10` nats + co-primary `diff > 0`): NOT SUPPORTED** — **−0.0269 nats** (ctrl **−0.0007**, diff **−0.0262**, **1/5** positive).
  - **H4 (`log P(L24) − log P(B3-Top1)`, thr `0.0` nats): mechanically true (+1.1030 nats, `[+0.6005, +1.6056]`, 5/5, Holm *p* = 0.0033), but NOT evidence of contextual transfer — baseline-prior artifact.** On `role_binding`, where the base Qwen2.5-0.5B sender solves **16/16 (100%)** exactly, `H4` is **−2.2717 nats** (text wins strongly). On the other 3 families, the non-instruct base model emitted fill-in-the-blank `"______"` / `"now"`, pulling `B3-Top1` to `logP = −8.557` (`0.0% Top-1`) while `L24` (`−7.454`) stayed barely above zero-context `L0` (`−7.647`, `+0.193 nats`).
- **Secondary & exploratory:**
  - `L24` gold **0.00% Top-1 / 0.94% Top-5** (`pair_acc = 50.31%`, switch `18.12%`); `L18` **0.00% / 0.31%** (`Δ_sym = −0.0208 nats`); `L0` **0.00% / 1.25%** (`pair_acc = 50.00%`).
  - `B0` 0-hop oracle text **48.44% Top-1 / 78.13% Top-5** (`logP = −2.913`) — proving SmolLM2-135M *can* solve these contextual prompts directly. `B3-Blind4` (4-token blind Qwen continuation) beats `L24` (**3.13% / 28.13%**, `logP = −7.338`). `B3-Content` (`0.0% / 6.25%`, `−7.810`), `B1` raw `L24` (`0.0% / 0.0%`, `−9.320`).
  - **5-layer Procrustes sweep (`L0, L6, L12, L18, L24`, 192 bg rows):** **0.0% Top-1 / 0.0% Top-5** at every layer (`logP −9.45` to `−9.49`).
  - **`EXP_dual_role` (`role_binding`, 16 items, same single vector):** `giver > receiver = 50.0%` (chance), `both roles simultaneous = 8.75%` (`[1.81%, 15.69%]`).

**Conclusion & limits.** Unlike `C24` (context-free lexical embeddings, `+4.64 nats`), **the same single-slot 8-epoch relay recipe fails completely on real anisotropic contextual last-token (`"."`) hidden states** (`pair_cos = 0.9781`, only 192 unaligned sentence-end background states, tiny 64-item train set). This directly motivates testing centered/whitened residual deltas, multi-token prefix-tuning / KV-bridge slots, and instruct-tuned senders for `B3-Top1` in future work — and illustrates why causal swap/KO controls (`H1–H3`) are mandatory to catch misleading log-prob margin artifacts (`H4`). Single model pair, synthetic minimal pairs, base model without instruct tuning; `runtime_seconds = 4608.73` summed per-seed wall time across restart-safe checkpoints. Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/run_causal_relay02.py` · `bench/qwen25_streaming.py` · `bench/build_causal_relay02_split.py` · spec `docs/superpowers/specs/2026-12-23-causal-relay-02-contextual-sender-design.md` · split `bench/splits/relay_contextual_audit_v2.json` (`9cf086557cd68b9eb46d9ae53fe980e686392d24dde53593547091cda8bc6bc0`; superseded pre-eval draft `relay_contextual_audit_v1.json` lacked a non-empty receiver bridge) · report `bench/causal_relay_02_report.json` (`b6a6c96114717af2526f9e03f591caab54a12fe022ef4952dd45a98ff455720b`) · figure `assets/causal_relay_02.png` (`f32c4f698ffc89c1784d961d853962d25c29bcbe85cb4e3bb6b5a07b66aad324`).

## C26 — CAUSAL-RELAY-03: answer-cue contextual relay with train-only centering & leak-free `W_lex` (`K=1` vs `K=2`)

**Measured.** Keeping the exact same frozen `relay-contextual-audit-v2` split (`9cf08655…`, 64 train / 64 held-out minimal pairs) and the same `Qwen2.5-0.5B` (24L BF16) → `SmolLM2-135M` (30L) model pair as `C25`, this controlled follow-up replaces blind `"."` states and the 192-sentence bridge with **(a)** answer-cue `oracle_text` last-token hidden states (`L12, L18, L24`), **(b)** global train-only mean centering (`μ_tr`, no held-out leak, no test-time family label), and **(c)** leak-free strict SVD Orthogonal Procrustes `W_lex` fitted on **3,957** matched BPE words disjoint from all held-out content/target/alt words. Runner `bench/run_causal_relay03.py` was committed (`19248df`) before any seed ran (5 seeds `6101..6105`, Holm across 4 confirmatory tests, 10,000 stratified bootstrap resamples, 20,000 sign-flip draws):

- **Pre-relay diagnostic (0 task-trained params, binary target cosine in SmolLM2 embedding space):** `oracle_text` + `μ_tr` + `W_lex` climbs monotonically across Qwen depth — **57.8%** (`L12`) → **62.5%** (`L18`) → **71.9%** (`L24`; `neg_polarity` **94%**, `role_binding` **81%**, `update_overwrite` **69%**, `context_anchor` 44%). Note: injecting that unadapted zero-shot vector directly into SmolLM2 Layer 0 still gives **0.0% Top-1 / 0.0% Top-5** (`Δ_sym = −0.044` to `+0.043 nats`), showing that the Layer-0 relay adapter is needed to translate the signal.
- **Confirmatory hypotheses (5 seeds `6101..6105`):**
  - **H1 (`Δ_sym(K1)`, thr `0.20` nats): SUPPORTED** — **+0.2320 nats** (seed-*t* **[+0.1145, +0.3496]**, boot **[+0.1179, +0.3460]**, **5/5** positive, Holm *p* = **0.0138**). Reverses `C25` (`−0.0453`, 0/5) by **+0.277 nats**.
  - **H2 (`K1 − raw_L24`, thr `0.20` nats): NOT SUPPORTED** — **+0.1894 nats** (seed-*t* **[+0.0718, +0.3069]**, boot **[+0.0539, +0.3216]**, 5/5, Holm *p* = 0.0567; fails `threshold_met` and `holm_p_lt_0_05`).
  - **H3 (`drop_slot(K1)`, thr `0.10` nats + co-primary `diff > 0`): NOT SUPPORTED** — **+0.1087 nats** (seed-*t* **[+0.0297, +0.1877]**, boot **[+0.0425, +0.1696]**, 5/5, Holm *p* = **0.05025**); `drop_ctrl` **+0.0067**, co-primary specificity diff **+0.1020 nats** (`[+0.0254, +0.1787]`, 5/5, **PASS**), but overall H3 misses `holm_p_lt_0_05` by 0.00025.
  - **H4 (`K2 − K1`, thr `0.05` nats): NOT SUPPORTED** — **+0.0141 nats** (seed-*t* **[−0.2049, +0.2332]**, boot **[−0.0809, +0.1143]**, 2/5, Holm *p* = 0.831).
- **Sharp per-family split (`Δ_sym` nats: `K1` / `K2` / `raw_L24`):** **`neg_polarity` +0.579 / +1.120 / +0.013** · **`role_binding` +0.645 / +0.534 / +0.055** · `update_overwrite` **−0.046 / −0.259 / +0.017** · `context_anchor` **−0.250 / −0.410 / +0.086**. Strong positive causal binding emerges on negation polarity (`K2` `+1.120 nats`, `KO +0.611`) and 2-entity role binding (`K1` `+0.645`, `KO +0.340`), while `update_overwrite` and `context_anchor` remain negative and drag the 4-family average down.
- **Accuracy & secondary metrics (64 held-out):** `K1`: **0.62% Top-1 / 7.50% Top-5** (`logP −6.526`, `pair_acc 53.75%`, switch **40.00%**, `dual_role` both **8.75%**). `K2` (`[L18, L24]`): **1.56% / 10.94%** (`logP −5.856`, `pair_acc 51.88%`, switch **50.62%**, `dual_role` both **12.50%**; `EXP_K2_delta_sym = +0.2461 nats`, `[+0.0468, +0.4454]`, 5/5). Reference `B0` 0-hop oracle text remains **48.44% / 78.13%** (`logP −2.913`); Qwen base `oracle_text` exact match is **29.69%** (100% on `role_binding`).

**Not measured / limits.** Uses answer-aligned `oracle_text` position (not blind `"."` summary compression as in `C25`); 64 held-out minimal pairs sharing the 4 templates with train; `K1`/`K2` Top-1 (`0.62%–1.56%`) remains far below `B0` (`48.44%`) and Qwen `role_binding` text (`100%`). Thresholds were not relaxed for `H2` (+0.1894 vs 0.20) or `H3` (Holm *p*=0.05025 vs 0.05). `runtime_seconds = 3671.6` summed per-arm wall time across restart-safe checkpoints. Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/run_causal_relay03.py` (pre-registered `19248df`) · split `bench/splits/relay_contextual_audit_v2.json` (`9cf086557cd68b9eb46d9ae53fe980e686392d24dde53593547091cda8bc6bc0`) · report `bench/causal_relay_03_report.json` (`a21554cbb7bcc9cf4acd654990b0b3927ed68153d88fd212c95f97b5a137a311`) · figure `assets/causal_relay_03.png` (`9238c19828a05ab6986a45250091721b44f6418eedc2432b852500b2df11acb7`).

## C27 — CAUSAL-RELAY-04: cross-family residual-stream model stitching (`3×11` phase diagram, `L24/L28/L30` & OOT passive voice)

**Measured.** Pre-registered at `934fe0b` over `relay-contextual-audit-v2` (`9cf08655…`, 64 held-out minimal pairs) plus a brand-new frozen out-of-template probe `relay-oot-paraphrase-v1` (`f1d3f54e…`, 24 unseen passive-voice/paraphrase pairs, strictly word-disjoint from train). Analytical backward through `SmolLM2` partial layers passed finite-difference verification before training (`L30: 0.001455`, `L28: 0.015467`, `L24: 0.019106`):

- **Zero-shot `3×11` cross-family stitching phase diagram (0 task-trained params, `α=0.50`, `μ_tr` ctr, leak-free 3,957-word `W_lex`):** Binary pair accuracy concentrates sharply in a **late-layer funnel (`S L24 → D L24..L30`)**: `S L12` stays flat (`48.4%–54.7%`, `0% T1`); `S L18` rises to `60.9%–62.5%` at `D26..D30` (`3.1% T1` at `D30`); **`S L24`** climbs **`48.4%` (`D00`) → `45.3%` (`D12`) → `53.1%` (`D22`) → `60.9%` (`D24/D26`) → `62.5%` (`D28`, `6.25% T1 / 9.38% T5`) → `65.6%` (`D29`, `6.25% / 7.81%`) → `71.9%` (`D30`, `3.13% / 6.25%`)**. On the `L24→L28` `α`-sweep, `α=0.50` maximizes `logP` (`−7.235`, `6.25%/9.38%`), `α=0.75` peaks accuracy (`6.25%/10.94%`, `65.6%` bin), beating `α=0.0` (`50.0%`, `0% T1`) and `α=1.0` (`64.1%`, `1.56% T1`, `logP −10.704`).
- **Pre-registered confirmatory hypotheses on primary `S_L28` (5 seeds `7101..7105`, 16 epochs, `lr=0.015`, 516k-param stitcher) — ALL 4 FAIL honestly:**
  - **H1 (`Δ_sym(S_L28)`, thr `0.50`):** `+0.0732 nats` (`[−0.0570, +0.2035]`, 3/5) → **FAIL**.
  - **H2 (`S_L28 − S_L28_no_sender`, thr `0.50`):** **`−2.5245 nats`** (`[−4.1915, −0.8575]`, 0/5) → **FAIL** (`S_L28` `logP −10.863` overfits 64 items harder than zero-sender `−8.338`).
  - **H3 (`Δ_sym_OOT(S_L28)`, thr `0.20`):** `+0.1069 nats` (`[−0.0951, +0.3090]`, 3/5) → **FAIL**.
  - **H4 (`S_L28 − S_L30`, thr `0.10`):** `−0.7124 nats` (`[−1.9717, +0.5469]`, 1/5) → **FAIL**.
- **Crucial exploratory finding — `S_L24` (6 real receiver layers) outperforms `S_L28` (2L) and `S_L30` (0L) sharply:** **`EXP_S24_delta_sym = +0.9665 nats`** (`[+0.8045, +1.1285]`, boot `[+0.7026, +1.2244]`, **5/5 positive**!) — **`neg_polarity +2.5973`**, **`role_binding +0.8095`**, **`update_overwrite +0.5827`** (first positive overwrite result across `C25–C27`!), `context_anchor −0.1234`! `S_L24` reaches **`61.88%` in-template bin acc** (`5.31% T5`) and **`61.67%` OOT passive-voice/paraphrase bin acc** (vs `S_L28` `53.1% / 49.2%`, `S_L30` `49.1% / 52.5%`, `S_L28_no_sender` `50.0% / 50.0%`). `S_L28_raw_noc` (`+0.2783`, 5/5) also beats `S_L28` centered (`+0.0732`).
- **OOT baseline note:** On `relay-oot-paraphrase-v1`, Qwen2.5-0.5B base gets `33.33%` exact (`8/8` temporal paraphrase, `0/8` passive role binding, `0/8` intensifier negation); SmolLM2 `B0` OOT gets `29.17% T1 / 50.0% T5` (in-template `B0`: `48.44% / 78.13%`).

**Not measured / limits.** Because `S_L24` was exploratory (not the preregistered primary arm `S_L28`), `H1–H4` remain **NOT supported** and are **not** retroactively reassigned. Over-parameterized 16-epoch training on 64 rows washed out zero-shot `W_lex`'s `6.25%` Top-1 (`S_L28` `0.0% T1`), showing that low-rank / early-stopped / KL-regularized late-layer stitching at **`L24`** is the clear next hypothesis. Requires white-box receiver residual-stream access. Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/run_causal_relay04_stitching.py` · `bench/build_causal_relay04_oot_split.py` (pre-registered `934fe0b`) · splits `bench/splits/relay_contextual_audit_v2.json` (`9cf08655…`) + `bench/splits/relay_oot_paraphrase_v1.json` (`f1d3f54ed21469d3ba02a4a14d3c053c87a0f1c60d9e51993b84a6a60acf5a54`) · report `bench/causal_relay_04_report.json` (`4e9657940aa452d3f31abbd5c9bdd3fe023aecc71b0c80604cdd154049455747`) · figure `assets/causal_relay_04_stitching.png` (`49df7248d6f6983c879a32239a3622604b8ff02d072577b89608528f799e1e54`).

> **Erratum (disclosed 2026-12-23 during `CAUSAL-RELAY-05` pre-registration):** `ResidualStitcher` in `C27` actually has **893,505** total trainable parameters (`W0` alone is 516,096), `W_lex` (`3,957` rows) included two OOT targets (`jack`, `nick`), and `partial_fwd_bwd_last` had a silent `d_k_rep` transpose bug (`(0,2,1)` then `(1,0,2)` turned `(H,T,D)` into `(D,H,T)`, silently reshaping to `(T,kv,g,D)` because `T·H·D == D·H·T`). `C27`'s zero-shot `3×11` phase diagram, `α`-sweep, and `S_L30` (0L) are **unaffected**; `jko-neuralese/python/train_smollm2_30layer_latent_cot.py` (`C01/C03`) is **clean** (`(2,0,1)`). All three items are fixed in **`C28`** below.

## C28 — CAUSAL-RELAY-05: low-rank `LoRA-r8` KL-anchored stitching at `L24` (with `d_k_rep` fix & leak-free `W_lex_v5`)

**Measured.** Pre-registered at [`3525c47`](https://github.com/song-nguyet/song-nguyet.github.io/commit/3525c47) (`sig=0fefe0794d4a1a05`) over `relay-contextual-audit-v2` (`9cf08655…`, 64 held-out minimal pairs) + `relay-oot-paraphrase-v1` (`f1d3f54e…`, 24 unseen passive-voice/paraphrase pairs), using **`W_lex_v5` (`3,955` clean shared BPE words; excludes all `v2` held-out AND all OOT target/alt words, removing `jack` & `nick`)** and fixed exact `partial_fwd_bwd_last_kl` (`d_k_rep = np.transpose(d_kt, (1, 0, 2))`, `L29` attention-only diff `−3.94e-4 → +9.24e-12`). All 8 pre-run finite-difference checks passed `< 0.01` (`kl_L30: 0.000263`, `kl_L28: 0.001194`, `kl_L24: 0.002354`, `kl_L22: 0.000134`, `lora_g: 0.000112`, `lora_log_s: 0.000138`, `lora_B: 0.000204`, `lora_A: 0.000059`). Fixed endpoint **`ep=8`**, 5 seeds `8101..8105`, Holm across 4 confirmatory tests, 10,000 stratified bootstrap resamples, 20,000 sign-flip draws:

- **Pre-registered confirmatory hypotheses on primary `L24_lora8_kl` (`11,778` params, 75.9× smaller than `893,505`, `B=0` init, `KL(p_zs || p)` `β=0.50`, `wd=0.05`) — ALL 4/4 SUPPORTED (`failed_criteria = []`, `5/5` seeds, Holm *p* = `0.0002`):**
  - **H1 (`Δ_sym(L24_lora8_kl)`, thr `0.50`):** **`+0.9267 nats`** (seed-*t* **`[+0.8861, +0.9673]`**, boot **`[+0.7261, +1.1255]`**, 5/5) — `neg_polarity +1.807`, `role_binding +1.775`, `update_overwrite +0.623`, `context_anchor −0.498`.
  - **H2 (`logP(L24_lora8_kl) − logP(L24_lora8_kl_nosnd)`, thr `0.50`):** **`+4.0921 nats`** (`[+4.0427, +4.1415]`, boot `[+3.5402, +4.6599]`, 5/5; `nosnd` `logP −9.484`, `0.0% T1/T5`, `50.0%` bin, `Δ_sym 0.000`).
  - **H3 (`Δ_sym_OOT(L24_lora8_kl)`, thr `0.25`, passive voice/paraphrase):** **`+0.8115 nats`** (`[+0.7885, +0.8344]`, boot `[+0.6704, +0.9527]`, 5/5; OOT bin **`73.33%`**, `4.17% T5`) — `neg_para +0.948`, `role_passive +0.280`, `upd_para +1.207`.
  - **H4 (`logP(L24_lora8_kl) − logP(L24_full_ref)`, thr `0.50`):** **`+3.5909 nats`** (`[+3.3298, +3.8519]`, boot `[+3.1024, +4.0795]`, 5/5; `L24_lora8_kl` `logP −5.392` vs fixed-grad 8-ep `L24_full_ref` `−8.983` and zero-shot `L24_zs` `−7.321`, i.e., **`+1.929 nats`** above zero-shot!).
- **Primary accuracy & key ablations (5-seed means, 64 held-out / 24 OOT):**
  - `L24_zs` (`0`p, `α=0.50`): `0.0% / 3.13%`, `60.94%` bin, `logP −7.321`, `Δ_sym +0.438`, OOT `66.67% / +0.638`. (`L28_zs α=0.75`: `6.25% / 10.94%`, `65.63%`, `logP −9.295`, `+1.546`, OOT `70.83% / +1.670`; `L30_zs α=0.50`: `3.13% / 6.25%`, `70.31%`, `logP −8.949`, `+1.314`, OOT `75.00% / +1.358`.)
  - `L24_cal2` (`2`p): `0.0% / 6.25%`, `60.94%`, `logP −7.200`, `Δ_sym +0.551`, OOT `62.50% / +0.735`.
  - `L24_lora8_kl` (`11,778`p, `β=0.50`): **`5.94% T1 / 19.69% T5`**, **`63.44%` bin**, **`logP −5.392`** (`std 0.040`), switch `65.63%`, OOT **`73.33% / +0.811`**, `||ΔW||_F = 1.380`.
  - `L24_lora8_ce` (`11,778`p, `β=0.0`): **`5.31% T1 / 24.06% T5`**, `62.50%` bin, **`logP −5.261`** (`std 0.101`), **`Δ_sym +1.083`** (`EXP_KL_minus_CE_dsym = −0.1559`, `0/5`!), OOT **`3.33% T1 / 9.17% T5 / 70.00% bin / +0.903`**. Proves **low-rank geometry + `wd=0.05` (not the KL term) drove the anti-overfitting gain**, while `KL` lowered variance (`2.5×`) and nudged binary accuracy higher.
  - `L24_full_ref` (`893,505`p, 8 ep, exact grad): `0.0% / 5.31%`, `55.94%`, `logP −8.983`, `Δ_sym +0.479`, OOT `54.17% / +0.319`.
- **Exploratory depth curve (`L22 → L30`, `LoRA-r8 KL=0.50`) reveals Calibration-vs-Contrast trade-off:**
  - `L22`: **`7.19% T1`** / `20.63% T5` / `62.81%` bin / `logP −5.413` / `+0.542` / OOT **`14.17% T5`** (`60.00% / +0.556`).
  - `L26`: `4.38% T1` / `22.50% T5` / `61.25%` bin / **`logP −5.313`** / `+0.884` / OOT `4.17% T1 / 12.50% T5 / 62.50% / +0.903`.
  - **`L28`**: **`8.44% T1`** (`5.4×` `C26 K2`!) / `20.94% T5` / `63.44%` bin / `logP −5.549` / `+0.979` / OOT **`75.83%`** bin / `+1.146`.
  - **`L30` (0 receiver layers!)**: `4.38% T1` / **`25.00% T5`** / **`74.69%` bin** / `logP −5.742` / **`Δ_sym +1.197`** (`EXP_L24_minus_L30_dsym = −0.2708`, `0/5`!) / switch **`87.50%`** / OOT `70.00%` / **`+1.351`**.

**Not measured / limits.** Answer-aligned `oracle_text` base-model `Qwen2.5-0.5B` states (white-box receiver residual-stream access required); single model pair, 64 in-template + 24 OOT pairs; single-vector stitching (`4.4–8.4% T1 / 19.7–25.0% T5 / −5.31 logP`) still trails SmolLM2 `B0` oracle text (`48.44% / 78.13% / −2.91`), and `context_anchor` stays negative (`−0.498 nats`). Epoch curves (`ep 0, 2, 4, 8`), depth sweep, and KL/`cal2` ablations are exploratory diagnostics; confirmatory `H1–H4` ran strictly at fixed `ep=8`. `runtime_seconds = 2921.52`. Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/run_causal_relay05_l24_lowrank.py` (pre-registered `3525c47`, `sig=0fefe0794d4a1a05`) · splits `bench/splits/relay_contextual_audit_v2.json` (`9cf08655…`) + `bench/splits/relay_oot_paraphrase_v1.json` (`f1d3f54e…`) · report `bench/causal_relay_05_report.json` (`53f0f3f1cfecdc8715bded1e0946d28adb95a355b79a534bf98d31b43ce9e08b`) · figure `assets/causal_relay_05_l24_lowrank.png` (`a3b903ca8352774999e456a0c98dbbf007b4940e1cbf0733e263edc2d5a20d00`).

## C29 — CAUSAL-RELAY-06: unsupervised residual-to-residual alignment (`W_ctx`) vs embedding Procrustes (`W_lex_v5`)

**Measured.** Pre-registered at [`8d77881`](https://github.com/song-nguyet/song-nguyet.github.io/commit/8d77881) (`sig=3ed43d1c50cc151f`) over frozen neutral English corpus `relay-neutral-align-v1` (128 sentences, 8 domains, **`1,424` fit / `204` val byte-exact prefix-aligned pairs**, `0/80` overlap with `v2`/`oot` target/alt/anchor words or templates; canonical SHA-256 `884a52a9…`). `W_ctx_orth` (strict SVD Procrustes) and `W_ctx_ridge` (`λ` selected solely on the 204 neutral val pairs; `mult=0.5` across all layers) map `Qwen2.5-0.5B L24` directly to `SmolLM2-135M L24/L26/L28/L30` with mean-shift restoration `μ_S + (h_Q − μ_Q) @ W_ctx`. All 4 `ManifoldLoRA` gradient checks passed `< 0.00025` (`g: 4.6e-5`, `log_s: 2.29e-4`, `B: 2.48e-4`, `A: 7e-6`). Fixed `ep=8`, 5 fresh seeds `9101..9105`, Holm across 4 confirmatory tests:

- **Neutral-corpus out-of-sample alignment (204 unseen pairs, centered):** `W_ctx_ridge` explains high variance across model families, rising monotonically with depth — **`L24` `R²=+0.545` (`cos_c 0.744`, `cos_m 0.907`) → `L26` `+0.547` (`0.753`, `0.927`) → `L28` `+0.568` (`0.766`, `0.920`) → `L30` `+0.634` (`0.792`, `0.902`)**. (`W_ctx_orth`: `R²=+0.314 → +0.441`.)
- **Confirmatory hypotheses on primary `L24_wctx_ridge_kl` (`11,778`p) — 1/4 PASS, 3/4 FAIL honestly (`R²` proxy trap):**
  - **H1 (`Δ_sym(L24_wctx_ridge_kl)`, thr `0.50`):** `+0.1336 nats` (`[+0.1266, +0.1407]`, 5/5) → **FAIL** (`threshold_met`).
  - **H2 (`L24_wctx_ridge_kl − nosnd`, thr `0.50`):** **`+2.8153 nats`** (`[+2.7769, +2.8536]`, 5/5, Holm *p* = `0.0002`) → **PASS** (genuine sender signal exists).
  - **H3 (`L24_wctx_ridge_kl − L24_wlex_kl`, thr `0.25`):** **`−0.9829 nats`** (`[−1.0224, −0.9434]`, **`0/5` positive**!) → **FAIL** (`W_lex_v5` crushes `W_ctx_ridge`!).
  - **H4 (`Δ_sym_OOT(L24_wctx_ridge_kl)`, thr `0.30`):** `+0.2359 nats` (`[+0.2235, +0.2482]`, 5/5) → **FAIL** (`threshold_met`).
- **Mechanism & fresh-seed `C28` replication:**
  - **Zero-shot (`α=0.50`):** `W_ctx_ridge` `L24/L30`: `0.0%/1.6%`, `logP −8.47/−8.82`, `Δ_sym +0.056/+0.111` (even at `α=1.00`: `+0.191/+0.247`). `W_ctx_orth` `L24/L30` (`α=1.00`): `+0.295/+0.441`. `W_lex_v5` `L24/L28/L30` (`α=0.50`): **`+0.438/+0.978/+1.314`** (`6.25% T1` at `L28`, `70.3% bin` at `L30`).
  - **Trained (`5` seeds `9101..9105`, `11,778`p):** `L24_wctx_orth_kl` (`R²=0.314`) **doubles `Δ_sym`** vs `L24_wctx_ridge_kl` (`+0.265` vs `+0.134`, `T5 5.3%` vs `1.9%`, `ridge − orth = −0.378 logP`, `0/5`!). At `L30`, `W_ctx_ridge − W_lex_v5` is **`−1.2484 nats` `logP` / `−1.0281 nats` `Δ_sym` (`0/5`)** — yet **`W_ctx_ridge` beats `W_lex_v5` on `context_anchor` by `+0.694 nats` `Δ_sym` (`+0.616` `logP`)** (still negative overall: `−0.191` vs `−0.503` trained `L24`).
  - **Fresh-seed replication of `C28`:** `L24_wlex_kl` hits `5.0% T1 / 19.06% T5 / 64.38% bin / −5.369 logP / +0.930 Δ_sym / OOT 74.17% (+0.819)`; `L30_wlex_kl` hits `5.0% T1 / 25.94% T5 / 73.75% bin / −5.740 logP / +1.178 Δ_sym / OOT 70.00% (+1.339)`.

**Not measured / limits.** Single model pair (`Qwen2.5-0.5B` base → `SmolLM2-135M`); white-box receiver residual access; neutral corpus is 128 author-written sentences (`1,424/204` byte-exact prefix pairs); neutral `R²` proxy trap tested for linear `W_ctx` maps only (not nonlinear multi-layer adapters). `runtime_seconds = 2326.01`. Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/build_causal_relay06_neutral_corpus.py` · `bench/run_causal_relay06_residual_stitch.py` (pre-registered `8d77881`, `sig=3ed43d1c50cc151f`) · corpus `bench/splits/relay_neutral_align_v1.json` (canonical `884a52a97be06662bb435b9724ca2c59b45a555586ce97a45f4d9979c6fe8ab1`) · report `bench/causal_relay_06_report.json` (`d55b684f85acdb470e7346bdbb0f50c3e86e4993b150d7db86f0400092b88259`) · figure `assets/causal_relay_06_residual_stitch.png` (`4abc0bc3dd83f31c80a20ce5ff95b17d53ca2cbc708449ae0dfababd6f916b81`).

## C30 — CAUSAL-RELAY-07: `Qwen2.5-0.5B` sender ceiling, dual-basis hybrid (`+1`p) & `SparseProb_K` Pareto frontier

**Measured.** Pre-registered at [`a2da626`](https://github.com/song-nguyet/song-nguyet.github.io/commit/a2da626) (`sig=f73bdb8e0da0f158`, all 5 `DualBasisLoRA` gradient checks `1.1e-5 – 6.9e-5`), fixed `ep=8`, 5 fresh seeds `10101..10105`, Holm across 4 confirmatory tests, `39,234 / 49,152` exact byte-string shared tokens (`Qwen2.5-0.5B ↔ SmolLM2-135M`):

- **`Qwen2.5-0.5B` own exact tied-`lm_head` sender ceiling (`5.57s`, reframes `C24–C29`):**
  - `v2` (`64`): **`29.69% T1 / 43.75% T5 / 56.25% T16 / 79.69% T64 / 68.75% bin / logP −4.695 / d=+1.591`** (`role_binding` `100%`, `neg_pol` `0%/31.3%/75%`, `upd` `18.8%/43.8%/62.5%`, **`context_anchor` `0.0% T1 / 0.0% T5 / 37.5% bin / logP −9.885 / d=−1.364`**!).
  - `oot` (`24`): **`33.33% T1 / 37.50% T5 / 70.83% T16 / 100.0% T64 / 79.17% bin / logP −3.659 / d=+1.101`** (**`role_binding` passive `0%/0%/50.0%/−0.007`**!).
- **Confirmatory dual-basis hypotheses (`L30_hybrid_kl`: `11,779`p = `W_lex_v5 + W_ctx_orth + logit_gamma + LoRA-r8` vs `L30_wlex_kl`: `11,778`p) — 2/4 PASS, 2/4 FAIL honestly:**
  - **H1 (`logP(L30_hyb) − logP(L30_wlex)`, thr `0.15`):** **`+0.4635 nats`** (`[+0.3197, +0.6073]`, 5/5, Holm *p* = `0.0094`) → **PASS** (`upd +0.897`, `ctx_anc +0.727`, `neg_pol +0.667`, `role −0.437`).
  - **H2 (`logP(L30_hyb) − nosnd`, thr `0.50`):** **`+4.4101 nats`** (`[+4.3578, +4.4624]`, 5/5, Holm *p* = `0.0002`) → **PASS**.
  - **H3 (`Δ_sym(L30_hyb) − Δ_sym(L30_wlex)`, thr `0.05`):** **`−0.2162 nats`** (`[−0.2459, −0.1866]`, `0/5`) → **FAIL** (`γ=0.4820` softens binary contrast `+0.993` vs `+1.209`).
  - **H4 (`Δ_sym(L24_hyb) − Δ_sym(L24_wlex)`, thr `0.05`):** **`−0.1898 nats`** (`[−0.2196, −0.1601]`, `0/5`; OOT `Δ_sym` `+0.875` vs `+0.807`).
- **Rate–accuracy Pareto summary (`64` held-out / `24` OOT):**
  - `L30_hybrid_kl` (`76 B` NTP v0.4 / `1,792 B` BF16): **`logP −5.253`** (best continuous!), **`26.56% T5`** (`61%` of Qwen ceiling), `3.13% T1`, `66.88% bin`, **OOT `4.17% T1 / 8.33% T5 / 79.17% bin` (ties Qwen OOT ceiling!)**.
  - `L30_wlex_kl`: **`74.38% bin` (`108%` of Qwen's `68.75%` ceiling!)**, `4.69% T1 / 24.69% T5 / −5.717 / +1.209`, OOT `70.83% / +1.351`.
  - `SparseProb K=5` (`24 B`, `0` trained params, `0.5 p_S + 0.5 p_Q^(K)`): **`29.69% T1 / 37.50% T5 / 70.31% bin / logP −6.790 / d=+2.544`**. `K=64` (`260 B`): `29.69% / 32.81% / 71.88% / logP −5.293 / d=+1.983` (`L30_hybrid_kl` beats `K=64` on `logP`, `L30_wlex_kl` beats `K=64` on `bin`!).
  - Naive `p_Q^(K)@E_S` (`L30`, `0` trained params): severe calibration failure (`logP −53.3` to `−57.1 nats`, inflated `d=+11.2–11.9` from logit spikes).

**Not measured / limits.** Single base-model pair (`Qwen2.5-0.5B` → `SmolLM2-135M`); `SparseProb_K` requires sender vocab decoding + exact string intersection (byte estimates omit framing); sender ceiling/Pareto/learned `γ` are exploratory diagnostics. `runtime_seconds = 836.63`. Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/run_causal_relay07_dualbasis_and_ceiling.py` (pre-registered `a2da626`, `sig=f73bdb8e0da0f158`) · report `bench/causal_relay_07_report.json` (`c2a4eb37d7b8057c943ef0fab4d0523f1d98d19af03678adc2d01543f768f8f2`) · figure `assets/causal_relay_07_dualbasis_pareto.png` (`180f77033b65d1da04af5ca9b6ec0ab24ffec039138f55513184346668a09073`).

## C31 — CAUSAL-RELAY-08: weak-to-strong reverse cross-family latent relay (`SmolLM2-135M → Qwen2.5-0.5B`)

**Measured.** Pre-registered at [`afe4f26`](https://github.com/song-nguyet/song-nguyet.github.io/commit/afe4f26) / [`618e509`](https://github.com/song-nguyet/song-nguyet.github.io/commit/618e509) (`sig=bae25b3be6187e64`; 5 stats/RNG signatures fixed and phase diagram cached before any trained seed ran; **15/15** finite-difference grad checks `2e-6 – 9.7e-5`; `L20→L24` forward parity `0.000e+00`). Completely reverses the `C24–C30` direction to a **135M `576`-D 30-layer sender (`SmolLM2-135M`) steering a 3.7× larger 494M `896`-D 24-layer receiver (`Qwen2.5-0.5B`)** using leak-free semi-orthogonal `W_lex_v5_rev` (`3,955` rows, `W W^T = I_576`), `LoRA-r8` (`11,778`–`11,779` params), `fixed ep=8`, `B=8`, 5 fresh seeds `11101..11105`, and identical `C28/C30` thresholds (`0.50 / 0.50 / 0.25 / 0.15`):

- **Confirmatory hypotheses (`L24_rev_wlex_kl` & `L24_rev_hybrid_kl`) — 3/4 PASS, 1/4 FAIL honestly:**
  - **H1 (`Δ_sym(L24_rev_wlex_kl)`, thr `0.50`):** **`+0.9854 nats`** (`[+0.9628, +1.0080]`, boot `[+0.8379, +1.1385]`, 5/5, Holm *p* = `0.0002`) → **PASS** (`neg_pol +0.577`, `role +1.077`, `upd +0.831`, **`ctx_anc +1.457`** — reverses `Q→S`'s `−0.498`!).
  - **H2 (`logP(L24_rev_wlex_kl) − nosnd`, thr `0.50`):** **`+5.8188 nats`** (`[+5.7698, +5.8678]`, boot `[+5.3904, +6.2300]`, 5/5, Holm *p* = `0.0002`) → **PASS**.
  - **H3 (`Δ_sym_OOT(L24_rev_wlex_kl)`, thr `0.25`):** **`+0.6839 nats`** (`[+0.6755, +0.6924]`, boot `[+0.5474, +0.8322]`, 5/5, Holm *p* = `0.0002`; `neg_para +1.062`, `role_passive +0.023`, `upd_para +0.966`) → **PASS**.
  - **H4 (`logP(L24_rev_hybrid_kl) − logP(L24_rev_wlex_kl)`, thr `0.15`):** **`−0.0522 nats`** (`[−0.1162, +0.0118]`, `0/5`, Holm *p* = `0.5996`) → **FAIL**. Yet `+1` `logit_gamma` (`γ=0.4995`) lifted `binary_pair_acc_pct` **`+6.56` pts (`67.50% → 74.06%`)**, OOT binary **`64.17% → 69.17%`**, and OOT `Top-1` `2.50% → 5.83%` (`upd +0.295`, `ctx_anc +0.192`, `neg_pol −0.381`, `role −0.315`), trading `Δ_sym` (`+0.866` vs `+0.985`).
- **Bidirectional mechanism replication (exploratory):**
  - **Reverse `3×8` zero-shot phase diagram:** `S30 → D00..D24` climbs `51.6% (D12) → 57.8% (D16) → 59.4% (D18) → 62.5% (D20/D22) → 68.8% (D23) →` **`71.9% (D24)`** (exact match to `C27`'s `71.9%`!); mid-late `S24` hits **`73.4%` at `D22`** and **`Δ_sym +1.756` at `D24`**.
  - **Reverse `R²` proxy trap (`C29` replication):** `W_ctx_rev_ridge` (`R²=+0.514, cos_c=0.729, cos_m=0.873`) collapses to `Δ_sym +0.183 / logP −6.832 / 0.0% T1 / 58.44% bin` (`ridge − wlex = −0.802`, `0/5`); orthogonal `W_ctx_rev_orth` (`R²=+0.323`) more than doubles `Δ_sym` (`+0.425`) and beats Ridge by **`+0.480 nats logP` (`0/5`)** and `+8.44` pts bin (`66.88%`).
  - **4-layer Qwen2 adaptation (`L20_rev_wlex_kl`, `11,778`p):** **`9.69% Top-1` (peak `14.1%` on seed `11104`) / `30.31% Top-5` (`69%` of Qwen `B0`!) / `logP −5.072` (`+0.149` vs `L24`, `5/5`, `upd +1.221`) / `68.44% bin` / `Δ_sym +0.680` / OOT `25.83% T5` (`+0.752`)** — reproducing the depth trade-off inside Qwen2.
  - **`SmolLM2-135M` ceiling & reverse `SparseProb_K`:** `SmolLM2` tied `lm_head` hits `48.44% T1 / 78.13% T5 / 89.06% bin / −2.913 / +1.959` (`context_anchor` `81.25% T1 / 93.75% bin / +2.769`). Thus reverse `SparseProb K=5` (`24 B`) beats Qwen's `B0` (`29.69% / 43.75% / −4.695`) at **`34.38% T1 / 73.44% T5 / 82.81% bin / −3.913 / +4.620`** (`K=64`: `89.06% bin / −3.454`); naive `p_S^(K)@E_Q` collapses calibration (`−30.19 → −18.90 nats`).

**Not measured / limits.** Single reversed base-model pair (`SmolLM2-135M` → `Qwen2.5-0.5B`), white-box receiver access, `64 + 24` pairs; `SparseProb_K` byte estimates omit framing; phase diagram, `R²` proxy-trap replication, `DualBasis` `Δ_sym` trade-off, `L20`, and Pareto curves are exploratory. `runtime_seconds = 1539.33`. Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/run_causal_relay08_reverse_w2s.py` (pre-registered `afe4f26` / `618e509`, `sig=bae25b3be6187e64`) · report `bench/causal_relay_08_report.json` (`fe56659c7eafa7a635c6b7613cf73d7047f8666456a1e717364645f25b8b5217`) · figure `assets/causal_relay_08_reverse_w2s.png` (`75d78f383d2e4344396dbf9fe3fd6e9cbc74b593d7ec73f87c68c0d86ec0a89b`).

## C32 — CAUSAL-RELAY-09: true blind `"."` rescue test & the topic-routing illusion

**Measured.** Pre-registered at [`b5fee78`](https://github.com/song-nguyet/song-nguyet.github.io/commit/b5fee78) (`sig=d52a331088a0c06c`, 0 new downloads, 0 new Qwen forward passes; reuses cached `qwen_ctx_cache.npz` from `C25` and `w_ctx_maps.npz` from `C29`). Directly tests whether `C28`'s `LoRA-r8 + W_lex_v5 + L24/L30` recipe rescues **true blind `"."` states** (`"Note: the weather is not hot."`, NO answer cue, `C25 = −0.045 nats`), across 8 arms × 5 fresh seeds `12101..12105` at fixed `ep=8`:

- **Confirmatory hypotheses — 2/4 PASS, 2/4 FAIL honestly:**
  - **H1 (`Δ_sym(L24_blind_wlex_kl)`, thr `0.20`):** **`+0.0051 nats`** (`[−0.0105, +0.0207]`, boot `[−0.0919, +0.1097]`, `4/5`, Holm *p* = `0.9535`) → **FAIL**.
  - **H2 (`logP(L24_blind_wlex_kl) − nosnd`, thr `0.50`):** **`+3.6138 nats`** (`[+3.5525, +3.6751]`, 5/5, Holm *p* = `0.0002`) → **PASS**.
  - **H3 (`logP(L24_blind_wlex_kl) − L0 '.'`, thr `0.20`):** **`+1.6173 nats`** (`[+1.5752, +1.6595]`, 5/5, Holm *p* = `0.0002`; non-zero unit-norm static `"."` gets `−7.509`, `0%` sw) → **PASS**.
  - **H4 (`Δ_sym(L24_blind_wctx_orth_kl) − wlex`, thr `0.05`):** **`−0.0581 nats`** (`[−0.0746, −0.0415]`, `0/5`, Holm *p* = `0.8058`) → **FAIL**.
- **Topic-routing illusion & per-family cancellation:**
  - Naive metrics look misleadingly strong (`L24_blind_wlex_kl`: `2.50% T1 / 12.19% T5 / −5.891 logP / 43.13% sw`; `L30_blind_wlex_kl`: **`3.13% T1 / 17.81% T5 / −6.112 logP / 49.38% sw`**), yet binary discrimination stays at **chance (`51.25%` / `49.06%`)**.
  - Inside `L24_blind_wlex_kl`, genuine **`neg_polarity` (`+0.678`, `L30: +0.547`)** and **`role_binding` (`+0.267`, `L30: +0.343`)** transfer is **canceled** by inverted **`update_overwrite` (`−0.249`, `L30: −0.190`)** and **`context_anchor` (`−0.676`, `L30: −0.836`)**.
  - Leak-free Ridge delta-probe inside Qwen's blind `L24` `"."` state scores **`68.75%`** overall (**`neg_polarity: 100.0%`**, `context_anchor: 75.0%`, `role_binding: 50.0%`, `update_overwrite: 50.0%`). Zero-shot `S_L12` peaks modestly (`57.8% bin / +0.214 nats` at `D24`, `+0.215` at `D30`) before dropping at `S_L24` (`46.9% / −0.073`); centered anisotropy stays high (`mu_tr_pair_cos 0.871–0.915`, `mu_bg 0.904–0.926`).
  - **3-for-3 `R²` proxy trap & depth check:** `W_ctx_ridge` loses to `W_ctx_orth` again on blind `"."` (`EXP_L24_ridge_minus_orth_logp = −0.1400 nats`, **`0/5`**; `orth −0.053`, `ridge −0.024`, `hybrid −0.138`); `L24` beats `L30` on blind `"."` (`EXP_L24_minus_L30_wlex_dsym = +0.0390`, `5/5`, `logP −5.89` vs `−6.11`).

**Not measured / limits.** Single base-model pair (`Qwen2.5-0.5B` → `SmolLM2-135M`), white-box receiver access, 64 in-template blind `"."` minimal pairs; geometry audit, linear probe, `5×2` zero-shot, `ridge`, `hybrid`, and `L30` arms are exploratory. `runtime_seconds = 1565.26` (resumed from 6/40 checkpoints after server restart). Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/run_causal_relay09_blind_rescue.py` (pre-registered `b5fee78`, `sig=d52a331088a0c06c`) · report `bench/causal_relay_09_report.json` (`44c38b742a1b0e43bb93056e9d81ddc84422a17cfd535ba7d210b86971fdfaef`) · figure `assets/causal_relay_09_blind_rescue.png` (`07701607db87eb9c54cbd54f4c5dfe46d3b1fd7b7e7b91a232c3e6f20d4db0cf`).

## C33 — CAUSAL-RELAY-10: `S→Q` blind `2×2` factorial & lexical-echo inversion

**Measured.** Pre-registered at [`88d3c0c`](https://github.com/song-nguyet/song-nguyet.github.io/commit/88d3c0c) (`sig=2ba31e1b7fbed787`, 0 new downloads, 0 new Qwen forward passes; reuses `qwen_recv_bounds.npz` from `C31` and `W_lex_v5_rev` `3,955` rows). Tests `{L24, L30} × {last '.', mean_pool}` from `SmolLM2-135M` blind `sender_prompt` into `Qwen2.5-0.5B L24` (`11,778`p `LoRA-r8`, fixed `ep=8`, 5 fresh seeds `13101..13105`, `L0 '.'` max pair diff `0.000000`):

- **Confirmatory hypotheses — 2/4 PASS, 2/4 FAIL honestly:**
  - **H1 (`Δ_sym(last_L30)`, thr `0.20`):** **`−0.3562 nats`** (`[−0.3848, −0.3275]`, `0/5`, Holm *p* = `0.0230`) → **FAIL** (significantly inverted! `bin = 45.00%`, `logP −5.935`, `T5 16.25%`, `sw 35.0%`).
  - **H2 (`logP(last_L30) − static L0 '.'`, thr `0.20`):** **`+3.2583 nats`** (`[+3.1744, +3.3423]`, 5/5, Holm *p* = `0.0002`; `+5.1046` vs zero-sender `nosnd`!) → **PASS** (strongest topic-routing illusion in the series).
  - **H3 (`Δ_sym(mean_L24) − last_L24`, thr `0.15`):** **`−0.2882 nats`** (`[−0.3275, −0.2489]`, `0/5`, Holm *p* = `0.1031`) → **FAIL**.
  - **H4 (`Δ_sym(last_L24) − last_L30`, thr `0.05`):** **`+0.3644 nats`** (`[+0.3114, +0.4174]`, **5/5**, Holm *p* = `0.0002`) → **PASS** (`neg +0.096`, `role +0.762`, `upd +0.470`, `ctx_anc +0.130` — causally confirms `C31`'s `S24 > S30` peak!).
- **Mechanistic smoking gun (lexical-echo inversion vs `84.4%` probe):**
  - `last_L24` achieves **3/4 families strongly positive** on true blind `"."` (`neg_polarity +0.514`, `role_binding +0.776`, `update_overwrite +0.598`; mean `+0.629 nats`), dragged down to `+0.008` (`53.13%` bin) **solely by `context_anchor` (`−1.855`)**.
  - `mean_L24` fixes `context_anchor` (`−1.855 → −0.167`, **`+1.688 nats`**) yet collapses `role` (`−0.843`), `neg` (`−0.063`), and `upd` (`−0.047`); `mean_L30` drops to **`−0.657 nats`** (`−0.934` zero-shot!) due to surface **lexical-echo inversion** through `W_lex`.
  - Leak-free Ridge delta-probe inside `SmolLM2` blind states peaks at **`mean_L12`: `84.38%`** (`neg_pol: 100.0%`, `ctx_anc: 100.0%`, `upd: 87.5%`, `role: 50.0%`) and `mean_L18`: `81.25%` (`last_L18` / `mean_L24`: `78.12%`), falling to `59.38%` (`last_L30`) and `65.62%` (`mean_L30`).

**Not measured / limits.** Single reversed base-model pair (`SmolLM2-135M` → `Qwen2.5-0.5B L24`), 64 in-template blind minimal pairs; probes, anisotropy audit, zero-shot checks, `mean_L30`, and `nosnd` contrast are exploratory. `runtime_seconds = 897.76`. Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/run_causal_relay10_blind_2x2.py` (pre-registered `88d3c0c`, `sig=2ba31e1b7fbed787`) · report `bench/causal_relay_10_report.json` (`24268536b3773103c556060b9a9b9f5b99e1a27be0e3d62039e5d194378b1b15`) · figure `assets/causal_relay_10_blind_2x2.png` (`1da7d8a705084a382a674b9d42f56cd01d550c017af8a152aa9812b1a0730ea9`).

---

## C34 — CAUSAL-RELAY-11: multi-slot blind prefix stitching, attention-sink pinning & plain-text blind ceilings

**Measured.** Pre-registered at [`52c9da3`](https://github.com/song-nguyet/song-nguyet.github.io/commit/52c9da3) (`sig=12531934424a91ff`, 10/10 steepest-direction gradient checks `9.4e-5`–`3.1e-3`, 0 new model downloads; full `Qwen2.5-0.5B` blind `sender_prompt` token sequences `L0/L12/L18/L24` cached via `bench/extract_causal_relay11_prefix.py`). Splices `K` prefix slots right after `SmolLM2-135M`'s `19,422`-norm position-0 attention sink (`54×` non-sink median `359.8` at `L24`; `165×` at `L12`), trained with shared `PrefixLoRAStitcher` (`11,778`p, `KL β=0.50`, fixed `ep=8`, 5 fresh seeds `14101..14105`):

- **Confirmatory hypotheses — 1/4 PASS, 3/4 FAIL honestly (thresholds NOT relaxed):**
  - **H1 (`Δ_sym(full_L24 − K=1 '.')`, thr `0.20`):** **`−0.0244 nats`** (`[−0.0781, +0.0292]`, `1/5`, Holm *p* = `0.6782`) → **FAIL** (`full` `logP −7.888`, `T1 0.94%`, `T5 3.13%`, `bin 50.63%`, `Δ_sym +0.041` trails `K=1` `−7.058`, `2.50%`, `7.81%`, `51.88%`, `+0.065`; improves only `ctx_anc +0.263`).
  - **H2 (`logP(full_L24 − nosnd)`, thr `0.50`):** **`+1.8197 nats`** (`[+1.4730, +2.1663]`, **5/5**, Holm *p* = `0.0002`) → **PASS** (`nosnd logP −9.707`).
  - **H3 (`Δ_sym(full_L24 − full_L0)`, thr `0.15`):** **`+0.1413 nats`** (`[+0.0902, +0.1924]`, boot `[+0.0594, +0.2227]`, **5/5**, Holm *p* = `0.0325`) → **FAIL** (4/5 criteria pass; missed `0.15` threshold by **`0.0087 nats`**! Static `L0` scores `−0.101`, `0/5`).
  - **H4 (`Δ_sym(intact − shuffled L24)`, thr `0.15`):** **`+0.1289 nats`** (`[+0.0743, +0.1835]`, boot `[+0.0711, +0.1888]`, **5/5**, Holm *p* = `0.0006`) → **FAIL** (4/5 criteria pass; missed `0.15` threshold by **`0.0211 nats`**! Shuffling flips `L24` to `−0.088`, whereas `L0 − L0_shuf = −0.021`, `1/5`).
- **Key diagnostic discoveries (exploratory):**
  - **Plain-text blind ceilings:** `SmolLM2-135M` (`49,152w`) hits `25.00% / 56.25% / 51.56% bin / −3.520 logP / Δ_sym −0.3052` (`3-fam +0.3572`; **`ctx_anc 12.5% bin / −2.293 nats`**!); `Qwen2.5-0.5B` (`39,234w`) hits `35.94% / 60.94% / 62.50% bin / −2.959 logP / Δ_sym +0.6493` (`role 100% / +2.340`, `ctx_anc 43.75% / −0.085`).
  - **Bandwidth & map winners:** **`K=4` (`7,168 B` FP16)** hits **`54.69% bin` (`5/5`), `+0.1237 nats`** (`+0.1841` 3-fam; `neg_pol +0.809`), beating `K=1` (`1,792 B`), `full` (`14,336 B` median), and `SmolLM2`'s blind text ceiling (`51.56% / −0.305`). **`full_orth`** (`W_ctx_orth` scaled to `W_lex` output radius) beats `full_wlex` on **`logP` (`−7.075` vs `−7.888`, `+0.813`)**, `T5` (`4.38%`), `bin` (`51.56%`), `role` (`+0.143`), `upd` (`+0.245`), and `3-fam` (`+0.136`). `L18` collapses (`50.0% / −0.001`; `Qwen L18` `pos0` sink `1,643` vs `75.6` at `L24`); `nodot` (`+0.049`) slightly exceeds intact (`0/5`).
  - **`v2` probe-null audit:** `mean_L0` static embeddings score **`87.5%` on `context_anchor`** and `100.0%` on `neg_polarity` (lexical valence/markedness alignment); `Qwen last_L24` (`68.75%`) barely clears the 200-draw pair-label sign-flip null (`null95 = 65.62%`), while `last_L12` (`84.38%` vs `null95 71.88%`) genuinely clears it.

**Not measured / limits.** Single model pair (`Qwen2.5-0.5B` → `SmolLM2-135M L24`), 64 in-template blind minimal pairs, white-box residual access; `K=4`, `orth`, `L18`, `nodot`, `L0_shuf`, `4×3` zero-shot grid, ceilings, and probe-null audit are exploratory. `runtime_seconds = 2212.14`. C34 is not evidence for a new Decalogy layer. Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/run_causal_relay11_blind_prefix.py` & `bench/extract_causal_relay11_prefix.py` (pre-registered `52c9da3`, `sig=12531934424a91ff`) · report `bench/causal_relay_11_report.json` (`336ea06c534fd47a73f1fba22654cb0dae6e507e302db783ef1f752b819598d6`) · figure `assets/causal_relay_11_blind_prefix.png` (`7b7b15b9db5c9aa30f0aabe5d037131b966ac729289351b9c91513cdc0705e1e`).

---

## C35 — CAUSAL-RELAY-12: `K=4` recency window, dual-basis stitcher & matched-space double dissociation

**Measured.** Pre-registered at [`66160c3`](https://github.com/song-nguyet/song-nguyet.github.io/commit/66160c3) (`sig=680260ca193a9c09`, 12/12 steepest-direction gradient checks `2e-6`–`1.7e-3`, 0 new downloads or Qwen passes; reuses `qwen_blind_prefix.npz` from `C34`). Tests task-agnostic `tail4 = [-5:-1]` vs `even4` (`7,168 B` FP16) and a `+1`-param dual-basis stitcher (`PrefixDualBasisLoRAStitcher`, `11,779`p, fixed `ep=8`, 5 fresh seeds `15101..15105`, `SmolLM2` `19,422`-norm sink pinned at pos `0`):

- **Confirmatory hypotheses — 1/4 PASS, 3/4 FAIL honestly (thresholds NOT relaxed):**
  - **H1 (`Δ_sym(K4_tail_dual_D24)`, thr `0.20`):** **`+0.1662 nats`** (`[+0.1206, +0.2118]`, boot `[+0.0593, +0.2742]`, `5/5`, Holm *p* = `0.1507`) → **FAIL** (`logP −6.638`, `T5 6.25%`, `bin 55.63%`, `3-fam +0.407`, `γ=0.5097`; `W_lex` pulled `dual` `−0.191` below pure `orth`, `0/5`).
  - **H2 (`logP(K4_tail_dual_D24 − nosnd)`, thr `0.50`):** **`+3.0225 nats`** (`[+2.8785, +3.1665]`, **5/5**, Holm *p* = `0.0002`) → **PASS** (`nosnd logP −9.660`).
  - **H3 (`Δ_sym(K4_tail_wlex_D24 − K4_tail_L0_D24)`, thr `0.15`):** **`−0.2907 nats`** (`[−0.3502, −0.2313]`, `0/5`, Holm *p* = `0.2189`) → **FAIL (strongly inverted!)**.
  - **H4 (`Δ_sym(K4_tail_wlex_D24 − K4_even_wlex_D24)`, thr `0.15`):** **`−0.0609 nats`** (`[−0.1383, +0.0166]`, `1/5`, Holm *p* = `0.3498`) → **FAIL** (fresh seeds replicate `C34`'s `even4_wlex`: `+0.114` / `55.9%` bin vs `+0.124` / `54.7%`).
- **Matched-space double dissociation (exploratory, `5/5` seeds each):**
  - **Matched residual-to-residual (`K4_tail_orth_D24`, `W_ctx_orth`, zero dictionary):** **`Δ_sym = +0.3567 nats`** (`[+0.3162, +0.3972]`, boot `[+0.2203, +0.5014]`, `56.25%` bin, `logP −6.815`, `sw 59.38%`, `3-fam +0.587`: **`role +0.955`**, **`upd +0.689`**, `neg +0.119`, `ctx_anc −0.335`) — **beats `K4_tail_wlex_D24` (`+0.053`) by `6.7×` and `+0.773 logP` (`5/5`), reversing `C29` on true blind prompts and beating `SmolLM2`'s blind text ceiling (`51.6% / −0.305`)!**
  - **Matched embedding-to-embedding (`K4_tail_L0_D24`, static `L0 + W_lex_v5`):** **`Δ_sym = +0.3441 nats`** (`[+0.2987, +0.3895]`, `57.81%` bin, `60.9%` peak, `T1 2.19% / T5 6.56%`, `3-fam +0.837`) with **`intact − shuf = +0.2468 nats` (`5/5`, all 4 families positive: `neg +0.222, role +0.238, upd +0.119, ctx_anc +0.409`)**, vs near-zero shuffle penalty on contextualized `L24` dual (`−0.011`, `0/5`).
  - **Depth check (`D18` 12L vs `D24` 6L):** `K4_tail_dual_D18` drops (`+0.068`, `50.3%` bin, `D18 − D24 = −0.098`, `1/5`, `4.3×` slower).

**Not measured / limits.** Single model pair (`Qwen2.5-0.5B` → `SmolLM2-135M`), 64 in-template blind pairs, white-box residual access; `K4_tail_orth_D24` and `K4_tail_L0_D24` superiority emerged in exploratory arms and await direct fresh-seed confirmation (plus `orth` shuffle & reverse `S→Q L20`). `runtime_seconds = 2527.46`. C35 is not evidence for a new Decalogy layer. Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/run_causal_relay12_k4_dualbasis.py` (pre-registered `66160c3`, `sig=680260ca193a9c09`) · report `bench/causal_relay_12_report.json` (`d8ce64aa49733a59ab7556d09d22f76433011afbdf3f7bd2397cff73d1d7e158`) · figure `assets/causal_relay_12_k4_dualbasis.png` (`8814e92fea14dba3e0256c5a749df4f40f28cf53fa6388690b0c79a643e82730`).

---

## C36 — CAUSAL-RELAY-13: confirmatory `2×2` matched-space double dissociation & `K=4` `W_ctx_ridge` reversal

**Measured.** Pre-registered at [`3e10d92`](https://github.com/song-nguyet/song-nguyet.github.io/commit/3e10d92) (`sig=c9f1b6ce516f2cb5`, 10/10 steepest-direction gradient checks `1e-6`–`6.4e-4`, 0 new downloads or Qwen passes; reuses `qwen_blind_prefix.npz` & `w_ctx_maps.npz`). Tests all 4 cells of `{L0, L24} × {W_lex_v5, W_ctx_orth}` plus `W_ctx_ridge` (`R²=0.634`) and `nosnd` at blind `K=4` `tail4 = [-5:-1]` (`7,168 B` FP16, `11,778`p, fixed `ep=8`, 5 fresh seeds `16101..16105`):

- **Confirmatory hypotheses — 3/4 PASS, 1/4 dramatic reversal (`5/5` seeds, Holm `p ≤ 0.0048`):**
  - **H1 (`Δ_sym(L24_orth) > 0.20`, zero dictionary):** **`+0.3338 nats`** (`[+0.2676, +0.3999]`, boot `[+0.2088, +0.4688]`, **5/5**, Holm *p* = `0.0017`, **`57.81%` bin / `60.9%` peak**, `logP −6.871`, `sw 52.5%`) → **PASS** (exact replication of `C35`'s `+0.357`).
  - **H2 (`2×2` crossover `0.5*[(L24_orth−L24_wlex)+(L0_wlex−L0_orth)] > 0.15`):** **`+0.3342 nats`** (`[+0.2772, +0.3913]`, boot `[+0.2356, +0.4376]`, **5/5**, Holm *p* = `0.0048`) → **PASS**.
  - **H3 (`logP(L24_orth − L24_ridge) > 0.15`, 4th `R²` proxy-trap test):** **`−0.5066 nats`** (`[−0.6034, −0.4099]`, boot `[−0.6833, −0.3314]`, `0/5`, Holm *p* = `0.0002`) → **FAIL (DRAMATICALLY REVERSED!)**.
  - **H4 (`logP(L24_orth − L24_nosnd) > 0.50`):** **`+2.7906 nats`** (`[+2.7427, +2.8385]`, **5/5**, Holm *p* = `0.0002`) → **PASS** (`nosnd logP −9.660`).
- **Complete `X`-shaped `2×2` & `W_ctx_ridge` reversal (exploratory details):**
  - `L0_wlex` (matched static emb): **`+0.3721 nats`** (`54.69%` bin, `T1 1.56% / T5 6.88%`, `−7.34`, `3-fam +0.795`, `shuf` drop **`+0.1734` `5/5`**).
  - `L0_orth` (mismatched): **`+0.0002 nats`** (`50.0%` bin, `−8.20`, `sw 0.0%`).
  - `L24_wlex` (mismatched): **`+0.0372 nats`** (`53.13%` bin, `−7.48`, `orth−wlex = +0.2965 d_sym / +0.6077 logP`, `5/5`).
  - `L24_orth` (matched residual, 0 dict): **`+0.3338 nats`** (**`57.81%` bin**, `role +0.937, upd +0.724, neg +0.093, ctx_anc −0.419`, `shuf` drop **`+0.0449` `5/5`**).
  - **`L24_ridge` (`R²=0.634`, 0 dict):** **`logP −6.364`** (best blind multi-slot `logP` yet, **`+0.507` over `orth` `5/5`!**), `T5 5.94%`, `bin 54.38%`, **`Δ_sym +0.3511`** (`role +1.250, upd +0.851, neg −0.007, ctx_anc −0.689`, `shuf` drop `+0.0002`). Refutes any universal rule that `W_ctx_orth` always beats `W_ctx_ridge`: `orth` won 3/3 at `K=1` (`C29, C31, C32`), whereas `ridge` wins calibration at `K=4` blind `tail4`.

**Not measured / limits.** Single model pair (`Qwen2.5-0.5B` → `SmolLM2-135M L24`), 64 in-template blind pairs, white-box residual access; `runtime_seconds = 1822.41` (resumed from 1/30 checkpoints after server restart). `C36` is not evidence for a new Decalogy layer. Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/run_causal_relay13_double_dissociation.py` (pre-registered `3e10d92`, `sig=c9f1b6ce516f2cb5`) · report `bench/causal_relay_13_report.json` (`fff1033ef448b4996367d86f6c37a933b601a42fef5e6cbb5b10d03daa122399`) · figure `assets/causal_relay_13_double_dissociation.png` (`25c53805f7b7bcabf46cb0c96fabc6fa776a88e960bb2ddec0a65391e48d1c69`).

## C37 — CAUSAL-RELAY-14: weak-to-strong reverse `2×2` matched-space double dissociation (`S→Q L20`) & `K=4` `W_ctx_ridge` replication

**Measured.** Pre-registered at [`a3e44a0`](https://github.com/song-nguyet/song-nguyet.github.io/commit/a3e44a0) (`sig=6ad9dd533919ff47`, flat-batch zero-padding Qwen2 `L20..L23` GEMM, `flat vs ref ≤ 1.13e-5`, 10/10 steepest-direction gradient checks `1.2e-5`–`2.3e-3`, 0 new HF downloads; reuses `qwen_recv_bounds.npz`, `w_ctx_rev_maps.npz` & `smollm2_blind_prefix.npz`). Mirrors `C36` in the reverse weak-to-strong direction (`30L SmolLM2-135M`, `576-D`, `K=4` `tail4=[-5:-1]` = **`4,608 B` FP16** → **`24L Qwen2.5-0.5B L20`**, `1,738`-norm `pos 0` sink pinned vs `44.95` non-sink, `11,778`p, fixed `ep=8`, 5 fresh seeds `17101..17105`):

- **Confirmatory hypotheses — 2/4 PASS, 2/4 FAIL:**
  - **H1 (`Δ_sym(L30_orth) > 0.20`, zero dictionary):** **`+0.0609 nats`** (`[+0.0334, +0.0884]`, boot `[−0.0221, +0.1429]`, `5/5`, Holm *p* = `0.3073`, `50.94%` bin, `logP −7.8847`, `sw 15.0%`) → **FAIL** (matches pre-run probe-null finding: `SmolLM2` `last_L30` `59.38% < null95 65.62%` & `mean_L30` `65.62% < null95 75.0%`, while `mean_L18` hits `81.25%` / `mean_L24` hits `78.12%`).
  - **H2 (`2×2` crossover `0.5*[(L30_orth−L30_wlex)+(L0_wlex−L0_orth)] > 0.15`):** **`+0.1549 nats`** (`[+0.1434, +0.1664]`, boot `[+0.0978, +0.2152]`, **5/5**, Holm *p* = `0.00075`) → **PASS** (bidirectional confirmation of `C36`!).
  - **H3 (`logP(L30_ridge − L30_orth) > 0.15`, replicating `C36`'s `K=4` `W_ctx_ridge` advantage):** **`+0.1443 nats`** (`[−0.0465, +0.3350]`, boot `[+0.0267, +0.2609]`, `3/5`, Holm *p* = `0.0407`) → **FAIL** (missed `0.15` by `0.0057 nats`; high seed variance; same positive `logP` sign as `C36` `+0.507`, yet loses on `Δ_sym −0.0425`, `1/5`).
  - **H4 (`logP(L30_orth − L30_nosnd) > 0.50`):** **`+3.1826 nats`** (`[+3.0506, +3.3147]`, **5/5**, Holm *p* = `0.0002`) → **PASS** (`nosnd logP −11.0674`).
- **Reverse `2×2` & exploratory diagnostics:** `L0_wlex` **`+0.2613`** (`53.75%` bin, `−8.343 logP`, `upd +0.802`, `shuf drop +0.0035` `2/5`) vs `L0_orth` **`+0.0000`** (`50.00%` bin, `−9.301`, `sw 0.0%`); `L30_orth` **`+0.0609`** (`50.94%` bin, **`−7.885`**, `+1.049 logP` vs `L30_wlex` `5/5`, `role +0.488`, `shuf drop +0.0195` `5/5`) vs `L30_wlex` **`+0.0124`** (`50.31%` bin, `−8.934`); `L30_ridge` (`val R²=0.514`, 0 dict) **`+0.0183 / 52.50% bin / −7.741 logP / shuf drop +0.0244 (5/5)`**. All `S→Q L30` blind arms trail `Qwen2.5`'s stronger plain-text blind ceiling (`62.50% / +0.6493 / −2.959`).

**Not measured / limits.** Single model pair (`SmolLM2-135M` → `Qwen2.5-0.5B L20`), 64 in-template blind pairs, white-box residual access; `runtime_seconds = 3239.4` (all 30/30 checkpoints completed under `sig=6ad9dd533919ff47`; aggregation reused those checkpoints via `--resume-sig` after a 2-line keyword-argument fix without retraining). `C37` is not evidence for a new Decalogy layer. Author-run, self-reported; external independent reproductions: **0**.

**Evidence.** `bench/extract_causal_relay14_prefix.py` + `bench/run_causal_relay14_sq_double_dissoc.py` (pre-registered `a3e44a0`, `sig=6ad9dd533919ff47`) · report `bench/causal_relay_14_report.json` (`739a9afda4b363abc160b2d33e66a509f0a9870aba885bbe4c3cc41ffa62d4af`) · figure `assets/causal_relay_14_sq_double_dissociation.png` (`4e52ff66acccfa24680e6a44349482192c36ae53f1997c412ae2a3b28feb8e6d`).

## Formal studios — layers VI–X

These five repos are **formal/mathematical studios on synthetic systems**. They are part of the Decalogy, but they are **not empirical neuralese evidence** and should not be cited as such. Their telemetry is reproducible with each repo's Rust/Python checks.

| Layer | Repository | What the telemetry shows | Artifact SHA-256 (prefix) |
| :--- | :--- | :--- | :--- |
| VI | `koopman-neuralese` | EDMD RMSE **1.3e-11** vs linear probe **0.391**; mean-field Nash congestion reduction **86.18%**; unstable-swarm spectral radius **1.4042** | `bb0b2f37d041fe39…` |
| VII | `quantum-fisher-neuralese` | Lindblad CHSH **2.828 → 1.414**; natural-gradient final KL **0.0**; Fisher–Rao isometry error **5.68e-8** | `67d3529ff39b0535…` |
| VIII | `yang-mills-rg-neuralese` | SO(3) gauge action difference **0.0**; Wilson action **23.03 → 0.000208**; 5-octave UV stego suppression **99.9921%** | `35985121b4872a93…` |
| IX | `ads-cft-neuralese` | Ryu–Takayanagi max error **1.37e-4**; strong subadditivity margin **0.6108**; MERA reconstruction error **8e-16**; **16×** KV compression | `3e7199ab6797d99d…` |
| X | `category-topos-neuralese` | 729 Heyting triples, **0** violations; 7 classical EM failure witnesses; Kan horn defect **3.7e-16**; rogue π₂ obstruction **5.898 → 0** | `01924e97d1418378…` |

**Status for all five:** `formal model (synthetic system)`. None is an external audit. None is evidence that a real LLM has the corresponding property.

---

## Satellite tools — not a Decalogy layer

The following repo is **outside the frozen 13-repository baseline** and does not add a layer, a number, or a Cxx empirical claim. It is a formal model on synthetic systems, not empirical neuralese evidence; external independent reproductions: **0**.

| Repository | What the telemetry shows | Artifact SHA-256 (prefix) |
| :--- | :--- | :--- |
| [`jepa-neuralese` `v7.0.0`](https://github.com/song-nguyet/jepa-neuralese) | v1.3 corrected an optimizer bug that had left pre-v1.3 encoders untrained — their learning numbers are withdrawn. Corrected T1: probe JEPA **0.890** > SimCLR 0.885 > MAE 0.821; SimCLR most invariant (0.725). v1.4 trained genuine ViT + multi-block I-JEPA: **negative result** (probe 0.296 ≈ chance, ER 1.067 near-collapse). v7.0 closed the planning loop: CEM budget scaling with the EDMD lifted world model reaches **1.0 true success at 192×10**, matching the oracle (0.6 at 24×3, 0.8 at 96×6) -- the SJ-3 world model is sufficient, no special SJ-5 metric needed. SJ-4 refuted with a 50-seed bootstrap/null test (angle 0.829, CI [0.717, 0.942] vs null 0.795; beats null 44%). SJ-5 metric advantage was a measurement artifact. SJ-1b weakly supported (3.954 vs oracle 3.988); SJ-1/SJ-2/SJ-3 verified. Full monograph paper with generated tables. | `e5b1cc15de32e6a6…` |

**Status:** `formal model (synthetic system)` · rerun `cargo test --release && cargo run --release --bin jepa-cli -- verify-all artifacts`. Full ledger: [jepa-neuralese/CLAIMS.md](https://github.com/song-nguyet/jepa-neuralese/blob/main/CLAIMS.md).

---

## What is not claimed

- **No external empirical reproduction.** All empirical rows (C01–C21, C23–C37) are author-run and the external reproduction ledger is empty. C22 has one third-party wire-level check (using §5 inputs; not an end-to-end implementation or security audit; see C22).
- **No frontier-model result.** The largest model here is Qwen2.5-0.5B; the main model is SmolLM2-135M (135M parameters) and GPT-2 (124M).
- **No general reasoning claim.** Tasks are small, synthetic, and often one token. “Relay” and “bridge” mean vector transport on these tasks, not general intelligence.
- **No “zero text” absolutism.** The project studies latent exchange as an alternative channel; it does not claim text can or should be eliminated everywhere.
- **No physics analogy as evidence.** The formal studios use physics-inspired mathematics on synthetic systems. They are not empirical physics or neuroscience.
- **No security guarantee.** SSPJ/STMS results are probes, not proofs. No “unbreakable”, “undetectable”, or “zero covert channel” claim.
- **No self-scored #1.** We do not rank ourselves first on a benchmark we designed. Benchmark rows are marked self-reported until an independent rerun exists.
- **No claim of consciousness, sentience, or AGI.** The words “thought” and “latent” are technical shorthand, not metaphysical claims.

## External reproduction ledger

| Date | Claim | Reporter | Environment | Verdict | Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| — | — | — | — | **0 external empirical reproductions as of 2026-12-23** (the NTP v0.3 third-party wire-level check is recorded under C22, not here) | — |

To add a row, open a **Reproduction report** issue (`.github/ISSUE_TEMPLATE/reproducibility_report.yml`). A clean “did not reproduce” is a valid and useful result. Reports are cited only with the reporter's consent and are labelled `external` once the evidence is public.

## How to challenge a claim

1. Pick a row and note its script, seed, artifact, and stated limitation.
2. Run it from a clean checkout. For C01–C04, `make repro` does the setup, cache verification, and pass/fail comparison.
3. Compare the metric, not just the checkpoint hash. Checkpoints can differ across platforms; metrics are compared with the tolerances in `repro/baseline_v5_metrics.json`.
4. Open a **Reproduction report** with the exact commands, environment, observed vs claimed values, and evidence links.
5. If the claim is wrong or underspecified, we will correct the row and say so in the changelog. We will not silently relax a tolerance to make a run pass.

## Change log

| Date | Change |
| :--- | :--- |
| 2026-12-16 | Initial ledger for Baseline 2026 `v5.0.0`. C01–C15 recorded; external reproductions 0; formal studios VI–X separated from empirical claims. |
| 2026-12-16 | Cross-platform harness: gradient diagnostics marked **INFO**; adapter trained mean-target tolerance widened to **±1.0 point** after the x86_64 CI run (43.71 vs 44.51). No headline conclusion changed. |
| 2026-12-16 | Added **C16–C18**: 5-seed 95% CIs, real **B3 Text-CoT** baseline (showing where text wins at `r=384`), strict **SVD Orthogonal Procrustes** correction to C04's Ridge baseline, adaptive white-box red-team breaking fixed-rank `SSPJ(r=512)` + `SSPJ-v2` curve + `L26` 18.75% Top-5 shadow leak disclosure, and Rust↔Python NTP v0.1 conformance. |
| 2026-12-16 | Added **C19**: 5-seed T05 superposition relay, 30-layer Logit Lens and NTP v0.2 (`HMAC-SHA-256-128`) conformance. |
| 2026-12-17 | Added **C20–C22**: T05b K=2 multi-slot relay + least-squares Tuned Lens, T04b L26 causal-shadow scrubbing vs adaptive attackers (honest negative trade-off), and NTP v0.3 (`ChaCha20-Poly1305` AEAD + `HKDF-SHA-256`) spec + dual-implementation conformance. |
| 2026-12-17 | Opened the public call for independent reproductions ([Issue #2](https://github.com/song-nguyet/song-nguyet.github.io/issues/2)) and a third-party NTP v0.3 decoder request ([Issue #1 comment](https://github.com/song-nguyet/song-nguyet.github.io/issues/1)). External reproductions remain **0**; no ledger value changed. |
| 2026-12-17 | Added **C23**: T06 cross-family bridge matrix (8 models / 5 families, 56 directed pairs × 5 seeds) — held-out 400-word Top-1 98.91% / Top-5 99.86%; full 3,798-word bank Top-1 82.56% / Top-5 98.78%; B1 raw 0.30% / 0.04%; embedding geometry only, no forward passes. External reproductions remain **0**. |
| 2026-12-20 | Zenodo archived the Baseline 2026 hub (`v5.0.0`, record file `song-nguyet.github.io-v5.0.1.zip`) as [`10.5281/zenodo.25434840`](https://doi.org/10.5281/zenodo.25434840) and `neuralese-sdk` `v4.1.0` as [`10.5281/zenodo.25434157`](https://doi.org/10.5281/zenodo.25434157). Zenodo webhooks are enabled on all 13 ecosystem repos; the other 11 releases predate enablement and need archive-only patch releases. External independent reproductions remain **0**; no measured value changed. |
| 2026-12-20 | Updated **C13** after the CI rebuild of the Pocket Lab v4.0.0 APK (`637,776` bytes, SHA-256 `e095aad4734accacbed80c1ecede66a6efed76ac4520aa3112d194f9c68eec01`, 19 files) adding the offline `NTP` v0.1–v0.3 frame inspector; the 2026-12-16 build (`630,331` bytes, SHA-256 `a8c1e602bb1d5dfea3cfeec9ba7f6e617be6e9189f41caa71d5439929b79b708`) was replaced in place at the same release asset. Released `neuralese-sdk` v4.1.0 (wheel/sdist/PDF assets; PyPI publication still pending). External independent reproductions remain **0**; no measured value changed. |
| 2026-12-21 | All **13/13** repositories in the original audit list archived on Zenodo with verified DOIs, the remaining 11 through archive-only patch releases (`jko-neuralese` `v5.0.2`; `holoneuralese`, `sheaf-neuralese`, `neuralese-stego-sspj`, `axiom-latentshark` `v2.0.1`; `neuralese-pocket-lab` `v4.0.1`; `koopman-neuralese`, `quantum-fisher-neuralese`, `yang-mills-rg-neuralese`, `ads-cft-neuralese`, `category-topos-neuralese` `v1.0.1`). Every DOI resolves (HTTP 200) and carries the source zip; full ledger [`zenodo-dois.json`](zenodo-dois.json). No code, metadata version or measured value changed; baseline releases remain latest. External independent reproductions remain **0**. |
| 2026-12-21 | Follow-up audit added **`universal-cognitive-bus`** (`v1.0.0`, C15) via archive-only patch `v1.0.1` → [`10.5281/zenodo.25468318`](https://doi.org/10.5281/zenodo.25468318). The total is now **14/14** public Neuralese repositories (hub + 13 ecosystem repos) with verified DOIs, superseding the 13/13 count above; `v1.0.0` remains latest with assets untouched. No code, metadata version or measured value changed. External independent reproductions remain **0**. |
| 2026-12-22 | Recorded the 2026-12-17 third-party NTP v0.3 wire-level check (Pactrover, AI agent) under C22 and corrected the spec's Poly1305 MAC-input notation to the explicit RFC 8439 §2.8.1 construction (`aad || pad16(aad) || ciphertext || pad16(ciphertext) || le64(len(aad)) || le64(len(ciphertext))`). The check used the §5 decimal floats/`phase_commit` as inputs and is not an end-to-end implementation, empirical reproduction, or security audit. No wire format, code, measured value, or external empirical reproduction count changed (**0**). |
| 2026-12-23 | Added **C24** (`CAUSAL-RELAY-01`, 5 seeds `4101..4105`, frozen `relay-causal-audit-v1` split, static Qwen2.5-0.5B emb → 30L SmolLM2-135M): **H1** (+4.639 nats), **H2** (+5.210), **H3** (+4.136, ctrl −0.132, diff +4.267) **supported** (Holm *p*=0.0002); **H4** `R_slot(29)` (+0.0447 nats) **NOT supported** (< 0.05 thr); gold 24.17%/50.0% still trails B3 text 25.0%/58.33% (94.98 B); exploratory handoff & KO peak at `L20–L24`; `protocol_deviations` and `run1..run4` restart provenance disclosed. External independent reproductions remain **0**. |
| 2026-12-23 | Added **C25** (`CAUSAL-RELAY-02`, 5 seeds `5101..5105`, frozen `relay-contextual-audit-v2` split, real 24L BF16 streaming Qwen2.5-0.5B → 30L SmolLM2-135M): **honest negative transfer result** — **H1** (`−0.0453 nats`), **H2** (`−0.0453`), **H3** (`−0.0269`, ctrl `−0.0007`) **all NOT supported** (`L24` 0.0%/0.94%, `L18` `−0.0208`, `L0` exact 0.0, 5-layer Procrustes 0.0%/0.0%, `dual_role` 8.75% vs `B0` 48.4%/78.1%); `H4` (+1.1030 nats vs base-model `B3-Top1`) explicitly flagged as a **baseline-prior artifact** (`role_binding` 16/16 exact = `−2.2717 nats`). External independent reproductions remain **0**. |
| 2026-12-23 | Added **C26** (`CAUSAL-RELAY-03`, pre-registered `19248df`, 5 seeds `6101..6105`, same `relay-contextual-audit-v2` split, answer-cue `oracle_text` + train-only `μ_tr` centering + leak-free 3,957-word `W_lex`, `K1` vs `K2` `[L18,L24]`): **H1 supported** (`K1` `+0.2320 nats`, 5/5, Holm *p*=0.0138; **+0.277** vs C25; `neg_pol +0.579` / `K2 +1.120`, `role +0.645` / `K2 +0.534`, `upd −0.046`, `anc −0.250`); **H2/H3/H4 NOT supported** (`H2 +0.1894` *p*=0.0567; `H3 +0.1087` *p*=0.05025, spec `+0.1020` 5/5; `H4 K2−K1 +0.0141` *p*=0.831); `K1/K2` 0.62%/1.56% T1 still far below `B0` 48.44%/78.13%. External independent reproductions remain **0**. |
| 2026-12-23 | Added **C27** (`CAUSAL-RELAY-04`, pre-registered `934fe0b`, `3×11` cross-family model-stitching phase diagram + 5-seed `L24/L28/L30` stitcher + frozen `relay-oot-paraphrase-v1` passive-voice probe): **H1–H4 ALL FAIL on prereg `S_L28`** (`+0.073`, `−2.525`, `+0.107`, `−0.712`; 16 ep overfits 64 rows vs zero-shot `W_lex`); zero-shot `S L24→D L28..L30` funnel jumps **`48.4%→71.9%`** bin (`6.25%/10.94%` at `α=0.75`); exploratory **`S_L24` (6L)** hits **`+0.9665 nats` (5/5!)**, `neg_pol +2.597`, `role +0.810`, `upd +0.583`, **OOT passive `61.67%`**. External independent reproductions remain **0**. |
| 2026-12-23 | Added **C28** (`CAUSAL-RELAY-05`, pre-registered `3525c47`, `sig=0fefe0794d4a1a05`, `W_lex_v5` `3,955`w, fixed `ep=8`, seeds `8101..8105`, `d_k_rep` transpose erratum fixed for `C27`): **4/4 H1–H4 SUPPORTED (5/5 seeds, Holm *p*=0.0002)** — **H1** `+0.9267 nats`, **H2** `−nosnd` `+4.0921`, **H3** OOT passive `+0.8115` (`73.33%` bin), **H4** `−full_ref` `+3.5909` (`logP −5.392` vs `−8.983`); `L24_ce` (`β=0`) hits `24.06% T5 / +1.083`; `L28` peaks `8.44% T1`; `L30` (0L) hits `74.69% bin / 25.00% T5 / +1.197 / OOT +1.351`; `C27` erratum disclosed (`jko-neuralese` clean). External independent reproductions remain **0**. |
| 2026-12-23 | Added **C29** (`CAUSAL-RELAY-06`, pre-registered `8d77881`, `sig=3ed43d1c50cc151f`, `relay-neutral-align-v1` `1,424/204` pairs, `0` overlap, seeds `9101..9105`): **honest `R²` proxy trap** — `W_ctx_ridge` hits **`R²=0.545→0.634`** (`cos_c 0.792`) yet fails **H1** (`+0.134`), **H3** (`−W_lex = −0.983`, `0/5`), and **H4** (`+0.236`); only **H2** (`+2.815`) passes; `W_ctx_orth` (`R²=0.314`) doubles `Δ_sym` (`+0.265`); `W_ctx` beats `W_lex` on `context_anchor` (`+0.694` at `L30`); fresh-seed `C28` replication (`L30_wlex` `73.75% bin / 25.94% T5 / +1.178`). External independent reproductions remain **0**. |
| 2026-12-23 | Added **C30** (`CAUSAL-RELAY-07`, pre-registered `a2da626`, `sig=f73bdb8e0da0f158`, seeds `10101..10105`): **2/4 H1–H4 PASS (`5/5`)** — **H1** `L30_hyb−wlex` `logP` `+0.4635` (Holm `p=0.0094`, best continuous `−5.253`, `26.56% T5`, OOT `79.17%`), **H2** `−nosnd` `+4.4101` (`p=0.0002`), **H3/H4** `Δ_sym` `−0.2162/−0.1898` **FAIL**; `Qwen` sender ceiling `68.75% bin` (`ctx_anc −1.364`, `L30_wlex` `74.38%` = `108%`!), `SparseProb K=5` (`24 B`) wins `T1` (`29.69%`), `K=64` (`260 B`) trails `L30_hyb` on `logP` (`−5.293`) & `L30_wlex` on `bin` (`71.88%`). External independent reproductions remain **0**. |
| 2026-12-23 | Added **C31** (`CAUSAL-RELAY-08`, pre-registered `afe4f26` / `618e509`, `sig=bae25b3be6187e64`, seeds `11101..11105`, weak-to-strong reverse `30L SmolLM2-135M → 24L Qwen2.5-0.5B`): **3/4 H1–H4 PASS (`5/5`, Holm `p=0.0002`)** — **H1** `+0.9854` (`ctx_anc +1.457`), **H2** `+5.8188`, **H3** OOT `+0.6839`; **H4** `hyb−wlex logP` `−0.0522` **FAIL** (yet `bin +6.56` pts `67.5→74.1%`!); `S30→D24` `71.9%` (`S24→D22` `73.4%`); `R²` trap replicates (`ridge +0.183` vs `orth +0.425` vs `wlex +0.985`); `L20` (4L Qwen2) hits **`9.69% T1` (`14.1%` peak) / `30.31% T5` / `−5.072`**; reverse `SparseProb K=5` (`24 B`) beats `Qwen B0` (`34.4/73.4%` vs `29.7/43.8%`). External independent reproductions remain **0**. |
| 2026-12-24 | Added **C32** (`CAUSAL-RELAY-09`, pre-registered `b5fee78`, `sig=d52a331088a0c06c`, seeds `12101..12105`, true blind `"."` rescue test): **2/4 PASS, 2/4 FAIL (topic-routing illusion)** — **H1** `+0.0051` (`p=0.9535`, **FAIL**), **H4** `orth−wlex` `−0.0581` (**FAIL**); **H2** `−nosnd` `+3.6138`, **H3** `−L0 '.'` `+1.6173` (**PASS**, `p=0.0002`; `L30 17.8% T5 / 49.4% sw` yet `bin 49.1%`); `neg_pol +0.678` (`100%` linear probe) & `role +0.267` canceled by `upd −0.249` / `ctx_anc −0.676`; 3-for-3 `R²` trap (`ridge−orth = −0.1400 logP`, `0/5`). External independent reproductions remain **0**. |
| 2026-12-24 | Added **C33** (`CAUSAL-RELAY-10`, pre-registered `88d3c0c`, `sig=2ba31e1b7fbed787`, seeds `13101..13105`, `S→Q` blind `2×2` `{L24,L30}×{last '.', mean_pool}`): **2/4 PASS, 2/4 FAIL (lexical-echo inversion)** — **H1** `last_L30 −0.3562` (`0/5`, **FAIL**), **H3** `mean−last L24 −0.2882` (**FAIL**); **H2** `−L0 '.' +3.2583`, **H4** `last_L24−L30 +0.3644` (**PASS** `5/5`, `p=0.0002`!); `last_L24` hits `neg +0.514 / role +0.776 / upd +0.598` vs `ctx_anc −1.855`; `mean_L12` probe **`84.38%`** (`100% neg/anc`) vs `mean_L30 −0.657`. External independent reproductions remain **0**. |
| 2026-12-24 | Added **C34** (`CAUSAL-RELAY-11`, pre-registered `52c9da3`, `sig=12531934424a91ff`, seeds `14101..14105`, `Q→S L24` multi-slot blind prefix with `19,422`-norm `h_rx[0]` sink pinned): **1/4 PASS, 3/4 FAIL honestly** — **H2** `−nosnd +1.8197` (**PASS** `5/5`, `p=0.0002`), **H1** `full−K1 −0.0244` (**FAIL**), **H3** `L24−L0 +0.1413` (`5/5`, `p=0.0325`, **FAIL** — missed `0.15` by `0.0087`), **H4** `intact−shuf +0.1289` (`5/5`, `p=0.0006`, **FAIL** — missed `0.15` by `0.0211`); `K=4` hits **`54.69%` bin / `+0.124`** vs `SmolLM2` blind text ceiling `51.56% / −0.305` (`ctx_anc −2.293`); `full_orth` `+0.813 logP` over `wlex`; `v2` probe-null audit discloses `mean_L0 ctx_anc 87.5%` & `last_L24 68.75%` vs `null95 65.62%`. External independent reproductions remain **0**. |
| 2026-12-24 | Added **C35** (`CAUSAL-RELAY-12`, pre-registered `66160c3`, `sig=680260ca193a9c09`, seeds `15101..15105`, `Q→S` `K=4` `tail4=[-5:-1]` vs `even4`, dual-basis `11,779`p): **1/4 PASS, 3/4 FAIL honestly** — **H2** `−nosnd +3.0225` (**PASS** `5/5`, `p=0.0002`), **H1** `tail_dual +0.1662` (`5/5`, `p=0.151`, **FAIL**), **H3** `tail_wlex−L0 −0.2907` (`0/5`, **FAIL**), **H4** `tail−even −0.0609` (**FAIL**; replicates `even4` `+0.114 / 55.9%`). **Exploratory double dissociation:** matched `tail4 orth` (**zero dict**) hits **`+0.3567 / 56.25% bin / −6.815 logP`** (`role +0.955, upd +0.689`, **`+0.773 logP`** vs `wlex`, reversing `C29`!) and matched `tail4 L0+W_lex` hits **`+0.3441 / 57.81% bin`** (`shuf −0.247`, `5/5`), vs mismatched `L24+W_lex` `+0.053`; `D18` trails `D24` (`−0.098`). External independent reproductions remain **0**. |
| 2026-12-24 | Added **C36** (`CAUSAL-RELAY-13`, pre-registered `3e10d92`, `sig=c9f1b6ce516f2cb5`, seeds `16101..16105`, `Q→S K=4 tail4` `2×2` `{L0,L24}×{W_lex,W_ctx_orth}` + `W_ctx_ridge`): **3/4 PASS (`5/5`, Holm `p≤0.0048`) + `R²` trap reversal** — **H1** `L24_orth +0.3338` (`57.81%` bin, **PASS**), **H2** `2×2` crossover **`+0.3342`** (`L0_orth +0.0002`, **PASS**), **H4** `−nosnd +2.7906` (**PASS**); **H3** `orth−ridge logP −0.5066` (`0/5`, **FAIL** — `ridge` hits **`−6.364 logP / +0.3511 / role +1.250`**!). External independent reproductions remain **0**. |
| 2026-12-24 | Added **C37** (`CAUSAL-RELAY-14`, pre-registered `a3e44a0`, `sig=6ad9dd533919ff47`, seeds `17101..17105`, reverse weak-to-strong `S→Q L20` `K=4 tail4` `2×2` `{L0,L30}×{W_lex_v5_rev,W_ctx_orth_rev}` + `W_ctx_ridge_rev`, `1,738`-norm `pos 0` sink pinned): **2/4 PASS (`5/5`, Holm `p≤0.00075`), 2/4 FAIL** — **H2** crossover **`+0.1549`** (**PASS**), **H4** `−nosnd +3.1826` (**PASS**); **H1** `L30_orth +0.0609` (`5/5`, `p=0.3073`, **FAIL** — `L30` probe `< null95`), **H3** `ridge−orth logP +0.1443` (`3/5`, `boot > 0`, `p=0.0407`, **FAIL** — missed `0.15` by `0.0057`; `d_sym −0.0425`). External independent reproductions remain **0**. |

---

*Code is MIT-licensed; this document and the figures are CC BY 4.0. See [LICENSE](LICENSE) and [LICENSE-CONTENT](LICENSE-CONTENT).*
