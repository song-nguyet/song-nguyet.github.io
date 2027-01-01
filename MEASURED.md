# What is actually measured in v5.0

> **Baseline 2026 (`v5.0.0`) · published 2026-12-16, revised 2026-12-25 · [Tiếng Việt](MEASURED.vi.md)**
> One chart, one table, one paragraph on what is not yet known. Every number below belongs to a row in [CLAIMS.md](CLAIMS.md), where you can find its script, seed, artifact SHA-256 and stated limits. To rerun C01–C04 yourself, use [REPRO.md](REPRO.md) (`make repro`). New to the terms? The bilingual [Neuralese Academy](academy/README.md) explains vector states, relays, NTP frames, firewall limits, and how to read these evidence labels without changing any result below.
> **Scope:** this note freezes the Baseline 2026 evidence (C01–C15, v5.0.0). Later Phase 1–2 and post-freeze additions (**C16–C56**: 5-seed intervals, real B3 Text-CoT, adaptive white-box red-team, T05/T05b multi-slot & tuned lens, T04b L26 shadow scrubbing, NTP frames v0.2–v0.4, T06 8-model / 5-family bridge matrix, the 33-study causal-relay series `CAUSAL-RELAY-01..33`, and the Wave-5 development-only pilots) live in [CLAIMS.md](CLAIMS.md) and are not part of the frozen baseline.

![What is actually measured in v5.0: Top-1 accuracy on held-out tasks](assets/measured-v5.svg)

## The short version

Four headline results rerun from one command on a CPU. They are real measurements on **small pretrained models and small, project-built tasks** — not frontier-model results, not free-form reasoning, and not independently reproduced.

- **C01 — cross-family relay.** Raw Qwen2.5-0.5B scores **8.33%** Top-1 on 12 held-out one-token tasks; the trained 30-layer relay to SmolLM2-135M scores **33.33%** Top-1 / **75.0%** Top-5. A text-oracle upper bound is 58.33% / 100%.
- **C03 — 30-layer latent adapter.** The adapter reaches **75.0%** Top-1 / **91.67%** Top-5 — a **tie** with the direct 0-hop readout on Top-1 (75.0%), and worse on Top-5 (100%) and mean target probability (44.51% vs 52.35%). It beats the raw COCONUT-style single latent (50.0% / 66.67%), but it is not a general chain-of-thought win.
- **C04 — 3-LLM bridge.** On 400 held-out words, the learned bridge reaches **100%** 1-hop and **99.75%** 2-hop Top-1; the linear baselines reach 48.0% and 2.25%. This is embedding retrieval over a shared vocabulary, not sentence translation.
- **C15 — K=3 cognitive bus.** The trained bus reaches **31.25%** Top-1 / **68.75%** Top-5 on 16 unseen tasks (blind baseline 0.0% / 6.25%; text oracle 68.75% / 87.5%). A direct-slot erasure probe reports dictionary inversion **100% to 0%** in the original report and **81.25% to 0%** in two isolated 2026-12-24 author reruns with the same utility/checkpoint hash; the scrubbed branch zeros the measured subject slot before checking it, so this is not a general privacy or red-team result. See [REPRODUCTION_AUDIT_2026-12-24.md](REPRODUCTION_AUDIT_2026-12-24.md).

## The one table

| ID | What was measured | Headline (held-out) | Status | Rerun |
| :--- | :--- | :--- | :--- | :--- |
| **C01** | Cross-family 30-layer relay, Qwen2.5-0.5B → SmolLM2-135M | Top-1 **33.33%**, Top-5 **75.0%** on 12 one-token tasks (raw Qwen 8.33 / 8.33; oracle text 58.33 / 100) | `measured (internal)` | `make repro` |
| **C02** | SSPJ covert-bit probe inside the relay | Bit accuracy **98.54% → 49.71%** after SSPJ | `measured (internal)` | `make repro` |
| **C03** | 30-layer SmolLM2 latent-CoT adapter | **75.0%** Top-1 / **91.67%** Top-5; ties direct 0-hop (75.0%), lower mean target probability (44.51% vs 52.35%) | `measured (internal)` | `make repro` |
| **C04** | 3-LLM bridge (Qwen2.5 ↔ GPT-2 ↔ SmolLM2) | **100%** 1-hop / **99.75%** 2-hop Top-1 on 400 words (linear 48.0% / 2.25%) | `measured (internal)` | `make repro` |
| **C05** | Full 30-layer latent-CoT benchmark | K=4 mean target prob **60.6%** vs COCONUT **42.25%** and direct **57.48%**; **1.129×** step speedup | `measured (internal)` | manual |
| **C06** | Cross-family Qwen2.5 → SmolLM2 stego + SSPJ | **100% → 50.65%** covert bits; cosine 0.7254 clean / 0.6967 after SSPJ | `measured (internal)` | manual |
| **C07** | Real SmolLM2-135M STMS/SSPJ | 32-bit **100% → 50.68%**; **96.88%** utility retained; RMT z **132.018 → −1.709** | `measured (internal)` | manual |
| **C08** | NPCAP Security Zoo v1 | ROC AUC **1.0**, threshold accuracy **100%** on 8 synthetic traces | `measured (internal)` | manual |
| **C09** | HoloNeuralese 3-family bus | Anchor alignment **0.9162 / 0.9162 / 0.7101**; 2 Byzantine rogues isolated | `measured (internal)` | manual |
| **C10** | Sheaf 3-LLM cycle holonomy | Normalized holonomy **0.8924**; cut → **64** global sections, frustration 0 | `measured (internal)` | manual |
| **C11** | AXIOM-SHARK proofs, RMT, crosscoder | **5/5** theorems in its own kernel; RMT z **320.875 → 1.244**; **100%** covert suppression | `formal model` | manual |
| **C12** | Neuralese SDK 10-layer audit | All 10 layers certified in **3.5 ms**; MCP / HTTP / NTP-2 self-tests pass | `measured (internal)` | manual |
| **C13** | Pocket Lab v4.0.10 APK | Signed Android demo (+ offline `NTP` v0.1–v0.4 inspector + seven-lesson Neuralese Academy with PWA icons, appendix, complete C01–C56 Claim Explorer, JSON progress export/import with native MediaStore save, hardened WebView; emulator WebView smoke; declares `INTERNET` for local probes only; persistent keystore from v4.0.3; legacy v4.0.2 uninstall-first; earlier `v4.0.0` device-run; v4.0.10 archive-inspected and emulator-smoked, not physical-device reinstalled) | `demo` | manual |
| **C14** | Hub site, film, PDFs | Communication artifacts | `demo` | n/a |
| **C15** | 13-repo cognitive bus (K=3) | **31.25%** Top-1 / **68.75%** Top-5 on 16 unseen tasks; direct-slot erasure probe **100% → 0%** orig (**81.25% → 0%** in 2026-12-24 author reruns), **68.75%** Top-1 retained; not general privacy evidence | `measured (internal)` | manual |

## What is not yet known

Twelve to sixteen tasks per claim, one token per task in the relay and adapter, one training run per claim, and three small models (124M–0.5B parameters). **Nobody outside the project has reproduced any number**, so every row is `measured (internal)`, `demo` or `formal model`, and the external ledger is empty. At the freeze there was no scaling study, no confidence interval across seeds, and no adaptive red-team of the SSPJ/STMS defence. **C16–C56**, added after the freeze, now report 5-seed intervals, 1–3-hop lexical retrieval, one adaptive white-box probe, multi-slot/tuned-lens and shadow-scrubbing tests, NTP v0.2–v0.4 conformance, an 8-model / 5-family embedding bridge matrix, and 33 causal-relay studies (`CAUSAL-RELAY-01..33`, including honest negative results, `C41`'s self-correction of `C40`, development-only pilots such as C48/C51/C53/C54, 3-family zero-text 2-hop relay C55, and reverse stitching into Pythia-70M plus 6-fold LOPO evaluation C56), while the external ledger stays empty. The physics-inspired studios (layers VI–X) are formal models on synthetic systems — they are not evidence that a real LLM has the corresponding property, and no physics analogy is used as empirical proof. The 1.13× speedup in C05 is one machine and one vocabulary. The 100% bridge result is 400-word embedding retrieval, not free-form reasoning. Cross-platform runs also show that finite-difference gradient diagnostics and the adapter's mean target probability drift with BLAS and CPU: `make repro` gates **41** structural and headline checks and reports **2** gradient diagnostics as INFO. A clean “did not reproduce” is a useful result; the ledger is designed to record it.

## How to check a claim

1. Pick a row in [CLAIMS.md](CLAIMS.md) and read its *Not measured / limits* line.
2. Run `make repro` for C01–C04, or the row's script for C05–C41. Sources, Hugging Face revisions and cache hashes are pinned in [`repro/baseline_v5_metrics.json`](repro/baseline_v5_metrics.json).
3. Compare the **metric**, not the checkpoint bytes. Checkpoint SHA-256 values are reported for comparison, but they differ across platforms; metric tolerances are explicit.
4. Open a **Reproduction report** issue with commands, environment, observed vs claimed values and evidence. Reports are labelled `external` once public. We will correct the row and say so in the changelog.

---

*Code is MIT-licensed; this note, the chart and the table are CC BY 4.0. External independent reproductions: **0** as of 2026-12-25.*
