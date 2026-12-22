# Flagship paper — outline and arXiv abstract

> **Working title:** *Cross-family continuous latent relay: gains, negative results, adaptive red-teaming, shadow scrubbing, and a confidential frame*
> **Status:** preprint draft `v1.2` (`paper/flagship_empirical_v1.tex`), 2026-12-17. Not submitted. Target: arXiv #1 in Phase 1 (Jan–Feb 2027), then an ML venue.
> **Claims covered:** C01–C23 (frozen Baseline C01–C15 + Phase 1–2 internal results C16–C23); Bench v2 design.
> **Rule:** every number in the paper must map to a row in [CLAIMS.md](../CLAIMS.md) and a frozen split hash.

## Abstract (draft)

> Can a small pretrained language model transmit a concept or an uncollapsed hypothesis mixture to a different model family through a continuous latent vector without decoding to discrete text, and when is doing so actually better than sending UTF-8 words? We study this question empirically across small open models — Qwen2.5-0.5B, GPT-2 and the full 30-layer SmolLM2-135M for relay and reasoning, and eight open-weight embedding tables from five families for cross-family geometry — under a pre-registered claims ledger (C01–C23) with frozen splits and five-seed 95% Student-t confidence intervals. On 12 held-out single-word concept-relay tasks (T01), a 30-layer relay lifts unseen Top-1 accuracy from 8.33% (raw transfer) to 33.33% (95% CI [20.66%, 46.01%], Top-5 78.33%); however, a real nearest-token text baseline (B3) reaches 58.33% Top-1 in 96.9 UTF-8 bytes at rank r=384 and only degrades (25.0% Top-1) under severe rank-48 spectral truncation. We report a series of corrective negative and red-team findings: (1) a 30-layer intra-model latent-CoT adapter (C03) ties a direct 0-hop readout (75.0% Top-1) and loses on mean target probability (44.51% vs 52.35%); (2) replacing unconstrained Ridge regression with strict SVD Orthogonal Procrustes (WᵀW = I; semi-orthogonal for rectangular maps) eliminates the previously observed 2-hop linear hubness collapse (2.25% → 97.75% on 4,015 words, narrowing the nonlinear SiLU bridge gain to +0.65..+1.25 points); on a frozen 3,798-word shared single-token bank across eight open-weight models from five families (56 directed pairs, 2,048 train words per seed), the same strict Procrustes map reaches 98.91% held-out 400-word Top-1 (same-family 100.0%, cross-family 98.78%; raw-transfer control 0.30%) and 82.56% full-bank Top-1 / 98.78% Top-5, showing that lexical embedding geometry is almost linearly alignable across families but is not a reasoning result; (3) an adaptive white-box attacker who knows the defender's SVD basis U_r completely bypasses fixed-rank SSPJ (100.0% covert bit survival), motivating randomized-rank boundary-dither SSPJ-v2 (~50.0% survival at 99.05–100% lexical retention); and (4) defender-side linear scrubbing does not remove the residual L26 split-privacy shadow at usable utility (13.75% → 10.0% adaptive A2 Top-5 at proj_k8 while utility Top-1 slips 68.75% → 67.5%; weak A1 stays 18.75% against 0.477% chance). On 16 held-out superposition mixtures (T05), one continuous slot reaches KL 1.13 bits versus 0.61 bits for an explicit 2-word text prompt; giving the channel two continuous slots (T05b: KL 1.08 bits, Dual-Top-5 32.5%, Top-1 18.75%) narrows but does not close the gap. A 76-byte NTP v0.3 frame adds RFC 8439 ChaCha20-Poly1305 AEAD payload encryption and RFC 5869 HKDF-SHA-256 subkeys under a pre-shared key only (no forward secrecy), with two author-written implementations passing conformance. All results are author-measured and currently have **zero external reproductions**. We release pinned sources, frozen splits, artifact hashes and a one-command CPU reproduction. The contribution is a measured baseline and an honest failure map, not a claim of general latent reasoning.

Plain-text copy: [`abstract.txt`](abstract.txt). LaTeX source: [`flagship_empirical_v1.tex`](flagship_empirical_v1.tex) (compiled by CI workflow `paper.yml`).

## Contributions

1. **A cross-family 30-layer relay** with a held-out one-token protocol, a raw-transfer control and a text baseline (C01, C16).
2. **A 3-model bridge and an 8-model / 5-family bridge matrix** evaluated at 1/2/3 hops and across 56 directed single-token embedding pairs against strict SVD Orthogonal Procrustes, correcting the Ridge hubness artifact (C04, C17, C23).
3. **Negative results on latent reasoning and defenses:** the 30-layer adapter ties a direct readout (C03); fixed-rank SSPJ is broken by a white-box attacker and needs randomized-rank SSPJ-v2 (C18); linear scrubbing of the L26 shadow trades small leak reductions for disproportionate utility loss (C21); tuned lens readability drops sharply in middle layers (C20).
4. **Superposition relay evidence:** one continuous slot beats greedy 1-word text on KL but loses to explicit 2-word text, and a two-slot continuous variant still loses (C19, C20).
5. **A wire protocol line with test vectors:** 52 B v0.1, 76 B v0.2 `HMAC-SHA-256-128`, and 76 B v0.3 `ChaCha20-Poly1305` AEAD + `HKDF-SHA-256`, with dual author-written Rust/Python conformance and negative vectors (C22, `NTP*.md`).
6. **A small open benchmark design (`NeuraleseBench v2`)** with frozen split hashes, a result schema, six task families (`T01`–`T06`) and separate metrics; the single composite score is retired.
7. **A reproducibility report** including the cross-platform drift CI caught and the policy adopted (Note #2).

## Paper structure

| Section | Content | Evidence |
| :--- | :--- | :--- |
| 1. Introduction | The question, why text is the default, what would count as evidence | — |
| 2. Related work | Latent CoT (COCONUT), embedding alignment / Procrustes, cross-model communication, steganography defenses | citations |
| 3. Setup | Models, tokenizers, 30-layer extraction, task construction, seeds, hardware | pinned revisions |
| 4. Relay | C01/C16 protocol, baselines, results, failure cases | `relay-12-heldout-v1` |
| 5. Bridge | C04/C17 1–3-hop; C23 T06 8-model / 5-family bridge matrix (embedding geometry only), full-bank vs held-out, cosine | `multihop-400-heldout-v1`, `bridge-8model-v1` |
| 6. Latent reasoning | C03 adapter vs direct readout vs COCONUT; C15 K=3 bus | `adapter-12-heldout-v1`, `ucb-16-heldout-v1` |
| 7. Superposition & lens | C19 T05 one slot, C20 T05b two slots, least-squares Tuned Lens | `superposition-16-heldout-v1` |
| 8. Stealth, defense & wire framing | C02/C06/C07 probes, SSPJ, C18 adaptive white-box, C21 L26 shadow scrub, C22 NTP v0.3 | `CLAIMS.md`, `NTP-v0.3.md` |
| 9. Benchmark v2 | Task cards, schema, frozen splits, baseline policy | `bench/` |
| 10. Reproducibility | `make repro`, 41 gating checks, 2 INFO diagnostics, cross-platform policy | REPRO, Note #2 |
| 11. Limitations | Small models, small tasks, linear attackers, PSK only, zero external repro | CLAIMS |
| 12. Conclusion | What is measured, what is not, what would falsify it | — |

## Figures and tables

1. **Figure 1** — Phase 2 five-seed scaling, text baseline and adaptive red-team (`assets/phase2_scaling_and_redteam.png`).
2. **Figure 2** — T05 superposition and Logit Lens waterfall (`assets/t05_superposition_and_logit_lens.png`).
3. **Figure 3** — T05b K=2 multi-slot and Tuned Lens (`assets/t05b_multislot_and_tuned_lens.png`).
4. **Figure 4** — T04b L26 shadow-scrubbing Pareto (`assets/t04b_shadow_scrub_pareto.png`).
5. **Figure 5** — T06 8-model / 5-family cross-family bridge matrix (`assets/t06_cross_family_bridge_matrix.png`).
6. **Table 1** — claims C03, C16–C23 summary with caveats.

## Limitations to state in the abstract and §11

- Small models only: three main relay/reasoning models (124M–0.5B) and eight embedding tables (up to 1.1B parameters) in T06; no frontier model.
- 12–16 tasks per claim; one token per task in the relay and adapter; 16 mixtures/subjects in T05/T05b/T04b.
- T06 is lexical single-token embedding geometry only (no forward pass or sentence reasoning), on a 3,798-word frequency-biased shared bank (six tables sliced to 16,384 rows); held-out Top-1 uses a 400-word bank (chance 0.25%) while full-bank Top-1 is 82.56%; five seeds vary only the 2,048-word fit subset on one frozen split.
- Zero external reproductions; the external ledger is empty.
- The 100% bridge result is 400-word retrieval, not free-form reasoning.
- The adapter ties the direct readout; it is not a general CoT improvement.
- SSPJ/STMS results and T04b are probes against specified attackers (adaptive linear/ridge), not a security or differential-privacy proof.
- Tuned lens is the closed-form least-squares variant (112 evaluation positions), not KL-trained translators; the translator file is not committed.
- NTP v0.3 is pre-shared-key only (no DH/forward secrecy), header metadata is cleartext, senders must never reuse `seq_nonce`, default keys are public test keys, and the two reference implementations are author-written; one independent AI-agent wire-level decoder (2026-12-17) reproduced the v0.3 vector and negative cases using the §5 decimal floats and `phase_commit` as inputs (not an end-to-end MERA derivation), with no formal verification or production security audit.
- Cross-platform gradient diagnostics and the adapter mean probability drift; policy is documented.
- The physics-inspired studios (VI–X) are formal models and are **out of scope** for the empirical paper except as clearly labelled context.

## Venue and timeline

| Step | Date | Deliverable |
| :--- | :--- | :--- |
| Outline + abstract | 2026-12-16 | outline + `abstract.txt` |
| Preprint draft v1.1 | 2026-12-17 | C20–C22 integrated; CI compiles `flagship_empirical_v1.tex` |
| Preprint draft v1.2 | 2026-12-17 | C23 / T06 cross-family bridge matrix integrated (8 models, 5 families); CI compiles `flagship_empirical_v1.tex` and 5 PNG figures |
| Bench v2 harness + B1/B2/B3 | Jan 2027 | schema-valid results, external submissions open |
| Full draft / review | Jan–Feb 2027 | fix overclaims, check every number against CLAIMS |
| arXiv #1 | Feb 2027 | preprint + artifact appendix |
| Conference submission | 2027 cycle | NeurIPS/ICML-style ML venue |

## Kill criteria

Do not submit if: a headline number cannot be regenerated from the pinned artifact; the external reproduction count is still zero and the abstract does not say so; the adapter tie is presented as a win; or the SSPJ/NTP section uses “secure” without the adversary caveat. A shorter negative-results paper is preferable to a longer overclaim.

---

*Outline CC BY 4.0. Code and artifacts MIT. External independent reproductions: 0 as of 2026-12-20.*
