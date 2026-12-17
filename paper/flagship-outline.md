# Flagship paper — outline and arXiv abstract

> **Working title:** *Cross-family continuous latent relay: gains, negative results, adaptive red-teaming, shadow scrubbing, and a confidential frame*
> **Status:** preprint draft `v1.1` (`paper/flagship_empirical_v1.tex`), 2026-12-17. Not submitted. Target: arXiv #1 in Phase 1 (Jan–Feb 2027), then an ML venue.
> **Claims covered:** C01–C22 (frozen Baseline C01–C15 + Phase 1–2 internal results C16–C22); Bench v2 design.
> **Rule:** every number in the paper must map to a row in [CLAIMS.md](../CLAIMS.md) and a frozen split hash.

## Abstract (draft, ~220 words)

> Can a small language model pass a concept or an uncollapsed hypothesis mixture to a different model family through a continuous latent channel, without decoding to text? We study this question on three small open models — Qwen2.5-0.5B, GPT-2 and SmolLM2-135M — and on small, fully specified tasks. A 30-layer relay lifts one-token concept accuracy from 8.33% to 33.33% Top-1 (78.33% Top-5) on 12 held-out tasks, against a 58.33% Top-1 text baseline at rank 384. A 3-model bridge retrieves 97.50%/97.75%/97.50% of 4,015 words at one/two/three hops under strict SVD Orthogonal Procrustes, narrowing the nonlinear SiLU margin to +0.65..+1.25 points. A 30-layer latent adapter reaches 75.0% Top-1, but this **ties** a direct 0-hop readout and loses on Top-5 (91.67% vs 100%) and mean target probability (44.51% vs 52.35%); we report it as a negative result. An adaptive white-box attacker breaks fixed-rank SSPJ (100% covert-bit survival), motivating randomized-rank boundary-dither SSPJ-v2 (~50% survival at 99.05–100% lexical retention). On 16 held-out superposition mixtures, one continuous slot reaches KL 1.13 bits versus 0.61 bits for an explicit 2-word text prompt; giving the channel two continuous slots (KL 1.08 bits, Dual-Top-5 32.5%) narrows but does not close the gap. On the Layer-26 split-inference shadow, linear scrubbing reduces a stronger adaptive attacker from 13.75% to 10.0% Top-5 only by lowering utility Top-1 from 68.75% to 67.5%, while a weaker attacker stays at 18.75% against 0.477% chance; it is not a privacy guarantee. A 76-byte NTP v0.3 frame adds RFC 8439 ChaCha20-Poly1305 AEAD payload encryption and RFC 5869 HKDF-SHA-256 subkeys under a pre-shared key only (no forward secrecy), with two author-written implementations passing conformance. All results are author-measured and currently have **zero external reproductions**. We release pinned sources, frozen splits, artifact hashes and a one-command CPU reproduction. The contribution is a measured baseline and an honest failure map, not a claim of general latent reasoning.

Plain-text copy: [`abstract.txt`](abstract.txt). LaTeX source: [`flagship_empirical_v1.tex`](flagship_empirical_v1.tex) (compiled by CI workflow `paper.yml`).

## Contributions

1. **A cross-family 30-layer relay** with a held-out one-token protocol, a raw-transfer control and a text baseline (C01, C16).
2. **A 3-model bridge** evaluated at 1/2/3 hops against strict SVD Orthogonal Procrustes, correcting the Ridge hubness artifact (C04, C17).
3. **Negative results on latent reasoning and defenses:** the 30-layer adapter ties a direct readout (C03); fixed-rank SSPJ is broken by a white-box attacker and needs randomized-rank SSPJ-v2 (C18); linear scrubbing of the L26 shadow trades small leak reductions for disproportionate utility loss (C21); tuned lens readability drops sharply in middle layers (C20).
4. **Superposition relay evidence:** one continuous slot beats greedy 1-word text on KL but loses to explicit 2-word text, and a two-slot continuous variant still loses (C19, C20).
5. **A wire protocol line with test vectors:** 52 B v0.1, 76 B v0.2 `HMAC-SHA-256-128`, and 76 B v0.3 `ChaCha20-Poly1305` AEAD + `HKDF-SHA-256`, with dual author-written Rust/Python conformance and negative vectors (C22, `NTP*.md`).
6. **A small open benchmark design (`NeuraleseBench v2`)** with frozen split hashes, a result schema, five task families and separate metrics; the single composite score is retired.
7. **A reproducibility report** including the cross-platform drift CI caught and the policy adopted (Note #2).

## Paper structure

| Section | Content | Evidence |
| :--- | :--- | :--- |
| 1. Introduction | The question, why text is the default, what would count as evidence | — |
| 2. Related work | Latent CoT (COCONUT), embedding alignment / Procrustes, cross-model communication, steganography defenses | citations |
| 3. Setup | Models, tokenizers, 30-layer extraction, task construction, seeds, hardware | pinned revisions |
| 4. Relay | C01/C16 protocol, baselines, results, failure cases | `relay-12-heldout-v1` |
| 5. Bridge | C04/C17 1–3-hop, full-bank vs held-out, cosine | `multihop-400-heldout-v1` |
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
5. **Table 1** — claims C03, C16–C22 summary with caveats.

## Limitations to state in the abstract and §11

- Three small models (124M–0.5B); no frontier model.
- 12–16 tasks per claim; one token per task in the relay and adapter; 16 mixtures/subjects in T05/T05b/T04b.
- Zero external reproductions; the external ledger is empty.
- The 100% bridge result is 400-word retrieval, not free-form reasoning.
- The adapter ties the direct readout; it is not a general CoT improvement.
- SSPJ/STMS results and T04b are probes against specified attackers (adaptive linear/ridge), not a security or differential-privacy proof.
- Tuned lens is the closed-form least-squares variant (112 evaluation positions), not KL-trained translators; the translator file is not committed.
- NTP v0.3 is pre-shared-key only (no DH/forward secrecy), header metadata is cleartext, senders must never reuse `seq_nonce`, default keys are public test keys, and both implementations are author-written with no external third-party implementation or audit.
- Cross-platform gradient diagnostics and the adapter mean probability drift; policy is documented.
- The physics-inspired studios (VI–X) are formal models and are **out of scope** for the empirical paper except as clearly labelled context.

## Venue and timeline

| Step | Date | Deliverable |
| :--- | :--- | :--- |
| Outline + abstract | 2026-12-16 | outline + `abstract.txt` |
| Preprint draft v1.1 | 2026-12-17 | C20–C22 integrated; CI compiles `flagship_empirical_v1.tex` |
| Bench v2 harness + B1/B2/B3 | Jan 2027 | schema-valid results, external submissions open |
| Full draft / review | Jan–Feb 2027 | fix overclaims, check every number against CLAIMS |
| arXiv #1 | Feb 2027 | preprint + artifact appendix |
| Conference submission | 2027 cycle | NeurIPS/ICML-style ML venue |

## Kill criteria

Do not submit if: a headline number cannot be regenerated from the pinned artifact; the external reproduction count is still zero and the abstract does not say so; the adapter tie is presented as a win; or the SSPJ/NTP section uses “secure” without the adversary caveat. A shorter negative-results paper is preferable to a longer overclaim.

---

*Outline CC BY 4.0. Code and artifacts MIT. External independent reproductions: 0 as of 2026-12-17.*
