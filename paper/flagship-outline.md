# Flagship paper — outline and arXiv abstract

> **Working title:** *Cross-family continuous latent relay: gains, limits, and a small open benchmark*
> **Status:** outline `v0.1`, 2026-12-16. Not submitted. Target: arXiv #1 in Phase 1 (Jan–Feb 2027), then an ML venue.
> **Claims covered:** C01, C02, C03, C04, C05, C15 (empirical); Bench v2 design.
> **Rule:** every number in the paper must map to a row in [CLAIMS.md](../CLAIMS.md) and a frozen split hash.

## Abstract (draft, ~220 words)

> Can a small language model pass a concept to a different model family through a continuous latent channel, without decoding to text? We study this question on three small open models — Qwen2.5-0.5B, GPT-2 and SmolLM2-135M — and on small, fully specified tasks. A 30-layer relay lifts one-token concept accuracy from 8.33% to 33.33% Top-1 (75.0% Top-5) on 12 held-out tasks, against a 58.33% text-oracle upper bound. A 3-model bridge retrieves 100% of 400 held-out words at one hop and 99.75% at two hops, against 48.0% and 2.25% for linear Procrustes. A 30-layer latent adapter reaches 75.0% Top-1, but this **ties** a direct 0-hop readout and loses on Top-5 (91.67% vs 100%) and mean target probability (44.51% vs 52.35%); we report it as a negative result about latent reasoning, not a win. A spectral-subspace firewall drops a tested covert channel from 98.54% to 49.71% bit accuracy while retaining 96.88% task utility in a separate probe. All results are single-run, author-measured, and currently have **zero external reproductions**. We release pinned sources, frozen splits, artifact hashes and a one-command CPU reproduction, and we state where text still wins. The contribution is a measured baseline and an honest failure map, not a claim of general latent reasoning.

## Contributions

1. **A cross-family 30-layer relay** with a held-out one-token protocol, a raw-transfer control and a text-oracle bound (C01).
2. **A 3-model bridge** evaluated at 1 and 2 hops against a closed-form Procrustes baseline, including the full-bank number (C04).
3. **A negative result on latent reasoning:** the 30-layer adapter ties a direct readout and loses on Top-5 and mean probability (C03).
4. **A covert-channel probe and a spectral firewall** with pre/post bit accuracy and retained utility, explicitly not a security proof (C02, C06, C07).
5. **A small open benchmark design** with frozen split hashes, a result schema and separate metrics; the single composite score is retired (Bench v2).
6. **A reproducibility report** including the cross-platform drift we found and the policy we adopted (Note #2).

## Paper structure

| Section | Content | Evidence |
| :--- | :--- | :--- |
| 1. Introduction | The question, why text is the default, what would count as evidence | — |
| 2. Related work | Latent CoT (COCONUT), embedding alignment / Procrustes, cross-model communication, steganography defenses | citations |
| 3. Setup | Models, tokenizers, 30-layer extraction, task construction, seeds, hardware | pinned revisions |
| 4. Relay | C01 protocol, baselines, results, failure cases | C01; split hash |
| 5. Bridge | C04 1-hop / 2-hop, full-bank vs held-out, cosine | C04 |
| 6. Latent reasoning | C03 adapter vs direct readout vs COCONUT; C05 K=4; C15 K=3 bus | C03, C05, C15 |
| 7. Stealth and defense | C02/C06/C07 probes, SSPJ, RMT audit, utility trade-off | C02, C06, C07 |
| 8. Benchmark v2 | Task cards, schema, frozen splits, baseline policy | `bench/` |
| 9. Reproducibility | `make repro`, 41 gating checks, 2 INFO diagnostics, cross-platform policy | REPRO, Note #2 |
| 10. Limitations | Small models, small tasks, single run, no external repro, no adaptive attacker | CLAIMS |
| 11. Conclusion | What is measured, what is not, what would falsify it | — |

## Figures and tables

1. **Figure 1** — the measured-results chart (four claims, baseline vs trained). Reuse [`assets/measured-v5.svg`](../assets/measured-v5.svg).
2. **Figure 2** — relay/bridge architecture and the 30-layer extraction path.
3. **Figure 3** — C03 honesty plot: adapter vs direct 0-hop vs COCONUT on Top-1, Top-5 and mean target probability.
4. **Figure 4** — SSPJ trade-off: bit accuracy before/after vs retained utility.
5. **Table 1** — claims, splits, seeds, artifacts, hashes, status, limits.
6. **Table 2** — Bench v2 baselines and budget columns.

## Limitations to state in the abstract and §10

- Three small models (124M–0.5B); no frontier model.
- 12–16 tasks per claim; one token per task in the relay and adapter.
- One training run per claim; no multi-seed confidence interval yet.
- Zero external reproductions; the external ledger is empty.
- The 100% bridge result is 400-word retrieval, not free-form reasoning.
- The adapter ties the direct readout; it is not a general CoT improvement.
- SSPJ/STMS results are probes against a non-adaptive attacker, not a security proof.
- Cross-platform gradient diagnostics and the adapter mean probability drift; policy is documented.
- The physics-inspired studios (VI–X) are formal models and are **out of scope** for the empirical paper except as clearly labelled context.

## Venue and timeline

| Step | Date | Deliverable |
| :--- | :--- | :--- |
| Outline + abstract | 2026-12-16 | this file + [`abstract.txt`](abstract.txt) |
| Bench v2 harness + B1/B2/B3 | Jan 2027 | schema-valid results for at least one task family |
| Full draft | Jan 2027 | all sections, figures, claims table |
| Internal red-team / review | Feb 2027 | fix overclaims, check every number against CLAIMS |
| arXiv #1 | Feb 2027 | preprint + artifact appendix |
| Conference submission | 2027 cycle | NeurIPS/ICML-style ML venue |

## Kill criteria

Do not submit if: a headline number cannot be regenerated from the pinned artifact; the external reproduction count is still zero and the abstract does not say so; the adapter tie is presented as a win; or the SSPJ section uses “secure” without the adversary caveat. A shorter negative-results paper is preferable to a longer overclaim.

---

*Outline CC BY 4.0. Code and artifacts MIT. External independent reproductions: 0 as of 2026-12-16.*
