# Next Big Science 2027 — Combined Falsifiable New Science + Credibility Design

**Status:** design draft for owner approval · 2026-12-27
**Baseline:** Neuralese Baseline 2026 (`v5.0.0`), claims ledger `C01–C49` (C50/C51 pre-eval work in progress)
**Scope:** hub + relevant ecosystem repos (`jko-neuralese`, `neuralese-sdk`, `universal-cognitive-bus`, `sheaf-neuralese`, `neuralese-stego-sspj`)
**Nature:** research program design, **not** a confirmatory preregistration and **not** a claim.

## 1. Intent and why

The portfolio has breadth, a claims ledger, internal artifacts, and CI gates, but two bottlenecks remain:

1. **Science:** most relay evidence is narrow — small models, small task families, and one-off Cxx studies. We need one genuinely new, falsifiable result about **when and where cross-family latent relay generalizes**, not another incremental layer.
2. **Credibility:** external independent reproductions remain **0**, external expert review **0**, security audit **0**. A new internal result alone does not fix that.

The owner answered **“all”** to the choice between new falsifiable science and external credibility. This design therefore covers **both**, but sequences them so we do not run too many studies at once and never confuse internal evidence with external reproduction.

## 2. Goals, non-goals, anti-goals

**Goals**
- Produce one high-value new scientific test: **`DRAFT-RELAY-ATLAS`** — a scaling atlas and held-out pair-prediction test for cross-family latent relay.
- Make one flagship existing result materially easier for an outsider to reproduce, and prepare a clean call for independent reproduction/NTP interop.
- Preserve honest evidence labels: all author-run work stays `internal_self_reported`; external counts change only when an outsider actually reproduces.

**Non-goals / anti-goals**
- No new Decalogy layer, no v6 rename, no “scaling law” / “universal translator” / “secure” wording before the corresponding frozen test passes.
- No changes to Baseline 2026 `v5.0.0` measurements, existing reports/figures, or prior audit snapshots.
- No replacing or overwriting the active C50/C51 (Pythia/C48b) and C15 synthetic/residual workstreams.
- No claiming “external reproduction” from our own rerun, CI, or our own agent; external stays 0 until an outside party submits a report.
- No opening a hidden confirmatory split before preregistration freeze and owner approval.
- No running multiple confirmatory studies concurrently (existing program rule: at most two; C50/C51 and C15 already occupy the current bandwidth).

## 3. Current constraints from local recon (2026-12-27)

- Local model weights available under `$TMPDIR`: **SmolLM2-135M**, **Qwen2.5-0.5B**, **Pythia-70M**. GPT-2 has only cached embeddings, not full weights; Qwen2.5-0.5B-Instruct weights are not currently present.
- `DRAFT-RELAY-ATLAS` requires ≥4 model families for a full new-family claim; with 3 families we must scale the claim to the measured subset or download a 4th family with owner-approved disk/network budget.
- `DRAFT-RELAY-ATLAS` already has a pure-NumPy scaffold `bench/run_relay_atlas.py` (+ tests) but **no empirical pilot yet**.
- Active uncommitted/parallel work exists for C15 synthetic pilot and C50/C51 pre-eval; this design must not touch those files or stage them.
- Disk free ≈ 28 GB; device RAM ≈ 7.3 GB; CPU/Android only; no GPU cluster.
- Pythia parity is being handled by the C50/C51 workstream; do not rely on Pythia for a new claim until that parity/record is settled.

## 4. Approaches considered

1. **Parallel all bets (Rejected).** Start Relay Atlas, Universal Translator, and NTP interop at once. Fails the bandwidth rule, collides with active C50/C51/C15, and would repeat the earlier breadth-over-depth pattern.
2. **Combined sequential program (Selected).** Main new-science bet = `DRAFT-RELAY-ATLAS` dev pilot → freeze gate → confirmatory only if feasible. Credibility track runs in parallel as low-compute artifacts (one flagship clean-room reproduction pack + external call). If Atlas fails its freeze/pilot gates, fall back to a credibility-first or Universal Translator study. This gives “all” without starting everything simultaneously.
3. **Credibility-only first, then new science (Fallback).** Spend the next block on external reproduction packaging and NTP interop before any new empirical study. Lower scientific upside, slower; use if owner prioritizes external credibility above a new result.

## 5. Design — two tracks, explicit gates

### Track A (primary new science): `DRAFT-RELAY-ATLAS`

**Question:** across open model families and scales, which measured factors predict cross-family latent relay utility, and can a model fitted only on development pairs predict held-out pair performance (`Δ_sym`) better than a constant baseline?

**A1 — Model/resource audit (read-only first)**
- Verify hashes/revisions of cached models; record availability of a 4th family (candidate GPT-2 124M or a small SmolLM2/Qwen scale) and required disk/time budget.
- Default if no download is approved: run with the 3 cached families and label claims accordingly (draft says scale down to measured subset).
- Record Pythia status only as available; do not duplicate C50/C51 parity work.

**A2 — Development-only pilot**
- Build fresh development-only task families/items (no reuse of C01–C49 evaluated items, prefixes, caches, or fitted maps; contamination/duplicate scan included).
- Run the atlas scaffold across cached families/layers/map classes with matched budgets, raw/text/no-sender/shuffle/random-map controls, ≥5 seeds where stochastic/trained.
- Fit the predictive model only on development pairs; evaluate MAE and Spearman rank correlation on held-out development pairs vs constant-mean baseline; calibrate thresholds and sample size from this disjoint pilot.
- Outputs are `pilot`/`development_exploratory` only; no `CLAIMS.md` headline row and no confirmatory claim.

**A3 — Freeze gate**
- Freeze preregistration, hidden split hash/custodian/reveal rule, model matrix, generator/runner/analysis hashes, thresholds calibrated from pilot, and owner approval **before** any confirmatory evaluation.
- If pilot shows no feasible resource envelope or no stable prediction signal, publish the descriptive atlas/negative result and do **not** run confirmatory.
- If a 4th family is absent and the claim stays on 3 families, explicitly limit the claim to those families; do not say “scaling law.”

### Track B (credibility, parallel low-compute): external verification pack

**B1 — One-command clean-room reproduction pack for one flagship claim**
- Default candidate: **C44 (`CAUSAL-RELAY-21`)** cross-family depth restoration (`4/4` PASS, all-time weak-to-strong blind record), subject to confirming its commands, artifacts, and runtime during a short audit. Fallback candidate: C39 (`CAUSAL-RELAY-16`).
- Deliver: pinned model/data hashes, clean-checkout install/run command, expected metrics and variance/tolerance, known limits, artifact manifest, and a reproduction-report template.
- Scope is packaging and an audit of reproducibility, **not** a rerun claim upgrade. External reproductions remain 0 until an outside person submits.

**B2 — NTP interop readiness / independent implementer call**
- Assemble frozen NTP v0.1–v0.4 conformance vectors + deterministic differential fuzz harness and a public call for an implementer who did not author/modify the reference SDK code.
- Disclose any agent-written implementation; no “NTP v1.0” or security claim. If no external implementer is recruited, report the readiness package only.

**B3 — Publication boundary**
- We may prepare issue text/README links, but do not post external public calls or publish new claims without explicit owner approval.

## 6. Sequencing and gates

1. **Phase 0 (audit, no heavy runs):** A1 resource audit + B1/B2 gap audit; finalize design decisions.
2. **Phase 1 (dev pilot + kits):** A2 Relay Atlas development pilot + B1 reproduction pack + B2 conformance/fuzz readiness.
   - **Gate 1:** Resource feasibility recorded; pilot runs end-to-end with schema-valid result envelope; no hidden split touched; external counts unchanged. Decide freeze / scale-down / stop.
3. **Phase 2 (confirmatory only after freeze):** Freeze preregistration + sequestered split; run confirmatory Atlas study; publish report/figure with limits and request external rerun. B1/B2 public call goes out only with owner approval.
   - **Gate 2:** Either a preregistered held-out prediction beats the constant baseline with calibrated uncertainty, or an honest descriptive/negative result is published; do not relabel post hoc.

## 7. Decisions requested from owner

1. Approve this combined sequential design (Track A + Track B) and the fallback rule.
2. Model budget: allow downloading one 4th model family (recommended GPT-2 124M, small/CPU-feasible; record disk/network budget) or run the Atlas with the 3 cached families only?
3. Public call: approve posting an external reproduction call / NTP interop call after the packs pass local checks, or prepare drafts only for owner review?
4. Custodian/reveal: owner-only hidden split for pilot, with external reviewer/custodian sought before confirmatory; confirm acceptable.

## 8. Verification and definition of done

- New scripts/tests pass offline (stdlib/NumPy as applicable); no modification to `v5.0.0`, old reports/figures/audit snapshots, or other workstream files.
- Pilot artifacts include raw per-seed results, aggregate JSON validating against `bench/big_bets/validate_result.py` (or the applicable schema), manifest/split hash, deviations, and limits.
- External ledger remains **0** until a real outsider report exists; expert review **0**, security audit **0**, Phase 0 not complete.
- Stage explicit paths only; fetch/rebase before push; read actual CI logs before claiming success.
