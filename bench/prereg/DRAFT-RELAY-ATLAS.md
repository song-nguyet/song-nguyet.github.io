# DRAFT-RELAY-ATLAS — Scaling Atlas and Held-Out Pair Prediction for Cross-Family Latent Relay

**Status:** development pilot complete; not frozen; confirmatory blocked · 2026-12-29

## A. Identity and scope
- **Study ID:** `DRAFT-RELAY-ATLAS` (next free `Cxx` only at freeze).
- **Repository:** `jko-neuralese`, indexed by `song-nguyet.github.io`; consumes fits from `sheaf-neuralese` / `holoneuralese` where applicable.
- **Scope:** map how relay utility scales with sender/receiver size, hidden dimension, layer depth, model family, direction, and map class; test held-out pair prediction.
- **Non-claims:** not a universal scaling law, not privacy/security evidence, not a new method; no claim outside tested models/tasks/budgets.
- **Owner/reviewer:** maintainer; external reviewer sought before freeze.

## B. Question and hypotheses
**Question:** across open model families and scales, what measurable factors predict cross-family latent relay utility, and does a model fitted on development pairs predict unseen pair performance?
- **H1 (primary):** a pre-specified predictive model fitted only on development pairs predicts held-out pair mean paired symmetric swap contrast (`Δ_sym`) on the sequestered split with MAE below a pilot-calibrated threshold and predicts pair ordering better than a constant-mean baseline (candidate: MAE ≤ 0.20 nats and Spearman ρ ≥ 0.60; calibrate in pilot).
- **H2 (secondary):** the best-performing layer offset/band on held-out pairs matches the ordering predicted from sender/receiver depth and hidden-dimension candidates; test with pre-registered direction and threshold.
- **Null:** if held-out prediction does not beat the constant baseline, publish the atlas as descriptive only and drop "law"/"predictive" language.
- **Stop rule:** stop expanding the model matrix once the frozen minimum strata are measured; do not add pairs to rescue a failed prediction.

## C. Data and split
- New task families/items generated after a development pilot; **no reuse** of any C01–C47 evaluated item, prefix, cache, or held-out-fitted map as confirmatory material.
- Split by task family, relation/template, lexical realization, and model pair; canonical split JSON SHA-256 and generator commit frozen before confirmatory release.
- Exact/near-duplicate and contamination scans against repo data and model-visible examples; publish scanner and match review.
- Hidden-set custodian and reveal procedure recorded before evaluation.

## D. Models and systems
- Candidate matrix (final list frozen after resource audit): GPT-2, Qwen2.5-0.5B, SmolLM2-135M, plus at least two additional families/scales from {SmolLM2-360M/1.7B, Qwen2.5-1.5B/3B, Pythia-70M/160M/410M} that run on the available device/CI.
- Every model revision, tokenizer, dtype/precision, layer index, runtime, and hash recorded; unavailable models reported, never silently substituted.
- Pilot must establish runnable CPU/Android feasibility (wall time, RAM, cache hashes); if the matrix cannot reach ≥4 families, scale down claims to the measured subset.
- Seeds: at least 5 optimization/training seeds where training occurs; seeds quantify optimization sensitivity, not task-family generalization.

## E. Controls and matched resources
Raw transfer, lexical map, orthogonal Procrustes map, ridge map, matched text/CoT at the same receiver-call budget, no sender, random map, slot/token shuffle; where multi-slot is included, repeated-K1 at equal bytes. Match payload bytes, receiver positions, calls, precision, and training-data access; report measured latency/compute/memory/energy.

## F. Outcomes
- **Primary:** paired symmetric swap contrast `Δ_sym` at the fixed endpoint; prediction MAE and rank correlation against held-out pairs.
- **Secondary:** exact match, Top-1/Top-5, target log probability, calibration, bytes, latency, compute, memory, energy, layer-peak offset.
- Use a calibrated lower confidence bound for any "better than baseline" claim; report estimates and intervals, not just p-values.

## G. Sample size and analysis
- Pilot on disjoint pairs/families to calibrate variance, prediction tolerance, interval method, and sample size; freeze threshold and design alternative before confirmatory split access.
- Analysis unit: unique answer-swap pair within model-pair stratum and seed block; aggregate to family means; pre-register hierarchical/t interval procedure and multiplicity correction.
- Label all unregistered layer sweeps/subgroups exploratory. Record retries, failures, exclusions, and deviations.

## H. Reproducibility and artifacts
Freeze one-command generator+runner, source commit, model/data manifests and hashes, environment lock, split hash, result schema, analysis code, atlas JSON, figure, deviations, and clean-room instructions. Request independent rerun after seal.

## I. Freeze gate
Freeze only after: resource/model audit complete; pilot calibrates threshold/power; confirmatory split/contamination audit sealed; map-fitting code and analysis code hashed; custodian/reveal rule recorded; owner approves.

## J. Development pilot status (not frozen; exploratory only)

- **Pilot report:** `bench/relay_atlas_pilot_report.json` — file SHA-256 `867d9620790861f10536216a292af210ea6f8ffa48951eebc1404de608ea9dfe`; valid `neuralese-big-bet-result-v1`; source commit `755476b`; 240 rows, all `development_exploratory`; no confirmatory claim.
- **Scope/deviations:** `two_family_pilot` (2 eligible: SmolLM2-135M, Qwen2.5-0.5B; Pythia-70M reserved; GPT-2 unavailable) and `reduced_grid_dev_fallback` (`source_layers=[6]`, `dest_layers=[6,12,18,22]`, 5 seeds, 6 map classes). Full 4×4 layer grid was not completed.
- **Negative result kept:** held-out prediction (n=12 observations, 2 held-out pair keys) MAE `0.015304` vs constant baseline `0.008520` (worse by `0.006784` nats), Spearman ρ `-0.566434`; no predictive/scaling law claim is supported.
- **Freeze gate:** `bench/relay_atlas_freeze_gate.json` — SHA-256 `7bbdca731abcae2630cd92661110a1a8b1b379d2f322d593ec42b7a6dbe39e5f`; `freeze_ready: false`, `metadata_only: true`.
- **Blockers:** `fewer_than_three_eligible_families`, `owner_approval_missing`, `prereg_sha256_missing`, `hidden_split_not_frozen`, `custodian_missing`, `reveal_rule_missing`, `external_reviewer_contact_missing`.
- **Non-claim:** hypotheses above are unchanged; this pilot does not freeze the design, open a hidden split, or authorize confirmatory evaluation.
