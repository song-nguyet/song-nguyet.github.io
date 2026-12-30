# DRAFT-UNIVERSAL-TRANSLATOR — Training-Free and Neutral-Corpus Latent Maps vs Task-Fitted Pair Maps

**Status:** development pilot complete; not frozen; confirmatory blocked · 2026-12-30

## A. Identity and scope
- **Study ID:** `DRAFT-UNIVERSAL-TRANSLATOR` (no `Cxx` until freeze).
- **Repositories:** `jko-neuralese`, `neuralese-sdk`, `holoneuralese`, `sheaf-neuralese`.
- **Scope:** test whether maps that do not use task labels or task-pair fitting close the gap to per-pair task-fitted maps on unseen model pairs/tasks.
- **Regimes (must be reported separately):**
  - **R1 weight-only / vocabulary-frozen embedding map:** built from model input/output embeddings on shared vocabulary only, no paired sentences, no task data.
  - **R2 neutral-corpus map:** Procrustes/CCA/JKO map fit on neutral sentence pairs with no task labels or task-pair tuning.
  - Reference: **R3 task-fitted map** (`W_orth`/`W_ridge`) per prior studies; **not** allowed in deployment claim.
- **Non-claims:** no "any-to-any" claim; no privacy/security claim; no claim for untested architectures or modalities.

## B. Question and hypotheses
**Question:** at matched payload bytes and receiver compute, how much of the task-fitted relay advantage survives when the map is built without task-pair fitting?
- **H1 (primary):** on an unseen model pair and new task split, the R2 neutral-corpus map retains a prespecified share of the R3 task-fitted `Δ_sym` gain over raw transfer: `R = (M_R2 − M_raw) / (M_R3 − M_raw)` has point estimate and lower CI above a pilot-calibrated threshold (candidate: point ≥ 0.70, lower 95% CI > 0.50; calibrate in pilot).
- **H2 (secondary):** R1 vocabulary-frozen map has positive `Δ_sym` over raw transfer on at least one direction/family and is reported separately from R2.
- **H3 (exploratory unless frozen):** direction×map interaction (compression vs expansion favors ridge vs orthogonal as suggested by C36/C38/C39) is tested on new pairs; if not preregistered as confirmatory, label exploratory.
- **Null:** if R2 retention is below threshold or indistinguishable from raw transfer, report negative and drop "universal translator" framing for that regime.
- **Stop rule:** no post-hoc switching from R2 to R3, no selecting map family per test pair.

## C. Data and split
- New model pair(s) not used in C38–C47 map fitting; tasks from a newly generated sequestered split (no reuse of C01–C47 evaluated items/caches).
- Neutral corpus for R2 frozen with SHA-256 and disjointness/lexical-overlap scan against confirmatory tasks; no task labels or answer cues allowed in map fitting.
- Freeze split generator, canonical hashes, contamination report, and reveal procedure.

## D. Models and systems
- Candidate sender/receiver pair(s): at least one direction not previously task-fitted, including one reverse transfer if feasible (e.g., `SmolLM2-135M ↔ Qwen2.5-0.5B` new layers/pairs, plus a third family if resource audit allows).
- Pin revisions, tokenizers, layers, dtype, runtime, hardware, caches; record memory/latency.
- Map fitting hyperparameters and rank/regularization grid frozen before test access; seeds ≥5 for stochastic fits.

## E. Controls and matched resources
Raw transfer; task-fitted `W_orth`/`W_ridge`; random orthogonal map; wrong-direction map; vocabulary-only R1; neutral-corpus R2; matched text/CoT; no sender; token/slot shuffle where relevant. Match bytes, receiver calls/positions, precision, and training-data access; report latency/compute/memory.

## F. Outcomes
- **Primary:** retention ratio `R` of paired symmetric swap contrast `Δ_sym` at fixed endpoint, with CI; map fit cost and inference latency.
- **Secondary:** Top-1/Top-5, target logP, binary accuracy, calibration, family-level effects, bytes, map size, latency, memory/energy.
- Map artifacts must carry model IDs/revisions, layer indices, basis hash, dtype, and fit provenance.

## G. Sample size and analysis
- Disjoint development pilot to estimate variance, retention threshold, sample size, and interval calibration; freeze before confirmatory split.
- Unit: unique pair × model-pair stratum × seed block; family-level aggregation; pre-registered interval/multiplicity method.
- Report failures and negative maps; no per-family cherry-picking.

## H. Reproducibility and artifacts
Freeze runner, `translator` code/tests, map manifest schema, split/model hashes, raw results, aggregate JSON, figures, deviations, clean-room command. Request independent rerun.

## I. Freeze gate
Freeze only after neutral corpus + overlap audit, pair/model/hardware audit, pilot threshold/power, map and analysis code hashes, custodian/reveal rule, and owner approval are recorded.
