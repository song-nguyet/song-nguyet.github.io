# DRAFT-INFO-THEORY — Rate–Distortion–Privacy / Geometry Prediction Test for Latent Channels

**Status:** design draft only · 2026-12-26 · not frozen · no claim assigned

## A. Identity and scope
- **Study ID:** `DRAFT-INFO-THEORY` (no `Cxx` until freeze).
- **Repositories:** `quantum-fisher-neuralese`, `koopman-neuralese`, `yang-mills-rg-neuralese`, `ads-cft-neuralese`, `category-topos-neuralese`, with empirical data/runner from `jko-neuralese`.
- **Scope:** define a precise, measurable channel/task/privacy object for latent relay and test whether one quantitative prediction from it generalizes to newly generated held-out data/model pairs.
- **Formal vs empirical:** derivations are formal results about the defined model; empirical support requires a frozen prediction tested on new data. Physics/category analogies are motivation only, never evidence.
- **Non-claims:** no physical-entanglement claim, no universal information-theoretic law from one pilot, no security proof.

## B. Question and hypotheses
**Question:** can a compact rate–distortion–privacy (or geometric) model fitted on a development pilot predict held-out relay utility or leakage curves better than simple baseline interpolations?
- **Candidate prediction forms (choose one primary before freezing):**
  - a 1–2 parameter distortion/leakage curve predicting task utility vs payload/subspace rank `r` across held-out model pairs/tasks;
  - or a predictive relation between a measurable geometry quantity (e.g., cycle holonomy/Fisher metric/rank) and held-out task failure/utility ordering.
- **H1 (primary):** with parameters fitted only on development pairs/families, the prediction on held-out pairs/families achieves MAE below a pilot-calibrated threshold and beats a constant/linear-interpolation baseline on the same held-out set (candidate: MAE ≤ 0.15 nats and rank ρ ≥ 0.60; calibrate in pilot).
- **H2 (secondary):** the prediction correctly orders at least one preregistered held-out manipulation (e.g., payload/rank or defense-strength sweep) relative to null baselines.
- **Null:** if the model does not beat baselines, publish the formal definition + negative empirical result; do not relabel a different theory post hoc.
- **Stop rule:** no adding free parameters after seeing confirmatory data; no switching the primary prediction form after freeze.

## C. Data and split
- Newly generated confirmatory tasks/pairs (no reuse of C01–C47 evaluated items/caches); freeze generator, model revisions, split hash, and measurement functions.
- Development pilot uses disjoint model pairs/families/tasks; contamination/duplicate scan.
- For sweeps, freeze rank/payload levels and evaluation grid before running; no adaptive grid extension on test.

## D. Models and systems
- Small open models feasible on CPU/Android; exact revisions/tokenizers/layers/dtype/hashes pinned.
- Measurement implementation frozen: mutual-information/utility/leakage estimators (state estimator and its bias), Fisher/cosine/holonomy/rank computation, uncertainty procedure.
- Seeds ≥5 where stochastic; record runtime/hardware.

## E. Controls and matched resources
Simple baselines: constant mean, linear interpolation in the manipulated variable, nearest-neighbor on model metadata; raw transfer/no-sender/shuffle; alternative geometry metric if proposed; matched payload bytes, receiver calls, precision, and tuning data. Report estimator bias/null calibration.

## F. Outcomes
- **Primary:** held-out prediction MAE and rank correlation vs baselines with CI; preregistered manipulation ordering check.
- **Secondary:** task utility (`Δ_sym`, Top-1/Top-5, logP), leakage proxy/attack metric with stated estimator, bytes/latency/compute, calibration.
- Distinguish estimator-dependent leakage from "privacy"; no causal/physical claims.

## G. Sample size and analysis
- Pilot to calibrate variance, threshold, sample size, interval method, and estimator bias; freeze before confirmatory data generation.
- Unit: item/pair/family/seed as appropriate; family-level aggregation; pre-registered CI/multiplicity method; seed scope stated.
- Report every failed prediction and sensitivity to estimator choice.

## H. Reproducibility and artifacts
Freeze formal definition document, pilot-fit parameters, runner/analysis code hashes, data/model/split manifests, raw results, aggregate JSON, figures, deviations, clean-room commands. Request independent derivation/reproduction review.

## I. Freeze gate
Freeze only after formal definitions and prediction form are written, pilot threshold/power and baseline comparisons fixed, estimator/analysis code hashed, split/model manifests frozen, and owner approves. Otherwise keep as formal-model only.
