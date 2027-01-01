# DRAFT-LATENT-SAFETY — Frozen Attack/Defense Arena for Latent Channels

**Status:** development scaffold ready; not frozen; confirmatory/security claims blocked · 2027-01-01

## A. Identity and scope
- **Study ID:** `DRAFT-LATENT-SAFETY` (no `Cxx` until freeze).
- **Repositories:** `neuralese-stego-sspj`, `axiom-latentshark`, `neuralese-sdk`.
- **Scope:** sandboxed, reproducible measurement of attack/defense trade-offs for latent channels; publish defenses and measurement harness, not turnkey harmful payloads.
- **Threat-model classes:**
  1. covert exfiltration through latent/relay channels;
  2. latent prompt injection / jailbreak via poisoned hidden states;
  3. relay backdoor/trigger embedded in trained weights;
  4. model/layer/provenance spoofing (including replay/tamper against NTP).
- **Non-claims:** no production-security, cryptographic-audit, or "unbreakable firewall" claim; no proof beyond tested attacker capabilities; no universal stealth claim.

## B. Question and hypotheses
**Question:** for each threat class, what is the measurable Pareto frontier between attack success, defense detection/false alarms, and task utility under frozen attacker capabilities?
- **Capability levels frozen before test:** black-box query-only, grey-box with logits/metadata, white-box adaptive gradients/weights; each attacker gets a fixed compute/query budget.
- **H1 (covert):** for a preregistered SSPJ configuration and payload rate, on ≥4 model pairs, covert bit accuracy falls from a high baseline to ≤55% while task Top-1 retention stays ≥99% (candidate thresholds; calibrate in pilot).
- **H2 (adaptive):** at least one frozen adaptive white-box attack raises covert/injection success above the static-attack baseline on at least one defense configuration, demonstrating where the defense fails.
- **H3 (detection):** firewall/audit detector achieves prespecified TPR at FPR ≤ 1% on clean traffic for at least one injection class (candidate AUC ≥ 0.80; calibrate).
- **Null:** report if defense fails, utility collapses, or detection is near chance; no cherry-picked attack families.

## C. Data and split
- Tasks/models: open small models; clean and attacked prompts generated with frozen generator; split into development and sequestered test items with hashes.
- Sandbox: no external network targets, no real secrets, no deployment; test payloads synthetic/non-harmful.
- Contamination/leakage checks; freeze model revisions, cache hashes, and attacker seed list.
- Responsible-release review before publishing any payload generator; publish detector/defense code and a gated schema for attacks.

## D. Models and systems
- Candidate pairs from existing Qwen2.5-0.5B, SmolLM2-135M, GPT-2 plus one extra small model after resource audit; exact layers/revisions/dtype frozen.
- Defense configurations: SSPJ rank/strength grid, firewall proxy v1, NTP v0.3/v0.4 replay/tamper protections, provenance/canary checks (if feasible); all configs hashed.
- Attacker implementations and budgets frozen; hardware/runtime recorded.

## E. Controls and matched resources
No-defense baseline; clean (unattacked) utility; random payload/random perturbation; fixed-rank vs randomized-rank defense; attack with frozen weights vs adaptive; matched payload bytes, query budget, receiver calls, and compute. Report false-positive rates on clean traffic and utility retention separately.

## F. Outcomes
- **Primary:** attack success rate (bit accuracy, injection/jailbreak success, backdoor trigger rate, spoof acceptance) at fixed utility-retention threshold; defense TPR@FPR≤1%; Pareto curves with CIs.
- **Secondary:** task Top-1/Top-5/logP retention, false alarms, bytes, latency, attacker queries/compute, detection variance across seeds.
- Never aggregate different threat classes into one "security score".

## G. Sample size and analysis
- Pilot to calibrate attack difficulty, thresholds, item count, and interval method; freeze before confirmatory split.
- Unit: prompt/model-pair/attack-seed; family/class-level aggregation; pre-registered multiplicity correction; report all failed attacks and false positives.
- Freeze red-team scope and stop rules; adaptive attacker may not tune on held-out test labels without disclosure.

## H. Reproducibility and artifacts
Freeze harness, threat-model document, attacker/defense configs, model/data manifests, split hashes, raw results, aggregate JSON, figures, deviations, clean-room commands. Seek independent red-team rerun; label author-written attacks separately from external red team.

## I. Freeze gate
Freeze only after threat model/capability budgets are reviewed, sandbox/dual-use plan approved, pilot threshold/power calibrated, split/model/attacker hashes frozen, and external red-team or reviewer arrangement is recorded.
