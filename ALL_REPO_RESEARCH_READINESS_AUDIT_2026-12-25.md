# Neuralese Portfolio Research Readiness Audit (2026-12-25)

**Scope:** 13 ecosystem repositories, the central hub, and the `jepa-neuralese` satellite. This is a source/document/claim-ledger audit, not a new experiment, code review of every mathematical kernel, security review, or independent replication. Repo status is reported from the local workspace; uncommitted work remains uncommitted.

## Executive decision

The portfolio is not one evidence base. It contains (1) model/task experiments, (2) synthetic measurements, (3) formal or mathematical models, (4) protocol/software conformance, and (5) app packaging. A successful CI job or local proof-kernel check does not promote the other classes. The central ledger correctly separates several of these claims, but each paper and repository release should use the same hierarchy and avoid promoting an analogy or unit test into an empirical Neuralese result.

The highest-value portfolio action is to freeze a single evidence contract and then run the gates in dependency order:

1. Reproduce the current empirical baseline and reconcile source, model, data, environment, and result hashes.
2. Freeze one confirmatory matched-budget relay study with new task families, an explicit family/model/seed estimand, calibrated intervals, and a power target based on a disjoint pilot.
3. Test mechanism hypotheses on held-out real model trajectories, each against simple baselines and negative controls.
4. Red-team privacy/security claims with an explicit attacker and report utility, attack success, false alarms, and resource cost separately.
5. Request independent replication; until then, label results author-run/internal even when CI is green and artifacts are public.

The current system is at stage 1 for some studies and stage 2 planning for DRAFT-K4-BUDGET. The new-family K4 study is not ready for confirmatory registration: the power grid is sensitivity analysis only, GPT-NeoX parity is unverified, no Pythia-70M checkpoint has been pinned locally, and the exposed development pool cannot be confirmation data.

## Evidence contract

| Level | Evidence | What it can support | What it cannot support by itself |
|---|---|---|---|
| E0 | Source exists, compiles, or CI passes | Software build and declared behavior on covered inputs | Mathematical correctness, real-model utility, privacy, or security |
| E1 | Unit/vector/formal checks on synthetic or finite cases | Exactness for the stated code, theorem, or constructed system | Generalization to neural models, natural tasks, or physical systems |
| E2 | Author-run real-model measurement on frozen data | A measured result for the pinned models, tasks, device, and protocol | Broad population claims or independent reproducibility |
| E3 | Held-out task families and model pairs with matched baselines | Bounded generalization for the sampled design and prespecified estimand | Universal reasoning, privacy, or security |
| E4 | External independent rerun/implementation | Reproduction or conformance under the external party's recorded setup | Claims beyond the frozen protocol or threat model |

For every released number, record its level, the unit of analysis, model/data/code hashes, and whether a result is author-run or external. DOIs and release assets improve persistence and provenance; they do not increase evidence level.

## Repository gates

| Repository | Current evidence class and known boundary | Next falsifiable gate | Promotion evidence |
|---|---|---|---|
| `jko-neuralese` | Real-model relays and embedding/latent benchmarks exist in the C01–C42 ledger, but the current new-family K4 proposal is unrun. The Pythia-70M NumPy engine/parity runner is source-audited only; no checkpoint parity has passed. | Finish an independent reference parity run for a fully pinned GPT-NeoX checkpoint, then benchmark resource use. Keep building the sequestered K4 study only after parity; do not reuse exposed v0.1–v0.3 families. | Frozen task/model manifests, parity on hidden states/logits/greedy steps, device resource log, calibrated family-level CI and power, matched repeated-K1/text/no-sender controls, then external replication. |
| `universal-cognitive-bus` | C15 is real-model author-run evidence. Two reruns reproduce utility; two raw-only passes on the current hashed cache (default thread settings and `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`) reproduce their 13/16 raw direct-slot rate with identical per-task outputs, versus the original report's 16/16. The original inputs and per-task scores were not archived, so that discrepancy remains unresolved. Source review shows the scrubbed branch zeros the same subject vector later passed to its dictionary check, so 0% is structurally expected and does not measure leakage from surviving cloud state. | Recover or bound original-versus-rerun provenance; then use the [C15 residual-state attacker draft](docs/research/PREREG_DRAFT_C15_RESIDUAL_ATTACK_2026-12-26.md) to freeze a disjoint, powered study of surviving cloud states, correlated slots, context, and auxiliary data. Compare attack and utility outcomes to matched text and simple redaction. | Hash-complete inputs, frozen threat model, held-out attackers/tasks, attack and utility metrics separately, broader sensitivity checks across pinned runtime/thread settings, and independent implementation/rerun. |
| `holoneuralese` | C09 measures anchor-fit alignments and synthetic Byzantine handling. README explicitly says this is not held-out generalization. Exact unitary/isometry properties can be formal/software checks. | Sweep branch count, dimension, noise, and adversarial branch fraction; compare HRR, vector retrieval, and structured memory at matched bytes. | Held-out retrieval/error/crosstalk curves, capacity frontier, and both false-positive and false-negative redaction rates on real model representations. |
| `sheaf-neuralese` | C10 is a small synthetic three-model cycle with disjoint-subset Procrustes holonomy. The ledger explicitly rejects “curvature of meaning” and semantic-truth interpretations. | Predict failure on held-out real model loops. Compare holonomy against cosine, Procrustes residual, shuffled-map nulls, and loop-length controls. | Prospective predictive gain on untouched tasks/model loops with uncertainty and a preregistered threshold; otherwise keep the result formal/modeling. |
| `neuralese-stego-sspj` | C06–C08 and related artifacts are constructed probes, limited model/payload families, and non-adaptive attacks. Existing results do not establish universal stealth or a general security guarantee. | Freeze attacker access (black/gray/white-box, adaptive query budget, side information), then sweep payload rate, SSPJ strength, model, and task. | A held-out Pareto frontier for attack success, task retention, false alarms, bytes, latency, and compute; independent red-team review before security wording. |
| `axiom-latentshark` | C11 is a formal-model result plus synthetic RMT/crosscoder measurements. Proofs use the repository’s own mini kernel, not Lean 4; synthetic circuit suppression is not production telemetry. | Blind feature/circuit labels and predict effects of causal interventions on held-out real-model activations. Compare probes, crosscoders, ablations, and permutation controls. | Calibrated intervention-effect prediction beyond simple probes on held-out tasks and model revisions; independent audit of the proof kernel if proof-assistant-level wording is retained. |
| `neuralese-sdk` | C12 is internal self-test; C22 is Rust↔Python NTP v0.3 vector and negative-case conformance. The third-party check used wire-level inputs only. NTP v0.4 has zero external implementations; no security audit is recorded. | Generate frozen cross-language vectors for each frame version; build a separately authored implementation; fuzz parse/serialize, replay, epoch rotation, recovery, malformed lengths, and failure states. | Zero unexplained differential failures plus external implementation. Keep interoperability, cryptographic primitive correctness, and protocol security as separate claims; require expert security review for the last one. |
| `neuralese-pocket-lab` | C13 is an APK/demo and CI build. Current v4.0.2 asset is archive-inspected but not reinstalled on a physical device; the README distinguishes this. C20 lens telemetry is a separate author-run benchmark, not device-matrix evidence. | Execute a fixed protocol on named physical devices with thermal/power conditions and repeated runs; separate CI archive checks from installed-app checks. | p50/p95 latency, peak RAM, energy, thermal state, frame rate and errors from multiple physical devices, plus reproducible protocol and device/software hashes. |
| `koopman-neuralese` | Current role is a formal/model and synthetic operator/MFG implementation. No held-out real hidden-state trajectory result is established in the program. | Fit EDMD/Koopman only on train trajectories; compare multi-horizon prediction with persistence, linear AR, and MLP on held-out models/tasks. | Out-of-sample trajectory or task prediction improvement with calibration, horizon-wise error, and a null showing gains are not just dimensionality or leakage. |
| `quantum-fisher-neuralese` | Formal/synthetic geometry and quantum-information calculations. Numerical checks can validate formulas in the implementation; they are not evidence of physical entanglement in language models. | Derive one classical, observable Fisher-geometry prediction for robustness or task sensitivity; test against Euclidean, cosine, and random-perturbation baselines. | Held-out real-representation prediction with a predeclared metric and uncertainty; state clearly that it is classical representation geometry. |
| `yang-mills-rg-neuralese` | Synthetic lattice gauge/RG model and mathematical invariance checks; no empirical physics or real-model result is claimed in its evidence banner. | Apply coarse-graining to real-model perturbations and measure signal retention, task utility, and perturbation suppression against spectral filters and denoisers. | Replicated held-out suppression/retention frontier. Keep gauge invariance of the synthetic system separate from any neural-network claim. |
| `ads-cft-neuralese` | Synthetic AdS/MERA analogy and exact implementation checks. Its own README identifies it as a formal-model studio, not empirical neuralese evidence. | Compare MERA-style compression with PCA/low-rank and learned-memory baselines on real hidden states, fixed retrieval tasks, and matched resource budgets. | Held-out scaling in bytes, retrieval error, latency, and error propagation. Mathematical AdS/CFT analogy alone does not promote the empirical claim. |
| `category-topos-neuralese` | Finite synthetic witnesses and theorem checks; README classifies the repo as a formal-model studio. The current checks do not establish better multi-agent decisions. | Test missing/conflicting information tasks against rule-based, Bayesian, and graph baselines, with a frozen conflict distribution and unseen templates. | Lower contradiction/decision error with calibration on held-out tasks and model pairs; report theorem verification separately. |
| `jepa-neuralese` (satellite) | Synthetic CCA/EDMD/planner results and code are available; the program correctly says these do not establish performance outside the generator. | Connect to real model trajectories and true-environment grading; keep planner training, validation, and final task/model split separate. | Frozen prediction beats persistence/linear/planner baselines on held-out real trajectories and tasks, with failure cases and external reproduction. |
| `song-nguyet.github.io` | Central C01–C44 ledger, preregistrations, rerun manifests, and research plan. Baseline dashboard reports zero external independent empirical reproductions; the one NTP v0.3 third-party wire check is narrower than an end-to-end reproduction. | Maintain one vocabulary and machine-checkable link/hash coverage; resolve discrepancies before promotion; keep current K4 scope and power limitations adjacent to all claims that cite it. | Every headline value points to a claim, raw artifact, code, model/data manifest, and evidence level; independent and author-run results are visibly distinct. |

## Cross-repository dependency order

### Gate A — Provenance and reproduction

1. Keep Baseline 2026 frozen. Changes for research studies use new study IDs only at preregistration freeze; do not revise old claim IDs to fit new outcomes.
2. Reproduce high-impact existing empirical studies from clean environments. Prioritize C15 discrepancy resolution, C39–C42 relay provenance, and C28/C34/C15 author-rerun versus external-rerun labeling.
3. Freeze model revision, tokenizer, split, environment, generator, code, metrics, and all input hashes before confirmatory output is visible.

### Gate B — Confirmatory relay design

1. DRAFT-K4-BUDGET must use newly designed, sequestered task families; the public v0.3 development pool can only debug format and answer keys.
2. Treat a unique answer-swap pair as a pair, both prompt members as one symmetric contrast, and one task-family mean as the independent unit for a new-family claim.
3. The current candidate t interval is conditional on three named model-pair strata and five selected seeds. It does not support model-pair or seed-population generalization. If that scope is too narrow, change the design and re-simulate it rather than broadening the wording after seeing results.
4. The current family-level power grid is not final power: it uses assumed variance components and illustrative alternatives. Use a disjoint pilot, select `δ_min` and `δ_alt` separately, calibrate type-I error and joint power, then freeze the confirmatory design.

### Gate C — Mechanism tests

Connect each formal project to one empirical prediction, not to a broad metaphor:
- Holographic storage → capacity/error/byte frontier.
- Sheaf geometry → held-out loop inconsistency predicting relay failure.
- Koopman/RG → multi-horizon prediction or noise/utility frontier.
- Fisher geometry → robustness under controlled representation perturbations.
- Category/topos → conflict and missing-information decision error.
- MERA → compression/retrieval/resource scaling.
- Axiom-LatentShark → blinded feature attribution predicting intervention effects.
- JEPA → held-out latent dynamics and true-environment planning.

For every mechanism, include the simplest plausible baseline, a randomized/null control, an untouched evaluation split, a practical threshold, and the actual resource budget.

### Gate D — Privacy and protocol

1. Evaluate privacy against frozen attacker capabilities, not only a direct-slot erasure probe. Report attack success and task quality separately.
2. Test NTP wire compatibility separately from end-to-end session correctness, key management, replay/state recovery, and security. Maintain the v0.3 third-party check as a narrow wire-input check; it is not an independent implementation or security review.
3. Report APK archive/CI verification separately from installation and physical-device performance.

### Gate E — External evidence

An external rerun must be performed by a party who did not generate the primary artifacts, use the frozen manifest, record deviations, and return raw per-seed/per-item outputs. A third-party vector check, a CI workflow, a public DOI, or a re-rendered figure does not count as a full empirical replication.

## Portfolio stop rules

- If a formal model cannot predict held-out empirical behavior beyond simple baselines, retain it as a useful formal/modeling result and do not force an empirical headline.
- If a mechanism only improves one selected family or one selected model pair, narrow the claim to that slice.
- If K=4 does not beat four repeated K1 slots under matched bytes and receiver compute, conclude that extra distinct slots did not add measured utility under that tested budget.
- If red-team success changes across attacks, publish the attacker-by-defense matrix; do not average away successful attacks into a universal privacy claim.
- If a protocol implementation diverges across languages, freeze the failing vector and resolve it before claiming conformance.
- If an external rerun cannot reproduce a headline number, preserve both reports and explain the exact input or environment difference; never overwrite the original artifact.

## Immediate queue

1. **Unblock K4 feasibility:** obtain and pin the candidate Pythia checkpoint in the supported reference environment, run the hardened parity checker, and record the device resource result. This is an engineering prerequisite, not a relay result.
2. **Resolve the provenance discrepancy:** compare C15 original and rerun input manifests, including tokenizer, model/cache, prompt construction, and exact inversion metric.
3. **Freeze the family-level design:** use a disjoint development pilot to estimate family, pair, model-pair, and seed components; rerun the simulator with the intended scope and alternatives.
4. **Choose one theory-to-data bridge:** start with sheaf holonomy or Koopman multi-horizon prediction, because each has a direct measurable prediction and simple competing baselines.
5. **Run independent protocol work:** obtain a third-party NTP v0.4 implementation and differential results before raising interoperability or security status.

**Audit boundary:** no model was run, no task outcome was reanalyzed, and no existing test suite was run for this portfolio review. Repository CI/test files are capability evidence, not proof that every README command was run in this session.
