# Neuralese Big Bets 2027 — Program Design

**Status:** design draft for owner approval · 2026-12-26
**Baseline:** Neuralese Baseline 2026 (`v5.0.0`), claims ledger `C01–C47`
**Scope:** hub + 13 ecosystem repositories + `jepa-neuralese` satellite
**Nature:** research program design, **not** a confirmatory preregistration and **not** a claim.

## 1. Intent and why

Baseline 2026 established broad code and formal-model coverage, a public claims ledger, reproducible internal artifacts, and an installable SDK/APK. The bottleneck is no longer breadth or missing code; it is **credibility, utility, and adoption**. External independent reproductions remain `0`, the empirical claims use small models and small tasks, and no third party has built on the protocol.

This program turns eight candidate directions into a disciplined, falsifiable sequence. Each bet must produce either a replicated effect or an honest negative result. No bet may add a new Decalogy "layer", rename the monograph, or publish a headline number without a preregistration, artifact hash, and scope limit.

## 2. Design principles

1. **Falsify before scaling.** Every bet starts as a development pilot followed by a separately frozen preregistration. Confirmatory data is generated only after source, splits, models, thresholds, and analysis code are frozen.
2. **Matched budgets.** Compare latent channels against text, raw transfer, simple linear/orthogonal maps, and no-sender controls at matched bytes, model calls, receiver compute, and latency; report each resource separately.
3. **No privacy/security claim from utility.** Utility, covert-channel resistance, cryptographic compatibility, and semantic safety are separate claims with separate threat models.
4. **Formal models stay labelled.** Physics/category-theory studios may motivate a prediction, but a theorem on a synthetic system is not empirical evidence about neural models.
5. **Phone/CPU-first feasibility.** Every bet must have a feasible pilot on the author's Android/CPU environment (plus free CPU CI) or a clearly stated external-compute dependency. No bet assumes a GPU cluster.
6. **One bet, one artifact bundle.** Each study leaves a preregistration, source commit, frozen data/model manifest, command, raw per-seed results, aggregate JSON, figure, deviations, and external-reproduction status.

## 3. The eight bets

| Rank | Slug | Repository anchor(s) | Core question | Primary falsifiable outcome | Dependency / cost |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `DRAFT-RELAY-ATLAS` | `jko-neuralese`, `sheaf-neuralese`, `neuralese-sdk` | How does cross-family relay scale with model size, hidden dimension, depth, family, and map class — and can an atlas predict unseen pairs? | Held-out model-pair effect prediction and layer ordering beat simple baselines; otherwise report descriptive atlas only. | Medium: multiple small open models; CPU-feasible subset required. |
| 2 | `DRAFT-UNIVERSAL-TRANSLATOR` | `neuralese-sdk`, `jko-neuralese`, `holoneuralese`, `sheaf-neuralese` | Do training-free / neutral-corpus maps close the gap to task-fitted pair maps on unseen model pairs? | Zero-shot/neutral map retains a prespecified share of fitted-map advantage on held-out pairs and tasks; otherwise publish negative. | Low–medium: reuses cached models and existing map code. |
| 3 | `DRAFT-BENCH-AGENT` | `universal-cognitive-bus`, `jko-neuralese`, `neuralese-sdk` | Under matched budgets, does a latent bus improve real multi-step agent tasks over text and simpler baselines? | Verified success improvement (or non-inferiority at lower budget) on ≥2 new task families; otherwise negative. | Medium–high: task harness + small open models; CPU-first verifier. |
| 4 | `DRAFT-LATENT-SAFETY` | `neuralese-stego-sspj`, `axiom-latentshark`, `neuralese-sdk` | What are the attack/defense Pareto frontiers for latent covert channels, latent injection, backdoors, and spoofing under frozen attacker capabilities? | Frozen benchmark shows measurable attack success and defense trade-offs with calibrated uncertainty; no security proof claim. | Medium: sandboxed synthetic + small-model runs. |
| 5 | `DRAFT-MEMORY-OS` | `holoneuralese`, `universal-cognitive-bus`, `sheaf-neuralese`, `ads-cft-neuralese` | Does a holographic/sheaf-repaired latent memory beat vector RAG/text memory on long-horizon tasks at matched storage and query budget? | Held-out retrieval/contradiction accuracy improvement over cosine RAG and text memory; otherwise keep as formal demo. | Medium: generator + small models; phone memory benchmark. |
| 6 | `DRAFT-NTP-INTEROP` | `neuralese-sdk` | Can an independent implementation interoperate with NTP frames v0.1–v0.4 with zero unexplained differential failures? | Independent implementation passes frozen vectors and differential fuzzing; otherwise no "interop/v1.0" claim. | Low–medium: spec, vectors, fuzz harness, external contributor needed. |
| 7 | `DRAFT-CROSS-MODAL` | `jepa-neuralese`, `jko-neuralese`, `neuralese-sdk` | Can latent relay from vision/video encoders to an LLM planner beat text captions at matched bytes/calls? | Improvement on ≥2 new visual-planning families; otherwise publish negative and keep JEPA satellite formal. | High: new encoders + tasks; resource audit gates. |
| 8 | `DRAFT-INFO-THEORY` | `quantum-fisher-neuralese`, `koopman-neuralese`, `yang-mills-rg-neuralese`, `ads-cft-neuralese`, `category-topos-neuralese` | Can a concrete rate–distortion–privacy/geometry model predict held-out relay/leakage curves better than simple heuristics? | Pre-registered prediction on held-out data/pairs within tolerance and beating null; otherwise formal model only. | Medium: theory + one empirical validation study. |

## 4. What each bet delivers

Each slug has a draft preregistration under `bench/prereg/`. The drafts intentionally use candidate thresholds marked "to be calibrated"; none is frozen until a separate development pilot fixes the threshold, sample size, split hash, models, and analysis code.

- **Relay Atlas:** a measured scaling map across model pairs and layers, a descriptive public atlas, and a pre-registered held-out prediction test.
- **Universal Translator:** a reusable map/registry API (`neuralese-sdk`), a head-to-head against task-fitted maps, and a clear result on when direction-by-map crossovers generalize.
- **Bench-Agent:** a deterministic multi-agent task harness with hidden splits, verifier, and a results schema reusable by external submitters.
- **Latent Safety:** a sandboxed frozen benchmark + leaderboard schema with attack/defense frontiers and a responsible-release policy; defenses shipped before any turnkey attack tooling.
- **Memory OS:** an on-device latent memory module with sheaf consistency checks and a byte/latency/accuracy frontier vs RAG.
- **NTP Interop:** a conformance suite, differential fuzz corpus, RFC-style update, and one independent implementation badge target.
- **Cross-Modal:** a visual/embodied state relay harness connecting JEPA-style encoders to a language planner, with matched text-caption controls.
- **Info Theory:** one precise mathematical object/definition (channel capacity/distortion/privacy) plus a falsifiable empirical prediction from it.

## 5. Sequencing and gates

### Wave 0 — Program setup (1–2 weeks)
- Freeze this design; assign a custodian for hidden splits (owner or external collaborator).
- Add reusable split-generation/contamination-audit helpers and result-schema validator.
- Confirm model download feasibility and disk/time budgets on the Android device; record resource audits.
- Open one public issue per bet for comments; do not start confirmatory runs.

### Wave 1 — Credibility engines (weeks 3–8)
1. `DRAFT-RELAY-ATLAS` development pilot → freeze prereg → confirmatory run.
2. `DRAFT-UNIVERSAL-TRANSLATOR` development pilot → freeze prereg → confirmatory run.
3. `DRAFT-NTP-INTEROP` spec/vectors/fuzz harness + recruit an independent implementer.

**Gate A:** at least one of Atlas/Translator produces a preregistered result that beats its matched simple baseline on held-out pairs/tasks; NTP conformance suite is publicly runnable. If Gate A fails, shrink the program to the single most evidentially useful item; do not start new bets.

### Wave 2 — Utility and safety (weeks 9–16)
4. `DRAFT-BENCH-AGENT` harness + pilot + confirmatory run.
5. `DRAFT-LATENT-SAFETY` frozen threat model + benchmark + red-team run.
6. Continue external NTP implementation; request independent reruns of C01/C03/C39/C44 artifacts.

**Gate B:** Bench-Agent shows a verifiable task result (positive or informative negative) and Latent-Safety publishes attack/defense curves with calibrated uncertainty. If either is purely negative, publish and stop that branch; do not add scope.

### Wave 3 — Products and extensions (weeks 17–24)
7. `DRAFT-MEMORY-OS` module + on-device measurement.
8. `DRAFT-CROSS-MODAL` feasibility audit; run only if a small pretrained encoder and task generator are CPU-feasible.
9. `DRAFT-INFO-THEORY` formal definition + one prediction tested on newly generated data.

**Gate C:** at least one Wave-3 bet has a public artifact usable by an external user (Memory OS module, cross-modal harness, or theory prediction + validation). At this point consolidate into "State of Neuralese" rather than adding more bets.

## 6. Resource and risk policy

- **Solo + agents bandwith:** do not run more than two confirmatory studies simultaneously; each requires documentation and artifact hygiene.
- **Model access:** small open checkpoints only; freeze revisions and hashes; if a model cannot be downloaded/runnable on the device, report it as unavailable rather than substituting silently.
- **Dual use:** for safety work, publish threat models, defenses, and sandboxed measurements; avoid releasing turnkey harmful latent payloads.
- **Narrative discipline:** every public mention of a bet uses the evidence vocabulary from `CLAIMS.md`; pilot results are labelled pilot/exploratory until preregistration passes.
- **Stopping:** stop a branch when its primary practical threshold misses, when a simpler baseline ties it on held-out data, or when resources cannot meet the frozen protocol. Negative results are published as first-class outputs.

## 7. Anti-goals

- No new Decalogy layer or v6 rename to create novelty.
- No leaderboard single composite score as the headline.
- No "any-to-any", "general privacy", "secure protocol", or "scaling law" language before the corresponding held-out test and independent review.
- No physics/math analogy presented as empirical neuralese evidence.
- No hidden test-set tuning or post-hoc threshold changes.

## 8. Definition of done for a bet

A bet is done when it has: (a) frozen preregistration commit, (b) source/data/model hashes, (c) one-command pilot and confirmatory commands, (d) raw + aggregate artifacts with uncertainties and failures, (e) a `CLAIMS.md` candidate row with explicit limits, (f) public notes and independent-reproduction request, and (g) a clear keep/park/retire decision.
