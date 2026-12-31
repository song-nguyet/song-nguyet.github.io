# DRAFT-BENCH-AGENT — Latent Bus on Multi-Step Agent Tasks at Matched Budgets

**Status:** development harness scaffold + frozen dev split; not frozen; confirmatory blocked · 2026-12-31

## A. Identity and scope
- **Study ID:** `DRAFT-BENCH-AGENT` (no `Cxx` until freeze).
- **Repositories:** `universal-cognitive-bus`, `jko-neuralese`, `neuralese-sdk` (harness/results schema).
- **Scope:** measure whether latent multi-agent/slot communication improves verified multi-step task success over text and simple baselines at matched budgets.
- **Non-claims:** not general agent intelligence, not privacy/security evidence, not a leaderboard ranking; scope limited to tested open models/tasks.
- **Owner/reviewer:** maintainer; external reviewer/custodian sought before freeze.

## B. Question and hypotheses
**Question:** under matched model-call and payload budgets, does a latent bus improve verified success on multi-step agent tasks compared with text relay and simpler latent baselines?
- **Task families (four new deterministic families, exact designs frozen after pilot):**
  1. shared-memory retrieval with distractors and role labels;
  2. tool/role handoff requiring sender→receiver action selection;
  3. collaborative plan repair/verification with deterministic checker;
  4. conflicting-agent reconciliation requiring consistency/update tracking.
- **H1 (primary):** on at least two of four held-out families, the latent bus (K=3 multi-slot or best preregistered bus) beats matched text relay in verified success rate by the practical threshold (candidate: +5 percentage points, lower 95% CI > 0; calibrate in pilot) without exceeding text payload bytes or receiver model calls.
- **H2 (secondary):** latent bus ≤ K=1/raw/no-sender controls at matched resources; cost (bytes, calls, latency) non-inferiority vs text.
- **Null:** if no family clears H1, report negative utility result and do not claim agent benefit.
- **Stop rule:** drop families where the strongest text baseline is at floor/ceiling; do not replace families after seeing confirmatory results.

## C. Data and split
- New generator and items; no reuse of C01–C47 evaluated items/caches; independently generated confirmatory families held by custodian.
- Deterministic verifier per family; oracle and no-sender sanity checks; contamination/near-duplicate audit; freeze item counts by pilot power analysis.
- Split by family/template/lexical realization; canonical hash before evaluation.

## D. Models and systems
- Candidate open models (final after resource audit): Qwen2.5-0.5B/1.5B, SmolLM2-135M/360M, plus one additional small family if CPU-feasible.
- Sender/receiver roles, layers, precision, tokenizer, prompt templates, tool interfaces, and slot splice positions frozen; record revisions/hashes.
- Seeds ≥5 for any trained components; inference deterministic flags recorded.
- Resource audit on target device: wall time, peak RAM, disk/cache hashes.

## E. Controls and matched resources
Text relay / text CoT at matched receiver calls; raw transfer; single K=1 slot; K=3 distinct slots; repeated-K1 at equal bytes; no sender; random slots; slot shuffle; oracle text. Match payload bytes, model calls, receiver positions, precision, and any tuning data; report measured latency/compute/energy.

## F. Outcomes
- **Primary:** verified task success rate difference (latent bus − matched text) per family, with CI; resource deltas.
- **Secondary:** exact success, partial score, model calls, bytes, wall-clock latency, peak memory/energy, failure taxonomy.
- Report all families, including negative/floor results; no single composite headline.

## G. Sample size and analysis
- Pilot on development families to choose item count, threshold, interval method, and power; freeze before confirmatory split.
- Unit: item × model-pair/agent-role stratum × seed block; family-level aggregation; pre-registered multiplicity correction across families and controls.
- Predefine handling of invalid formatting/tool errors/retries; count them as failures unless rule states otherwise.

## H. Reproducibility and artifacts
Freeze harness, generator, verifier, result schema, prompt/model manifests, split hash, commands, raw results, aggregate JSON, figures, deviations, clean-room instructions. Require independent rerun.

## I. Freeze gate
Freeze only after task generator/verifier audit, contamination scan, model/resource audit, pilot power/threshold, analysis code hash, custodian/reveal rule, and owner approval.
