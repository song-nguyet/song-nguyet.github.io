# DRAFT-CROSS-MODAL — Vision/Video Encoder → LLM Planner Latent Relay vs Text Captions

**Status:** design draft only · 2026-12-26 · not frozen · no claim assigned

## A. Identity and scope
- **Study ID:** `DRAFT-CROSS-MODAL` (no `Cxx` until freeze).
- **Repositories:** `jepa-neuralese`, `jko-neuralese`, `neuralese-sdk`.
- **Scope:** test whether continuous latent states from a frozen vision/video encoder can drive a language planner better than text captions at matched bytes and model calls on deterministic visual planning tasks.
- **Feasibility condition:** only run confirmatory study if a small pretrained encoder (and planner) runs on the available CPU/Android environment; otherwise publish a scoping/resource audit only.
- **Non-claims:** not general multimodal reasoning, not robotics/military deployment; visual-world analogy is not evidence for LLM latent communication until the empirical comparison passes.

## B. Question and hypotheses
**Question:** under matched payload bytes and planner calls, does a latent relay from a vision encoder to an LLM planner improve verified task success over text captions and simpler pixel/token baselines?
- **Task families (new deterministic generators, frozen after pilot):**
  1. visual grid-world planning with obstacles/goals;
  2. spatial relation/counting/occlusion queries with ground truth;
  3. multi-frame change tracking / state prediction;
  4. composition of two visual states into a plan or action sequence.
- **H1 (primary):** on ≥2 held-out families, latent relay beats a matched text-caption baseline in verified success by the practical threshold (candidate: +5 percentage points, lower 95% CI > 0; calibrate in pilot) without exceeding caption payload bytes or planner calls.
- **H2 (secondary):** latent relay is non-inferior to a raw-pixel/patch baseline at lower bytes/compute if such a baseline is feasible; no-sender/random-latent controls perform worse.
- **Null:** if text captions dominate, report negative and keep JEPA satellite as synthetic/formal work.
- **Stop rule:** do not replace the encoder/planner or task family after confirmatory access; no GPU-only rescue run unless a new preregistration is frozen.

## C. Data and split
- New generator(s) with deterministic verifier and exact labels; no reuse of prior evaluated items; family/template/visual-configuration/lexical holdouts; canonical split hashes and contamination audit.
- Confirmatory items sequestered; freeze resolution, color/asset palette, object counts, horizon, and answer format.
- Optional human sanity check of task solvability/ambiguity recorded before freeze.

## D. Models and systems
- Candidate frozen encoder and planner selected after resource audit; record model IDs/revisions, tokenizer/image processor, hidden layer/dim, dtype, and hashes; planner must be a text-capable open LLM (small, CPU-feasible) with a preregistered latent injection layer/prefix.
- Map fit only on neutral/visual training pairs disjoint from confirmatory tasks; record map class (Procrustes/CCA/ridge) and hyperparameters.
- Seeds ≥5 where training occurs; record device/OS/runtime/cache hashes.

## E. Controls and matched resources
Matched text captions (same planner calls and ≤ bytes); raw pixel/patch baseline if feasible; latent relay; no sender; random latent; shuffled image/state latent; oracle caption; wrong map/direction. Match payload bytes, planner calls, image preprocessing, precision, and tuning data; report latency/compute/memory/energy.

## F. Outcomes
- **Primary:** verified task success rate difference (latent − caption) per family with CI; payload bytes and planner calls.
- **Secondary:** exact answer, partial/plan score, calibration, bytes, latency, compute, memory/energy, failure categories.
- Report all families including negative; no composite score.

## G. Sample size and analysis
- Disjoint pilot to choose item count/threshold/interval and verify CPU/Android feasibility; freeze before confirmatory split.
- Unit: item/config × family × seed block; family-level aggregation; pre-registered CI/multiplicity method; failures/retries logged.

## H. Reproducibility and artifacts
Freeze encoder/planner manifests, task generator/verifier, split hashes, map artifacts, commands, raw results, aggregate JSON, figures, deviations, clean-room instructions. Request independent rerun.

## I. Freeze gate
Freeze only after resource/feasibility audit passes, generator/verifier audited, pilot threshold/power calibrated, model/split/map/analysis hashes frozen, custodian/reveal rule recorded, and owner approves.
