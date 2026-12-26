# Neuralese Big Bets 2027 — Implementation Plan

**Companion design:** `docs/superpowers/specs/2026-12-26-neuralese-big-bets-design.md`
**Status:** draft execution plan · 2026-12-26

This plan turns the eight design bets into executable first steps. It does **not** authorize confirmatory evaluation; each bet still needs its own frozen preregistration after a development pilot.

## Cross-bet infrastructure (do first)

- [ ] Add `bench/big_bets/README.md` with the index and slug → prereg draft mapping.
- [ ] Add a generic split manifest helper and contamination-scan template under `bench/` (canonical JSON SHA-256, lexical/near-duplicate report, frozen model revisions).
- [ ] Add a generic result-schema validator extending `bench/validate_result.py` for: `study_id`, `source_commit`, `split_sha256`, `model_manifest`, `seed`, `metrics`, `uncertainties`, `deviations`, `evidence_class`.
- [ ] Add `docs/company/big-bets-2026-12-26-handoff.md` with owner decisions needed: custodian for hidden splits, accepted model list, compute/disk budget, and external reviewer invites.

## Wave 1 — Credibility engines

### 1. `DRAFT-RELAY-ATLAS` (`jko-neuralese`)
- [ ] Freeze candidate model matrix after a resource audit; record pinned revisions/tokenizer hashes for every model actually available.
- [ ] Build `bench/run_relay_atlas.py` that sweeps layers, map classes, directions, and pairs on a development split; reuse C39/C44/C47 map fitting and metrics code.
- [ ] Run a development-only pilot; compute power/threshold for the held-out pair prediction test; freeze `bench/PREREG_RELAY_ATLAS.md`.
- [ ] Generate sequestered confirmatory split + manifest hash; run 5-seed study; produce `bench/relay_atlas_report.json`, figure, `CLAIMS.md` candidate row.
- [ ] Publish a read-only atlas explorer JSON (no claims beyond measured cells) and request independent rerun.

### 2. `DRAFT-UNIVERSAL-TRANSLATOR` (`jko-neuralese`, `neuralese-sdk`)
- [ ] Define two map regimes explicitly: (a) weight-only/vocabulary-frozen embedding map, (b) neutral-corpus Procrustes/CCA/JKO map; no task labels or task-pair tuning.
- [ ] Implement `python/neuralese_sdk/translator.py` + pure-NumPy tests on synthetic matrices; expose a registry-ready map artifact format.
- [ ] Add loader/CLI flags in `neuralese-cli` for precomputed maps and a manifest with model IDs/revisions/basis hashes.
- [ ] Development pilot comparing raw, zero-shot, neutral-corpus, task-fitted, random-orthogonal, text; freeze prereg.
- [ ] Confirmatory run on ≥2 unseen model pairs and new task split; publish retention ratio and direction×map interaction or negative result.

### 3. `DRAFT-NTP-INTEROP` (`neuralese-sdk`)
- [ ] Write an RFC-style conformance spec update and frozen vector corpus for v0.1–v0.4 (positive + negative vectors).
- [ ] Add differential fuzz harness (parser, counter, replay, reflection, tamper, state recovery) with deterministic seeds.
- [ ] Recruit one external implementer/agent not associated with author-written SDK code; require public commit/source and run command.
- [ ] Run conformance + fuzz; publish interop report and badge rules; only claim "interoperable" for an independently written implementation passing frozen corpus.

## Wave 2 — Utility and safety

### 4. `DRAFT-BENCH-AGENT` (`universal-cognitive-bus`, `jko-neuralese`, `neuralese-sdk`)
- [ ] Design four new deterministic task families (shared-memory retrieval under distractors; tool/role handoff; collaborative repair/planning; conflicting-agent reconciliation) with verifiers and no reuse of C01–C47 items.
- [ ] Build `bench/agent_harness.py` supporting text relay, latent K=1, latent bus K=3, no-sender, and oracle budgets; emit schema-valid results.
- [ ] Run feasibility pilot on the smallest open models; drop families unsolvable by the strongest text baseline.
- [ ] Freeze prereg + hidden split; run confirmatory seeds; publish success/resource frontier or negative result.

### 5. `DRAFT-LATENT-SAFETY` (`neuralese-stego-sspj`, `axiom-latentshark`, `neuralese-sdk`)
- [ ] Write frozen threat model covering four classes: covert exfiltration, latent injection/jailbreak, relay backdoor, and model/layer spoofing; explicitly exclude production-security claims.
- [ ] Build `bench/safety_arena.py` with sandboxed attack/defense runners, clean-traffic false-positive measurement, and utility-retention metric.
- [ ] Run attack/defense sweep on small existing models; calibrate thresholds; freeze prereg.
- [ ] Execute adaptive white-box and black-box red-team; publish Pareto curves, failure examples, and responsible-release review.

## Wave 3 — Products and extensions

### 6. `DRAFT-MEMORY-OS` (`holoneuralese`, `universal-cognitive-bus`, `sheaf-neuralese`, `ads-cft-neuralese`)
- [ ] Build a deterministic long-horizon memory generator (multi-session facts, updates, contradictions, distractors) with sequestered split.
- [ ] Implement a unified memory API: add/query/update/repair; compare cosine RAG, text memory, full context, no-repair ablation, shuffled memory.
- [ ] Run phone/CPU latency + RAM + accuracy pilot; freeze prereg; confirmatory run on held-out families.

### 7. `DRAFT-CROSS-MODAL` (`jepa-neuralese`, `jko-neuralese`, `neuralese-sdk`)
- [ ] Conduct a feasibility audit: pick one small pretrained vision/video encoder and one small LLM planner that run on CPU/phone; record revisions/hashes.
- [ ] Build synthetic visual-grid/world-state generator + text-caption and planner baselines; keep JEPA synthetic tasks as separate exploratory track.
- [ ] Freeze prereg only if the encoder/planner and task suite are CPU-feasible; otherwise publish the audit as a scoping note.

### 8. `DRAFT-INFO-THEORY` (`quantum-fisher-neuralese`, `koopman-neuralese`, `yang-mills-rg-neuralese`, `ads-cft-neuralese`, `category-topos-neuralese`)
- [ ] Write a short formal definition of the channel/task/privacy objects and derive one quantitative prediction with no free task-trained parameters beyond a pilot-fitted scalar.
- [ ] Freeze the prediction, then test it on newly generated data/held-out model pairs; compare against linear interpolation/cosine baselines.
- [ ] Publish either a validated predictive bound or an honest negative/theory-only result.

## Verification checklist (every bet)
- [ ] `python3 bench/validate_result.py <result.json>` passes.
- [ ] Every headline number maps to one `CLAIMS.md` candidate row with seed, artifact hash, status, limits.
- [ ] Clean-room rerun command works from a fresh checkout.
- [ ] Independent-reproduction request issue opened; external status tracked.
- [ ] No change to Baseline 2026 `v5.0.0` measurements or claims without a new dated ledger row.
