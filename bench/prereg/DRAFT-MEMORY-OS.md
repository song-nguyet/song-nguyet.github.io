# DRAFT-MEMORY-OS — Holographic / Sheaf-Repaired Latent Memory vs RAG and Text Memory

**Status:** design draft only · 2026-12-26 · not frozen · no claim assigned

## A. Identity and scope
- **Study ID:** `DRAFT-MEMORY-OS` (no `Cxx` until freeze).
- **Repositories:** `holoneuralese`, `universal-cognitive-bus`, `sheaf-neuralese`, `ads-cft-neuralese`.
- **Scope:** evaluate a latent memory module combining holographic binding, multi-slot storage, sheaf consistency repair, and compression against vector RAG/text memory on long-horizon tasks.
- **Non-claims:** not general memory superiority, not privacy evidence, not an on-device product claim until measured on physical devices; formal sheaf/MERA theorems remain separate.

## B. Question and hypotheses
**Question:** at matched storage bytes and query/model-call budget, does sheaf-repaired holographic latent memory improve multi-session retrieval and contradiction handling over cosine RAG and text memory?
- **Generator families (four new deterministic families frozen after pilot):**
  1. multi-session fact recall with distractors and entity aliases;
  2. fact update/overwrite and temporal recency;
  3. contradictory-memory reconciliation requiring excision/repair;
  4. compositional multi-hop recall across sessions.
- **H1 (primary):** on ≥2 held-out families, latent memory OS improves exact/verified answer accuracy over cosine RAG by the practical threshold (candidate: +10 percentage points, lower 95% CI > 0; calibrate in pilot) at no more stored bytes and no more receiver model calls.
- **H2 (ablation):** removing sheaf repair reduces contradiction-family accuracy relative to full OS; removing holographic binding reduces recall on compositional family.
- **H3 (device):** measure p50/p95 latency, peak RAM, and energy on a physical Android device under fixed thermal/power protocol; report separately from accuracy.
- **Null:** if cosine RAG ties or beats the OS on held-out families, report negative and keep the repo stack as formal/demo components.
- **Stop rule:** do not add benchmark families after confirmatory access to rescue a miss; no untuned fallback to full-context oracle.

## C. Data and split
- New generator and items; no reuse of prior evaluated tasks/caches; canonical generator/split hashes; lexical/near-duplicate checks.
- Confirmatory items sequestered with custodian/reveal rule; session lengths, number of facts, distractors, contradiction rates frozen from pilot.
- Optional external long-horizon benchmark used only as clearly labelled secondary after preregistration freeze, subject to license/availability.

## D. Models and systems
- Small open models (candidate Qwen2.5-0.5B/1.5B, SmolLM2-135M/360M) for embedding/receiver; exact layers/revisions/precision hashed.
- Memory implementation spec frozen: slot dims, compression ratio, sheaf graph construction, repair threshold, retrieval top-k, update policy.
- Device/runtime: Android/CPU target; record OS, Python/NumPy versions, BLAS/threads, thermal/power mode, cache hashes.

## E. Controls and matched resources
Cosine vector RAG; text RAG; full-context oracle (resource-unmatched, clearly labelled); no-repair ablation; random projection; shuffled memory; no-memory; matched stored bytes, query bytes, receiver calls, precision, and tuning data. Report latency/RAM/energy.

## F. Outcomes
- **Primary:** verified answer accuracy / contradiction-resolution accuracy per family with CI; stored bytes and receiver calls.
- **Secondary:** exact match, Top-k retrieval, calibration, multi-hop success, latency p50/p95, peak RAM, energy, ablation deltas.
- Report accuracy–bytes–latency frontier, not a composite score.

## G. Sample size and analysis
- Disjoint pilot to calibrate item count, threshold, variance, and power; freeze before confirmatory split.
- Unit: query/item × family × seed block where stochastic; family-level aggregation; pre-registered CI and multiplicity method.
- Log all memory failures (missed retrieval, wrong update, repair false positive) and excluded runs.

## H. Reproducibility and artifacts
Freeze memory module source/commit, generator/verifier, manifests, split hash, commands, raw results, aggregate JSON, figures, device measurement logs, deviations. Request independent rerun.

## I. Freeze gate
Freeze only after generator/verifier audit, model/device feasibility audit, pilot threshold/power, module spec/code hash, custodian/reveal rule, and owner approval.
