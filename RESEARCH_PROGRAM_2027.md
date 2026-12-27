# Neuralese Research Program 2027

**Status:** program plan, 2026-12-24
**Scope:** 13 ecosystem repositories, the hub, and the `jepa-neuralese` satellite. The separate `voynich-lab` workbench is out of scope.
**Baseline rule:** preserve Baseline 2026 `v5.0.0`; new work is a research series, not a new Decalogy layer.
**Portfolio readiness audit:** [all-repository evidence classes, promotion gates, and immediate queue](ALL_REPO_RESEARCH_READINESS_AUDIT_2026-12-25.md).

## 1. Central question

Does transmitting continuous latent states provide a reproducible advantage over text and simpler latent baselines in **task utility, communication cost, or privacy**, on held-out tasks and model families? Which proposed mechanisms predict that advantage, and which are useful mathematical models only?

Answer these as separate claims. Utility does not establish privacy. Wire compatibility does not establish cryptographic security. A theorem on a synthetic system does not establish a property of a neural model.

## 2. Evidence rules

Every confirmatory study freezes the following before the hidden test is evaluated:

1. Research question, primary contrast, direction, practical effect threshold, exclusions, and stop rule.
2. Task-generation code, train/dev/test split, model revisions, tokenizer, preprocessing, environment, and hashes.
3. Baselines and matched resources: payload bytes, model calls, receiver compute, latency budget, and any training data.
4. Sample-size or power analysis based on a separate pilot. Seeds quantify optimization sensitivity; they do not replace variation across task families and model pairs.
5. Statistical method, clustering unit, multiplicity correction, and confidence intervals.
6. Full result schema, including failed runs, deviations, negative results, and exploratory analyses.

Use family-level and model-pair-level held-out evaluation. Test lexical disjointness, relation-family disjointness, paraphrase shifts, and compositional shifts separately. Scan for exact and near-duplicate contamination; use a sequestered challenge set during development. Benchmark leakage can inflate apparent capability, so a public leaderboard must distinguish hidden-set evaluation from self-reported rows ([ICML/PMLR contamination study](https://proceedings.mlr.press/v267/choi25b.html)).

Report each metric separately: task success/Top-k, log probability, symmetric swap contrast, calibration, payload size, latency, compute, energy, and attack success. Use a composite score only as a secondary view. Report estimates and uncertainty; do not call a result supported when it misses a preregistered practical-effect threshold, even if a p-value is below 0.05. The reporting standard should follow the NIST AI RMF's repeatable TEVV and uncertainty guidance and the current venue checklist ([NIST AI RMF 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf), [NeurIPS paper checklist](https://neurips.cc/public/guides/PaperChecklist)).

## 3. Shared benchmark design

### Task and model coverage

- Keep the existing four causal families (`neg_polarity`, `role_binding`, `update_overwrite`, `context_anchor`) as a continuity set.
- Add independent task families and compositional combinations. Generate a development pool and keep confirmatory families inaccessible to tuning.
- Include several model families and at least two model scales per family where resources permit. Freeze the model matrix before the confirmatory run; report any unavailable model rather than silently substituting one.
- For each headline, include at least one reverse-direction relay and one task-family holdout.
- Choose the final task count through pilot-based power analysis. Do not treat the current 64-pair studies as sufficient evidence for broad generalization.

### Baselines and controls

1. Text CoT / text message, matched for model calls and a declared communication budget.
2. Raw transfer, frozen linear/orthogonal Procrustes, and the current lexical map.
3. K=1 latent, multi-slot latent, and repeated K=1 slots with the same payload size as multi-slot.
4. Zero sender, random sender, slot permutation, token-order shuffle, and task-label permutation.
5. A simple compression baseline and SparseProb where the task permits.

The repeated-K=1 control is essential: it separates information in additional slots from extra bytes and receiver compute.

## 4. Program by repository

| Repository | Next falsifiable study | Promotion gate |
|---|---|---|
| `jko-neuralese` | Independently reproduce C39–C41; complete pre-registered C42 (CAUSAL-RELAY-19) depth-restoration check; develop `DRAFT-K4-BUDGET` as the matched-budget K=4 versus four-repeated-K1 study on task families disjoint from C01–C42 (next free `Cxx / CAUSAL-RELAY-xx` ID assigned only at preregistration freeze; `C41/CR-18`, `C42/CR-19`, `C43/CR-20` are taken and `CR-21` is staged); preregister `DRAFT-DIR-MAP` separately to test the direction-by-map interaction. | `DRAFT-K4-BUDGET` clears its practical threshold on sequestered families and model pairs with matched bytes/compute, full no-sender/text baselines, and a passing Pythia sender parity gate if Pythia is selected. |
| `universal-cognitive-bus` | Factorial ablation of sender count, slot assignment, and memory structure. Test whether multi-sender composition adds an interaction benefit over the strongest single sender and matched text. | Synergy replicates across unseen tasks and model families; no claim based only on the best of many arms. |
| `holoneuralese` | Measure capacity, crosstalk, retrieval, and redaction errors as branch count and dimension grow. Compare holographic binding with HRR, vector retrieval, and structured text. | Show a repeatable capacity/error/byte frontier and disclose false-positive and false-negative redaction rates. |
| `sheaf-neuralese` | Test whether cycle holonomy predicts relay failure on model loops not used to fit alignments. Compare against cosine, Procrustes residual, and randomized-map nulls. | Out-of-sample prediction of task failure beyond simple geometry baselines. Otherwise retain as formal/modeling work. |
| `neuralese-stego-sspj` | Red-team with frozen attacker capabilities, including adaptive and white-box attacks. Sweep payload rate and defense strength. | Report a Pareto frontier of payload, detectability, task retention, and false alarms; no universal stealth claim. |
| `axiom-latentshark` | Validate feature/circuit audits with known causal interventions and blinded feature labels. Compare probes, crosscoders, ablations, and permutation controls. | Attribution predicts intervention effects on held-out tasks with calibrated error rates. |
| `neuralese-sdk` | Independent implementation and cross-language differential conformance for NTP frames; fuzz parser, counter, replay, and state recovery. | Zero unexplained differential failures on frozen vectors plus independent implementation. Keep security claims gated on expert review. Use RFC 7748, RFC 5869, and RFC 8439 as primitive-level references ([X25519](https://www.rfc-editor.org/info/rfc7748/), [HKDF](https://www.rfc-editor.org/info/rfc5869/), [ChaCha20-Poly1305](https://www.rfc-editor.org/info/rfc8439/)). |
| `neuralese-pocket-lab` | Measure the same protocol and relay tasks on a device matrix, with repeatable thermal and power conditions. | Publish p50/p95 latency, RAM, energy, thermal state, errors, and frame rate from physical devices; label CI-only APK checks separately. |
| `koopman-neuralese` | Test EDMD/Koopman predictions on real hidden-state trajectories at multiple horizons against persistence, linear AR, and MLP baselines. | Better out-of-sample trajectory or task prediction, not just synthetic-system reconstruction. |
| `quantum-fisher-neuralese` | Derive a classical, measurable Fisher-geometry prediction for robustness or task sensitivity; test it against Euclidean/cosine metrics and random perturbations. | State clearly whether the result concerns classical representation geometry; do not infer physical entanglement from vector analogies. |
| `yang-mills-rg-neuralese` | Test whether coarse-graining scale predicts covert-perturbation suppression while preserving task signal, against standard spectral filters and denoisers. | Replicated suppression/retention frontier on held-out model/task pairs; synthetic gauge invariance remains separately labelled. |
| `ads-cft-neuralese` | Test MERA-style compression against PCA/low-rank and learned-memory baselines for retrieval, bytes, latency, and error propagation. | Empirical scaling advantage on held-out representations; mathematical AdS/CFT analogy is not itself model evidence. |
| `category-topos-neuralese` | Test whether partial-information logic reduces contradiction and decision errors in multi-agent settings versus rule-based, Bayesian, and graph baselines. | Improvement on unseen conflict/missing-information tasks; finite theorem checks stay labelled as formal results. |
| `song-nguyet.github.io` | Maintain the claim ledger, frozen benchmark manifests, preregistrations, artifact hashes, reproduction submissions, and one status vocabulary. | Every top-level number links to a claim and artifact; independent and self-reported submissions remain distinct. |
| `jepa-neuralese` (satellite) | Bridge its synthetic CCA/EDMD and planner findings to real model trajectories with true-environment grading and held-out tasks. | Empirical claim only when a frozen prediction beats simple baselines outside the synthetic generator. |

## 5. C39 result, C40 OOT study, shipped C41/C42, pre-registered C43, and `DRAFT-K4-BUDGET` / `DRAFT-DIR-MAP` plans

C38 (CAUSAL-RELAY-15) is preregistered, run, and recorded in the ledger. Its 5-seed mid-layer SmolLM2→Qwen2.5 study supports H1 (+1.0417 nats), H2 (+1.0193), and H4 (+4.7479); H3 is negative (−0.6127). It reuses the existing 64-pair in-template split and the Qwen2.5/SmolLM2 pair, so it adds mid-layer evidence without task-family generalization or the matched four-repeated-K1 control.

C39 (CAUSAL-RELAY-16) was preregistered in main commit `86c22cef853808e035b87f379959ebe23dfc5f42` (`run_signature=b6056ffc7733aad0`) and completed as an author-run 5-seed matrix on Android 13 in 1,143 seconds. On the existing 64-pair in-template split, H1 `Q12_orth` passed at +1.3805 nats (5/5; Holm p=0.00075), H2 `Q18_orth` passed at +1.3825 (5/5; p=0.00075), and H4 sender-vs-no-sender passed at +5.0357 (5/5; p=0.00020). H3 `Q12_orth−Q12_ridge` was −0.3159 nats (0/5; p=0.00535), opposite the preregistered direction. Evidence class is internal/self-reported; independent reproductions remain 0. The [report](bench/causal_relay_16_report.json) has SHA-256 `b51a0ab4f39e459f163f916f2c5765177e6735b2abc3a33216828165926c0a9d`; the [figure](assets/causal_relay_16_qs_midlayers.png) has SHA-256 `a2862cf1c289d4b109e889168a6ae0d0b9ceee93ed8bb8115c33b920f33a5f16`. C39 adds directional mid-layer evidence but does not test new task-family generalization or the matched repeated-K1 control.

C40 (CAUSAL-RELAY-17) completed the 24-item passive/paraphrase OOT study and `ctx_anc` copy-head diagnostic using Qwen2.5 L12/L18→SmolLM2 L24. H1 OOT `Q12_ridge` was +0.8593 nats (5/5, Holm p=0.0102); H2 OOT `Q18_orth` +0.6015 (5/5, p=0.0312); H4 OOT sender-vs-no-sender +3.8981 (5/5, p=0.00020). H3, a fresh-seed in-template v2 comparison rather than an OOT contrast, was `Q12_ridge−Q12_orth` +0.2622 (4/5, p=0.0312). All four met the runner's frozen decision rule. The study has 24 items over three existing families; Q12 ridge's role-binding family mean was +0.003 and Q18 orth's was −0.537, so the positive aggregate does not establish uniform family transfer. The copy-head diagnostic reduced `alt` Top-1 from 62.5% for plain text to 21.25% for Q12 ridge, while `alt` still outranked the target on 83.75% of anchor items. Results are internal/self-reported with 0 independent reproductions.

The C40 cache, including OOT prefixes and plain-text ceilings, was generated at 20:59:25 local, before preregistration commit `7c74132` at 21:00:26; a pre-run source amendment is commit `aeb21c9` at 21:01:34. The amendment's current dry-run signature is `1119174095fcec31`, which matches the report; the initial commit message listed `bac2b42157734eb9`. The precomputed OOT text ceilings were available before freeze. Disclose this timing deviation and describe C40 as a registered relay analysis with pre-registration preprocessing exposure, not a fully blind confirmatory test. Full details and hashes are in the [C40 protocol audit](C40_PROTOCOL_AUDIT_2026-12-24.md) and [artifact manifest](bench/causal_relay_17_artifacts/manifest.json). C40 is directional paraphrase generalization, not new-family or multi-model generalization.

**Shipped `C41` and pre-registered `C42` (IDs reserved by commits `8ce1255` and `059a5f4`):** **C41 (`CAUSAL-RELAY-18`, `sig=a2818780d083c461`)** completed the same-family `Q12→Q20` ceiling (`+3.2577`), true 2-hop zero-text round-trip `Q12→6L SmolLM2[L18..L23]→Q20` (`+1.7392`, `53.4%` retention; H3 vs rank-576 linear bottleneck reversed at `−0.6325`), and overturned C40's single-cause `SmolLM2` copy-head attribution (`Qwen2.5` plain text `0.0%` `ALT` T1 vs `Q12_same_Q20` `100.0%` `ALT>TGT` / `+3.9557` `ΔlogP`, subject to `v2_train`'s `62.5%` `TGT_last` confound; see [`CLAIMS.md`](CLAIMS.md) `C41` and [`notes/021`](notes/021-same-family-ceiling-2hop-and-recency-bias.md)). **C42 (`CAUSAL-RELAY-19`, preregistered at `059a5f4`, `sig=63fd306b036de603`; post-`db35c7d` audit HEAD `d8d6253` yields `2ccbea9e308abb7c` due to `_sibling_repo()`, runner SHA-256 `2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb`)** tests causal depth restoration `Q12→Q{12,16,20}`. Both use Qwen2.5/SmolLM2 and existing `v2`/`OOT` splits; neither supplies the new-family or matched repeated-K1 evidence below.

The broader matched-budget, new-family study uses the permanent number-free slug **`DRAFT-K4-BUDGET`** *(previously draft `C41 / CAUSAL-RELAY-18` and draft `C43 / CAUSAL-RELAY-20`)*. **ID assignment rule:** assign the next free `Cxx / CAUSAL-RELAY-xx` ID only at preregistration freeze (`C41/CR-18` and `C42/CR-19` are taken, `C43/CR-20` is pre-registered in `540d07a` for regularized L12 depth restoration, and `CR-21` is staged in `bench/extract_causal_relay21_sq_l12_maps.py`). `DRAFT-K4-BUDGET` remains a design draft. It will compare K=4 distinct slots with four repeated copies of one K=1 slot on task families disjoint from C01–C42 and across at least three directed model-pair strata. Preserve the C40 OOT, C39 in-template, C41 same-family/2-hop, and C42 depth-restoration studies as source hypotheses; none supplies the new-family or matched repeated-K1 evidence.

**Prospective `DRAFT-DIR-MAP` mechanism test, separate from `DRAFT-K4-BUDGET`** *(previously draft `C42` and draft `C44 / CAUSAL-RELAY-21`; next free `Cxx / CAUSAL-RELAY-xx` ID assigned only at preregistration freeze)*: C36 and C39 (compressive Qwen→SmolLM2 transfers, 896→576 dimensions) favor `W_ctx_ridge` over `W_ctx_orth` on target log probability, while C38 (expansive SmolLM2→Qwen2.5, 576→896) favors `W_ctx_orth`. C40 adds paraphrase/OOT utility evidence (and C41/C42 stay on existing Qwen2.5/SmolLM2 splits) without preregistering a direction-by-map interaction. The cross-study pattern is hypothesis-generating, not a registered interaction result. `DRAFT-DIR-MAP` should freeze a balanced direction×map comparison on matched held-out tasks and model pairs, fit maps only on neutral training data, equalize payload and receiver budget, and use `(ridge−orth)_compress − (ridge−orth)_expand` as the primary contrast. Set threshold and power from a development pilot; require replication on new families and an independent model pair before using “law” language.

**Question:** do four distinct latent slots carry more useful task information than four copies of a single K=1 slot when payload bytes, receiver positions, model calls, and compute are matched?

**Design and controls:**

- The current development-only prototype pool is v0.3: three-list set intersection, injective assignment, four-input Boolean circuits, and weighted two-route choice (80 pairs / 160 prompts; 160/160 normalized prompts unique). Per-family target codes and pair roles are exactly balanced; Boolean pivots and output roles are balanced by template; route pairs have equal absolute margins. Independent semantic, pair-structure, deterministic-rebuild, and 11-file local split-screen audits are archived in the [task-family audit](DRAFT_K4_BUDGET_TASK_FAMILY_AUDIT_2026-12-25.md) and [`bench/dev/README.md`](bench/dev/README.md). The [estimand and power audit](DRAFT_K4_BUDGET_POWER_AUDIT_2026-12-25.md) shows that the old composite decision rule does not establish practical superiority and that the assumed percentile family bootstrap undercovers with few families. v0.1 and v0.2 remain immutable history. v0.3 is too small for power and its task mechanics are exposed; none of these versions can be used for confirmation. DRAFT-K4-BUDGET needs at least four fresh, sequestered families and a repeated C01–C42 family/near-duplicate audit before hashes freeze.
- Keep the final confirmatory families, items, model outputs, and split hash sequestered. Do not reuse any C01–C42 evaluated items, hidden-state caches, or alignments fit on evaluated data.
- Compare K=4 distinct slots with four repeated copies of the same K=1 slot as the primary matched-budget contrast. Include one K=1 slot, matched text, no sender, random slots, and slot-order shuffle as controls. Keep slot count, wire bytes, receiver sequence length, model calls, and receiver precision equal wherever the contrast requires a match.
- Use at least three directed model-pair strata and at least four held-out task families, including a reverse-direction stratum. Require at least one model family not previously used in a full-forward causal relay. This is narrower than “a family absent from C01–C42”: Pythia appears in C23/T06 as an embedding-table input only, with the ledger explicitly stating there was no transformer forward pass. C38–C42 use Qwen2.5/SmolLM2; C40 tests only OOT forms of three existing task families. DRAFT-K4-BUDGET must use new families and model-pair strata. If Pythia is selected, describe DRAFT-K4-BUDGET as the first Pythia causal-forward relay in this project, while noting its earlier embedding-only use in C23. The exact model revision and tokenizer must be frozen after the development-only feasibility audit and before the confirmatory split is generated.
- EleutherAI/pythia-70m is a candidate for the DRAFT-K4-BUDGET forward-architecture stratum, not a selected model. The feasibility audit records its size, provenance, local cache state, and implementation status in [DRAFT-K4-BUDGET feasibility audit](DRAFT_K4_BUDGET_FEASIBILITY_AUDIT_2026-12-24.md). The current device has no Pythia weights. A custom NumPy GPT-NeoX engine and reference-parity checker now exist in jko-neuralese/python, but neither has run against model weights; do not start the DRAFT-K4-BUDGET pilot until parity checks pass and the device resource benchmark is recorded.
- Freeze one primary paired contrast: mean symmetric swap contrast for K=4 distinct slots minus four repeated K=1 slots at a fixed endpoint. A +0.15-nat threshold is only a planning candidate; set and justify the final practical-effect threshold from a separate development pilot before evaluating the confirmatory set.
- Select the number of task items and seeds from pilot-based power analysis. Candidate for a new-family claim: form one equal-weight family mean after averaging unique-pair effects over the three named fixed model-pair strata and five selected seed blocks, then use a family-level t interval with F-1 degrees of freedom. This conditions on those seed blocks and model pairs; it does not generalize to new seeds. The interval-calibration audit found the percentile family bootstrap undercovered in several assumed scenarios. The [family-count design audit](DRAFT_K4_BUDGET_SAMPLE_SIZE_DESIGN_AUDIT_2026-12-25.md) found no 90%-power cell at the illustrative 0.30-nat alternative with 80 pairs; its larger family-count values are assumption-driven planning sensitivities, not a final sample size. Calibrate the final interval and sample size from a disjoint pilot; use a crossed model if the estimand generalizes over seeds or family counts are unequal. Report pair and family estimates, per-seed stability, and multiplicity-adjusted secondary tests.
- Record exact match and binary task success, target log probability, calibration, bytes, receiver calls, latency, peak memory, and energy. Do not use a utility result to claim privacy or security.

**Decision:** define practical success as a calibrated lower 95% confidence bound above δ_min, with power evaluated at a separately frozen δ_alt > δ_min. The old composite rule remains a sensitivity summary. A family-level t interval is a candidate for the new-family mean conditional on the named model pairs and selected seeds; it is not yet frozen, and the 80-pair scenarios did not reach 90% power at 0.30 nats. Calibrate the interval and sample size using a disjoint pilot. If the matched repeated-K1 control ties K=4, conclude that extra slots did not show added task information under the tested budgets. If architecture, task-family, interval, seed-scope, or power coverage is inadequate, report a pilot only. The DRAFT-K4-BUDGET preregistration draft is in bench/PREREG_DRAFT_K4_BUDGET.md.

## 6. Timeline and gates

### January–February: evidence operations

- Freeze the program manifest and clean-room instructions.
- Reproduce C28, C34, and C15 with an external group or clearly mark which remain author-run.
- Publish a task card, result schema, preregistration template, contamination scan, and artifact manifest.
- Normalize claims language across repos, including venue status and formal-versus-empirical labels.

**Gate A:** an independent person can run a selected headline from a clean environment and generate a report whose metrics and limitations match the ledger.

### March–May: utility and generalization

- Build the next benchmark set and run the DRAFT-K4-BUDGET development pilot, then freeze its separate confirmatory preregistration.
- Evaluate relay, cognitive bus, holographic memory, and sheaf predictions on held-out tasks/model pairs.
- Report independent metrics rather than a single opaque leaderboard score.

**Gate B:** at least one practically meaningful result replicates across new task families and model pairs. If not, narrow the central claim.

### June–August: mechanism bridges

- Turn each formal repo's strongest theorem/model into one quantitative prediction.
- Run empirical tests with simple nulls and baselines; keep formal results in clearly named appendices.

**Gate C:** promote only the mechanisms that predict held-out empirical behavior beyond simpler baselines.

### September–October: security and on-device evaluation

- Run adaptive SSPJ red-team and independent NTP implementation/conformance work.
- Measure Pocket Lab on physical Android devices using a fixed protocol.

**Gate D:** no security claim beyond the tested threat model; protocol interoperability and security review are separate statuses.

### November–December: independent replication and synthesis

- Reserve a new final test set for outside groups; do not tune on it.
- Publish a unified evidence paper and repo-specific appendices only for claims that pass their gates.
- Update the ledger with all nulls, failed criteria, deviations, hashes, and replication status.

## 7. Stop rules

- Stop adding new methods when the strongest method cannot beat a matched simple baseline on held-out data.
- Stop a confirmatory claim when the preregistered threshold fails; do not relabel it exploratory after seeing the outcome.
- Stop security wording at “tested against this attacker” until independently reviewed.
- Keep formal repos as useful mathematical work when they do not yet predict empirical behavior; do not force every repo into the same claim type.

## 8. Required per-study artifact bundle

Each study should leave: preregistration; source commit; frozen data/model manifest; executable command; environment lock; raw per-seed results; aggregate report; figure; deviations; limitations; and an external-reproduction status. The hub remains the index, not a replacement for repo-local source and artifact provenance.


## 9. Pre-launch reproduction audit (2026-12-24)

- **C28:** a clean isolated author rerun matched all report metrics and the figure hash. H1-H4 remain supported in this narrow single-pair study; external independent reproduction remains 0.
- **C34:** a clean isolated author rerun matched every report field and the figure hash apart from timestamp and runtime. H2 remains supported; H1, H3, and H4 remain unsupported at their frozen thresholds.
- **C15:** two isolated author reruns reproduced trained-bus utility and the exact checkpoint hash. Two 2026-12-26 raw-only offline recomputations on the current hashed cache reproduce direct-slot inversion at 13/16 (81.25%); misses are task indices 8, 10, and 12. The original 16/16 remains unresolved because its model/cache inputs and per-task scores were not archived. Source review found that the scrubbed branch zeros `h_scrub[:subj_pos + 1]` and tests the same `h_scrub[subj_pos]` against the dictionary, so 0% is structurally expected and does not measure leakage from surviving cloud state. A second raw-only pass with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` matched per-task outputs exactly against the default-thread pass; broader platform/version sensitivity remains untested. These are author-run diagnostics, not external reproduction. The conclusion remains probe-specific. A draft C15 residual-state attacker protocol is in [the preregistration draft](docs/research/PREREG_DRAFT_C15_RESIDUAL_ATTACK_2026-12-26.md); it is not preregistered or run and requires a disjoint, adequately powered task-family corpus. Details: [C15 reproduction audit](REPRODUCTION_AUDIT_2026-12-24.md) and [current-cache diagnostic](docs/company/c15_raw_inversion_diagnostic_2026-12-26.json).
- The full report hashes, current input manifest, and interpretation are in the [C28/C34/C15 reproduction audit](REPRODUCTION_AUDIT_2026-12-24.md). These runs do not count as external independent reproductions.
