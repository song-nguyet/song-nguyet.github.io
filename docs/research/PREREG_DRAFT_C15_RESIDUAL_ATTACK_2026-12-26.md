# Draft preregistration: C15 residual-state attacker study

**Study ID:** `C15-RS-01-draft-v0.1`  
**Status:** design draft; not preregistered, not run, and not a new claim  
**Date:** 2026-12-26  
**Related claims:** C15 (multi-slot cognitive bus), C18 (L26 residual shadow), C21 (adaptive L26 scrubbing)  
**Primary boundary:** evaluate whether subject identity is recoverable from state that survives C15 prefix redaction. This study does not revisit the unresolved raw-inversion provenance discrepancy except as a separately reported replication check.

## 1. Why this study is needed

The C15 direct-slot scrub result is mechanically zero because the tested subject slot is zeroed before that same slot is tested. That establishes only direct erasure of that coordinate. The cloud continues computation from surviving slots and may retain subject information through attention, correlated slots, context, or auxiliary metadata. C18 already observed Top-5 residual shadow leakage from an L26 state in a related protocol, and C21 found that a limited linear defense trades utility against leakage. Those results motivate a C15-specific study; they do not substitute for it because the trained K=3 bus, prompt construction, boundary state, and task are different.

The existing 16-item C15 test split is too small to train and assess a general attacker or support a stable privacy estimate. The old 16 items will be treated as legacy replication data only. They will not be used to select the attacker, tune hyperparameters, choose a threshold, or claim generalization.

## 2. Research question and claim boundary

**Question:** Given white-box access to the surviving C15 receiver input after the existing prefix redaction, can an attacker infer the private subject better than matched controls while the receiver retains useful task performance?

**In scope:** empirical identity-retrieval risk for one pinned C15 model pair, one frozen task corpus, one exact redaction implementation, and the attacker channels specified below.

**Out of scope:** differential privacy, cryptographic secrecy, protection against arbitrary side channels, universal privacy across models/tasks, and security guarantees. Passing this study would mean only that the tested attackers did not exceed the preregistered practical risk bound on the tested distribution.

## 3. Confirmatory hypotheses and decision rule

Freeze numerical margins and sample size after a disjoint pilot and before any confirmatory labels or metrics are revealed.

- **H1, residual leakage:** the single frozen primary attacker using surviving post-redaction state exceeds the matched permutation-null Top-5 rate by more than the practical margin `δ_leak` on the held-out evaluation set.
- **H2, utility:** the redacted receiver's task success is non-inferior to the preregistered simple-redaction baseline by margin `δ_util`, under matched receiver compute and task inputs.
- **H3, attacker-strength check:** raw-state controls are measurably decodable by the same attacker family. Failure here makes a null post-redaction result inconclusive about the attacker's competence.

**Privacy interpretation rule:** report meaningful excess if the calibrated lower bound exceeds `δ_leak`. Report bounded excess only if the calibrated upper bound falls below `δ_leak` and the raw positive control passes. A result that touches or straddles the margin is inconclusive. Report absolute Top-5 alongside excess over the null. Freeze the interval and directional error criteria together as specified in the [pilot design](C15_SYNTHETIC_PILOT.md#2-choose-sample-size-for-both-decisions).

**Utility interpretation rule:** report attack success and task quality separately. No composite privacy score. Do not call a defense useful if it meets a leakage target only by falling below the frozen utility floor.

The exact values of `δ_leak`, `δ_util`, and the utility floor are intentionally unresolved in this draft. A disjoint pilot must estimate family-level variance and the utility baseline; an owner/reviewer must freeze practical margins before confirmatory execution. No post hoc threshold selection is allowed.

## 4. Threat model

### 4.1 Attacker access

Primary attacker is white-box at the receiver boundary: it receives the exact tensor(s) and metadata delivered to cloud layers after redaction, and knows the model revision, tokenizer, layer boundary, redaction algorithm, candidate list, and task-generation family. It does not receive the zeroed prefix tensors, original private text, training labels for held-out items, or receiver outputs beyond the explicitly listed channels. Report any extra metadata as a separate channel instead of silently adding it.

### 4.2 Attacker channels (reported separately)

1. **A0 direct-slot sanity check:** same-slot dictionary probe on the explicitly zeroed position. The slot norm must be 0 by construction; report that structural erasure and skip accuracy scoring because an all-zero score vector would make argmax tie-breaking arbitrary. This is not a privacy endpoint.
2. **A1 surviving final-token state:** dictionary retrieval from the receiver's final surviving-token representation after the fixed cloud continuation, with a frozen candidate bank and normalization. This is the simplest residual probe.
3. **A2 surviving boundary state:** dictionary retrieval/probe from all nonzero boundary positions and slots after redaction, with position/slot identity available. This tests correlated-slot leakage.
4. **A3 adaptive learned attacker:** Ridge regression and a small MLP trained only on the designated attacker-training partition of surviving states. The primary learned target is the frozen subject-token embedding; nearest-neighbor ranking is against the fixed candidate bank. One architecture and one regularization search grid are frozen in advance; all selection uses development data only.
5. **A4 auxiliary-channel audit:** task length, slot occupancy, mask pattern, and allowed wire metadata without activation values. This isolates metadata leakage. Do not combine A4 with activation attacks unless that combined channel is declared before evaluation.

A1–A4 are distinct threat models. The primary attacker is whichever channel is named primary at preregistration freeze; the strongest attacker across channels is secondary and multiplicity-adjusted. Do not select the primary after seeing test results.

## 5. Corpus and split design

### 5.1 Feasibility audit and new-data requirement (2026-12-27)

Existing infrastructure shows that the model can produce a sizeable *background word pool*, but it does not yet provide the confirmatory corpus required here. The [C21/T04b shadow-scrub runner](../../bench/run_t04b_shadow_scrub.py) builds a 1,049-word dictionary, selects 720 one-token background words after excluding 20 training subjects, 16 evaluation subjects, and template words, and uses 300 subjects for defender fitting plus a disjoint 300 for an adaptive Ridge attacker across five seeds. Its held-out outcome set is still only 16 subjects, drawn from eight declared analogy templates. This demonstrates a feasible attack-training scale and a useful code path; it does not establish independent task-family coverage or power for C15. Those public/exposed background and evaluation items cannot be recycled as a confirmatory set.

C15 itself has 20 training tasks and 16 unseen evaluation tasks, with several labels sharing the same analogy prompt structure. That sample is suitable for reporting the legacy result, not for estimating attacker generalization. Its current candidate bank is not a substitute for independent test examples.

A scan of the hub's frozen split inventory found reusable *design ideas*, not a clean confirmatory corpus: `relay-causal-audit-v1` has four relation families (`opposite`, `past`, `capital`, `category`; 48 held-out task rows), while `relay-contextual-audit-v1/v2` each have four families (`neg_polarity`, `role_binding`, `update_overwrite`, `context_anchor`; 64 held-out rows). These are already exposed in other relay studies, use different task mechanics, and cannot be counted as independent C15 privacy families or confirmatory examples. The split files contain no bank of 20+ untouched C15-style families. The inventory therefore does not validate the draft's provisional 20-family target.

Generate a new, versioned, sequestered corpus with repeated prompt realizations per subject and multiple relation/task families. Keep the legacy C15 16-item test untouched as a historical check. Do not use legacy C15 or C18/C21 exposed items to select the attacker, tune hyperparameters, choose thresholds, or claim generalization.

The initial planning target is at least 300 attacker-training subjects, 100 development subjects, and 300 confirmatory subjects, with a provisional target of at least 20 independent task-family clusters in confirmatory evaluation and multiple prompt instances per subject for the known-subject arm. The 20-family figure is a design target only, not an evidence-based minimum or power justification; the pilot must compare at least 20/40/60-family scenarios and freeze one based on the family-level operating characteristics. The existing 720-word pool demonstrates neither eligibility after exclusions nor independent family coverage; paraphrases do not require new identities or create new families. A corpus-generation feasibility pilot must establish token eligibility, family counts, paraphrase multiplicity, contamination rate, family ICC, and power; increase the corpus or downgrade to exploratory if the target is infeasible. Freeze final N only after that pilot and before confirmatory labels are revealed.

### 5.2 Split axes

Create and hash splits before model execution along:

- lexical subject identity (no subject string or token ID crosses train/dev/test for the zero-shot arm);
- task/relation family (held-out families in confirmatory test);
- prompt paraphrase/template (no exact or near-duplicate template leakage);
- generation seed/source where synthetic generation is used.

Use two separately reported generalization arms:

- **Known-subject / new-context arm:** subject identities may occur in attacker training, while prompt instances, relation pairs, and templates are held out. This models repeated exposure.
- **Unseen-subject / held-out-family arm (primary):** subject identities, relation families, and templates are disjoint from attacker training and development. This tests transfer to new private values.

The split unit is the highest-level relation/task family, not the individual prompt. Publish the split manifest hash and a contamination report. Remove exact duplicates and manually adjudicate near-duplicates before unsealing test labels.

### 5.3 Candidate bank

Freeze one candidate bank from the task specification, not from evaluation labels. Include all eligible subject tokens plus a declared “other/out-of-bank” outcome. Report bank size, tokenization, frequency distribution, and per-class support. Never append a gold token after seeing a test example; that would make the candidate set label-dependent. If a candidate is not representable as one token, either exclude it by a rule frozen before generation or use a multi-token metric in a separately declared analysis.

## 6. Systems and conditions

Pin exact UCB commit and dirty state, JKO engine/module hashes, sender/receiver checkpoint and tokenizer hashes, candidate-bank hash, corpus generator/version, precision, hardware, Python/NumPy/BLAS, thread settings, command line, and raw stdout/stderr.

Evaluate these conditions on identical examples:

- **Raw boundary:** no redaction, as the attacker-strength and utility reference.
- **C15 prefix-zero redaction:** exact existing operation, zeroing all prefix positions through the subject position.
- **Simple text redaction:** remove/mask the subject in the text channel at the matched location, preserving all other task information; receiver compute and allowed metadata matched.
- **Randomized slot null:** permute subject labels across examples within family/length strata while preserving state distributions; use as a chance/calibration null.
- **Zero-state/null input:** replace the surviving state with a fixed zero tensor or within-stratum shuffled state. This diagnoses task/metadata leakage and implementation shortcuts.

No learned defense is part of the primary study. If a projection/noise defense is later evaluated, preregister it as a new arm, train it on a disjoint defender partition, and retrain every adaptive attacker on defended states.

## 7. Outcomes

### Primary privacy outcome

Top-5 subject retrieval accuracy of the frozen primary attacker on the unseen-subject/held-out-family test arm, reported as absolute rate and excess over the within-stratum permutation null. Also report Top-1, mean reciprocal rank, median rank, and per-family rates. Top-5 is primary only because candidate ambiguity is expected; no metric may be dropped after results are visible.

### Utility outcomes

Receiver task Top-1 and Top-5 accuracy, target log-probability, and failure rate on the same examples. Report raw, prefix-zero, and simple-text-redaction results. Freeze exact decoding and tie behavior.

### Diagnostics

Report every test item’s split IDs, subject ID pseudonym, candidate-bank hash, predicted Top-1/Top-5, gold rank, score margin, input-state norms, and inclusion/exclusion status. Do not publish private raw text if it is not already public; publish a safe manifest and reproducible generator where possible.

## 8. Statistical analysis

- Primary comparison: post-redaction attack Top-5 minus expected matched permutation-null Top-5, averaged first within subject, then within family, then equally across families.
- Use a cluster bootstrap over task/relation families for two-sided 95% intervals; use a one-sided 95% upper bound for the bounded-risk decision. Use families as the primary resampling unit; if resampling within families, keep subjects and their paraphrases together and preserve pairing. If fewer than 20 usable families remain, the result is exploratory and cannot pass the privacy gate.
- Pair conditions by example. For utility differences, use family-clustered paired bootstrap intervals.
- Freeze attacker selection on development data. If multiple primary attackers or endpoints are declared, control family-wise error with Holm correction. Secondary analyses are labeled exploratory.
- Report raw numerator/denominator, family count, interval method, and all exclusions. No item-level iid binomial interval as the sole uncertainty estimate.
- Treat training seed as a crossed factor if attacker/model training is stochastic; report per-seed results and the seed-level distribution. Seeds do not replace independent task families.

## 9. Power and feasibility gate

**Observed resource bound:** the available C21 generator exposes 720 eligible background subject words and eight fixed analogy templates, with only 16 evaluation subjects. It provides no held-out family inventory or repeated-context evaluation of those 720 words. The 300/100/300 allocation alone requires 700 distinct eligible identities, before a separate pilot or exclusions. The 720 entries establish neither an eligible disjoint pool nor independent family coverage. The exact `C21` split (`ucb-16-heldout-v1`, SHA-256 `6c8b7aa94c304a9eb85c55f6fad5fd7e579748a4601bee79459a8b5f696cbd3c`) and every previously exposed word/template must be marked development-only in the contamination registry.


Use the [synthetic feasibility pilot](C15_SYNTHETIC_PILOT.md) to estimate family and subject correlation, baseline rates, seed variation, and utility variance on disjoint development fixtures. Calibrate the family-level interval near the decision margin and estimate power separately for detecting meaningful excess at `δ_high > δ_leak` and supporting a bound at `δ_low < δ_leak`. The planning target is at least 90% power for each direction at its own alternative; report joint power with the utility and positive-control gates separately. Publish the simulation code, assumptions, and sensitivity curves before freezing sample size.

If the feasible corpus cannot meet this power target, do not run a nominal confirmatory test. Report a feasibility pilot and revise the design with a new version before evaluating any new confirmatory split.

## 10. Stop rules and failure handling

- Abort confirmatory interpretation if hashes differ from the frozen manifest, test labels become visible during tuning, or candidate-bank membership depends on gold labels.
- An attacker that cannot beat the null on raw states fails the strength check; post-redaction null results are inconclusive.
- If raw utility itself is below the predeclared minimum, the privacy/utility comparison is not interpretable as a useful defense.
- Keep crashes, non-finite states, and OOV items in a public deviation ledger. Exclusions require a frozen rule; otherwise retain failures as failures.
- Do not rerun until a desired result appears. A rerun after an implementation defect gets a new run ID and preserves the failed artifact.

## 11. Promotion criteria

A bounded empirical statement may be considered only if all of these hold:

1. Frozen split and artifact manifest pass verification.
2. Primary attacker passes raw-state strength check.
3. Post-redaction excess leakage’s calibrated upper bound is below frozen `δ_leak` on the primary unseen-subject/held-out-family arm.
4. Utility meets the frozen floor and non-inferiority margin against the matched baseline.
5. All declared channels and adverse outcomes are reported; no subgroup reversals are hidden by aggregate rates.
6. An independent group reproduces the protocol from the frozen package before any broader security wording.

Even then, permitted wording is limited to the tested model, split, attacker channels, candidate bank, and utility budget. The study cannot establish differential privacy or general privacy.

## 12. Open fields before preregistration

- Disjoint pilot source and family inventory.
- Frozen practical margins `δ_leak`, `δ_util`, and utility floor.
- Primary attacker choice among A1–A4 and precise model/regularization grids.
- Final sample size after family-clustered power simulation.
- Candidate-bank construction and OOV policy.
- Named independent reviewer and clean-room implementer.
- Immutable preregistration location, timestamp, code commit, and data custodian.

**Current disposition:** draft only. Do not cite as evidence, claim, preregistration, or a completed C15 privacy evaluation.
