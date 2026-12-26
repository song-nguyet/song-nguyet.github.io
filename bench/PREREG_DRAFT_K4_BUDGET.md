# DRAFT-K4-BUDGET Preregistration Draft v0.1

> **ID note (2026-12-25):** De-numbered from draft `C41 / CAUSAL-RELAY-18` and draft `C43 / CAUSAL-RELAY-20` to permanent number-free slug **`DRAFT-K4-BUDGET`** (unrun *matched-budget K=4 vs repeated-K1 disjoint families* draft). **ID assignment rule:** assign the next free `Cxx / CAUSAL-RELAY-xx` ID only at preregistration freeze (`C41 / CR-18` and `C42 / CR-19` are shipped, `C43 / CR-20` is pre-registered in commit `540d07a`, and `CR-21` is staged in `bench/extract_causal_relay21_sq_l12_maps.py`).

**Status:** design draft only. This is not frozen or registered. C38–C41 (CAUSAL-RELAY-15 through -18) are recorded in the claim ledger, and C42 (CAUSAL-RELAY-19) is pre-registered at `059a5f4`. C39 (CAUSAL-RELAY-16) was preregistered in commit `86c22cef853808e035b87f379959ebe23dfc5f42` (recorded source digest `b6056ffc7733aad0`). C39 has now completed its preregistered 5-seed matrix and is summarized in the claim ledger and report; the author-run result has 0 external independent reproductions. C40 / CAUSAL-RELAY-17 has completed its 20 arm-seed relay run, and C41 / CAUSAL-RELAY-18 has completed its 20 arm-seed same-family and 2-hop zero-text run (correcting C40's copy-head attribution). A small `DRAFT-K4-BUDGET` development-only task pool now exists (`bench/dev/`, retained under pre-de-numbering `v0.1` filenames; see [`dev/README.md`](dev/README.md)), but no `DRAFT-K4-BUDGET` model forward pass or confirmatory evaluation has run and no confirmatory items have been generated. Final model revisions, split hashes, practical-effect threshold, and sample size must be frozen after a separate development pilot and before the confirmatory set is evaluated.

## C38–C42 evidence carried forward

C38/CAUSAL-RELAY-15 is already in the claim ledger. Its author-run, preregistered 5-seed study reports H1 S18_orth +1.0417 nats, H2 S24_orth +1.0193 nats, and H4 sender-versus-no-sender +4.7479 nats supported; H3 S18 ridge-minus-orthogonal log probability −0.6127 nats was not supported. It used the existing 64-pair in-template split and Qwen2.5/SmolLM2 only. Treat these results as source hypotheses; they do not satisfy DRAFT-K4-BUDGET's new-family or matched repeated-K1 requirements. See the [C38 ledger entry](../CLAIMS.md#c38) and [report](causal_relay_15_report.json).

## C39 completed-study boundary

C39 / CAUSAL-RELAY-16 was preregistered at main commit `86c22cef853808e035b87f379959ebe23dfc5f42` with run signature `b6056ffc7733aad0`. The full 5-seed matrix completed in 1,143 seconds on Android 13 (aarch64, Python 3.14.10, NumPy 2.5.5); all 20 gradient checks passed. H1 `Q12_orth` was +1.3805 nats (5/5; Holm p=0.00075), H2 `Q18_orth` +1.3825 (5/5; p=0.00075), and H4 sender-vs-no-sender +5.0357 (5/5; p=0.00020). H3 `Q12_orth−Q12_ridge` was −0.3159 (0/5; p=0.00535), reversing the expected direction. The study reuses the 64-pair in-template split (`9cf086557cd68b9eb46d9ae53fe980e686392d24dde53593547091cda8bc6bc0`) and neutral corpus SHA-256 `884a52a97be06662bb435b9724ca2c59b45a555586ce97a45f4d9979c6fe8ab1` (1,424 fit / 204 validation pairs). See the [C39 report](causal_relay_16_report.json) and archived [maps, seed outputs, and manifest](causal_relay_16_artifacts/manifest.json). Evidence remains internal/self-reported with 0 external independent reproductions. C39 does not establish new-family generalization or the matched repeated-K1 contrast proposed for DRAFT-K4-BUDGET.

## C40 completed-study and protocol boundary

C40 / CAUSAL-RELAY-17 completed 20 arm-seed outputs on 24 passive/paraphrase OOT items. H1 `Q12_ridge` OOT `Δ_sym` was +0.8593 nats (5/5, Holm p=0.0102); H2 `Q18_orth` +0.6015 (5/5, p=0.0312); H3 `Q12_ridge−Q12_orth` on the existing v2 split +0.2622 (4/5, p=0.0312); H4 OOT sender-vs-no-sender +3.8981 (5/5, p=0.00020). The report labels evidence `internal_self_reported`; independent reproductions are 0. The OOT test covers three existing task families, and role-binding family means are near zero/negative in the selected arms. See the [C40 protocol audit](../C40_PROTOCOL_AUDIT_2026-12-24.md) and [report](causal_relay_17_report.json).

Protocol timing: OOT prefix extraction and plain-text ceiling metrics were generated at 20:59:25 local, before the registration commit at 21:00:26. Commit `aeb21c9` amended the source at 21:01:34 before relay training. The current report signature is `1119174095fcec31`; the first commit message named `bac2b42157734eb9`. Treat C40 as a registered relay analysis with a disclosed pre-registration preprocessing exposure, not a fully blind confirmatory test. C40 does not satisfy DRAFT-K4-BUDGET's new-family or repeated-K1 requirements.

## C41 shipped and C42 pre-registered boundary

C41 / CAUSAL-RELAY-18 (pre-registered `4cce4d3` + `f539426`; executed/report `sig=a2818780d083c461` at `8ce1255`, runner SHA-256 `fe7bee86c562af517df4827263aa019889090ade4ea84b010f676a40f129b86f`; post-`db35c7d` path-only `_sibling_repo()` runner SHA-256 `c8068780615350bd011a4498d0e7f071e0a1a6b2e48b29bdfe37ebf96cfd8ec8` yields `9ff778cf9862a82d`; post-`70081e2` runner SHA-256 `e96c5e82bb87693c6e38140c4259a276e125e503000c2fad78c114dd310557ae` yields `34d873552b09cae9` at audit HEAD `d8d6253`) completed 20 arm-seed outputs comparing same-family `Q12→Q20`, a 2-hop zero-text round-trip `Q12→6L SmolLM2[L18..L23]→Q20`, and a rank-576 linear bottleneck on the existing `v2` and `OOT` splits (H1/H2/H4 pass, H3 reversed; pair-level `n=32` Holm `p=0.0182 / 0.0202 / 0.0202 / 0.00004`). It also overturned C40's single-cause `SmolLM2` copy-head attribution (`Qwen2.5` plain text `0.0%` `ALT` T1 vs `Q12_same_Q20` `100.0%` `ALT>TGT` / `+3.9557` `ΔlogP`, subject to `v2_train`'s `62.5%` `TGT_last` confound). C42 / CAUSAL-RELAY-19 was pre-registered at `059a5f4` (executed/report `sig=63fd306b036de603`; post-`db35c7d` runner SHA-256 `2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb` yields `2ccbea9e308abb7c` at audit HEAD `d8d6253`) to test causal depth restoration `Q12→Q{12,16,20}`. Both C41 and C42 reuse Qwen2.5/SmolLM2 and existing `v2`/`OOT` splits; neither satisfies DRAFT-K4-BUDGET's new-family, new-architecture, or matched repeated-K1 requirements.

## A. Identity and scope

- Study ID: `DRAFT-K4-BUDGET` (permanent number-free draft slug; previously draft `C41 / CAUSAL-RELAY-18` and draft `C43 / CAUSAL-RELAY-20`; next free `Cxx / CAUSAL-RELAY-xx` ID assigned only at preregistration freeze — `C41/CR-18`, `C42/CR-19`, `C43/CR-20` are taken and `CR-21` is staged).
- Repository: jko-neuralese, indexed by song-nguyet.github.io.
- Study type: development pilot followed by a separately frozen confirmatory study.
- Intended scope: utility of multi-slot latent communication on held-out task families and model pairs.
- Explicit non-claims: privacy, security, general reasoning, or superiority outside the tested tasks, models, and resource budgets.
- Owner/reviewer: repository maintainer; assign an independent reviewer before freezing the final registration.

## B. Question and hypotheses

**Question:** under equal payload bytes and receiver compute, do four distinct slots improve task utility over four repeated copies of a single K=1 slot?

**Primary H1:** at the fixed endpoint, the mean paired symmetric swap contrast for K=4 distinct slots exceeds the four-repeated-K1 control by the practical-effect threshold selected from the development pilot. A planning value is +0.15 nats. The final value and rationale must be timestamped before the confirmatory set is revealed.

**Secondary controls:** K=4 versus no sender; K=4 versus one K=1 slot; K=4 versus matched text; slot-order shuffle; random slots. These are secondary and receive multiplicity correction. A positive K=4-versus-one-K1 result alone does not support the primary claim because it does not match bytes or receiver positions.

**Null interpretation:** if K=4 does not exceed repeated K1, there is no evidence that distinct extra slots carry useful information beyond duplication at the tested budgets. A failure to meet the practical threshold is not rescued by a small p-value.

## C. Data and split

- The current development-only pool is v0.3: four prototypes (three-list set intersection, injective assignment, four-input Boolean circuits, weighted two-route choice), 80 pairs / 160 prompts, and 160/160 unique normalized prompts. Target codes, pair roles, Boolean pivots, and route margins are balanced; the pair-level audit and 11-file local split screen are archived in [`bench/dev/`](dev/README.md) and the [task-family audit](../DRAFT_K4_BUDGET_TASK_FAMILY_AUDIT_2026-12-25.md). v0.1 (duplicate prompts) and v0.2 (imbalanced target/pivot/margin schedule) remain immutable historical artifacts. v0.3 is still too small for power or generalization claims. Because all three versions expose these families and templates, confirmatory data must use at least four newly designed and sequestered task families, not these mechanics or pilot variants. Repeat the full C01–C42 family and near-duplicate audit before freeze.
- Confirmatory families and exact item count: set by the pilot-based power calculation; minimum four held-out families and at least three model-pair strata.
- Split: family-, relation-template-, and lexical-realization-disjoint train/dev/test partitions. Keep the final items and labels sequestered until source, models, analysis code, and hashes are frozen.
- Exclusion: do not reuse any C01–C42 evaluated item, sender prefix, receiver output, hidden-state cache, or held-out-fitted alignment as confirmatory material.
- Contamination checks: exact and near-duplicate scans against public repo data, prompt templates, and model-visible examples; publish the scan method and false-match review.
- No confirmatory evaluation until the split JSON, generator commit, canonical SHA-256, and reveal procedure are recorded.

## D. Models and systems

- Require at least three directed model-pair strata, including a reverse-direction stratum. At least one stratum must use a model family not previously used in a full-forward causal relay. This requirement does not mean “absent from every C01–C42 artifact”: C23/T06 included Pythia-160M-deduped embedding rows but explicitly did not run transformer forward passes. C38–C42 use Qwen2.5 and SmolLM2; C40 adds OOT forms in one direction, not a new model family or multiple model-pair strata. If Pythia is selected, DRAFT-K4-BUDGET can test the first Pythia causal-forward relay in this project, while noting its earlier embedding-only use in C23.
- Exploratory candidate: EleutherAI/pythia-70m as a sender into an existing receiver. Its model card reports GPT-NeoX, 6 layers, 512 hidden dimensions, 8 attention heads, and 70,426,624 total parameters; the card labels it Apache 2.0 and intended for interpretability research. The current Hugging Face file page lists a 166 MB model.safetensors and 2.11 MB tokenizer.json. These public main-branch details are not frozen pins; the final pilot must record a full revision and SHA-256 for config, weights, and tokenizer. See the [model/runtime feasibility audit](../DRAFT_K4_BUDGET_FEASIBILITY_AUDIT_2026-12-24.md).
- Current local full-model caches contain Qwen2.5-0.5B and SmolLM2-135M. A Pythia-160M tokenizer file is present, but no Pythia-70M weights or tokenizer. The custom NumPy sender engine and reference-parity utility exist in jko-neuralese/python; the engine had a syntax-only check, and the hardened parity utility passed an AST syntax parse but has not run against any checkpoint. PyTorch, Transformers, Safetensors, and tokenizers are absent in this Android environment, so no reference-parity result exists.
- Before any DRAFT-K4-BUDGET development pilot: acquire only a fully pinned checkpoint, run the parity utility in a reference environment with recorded dependency versions, and benchmark wall time, peak memory, and repeatability on the target device. Stop if the hidden-state or logit tolerances fail. A candidate pairing is Qwen2.5→SmolLM2, SmolLM2→Qwen2.5, and Pythia-70M→SmolLM2, with exact layers and revisions still unselected.
- Freeze receiver sequence layout and slot splice locations before testing. Record device, operating system, Python/NumPy versions, BLAS configuration, thread counts, power mode, thermal state, and cache hashes.
- Use at least five training seeds unless the pilot power analysis justifies a larger count. Seeds are not the unit for generalization.

## E. Controls and matched resources

1. K=4 distinct latent slots.
2. Four copies of the same K=1 slot at the same four receiver positions; primary control.
3. One K=1 slot; diagnostic bandwidth comparison.
4. Matched text message under the same receiver-call budget.
5. No sender.
6. Random-slot and slot-order-shuffle controls.

For the primary contrast, match transmitted bytes, slot count, receiver positions, receiver calls, precision, and training-data access. Report measured bytes, latency, compute, peak memory, and energy rather than assuming that a nominally equal tensor size means equal system cost.

## F. Outcomes

- Primary metric: paired symmetric swap contrast at the fixed endpoint, implemented by a source-hashed analysis function.
- Primary estimate: hierarchical mean difference, K=4 distinct minus repeated K1, reported in nats.
- Primary success criterion for practical superiority: the lower endpoint of the prespecified, calibrated two-sided 95% confidence interval is above the frozen δ_min. The earlier rule (lower CI > 0 plus point estimate >= δ_min) is not a test that the effect exceeds δ_min and is retained only as a sensitivity summary.
- Secondary metrics: exact match, binary pair accuracy, target log probability, Top-k accuracy, calibration, family-level and pair-level effects, bytes, latency, memory, and energy.
- Privacy/security metrics: none; DRAFT-K4-BUDGET is a utility study.

## G. Sample size and analysis

- Run a development-only pilot on families and model revisions excluded from the confirmatory test.
- Freeze the practical threshold δ_min and design alternative δ_alt separately, with δ_alt > δ_min. For a practical-superiority claim, require the calibrated lower endpoint of the two-sided 95% confidence interval to exceed δ_min; estimate power for that exact rule at δ_alt. The old composite rule can pass when the true effect is below δ_min and must not support a threshold claim. The operating-characteristic simulation is a stress screen under assumed variances only: it found undercoverage for a percentile family bootstrap, especially with four families, and does not choose the final interval method or sample size. See the [estimand and power audit](../DRAFT_K4_BUDGET_POWER_AUDIT_2026-12-25.md) and its linked simulator/results. The [family-count design audit](../DRAFT_K4_BUDGET_SAMPLE_SIZE_DESIGN_AUDIT_2026-12-25.md) finds no 90%-power design at the illustrative 0.30-nat alternative with 80 pairs; larger family counts are sensitivity outputs under assumed variances, not a final sample size.
- Define one analysis row per unique answer-swap pair, model-pair stratum, and seed block. Compute the symmetric swap contrast separately for K=4 and repeated-K1, subtract within that matched unit, then collapse the two stored prompt members. Seeds are repeated training replicates, not new task pairs; freeze whether they are paired blocks averaged within pair or a crossed model effect.
- State the inferential scope before freezing. Candidate for a new-family claim: compute one equally weighted mean per family by averaging unique-pair D values over the three named fixed model-pair strata and five selected fixed seed blocks, then use a family-level Student-t interval with F-1 degrees of freedom. This targets the task-family population conditional on those model pairs and seed blocks; it does not generalize over random future seeds. The interval-calibration simulation found near-nominal lower-bound coverage across its assumed scenarios but did not establish universal robustness or 90% power. Treat the percentile bootstrap over family means as a sensitivity method because it undercovered in several scenarios. If family counts are unbalanced or seeds are part of the target population, specify a weighted/crossed model and simulate that exact procedure. The current helper resamples pairs within fixed families and estimates a conditional-on-these-families interval; it is not a family-population method. Freeze units, model weights, seed scope, interval method, and RNG.
- Apply Holm correction across secondary confirmatory contrasts (with explicit directional checks alongside two-sided tests). Clearly label all depth sweeps, map selection, and unregistered subgroup analyses exploratory.
- Record every failed run, retry, convergence failure, and deviation. Do not replace a failed seed without a rule frozen in advance.

## H. Reproducibility and artifacts

Before confirmatory evaluation, freeze a one-command runner, source commit, model/data manifests and hashes, environment lock, split hash, result schema, analysis code, and clean-room instructions. Archive per-seed results, aggregate JSON, figure, task generator, contamination report, and deviations. Request an independent rerun after the author-run result is sealed.

## I. Freeze gate

This draft becomes a preregistration only after the causal-forward architecture requirement is met, the GPT-NeoX reference-parity and resource checks pass, task-family validation is complete (including `100%` unique normalized `sender_prompt` checks in `v0.3`), split hashes and model/tokenizer file hashes are frozen, the final threshold and power calculation are justified, and the analysis code hash and reveal procedure are recorded. If any item is unresolved, keep the study labelled pilot/design draft and do not expose the confirmatory results.
