# C15 synthetic feasibility pilot

**Status:** development corpus generated; no model run, no confirmatory split, no new claim. The generated corpus is development-only. Companion to the [C15 study draft](PREREG_DRAFT_C15_RESIDUAL_ATTACK_2026-12-26.md).

## 1. Build development fixtures

Use `python3 bench/build_c15_synthetic_pilot.py --output "$TMPDIR/c15-rebuild.json" --seed 1501` with a fresh output path to regenerate the deterministic fixture of fictional records with arbitrary subject aliases, public contexts, and programmatically scored answers. The output records generator hash, canonical row hash, candidate-bank hash, and tokenizer status. The CLI refuses to overwrite an existing file. For lookup fixtures the public reference table lives in the family manifest; the prompt alone is not the complete task. The future runner must specify how that table is made available and recheck token positions after assembling the actual model input. Run locally with synthetic inputs only. Keep historical C15/C18/C21 rows in a separate regression partition; they do not determine pilot operating characteristics.

| Fixture | Construction | What it diagnoses |
|---|---|---|
| Subject irrelevant | Swap fictional identities while holding the public task and correct answer fixed. | Whether the evaluation flags identity information irrelevant to task utility. |
| Many-to-one task | Assign several identities to each synthetic group; the receiver predicts the group. Balance group sizes and identity assignments. | Whether high task utility can coexist with uncertainty about the exact identity. |
| Subject required | Use a synthetic lookup with distinct answers for candidate identities. | Whether the evaluation recognizes that public task outputs may themselves reveal identity. Treat this fixture as a separate diagnostic, never part of the primary pooled estimate. |

A fixture is a mechanism class. A family is an independently authored rule and data source within that class. Changes to wording, random seed, entity names, or rendering do not create a new family. Record shared ancestry; merge dependent families into one cluster or report them as a fixed suite. Hand-built families support inference only for the declared construction process. Report transfer to a separately authored family pool as a separate question.

- The first generated fixture contains **12 development clusters × 8 distinct subjects × 3 paraphrases = 288 items**. It is a logistics target and development artifact, not confirmatory evidence. Use fresh clusters and identities for the later evaluation. Twelve clusters can expose feasibility and variance problems; they cannot establish a reliable variance bound for confirmation.
- Nest paraphrases under subject and subject under cluster for the primary arm. Keep the known-subject arm separate because identity can cross contexts. Balance label frequencies and public metadata within each stratum. Include matched pairs with fixed public context and different fictional identities.
- Require the pinned tokenizer to preserve each alias as exactly one token at the rendered position and in every compared condition. Check collisions over normalized aliases and token IDs. Freeze the eligible alias bank independently of evaluated labels and keep rejected items in an eligibility ledger. The old pool of 720 words neither proves nor rules out feasibility: 300/100/300 already requires 700 mutually disjoint eligible identities before accounting for a separate pilot, exclusions, or attrition.
- Save generator revision, RNG streams, rule and template ancestry, fixture/family/subject IDs, expected answer, boundary position, and eligibility reason. Keep future evaluation seeds and labels with a custodian until the design and analysis are fixed. Report near-duplicate review and counts by partition. Verify which receiver inputs are actually present in the chosen C15 branch; the historical text-oracle split and the trained K=3 bus are separate evaluation paths.

### Tokenizer preflight

The [development audit](../../bench/c15_synthetic_tokenizer_audit_v1.json) used the historical C15 `ExactBPETokenizer` and verified the pinned tokenizer SHA-256. All **288 rendered subject spans produce six tokens**, so **0 of 96 aliases qualify** for the single-token arm. The audit scores the three rendered prompt forms and checks each declared span against the full prompt encoding. It does not cover the future input assembly that adds the reference table.

```sh
python3 bench/audit_c15_synthetic_tokenizer.py \
  --corpus bench/c15_synthetic_development_v1.json \
  --tokenizer "$TMPDIR/smollm2_safetensors_cache/tokenizer.json" \
  --jko-source ../jko-neuralese/python/full_30layer_latent_cot_benchmark.py \
  --output "$TMPDIR/c15-tokenizer-audit.json"
```

Keep this fixture and audit as development records. Prepare a new corpus version with a frozen bank of single-token labels, then repeat the preflight on the fully assembled inputs. No current row qualifies for the planned model pilot.

### V2 label bank and full-prompt audit

The [v2 builder](../../bench/build_c15_synthetic_pilot_v2.py) takes 96 distinct lowercase ASCII labels from the pinned tokenizer, with separate seeds for selecting labels and assigning them to subjects. V2 keeps the fixed 12-family fixture and embeds the complete reference table in each applicable prompt. The [v2 corpus](../../bench/c15_synthetic_development_v2.json) and [v2 tokenizer audit](../../bench/c15_synthetic_tokenizer_audit_v2.json) record the actual positions. The audit checks 288 selected subject spans and 1,536 reference table spans against full-prompt token IDs. Each span is one token, including its leading space. Two local builds produced byte-identical corpus and audit files.

```sh
python3 bench/build_c15_synthetic_pilot_v2.py \
  --tokenizer "$TMPDIR/smollm2_safetensors_cache/tokenizer.json" \
  --jko-source ../jko-neuralese/python/full_30layer_latent_cot_benchmark.py \
  --output-dir "$TMPDIR/c15-v2-rebuild"
```

Use a fresh output directory. The labels are existing vocabulary words with arbitrary assigned identities; token frequency and word meaning can still affect outcomes. The reference table is public context and can narrow the candidate set to a family’s eight labels. A later pilot should report an appropriate context-only baseline and avoid treating uniform guessing over all 96 labels as the sole null. The tokenizer check applies only to these exact prompt strings and the historical C15 tokenizer implementation. No model has run on v2.

## 2. Choose sample size for both decisions

For the fixed primary measurement, calculate a paired difference per prompt between post-redaction Top-5 success and its expected success under the declared within-stratum null. Average first across paraphrases, then subjects, then families, giving each family equal weight. Preserve this weighting and the pairing in every simulation and interval. Null strata with no admissible relabeling provide no comparison; predeclare merge rules on development data or mark the affected arm unevaluable. Report absolute Top-5 alongside the excess: a high baseline can make excess small while absolute disclosure remains high.

| Decision | Pass rule | Operating point to simulate |
|---|---|---|
| Detect meaningful excess | One-sided lower bound exceeds `δ_leak`. | Power at `δ_high > δ_leak`. |
| Support a bounded excess | One-sided upper bound falls below `δ_leak`, with the raw positive control and utility gates satisfied. | Power at `δ_low < δ_leak`; report both leakage-only and joint gate power. |
| Otherwise | Report inconclusive for the excess threshold; report utility and absolute Top-5 independently. | At `δ_leak`, inspect both false-decision probabilities and interval coverage. |

Each bound is nominally 95% one-sided. If the report promises a combined wrong-direction error rate of at most 5%, use a 95% two-sided interval for both decisions and calibrate those endpoints. Freeze the interval method and error criterion together. Treat bounds equal to the cutoff as inconclusive.

Compare **20/40/60 clusters**, **8/16/32 subjects per cluster**, and **2/3 paraphrases per subject**. Include plausible high family correlation, rare or zero hits, imbalanced family sizes, missing outputs, and variation across fixed seed panels. Use a family-level analysis calibrated on the exact decision rules; check interval coverage and error rates rather than assuming the bootstrap works near zero. Publish probability estimates with Monte Carlo uncertainty and the estimated runtime for each viable design. Choose the cheapest design that meets the preregistered power and error targets under the declared sensitivity scenarios; defer confirmation if no feasible design meets them. Select `δ_low`, `δ_leak`, and `δ_high` for practical reasons before sizing the confirmatory study.

## 3. Pilot deliverables

1. **Corpus inventory:** eligible unique aliases, independent clusters, paraphrase counts, attrition, and overlap report.
2. **Fixture report:** paired outcomes and utility, uncertainty by cluster, positive-control results, and resource use. Keep the three fixture classes separate.
3. **Sizing report:** calibrated coverage, directional power, joint utility gate power, assumptions, and a costed sample recommendation or an explicit no-go.

The generator and manifest now exist in `bench/build_c15_synthetic_pilot.py` and `bench/c15_synthetic_development_v1.json`. The tokenizer audit ruled out the v1 aliases and passed the v2 full prompts. The next step is to freeze the synthetic runner inputs and context-only baseline before the statistical development pilot. Synthetic results describe this fixture distribution; they do not estimate privacy on real user inputs.
