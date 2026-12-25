# DRAFT-K4-BUDGET Estimand and Power Audit (2026-12-25)

**Status:** planning audit only. It consumes no model outputs and does not choose the final practical-effect threshold, sample size, or confirmatory families. The current v0.3 pool is exposed development material and has not had a model forward pass.

## Main finding

The draft's primary decision rule currently combines a two-sided 95% confidence interval whose lower bound must exceed zero with a point estimate at or above the planning threshold of `0.15` nats. The sample-size sentence asks for 90% power “for the frozen minimum effect.” Those statements do not define the same power target.

If the true mean equals the point-estimate threshold, the probability that the estimate reaches that threshold is at most 0.50 under a symmetric sampling distribution, at every sample size. Therefore, the joint decision rule cannot have 90% power at a true effect of exactly `0.15` nats. The design must specify an alternative above the threshold and calculate power for the complete decision rule, or change the success rule so the confidence bound itself must exceed the practical threshold.

No data-based power estimate exists yet. The sensitivity tables below show how required pair count changes under explicit, unverified assumptions; they are not a final sample-size recommendation.

## Estimand and independent unit

For each unique answer-swap pair `p`, family `f`, named directed model-pair stratum `m`, seed block `s`, and arm `a`, define the arm's symmetric contrast as in [`symmetric_swap_contrast`](bench/causal_relay_stats.py):

\[
\Delta^{(a)}_{fmps}=\tfrac12\{[L_i(y_i;c_i)-L_i(y_i;c_p)]+[L_p(y_p;c_p)-L_p(y_p;c_i)]\}.
\]

The primary within-pair treatment difference is

\[
D_{fmps}=\Delta^{(K4\ distinct)}_{fmps}-\Delta^{(4\ repeated\ K1)}_{fmps}.
\]

Count each answer-swap pair once. Compute each arm's symmetric contrast before subtracting arms; validate that the two stored prompt-member values agree, then collapse them. A seed is a repeated training replicate, not a new task pair. The frozen analysis must say whether it averages matched seed blocks within each pair or fits seed as a crossed random effect; it must not multiply the apparent item count by the number of seeds.

With equal cell weights, a conditional estimand for the selected families and model-pair strata is

\[
\theta_{cond}=\frac{1}{F M}\sum_{f=1}^{F}\sum_{m=1}^{M}\bar D_{fm},
\]

where `\bar D_fm` averages unique swap pairs and matched seed blocks within that family/model-pair cell. If cell sizes differ, freeze these equal weights explicitly instead of letting the largest family or model stratum dominate. Three named model-pair strata support a result about those selected pairs; they do not by themselves define a sampled population of model pairs.

## Power sensitivity

For the sensitivity table, first average each unique pair's `D_fmps` over matched seeds and then equally average across the named model-pair strata, producing one aggregate `D_fp` per unique task pair. The table treats these pair aggregates as independent and uses their assumed marginal SD `σ_D`; it ignores residual dependence from shared family/model/seed factors. Under an IID normal approximation with known `σ_D`, a two-sided 5% test has approximately 90% power when the mean is `0.15` nats above the null boundary at

\[
n\approx\left(\frac{(z_{.975}+z_{.90})\sigma_D}{0.15}\right)^2
=\left(\frac{3.242\,\sigma_D}{0.15}\right)^2.
\]

The same count applies to 90% power for a 95% lower confidence bound to exceed `0.15` when the true mean is `0.30` nats. The current composite rule is less demanding at that `0.30` scenario because its confidence bound only has to exceed zero; its second column below is solved directly from that joint rule. All counts use a normal approximation, assume independent pairs and known SD, and omit family, model-pair, and seed variation.

| SD across unique-pair aggregates (nats) | Pairs for 90% power: lower CI > 0 at true mean .15, or lower CI > .15 at true mean .30 | Pairs for 90% power under current joint rule at true mean .30 |
|---:|---:|---:|
| 0.20 | 19 | 5 |
| 0.30 | 43 | 11 |
| 0.40 | 75 | 19 |
| 0.50 | 117 | 30 |
| 0.60 | 169 | 43 |
| 0.80 | 299 | 75 |
| 1.00 | 467 | 117 |

The `0.30` alternative is twice the planning threshold and is only an illustrative scenario. Small counts in the current-rule column will increase under finite-sample t or bootstrap procedures. No SD in this table is estimated from the development pool or previous relay studies.

## Family clustering and bootstrap scope

The current v0.3 pool has 80 pairs in four families, with only four validation pairs per family. It cannot provide a reliable estimate of between-family variance or power for a new-family claim.

For scale only, the equal-cluster design-effect approximation is `DE = 1 + (m - 1) ICC`, where `m` is mean pairs per family. This is a one-level approximation, not a fitted model for the crossed family-by-model-pair-by-seed design. If 80 pairs were distributed equally, the effective pair-count sensitivities would be:

| Families | Mean pairs/family | ICC .00 | ICC .05 | ICC .10 | ICC .20 |
|---:|---:|---:|---:|---:|---:|
| 4 | 20.0 | 80.0 | 41.0 | 27.6 | 16.7 |
| 8 | 10.0 | 80.0 | 55.2 | 42.1 | 28.6 |
| 12 | 6.7 | 80.0 | 62.3 | 51.1 | 37.5 |
| 16 | 5.0 | 80.0 | 66.7 | 57.1 | 44.4 |

The ICC values are assumptions, not estimates. Adding rows inside the same family cannot replace independent family clusters; adding families at fixed total pair count reduces the average cluster size and the design effect.

The current `pair_level_summary` helper collapses symmetric prompt pairs and resamples pair values separately within each named family while keeping family counts fixed. That estimates uncertainty conditional on those selected families; it does not resample families and does not support a family-superpopulation claim. A hierarchical bootstrap must resample families at its top level and pairs within selected families. With only four family clusters, that top-level bootstrap is itself unstable. The draft should either condition claims on the named family set or increase the number of independent family clusters and simulate the exact procedure before freeze. Clustered-data power depends on the correlation and cluster structure, not only the number of rows ([Hemming et al., 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC2802347/)); hierarchical resampling has to follow the actual sampling hierarchy ([Saravanan et al., 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7906290/)). Few-cluster methods can have poor finite-sample behavior, with no universal cutoff that repairs a four-cluster design ([Cameron & Miller, 2015](https://www.econ.ucdavis.edu/faculty/cameron/research/Cameron_Miller_JHR_2014_July_09.pdf); [cluster-bootstrap simulation study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5965657/)).

The existing pair sign-flip helper flips signs of collapsed pair differences. Because the evaluation does not randomly assign K4 versus repeated-K1 labels to pairs, this is not automatically design-based randomization inference; it relies on a symmetric-null assumption. State that assumption and use the exact planned family-aware interval as the primary uncertainty method. Treat sign-flip as a sensitivity analysis unless the randomization basis is made explicit.

## Freeze-gate recommendations

1. Freeze `δ_min` as a practically meaningful effect and separately name the design alternative `δ_alt` used for power. For a claim that the mean exceeds `δ_min`, prefer a lower confidence bound above `δ_min`; if retaining the current composite criterion, simulate the joint probability of both required conditions at `δ_alt > δ_min`.
2. Use a development pilot on families and model revisions disjoint from confirmation to estimate pair, family, model-pair, seed, and interaction variance. The current 16 training plus 4 validation pairs per family are not enough to settle those components.
3. Run Monte Carlo operating-characteristic simulations using the exact planned contrast, family/model weighting, missing-run rules, seed handling, confidence interval, and decision rule. Include plausible family ICC, unequal family sizes, model-pair interactions, and seed variance. Freeze the simulation code and show both Type-I error and joint power; require at least 90% joint power at the named alternative.
4. Treat “at least four families” as a coverage floor only. Four fixed families may support a conditional result over those families, but not a stable bootstrap claim over a broad family population. Choose a larger family count from pilot variance and simulations; there is no universal minimum independent of the design.
5. Keep the three model-pair strata as named fixed strata unless more independent model pairs are sampled. Report stratum estimates and the overall equal-weight estimate; do not let repeated seeds stand in for more model-pair strata.

## Decision-rule validity and operating-characteristic simulation

The composite rule “lower 95% CI > 0” plus “point estimate >= δ_min” is not a test of practical superiority (θ > δ_min). In the simulation below it declares success in 19.4%–26.6% of runs when the population effect is only 0.10 nats and δ_min = 0.15; it also passes in 27.4%–52.0% at the boundary θ = δ_min, depending on family count and variance profile. The point-estimate condition is capped at 50% at the boundary under a symmetric estimator. Retain that composite rule only as a sensitivity description, not as evidence that the effect exceeds δ_min.

A planning-only Monte Carlo simulation evaluated 24 cells: two assumed variance profiles; 4, 8, or 16 families; 80 total unique pairs (20, 10, or 5 pairs/family); three equally weighted fixed model-pair strata; five crossed training-seed blocks; and population means 0, 0.10, 0.15, and 0.30 nats. It used 500 Monte Carlo datasets per cell and 299 ordinary-percentile bootstrap draws per interval. The hierarchical procedure resamples families, then unique pairs within sampled families, plus global seed blocks; the three model-pair strata remain fixed. Its two-sided 95% interval lower endpoint is the 2.5th bootstrap percentile.

| Families (pairs/family) | Composite success at true μ=.10 | lower CI > δ_min rate at boundary μ=.15 | lower CI > δ_min power at μ=.30 | Lower-bound coverage at μ=.15 |
|---:|---:|---:|---:|---:|
| 4 (20) | 19.6%–24.0% | 8.2% | 27.2%–42.4% | 91.8% |
| 8 (10) | 22.0%–26.6% | 4.4%–5.6% | 34.4%–52.4% | 94.4%–95.6% |
| 16 (5) | 19.4% | 3.6%–4.0% | 51.0%–66.4% | 96.0%–96.4% |

Ranges span the moderate and high-family assumed variance profiles. A lower endpoint from a two-sided 95% interval has nominal one-sided coverage 97.5%; these simulations show undercoverage, especially with four families, for this percentile-bootstrap procedure. Monte Carlo standard error for a reported rate is at most 2.2 percentage points at 500 replicates; bootstrap quantile error is additional. The 0.30-nat alternative is illustrative, not selected.

The data-generating model is D_fmps = μ + u_f + v_fm + a_fp + b_fpm + g_ms + e_fpms: family, family-by-model, pair, pair-by-model, model-by-seed, and residual terms are independent Gaussian components. The two SD profiles are explicit assumptions in the JSON; none was estimated from a model run or pilot. The population bootstrap targets μ; the fixed-family bootstrap targets the mean over its selected families and the three named model-pair strata.
All SDs below are assumed standard deviations, in nats, for the D contrast components; they are scenarios, not estimates.

| Profile | family u_f | family×model v_fm | pair a_fp | pair×model b_fpm | model×seed g_ms | residual e_fpms |
|---|---:|---:|---:|---:|---:|---:|
| moderate | 0.20 | 0.10 | 0.20 | 0.15 | 0.08 | 0.20 |
| high-family | 0.30 | 0.15 | 0.15 | 0.12 | 0.08 | 0.18 |

Design consequence: define practical success as a prespecified lower confidence bound above δ_min, and power at a named δ_alt > δ_min. Then calibrate the chosen interval method with the exact family, pair, model, and seed structure. The current simulation is a stress screen, not a final power analysis: its assumed variances, balanced family sizes, and percentile bootstrap do not select a sample size, and the coverage problem means this bootstrap cannot yet be adopted unchanged. A new-family claim needs enough independent, sequestered families and a separate pilot to estimate variance components.

The reproducible [simulator](bench/dev/draft_k4_budget_operating_characteristics.py) and [result JSON](bench/dev/draft_k4_budget_operating_characteristics.json) contain no task or model outcomes.

## Reproducible sensitivity artifacts

- [`draft_k4_budget_power_sensitivity.py`](bench/dev/draft_k4_budget_power_sensitivity.py) computes the normal-approximation and equal-cluster sensitivity grids without reading model or task outcomes.
- [`draft_k4_budget_power_sensitivity.json`](bench/dev/draft_k4_budget_power_sensitivity.json) records the assumptions and generated values.
- Script SHA-256: `7423452c5b23f052cc5cac7626d1325c756797f18996258ac9cc7641ed5894ae`; JSON SHA-256: `e2d4ca671c5e489cc4f81a44c17c080eb76a71dafd9c55407f97a1df5f9abc98`.
- The calculations are planning aids only. No confirmatory sample size has been selected.


## Family-level interval calibration follow-up

The follow-up simulation compares two methods for a different, explicitly conditional estimand: the mean over a task-family population, conditional on the three fixed model-pair strata and the selected five seed blocks. It averages all pairs, model strata, and seed blocks within each family, then treats the family means as the independent units. Under two variance profiles and normal, Student-t(3), and centered-exponential family effects, the one-sample t lower bound had 97.4%–99.6% coverage at a 97.5% nominal target. A percentile bootstrap over family means had 89.8%–97.7% coverage. At an effect of 0.10 nats, the t rule's false-pass rate was 0.0%–1.6%, versus 0.3%–6.4% for the bootstrap. At an illustrative 0.30-nat alternative, t-interval power ranged from 4.4% to 75.8%; none of the tested cells reached 90%.

The family-level t interval is a candidate only for the stated seed-conditional scope and balanced family summaries. Under skewed family effects its full two-sided coverage fell to 90.9%–93.5%, while the lower endpoint was conservative; distribution robustness is not established in general. Unequal family sizes or a claim over future training seeds require another model and a new calibrated simulation. Full design, rates by family count, and reproducible artifacts are in the [interval-calibration audit](DRAFT_K4_BUDGET_INTERVAL_CALIBRATION_2026-12-25.md).

## Family-count and sample-size sensitivity follow-up

A second simulation used the candidate family-level t interval to search a larger design grid: 4–64 families, 5–40 unique pairs per family, two variance profiles, three family-effect distributions, a family-by-seed SD of 0 or 0.10 nats, and alternatives of 0.30 or 0.40 nats. Each of 1,152 cells used 3,000 Monte Carlo datasets. The grid included a small Monte Carlo uncertainty guard: the power estimate minus 1.96 Monte Carlo SE had to be at least 90%; the boundary false-pass estimate plus 1.96 SE had to be at most 5%.

At the 0.30-nat alternative, the smallest common design across all three assumed family distributions was 32 families under the moderate variance profile and 64 under the high-family profile, when the minimum per-family pair floor was five. At the 0.40-nat alternative, the corresponding family counts were 12–16 and 24. Raising the pair floor from 5 to 10 or 20 increased total pairs but generally did not reduce the required family count under these assumptions. The 80-pair allocations 4×20, 8×10, and 16×5 reached at most 24.4%, 50.9%, and 77.1% power at the 0.30 alternative across the scenario grid.

These values show how strongly new-family claims depend on independent family count. They are assumption-driven design sensitivity results, not recommendations: the 0.30/0.40 alternatives, variance components, family-by-seed term, and task realism still require a separate development pilot. The full sizing grid and guarded search are in the [sample-size design audit](DRAFT_K4_BUDGET_SAMPLE_SIZE_DESIGN_AUDIT_2026-12-25.md).

## Operating-characteristic artifact hashes

- Simulator SHA-256: 0f404fa9564d30ac7e7de20b50b2988562895c3566f178335c35c364b29fff66
- Results JSON SHA-256: 27e818763d0f0ad7ed0865017f5f596e88045862428c6628107828423fcda95b
- Invocation: python draft_k4_budget_operating_characteristics.py --replicates 500 --bootstrap 299 --output draft_k4_budget_operating_characteristics.json
