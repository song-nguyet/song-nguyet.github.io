# DRAFT-K4-BUDGET Family-Level Interval Calibration (2026-12-25)

**Status:** planning-only operating-characteristic simulation. No task/model outcomes were read. The interval method and sample size remain unfrozen.

## Decision

A simple one-sample Student-t interval over one equally weighted mean per task family is a defensible candidate for the new-family estimand **conditional on the named model-pair strata and the selected five seed blocks**. Under normally distributed family effects it achieved near-nominal lower-bound coverage. Under the tested heavy-tailed and right-skewed family-effect scenarios it was conservative for the one-sided lower-bound decision. This is not a universal guarantee: only three distribution shapes and two variance profiles were simulated.

A percentile bootstrap over the family means undercovered substantially when the number of families was small. Its apparent power was higher largely because it rejected too often under the null. Do not choose it based on power alone.

Neither method reached 90% power at an illustrative true mean of 0.30 nats over the tested design grid. The next pilot must estimate the variance structure and the confirmatory family count must be selected from a calibrated simulation. An inference claim over random future training seeds would require a different crossed-seed analysis; the candidate t interval conditions on the exact seed set used.

## Estimand and analysis unit

For unique swap pair p, task family f, fixed directed model-pair stratum m, and fixed training seed block s, let D_fmps be the matched K=4 distinct minus four-repeated-K1 symmetric swap contrast. First average all pairs, fixed model-pair strata, and selected seed blocks within each family:

Y_f = sum of D_fmps over p, m, and s, divided by P_f times M times S.

The target is the equally weighted population mean over task families, conditional on the three named model-pair strata and five selected seed blocks:

theta = the population mean of Y_f over task families.

The candidate interval uses the mean of the F family means plus or minus the Student-t critical value t_(0.975, F-1) times the standard error across family means. It treats families as the independent units and does not count prompt members, pairs, model pairs, or seeds as independent family replicates. This interval is exact for independent normal family summaries with equal family-level variance. The simulation tests its finite-sample behavior when the family intercept is Student-t with 3 degrees of freedom or centered exponential instead of normal.

For a more complex regression with multiple fixed effects, cluster-robust small-sample corrections such as CR2 with Satterthwaite degrees of freedom are a separate candidate class; they should be evaluated against the actual analysis model rather than imported by name ([Pustejovsky and Tipton](https://arxiv.org/abs/1601.01981)).

## Simulation design

The simulated contrast has independent family, family-by-model, pair, pair-by-model, model-by-seed, and residual components. Two assumed SD profiles were reused from the previous power audit. The family intercept used one of three zero-mean, unit-variance distributions: normal, Student-t with 3 degrees of freedom, or centered exponential.

The grid crossed two variance profiles, three family-intercept distributions, 4/8/16 families, and target means of 0.10/0.15/0.30 nats: 54 cells. Each had 3,000 Monte Carlo datasets and 499 family-bootstrap draws per interval. Total pair count stayed at 80 (20/10/5 pairs per family). The three model-pair strata were equally weighted and fixed. The five seed blocks were fixed; their common model-by-seed contribution was centered so each simulated conditional-seed target equaled the stated mean. The lower end of each two-sided 95% interval is the decision statistic against δ_min = 0.15.

The comparison is:

1. Student-t interval over the F family means, with F-1 degrees of freedom.
2. Ordinary percentile bootstrap over those same F family means.

## Results

Ranges below span both variance profiles and all three family-intercept distributions. “Lower coverage” is the fraction of 95% lower endpoints at or below the true mean when μ = 0.15; nominal coverage is 97.5%. “Power” is the fraction with lower endpoint above 0.15 when μ = 0.30. A false pass at μ = 0.10 is below the practical threshold.

| Families (pairs/family) | t lower coverage at μ = .15 | Family-bootstrap lower coverage | t false pass at μ = .10 | Family-bootstrap false pass | t power at μ = .30 | Family-bootstrap power |
|---:|---:|---:|---:|---:|---:|---:|
| 4 (20) | 97.4%–99.5% | 89.8%–95.5% | 0.2%–1.6% | 1.6%–6.4% | 4.4%–24.2% | 26.3%–61.4% |
| 8 (10) | 97.4%–99.6% | 93.8%–97.7% | 0.0%–0.9% | 0.7%–2.5% | 12.4%–51.4% | 34.7%–69.0% |
| 16 (5) | 97.6%–99.3% | 95.6%–97.7% | 0.0%–0.5% | 0.3%–0.8% | 38.3%–75.8% | 52.4%–85.8% |

The t lower endpoint was close to nominal under the normal family scenario (97.4%–98.1%), slightly conservative under the Student-t family scenario (97.7%–98.0%), and strongly conservative under the centered-exponential scenario (99.2%–99.6%). The full two-sided t interval had only 90.9%–93.5% coverage under the skewed family scenario because its upper endpoint missed more often; the lower-bound decision stayed conservative. This illustrates why calibration must target the actual preregistered decision statistic.

At 3,000 Monte Carlo datasets, the maximum Monte Carlo standard error for a reported rate is about 0.9 percentage points. The bootstrap has additional quantile simulation error from 499 draws. Ranges are sensitivity results, not guarantees over arbitrary task-family distributions.

## Freeze-gate consequences

- Keep one aggregate per family as the independent unit. If the confirmatory family counts are balanced and the claim conditions on the three named model pairs and five seed blocks, the family-level t interval is a candidate primary method. Freeze this scope explicitly.
- Keep seed-specific effects and intervals in the report. If the claim generalizes over training seeds, do not use the conditional-seed interval; fit/simulate the crossed seed structure and recruit enough independent seeds.
- If family sizes differ, family means can have different sampling variances. Use a prespecified weighted/Satterthwaite or mixed-model analysis and simulate the exact design instead of applying the equal-variance t formula unchanged.
- Do not promote the family percentile bootstrap to primary based on its higher apparent power: it undercovers and has elevated false-pass rates in these scenarios.
- The 80-pair design does not meet a 90% power target at μ = 0.30 under any tested profile/distribution combination. Use a separate development pilot to estimate family and pair variance, then raise the number of independent families and/or total pairs as the frozen operating-characteristic analysis requires.
- Four families remain a coverage floor, not a population-generalization guarantee. There is no final sample-size recommendation yet.

## Reproducible artifacts

- Simulator: [bench/dev/draft_k4_budget_interval_calibration.py](bench/dev/draft_k4_budget_interval_calibration.py)
- Results JSON: [bench/dev/draft_k4_budget_interval_calibration.json](bench/dev/draft_k4_budget_interval_calibration.json)
- Simulator SHA-256: d54b4849a88d3795db9cbfef5fd74b805deba575c1f34141ec89e762a78ce832
- Results JSON SHA-256: 34e94cb3492d13624602ec40cd9bbfab5a3a08e3b9cabb4f4600eff5d9d71188
- Invocation: python draft_k4_budget_interval_calibration.py --replicates 3000 --bootstrap 499 --output draft_k4_budget_interval_calibration.json
- No model outputs, pilot variances, or task outcomes are included.
