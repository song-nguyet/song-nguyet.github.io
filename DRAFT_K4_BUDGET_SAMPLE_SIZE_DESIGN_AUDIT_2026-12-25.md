# DRAFT-K4-BUDGET Family-Level Power and Design Sensitivity (2026-12-25)

**Status:** planning-only design grid. No task or model outcomes were read. The practical threshold, design alternative, variance components, and confirmatory sample size remain unfrozen.

## Main result

Under the candidate family-level t interval, 80 unique swap pairs are insufficient for 90% power at an illustrative true mean of 0.30 nats when the practical threshold is 0.15 nats. Across 4, 8, and 16 families (with 20, 10, and 5 pairs per family), simulated power ranges were:

| Families (pairs/family) | Power at true mean 0.30 nats, across assumed scenarios |
|---:|---:|
| 4 (20) | 3.9%–24.4% |
| 8 (10) | 12.7%–50.9% |
| 16 (5) | 37.6%–77.1% |

To reach a Monte Carlo guarded 90% power in the explored grid, the minimum common design across normal, Student-t(3), and centered-exponential family effects was much larger. At the 0.30-nat alternative, the minimum was 32 families under the moderate family-variance profile and 64 under the high-family profile, even when only five pairs were required per family. At the 0.40-nat alternative, the minimum was 12–16 moderate-profile families and 24 high-family-profile families with five pairs per family.

These are not recommended sample sizes. They are consequences of assumed variance values, the seed-conditional estimand, the selected family-effect distributions, and the candidate t interval. The pilot must estimate these components before the study freezes.

## Design model and estimand

The design uses one equal-weight aggregate per task family. The candidate primary interval is a two-sided 95% family-level Student-t interval, with F-1 degrees of freedom, and practical success requires its lower endpoint to exceed δ_min = 0.15 nats. The estimand is conditional on three named fixed model-pair strata and five selected seed blocks; it does not generalize to new seeds.

For family f, an aggregate has assumed variance:

Var(Y_f) = σ_family² + σ_family×model²/M + σ_pair²/P + σ_pair×model²/(P×M) + σ_family×seed²/S + σ_residual²/(P×M×S).

M is the fixed number of model-pair strata (3), S is the fixed number of seed blocks (5), and P is unique swap pairs per family. A common model-by-seed effect averages over the selected seed blocks and is part of the conditional estimand. An additional family-by-seed term was included as a sensitivity scenario at SD 0 or 0.10 nats. It was not estimated from data.

Two family-variance profiles were used:

| Profile | family SD | family×model SD | pair SD | pair×model SD | residual SD |
|---|---:|---:|---:|---:|---:|
| moderate | 0.20 | 0.10 | 0.20 | 0.15 | 0.20 |
| high-family | 0.30 | 0.15 | 0.15 | 0.12 | 0.18 |

All SDs are assumed nats for the matched D contrast. Family intercept distributions were normal, Student-t with 3 degrees of freedom scaled to unit variance, and centered exponential with unit variance.

## Grid and numerical procedure

The grid crossed 4, 8, 12, 16, 24, 32, 48, or 64 families; 5, 10, 20, or 40 pairs per family; two variance profiles; two family-by-seed SD assumptions; three family-effect distributions; and true means of 0.15, 0.30, or 0.40 nats. It contained 1,152 cells with 3,000 Monte Carlo datasets per cell.

For each dataset, the simulator generated one family mean per family, computed the Student-t lower bound, and recorded whether it exceeded 0.15. The robust-design screen required:
- the power estimate minus 1.96 Monte Carlo standard errors to be at least 90%;
- the boundary false-pass estimate plus 1.96 Monte Carlo standard errors to be at most 5%;
- the same design to satisfy both conditions under all three family-intercept distributions.

The 5% boundary screen is a broad operating-characteristic ceiling; the actual interval uses the 97.5th percentile t critical value, so its nominal one-sided size is 2.5%. The simulator computes Student-t critical values through the regularized incomplete beta function. Its degrees-of-freedom 3, 7, and 15 values agree with standard reference values to the displayed precision.

## Minimum designs under the assumed grid

Each cell shows families × pairs per family = unique pairs. Columns impose a minimum per-family pair count; the simulator chooses the lowest total pair count that passes the Monte Carlo guarded screen across all three family-effect distributions.

| True mean | Variance profile | family×seed SD | At least 5 pairs/family | At least 10 pairs/family | At least 20 pairs/family |
|---:|---|---:|---:|---:|---:|
| 0.30 | moderate | 0.00 | 32×5 = 160 | 32×10 = 320 | 32×20 = 640 |
| 0.30 | moderate | 0.10 | 32×5 = 160 | 32×10 = 320 | 32×20 = 640 |
| 0.30 | high-family | 0.00 | 64×5 = 320 | 64×10 = 640 | 64×20 = 1,280 |
| 0.30 | high-family | 0.10 | 64×5 = 320 | 64×10 = 640 | 64×20 = 1,280 |
| 0.40 | moderate | 0.00 | 12×5 = 60 | 12×10 = 120 | 12×20 = 240 |
| 0.40 | moderate | 0.10 | 16×5 = 80 | 12×10 = 120 | 12×20 = 240 |
| 0.40 | high-family | 0.00 | 24×5 = 120 | 24×10 = 240 | 24×20 = 480 |
| 0.40 | high-family | 0.10 | 24×5 = 120 | 24×10 = 240 | 24×20 = 480 |

The design grid shows that adding families usually contributes more power than adding more pairs within the same families under these assumptions. That is a model-dependent planning result, not a universal allocation rule. Five pairs per family is the mathematical minimum in several cells; a real task-family design may require a higher floor to represent each family adequately.

## Interpretation limits and next gate

- The family SD profiles are assumed. No pilot variance, empirical task score, or model output was used.
- The grid assumes balanced pair counts, three fixed model-pair strata, five fixed seed blocks, and no family-by-model-by-seed interaction.
- The 0.30 and 0.40 alternatives are illustrative. Neither has been justified as the smallest effect that the project should be powered to detect.
- The 5% boundary screen is only a broad ceiling. Final calibration must use the frozen confidence procedure and its actual nominal error target.
- A new-family claim requires many independent families. Four is a coverage floor and not an adequately powered default.
- If the claim covers future training seeds, if family counts are unbalanced, or if a family×model×seed interaction is material, revise the variance model and rerun the full grid.
- Use a disjoint development pilot to estimate variance components, freeze δ_min and δ_alt separately, then rerun with more Monte Carlo replicates around candidate design boundaries before preregistration.

## Reproducible artifacts

- Simulator: [bench/dev/draft_k4_family_power_design.py](bench/dev/draft_k4_family_power_design.py)
- Results JSON: [bench/dev/draft_k4_family_power_design.json](bench/dev/draft_k4_family_power_design.json)
- Simulator SHA-256: ac276beee86094ff9e6c812a7d629745edb6adbabc9331babaa244213c7c0a94
- Results JSON SHA-256: 3a6df0582b3ff3787127839107d36323be848771cbc6cda397e42c6855cdd620
- Invocation: python draft_k4_family_power_design.py --replicates 3000 --output draft_k4_family_power_design.json
- The output includes all 1,152 design cells, empirical sizes/powers, Monte Carlo standard errors, and the guarded minimum-design search.
