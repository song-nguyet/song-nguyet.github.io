#!/usr/bin/env python3
"""Reproducible normal-approximation sensitivity tables for DRAFT-K4-BUDGET.

No pilot outputs are consumed. The tables are planning sensitivities, not a
confirmatory sample-size calculation for the crossed design.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

DELTA = 0.15
ALPHA = 0.05
TARGET_POWER = 0.90
Z_975 = 1.959963984540054
Z_90 = 1.2815515655446004
SD_GRID = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
FAMILY_COUNTS = (4, 8, 12, 16)
ICC_GRID = (0.0, 0.05, 0.10, 0.20)
TOTAL_PAIRS = 80


def _ceil_positive(value: float) -> int:
    return max(1, math.ceil(value))


def main() -> None:
    normal = NormalDist()
    iid = []
    for sigma in SD_GRID:
        # 90% power for a two-sided 5% normal test when the mean is 0.15
        # above the null boundary. This also gives 90% power for a CI lower
        # bound above 0.15 when the true mean is 0.30.
        n_margin = _ceil_positive(((Z_975 + Z_90) * sigma / DELTA) ** 2)
        n_joint = None
        for n in range(1, 1_000_000):
            se = sigma / math.sqrt(n)
            # Current draft's composite success criterion: estimate >= DELTA
            # and two-sided 95% CI lower bound > 0.
            decision_cutoff = max(DELTA, Z_975 * se)
            power = normal.cdf((2.0 * DELTA - decision_cutoff) / se)
            if power >= TARGET_POWER:
                n_joint = n
                break
        iid.append({
            "pair_difference_sd_nats": sigma,
            "n_for_90pct_ci_lower_above_zero_at_true_effect_0.15_normal_approx": n_margin,
            "n_for_90pct_ci_lower_above_0.15_at_true_effect_0.30_normal_approx": n_margin,
            "n_for_90pct_current_composite_rule_at_true_effect_0.30_normal_approx": n_joint,
        })

    cluster = []
    for n_families in FAMILY_COUNTS:
        mean_cluster_size = TOTAL_PAIRS / n_families
        for icc in ICC_GRID:
            design_effect = 1.0 + (mean_cluster_size - 1.0) * icc
            cluster.append({
                "total_pairs": TOTAL_PAIRS,
                "families": n_families,
                "mean_pairs_per_family": mean_cluster_size,
                "assumed_family_icc": icc,
                "design_effect": design_effect,
                "effective_pairs_approx": TOTAL_PAIRS / design_effect,
            })

    source_path = Path(__file__).resolve()
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    result = {
        "schema": "draft-k4-budget-power-sensitivity/0.1",
        "status": "planning_sensitivity_only_no_empirical_variance",
        "source_sha256": source_sha256,
        "planning_threshold_nats": DELTA,
        "alpha_two_sided": ALPHA,
        "target_power": TARGET_POWER,
        "z_975": Z_975,
        "z_90": Z_90,
        "assumptions": [
            "Pair-level K4-minus-repeated-K1 differences are independent, Gaussian, and have known SD in each IID table row.",
            "The joint-rule table assumes true mean 0.30 nats, twice the planning threshold; this is a sensitivity scenario, not an empirical prediction.",
            "The ICC table uses the equal-cluster approximation DE=1+(m-1)*ICC for 80 pairs; it is not fitted to data or a power calculation for the crossed family-by-model-pair-by-seed design.",
            "No variance or effect estimate is derived from the unrun v0.3 pool or previous studies.",
        ],
        "iid_sensitivity": iid,
        "family_cluster_sensitivity": cluster,
        "interpretation": {
            "threshold_power_issue": "If success requires point estimate >=0.15, power at a true mean exactly 0.15 is at most 0.50 for every n. A 90% target must specify a larger alternative, or make the confidence bound test the practical threshold.",
            "bootstrap_scope": "Resampling pairs within fixed family strata estimates uncertainty conditional on the selected families; it does not estimate generalization over new task families.",
            "model_pair_scope": "With three selected model-pair strata, treat them as named fixed strata and report each one; do not infer a population-level model-pair distribution.",
        },
        "sources": [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC2802347/",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC7906290/",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC5965657/",
            "https://www.econ.ucdavis.edu/faculty/cameron/research/Cameron_Miller_JHR_2014_July_09.pdf",
        ],
    }
    output_path = source_path.with_name("draft_k4_budget_power_sensitivity.json")
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(output_path)
    print(json.dumps(result["iid_sensitivity"], indent=2))
    print(json.dumps(result["family_cluster_sensitivity"], indent=2))


if __name__ == "__main__":
    main()
