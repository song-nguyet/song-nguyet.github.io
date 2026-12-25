#!/usr/bin/env python3
"""Planning-only operating-characteristic simulation for DRAFT-K4-BUDGET.

This script uses assumed Gaussian variance components; it never reads task or model
outputs. It contrasts inference conditional on named task families with inference
that resamples families as a population. Unique task pairs are nested in families,
model-pair strata are fixed and equally weighted, and training seeds are crossed
blocks resampled globally.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Any

import numpy as np

PROFILES: dict[str, dict[str, float]] = {
    "moderate": {
        "family_sd": 0.20,
        "family_model_sd": 0.10,
        "pair_sd": 0.20,
        "pair_model_sd": 0.15,
        "seed_model_sd": 0.08,
        "residual_sd": 0.20,
    },
    "high_family": {
        "family_sd": 0.30,
        "family_model_sd": 0.15,
        "pair_sd": 0.15,
        "pair_model_sd": 0.12,
        "seed_model_sd": 0.08,
        "residual_sd": 0.18,
    },
}


def generate_data(
    rng: np.random.Generator,
    mu: float,
    n_families: int,
    pairs_per_family: int,
    n_models: int,
    n_seeds: int,
    sd: dict[str, float],
) -> tuple[np.ndarray, float]:
    f = rng.normal(0.0, sd["family_sd"], size=n_families)
    fm = rng.normal(0.0, sd["family_model_sd"], size=(n_families, n_models))
    p = rng.normal(0.0, sd["pair_sd"], size=(n_families, pairs_per_family))
    pm = rng.normal(0.0, sd["pair_model_sd"], size=(n_families, pairs_per_family, n_models))
    seed = rng.normal(0.0, sd["seed_model_sd"], size=(n_models, n_seeds))
    eps = rng.normal(
        0.0, sd["residual_sd"],
        size=(n_families, pairs_per_family, n_models, n_seeds),
    )
    d = (
        mu
        + f[:, None, None, None]
        + fm[:, None, :, None]
        + p[:, :, None, None]
        + pm[:, :, :, None]
        + seed[None, None, :, :]
        + eps
    )
    # The fixed-family estimand averages the selected families and named model strata.
    theta_conditional = float(mu + f.mean() + fm.mean())
    return d, theta_conditional


def bootstrap_means(
    d: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int,
    resample_families: bool,
) -> np.ndarray:
    # First average the named model-pair strata; keep training seeds as crossed blocks.
    x = d.mean(axis=2)  # [family, unique_pair, seed]
    n_families, n_pairs, n_seeds = x.shape
    if resample_families:
        family_idx = rng.integers(0, n_families, size=(n_bootstrap, n_families))
    else:
        family_idx = np.broadcast_to(
            np.arange(n_families, dtype=np.int64), (n_bootstrap, n_families)
        )
    pair_idx = rng.integers(0, n_pairs, size=(n_bootstrap, n_families, n_pairs))
    seed_idx = rng.integers(0, n_seeds, size=(n_bootstrap, n_seeds))
    values = x[
        family_idx[:, :, None, None],
        pair_idx[:, :, :, None],
        seed_idx[:, None, None, :],
    ]
    return values.mean(axis=(1, 2, 3))


def ci_lower(
    d: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int,
    resample_families: bool,
) -> float:
    draws = bootstrap_means(d, rng, n_bootstrap, resample_families)
    return float(np.quantile(draws, 0.025))


def summarize_rate(mask: np.ndarray) -> dict[str, float]:
    rate = float(mask.mean())
    n = int(mask.size)
    return {
        "rate": rate,
        "mc_se": float(math.sqrt(rate * (1.0 - rate) / n)),
        "n_mc": n,
    }


def run_cell(
    profile_name: str,
    mu: float,
    n_families: int,
    pairs_per_family: int,
    n_models: int,
    n_seeds: int,
    n_mc: int,
    n_bootstrap: int,
    delta_min: float,
    seed_root: int,
) -> dict[str, Any]:
    sd = PROFILES[profile_name]
    root = np.random.SeedSequence(
        [seed_root, list(PROFILES).index(profile_name), n_families, int(round(mu * 1000))]
    )
    streams = root.spawn(n_mc)
    estimates = np.empty(n_mc, dtype=np.float64)
    theta_cond = np.empty(n_mc, dtype=np.float64)
    lower_fixed = np.empty(n_mc, dtype=np.float64)
    lower_family = np.empty(n_mc, dtype=np.float64)

    for i, stream in enumerate(streams):
        children = stream.spawn(3)
        data_rng = np.random.default_rng(children[0])
        fixed_boot_rng = np.random.default_rng(children[1])
        family_boot_rng = np.random.default_rng(children[2])
        d, conditional_truth = generate_data(
            data_rng, mu, n_families, pairs_per_family, n_models, n_seeds, sd
        )
        estimates[i] = float(d.mean())
        theta_cond[i] = conditional_truth
        lower_fixed[i] = ci_lower(d, fixed_boot_rng, n_bootstrap, False)
        lower_family[i] = ci_lower(d, family_boot_rng, n_bootstrap, True)

    current_fixed = (lower_fixed > 0.0) & (estimates >= delta_min)
    current_family = (lower_family > 0.0) & (estimates >= delta_min)
    practical_fixed = lower_fixed > delta_min
    practical_family = lower_family > delta_min

    fixed_null = theta_cond <= delta_min
    fixed_alt = theta_cond > delta_min
    pop_null = np.full(n_mc, mu <= delta_min)
    pop_alt = np.full(n_mc, mu > delta_min)

    def conditional_rate(values: np.ndarray, mask: np.ndarray) -> dict[str, float] | None:
        return summarize_rate(values[mask]) if bool(mask.any()) else None

    marginal_sd = math.sqrt(
        sd["family_sd"] ** 2
        + sd["family_model_sd"] ** 2 / n_models
        + sd["pair_sd"] ** 2
        + sd["pair_model_sd"] ** 2 / n_models
        + sd["seed_model_sd"] ** 2 / (n_models * n_seeds)
        + sd["residual_sd"] ** 2 / (n_models * n_seeds)
    )
    return {
        "profile": profile_name,
        "assumed_variance_components_sd": sd,
        "true_superpopulation_mean_nats": mu,
        "delta_min_nats": delta_min,
        "design": {
            "families": n_families,
            "unique_pairs_per_family": pairs_per_family,
            "unique_pairs_total": n_families * pairs_per_family,
            "fixed_model_pair_strata": n_models,
            "crossed_training_seed_blocks": n_seeds,
        },
        "marginal_pair_aggregate_sd_implied_by_components_nats": marginal_sd,
        "monte_carlo": {"replicates": n_mc, "bootstrap_draws_per_interval": n_bootstrap},
        "estimate": {
            "mean": float(estimates.mean()),
            "empirical_sd": float(estimates.std(ddof=1)),
            "mean_conditional_target": float(theta_cond.mean()),
            "mean_estimation_bias_for_superpopulation": float(estimates.mean() - mu),
        },
        "fixed_family_stratified_pair_seed_bootstrap": {
            "estimand": "mean effect over these selected families and the fixed named model-pair strata",
            "lower_bound_coverage_of_conditional_target": summarize_rate(lower_fixed <= theta_cond),
            "current_composite_success_rate": summarize_rate(current_fixed),
            "current_composite_rate_when_conditional_truth_at_or_below_delta": conditional_rate(
                current_fixed, fixed_null
            ),
            "current_composite_rate_when_conditional_truth_above_delta": conditional_rate(
                current_fixed, fixed_alt
            ),
            "practical_superiority_success_rate_lower_ci_gt_delta": summarize_rate(practical_fixed),
            "practical_superiority_rate_when_conditional_truth_at_or_below_delta": conditional_rate(
                practical_fixed, fixed_null
            ),
            "practical_superiority_rate_when_conditional_truth_above_delta": conditional_rate(
                practical_fixed, fixed_alt
            ),
        },
        "family_and_pair_hierarchical_bootstrap": {
            "estimand": "mean over a task-family population and the fixed named model-pair strata",
            "lower_bound_coverage_of_superpopulation_mean": summarize_rate(lower_family <= mu),
            "current_composite_success_rate": summarize_rate(current_family),
            "current_composite_rate_when_population_truth_at_or_below_delta": conditional_rate(
                current_family, pop_null
            ),
            "current_composite_rate_when_population_truth_above_delta": conditional_rate(
                current_family, pop_alt
            ),
            "practical_superiority_success_rate_lower_ci_gt_delta": summarize_rate(practical_family),
            "practical_superiority_rate_when_population_truth_at_or_below_delta": conditional_rate(
                practical_family, pop_null
            ),
            "practical_superiority_rate_when_population_truth_above_delta": conditional_rate(
                practical_family, pop_alt
            ),
        },
        "interpretation": (
            "All values are simulations under declared Gaussian assumptions. They are not a pilot, "
            "empirical variance estimates, selected sample sizes, or confirmatory power claims."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=400)
    parser.add_argument("--bootstrap", type=int, default=299)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-root", type=int, default=20261225)
    args = parser.parse_args()
    if args.replicates < 20 or args.bootstrap < 99:
        raise SystemExit("Use at least 20 Monte Carlo replicates and 99 bootstrap draws.")
    delta = 0.15
    cells = []
    for profile in PROFILES:
        for n_families in (4, 8, 16):
            pairs_per_family = 80 // n_families
            for mu in (0.00, 0.10, 0.15, 0.30):
                cells.append(
                    run_cell(
                        profile, mu, n_families, pairs_per_family,
                        n_models=3, n_seeds=5, n_mc=args.replicates,
                        n_bootstrap=args.bootstrap, delta_min=delta,
                        seed_root=args.seed_root,
                    )
                )
    output = {
        "schema": "draft-k4-budget-operating-characteristics/0.1",
        "study_id": "DRAFT-K4-BUDGET",
        "created_on": "2026-12-25",
        "status": "planning_only_simulation_under_assumed_variance_components",
        "seed_root": args.seed_root,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "global_assumptions": {
            "delta_min_nats": delta,
            "models_fixed_equal_weight_strata": 3,
            "training_seed_blocks_crossed_and_resampled_globally": 5,
            "total_unique_pairs": 80,
            "families": [4, 8, 16],
            "true_mean_scenarios_nats": [0.00, 0.10, 0.15, 0.30],
            "bootstrap_interval": "ordinary percentile 95%; lower endpoint is 2.5th percentile",
            "current_composite_rule": "lower 95% CI > 0 and point estimate >= delta_min",
            "practical_superiority_rule": "lower 95% CI > delta_min",
            "family_stratified_bootstrap": "keep family counts fixed; resample unique pairs within each selected family and global seed blocks",
            "family_population_bootstrap": "resample task families, then unique pairs within each sampled family, plus global seed blocks; model-pair strata remain fixed",
            "variance_model": "independent Gaussian family, family-by-model, pair, pair-by-model, model-by-seed, and residual terms",
        },
        "results": cells,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "cells": len(cells),
        "script_sha256": output["script_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
