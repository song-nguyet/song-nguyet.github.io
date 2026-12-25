#!/usr/bin/env python3
"""Planning-only calibration comparison for family-level confidence intervals.

The target is a mean over a task-family population, conditional on the selected
model-pair strata and the selected, fixed seed blocks. Each family contributes
one equally weighted aggregate. No model/task outcome data are read.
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
T975 = {4: 3.182446305284263, 8: 2.364624251, 16: 2.131449546}
DISTRIBUTIONS = ("normal", "student_t_df3", "centered_exponential")


def family_standard_draws(
    rng: np.random.Generator, n: int, distribution: str
) -> np.ndarray:
    if distribution == "normal":
        return rng.normal(0.0, 1.0, size=n)
    if distribution == "student_t_df3":
        return rng.standard_t(3, size=n) / math.sqrt(3.0)
    if distribution == "centered_exponential":
        return rng.exponential(1.0, size=n) - 1.0
    raise ValueError(f"Unknown family distribution: {distribution}")


def generate_family_means(
    rng: np.random.Generator,
    theta: float,
    n_families: int,
    pairs_per_family: int,
    n_models: int,
    n_seeds: int,
    profile: dict[str, float],
    family_distribution: str,
) -> np.ndarray:
    family = profile["family_sd"] * family_standard_draws(
        rng, n_families, family_distribution
    )
    family_model = rng.normal(
        0.0, profile["family_model_sd"], size=(n_families, n_models)
    )
    pair = rng.normal(
        0.0, profile["pair_sd"], size=(n_families, pairs_per_family)
    )
    pair_model = rng.normal(
        0.0, profile["pair_model_sd"],
        size=(n_families, pairs_per_family, n_models),
    )
    seed = rng.normal(
        0.0, profile["seed_model_sd"], size=(n_models, n_seeds)
    )
    # The selected seed blocks are fixed for this estimand. Center their common
    # model-by-seed contribution so the scenario target is exactly theta.
    seed = seed - seed.mean()
    residual = rng.normal(
        0.0, profile["residual_sd"],
        size=(n_families, pairs_per_family, n_models, n_seeds),
    )
    d = (
        theta
        + family[:, None, None, None]
        + family_model[:, None, :, None]
        + pair[:, :, None, None]
        + pair_model[:, :, :, None]
        + seed[None, None, :, :]
        + residual
    )
    return d.mean(axis=(1, 2, 3))


def percentile_family_bootstrap(
    family_means: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int,
) -> tuple[float, float]:
    n = int(family_means.size)
    picks = rng.integers(0, n, size=(n_bootstrap, n))
    means = family_means[picks].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def summarize(mask: np.ndarray) -> dict[str, float | int]:
    rate = float(mask.mean())
    n = int(mask.size)
    return {
        "rate": rate,
        "monte_carlo_se": math.sqrt(rate * (1.0 - rate) / n),
        "n_mc": n,
    }


def run_cell(
    profile_name: str,
    family_distribution: str,
    theta: float,
    n_families: int,
    pairs_per_family: int,
    n_models: int,
    n_seeds: int,
    n_mc: int,
    n_bootstrap: int,
    delta_min: float,
    seed_root: int,
) -> dict[str, Any]:
    profile = PROFILES[profile_name]
    stream = np.random.SeedSequence(
        [
            seed_root,
            list(PROFILES).index(profile_name),
            DISTRIBUTIONS.index(family_distribution),
            n_families,
            int(round(theta * 1000)),
        ]
    )
    streams = stream.spawn(n_mc)
    point = np.empty(n_mc)
    lower_t = np.empty(n_mc)
    upper_t = np.empty(n_mc)
    lower_boot = np.empty(n_mc)
    upper_boot = np.empty(n_mc)
    critical = T975[n_families]

    for i, child in enumerate(streams):
        data_rng, boot_rng = [np.random.default_rng(s) for s in child.spawn(2)]
        family_means = generate_family_means(
            data_rng, theta, n_families, pairs_per_family,
            n_models, n_seeds, profile, family_distribution,
        )
        estimate = float(family_means.mean())
        sd = float(family_means.std(ddof=1))
        half = critical * sd / math.sqrt(n_families)
        point[i] = estimate
        lower_t[i] = estimate - half
        upper_t[i] = estimate + half
        lower_boot[i], upper_boot[i] = percentile_family_bootstrap(
            family_means, boot_rng, n_bootstrap
        )

    t_reject = lower_t > delta_min
    boot_reject = lower_boot > delta_min
    return {
        "profile": profile_name,
        "family_intercept_distribution": family_distribution,
        "assumed_variance_component_sd_nats": profile,
        "target_mean_nats_conditional_on_selected_seed_blocks": theta,
        "delta_min_nats": delta_min,
        "design": {
            "families": n_families,
            "pairs_per_family": pairs_per_family,
            "unique_pairs_total": n_families * pairs_per_family,
            "fixed_equal_weight_model_pair_strata": n_models,
            "fixed_training_seed_blocks": n_seeds,
        },
        "monte_carlo": {
            "replicates": n_mc,
            "bootstrap_draws_per_interval": n_bootstrap,
        },
        "family_level_t_interval": {
            "degrees_of_freedom": n_families - 1,
            "two_sided_95_coverage": summarize(
                (lower_t <= theta) & (theta <= upper_t)
            ),
            "lower_endpoint_coverage": summarize(lower_t <= theta),
            "practical_superiority_rejection_rate": summarize(t_reject),
            "mean_estimate": float(point.mean()),
            "estimate_sd": float(point.std(ddof=1)),
        },
        "family_mean_percentile_bootstrap": {
            "two_sided_95_coverage": summarize(
                (lower_boot <= theta) & (theta <= upper_boot)
            ),
            "lower_endpoint_coverage": summarize(lower_boot <= theta),
            "practical_superiority_rejection_rate": summarize(boot_reject),
        },
        "interpretation": (
            "Planning-only. The t interval is exact for iid normal family summaries, "
            "conditional on the fixed model-pair and seed blocks; the t3 and skewed "
            "family scenarios assess sensitivity to nonnormal family effects."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=3000)
    parser.add_argument("--bootstrap", type=int, default=499)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-root", type=int, default=20261225)
    args = parser.parse_args()
    if args.replicates < 100 or args.bootstrap < 199:
        raise SystemExit("Use at least 100 Monte Carlo replicates and 199 bootstrap draws.")

    delta = 0.15
    cells = []
    for profile_name in PROFILES:
        for distribution in DISTRIBUTIONS:
            for n_families in (4, 8, 16):
                pairs_per_family = 80 // n_families
                for theta in (0.10, 0.15, 0.30):
                    cells.append(
                        run_cell(
                            profile_name, distribution, theta,
                            n_families, pairs_per_family,
                            n_models=3, n_seeds=5,
                            n_mc=args.replicates, n_bootstrap=args.bootstrap,
                            delta_min=delta, seed_root=args.seed_root,
                        )
                    )
    result = {
        "schema": "draft-k4-budget-interval-calibration/0.1",
        "study_id": "DRAFT-K4-BUDGET",
        "created_on": "2026-12-25",
        "status": "planning_only_calibration_under_assumed_variance_and_distribution",
        "seed_root": args.seed_root,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "global_assumptions": {
            "delta_min_nats": delta,
            "effect_scenarios_nats": [0.10, 0.15, 0.30],
            "fixed_model_pair_strata": 3,
            "fixed_training_seed_blocks": 5,
            "total_unique_pairs": 80,
            "families": [4, 8, 16],
            "family_distributions": list(DISTRIBUTIONS),
            "estimand": "population mean over task families, conditional on the named model-pair strata and the selected seed blocks",
            "family_t_interval": "one mean per family; Student-t critical value with F-1 degrees of freedom",
            "family_percentile_bootstrap": "resample the F family means; two-sided percentile interval",
            "variance_model": "independent family, family-by-model, pair, pair-by-model, model-by-seed, and residual terms",
        },
        "results": cells,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "output": str(args.output),
        "script_sha256": result["script_sha256"],
        "json_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "cells": len(cells),
    }, indent=2))


if __name__ == "__main__":
    main()
