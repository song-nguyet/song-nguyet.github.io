#!/usr/bin/env python3
"""Planning-only power/design grid for a family-level t interval.

Each family contributes one independent summary. The target is conditional on
three named model-pair strata and the chosen seed blocks. The grid adds an
explicit family-by-seed sensitivity component; no pilot data are read.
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
        "residual_sd": 0.20,
    },
    "high_family": {
        "family_sd": 0.30,
        "family_model_sd": 0.15,
        "pair_sd": 0.15,
        "pair_model_sd": 0.12,
        "residual_sd": 0.18,
    },
}
DISTRIBUTIONS = ("normal", "student_t_df3", "centered_exponential")
FAMILY_COUNTS = (4, 8, 12, 16, 24, 32, 48, 64)
PAIRS_PER_FAMILY = (5, 10, 20, 40)
EFFECTS = (0.15, 0.30, 0.40)
DELTA_MIN = 0.15
N_MODELS = 3
N_SEEDS = 5


def beta_fraction(a: float, b: float, x: float) -> float:
    max_iter = 300
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise ArithmeticError("Incomplete-beta continued fraction did not converge")


def regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * beta_fraction(a, b, x) / a
    return 1.0 - bt * beta_fraction(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: int) -> float:
    if t == 0.0:
        return 0.5
    x = df / (df + t * t)
    tail = 0.5 * regularized_beta(x, df / 2.0, 0.5)
    return 1.0 - tail if t > 0 else tail


def student_t_975(df: int) -> float:
    lo, hi = 0.0, 20.0
    for _ in range(90):
        mid = (lo + hi) / 2.0
        if student_t_cdf(mid, df) < 0.975:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def family_draws(
    rng: np.random.Generator,
    n_mc: int,
    n_families: int,
    distribution: str,
) -> np.ndarray:
    shape = (n_mc, n_families)
    if distribution == "normal":
        return rng.normal(0.0, 1.0, size=shape)
    if distribution == "student_t_df3":
        return rng.standard_t(3, size=shape) / math.sqrt(3.0)
    if distribution == "centered_exponential":
        return rng.exponential(1.0, size=shape) - 1.0
    raise ValueError(distribution)


def rate_record(mask: np.ndarray) -> dict[str, float | int]:
    rate = float(mask.mean())
    n = int(mask.size)
    return {
        "rate": rate,
        "monte_carlo_se": math.sqrt(rate * (1.0 - rate) / n),
        "n_mc": n,
    }


def simulate_design(
    profile_name: str,
    distribution: str,
    family_seed_sd: float,
    n_families: int,
    pairs_per_family: int,
    theta: float,
    n_mc: int,
    seed_root: int,
) -> dict[str, Any]:
    profile = PROFILES[profile_name]
    children = np.random.SeedSequence(
        [
            seed_root,
            list(PROFILES).index(profile_name),
            DISTRIBUTIONS.index(distribution),
            int(round(family_seed_sd * 1000)),
            n_families,
            pairs_per_family,
            int(round(theta * 1000)),
        ]
    ).spawn(6)
    rngs = [np.random.default_rng(child) for child in children]
    u = profile["family_sd"] * family_draws(
        rngs[0], n_mc, n_families, distribution
    )
    v = rngs[1].normal(
        0.0, profile["family_model_sd"] / math.sqrt(N_MODELS),
        size=(n_mc, n_families),
    )
    a = rngs[2].normal(
        0.0, profile["pair_sd"] / math.sqrt(pairs_per_family),
        size=(n_mc, n_families),
    )
    b = rngs[3].normal(
        0.0, profile["pair_model_sd"] / math.sqrt(pairs_per_family * N_MODELS),
        size=(n_mc, n_families),
    )
    h = rngs[4].normal(
        0.0, family_seed_sd / math.sqrt(N_SEEDS), size=(n_mc, n_families)
    )
    e = rngs[5].normal(
        0.0,
        profile["residual_sd"] / math.sqrt(pairs_per_family * N_MODELS * N_SEEDS),
        size=(n_mc, n_families),
    )
    y = theta + u + v + a + b + h + e
    means = y.mean(axis=1)
    sd = y.std(axis=1, ddof=1)
    crit = student_t_975(n_families - 1)
    lower = means - crit * sd / math.sqrt(n_families)
    reject = lower > DELTA_MIN
    variance = (
        profile["family_sd"] ** 2
        + profile["family_model_sd"] ** 2 / N_MODELS
        + profile["pair_sd"] ** 2 / pairs_per_family
        + profile["pair_model_sd"] ** 2 / (pairs_per_family * N_MODELS)
        + family_seed_sd ** 2 / N_SEEDS
        + profile["residual_sd"] ** 2 / (pairs_per_family * N_MODELS * N_SEEDS)
    )
    return {
        "profile": profile_name,
        "family_intercept_distribution": distribution,
        "family_by_seed_sd_nats": family_seed_sd,
        "true_mean_nats_conditional_on_fixed_model_pairs_and_seed_blocks": theta,
        "design": {
            "families": n_families,
            "pairs_per_family": pairs_per_family,
            "unique_pairs_total": n_families * pairs_per_family,
            "prompt_count_total": 2 * n_families * pairs_per_family,
            "fixed_model_pair_strata": N_MODELS,
            "fixed_seed_blocks": N_SEEDS,
        },
        "family_summary_sd_implied_by_components_nats": math.sqrt(variance),
        "t_critical_975": crit,
        "monte_carlo": {"replicates": n_mc},
        "lower_95_ci_above_delta_min": rate_record(reject),
        "mean_estimate_nats": float(means.mean()),
    }


def minimum_robust_design(
    cells: list[dict[str, Any]],
    theta: float,
    min_pairs_per_family: int,
) -> list[dict[str, Any]]:
    output = []
    for profile in PROFILES:
        for fsd in (0.0, 0.10):
            per_distribution = []
            for distribution in DISTRIBUTIONS:
                candidates = []
                for f in FAMILY_COUNTS:
                    for p in PAIRS_PER_FAMILY:
                        if p < min_pairs_per_family:
                            continue
                        alt = next(
                            x for x in cells
                            if x["profile"] == profile
                            and x["family_intercept_distribution"] == distribution
                            and x["family_by_seed_sd_nats"] == fsd
                            and x["design"]["families"] == f
                            and x["design"]["pairs_per_family"] == p
                            and x["true_mean_nats_conditional_on_fixed_model_pairs_and_seed_blocks"] == theta
                        )
                        null = next(
                            x for x in cells
                            if x["profile"] == profile
                            and x["family_intercept_distribution"] == distribution
                            and x["family_by_seed_sd_nats"] == fsd
                            and x["design"]["families"] == f
                            and x["design"]["pairs_per_family"] == p
                            and x["true_mean_nats_conditional_on_fixed_model_pairs_and_seed_blocks"] == DELTA_MIN
                        )
                        power_rec = alt["lower_95_ci_above_delta_min"]
                        size_rec = null["lower_95_ci_above_delta_min"]
                        power_lcb = power_rec["rate"] - 1.96 * power_rec["monte_carlo_se"]
                        size_ucb = size_rec["rate"] + 1.96 * size_rec["monte_carlo_se"]
                        if power_lcb >= 0.90 and size_ucb <= 0.05:
                            candidates.append(
                                (f * p, -f, p, f, power_rec["rate"], size_rec["rate"], power_lcb, size_ucb)
                            )
                if not candidates:
                    minimum = None
                else:
                    total, _, p, f, power, size, power_lcb, size_ucb = min(candidates)
                    minimum = {
                        "families": f,
                        "pairs_per_family": p,
                        "unique_pairs_total": total,
                        "prompt_count_total": 2 * total,
                        "observed_power": power,
                        "power_monte_carlo_95pct_lower_bound": power_lcb,
                        "observed_size_at_delta_min": size,
                        "size_monte_carlo_95pct_upper_bound": size_ucb,
                    }
                per_distribution.append({
                    "family_distribution": distribution,
                    "minimum_design": minimum,
                })

            common_candidates = []
            for f in FAMILY_COUNTS:
                for p in PAIRS_PER_FAMILY:
                    if p < min_pairs_per_family:
                        continue
                    powers = []
                    sizes = []
                    power_lcbs = []
                    size_ucbs = []
                    valid = True
                    for distribution in DISTRIBUTIONS:
                        alt = next(
                            x for x in cells
                            if x["profile"] == profile
                            and x["family_intercept_distribution"] == distribution
                            and x["family_by_seed_sd_nats"] == fsd
                            and x["design"]["families"] == f
                            and x["design"]["pairs_per_family"] == p
                            and x["true_mean_nats_conditional_on_fixed_model_pairs_and_seed_blocks"] == theta
                        )
                        null = next(
                            x for x in cells
                            if x["profile"] == profile
                            and x["family_intercept_distribution"] == distribution
                            and x["family_by_seed_sd_nats"] == fsd
                            and x["design"]["families"] == f
                            and x["design"]["pairs_per_family"] == p
                            and x["true_mean_nats_conditional_on_fixed_model_pairs_and_seed_blocks"] == DELTA_MIN
                        )
                        power_rec = alt["lower_95_ci_above_delta_min"]
                        size_rec = null["lower_95_ci_above_delta_min"]
                        power = power_rec["rate"]
                        size = size_rec["rate"]
                        power_lcb = power - 1.96 * power_rec["monte_carlo_se"]
                        size_ucb = size + 1.96 * size_rec["monte_carlo_se"]
                        powers.append(power)
                        sizes.append(size)
                        power_lcbs.append(power_lcb)
                        size_ucbs.append(size_ucb)
                        if power_lcb < 0.90 or size_ucb > 0.05:
                            valid = False
                    if valid:
                        common_candidates.append(
                            (f * p, -f, p, f, min(powers), max(sizes), min(power_lcbs), max(size_ucbs))
                        )
            if common_candidates:
                total, _, p, f, min_power, max_size, min_power_lcb, max_size_ucb = min(common_candidates)
                common = {
                    "families": f,
                    "pairs_per_family": p,
                    "unique_pairs_total": total,
                    "prompt_count_total": 2 * total,
                    "minimum_observed_power_across_distributions": min_power,
                    "minimum_power_mc_95pct_lower_bound": min_power_lcb,
                    "maximum_observed_size_at_delta_min": max_size,
                    "maximum_size_mc_95pct_upper_bound": max_size_ucb,
                }
            else:
                common = None
            output.append({
                "profile": profile,
                "family_by_seed_sd_nats": fsd,
                "alternative_nats": theta,
                "minimum_pairs_per_family_constraint": min_pairs_per_family,
                "per_distribution_minimums": per_distribution,
                "common_design_across_distributions": common,
            })
    return output

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=3000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-root", type=int, default=20261225)
    args = parser.parse_args()
    if args.replicates < 1000:
        raise SystemExit("Use at least 1,000 Monte Carlo replicates.")

    critical_checks = {
        str(df): student_t_975(df) for df in (3, 7, 11, 15, 23, 31, 47, 63)
    }
    cells = []
    for profile_name in PROFILES:
        for distribution in DISTRIBUTIONS:
            for family_seed_sd in (0.0, 0.10):
                for n_families in FAMILY_COUNTS:
                    for pairs_per_family in PAIRS_PER_FAMILY:
                        for theta in EFFECTS:
                            cells.append(
                                simulate_design(
                                    profile_name,
                                    distribution,
                                    family_seed_sd,
                                    n_families,
                                    pairs_per_family,
                                    theta,
                                    args.replicates,
                                    args.seed_root,
                                )
                            )
    result = {
        "schema": "draft-k4-budget-family-power-design/0.1",
        "study_id": "DRAFT-K4-BUDGET",
        "created_on": "2026-12-25",
        "status": "planning_only_power_grid_under_assumed_variance_components",
        "seed_root": args.seed_root,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "global_assumptions": {
            "delta_min_nats": DELTA_MIN,
            "alternatives_nats": [0.30, 0.40],
            "family_counts": list(FAMILY_COUNTS),
            "pairs_per_family": list(PAIRS_PER_FAMILY),
            "family_intercept_distributions": list(DISTRIBUTIONS),
            "family_by_seed_sd_scenarios_nats": [0.0, 0.10],
            "model_pair_strata_fixed_equal_weight": N_MODELS,
            "seed_blocks_fixed": N_SEEDS,
            "design_grid_total_pairs_min_max": [
                min(FAMILY_COUNTS) * min(PAIRS_PER_FAMILY),
                max(FAMILY_COUNTS) * max(PAIRS_PER_FAMILY),
            ],
            "independent_unit": "one equal-weight aggregate per task family",
            "decision_rule": "two-sided 95% family-level t interval lower endpoint > delta_min",
            "minimum_design_selection_rule": "power rate minus 1.96 Monte Carlo SE >= 0.90 and boundary-size rate plus 1.96 Monte Carlo SE <= 0.05",
            "variance_formula": "family_sd^2 + family_model_sd^2/M + pair_sd^2/P + pair_model_sd^2/(P*M) + family_seed_sd^2/S + residual_sd^2/(P*M*S)",
            "seed_scope": "conditional on selected seed blocks; common model-by-seed main effects are not generalized",
            "t_critical_df_values": critical_checks,
        },
        "results": cells,
        "minimum_robust_designs_by_profile_seed_interaction_alternative_and_pair_floor": [
            minimum_robust_design(cells, theta, min_pairs)
            for theta in (0.30, 0.40)
            for min_pairs in (5, 10, 20)
        ],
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
        "critical_values": critical_checks,
    }, indent=2))


if __name__ == "__main__":
    main()
