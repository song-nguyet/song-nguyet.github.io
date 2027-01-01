#!/usr/bin/env python3
"""Held-out model-pair prediction utilities for the Relay Atlas development pilot."""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from . import relay_atlas_core as core
except ImportError:
    import relay_atlas_core as core

PREDICTOR_SCHEMA = "neuralese.relay-atlas-pair-predictor.v2"
_SCALAR_FEATURES = ("src_depth_frac", "dst_depth_frac", "layer_offset", "dim_ratio")


def split_model_pairs(
    pair_keys: Sequence[str],
    *,
    seed: int = 20261227,
    holdout_fraction: float = 0.25,
) -> dict[str, str]:
    keys = list(pair_keys)
    if len(keys) < 2 or any(not isinstance(key, str) or not key for key in keys):
        raise ValueError("pair_keys must contain at least two non-empty strings")
    if len(set(keys)) != len(keys):
        raise ValueError("pair_keys must be unique")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if not math.isfinite(float(holdout_fraction)) or not 0.0 < holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must be strictly between 0 and 1")
    ordered = sorted(keys, key=lambda key: hashlib.sha256(f"{seed}|{key}".encode("utf-8")).hexdigest())
    holdout_count = max(1, min(len(keys) - 1, round(len(keys) * holdout_fraction)))
    holdout = set(ordered[:holdout_count])
    return {key: ("holdout" if key in holdout else "fit") for key in keys}


def _pair_key(sender_id: str, receiver_id: str, src_layer: int, dst_layer: int) -> str:
    return f"{sender_id}->{receiver_id}|L{src_layer}->L{dst_layer}"


def build_observations(atlas_report: Mapping[str, Any], pair_split: Mapping[str, str]) -> list[dict[str, Any]]:
    manifest = atlas_report.get("model_manifest")
    rows = atlas_report.get("metrics", {}).get("rows")
    if not isinstance(manifest, list) or not isinstance(rows, list):
        raise ValueError("atlas_report must contain model_manifest and metrics.rows")
    model_by_id: dict[str, Mapping[str, Any]] = {}
    for model in manifest:
        if not isinstance(model, Mapping) or not isinstance(model.get("id"), str):
            raise ValueError("model_manifest entries need an id")
        model_by_id[model["id"]] = model

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not isinstance(row, Mapping) or row.get("observed_delta_sym") is None:
            continue
        sender = row.get("sender")
        receiver = row.get("receiver")
        if not isinstance(sender, Mapping) or not isinstance(receiver, Mapping):
            raise ValueError("atlas row needs sender and receiver descriptors")
        sender_id = sender.get("id")
        receiver_id = receiver.get("id")
        if sender_id not in model_by_id or receiver_id not in model_by_id:
            raise ValueError("atlas row model is absent from model_manifest")
        src_layer = row.get("src_layer")
        dst_layer = row.get("dst_layer")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (src_layer, dst_layer)):
            raise ValueError("atlas row layers must be integers")
        key = _pair_key(sender_id, receiver_id, src_layer, dst_layer)
        if key not in pair_split:
            raise ValueError(f"pair split is missing key: {key}")
        split = pair_split[key]
        if split not in {"fit", "holdout"}:
            raise ValueError(f"invalid pair split for {key}: {split}")
        source_layers = model_by_id[sender_id].get("layers", model_by_id[sender_id].get("num_layers"))
        target_layers = model_by_id[receiver_id].get("layers", model_by_id[receiver_id].get("num_layers"))
        source_dim = sender.get("hidden_dim", model_by_id[sender_id].get("hidden_dim"))
        target_dim = receiver.get("hidden_dim", model_by_id[receiver_id].get("hidden_dim"))
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in (source_layers, target_layers, source_dim, target_dim)):
            raise ValueError(f"invalid model dimensions for {key}")
        if not 0 <= src_layer < source_layers or not 0 <= dst_layer < target_layers:
            raise ValueError(f"layer index outside model depth for {key}")
        src_depth_frac = src_layer / max(1, source_layers - 1)
        dst_depth_frac = dst_layer / max(1, target_layers - 1)
        observed = float(row["observed_delta_sym"])
        if not math.isfinite(observed):
            raise ValueError(f"non-finite observed_delta_sym for {key}")
        map_class = row.get("map_class")
        if not isinstance(map_class, str) or not map_class:
            raise ValueError("atlas row needs a map_class")
        grouped[(key, map_class)].append({
            "pair_key": key,
            "split": split,
            "pair_id": row.get("pair_id", f"{sender_id}->{receiver_id}"),
            "direction": row.get("direction", f"{sender_id}->{receiver_id}"),
            "map_class": map_class,
            "src_depth_frac": src_depth_frac,
            "dst_depth_frac": dst_depth_frac,
            "layer_offset": dst_depth_frac - src_depth_frac,
            "dim_ratio": target_dim / source_dim,
            "observed_delta_sym": observed,
            "seed": row.get("seed"),
        })

    observations: list[dict[str, Any]] = []
    for (key, map_class), group in sorted(grouped.items()):
        first = group[0]
        observations.append({
            **{name: first[name] for name in (
                "pair_key", "split", "pair_id", "direction", "map_class", *_SCALAR_FEATURES,
            )},
            "observed_delta_sym": float(np.mean([row["observed_delta_sym"] for row in group])),
            "n_seed_rows": len(group),
            "seeds": sorted({row["seed"] for row in group if row["seed"] is not None}),
        })
    return observations


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite numeric")
    return result


def _matrix(rows: Sequence[Mapping[str, Any]], direction_categories: Sequence[str], map_categories: Sequence[str]) -> np.ndarray:
    matrix: list[list[float]] = []
    for row in rows:
        direction = row.get("direction")
        map_class = row.get("map_class")
        values = [_number(row.get(name), name) for name in _SCALAR_FEATURES]
        values.extend(1.0 if direction == category else 0.0 for category in direction_categories)
        values.extend(1.0 if map_class == category else 0.0 for category in map_categories)
        matrix.append(values)
    return np.asarray(matrix, dtype=np.float64)


def fit_pair_predictor(train_observations: Sequence[Mapping[str, Any]], *, l2: float = 1e-6) -> dict[str, Any]:
    rows = list(train_observations)
    if len(rows) < 2:
        raise ValueError("at least two training observations are required")
    if not math.isfinite(float(l2)) or l2 <= 0:
        raise ValueError("l2 must be finite and positive")
    if any(row.get("split") != "fit" for row in rows):
        raise ValueError("fit_pair_predictor accepts only observations with split='fit'")
    if any(not isinstance(row.get("pair_key"), str) or not row["pair_key"] for row in rows):
        raise ValueError("every training observation needs a non-empty pair_key")
    pair_keys = sorted({row["pair_key"] for row in rows})
    direction_categories = sorted({str(row.get("direction", "")) for row in rows})
    map_categories = sorted({str(row.get("map_class", "")) for row in rows})
    if not all(direction_categories) or not all(map_categories):
        raise ValueError("every training observation needs direction and map_class")
    feature_names = [*_SCALAR_FEATURES]
    feature_names.extend(f"dir={value}" for value in direction_categories)
    feature_names.extend(f"map={value}" for value in map_categories)
    x = _matrix(rows, direction_categories, map_categories)
    y = np.asarray([_number(row.get("observed_delta_sym"), "observed_delta_sym") for row in rows], dtype=np.float64)
    design = np.column_stack((np.ones(len(rows), dtype=np.float64), x))
    penalty = np.eye(design.shape[1], dtype=np.float64) * float(l2)
    penalty[0, 0] = 0.0
    try:
        coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    except np.linalg.LinAlgError as exc:
        raise ValueError("pair predictor fit is singular") from exc
    if not np.isfinite(coefficients).all():
        raise ValueError("pair predictor fit produced non-finite coefficients")
    return {
        "schema": PREDICTOR_SCHEMA,
        "feature_names": ["intercept", *feature_names],
        "coefficients": coefficients.tolist(),
        "direction_categories": direction_categories,
        "map_categories": map_categories,
        "train_pair_keys": pair_keys,
        "training_row_count": len(rows),
        "fit_target_median": float(np.median(y)),
        "l2": float(l2),
    }


def _predict(model: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    direction_categories = model.get("direction_categories")
    map_categories = model.get("map_categories")
    coefficients = np.asarray(model.get("coefficients"), dtype=np.float64)
    if not isinstance(direction_categories, list) or not isinstance(map_categories, list):
        raise ValueError("predictor has invalid categorical schema")
    x = np.column_stack((np.ones(len(rows), dtype=np.float64), _matrix(rows, direction_categories, map_categories)))
    if x.shape[1] != coefficients.size:
        raise ValueError("predictor coefficient count does not match its feature schema")
    predictions = x @ coefficients
    if not np.isfinite(predictions).all():
        raise ValueError("pair predictor produced non-finite values")
    return predictions


def evaluate_pair_prediction(
    model: Mapping[str, Any],
    heldout_observations: Sequence[Mapping[str, Any]],
    *,
    seeds: Sequence[int],
) -> dict[str, Any]:
    rows = list(heldout_observations)
    if len(rows) < 2:
        raise ValueError("at least two held-out observations are required")
    if any(row.get("split") != "holdout" for row in rows):
        raise ValueError("evaluate_pair_prediction accepts only observations with split='holdout'")
    train_keys = set(model.get("train_pair_keys", []))
    heldout_keys = {row.get("pair_key") for row in rows}
    if None in heldout_keys or not heldout_keys or train_keys & heldout_keys:
        raise ValueError("training and held-out pair keys must be non-empty and disjoint")
    seed_values = list(seeds)
    if not seed_values or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seed_values):
        raise ValueError("seeds must be a non-empty sequence of integers")
    if "fit_target_median" not in model:
        raise ValueError("predictor lacks a fit-only baseline; refit it on fit observations")
    baseline = _number(model["fit_target_median"], "fit_target_median")
    observed = np.asarray([_number(row.get("observed_delta_sym"), "observed_delta_sym") for row in rows], dtype=np.float64)
    predicted = _predict(model, rows)
    metrics = core.evaluate_prediction(predicted.tolist(), observed.tolist())
    metrics["constant_baseline_mae"] = float(np.mean(np.abs(observed - baseline)))
    metrics["mae_improvement_vs_constant"] = metrics["constant_baseline_mae"] - metrics["mae"]
    pair_keys = sorted(heldout_keys)
    pair_indices = {
        pair_key: np.asarray([index for index, row in enumerate(rows) if row["pair_key"] == pair_key], dtype=np.int64)
        for pair_key in pair_keys
    }
    if any(indices.size == 0 for indices in pair_indices.values()):
        raise ValueError("every held-out pair must contain at least one observation")
    leave_one_out: list[dict[str, Any]] = []
    for omitted in pair_keys:
        remaining = [pair_indices[key] for key in pair_keys if key != omitted]
        if not remaining:
            continue
        keep = np.concatenate(remaining)
        leave_mae = float(np.mean(np.abs(observed[keep] - predicted[keep])))
        leave_baseline_mae = float(np.mean(np.abs(observed[keep] - baseline)))
        leave_one_out.append({
            "omitted_pair_key": omitted,
            "n": int(keep.size),
            "mae": leave_mae,
            "constant_baseline_mae": leave_baseline_mae,
            "mae_improvement_vs_constant": leave_baseline_mae - leave_mae,
        })
    bootstrap_by_seed: list[dict[str, Any]] = []
    for seed in seed_values:
        rng = np.random.default_rng(seed)
        mae_values = np.empty(2000, dtype=np.float64)
        improvement_values = np.empty(2000, dtype=np.float64)
        rho_values = np.empty(2000, dtype=np.float64)
        for index in range(2000):
            sampled_pairs = rng.choice(pair_keys, size=len(pair_keys), replace=True).tolist()
            picks = np.concatenate([pair_indices[key] for key in sampled_pairs])
            sample_metrics = core.evaluate_prediction(predicted[picks].tolist(), observed[picks].tolist())
            mae_values[index] = sample_metrics["mae"]
            sample_baseline_mae = float(np.mean(np.abs(observed[picks] - baseline)))
            improvement_values[index] = sample_baseline_mae - sample_metrics["mae"]
            rho_values[index] = sample_metrics["spearman_rho"]
        bootstrap_by_seed.append({
            "seed": seed,
            "resampling_unit": "heldout_pair_key",
            "n_clusters": len(pair_keys),
            "n_resamples": 2000,
            "mae": {
                "mean": float(np.mean(mae_values)),
                "low": float(np.quantile(mae_values, 0.025)),
                "high": float(np.quantile(mae_values, 0.975)),
            },
            "spearman_rho": {
                "mean": float(np.mean(rho_values)),
                "low": float(np.quantile(rho_values, 0.025)),
                "high": float(np.quantile(rho_values, 0.975)),
            },
            "mae_improvement_vs_constant": {
                "mean": float(np.mean(improvement_values)),
                "low": float(np.quantile(improvement_values, 0.025)),
                "high": float(np.quantile(improvement_values, 0.975)),
            },
        })
    return {
        "schema": "neuralese.relay-atlas-pair-prediction.v2",
        "metrics": metrics,
        "constant_baseline": {"method": "fit_median", "value": baseline},
        "bootstrap_by_seed": bootstrap_by_seed,
        "leave_one_pair_out": leave_one_out,
        "train_pair_count": len(train_keys),
        "heldout_pair_count": len(heldout_keys),
        "heldout_pair_keys": sorted(heldout_keys),
    }
