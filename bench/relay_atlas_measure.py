#!/usr/bin/env python3
"""Zero-shot prefix-relay measurement for the Relay Atlas development pilot."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

try:
    from . import relay_atlas_core as core
    from .causal_relay_stats import symmetric_swap_contrast
except ImportError:
    import relay_atlas_core as core
    from causal_relay_stats import symmetric_swap_contrast

PILOT_SEEDS = (20261227, 20261228, 20261229, 20261230, 20261231)
SOURCE_LAYERS = (6, 12, 18, 22)
DEST_LAYERS = (6, 12, 18, 22)
DEFAULT_SPLIT_ID = "relay-atlas-dev-v1"
DEFAULT_SOURCE_COMMIT = "0000000"


class _Totals:
    def __init__(self) -> None:
        self.target_sum = 0.0
        self.margin_sum = 0.0
        self.n = 0

    def add(self, target_logprob: float, alternate_logprob: float) -> None:
        if not (math.isfinite(target_logprob) and math.isfinite(alternate_logprob)):
            raise ValueError("control log-probabilities must be finite")
        self.target_sum += float(target_logprob)
        self.margin_sum += float(target_logprob - alternate_logprob)
        self.n += 1

    def summary(self) -> dict[str, Any]:
        if self.n <= 0:
            raise ValueError("control collected no samples")
        mean_target = self.target_sum / self.n
        mean_margin = self.margin_sum / self.n
        return {
            "mean_target_logprob": mean_target,
            "mean_target_minus_alternate": mean_margin,
            "mean_margin": mean_margin,
            "n": self.n,
            "sample_count": self.n,
        }


class _Context:
    def __init__(self, models: Mapping[str, Any]) -> None:
        self.models = models
        self._boundaries: dict[tuple[str, int, str], np.ndarray] = {}
        self._scores: dict[tuple[str, int, str, str], tuple[float, float]] = {}

    def boundary(self, model: Any, text: str, layer: int, *, min_rows: int = 1) -> np.ndarray:
        key = (model.id, int(layer), text)
        cached = self._boundaries.get(key)
        if cached is None:
            result = np.asarray(model.boundary(text, int(layer)), dtype=np.float32)
            if result.ndim != 2 or result.shape[1] != model.hidden_dim:
                raise ValueError(
                    f"boundary width mismatch for {model.id} at layer {layer}: "
                    f"got {result.shape}, expected hidden_dim={model.hidden_dim}"
                )
            if not np.isfinite(result).all():
                raise ValueError(f"non-finite boundary for {model.id} at layer {layer}")
            self._boundaries[key] = result
            cached = result
        if cached.shape[0] < min_rows:
            raise ValueError(
                f"prompt has {cached.shape[0]} tokenized positions; need at least {min_rows} "
                f"for {model.id} at layer {layer}"
            )
        return cached

    def _score_result(
        self,
        receiver: Any,
        result: Any,
        target_id: int,
        alternate_id: int,
        item_id: str,
    ) -> tuple[float, float]:
        logprobs = np.asarray(result, dtype=np.float64)
        if logprobs.ndim != 1 or logprobs.size == 0 or not np.isfinite(logprobs).all():
            raise ValueError(f"invalid vocabulary log-probabilities for {receiver.id}")
        return _logprob_pair(
            logprobs, target_id, alternate_id, model_id=receiver.id, item_id=item_id,
        )

    def scored_pair(
        self,
        receiver: Any,
        item: Mapping[str, Any],
        dst_layer: int,
        prefix_slots: Optional[np.ndarray],
        target_id: int,
        alternate_id: int,
    ) -> tuple[float, float]:
        boundary = self.boundary(receiver, str(item["receiver_prompt"]), dst_layer, min_rows=1)
        if prefix_slots is None:
            digest = "none"
            slots = None
        else:
            slots = np.asarray(prefix_slots, dtype=np.float32)
            if slots.shape != (4, receiver.hidden_dim) or not np.isfinite(slots).all():
                raise ValueError(f"invalid mapped prefix slots for {receiver.id}: {slots.shape}")
            digest = hashlib.sha256(np.ascontiguousarray(slots, dtype="<f4").tobytes()).hexdigest()
        key = (receiver.id, int(dst_layer), str(item["id"]), digest)
        cached = self._scores.get(key)
        if cached is None:
            result = receiver.logprobs_from_boundary(boundary, int(dst_layer), slots)
            cached = self._score_result(receiver, result, target_id, alternate_id, str(item["id"]))
            self._scores[key] = cached
        return cached

    def direct_scored_pair(
        self,
        receiver: Any,
        text: str,
        dst_layer: int,
        target_id: int,
        alternate_id: int,
        item_id: str,
    ) -> tuple[float, float]:
        boundary = self.boundary(receiver, text, dst_layer, min_rows=1)
        result = receiver.logprobs_from_boundary(boundary, int(dst_layer), None)
        return self._score_result(receiver, result, target_id, alternate_id, item_id)


def _validate_layers(values: Sequence[int], name: str) -> tuple[int, ...]:
    result = tuple(values)
    if not result or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in result):
        raise ValueError(f"{name} must be a non-empty sequence of non-negative ints")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must be unique")
    return result


def _validate_suite(suite: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any]]]]:
    if not isinstance(suite, Mapping):
        raise ValueError("suite must be a mapping")
    alignment = suite.get("alignment")
    if not isinstance(alignment, Mapping):
        raise ValueError("suite.alignment must be a mapping")
    for split in ("fit", "val"):
        rows = alignment.get(split)
        if not isinstance(rows, list) or len(rows) < 2:
            raise ValueError(f"suite.alignment.{split} needs at least two rows")
        for row in rows:
            if not isinstance(row, Mapping) or not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"suite.alignment.{split} rows need non-empty text")
    raw_items = suite.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("suite.items must be a non-empty list")
    required = ("id", "scenario_id", "sender_prompt", "receiver_prompt", "target", "alternate")
    items: list[dict[str, Any]] = []
    seen_ids = set()
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            raise ValueError("suite items must be objects")
        for key in required:
            if not isinstance(raw.get(key), str) or not raw[key].strip():
                raise ValueError(f"suite item missing non-empty {key}")
        if raw["id"] in seen_ids:
            raise ValueError(f"duplicate item id {raw['id']}")
        seen_ids.add(raw["id"])
        items.append(dict(raw))
    scenarios: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        scenarios.setdefault(item["scenario_id"], []).append(item)
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for scenario_id in sorted(scenarios):
        members = scenarios[scenario_id]
        if len(members) != 2:
            raise ValueError(f"scenario {scenario_id} must contain exactly two items")
        pairs.append((members[0], members[1]))
    return items, pairs


def _alignment_states(
    model: Any,
    fit_texts: Sequence[str],
    val_texts: Sequence[str],
    layers: Sequence[int],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    output: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if callable(getattr(model, "last_token_states", None)):
        fit_states = model.last_token_states(list(fit_texts), list(layers))
        val_states = model.last_token_states(list(val_texts), list(layers))
        for layer in layers:
            fit = np.asarray(fit_states[layer], dtype=np.float64)
            val = np.asarray(val_states[layer], dtype=np.float64)
            if fit.shape != (len(fit_texts), model.hidden_dim) or val.shape != (len(val_texts), model.hidden_dim):
                raise ValueError(f"alignment state shape mismatch for {model.id} at layer {layer}")
            if not np.isfinite(fit).all() or not np.isfinite(val).all():
                raise ValueError(f"non-finite alignment states for {model.id} at layer {layer}")
            output[layer] = (fit, val)
        return output
    for layer in layers:
        fit_rows = []
        val_rows = []
        for text in fit_texts:
            boundary = np.asarray(model.boundary(text, layer), dtype=np.float64)
            if boundary.ndim != 2 or boundary.shape[1] != model.hidden_dim or not np.isfinite(boundary).all():
                raise ValueError(f"invalid alignment boundary for {model.id} at layer {layer}")
            fit_rows.append(boundary[-1])
        for text in val_texts:
            boundary = np.asarray(model.boundary(text, layer), dtype=np.float64)
            if boundary.ndim != 2 or boundary.shape[1] != model.hidden_dim or not np.isfinite(boundary).all():
                raise ValueError(f"invalid alignment boundary for {model.id} at layer {layer}")
            val_rows.append(boundary[-1])
        output[layer] = (np.stack(fit_rows), np.stack(val_rows))
    return output


def _target_ids(models: Mapping[str, Any], items: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], tuple[int, int]]:
    result: dict[tuple[str, str], tuple[int, int]] = {}
    for model_id in sorted(models):
        model = models[model_id]
        for item in items:
            target = model.token_id(str(item["target"]))
            alternate = model.token_id(str(item["alternate"]))
            for value in (target, alternate):
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
                    raise ValueError(f"invalid answer token id for {model_id}: {value!r}")
            target_id, alternate_id = int(target), int(alternate)
            if target_id == alternate_id:
                raise ValueError(f"target and alternate share token id {target_id} for {model_id}")
            result[(model_id, str(item["id"]))] = (target_id, alternate_id)
    return result


def _logprob_pair(
    logprobs: np.ndarray,
    target_id: int,
    alternate_id: int,
    *,
    model_id: str,
    item_id: str,
) -> tuple[float, float]:
    if max(target_id, alternate_id) >= logprobs.size:
        raise ValueError(
            f"answer token id out of range for {model_id} item {item_id}: "
            f"max id {max(target_id, alternate_id)} >= vocab {logprobs.size}"
        )
    return float(logprobs[target_id]), float(logprobs[alternate_id])


def _mapped_slots(
    ctx: _Context,
    sender: Any,
    receiver: Any,
    items: Sequence[Mapping[str, Any]],
    src_layer: int,
    fit: core.AtlasMap,
) -> dict[str, np.ndarray]:
    slots: dict[str, np.ndarray] = {}
    for item in items:
        boundary = ctx.boundary(sender, str(item["sender_prompt"]), src_layer, min_rows=5)
        raw = boundary[-4:].astype(np.float64)
        mapped = np.asarray(fit.apply(raw), dtype=np.float32)
        if mapped.shape != (4, receiver.hidden_dim) or not np.isfinite(mapped).all():
            raise ValueError(
                f"mapped prefix shape/value mismatch from {sender.id} to {receiver.id}: {mapped.shape}"
            )
        slots[str(item["id"])] = mapped
    return slots


def _evaluate_map(
    ctx: _Context,
    receiver: Any,
    items: Sequence[Mapping[str, Any]],
    scenario_pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    dst_layer: int,
    slots: Mapping[str, np.ndarray],
    token_ids: Mapping[tuple[str, str], tuple[int, int]],
    random_totals: Optional[_Totals] = None,
) -> float:
    own: dict[str, tuple[float, float]] = {}
    for item in items:
        item_id = str(item["id"])
        target_id, alternate_id = token_ids[(receiver.id, item_id)]
        scored = ctx.scored_pair(receiver, item, dst_layer, slots[item_id], target_id, alternate_id)
        own[item_id] = scored
        if random_totals is not None:
            random_totals.add(*scored)
    contrasts = []
    for first, second in scenario_pairs:
        first_id, second_id = str(first["id"]), str(second["id"])
        first_target, first_alt = token_ids[(receiver.id, first_id)]
        second_target, second_alt = token_ids[(receiver.id, second_id)]
        swapped_first = ctx.scored_pair(
            receiver, first, dst_layer, slots[second_id], first_target, first_alt,
        )[0]
        swapped_second = ctx.scored_pair(
            receiver, second, dst_layer, slots[first_id], second_target, second_alt,
        )[0]
        contrasts.append(symmetric_swap_contrast(
            own[first_id][0],
            swapped_first,
            own[second_id][0],
            swapped_second,
        ))
    delta = float(np.mean(contrasts))
    if not math.isfinite(delta):
        raise ValueError("non-finite symmetric swap contrast")
    return delta


def _write_arrays(cache_dir: Path, key: str, fit_src, fit_tgt, val_src, val_tgt) -> str:
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16] + ".npz"
    path = cache_dir / name
    np.savez(
        path,
        fit_source=np.asarray(fit_src, dtype=np.float64),
        fit_target=np.asarray(fit_tgt, dtype=np.float64),
        val_source=np.asarray(val_src, dtype=np.float64),
        val_target=np.asarray(val_tgt, dtype=np.float64),
    )
    return name


def measure_pilot(
    suite: Mapping[str, Any],
    models: Mapping[str, Any],
    *,
    seeds: Sequence[int] = PILOT_SEEDS,
    source_layers: Sequence[int] = SOURCE_LAYERS,
    dest_layers: Sequence[int] = DEST_LAYERS,
    map_classes: Sequence[str] = core.VALID_MAP_CLASSES,
    ridge_grid: Sequence[float] = core.RIDGE_MULT_GRID,
    cache_dir: Optional[Path | str] = None,
    split_id: str = DEFAULT_SPLIT_ID,
    source_commit: str = DEFAULT_SOURCE_COMMIT,
) -> dict[str, Any]:
    """Measure two-family zero-shot prefix relay on the fresh development suite."""
    if not isinstance(models, Mapping) or len(models) < 2:
        raise ValueError("models must contain at least two independent families")
    for model_id, model in models.items():
        if getattr(model, "id", None) != model_id:
            raise ValueError(f"models key {model_id!r} does not match model.id")
        if not isinstance(getattr(model, "hidden_dim", None), int) or model.hidden_dim < 1:
            raise ValueError(f"model {model_id} needs positive hidden_dim")
        if not isinstance(getattr(model, "num_layers", None), int) or model.num_layers < 1:
            raise ValueError(f"model {model_id} needs positive num_layers")

    seed_values = tuple(seeds)
    if not seed_values or any(isinstance(s, bool) or not isinstance(s, int) for s in seed_values):
        raise ValueError("seeds must be a non-empty sequence of ints")
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("seeds must be unique")
    src_layers = _validate_layers(source_layers, "source_layers")
    dst_layers = _validate_layers(dest_layers, "dest_layers")
    classes = tuple(map_classes)
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("map_classes must be non-empty and unique")
    for name in classes:
        if name not in core.VALID_MAP_CLASSES:
            raise ValueError(f"unknown map_class {name!r}")
    grid = tuple(float(value) for value in ridge_grid)
    if not grid or any((not math.isfinite(value)) or value <= 0.0 for value in grid):
        raise ValueError("ridge_grid must contain finite positive values")
    for name, layers, models_subset in (("source_layers", src_layers, models), ("dest_layers", dst_layers, models)):
        for model_id in sorted(models_subset):
            limit = models_subset[model_id].num_layers
            if any(layer > limit for layer in layers):
                raise ValueError(f"{name} contains a layer above num_layers for {model_id}")
    alignment = suite.get("alignment", {})
    fit_texts = [str(row["text"]) for row in alignment.get("fit", [])]
    val_texts = [str(row["text"]) for row in alignment.get("val", [])]
    items, scenario_pairs = _validate_suite(suite)
    token_ids = _target_ids(models, items)
    ordered_models = sorted(models)

    ctx = _Context(models)
    alignment_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for model_id in ordered_models:
        model = models[model_id]
        needed = sorted(set(src_layers) | set(dst_layers))
        states = _alignment_states(model, fit_texts, val_texts, needed)
        for layer, pair in states.items():
            alignment_cache[(model_id, layer)] = pair

    cache_root = Path(cache_dir).expanduser().resolve() if cache_dir is not None else None
    controls = {name: _Totals() for name in ("text", "no_sender", "shuffled_sender", "random_map")}

    # Sender-independent receiver control: no sender at all.
    for receiver_id in ordered_models:
        receiver = models[receiver_id]
        for dst_layer in dst_layers:
            for item in items:
                target_id, alternate_id = token_ids[(receiver_id, str(item["id"]))]
                target, alternate = ctx.scored_pair(
                    receiver, item, dst_layer, None, target_id, alternate_id,
                )
                controls["no_sender"].add(target, alternate)

    # Deterministic cross-item permutation for the shuffled-sender control.
    item_ids = [str(item["id"]) for item in sorted(items, key=lambda row: str(row["id"]))]
    offset = 7 if len(item_ids) > 7 else 1
    rotated = {item_id: item_ids[(index + offset) % len(item_ids)] for index, item_id in enumerate(item_ids)}
    ref_class = "orthogonal" if "orthogonal" in classes else classes[0]

    payload_pairs = []
    for sender_id in ordered_models:
        for receiver_id in ordered_models:
            if sender_id == receiver_id:
                continue
            sender = models[sender_id]
            receiver = models[receiver_id]
            sender_desc = {
                "id": sender.id,
                "revision": sender.revision,
                "hidden_dim": sender.hidden_dim,
                "num_layers": sender.num_layers,
            }
            receiver_desc = {
                "id": receiver.id,
                "revision": receiver.revision,
                "hidden_dim": receiver.hidden_dim,
                "num_layers": receiver.num_layers,
            }
            pair_id = f"{sender_id}->{receiver_id}"
            # Text control: receiver reads the sender clue text, no latent prefix.
            for dst_layer in dst_layers:
                for item in items:
                    combined = f"{item['sender_prompt']}\n{item['receiver_prompt']}"
                    target_id, alternate_id = token_ids[(receiver_id, str(item["id"]))]
                    target, alternate = ctx.direct_scored_pair(
                        receiver, combined, dst_layer, target_id, alternate_id, str(item["id"]),
                    )
                    controls["text"].add(target, alternate)

            cells = []
            for src_layer in src_layers:
                fit_src, val_src = alignment_cache[(sender_id, src_layer)]
                src_slots: dict[int, dict[str, np.ndarray]] = {}
                for dst_layer in dst_layers:
                    fit_tgt, val_tgt = alignment_cache[(receiver_id, dst_layer)]
                    observed: dict[str, float] = {}
                    seed_values_by_class: dict[str, list[float]] = {}

                    def evaluate_fit(fit_obj: core.AtlasMap, *, collect_random: bool) -> tuple[float, dict[str, np.ndarray]]:
                        slots = _mapped_slots(ctx, sender, receiver, items, src_layer, fit_obj)
                        delta = _evaluate_map(
                            ctx,
                            receiver,
                            items,
                            scenario_pairs,
                            dst_layer,
                            slots,
                            token_ids,
                            random_totals=controls["random_map"] if collect_random else None,
                        )
                        return delta, slots

                    reference_fit: Optional[core.AtlasMap] = None
                    for map_class in classes:
                        if map_class == "random_orthogonal":
                            deltas = []
                            for seed in seed_values:
                                fit_obj = core.fit_atlas_map(
                                    map_class,
                                    fit_src,
                                    fit_tgt,
                                    val_source=val_src,
                                    val_target=val_tgt,
                                    ridge_grid=grid,
                                    seed=core.cell_seed(seed, f"{pair_id}|{pair_id}|{src_layer}|{dst_layer}|{map_class}"),
                                )
                                delta, _ = evaluate_fit(fit_obj, collect_random=True)
                                deltas.append(delta)
                                if reference_fit is None:
                                    reference_fit = fit_obj
                            observed[map_class] = float(np.mean(deltas))
                            seed_values_by_class[map_class] = deltas
                        else:
                            fit_obj = core.fit_atlas_map(
                                map_class,
                                fit_src,
                                fit_tgt,
                                val_source=val_src,
                                val_target=val_tgt,
                                ridge_grid=grid,
                                seed=core.cell_seed(seed_values[0], f"{pair_id}|{pair_id}|{src_layer}|{dst_layer}|{map_class}"),
                            )
                            delta, slots = evaluate_fit(fit_obj, collect_random=False)
                            observed[map_class] = delta
                            seed_values_by_class[map_class] = [delta] * len(seed_values)
                            if map_class == ref_class:
                                reference_fit = fit_obj
                                src_slots[(src_layer, dst_layer)] = slots
                            elif reference_fit is None:
                                reference_fit = fit_obj
                                src_slots[(src_layer, dst_layer)] = slots

                    # Shuffled sender control uses the same reference map with a deterministic
                    # cross-item latent permutation. Evaluate it once per cell.
                    if reference_fit is None:
                        raise ValueError("no map classes available for shuffled control")
                    if (src_layer, dst_layer) not in src_slots:
                        ref_slots = _mapped_slots(ctx, sender, receiver, items, src_layer, reference_fit)
                    else:
                        ref_slots = src_slots[(src_layer, dst_layer)]
                    for item in items:
                        item_id = str(item["id"])
                        target_id, alternate_id = token_ids[(receiver_id, item_id)]
                        target, alternate = ctx.scored_pair(
                            receiver, item, dst_layer, ref_slots[rotated[item_id]], target_id, alternate_id,
                        )
                        controls["shuffled_sender"].add(target, alternate)

                    # random_map control must exist even if random_orthogonal is absent from map_classes.
                    if "random_orthogonal" not in classes:
                        random_fit = core.fit_atlas_map(
                            "random_orthogonal",
                            fit_src,
                            fit_tgt,
                            val_source=val_src,
                            val_target=val_tgt,
                            ridge_grid=grid,
                            seed=core.cell_seed(seed_values[0], f"{pair_id}|{pair_id}|{src_layer}|{dst_layer}|random_orthogonal"),
                        )
                        evaluate_fit(random_fit, collect_random=True)

                    cell: dict[str, Any] = {
                        "src_layer": int(src_layer),
                        "dst_layer": int(dst_layer),
                        "observed_delta_sym": observed,
                        "seed_delta_sym": seed_values_by_class,
                    }
                    if cache_root is None:
                        cell["fit"] = {"source": fit_src.tolist(), "target": fit_tgt.tolist()}
                        cell["val"] = {"source": val_src.tolist(), "target": val_tgt.tolist()}
                    else:
                        cell["arrays_npz"] = _write_arrays(
                            cache_root,
                            f"{pair_id}|{src_layer}|{dst_layer}",
                            fit_src,
                            fit_tgt,
                            val_src,
                            val_tgt,
                        )
                    cells.append(cell)
            payload_pairs.append({
                "pair_id": pair_id,
                "direction": pair_id,
                "sender": sender_desc,
                "receiver": receiver_desc,
                "cells": cells,
            })

    manifest = [
        {
            "id": models[model_id].id,
            "revision": models[model_id].revision,
            "hidden_dim": models[model_id].hidden_dim,
            "num_layers": models[model_id].num_layers,
        }
        for model_id in ordered_models
    ]
    payload = {
        "schema": core.ATLAS_INPUT_SCHEMA,
        "split_id": split_id,
        "source_commit": source_commit,
        "model_manifest": manifest,
        "seeds": list(seed_values),
        "map_classes": list(classes),
        "ridge_grid": list(grid),
        "pairs": payload_pairs,
    }
    control_summary = {name: totals.summary() for name, totals in controls.items()}
    return {"payload": payload, "controls": control_summary}
