#!/usr/bin/env python3
"""Zero-shot prefix-relay measurement for the Relay Atlas development pilot."""
from __future__ import annotations

import hashlib
import json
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
CHECKPOINT_SCHEMA = "neuralese.relay-atlas-measure-checkpoint.v1"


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

    def to_state(self) -> dict[str, Any]:
        return {"target_sum": self.target_sum, "margin_sum": self.margin_sum, "n": self.n}

    def load_state(self, state: Mapping[str, Any]) -> None:
        target_sum = state.get("target_sum")
        margin_sum = state.get("margin_sum")
        n = state.get("n")
        if (
            isinstance(n, bool) or not isinstance(n, int) or n < 0
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in (target_sum, margin_sum))
        ):
            raise ValueError("invalid checkpoint control totals")
        self.target_sum = float(target_sum)
        self.margin_sum = float(margin_sum)
        self.n = int(n)


def _checkpoint_signature(
    suite: Mapping[str, Any],
    models: Mapping[str, Any],
    seeds: Sequence[int],
    source_layers: Sequence[int],
    dest_layers: Sequence[int],
    map_classes: Sequence[str],
    ridge_grid: Sequence[float],
    split_id: str,
) -> str:
    payload = {
        "suite": suite,
        "models": [
            {
                "id": models[model_id].id,
                "revision": models[model_id].revision,
                "hidden_dim": models[model_id].hidden_dim,
                "num_layers": models[model_id].num_layers,
            }
            for model_id in sorted(models)
        ],
        "seeds": list(seeds),
        "source_layers": list(source_layers),
        "dest_layers": list(dest_layers),
        "map_classes": list(map_classes),
        "ridge_grid": list(ridge_grid),
        "split_id": split_id,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _write_checkpoint_state(root: Path, state: Mapping[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    target = root / "state.json"
    temp = root / "state.json.tmp"
    temp.write_text(json.dumps(state, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(target)


def _save_checkpoint_arrays(
    root: Path,
    *,
    boundaries: Mapping[tuple[str, int, str], np.ndarray],
    alignment: Mapping[tuple[str, int], tuple[np.ndarray, np.ndarray]],
) -> tuple[list[list[Any]], list[list[Any]]]:
    root.mkdir(parents=True, exist_ok=True)
    boundary_items = sorted(boundaries.items(), key=lambda item: (item[0][0], item[0][1], item[0][2]))
    boundary_meta = [[key[0], int(key[1]), key[2]] for key, _ in boundary_items]
    np.savez(
        root / "boundaries.npz",
        **{f"b{i}": np.asarray(value, dtype=np.float32) for i, (_, value) in enumerate(boundary_items)},
    )
    alignment_items = sorted(alignment.items(), key=lambda item: (item[0][0], int(item[0][1])))
    alignment_meta = [[key[0], int(key[1])] for key, _ in alignment_items]
    arrays: dict[str, np.ndarray] = {}
    for i, (_, (fit, val)) in enumerate(alignment_items):
        arrays[f"fit{i}"] = np.asarray(fit, dtype=np.float64)
        arrays[f"val{i}"] = np.asarray(val, dtype=np.float64)
    np.savez(root / "alignment.npz", **arrays)
    return boundary_meta, alignment_meta


def _load_checkpoint_boundaries(root: Path, meta: Sequence[Sequence[Any]]) -> dict[tuple[str, int, str], np.ndarray]:
    data = np.load(root / "boundaries.npz")
    result: dict[tuple[str, int, str], np.ndarray] = {}
    for i, record in enumerate(meta):
        if not isinstance(record, list) or len(record) != 3:
            raise ValueError("invalid checkpoint boundary metadata")
        result[(str(record[0]), int(record[1]), str(record[2]))] = np.asarray(data[f"b{i}"], dtype=np.float32)
    return result


def _load_checkpoint_alignment(root: Path, meta: Sequence[Sequence[Any]]) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    data = np.load(root / "alignment.npz")
    result: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for i, record in enumerate(meta):
        if not isinstance(record, list) or len(record) != 2:
            raise ValueError("invalid checkpoint alignment metadata")
        result[(str(record[0]), int(record[1]))] = (
            np.asarray(data[f"fit{i}"], dtype=np.float64),
            np.asarray(data[f"val{i}"], dtype=np.float64),
        )
    return result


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

    @staticmethod
    def _slot_digest(receiver: Any, prefix_slots: Optional[np.ndarray]) -> str:
        if prefix_slots is None:
            return "none"
        slots = np.asarray(prefix_slots, dtype=np.float32)
        if slots.shape != (4, receiver.hidden_dim) or not np.isfinite(slots).all():
            raise ValueError(f"invalid mapped prefix slots for {receiver.id}: {slots.shape}")
        return hashlib.sha256(np.ascontiguousarray(slots, dtype="<f4").tobytes()).hexdigest()

    def prefill_boundaries(self, model: Any, texts: Sequence[str], layers: Sequence[int]) -> None:
        layer_values = [int(layer) for layer in layers]
        unique_texts = list(dict.fromkeys(str(text) for text in texts))
        todo = [
            text for text in unique_texts
            if any((model.id, layer, text) not in self._boundaries for layer in layer_values)
        ]
        if not todo:
            return
        batch_fn = getattr(model, "boundaries_batch", None)
        if callable(batch_fn):
            outputs = batch_fn(todo, layer_values)
        else:
            outputs = [
                {layer: model.boundary(text, layer) for layer in layer_values}
                for text in todo
            ]
        if len(outputs) != len(todo):
            raise ValueError(f"batched boundary count mismatch for {model.id}")
        for text, output in zip(todo, outputs):
            for layer in layer_values:
                key = (model.id, layer, text)
                result = np.asarray(output[layer], dtype=np.float32)
                if result.ndim != 2 or result.shape[1] != model.hidden_dim or not np.isfinite(result).all():
                    raise ValueError(f"boundary width mismatch for {model.id} at layer {layer}")
                existing = self._boundaries.get(key)
                if existing is not None and not np.array_equal(existing, result):
                    raise ValueError(f"conflicting cached boundary for {model.id} at layer {layer}")
                self._boundaries[key] = result

    def score_requests(
        self,
        requests: Sequence[Mapping[str, Any]],
    ) -> list[tuple[float, float]]:
        """Score many receiver requests, batching model calls and caching only scored pairs."""
        results: list[Optional[tuple[float, float]]] = [None] * len(requests)
        pending: dict[str, list[tuple[int, tuple[str, int, str, str], Mapping[str, Any], str]]] = {}
        for index, request in enumerate(requests):
            receiver = request["receiver"]
            layer = int(request["dst_layer"])
            item_id = str(request["item_id"])
            slots = request.get("prefix_slots")
            digest = self._slot_digest(receiver, slots)
            key = (receiver.id, layer, item_id, digest)
            cached = self._scores.get(key)
            if cached is not None:
                results[index] = cached
                continue
            pending.setdefault(receiver.id, []).append((index, key, request, digest))
        for receiver_id, entries in pending.items():
            receiver = entries[0][2]["receiver"]
            unique_entries: dict[tuple[str, int, str, str], tuple[Mapping[str, Any], str]] = {}
            positions: dict[tuple[str, int, str, str], list[int]] = {}
            for index, key, request, digest in entries:
                unique_entries[key] = (request, digest)
                positions.setdefault(key, []).append(index)
            cases = []
            ordered_keys = list(unique_entries)
            for key in ordered_keys:
                request, _ = unique_entries[key]
                boundary = self.boundary(
                    receiver,
                    str(request["prompt_text"]),
                    int(request["dst_layer"]),
                    min_rows=1,
                )
                cases.append((
                    boundary,
                    int(request["dst_layer"]),
                    request.get("prefix_slots"),
                    int(request["target_id"]),
                    int(request["alternate_id"]),
                ))
            batch_fn = getattr(receiver, "score_pairs_batch", None)
            if callable(batch_fn):
                pairs = batch_fn(cases)
            else:
                pairs = []
                for (boundary, layer, slots, target_id, alternate_id), key in zip(cases, ordered_keys):
                    logprobs = receiver.logprobs_from_boundary(boundary, layer, slots)
                    pairs.append(self._score_result(
                        receiver,
                        logprobs,
                        target_id,
                        alternate_id,
                        str(unique_entries[key][0]["item_id"]),
                    ))
            if len(pairs) != len(cases):
                raise ValueError(f"batched scoring count mismatch for {receiver_id}")
            for key, pair in zip(ordered_keys, pairs):
                if (
                    not isinstance(pair, (tuple, list))
                    or len(pair) != 2
                    or not all(isinstance(value, (int, float, np.floating)) and not isinstance(value, bool) and math.isfinite(float(value)) for value in pair)
                ):
                    raise ValueError(f"invalid scored pair for {receiver_id}")
                scored = (float(pair[0]), float(pair[1]))
                self._scores[key] = scored
                for index in positions[key]:
                    results[index] = scored
        return [pair for pair in results if pair is not None]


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


def _score_request(
    receiver: Any,
    item: Mapping[str, Any],
    receiver_id: str,
    dst_layer: int,
    slots: Optional[np.ndarray],
    token_ids: Mapping[tuple[str, str], tuple[int, int]],
    *,
    prompt_text: Optional[str] = None,
    cache_id: Optional[str] = None,
) -> dict[str, Any]:
    item_id = str(item["id"])
    target_id, alternate_id = token_ids[(receiver_id, item_id)]
    return {
        "receiver": receiver,
        "prompt_text": str(item["receiver_prompt"]) if prompt_text is None else str(prompt_text),
        "item_id": item_id if cache_id is None else str(cache_id),
        "dst_layer": int(dst_layer),
        "prefix_slots": slots,
        "target_id": target_id,
        "alternate_id": alternate_id,
    }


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
    checkpoint_dir: Optional[Path | str] = None,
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
    cache_root = Path(cache_dir).expanduser().resolve() if cache_dir is not None else None
    checkpoint_root = Path(checkpoint_dir).expanduser().resolve() if checkpoint_dir is not None else None
    checkpoint_signature = (
        _checkpoint_signature(suite, models, seed_values, src_layers, dst_layers, classes, grid, split_id)
        if checkpoint_root is not None else None
    )
    controls = {name: _Totals() for name in ("text", "no_sender", "shuffled_sender", "random_map")}
    cells_state: dict[str, dict[str, Any]] = {}
    alignment_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    boundary_meta: list[list[Any]] = []
    alignment_meta: list[list[Any]] = []
    resumed_precomputed = False
    if checkpoint_root is not None and (checkpoint_root / "state.json").is_file():
        checkpoint_state = json.loads((checkpoint_root / "state.json").read_text(encoding="utf-8"))
        if not isinstance(checkpoint_state, dict) or checkpoint_state.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError("invalid Relay Atlas measurement checkpoint schema")
        if checkpoint_state.get("signature") != checkpoint_signature:
            raise ValueError("Relay Atlas measurement checkpoint signature mismatch")
        raw_cells = checkpoint_state.get("cells") or {}
        if not isinstance(raw_cells, dict):
            raise ValueError("invalid Relay Atlas checkpoint cells")
        cells_state = raw_cells
        if checkpoint_state.get("precomputed") is True:
            boundary_meta = checkpoint_state.get("boundary_meta") or []
            alignment_meta = checkpoint_state.get("alignment_meta") or []
            ctx._boundaries = _load_checkpoint_boundaries(checkpoint_root, boundary_meta)
            alignment_cache = _load_checkpoint_alignment(checkpoint_root, alignment_meta)
            saved_controls = checkpoint_state.get("controls") or {}
            for control_name, totals in controls.items():
                if control_name not in saved_controls:
                    raise ValueError(f"checkpoint missing control totals: {control_name}")
                totals.load_state(saved_controls[control_name])
            resumed_precomputed = True

    if not resumed_precomputed:
        for model_id in ordered_models:
            model = models[model_id]
            needed = sorted(set(src_layers) | set(dst_layers))
            states = _alignment_states(model, fit_texts, val_texts, needed)
            for layer, pair in states.items():
                alignment_cache[(model_id, layer)] = pair

        all_boundary_texts = list(dict.fromkeys(
            [str(item["sender_prompt"]) for item in items]
            + [str(item["receiver_prompt"]) for item in items]
            + [f"{item['sender_prompt']}\n{item['receiver_prompt']}" for item in items]
        ))
        all_boundary_layers = sorted(set(src_layers) | set(dst_layers))
        for model_id in ordered_models:
            ctx.prefill_boundaries(models[model_id], all_boundary_texts, all_boundary_layers)

        # Sender-independent receiver control: no sender at all.
        for receiver_id in ordered_models:
            receiver = models[receiver_id]
            requests = [
                _score_request(receiver, item, receiver_id, dst_layer, None, token_ids)
                for dst_layer in dst_layers for item in items
            ]
            for target, alternate in ctx.score_requests(requests):
                controls["no_sender"].add(target, alternate)

        # Text control: receiver reads the sender clue text, no latent prefix.
        for sender_id in ordered_models:
            for receiver_id in ordered_models:
                if sender_id == receiver_id:
                    continue
                receiver = models[receiver_id]
                text_requests = [
                    _score_request(
                        receiver, item, receiver_id, dst_layer, None, token_ids,
                        prompt_text=f"{item['sender_prompt']}\n{item['receiver_prompt']}",
                        cache_id=f"text:{item['id']}",
                    )
                    for dst_layer in dst_layers for item in items
                ]
                for target, alternate in ctx.score_requests(text_requests):
                    controls["text"].add(target, alternate)

        if checkpoint_root is not None:
            boundary_meta, alignment_meta = _save_checkpoint_arrays(
                checkpoint_root, boundaries=ctx._boundaries, alignment=alignment_cache,
            )
            _write_checkpoint_state(checkpoint_root, {
                "schema": CHECKPOINT_SCHEMA,
                "signature": checkpoint_signature,
                "precomputed": True,
                "boundary_meta": boundary_meta,
                "alignment_meta": alignment_meta,
                "controls": {name: totals.to_state() for name, totals in controls.items()},
                "cells": cells_state,
            })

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

            cells = []
            for src_layer in src_layers:
                fit_src, val_src = alignment_cache[(sender_id, src_layer)]
                for dst_layer in dst_layers:
                    fit_tgt, val_tgt = alignment_cache[(receiver_id, dst_layer)]
                    cell_key = f"{pair_id}|{int(src_layer)}|{int(dst_layer)}"
                    saved_cell = cells_state.get(cell_key)
                    if saved_cell is not None:
                        observed = {
                            str(key): float(value)
                            for key, value in (saved_cell.get("observed_delta_sym") or {}).items()
                        }
                        seed_values_by_class = {
                            str(key): [float(value) for value in values]
                            for key, values in (saved_cell.get("seed_delta_sym") or {}).items()
                        }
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
                        continue
                    entries_by_class: dict[str, list[dict[str, Any]]] = {}
                    for map_class in classes:
                        entries: list[dict[str, Any]] = []
                        seeds_for_class = seed_values if map_class == "random_orthogonal" else (seed_values[0],)
                        for seed in seeds_for_class:
                            fit_obj = core.fit_atlas_map(
                                map_class,
                                fit_src,
                                fit_tgt,
                                val_source=val_src,
                                val_target=val_tgt,
                                ridge_grid=grid,
                                seed=core.cell_seed(seed, f"{pair_id}|{pair_id}|{src_layer}|{dst_layer}|{map_class}"),
                            )
                            slots = _mapped_slots(ctx, sender, receiver, items, src_layer, fit_obj)
                            entries.append({"map_class": map_class, "fit": fit_obj, "slots": slots, "control_only": False})
                        entries_by_class[map_class] = entries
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
                        slots = _mapped_slots(ctx, sender, receiver, items, src_layer, random_fit)
                        entries_by_class["random_orthogonal"] = [
                            {"map_class": "random_orthogonal", "fit": random_fit, "slots": slots, "control_only": True}
                        ]
                    all_entries = [entry for map_class in classes for entry in entries_by_class[map_class]]
                    if "random_orthogonal" not in classes:
                        all_entries.extend(entries_by_class["random_orthogonal"])
                    reference_slots = entries_by_class[ref_class][0]["slots"]

                    requests: list[dict[str, Any]] = []
                    entry_records: list[dict[str, Any]] = []
                    for entry in all_entries:
                        slots = entry["slots"]
                        own: dict[str, int] = {}
                        for item in items:
                            item_id = str(item["id"])
                            own[item_id] = len(requests)
                            requests.append(_score_request(receiver, item, receiver_id, dst_layer, slots[item_id], token_ids))
                        swaps: list[tuple[int, int]] = []
                        if not entry["control_only"]:
                            for first, second in scenario_pairs:
                                first_id, second_id = str(first["id"]), str(second["id"])
                                swaps.append((len(requests), len(requests) + 1))
                                requests.append(_score_request(
                                    receiver, first, receiver_id, dst_layer, slots[second_id], token_ids,
                                ))
                                requests.append(_score_request(
                                    receiver, second, receiver_id, dst_layer, slots[first_id], token_ids,
                                ))
                        entry_records.append({"entry": entry, "own": own, "swaps": swaps})
                    shuffled_indices: list[tuple[int, str]] = []
                    for item in items:
                        item_id = str(item["id"])
                        shuffled_indices.append((len(requests), item_id))
                        requests.append(_score_request(
                            receiver, item, receiver_id, dst_layer,
                            reference_slots[rotated[item_id]], token_ids,
                        ))
                    values = ctx.score_requests(requests)

                    observed: dict[str, float] = {}
                    seed_values_by_class: dict[str, list[float]] = {}
                    deltas_by_class: dict[str, list[float]] = {map_class: [] for map_class in classes}
                    for record in entry_records:
                        entry = record["entry"]
                        own = record["own"]
                        if entry["map_class"] == "random_orthogonal":
                            for item in items:
                                controls["random_map"].add(*values[own[str(item["id"])]])
                        if entry["control_only"]:
                            continue
                        contrasts = []
                        for (first, second), (swap_first, swap_second) in zip(scenario_pairs, record["swaps"]):
                            first_id, second_id = str(first["id"]), str(second["id"])
                            contrasts.append(symmetric_swap_contrast(
                                values[own[first_id]][0],
                                values[swap_first][0],
                                values[own[second_id]][0],
                                values[swap_second][0],
                            ))
                        delta = float(np.mean(contrasts))
                        if not math.isfinite(delta):
                            raise ValueError("non-finite symmetric swap contrast")
                        deltas_by_class[entry["map_class"]].append(delta)
                    for map_class in classes:
                        deltas = deltas_by_class[map_class]
                        if map_class == "random_orthogonal":
                            observed[map_class] = float(np.mean(deltas))
                            seed_values_by_class[map_class] = deltas
                        else:
                            observed[map_class] = deltas[0]
                            seed_values_by_class[map_class] = [deltas[0]] * len(seed_values)
                    for index, _ in shuffled_indices:
                        controls["shuffled_sender"].add(*values[index])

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
                    if checkpoint_root is not None:
                        cells_state[cell_key] = {
                            "src_layer": int(src_layer),
                            "dst_layer": int(dst_layer),
                            "observed_delta_sym": observed,
                            "seed_delta_sym": seed_values_by_class,
                            "arrays_npz": cell.get("arrays_npz"),
                        }
                        _write_checkpoint_state(checkpoint_root, {
                            "schema": CHECKPOINT_SCHEMA,
                            "signature": checkpoint_signature,
                            "precomputed": True,
                            "boundary_meta": boundary_meta,
                            "alignment_meta": alignment_meta,
                            "controls": {name: totals.to_state() for name, totals in controls.items()},
                            "cells": cells_state,
                        })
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
