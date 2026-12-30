#!/usr/bin/env python3
"""Development-only measurement for DRAFT-UNIVERSAL-TRANSLATOR.

Measures raw/R1/R2/R3/random-orthogonal/wrong-direction latent maps with actual
receiver log-probabilities through the symmetric swap contrast, plus text,
no-sender, and shuffled-sender controls. No confirmatory or claim logic here.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

try:
    from . import relay_atlas_core as core
    from . import relay_atlas_measure as relay
    from . import translator_maps as tm
    from .causal_relay_stats import symmetric_swap_contrast
except ImportError:  # script mode
    import relay_atlas_core as core
    import relay_atlas_measure as relay
    import translator_maps as tm
    from causal_relay_stats import symmetric_swap_contrast

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
PILOT_SEEDS = (20261230, 20261231, 20260101, 20260102, 20260103)
REGIMES = (
    "raw",
    "r1_vocab",
    "r2_neutral",
    "r3_task",
    "random_orthogonal",
    "wrong_direction",
)
MEASURE_SCHEMA = "neuralese.translator-measure.v1"
CHECKPOINT_SCHEMA = "neuralese.translator-measure-checkpoint.v1"

NEUTRAL_CORPUS_PATH = BENCH_DIR / "splits" / "relay_neutral_align_v1.json"
NEUTRAL_CORPUS_CANONICAL_SHA = "884a52a97be06662bb435b9724ca2c59b45a555586ce97a45f4d9979c6fe8ab1"
BASELINE_PINS_PATH = REPO_ROOT / "repro" / "baseline_v5_metrics.json"
R1_FILES = (
    "matched3_16384.json",
    "qwen25_05b_emb_16384.npy",
    "smollm2_135m_emb_16384.npy",
)
QWEN_MODEL_ID = "Qwen/Qwen2.5-0.5B"
SMOLLM_MODEL_ID = "HuggingFaceTB/SmolLM2-135M"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _default_embedding_pins() -> dict[str, dict[str, Any]]:
    payload = json.loads(BASELINE_PINS_PATH.read_text(encoding="utf-8"))
    pins: dict[str, dict[str, Any]] = {}
    for entry in payload.get("pinned_inputs", []):
        if not isinstance(entry, Mapping) or not isinstance(entry.get("path"), str):
            continue
        name = Path(entry["path"]).name
        if name in R1_FILES:
            pins[name] = {"sha256": entry.get("sha256"), "size": entry.get("size")}
    missing = [name for name in R1_FILES if name not in pins]
    if missing:
        raise ValueError(f"baseline pins missing R1 embedding files: {missing}")
    return pins


def _normalize_pins(pins: Optional[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    if pins is None:
        return _default_embedding_pins()
    result: dict[str, dict[str, Any]] = {}
    for key, record in pins.items():
        if not isinstance(record, Mapping):
            raise ValueError(f"pin record for {key!r} must be a mapping")
        name = Path(str(key)).name
        result[name] = {"sha256": record.get("sha256"), "size": record.get("size")}
    missing = [name for name in R1_FILES if name not in result]
    if missing:
        raise ValueError(f"embedding pins missing required files: {missing}")
    return result


def _verify_pinned_file(path: Path, record: Mapping[str, Any]) -> None:
    expected_sha = record.get("sha256")
    expected_size = record.get("size")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_sha):
        raise ValueError(f"invalid pinned SHA-256 for {path.name}")
    if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size <= 0:
        raise ValueError(f"invalid pinned size for {path.name}")
    if not path.is_file():
        raise FileNotFoundError(f"pinned R1 embedding file missing: {path}")
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"pinned R1 embedding size mismatch for {path.name}: {actual_size} != {expected_size}"
        )
    actual_sha = _sha256_file(path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"pinned R1 embedding SHA-256 mismatch for {path.name}: {actual_sha} != {expected_sha}"
        )


def _load_vocab_embeddings(
    cache_dir: Path,
    pins: Mapping[str, Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    """Load R1 shared-vocabulary embedding pairs from pinned cached files only."""
    paths: dict[str, Path] = {}
    for name in R1_FILES:
        path = cache_dir / name
        _verify_pinned_file(path, pins[name])
        paths[name] = path
    matched = json.loads(paths["matched3_16384.json"].read_text(encoding="utf-8"))
    if not isinstance(matched, list) or len(matched) < 2:
        raise ValueError("matched vocabulary file must contain at least two rows")
    qwen_emb = np.load(paths["qwen25_05b_emb_16384.npy"])
    smol_emb = np.load(paths["smollm2_135m_emb_16384.npy"])
    if qwen_emb.ndim != 2 or smol_emb.ndim != 2:
        raise ValueError("R1 embedding arrays must be 2D")
    qwen_ids: list[int] = []
    smol_ids: list[int] = []
    seen = 0
    for row in matched:
        if not isinstance(row, (list, tuple)) or len(row) < 4:
            raise ValueError("matched row must be [word, qwen_id, gpt2_id, smol_id]")
        q_id, s_id = row[1], row[3]
        for value in (q_id, s_id):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
                raise ValueError("matched row token ids must be non-negative integers")
        q_int, s_int = int(q_id), int(s_id)
        if q_int >= qwen_emb.shape[0] or s_int >= smol_emb.shape[0]:
            raise ValueError("matched row token id out of embedding range")
        qwen_ids.append(q_int)
        smol_ids.append(s_int)
        seen += 1
    if seen < 2:
        raise ValueError("R1 vocabulary needs at least two matched rows")
    return {
        QWEN_MODEL_ID: np.asarray(qwen_emb[np.asarray(qwen_ids, dtype=np.int64)], dtype=np.float64),
        SMOLLM_MODEL_ID: np.asarray(smol_emb[np.asarray(smol_ids, dtype=np.int64)], dtype=np.float64),
    }


def _normalize_vocab_fixture(vocab_embeddings: Mapping[str, Any], models: Mapping[str, Any]) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    row_count: Optional[int] = None
    for model_id in sorted(models):
        if model_id not in vocab_embeddings:
            raise ValueError(f"injected vocab_embeddings missing model {model_id}")
        raw = vocab_embeddings[model_id]
        if isinstance(raw, Mapping):
            raw = raw.get("embeddings")
        array = np.asarray(raw, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != models[model_id].hidden_dim:
            raise ValueError(
                f"injected vocab embeddings for {model_id} have shape {array.shape}, "
                f"expected (rows, {models[model_id].hidden_dim})"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"injected vocab embeddings for {model_id} contain non-finite values")
        if row_count is None:
            row_count = int(array.shape[0])
        elif array.shape[0] != row_count:
            raise ValueError("injected vocab embeddings must share the same row count across models")
        result[model_id] = array
    if row_count is None or row_count < 2:
        raise ValueError("injected vocab embeddings need at least two shared rows")
    return result


def _canonical_neutral(payload: Mapping[str, Any]) -> str:
    return canonical_json_sha256(payload)


def _load_neutral_corpus(
    neutral_corpus: Any = None,
) -> tuple[dict[str, Any], str]:
    if neutral_corpus is None:
        path = NEUTRAL_CORPUS_PATH
        payload = json.loads(path.read_text(encoding="utf-8"))
        digest = _canonical_neutral(payload)
        if digest != NEUTRAL_CORPUS_CANONICAL_SHA:
            raise ValueError(
                f"neutral corpus canonical SHA mismatch: {digest} != {NEUTRAL_CORPUS_CANONICAL_SHA}"
            )
        corpus = payload
    elif isinstance(neutral_corpus, Mapping):
        corpus = dict(neutral_corpus)
        digest = _canonical_neutral(corpus)
    else:
        path = Path(neutral_corpus).expanduser().resolve()
        corpus = json.loads(path.read_text(encoding="utf-8"))
        digest = _canonical_neutral(corpus)
    sentences = corpus.get("sentences")
    if not isinstance(sentences, list) or not sentences:
        raise ValueError("neutral corpus must contain a non-empty sentences list")
    for split in ("fit", "val"):
        if not any(isinstance(s, Mapping) and s.get("split") == split and isinstance(s.get("text"), str) for s in sentences):
            raise ValueError(f"neutral corpus missing {split} sentences")
    for sentence in sentences:
        if not isinstance(sentence, Mapping) or not isinstance(sentence.get("text"), str) or not sentence["text"].strip():
            raise ValueError("neutral corpus sentences need non-empty text")
        pairs = sentence.get("aligned_pairs")
        if not isinstance(pairs, list) or not pairs:
            raise ValueError(f"neutral sentence {sentence.get('id')!r} needs aligned_pairs")
        for pair in pairs:
            if (
                not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in pair)
            ):
                raise ValueError("aligned_pairs entries must be two non-negative integers")
    return corpus, digest


def _model_role(model_id: str, roles: Optional[Mapping[str, str]] = None) -> str:
    if roles is not None and model_id in roles:
        role = str(roles[model_id])
        if role not in ("qwen", "smollm2"):
            raise ValueError(f"unknown role {role!r} for {model_id}")
        return role
    lowered = model_id.lower()
    if "qwen" in lowered:
        return "qwen"
    if "smol" in lowered:
        return "smollm2"
    raise ValueError(f"cannot infer tokenizer alignment role for model {model_id!r}")


def _validate_translator_suite(suite: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any]]]]:
    if not isinstance(suite, Mapping):
        raise ValueError("suite must be a mapping")
    raw_items = suite.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("suite.items must be a non-empty list")
    required = ("id", "scenario_id", "sender_prompt", "receiver_prompt", "target", "alternate")
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            raise ValueError("suite items must be objects")
        for key in required:
            if not isinstance(raw.get(key), str) or not raw[key].strip():
                raise ValueError(f"suite item missing non-empty {key}")
        if raw["id"] in seen:
            raise ValueError(f"duplicate item id {raw['id']}")
        seen.add(raw["id"])
        items.append(dict(raw))
    scenarios: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        scenarios.setdefault(item["scenario_id"], []).append(item)
    if len(scenarios) < 2:
        raise ValueError("suite needs at least two scenarios for the fit/eval split")
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for scenario_id in sorted(scenarios):
        members = sorted(scenarios[scenario_id], key=lambda row: str(row["id"]))
        if len(members) != 2:
            raise ValueError(f"scenario {scenario_id} must contain exactly two items")
        pairs.append((members[0], members[1]))
    return sorted(items, key=lambda row: str(row["id"])), pairs


def _split_fit_eval(items: Sequence[dict[str, Any]], pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    scenario_ids = sorted({str(item["scenario_id"]) for item in items})
    half = len(scenario_ids) // 2
    if len(scenario_ids) % 2 != 0:
        half = len(scenario_ids) // 2
    fit_scenarios = scenario_ids[:half]
    eval_scenarios = scenario_ids[half:]
    if not fit_scenarios or not eval_scenarios:
        raise ValueError("fit/eval scenario split requires at least one scenario in each half")
    fit_set, eval_set = set(fit_scenarios), set(eval_scenarios)
    fit_items = [dict(item) for item in items if str(item["scenario_id"]) in fit_set]
    eval_items = [dict(item) for item in items if str(item["scenario_id"]) in eval_set]
    eval_pairs = [
        (dict(first), dict(second))
        for first, second in pairs
        if str(first["scenario_id"]) in eval_set
    ]
    return {
        "fit_scenarios": fit_scenarios,
        "eval_scenarios": eval_scenarios,
        "fit_items": sorted(fit_items, key=lambda row: str(row["id"])),
        "eval_items": sorted(eval_items, key=lambda row: str(row["id"])),
        "eval_pairs": eval_pairs,
    }


def _validate_models(models: Mapping[str, Any]) -> None:
    if not isinstance(models, Mapping) or len(models) < 2:
        raise ValueError("models must contain at least two independent families")
    for model_id, model in models.items():
        if getattr(model, "id", None) != model_id:
            raise ValueError(f"models key {model_id!r} does not match model.id")
        if not isinstance(getattr(model, "hidden_dim", None), int) or model.hidden_dim < 1:
            raise ValueError(f"model {model_id} needs positive hidden_dim")
        if not isinstance(getattr(model, "num_layers", None), int) or model.num_layers < 1:
            raise ValueError(f"model {model_id} needs positive num_layers")


def _neutral_state_arrays(
    ctx: relay._Context,
    sender: Any,
    receiver: Any,
    sender_role: str,
    receiver_role: str,
    src_layer: int,
    dst_layer: int,
    corpus: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fit_src: list[np.ndarray] = []
    fit_tgt: list[np.ndarray] = []
    val_src: list[np.ndarray] = []
    val_tgt: list[np.ndarray] = []
    for sentence in corpus["sentences"]:
        text = str(sentence["text"])
        split = str(sentence["split"])
        if split not in ("fit", "val"):
            continue
        sender_boundary = ctx.boundary(sender, text, src_layer, min_rows=2)
        receiver_boundary = ctx.boundary(receiver, text, dst_layer, min_rows=2)
        for first, second in sentence["aligned_pairs"]:
            q_pos, s_pos = int(first), int(second)
            if sender_role == "qwen":
                src_row = sender_boundary[q_pos] if q_pos < sender_boundary.shape[0] else None
                tgt_row = receiver_boundary[s_pos] if s_pos < receiver_boundary.shape[0] else None
            else:
                src_row = sender_boundary[s_pos] if s_pos < sender_boundary.shape[0] else None
                tgt_row = receiver_boundary[q_pos] if q_pos < receiver_boundary.shape[0] else None
            if src_row is None or tgt_row is None:
                raise ValueError(
                    f"neutral alignment pair out of range for {sender.id}->{receiver.id}: {(q_pos, s_pos)}"
                )
            if split == "fit":
                fit_src.append(np.asarray(src_row, dtype=np.float64))
                fit_tgt.append(np.asarray(tgt_row, dtype=np.float64))
            else:
                val_src.append(np.asarray(src_row, dtype=np.float64))
                val_tgt.append(np.asarray(tgt_row, dtype=np.float64))
    if len(fit_src) < 2 or len(val_src) < 2:
        raise ValueError("neutral corpus needs at least two fit and two validation aligned pairs")
    return (
        np.stack(fit_src, axis=0),
        np.stack(fit_tgt, axis=0),
        np.stack(val_src, axis=0),
        np.stack(val_tgt, axis=0),
    )


def _task_state_arrays(
    ctx: relay._Context,
    sender: Any,
    receiver: Any,
    fit_items: Sequence[Mapping[str, Any]],
    src_layer: int,
    dst_layer: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(fit_items) < 2:
        raise ValueError("task-fit half needs at least two items")
    rows_src: list[np.ndarray] = []
    rows_tgt: list[np.ndarray] = []
    for item in fit_items:
        s_boundary = ctx.boundary(sender, str(item["sender_prompt"]), src_layer, min_rows=5)
        r_boundary = ctx.boundary(receiver, str(item["receiver_prompt"]), dst_layer, min_rows=5)
        for offset in range(1, 5):
            rows_src.append(np.asarray(s_boundary[-offset], dtype=np.float64))
            rows_tgt.append(np.asarray(r_boundary[-offset], dtype=np.float64))
    total = len(rows_src)
    val_count = max(1, total // 4)
    val_start = total - val_count
    if val_start < 2:
        raise ValueError("not enough task-fit rows for fit/validation split")
    return (
        np.stack(rows_src[:val_start], axis=0),
        np.stack(rows_tgt[:val_start], axis=0),
        np.stack(rows_src[val_start:], axis=0),
        np.stack(rows_tgt[val_start:], axis=0),
    )


def _fit_map_for_regime(
    regime: str,
    *,
    seed: int,
    cell_key: str,
    sender: Any,
    receiver: Any,
    neutral_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    task_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    vocab_arrays: dict[str, np.ndarray],
) -> core.AtlasMap:
    n_fit_src, n_fit_tgt, n_val_src, n_val_tgt = neutral_arrays
    t_fit_src, t_fit_tgt, t_val_src, t_val_tgt = task_arrays
    if regime == "raw":
        fit = core.fit_atlas_map(
            "raw", n_fit_src, n_fit_tgt, seed=seed,
        )
        fit.metadata["regime"] = "raw"
        return fit
    if regime == "r1_vocab":
        if sender.id not in vocab_arrays or receiver.id not in vocab_arrays:
            raise ValueError("R1 vocabulary embeddings missing for model")
        src_emb = vocab_arrays[sender.id]
        tgt_emb = vocab_arrays[receiver.id]
        if src_emb.shape[1] != sender.hidden_dim or tgt_emb.shape[1] != receiver.hidden_dim:
            raise ValueError(
                f"R1 embedding width mismatch for {sender.id}->{receiver.id}: "
                f"{src_emb.shape}/{tgt_emb.shape} vs hidden dims"
            )
        return tm.fit_vocab_map(src_emb, tgt_emb, method="orthogonal", seed=seed)
    if regime == "r2_neutral":
        return tm.fit_neutral_map(
            n_fit_src, n_fit_tgt, n_val_src, n_val_tgt, method="orthogonal", seed=seed,
        )
    if regime == "r3_task":
        return tm.fit_task_map(
            t_fit_src, t_fit_tgt, t_val_src, t_val_tgt, method="orthogonal", seed=seed,
        )
    if regime == "random_orthogonal":
        return tm.fit_random_map(
            (sender.hidden_dim, receiver.hidden_dim),
            seed=core.cell_seed(seed, f"translator|{cell_key}|random_orthogonal"),
        )
    if regime == "wrong_direction":
        return tm.fit_wrong_direction_map(
            n_fit_src, n_fit_tgt, method="orthogonal", seed=seed,
        )
    raise ValueError(f"unknown regime {regime!r}")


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


def _cell_contrast(
    values: Sequence[tuple[float, float]],
    own_indices: Mapping[str, int],
    swap_indices: Sequence[tuple[int, int]],
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> float:
    contrasts = []
    for (first, second), (swap_first, swap_second) in zip(pairs, swap_indices):
        first_id, second_id = str(first["id"]), str(second["id"])
        contrasts.append(symmetric_swap_contrast(
            values[own_indices[first_id]][0],
            values[swap_first][0],
            values[own_indices[second_id]][0],
            values[swap_second][0],
        ))
    if not contrasts:
        raise ValueError("no scenario contrasts evaluated")
    delta = float(np.mean(contrasts))
    if not math.isfinite(delta):
        raise ValueError("non-finite symmetric swap contrast")
    return delta


def _checkpoint_signature(
    *,
    suite: Mapping[str, Any],
    models: Mapping[str, Any],
    seeds: Sequence[int],
    source_layers: Sequence[int],
    dest_layers: Sequence[int],
    neutral_digest: str,
    pins: Optional[Mapping[str, Any]] = None,
    vocab_fixture: bool = False,
) -> str:
    payload = {
        "suite_sha256": canonical_json_sha256(suite),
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
        "neutral_sha256": neutral_digest,
        "pins": None if pins is None else {k: pins[k] for k in sorted(pins)},
        "vocab_fixture": bool(vocab_fixture),
        "regimes": list(REGIMES),
    }
    return canonical_json_sha256(payload)


def _write_checkpoint_state(root: Path, state: Mapping[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    target = root / "state.json"
    temp = root / "state.json.tmp"
    temp.write_text(json.dumps(state, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(target)


def measure_translator(
    suite: Mapping[str, Any],
    models: Mapping[str, Any],
    *,
    seeds: Sequence[int] = PILOT_SEEDS,
    source_layers: Optional[Sequence[int]] = None,
    dest_layers: Optional[Sequence[int]] = None,
    cache_dir: Optional[Path | str] = None,
    checkpoint_dir: Optional[Path | str] = None,
    neutral_corpus: Any = None,
    embedding_cache_dir: Optional[Path | str] = None,
    embedding_pins: Optional[Mapping[str, Any]] = None,
    vocab_embeddings: Optional[Mapping[str, Any]] = None,
    model_roles: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Measure all translator regimes on the development suite."""
    _validate_models(models)
    seed_values = tuple(seeds)
    if not seed_values or any(isinstance(s, bool) or not isinstance(s, int) for s in seed_values):
        raise ValueError("seeds must be a non-empty sequence of ints")
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("seeds must be unique")
    if source_layers is None or dest_layers is None:
        raise ValueError("source_layers and dest_layers are required")
    src_layers = relay._validate_layers(source_layers, "source_layers")
    dst_layers = relay._validate_layers(dest_layers, "dest_layers")
    for name, layers in (("source_layers", src_layers), ("dest_layers", dst_layers)):
        for model_id, model in models.items():
            if any(layer > model.num_layers for layer in layers):
                raise ValueError(f"{name} contains a layer above num_layers for {model_id}")

    items, all_pairs = _validate_translator_suite(suite)
    split = _split_fit_eval(items, all_pairs)
    fit_items = split["fit_items"]
    eval_items = split["eval_items"]
    eval_pairs = split["eval_pairs"]
    token_ids = relay._target_ids(models, eval_items)
    ordered_models = sorted(models)
    roles = {model_id: _model_role(model_id, model_roles) for model_id in ordered_models}

    corpus, neutral_digest = _load_neutral_corpus(neutral_corpus)

    cache_root = Path(cache_dir).expanduser().resolve() if cache_dir is not None else None
    checkpoint_root = Path(checkpoint_dir).expanduser().resolve() if checkpoint_dir is not None else None
    pins = None if vocab_embeddings is not None else _normalize_pins(embedding_pins)
    signature = _checkpoint_signature(
        suite=suite,
        models=models,
        seeds=seed_values,
        source_layers=src_layers,
        dest_layers=dst_layers,
        neutral_digest=neutral_digest,
        pins=pins,
        vocab_fixture=vocab_embeddings is not None,
    )

    cells_state: dict[str, dict[str, Any]] = {}
    controls_state: Optional[dict[str, Any]] = None
    if checkpoint_root is not None and (checkpoint_root / "state.json").is_file():
        state = json.loads((checkpoint_root / "state.json").read_text(encoding="utf-8"))
        if not isinstance(state, dict) or state.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError("invalid translator measurement checkpoint schema")
        if state.get("signature") != signature:
            raise ValueError("translator measurement checkpoint signature mismatch")
        raw_cells = state.get("cells") or {}
        if not isinstance(raw_cells, dict):
            raise ValueError("invalid translator checkpoint cells")
        cells_state = raw_cells
        raw_controls = state.get("controls")
        if isinstance(raw_controls, Mapping):
            controls_state = dict(raw_controls)

    expected_cell_keys = [
        f"{sender_id}->{receiver_id}|{int(src_layer)}|{int(dst_layer)}|{regime}"
        for sender_id in ordered_models
        for receiver_id in ordered_models
        if sender_id != receiver_id
        for src_layer in src_layers
        for dst_layer in dst_layers
        for regime in REGIMES
    ]
    complete = all(key in cells_state for key in expected_cell_keys) and controls_state is not None

    vocab_arrays: dict[str, np.ndarray] = {}
    if not complete:
        # R1 embeddings are verified/loaded before any map fit.
        if vocab_embeddings is not None:
            vocab_arrays = _normalize_vocab_fixture(vocab_embeddings, models)
        else:
            embed_root = (
                Path(embedding_cache_dir).expanduser().resolve()
                if embedding_cache_dir is not None
                else Path(os.environ.get("TMPDIR", Path.home() / "tmp")).expanduser().resolve()
                / "cross_family_safetensors_v2"
            )
            vocab_arrays = _load_vocab_embeddings(embed_root, pins)
            expected_ids = {QWEN_MODEL_ID, SMOLLM_MODEL_ID}
            if set(vocab_arrays) != expected_ids:
                raise ValueError("R1 file loader requires the pinned Qwen and SmolLM2 model ids")
            for model_id in ordered_models:
                if model_id not in vocab_arrays:
                    raise ValueError(f"model {model_id} is not covered by pinned R1 embedding files")

    main_ctx = relay._Context(models)
    shared_boundaries = main_ctx._boundaries
    controls = {
        name: relay._Totals()
        for name in ("text", "no_sender", "shuffled_sender")
    }
    if controls_state is not None:
        for name, totals in controls.items():
            if name not in controls_state:
                raise ValueError(f"checkpoint missing control totals: {name}")
            totals.load_state(controls_state[name])

    neutral_cache: dict[tuple[str, str, int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    task_cache: dict[tuple[str, str, int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def neutral_arrays_for(sender_id: str, receiver_id: str, src_layer: int, dst_layer: int):
        key = (sender_id, receiver_id, int(src_layer), int(dst_layer))
        if key not in neutral_cache:
            neutral_cache[key] = _neutral_state_arrays(
                main_ctx,
                models[sender_id],
                models[receiver_id],
                roles[sender_id],
                roles[receiver_id],
                int(src_layer),
                int(dst_layer),
                corpus,
            )
        return neutral_cache[key]

    def task_arrays_for(sender_id: str, receiver_id: str, src_layer: int, dst_layer: int):
        key = (sender_id, receiver_id, int(src_layer), int(dst_layer))
        if key not in task_cache:
            task_cache[key] = _task_state_arrays(
                main_ctx,
                models[sender_id],
                models[receiver_id],
                fit_items,
                int(src_layer),
                int(dst_layer),
            )
        return task_cache[key]

    def rotated_map(ids: Sequence[str]) -> dict[str, str]:
        ordered = sorted(ids)
        offset = 7 if len(ordered) > 7 else 1
        return {item_id: ordered[(index + offset) % len(ordered)] for index, item_id in enumerate(ordered)}

    if not complete:
        # Batch-prefill every boundary text/layer needed for controls, fits, and evaluation.
        all_boundary_texts = list(dict.fromkeys(
            [str(item["sender_prompt"]) for item in items]
            + [str(item["receiver_prompt"]) for item in items]
            + [str(sentence["text"]) for sentence in corpus["sentences"]]
        ))
        all_boundary_layers = sorted(set(src_layers) | set(dst_layers))
        for model_id in ordered_models:
            main_ctx.prefill_boundaries(models[model_id], all_boundary_texts, all_boundary_layers)

        # Controls: no sender, matched text, and shuffled sender slots.
        if controls_state is None:
            for receiver_id in ordered_models:
                receiver = models[receiver_id]
                for dst_layer in dst_layers:
                    requests = [
                        _score_request(receiver, item, receiver_id, int(dst_layer), None, token_ids)
                        for item in eval_items
                    ]
                    for target, alternate in main_ctx.score_requests(requests):
                        controls["no_sender"].add(target, alternate)
            for sender_id in ordered_models:
                for receiver_id in ordered_models:
                    if sender_id == receiver_id:
                        continue
                    receiver = models[receiver_id]
                    for dst_layer in dst_layers:
                        requests = [
                            _score_request(
                                receiver, item, receiver_id, int(dst_layer), None, token_ids,
                                prompt_text=f"{item['sender_prompt']}\n{item['receiver_prompt']}",
                                cache_id=f"text:{item['id']}",
                            )
                            for item in eval_items
                        ]
                        for target, alternate in main_ctx.score_requests(requests):
                            controls["text"].add(target, alternate)
            rotation = rotated_map([str(item["id"]) for item in eval_items])
            for sender_id in ordered_models:
                for receiver_id in ordered_models:
                    if sender_id == receiver_id:
                        continue
                    sender, receiver = models[sender_id], models[receiver_id]
                    for src_layer in src_layers:
                        for dst_layer in dst_layers:
                            n_arrays = neutral_arrays_for(sender_id, receiver_id, src_layer, dst_layer)
                            t_arrays = task_arrays_for(sender_id, receiver_id, src_layer, dst_layer)
                            ref_map = _fit_map_for_regime(
                                "r2_neutral",
                                seed=seed_values[0],
                                cell_key=f"{sender_id}->{receiver_id}|{src_layer}|{dst_layer}",
                                sender=sender,
                                receiver=receiver,
                                neutral_arrays=n_arrays,
                                task_arrays=t_arrays,
                                vocab_arrays=vocab_arrays,
                            )
                            slots_by_id = relay._mapped_slots(
                                main_ctx, sender, receiver, eval_items, int(src_layer), ref_map,
                            )
                            requests = [
                                _score_request(
                                    receiver, item, receiver_id, int(dst_layer),
                                    slots_by_id[rotation[str(item["id"])]], token_ids,
                                    cache_id=f"shuffled:{item['id']}",
                                )
                                for item in eval_items
                            ]
                            for target, alternate in main_ctx.score_requests(requests):
                                controls["shuffled_sender"].add(target, alternate)
            if checkpoint_root is not None:
                _write_checkpoint_state(checkpoint_root, {
                    "schema": CHECKPOINT_SCHEMA,
                    "signature": signature,
                    "controls": {name: totals.to_state() for name, totals in controls.items()},
                    "cells": cells_state,
                })

        # Per-seed scoring context: boundaries shared, receiver log-prob cache per seed
        # so every regime issues the same number of receiver scoring queries.
        seed_contexts: dict[int, relay._Context] = {}
        for seed in seed_values:
            ctx = relay._Context(models)
            ctx._boundaries = shared_boundaries
            seed_contexts[seed] = ctx

        for sender_id in ordered_models:
            for receiver_id in ordered_models:
                if sender_id == receiver_id:
                    continue
                sender, receiver = models[sender_id], models[receiver_id]
                pair_id = f"{sender_id}->{receiver_id}"
                for src_layer in src_layers:
                    for dst_layer in dst_layers:
                        n_arrays = neutral_arrays_for(sender_id, receiver_id, src_layer, dst_layer)
                        t_arrays = task_arrays_for(sender_id, receiver_id, src_layer, dst_layer)
                        base_key = f"{pair_id}|{int(src_layer)}|{int(dst_layer)}"
                        for regime in REGIMES:
                            cell_key = f"{base_key}|{regime}"
                            if cell_key in cells_state:
                                continue
                            per_seed: list[dict[str, Any]] = []
                            for seed in seed_values:
                                fit = _fit_map_for_regime(
                                    regime,
                                    seed=seed,
                                    cell_key=base_key,
                                    sender=sender,
                                    receiver=receiver,
                                    neutral_arrays=n_arrays,
                                    task_arrays=t_arrays,
                                    vocab_arrays=vocab_arrays,
                                )
                                slots_by_id = relay._mapped_slots(
                                    seed_contexts[seed], sender, receiver, eval_items, int(src_layer), fit,
                                )
                                ctx = seed_contexts[seed]
                                requests: list[dict[str, Any]] = []
                                own: dict[str, int] = {}
                                for item in eval_items:
                                    item_id = str(item["id"])
                                    own[item_id] = len(requests)
                                    requests.append(_score_request(
                                        receiver, item, receiver_id, int(dst_layer),
                                        slots_by_id[item_id], token_ids,
                                    ))
                                swaps: list[tuple[int, int]] = []
                                for first, second in eval_pairs:
                                    first_id, second_id = str(first["id"]), str(second["id"])
                                    swaps.append((len(requests), len(requests) + 1))
                                    requests.append(_score_request(
                                        receiver, first, receiver_id, int(dst_layer),
                                        slots_by_id[second_id], token_ids,
                                    ))
                                    requests.append(_score_request(
                                        receiver, second, receiver_id, int(dst_layer),
                                        slots_by_id[first_id], token_ids,
                                    ))
                                values = ctx.score_requests(requests)
                                delta = _cell_contrast(values, own, swaps, eval_pairs)
                                per_seed.append({"seed": int(seed), "delta_sym": float(delta)})
                            cell = {
                                "direction": pair_id,
                                "sender_id": sender_id,
                                "receiver_id": receiver_id,
                                "src_layer": int(src_layer),
                                "dst_layer": int(dst_layer),
                                "regime": regime,
                                "item_ids": [str(item["id"]) for item in eval_items],
                                "scenario_ids": split["eval_scenarios"],
                                "seeds": [int(seed) for seed in seed_values],
                                "per_seed": per_seed,
                                "delta_sym": float(np.mean([row["delta_sym"] for row in per_seed])),
                                "receiver_queries_per_seed": len(eval_items) + 2 * len(eval_pairs),
                                "fit_provenance": {
                                    "regime": regime,
                                    "method": "orthogonal",
                                    "fit_scenarios": split["fit_scenarios"],
                                    "eval_scenarios": split["eval_scenarios"],
                                    "map_metadata": {
                                        key: value for key, value in fit.metadata.items()
                                        if key in ("regime", "map_class", "n_pairs", "seed", "scale_factor")
                                    },
                                },
                            }
                            cells_state[cell_key] = cell
                            if checkpoint_root is not None:
                                _write_checkpoint_state(checkpoint_root, {
                                    "schema": CHECKPOINT_SCHEMA,
                                    "signature": signature,
                                    "controls": {name: totals.to_state() for name, totals in controls.items()},
                                    "cells": cells_state,
                                })

    cells = [cells_state[key] for key in expected_cell_keys]
    control_summary = {name: totals.summary() for name, totals in controls.items()}
    manifest = [
        {
            "id": models[model_id].id,
            "revision": models[model_id].revision,
            "hidden_dim": models[model_id].hidden_dim,
            "num_layers": models[model_id].num_layers,
        }
        for model_id in ordered_models
    ]
    output = {
        "schema": MEASURE_SCHEMA,
        "seeds": [int(seed) for seed in seed_values],
        "source_layers": [int(layer) for layer in src_layers],
        "dest_layers": [int(layer) for layer in dst_layers],
        "regimes": list(REGIMES),
        "model_manifest": manifest,
        "fit_scenarios": split["fit_scenarios"],
        "eval_scenarios": split["eval_scenarios"],
        "fit_item_ids": [str(item["id"]) for item in fit_items],
        "eval_item_ids": [str(item["id"]) for item in eval_items],
        "neutral_corpus_sha256": neutral_digest,
        "cells": cells,
        "controls": control_summary,
        "cache_dir": None if cache_root is None else str(cache_root),
    }
    return output
