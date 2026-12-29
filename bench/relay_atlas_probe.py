#!/usr/bin/env python3
"""Read-only local model adapters for Relay Atlas development measurements."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

try:
    from . import qwen25_streaming
except ImportError:
    import qwen25_streaming


def require_single_token(tokenizer: Any, word: str) -> int:
    if not isinstance(word, str) or not word or word != word.strip() or any(char.isspace() for char in word):
        raise ValueError("answer word must be one non-empty token candidate without whitespace")
    try:
        token_ids = tokenizer.encode(" " + word)
    except Exception as exc:
        raise ValueError(f"could not tokenize answer word {word!r}: {exc}") from exc
    if not isinstance(token_ids, Sequence) or len(token_ids) != 1:
        raise ValueError(f"answer word {word!r} must encode to exactly one token")
    token_id = token_ids[0]
    if isinstance(token_id, bool) or not isinstance(token_id, (int, np.integer)) or token_id < 0:
        raise ValueError(f"answer word {word!r} produced an invalid token id")
    return int(token_id)


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _file_path(root: Path, descriptor: Mapping[str, Any], key: str) -> Path:
    files = descriptor.get("files")
    record = files.get(key) if isinstance(files, Mapping) else None
    if not isinstance(record, Mapping) or not isinstance(record.get("path"), str):
        raise ValueError(f"model descriptor needs files.{key}.path")
    path = Path(record["path"]).expanduser()
    path = path.resolve() if path.is_absolute() else (root / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if record.get("status") not in (None, "verified"):
        raise ValueError(f"model descriptor file {key} is not verified")
    return path


def _jko_python_path() -> Path:
    raw = os.environ.get("NEURALESE_JKO_DIR")
    root = Path(raw).expanduser() if raw else Path(__file__).resolve().parents[2] / "jko-neuralese"
    path = (root / "python").resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"jko-neuralese Python sources not found: {path}")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def _create_qwen_embedding_cache(model_path: Path, tmp_root: Path, source_sha256: str) -> tuple[Path, tuple[int, int]]:
    if len(source_sha256) != 64 or any(char not in "0123456789abcdef" for char in source_sha256):
        raise ValueError("verified Qwen weights need a lowercase SHA-256")
    cache_dir = tmp_root / "relay_atlas_dev_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    output = cache_dir / f"qwen25-05b-embed-f32-{source_sha256}.mmap"
    sidecar = output.with_suffix(".json")
    if output.exists() or sidecar.exists():
        if not output.is_file() or not sidecar.is_file():
            raise FileExistsError(f"incomplete Qwen embedding cache pair: {output}")
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if metadata.get("source_weights_sha256") != source_sha256:
            raise ValueError("Qwen embedding cache source hash mismatch")
        shape = tuple(int(value) for value in metadata["shape"])
        expected_size = int(np.prod(shape)) * np.dtype(np.float32).itemsize
        if output.stat().st_size != expected_size or metadata.get("output_sha256") != _digest(output):
            raise ValueError("Qwen embedding cache is corrupt")
        return output, shape

    partial = output.with_name(output.name + ".partial")
    if partial.exists():
        raise FileExistsError(f"partial Qwen embedding cache already exists: {partial}")
    header, base_offset, raw_mm = qwen25_streaming._load_header(model_path)
    embedding_meta = header["model.embed_tokens.weight"]
    shape = tuple(int(value) for value in embedding_meta["shape"])
    mapping = np.memmap(partial, dtype=np.float32, mode="w+", shape=shape)
    try:
        chunk_rows = 8192
        for first in range(0, shape[0], chunk_rows):
            last = min(shape[0], first + chunk_rows)
            mapping[first:last] = qwen25_streaming.bf16_rows_to_f32(
                raw_mm,
                base_offset,
                embedding_meta,
                range(first, last),
            )
        mapping.flush()
    except Exception:
        del mapping
        partial.unlink(missing_ok=True)
        raise
    del mapping
    del raw_mm
    os.replace(partial, output)
    sidecar.write_text(json.dumps({
        "source_weights_sha256": source_sha256,
        "output_sha256": _digest(output),
        "shape": list(shape),
        "dtype": "float32",
    }, indent=2) + "\n", encoding="utf-8")
    return output, shape


def _construct_backend(model_id: str, descriptor: Mapping[str, Any], root: Path, weights_path: Path, tokenizer_path: Path) -> tuple[str, Any, Any]:
    jko_path = _jko_python_path()
    tokenizer_module = importlib.import_module("full_30layer_latent_cot_benchmark")
    tokenizer = tokenizer_module.ExactBPETokenizer(str(tokenizer_path))
    if model_id == "HuggingFaceTB/SmolLM2-135M":
        audit_module = importlib.import_module("run_causal_relay_audit")
        engine = tokenizer_module.SmolLM2Full30LayerEngine(str(weights_path))
        return "smollm2", engine, {
            "forward_hooked": audit_module.forward_hooked,
            "log_softmax_f64": audit_module.log_softmax_f64,
            "jko_path": str(jko_path),
        }
    if model_id == "Qwen/Qwen2.5-0.5B":
        config_path = _file_path(root, descriptor, "config")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        source_sha256 = None
        weight_record = descriptor.get("files", {}).get("weights", {})
        if isinstance(weight_record, Mapping):
            source_sha256 = weight_record.get("actual_sha256", weight_record.get("expected_sha256"))
        if not isinstance(source_sha256, str):
            raise ValueError("verified Qwen weights need a file SHA-256 in the audit descriptor")
        embedding_path, embedding_shape = _create_qwen_embedding_cache(weights_path, root, source_sha256)
        if embedding_shape != (int(config["vocab_size"]), int(config["hidden_size"])):
            raise ValueError("Qwen embedding shape does not match config.json")
        header, base_offset, raw_mm = qwen25_streaming._load_header(weights_path)
        embedding = np.memmap(embedding_path, dtype=np.float32, mode="r", shape=embedding_shape)
        engine = {
            "config": config,
            "header": header,
            "base_offset": base_offset,
            "raw_mm": raw_mm,
            "embedding_meta": header["model.embed_tokens.weight"],
            "embedding": embedding,
            "final_norm": qwen25_streaming.bf16_bytes_to_f32(raw_mm, base_offset, header["model.norm.weight"]),
            "cos_cache": None,
            "sin_cache": None,
            "model_path": weights_path,
        }
        return "qwen25_streaming", engine, {
            "streaming": qwen25_streaming,
            "log_softmax_f64": importlib.import_module("run_causal_relay_audit").log_softmax_f64,
            "jko_path": str(jko_path),
        }
    raise ValueError(f"unsupported Relay Atlas model family: {model_id}")


class AtlasFamilyModel:
    def __init__(
        self,
        *,
        model_id: str,
        revision: str,
        hidden_dim: int,
        num_layers: int,
        tokenizer: Any,
        engine_kind: str,
        engine: Any,
        helpers: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.id = model_id
        self.revision = revision
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.tokenizer = tokenizer
        self.engine_kind = engine_kind
        self.engine = engine
        self.helpers = dict(helpers or {})
        if self.hidden_dim <= 0 or self.num_layers <= 0:
            raise ValueError("model dimensions must be positive")

    def token_id(self, word: str) -> int:
        return require_single_token(self.tokenizer, word)

    def _token_ids(self, text: str) -> list[int]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("model prompt must be a non-empty string")
        token_ids = self.tokenizer.encode(text)
        if not token_ids:
            raise ValueError("model prompt produced no tokens")
        if len(token_ids) > 128:
            raise ValueError("model prompt exceeds the 128-token pilot context limit")
        return [int(token_id) for token_id in token_ids]

    def _validate_layers(self, layers: Sequence[int]) -> list[int]:
        result = list(layers)
        if not result or any(isinstance(layer, bool) or not isinstance(layer, int) for layer in result):
            raise ValueError("layers must be a non-empty sequence of integer boundaries")
        if len(set(result)) != len(result) or any(layer < 0 or layer > self.num_layers for layer in result):
            raise ValueError("layer boundaries must be unique and within model depth")
        return result

    def insert_prefix(self, boundary: np.ndarray, prefix_slots: Optional[np.ndarray]) -> np.ndarray:
        h = np.asarray(boundary, dtype=np.float32)
        if h.ndim != 2 or h.shape[0] < 1 or h.shape[1] != self.hidden_dim or not np.isfinite(h).all():
            raise ValueError(f"boundary must be finite [tokens, {self.hidden_dim}] float data")
        if prefix_slots is None:
            return h.copy()
        slots = np.asarray(prefix_slots, dtype=np.float32)
        if slots.shape != (4, self.hidden_dim) or not np.isfinite(slots).all():
            raise ValueError(f"prefix_slots must be finite with shape (4, {self.hidden_dim})")
        return np.concatenate((h[:1], slots, h[1:]), axis=0).astype(np.float32)

    def last_token_states(self, texts: Sequence[str], layers: Sequence[int]) -> dict[int, np.ndarray]:
        inputs = list(texts)
        if not inputs:
            raise ValueError("texts must not be empty")
        requested = self._validate_layers(layers)
        if self.engine_kind == "smollm2":
            hook = self.helpers["forward_hooked"]
            output = {layer: [] for layer in requested}
            for text in inputs:
                token_ids = self._token_ids(text)
                embeddings = self.engine.embed_tokens[np.asarray(token_ids, dtype=np.int64)].astype(np.float32)
                _, _, boundaries = hook(self.engine, embeddings, capture_boundaries=True)
                for layer in requested:
                    state = np.asarray(boundaries[layer][-1], dtype=np.float32)
                    if state.shape != (self.hidden_dim,) or not np.isfinite(state).all():
                        raise ValueError(f"invalid SmolLM2 state at boundary {layer}")
                    output[layer].append(state.copy())
            return {layer: np.stack(rows, axis=0) for layer, rows in output.items()}
        if self.engine_kind == "qwen25_streaming":
            states = [self._qwen_embed(self._token_ids(text)) for text in inputs]
            wanted = set(requested)
            captured: dict[int, np.ndarray] = {}
            if 0 in wanted:
                captured[0] = np.stack([state[-1] for state in states]).astype(np.float32)
            streaming = self.helpers["streaming"]
            max_layer = max(requested)
            for layer_index in range(max_layer):
                layer_weights = streaming._load_qwen_layer(
                    self.engine["header"], self.engine["base_offset"], self.engine["raw_mm"], layer_index,
                )
                config = self.engine["config"]
                states = [streaming._layer_forward_single(
                    state,
                    layer_weights,
                    self._cos_cache()[0],
                    self._cos_cache()[1],
                    int(config["num_attention_heads"]),
                    int(config["num_key_value_heads"]),
                    int(config["hidden_size"]) // int(config["num_attention_heads"]),
                    float(config["rms_norm_eps"]),
                ) for state in states]
                del layer_weights
                if layer_index + 1 in wanted:
                    captured[layer_index + 1] = np.stack([state[-1] for state in states]).astype(np.float32)
            return {layer: captured[layer] for layer in requested}
        raise ValueError(f"unsupported engine kind: {self.engine_kind}")

    def _cos_cache(self) -> tuple[np.ndarray, np.ndarray]:
        if self.engine["cos_cache"] is None:
            config = self.engine["config"]
            head_dim = int(config["hidden_size"]) // int(config["num_attention_heads"])
            self.engine["cos_cache"], self.engine["sin_cache"] = self.helpers["streaming"]._rope_tables(
                128,
                head_dim,
                float(config.get("rope_theta", 1_000_000.0)),
            )
        return self.engine["cos_cache"], self.engine["sin_cache"]

    def _qwen_embed(self, token_ids: Sequence[int]) -> np.ndarray:
        streaming = self.helpers["streaming"]
        return streaming.bf16_rows_to_f32(
            self.engine["raw_mm"],
            self.engine["base_offset"],
            self.engine["embedding_meta"],
            token_ids,
        ).astype(np.float32)

    def boundary(self, text: str, layer: int) -> np.ndarray:
        self._validate_layers([layer])
        if self.engine_kind == "smollm2":
            token_ids = self._token_ids(text)
            embeddings = self.engine.embed_tokens[np.asarray(token_ids, dtype=np.int64)].astype(np.float32)
            _, _, boundaries = self.helpers["forward_hooked"](self.engine, embeddings, capture_boundaries=True)
            result = np.asarray(boundaries[layer], dtype=np.float32)
        elif self.engine_kind == "qwen25_streaming":
            states = self.last_token_states([text], [layer])
            state = states[layer][0]
            token_ids = self._token_ids(text)
            if layer == 0:
                result = self._qwen_embed(token_ids)
            else:
                result = self._qwen_boundary_full(text, layer)
            if result.shape[-1] != state.shape[-1]:
                raise ValueError("Qwen boundary width does not match captured state")
        else:
            raise ValueError(f"unsupported engine kind: {self.engine_kind}")
        if result.ndim != 2 or result.shape[1] != self.hidden_dim or not np.isfinite(result).all():
            raise ValueError(f"invalid full-token boundary at layer {layer}")
        return result.copy()

    def _qwen_boundary_full(self, text: str, layer: int) -> np.ndarray:
        state = self._qwen_embed(self._token_ids(text))
        streaming = self.helpers["streaming"]
        config = self.engine["config"]
        cos, sin = self._cos_cache()
        for layer_index in range(layer):
            weights = streaming._load_qwen_layer(
                self.engine["header"], self.engine["base_offset"], self.engine["raw_mm"], layer_index,
            )
            state = streaming._layer_forward_single(
                state,
                weights,
                cos,
                sin,
                int(config["num_attention_heads"]),
                int(config["num_key_value_heads"]),
                int(config["hidden_size"]) // int(config["num_attention_heads"]),
                float(config["rms_norm_eps"]),
            )
            del weights
        return state.astype(np.float32)

    def logprobs_from_boundary(
        self,
        boundary: np.ndarray,
        layer: int,
        prefix_slots: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self._validate_layers([layer])
        state = self.insert_prefix(boundary, prefix_slots)
        if self.engine_kind == "smollm2":
            logits, _, _ = self.helpers["forward_hooked"](
                self.engine,
                state,
                start_layer=layer,
                end_layer=self.num_layers,
            )
            logprobs = self.helpers["log_softmax_f64"](logits)
        elif self.engine_kind == "qwen25_streaming":
            streaming = self.helpers["streaming"]
            config = self.engine["config"]
            cos, sin = self._cos_cache()
            for layer_index in range(layer, self.num_layers):
                weights = streaming._load_qwen_layer(
                    self.engine["header"], self.engine["base_offset"], self.engine["raw_mm"], layer_index,
                )
                state = streaming._layer_forward_single(
                    state,
                    weights,
                    cos,
                    sin,
                    int(config["num_attention_heads"]),
                    int(config["num_key_value_heads"]),
                    int(config["hidden_size"]) // int(config["num_attention_heads"]),
                    float(config["rms_norm_eps"]),
                )
                del weights
            hidden = streaming.rmsnorm(state[-1:], self.engine["final_norm"], float(config["rms_norm_eps"]))[0]
            logits = hidden @ self.engine["embedding"].T
            logprobs = self.helpers["log_softmax_f64"](logits)
        else:
            raise ValueError(f"unsupported engine kind: {self.engine_kind}")
        result = np.asarray(logprobs, dtype=np.float64)
        if result.ndim != 1 or not np.isfinite(result).all():
            raise ValueError("model returned invalid vocabulary log-probabilities")
        return result


def open_family_model(descriptor: Mapping[str, Any], tmp_root: Path | str) -> AtlasFamilyModel:
    if not isinstance(descriptor, Mapping):
        raise ValueError("model descriptor must be a mapping")
    for name in ("id", "revision", "hidden_dim", "num_layers"):
        if name not in descriptor:
            raise ValueError(f"model descriptor missing {name}")
    root = Path(tmp_root).expanduser().resolve()
    weights_path = _file_path(root, descriptor, "weights")
    tokenizer_path = _file_path(root, descriptor, "tokenizer")
    model_id = str(descriptor["id"])
    engine_kind, engine, helpers = _construct_backend(model_id, descriptor, root, weights_path, tokenizer_path)
    tokenizer_module = importlib.import_module("full_30layer_latent_cot_benchmark")
    tokenizer = tokenizer_module.ExactBPETokenizer(str(tokenizer_path))
    return AtlasFamilyModel(
        model_id=model_id,
        revision=str(descriptor["revision"]),
        hidden_dim=int(descriptor["hidden_dim"]),
        num_layers=int(descriptor["num_layers"]),
        tokenizer=tokenizer,
        engine_kind=engine_kind,
        engine=engine,
        helpers=helpers,
    )
