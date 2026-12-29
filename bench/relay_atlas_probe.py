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


def _rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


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

    _LAYER_CHUNK = 64
    _VOCAB_CHUNK = 16384
    _LOGIT_CHUNK = 128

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

    def _embed_batch(self, token_id_lists: Sequence[Sequence[int]]) -> np.ndarray:
        if self.engine_kind == "smollm2":
            rows = [
                self.engine.embed_tokens[np.asarray(ids, dtype=np.int64)].astype(np.float32)
                for ids in token_id_lists
            ]
        elif self.engine_kind == "qwen25_streaming":
            rows = [self._qwen_embed(ids) for ids in token_id_lists]
        else:
            raise ValueError(f"unsupported engine kind: {self.engine_kind}")
        states = np.stack(rows, axis=0).astype(np.float32, copy=False)
        if states.ndim != 3 or states.shape[2] != self.hidden_dim or not np.isfinite(states).all():
            raise ValueError("invalid batched prompt embeddings")
        return states

    def _smol_layer_batch(self, states: np.ndarray, lw: Mapping[str, np.ndarray]) -> np.ndarray:
        engine = self.engine
        batch, seq_len, dim = states.shape
        heads, kv_heads, head_dim = engine.num_heads, engine.num_kv_heads, engine.head_dim
        flat_dim = batch * seq_len
        scale = np.float32(1.0 / math.sqrt(head_dim))
        cos = engine.cos_cache[:seq_len, None, :]
        sin = engine.sin_cache[:seq_len, None, :]
        causal = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)

        xn = engine._rmsnorm(states, lw["in_norm"], engine.eps)
        q = (xn.reshape(flat_dim, dim) @ lw["q"].T).reshape(batch, seq_len, heads, head_dim)
        k = (xn.reshape(flat_dim, dim) @ lw["k"].T).reshape(batch, seq_len, kv_heads, head_dim)
        v = (xn.reshape(flat_dim, dim) @ lw["v"].T).reshape(batch, seq_len, kv_heads, head_dim)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        k = np.repeat(k, engine.kv_groups, axis=2)
        v = np.repeat(v, engine.kv_groups, axis=2)
        qt = np.transpose(q, (0, 2, 1, 3))
        kt = np.transpose(k, (0, 2, 3, 1))
        vt = np.transpose(v, (0, 2, 1, 3))
        scores = (qt @ kt) * scale + causal[None, None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        ctx = np.transpose(probs @ vt, (0, 2, 1, 3)).reshape(batch, seq_len, heads * head_dim)
        h = states + (ctx.reshape(flat_dim, dim) @ lw["o"].T).reshape(batch, seq_len, dim)
        mn = engine._rmsnorm(h, lw["post_norm"], engine.eps)
        gate = (mn.reshape(flat_dim, dim) @ lw["gate"].T).reshape(batch, seq_len, -1)
        silu = gate / (np.float32(1.0) + np.exp(-np.clip(gate, -20.0, 20.0)))
        up = (mn.reshape(flat_dim, dim) @ lw["up"].T).reshape(batch, seq_len, -1)
        return h + ((silu * up).reshape(flat_dim, -1) @ lw["down"].T).reshape(batch, seq_len, dim)

    def _qwen_layer_batch(self, states: np.ndarray, lw: Mapping[str, np.ndarray]) -> np.ndarray:
        streaming = self.helpers["streaming"]
        config = self.engine["config"]
        batch, seq_len, dim = states.shape
        heads = int(config["num_attention_heads"])
        kv_heads = int(config["num_key_value_heads"])
        head_dim = dim // heads
        kv_groups = heads // kv_heads
        eps = float(config["rms_norm_eps"])
        flat_dim = batch * seq_len
        scale = np.float32(1.0 / math.sqrt(head_dim))
        cos, sin = self._cos_cache()
        c = cos[:seq_len, None, :]
        s = sin[:seq_len, None, :]
        causal = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)

        xn = streaming.rmsnorm(states, lw["in_norm"], eps)
        flat = xn.reshape(flat_dim, dim)
        q = (flat @ lw["q"].T + lw["qb"]).reshape(batch, seq_len, heads, head_dim)
        k = (flat @ lw["k"].T + lw["kb"]).reshape(batch, seq_len, kv_heads, head_dim)
        v = (flat @ lw["v"].T + lw["vb"]).reshape(batch, seq_len, kv_heads, head_dim)
        q = q * c + _rotate_half(q) * s
        k = k * c + _rotate_half(k) * s
        k = np.repeat(k, kv_groups, axis=2)
        v = np.repeat(v, kv_groups, axis=2)
        qt = np.transpose(q, (0, 2, 1, 3))
        kt = np.transpose(k, (0, 2, 3, 1))
        vt = np.transpose(v, (0, 2, 1, 3))
        scores = (qt @ kt) * scale + causal[None, None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        ctx = np.transpose(probs @ vt, (0, 2, 1, 3)).reshape(batch, seq_len, heads * head_dim)
        h = states + (ctx.reshape(flat_dim, dim) @ lw["o"].T).reshape(batch, seq_len, dim)
        mn = streaming.rmsnorm(h, lw["post_norm"], eps)
        gate = mn.reshape(flat_dim, dim) @ lw["gate"].T
        silu = gate / (np.float32(1.0) + np.exp(-np.clip(gate, -20.0, 20.0)))
        up = mn.reshape(flat_dim, dim) @ lw["up"].T
        return h + ((silu * up) @ lw["down"].T).reshape(batch, seq_len, dim)

    def _advance_batch_layer(self, states: np.ndarray, layer_index: int) -> None:
        batch = states.shape[0]
        chunk = self._LAYER_CHUNK
        if self.engine_kind == "smollm2":
            lw = self.engine.layers[layer_index]
            for first in range(0, batch, chunk):
                last = min(batch, first + chunk)
                states[first:last] = self._smol_layer_batch(states[first:last], lw)
            return
        if self.engine_kind == "qwen25_streaming":
            streaming = self.helpers["streaming"]
            engine = self.engine
            lw = streaming._load_qwen_layer(engine["header"], engine["base_offset"], engine["raw_mm"], layer_index)
            try:
                for first in range(0, batch, chunk):
                    last = min(batch, first + chunk)
                    states[first:last] = self._qwen_layer_batch(states[first:last], lw)
            finally:
                del lw
            return
        raise ValueError(f"unsupported engine kind: {self.engine_kind}")

    def _run_layer_range_batch(
        self,
        states: np.ndarray,
        start_layer: int,
        end_layer: int,
        capture_layers: Sequence[int],
        *,
        full: bool,
    ) -> dict[int, np.ndarray]:
        wanted = set(int(layer) for layer in capture_layers)
        captures: dict[int, np.ndarray] = {}

        def record(layer: int) -> None:
            if layer in wanted:
                captures[layer] = states.copy() if full else states[:, -1, :].copy()

        record(start_layer)
        for layer_index in range(start_layer, end_layer):
            self._advance_batch_layer(states, layer_index)
            record(layer_index + 1)
        return captures

    def last_token_states(self, texts: Sequence[str], layers: Sequence[int]) -> dict[int, np.ndarray]:
        inputs = list(texts)
        if not inputs:
            raise ValueError("texts must not be empty")
        requested = self._validate_layers(layers)
        tokenized = [self._token_ids(text) for text in inputs]
        groups: dict[int, list[tuple[int, list[int]]]] = {}
        for index, ids in enumerate(tokenized):
            groups.setdefault(len(ids), []).append((index, ids))
        output = {layer: [None] * len(inputs) for layer in requested}
        max_layer = max(requested)
        for length in sorted(groups):
            members = groups[length]
            states = self._embed_batch([ids for _, ids in members])
            captured = self._run_layer_range_batch(states, 0, max_layer, requested, full=False)
            for layer in requested:
                rows = captured[layer]
                for row_index, (original_index, _) in enumerate(members):
                    state = np.asarray(rows[row_index], dtype=np.float32)
                    if state.shape != (self.hidden_dim,) or not np.isfinite(state).all():
                        raise ValueError(f"invalid batched state at boundary {layer}")
                    output[layer][original_index] = state.copy()
        return {layer: np.stack(rows, axis=0).astype(np.float32) for layer, rows in output.items()}

    def boundaries_batch(self, texts: Sequence[str], layers: Sequence[int]) -> list[dict[int, np.ndarray]]:
        inputs = list(texts)
        if not inputs or any(not isinstance(text, str) or not text.strip() for text in inputs):
            raise ValueError("texts must be a non-empty list of non-empty strings")
        requested = self._validate_layers(layers)
        tokenized = [self._token_ids(text) for text in inputs]
        result: list[dict[int, np.ndarray]] = [{} for _ in inputs]
        groups: dict[int, list[tuple[int, list[int]]]] = {}
        for index, ids in enumerate(tokenized):
            groups.setdefault(len(ids), []).append((index, ids))
        max_layer = max(requested)
        for length in sorted(groups):
            members = groups[length]
            states = self._embed_batch([ids for _, ids in members])
            captured = self._run_layer_range_batch(states, 0, max_layer, requested, full=True)
            for layer in requested:
                rows = captured[layer]
                for row_index, (original_index, _) in enumerate(members):
                    boundary = np.asarray(rows[row_index], dtype=np.float32).copy()
                    if boundary.ndim != 2 or boundary.shape != (length, self.hidden_dim) or not np.isfinite(boundary).all():
                        raise ValueError(f"invalid full-token boundary at layer {layer}")
                    result[original_index][layer] = boundary
        for layer in requested:
            for entry in result:
                if layer not in entry:
                    raise ValueError(f"missing full-token boundary at layer {layer}")
        return result

    def boundary(self, text: str, layer: int) -> np.ndarray:
        requested = self._validate_layers([layer])
        return self.boundaries_batch([text], requested)[0][requested[0]]

    def _vocab_weight_matrix(self) -> np.ndarray:
        if self.engine_kind == "smollm2":
            return self.engine.embed_tokens
        if self.engine_kind == "qwen25_streaming":
            return self.engine["embedding"]
        raise ValueError(f"unsupported engine kind: {self.engine_kind}")

    def _final_norm_batch(self, hidden: np.ndarray) -> np.ndarray:
        if self.engine_kind == "smollm2":
            engine = self.engine
            return np.asarray(engine._rmsnorm(hidden, engine.final_norm, engine.eps), dtype=np.float32)
        if self.engine_kind == "qwen25_streaming":
            streaming = self.helpers["streaming"]
            eps = float(self.engine["config"]["rms_norm_eps"])
            return np.asarray(streaming.rmsnorm(hidden, self.engine["final_norm"], eps), dtype=np.float32)
        raise ValueError(f"unsupported engine kind: {self.engine_kind}")

    def _logprob_pairs_from_hidden(
        self,
        hidden: np.ndarray,
        target_ids: Sequence[int],
        alternate_ids: Sequence[int],
    ) -> list[tuple[float, float]]:
        vocab_weight = self._vocab_weight_matrix()
        vocab_size, dim = vocab_weight.shape
        if dim != self.hidden_dim or hidden.shape[1] != dim:
            raise ValueError("vocabulary projection dimension mismatch")
        batch = hidden.shape[0]
        targets = np.asarray(target_ids, dtype=np.int64)
        alternates = np.asarray(alternate_ids, dtype=np.int64)
        max_logit = np.full((batch,), -np.inf, dtype=np.float64)
        sum_exp = np.zeros((batch,), dtype=np.float64)
        target_logit = np.zeros((batch,), dtype=np.float64)
        alternate_logit = np.zeros((batch,), dtype=np.float64)
        for v_first in range(0, vocab_size, self._VOCAB_CHUNK):
            v_last = min(vocab_size, v_first + self._VOCAB_CHUNK)
            block = np.asarray(vocab_weight[v_first:v_last], dtype=np.float32)
            for q_first in range(0, batch, self._LOGIT_CHUNK):
                q_last = min(batch, q_first + self._LOGIT_CHUNK)
                logits = (hidden[q_first:q_last] @ block.T).astype(np.float64)
                chunk_max = np.max(logits, axis=1)
                new_max = np.maximum(max_logit[q_first:q_last], chunk_max)
                sum_exp[q_first:q_last] = (
                    sum_exp[q_first:q_last] * np.exp(max_logit[q_first:q_last] - new_max)
                    + np.exp(logits - new_max[:, None]).sum(axis=1)
                )
                max_logit[q_first:q_last] = new_max
                for values, ids in ((target_logit, targets), (alternate_logit, alternates)):
                    local_ids = ids[q_first:q_last]
                    positions = np.nonzero((local_ids >= v_first) & (local_ids < v_last))[0]
                    if positions.size:
                        values[q_first + positions] = logits[positions, local_ids[positions] - v_first]
        log_normalizer = max_logit + np.log(sum_exp)
        if not np.isfinite(log_normalizer).all():
            raise ValueError("model returned non-finite vocabulary normalization")
        return [
            (float(target_logit[i] - log_normalizer[i]), float(alternate_logit[i] - log_normalizer[i]))
            for i in range(batch)
        ]

    def score_pairs_batch(
        self,
        cases: Sequence[tuple[np.ndarray, int, Optional[np.ndarray], int, int]],
    ) -> list[tuple[float, float]]:
        cases = list(cases)
        if not cases:
            return []
        vocab_size = self._vocab_weight_matrix().shape[0]
        results: list[Optional[tuple[float, float]]] = [None] * len(cases)
        groups: dict[tuple[int, int], list[tuple[int, np.ndarray, int, int]]] = {}
        for index, case in enumerate(cases):
            if not isinstance(case, (tuple, list)) or len(case) != 5:
                raise ValueError("score_pairs_batch case must be (boundary, layer, prefix_slots, target_id, alternate_id)")
            boundary, layer, prefix_slots, target_id, alternate_id = case
            layer = self._validate_layers([layer])[0]
            inserted = self.insert_prefix(boundary, prefix_slots)
            for token_id in (target_id, alternate_id):
                if isinstance(token_id, bool) or not isinstance(token_id, (int, np.integer)) or not (0 <= int(token_id) < vocab_size):
                    raise ValueError(f"answer token id out of range for {self.id}: {token_id!r}")
            key = (layer, int(inserted.shape[0]))
            groups.setdefault(key, []).append((index, inserted, int(target_id), int(alternate_id)))
        for (layer, seq_len), rows in groups.items():
            states = np.stack([row[1] for row in rows], axis=0).astype(np.float32, copy=False)
            captures = self._run_layer_range_batch(
                states, layer, self.num_layers, (self.num_layers,), full=False,
            )
            hidden = self._final_norm_batch(captures[self.num_layers])
            pairs = self._logprob_pairs_from_hidden(
                hidden,
                [row[2] for row in rows],
                [row[3] for row in rows],
            )
            for (index, _, _, _), pair in zip(rows, pairs):
                if not (math.isfinite(pair[0]) and math.isfinite(pair[1])):
                    raise ValueError("model returned non-finite answer log-probabilities")
                results[index] = pair
        return [pair for pair in results if pair is not None]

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
