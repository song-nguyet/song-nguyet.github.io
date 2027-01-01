#!/usr/bin/env python3
"""DRAFT-BENCH-AGENT latent-bus transport contract (pure stdlib, synthetic scaffold only)."""
from __future__ import annotations

import hashlib
import json
import math
import random
import struct
from typing import Any, Dict, List, Mapping, Sequence

PROTOCOL_VERSION = "bench-agent-latent-bus-v1"
SLOT_COUNT: Mapping[str, int] = {"latent_k1": 1, "latent_bus_k3": 3}
FOCUS_VALUES = 4
SLOT_BYTES = FOCUS_VALUES * 4
DEFAULT_PAYLOAD_BUDGET = 64
_SLOT_STRUCT = struct.Struct("<4f")


def _validate_vector(values: Sequence[float], *, dim: int = FOCUS_VALUES) -> List[float]:
    if not isinstance(values, (list, tuple)) or len(values) != dim:
        raise ValueError(f"slot must contain exactly {dim} values")
    out: List[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("slot values must be finite numbers")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("slot values must be finite")
        out.append(number)
    return out


def encode_slot(values: Sequence[float]) -> bytes:
    return _SLOT_STRUCT.pack(*_validate_vector(values))


def decode_slot(data: bytes) -> List[float]:
    if not isinstance(data, (bytes, bytearray)) or len(data) != SLOT_BYTES:
        raise ValueError(f"slot bytes must be exactly {SLOT_BYTES} bytes")
    values = list(_SLOT_STRUCT.unpack(bytes(data)))
    if any(not math.isfinite(value) for value in values):
        raise ValueError("decoded slot contains non-finite values")
    return values


def encode_slots(slots: Sequence[Sequence[float]]) -> bytes:
    pairs = [_validate_vector(slot) for slot in slots]
    if not 1 <= len(pairs) <= max(SLOT_COUNT.values()):
        raise ValueError(f"slot count must be in [1, {max(SLOT_COUNT.values())}]")
    return b"".join(encode_slot(pair) for pair in pairs)


def _canonical_slots(slots: Sequence[Sequence[float]]) -> List[List[float]]:
    if not isinstance(slots, (list, tuple)) or not slots:
        raise ValueError("slots must be a non-empty sequence")
    return [_validate_vector(slot) for slot in slots]


def slot_digest(slots: Sequence[Sequence[float]]) -> str:
    canonical = _canonical_slots(slots)
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _seeded_ints(*parts: Any) -> int:
    raw = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little")


def fragment_slots(
    fragment_index: int,
    fragment_id: str,
    count: int,
    dim: int = FOCUS_VALUES,
    seed: int = 0,
) -> List[List[float]]:
    if isinstance(fragment_index, bool) or not isinstance(fragment_index, int) or fragment_index < 0:
        raise ValueError("fragment_index must be a non-negative int")
    if not isinstance(fragment_id, str) or not fragment_id:
        raise ValueError("fragment_id must be a non-empty string")
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= max(SLOT_COUNT.values()):
        raise ValueError(f"count must be in [1, {max(SLOT_COUNT.values())}]")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError("dim must be a positive int")
    rng = random.Random(_seeded_ints(PROTOCOL_VERSION, seed, fragment_index, fragment_id))
    return [[round(rng.uniform(-1.0, 1.0), 6) for _ in range(dim)] for _ in range(count)]


def repeated_k1_slots(slots: Sequence[Sequence[float]], count: int) -> List[List[float]]:
    canonical = _canonical_slots(slots)
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= max(SLOT_COUNT.values()):
        raise ValueError(f"count must be in [1, {max(SLOT_COUNT.values())}]")
    return [list(canonical[0]) for _ in range(count)]


def random_slots(count: int, dim: int = FOCUS_VALUES, seed: int = 0) -> List[List[float]]:
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= max(SLOT_COUNT.values()):
        raise ValueError(f"count must be in [1, {max(SLOT_COUNT.values())}]")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError("dim must be a positive int")
    rng = random.Random(_seeded_ints(PROTOCOL_VERSION, "random", seed, count, dim))
    return [[round(rng.uniform(-1.0, 1.0), 6) for _ in range(dim)] for _ in range(count)]


def shuffle_slots(slots: Sequence[Sequence[float]], seed: int = 0) -> List[List[float]]:
    canonical = _canonical_slots(slots)
    rng = random.Random(_seeded_ints(PROTOCOL_VERSION, "shuffle", seed, len(canonical)))
    shuffled = [list(row) for row in canonical]
    rng.shuffle(shuffled)
    return shuffled


def slot_bytes(mode: str) -> int:
    if not isinstance(mode, str) or not mode:
        raise ValueError("mode must be a non-empty string")
    if mode in SLOT_COUNT:
        return SLOT_COUNT[mode] * SLOT_BYTES
    if mode in ("oracle", "text_relay", "no_sender"):
        return 0
    raise ValueError(f"unknown mode {mode!r}")


def latent_usage(mode: str, payload_budget_bytes: int = DEFAULT_PAYLOAD_BUDGET) -> Dict[str, int]:
    if isinstance(payload_budget_bytes, bool) or not isinstance(payload_budget_bytes, int) or payload_budget_bytes < 0:
        raise ValueError("payload_budget_bytes must be a non-negative int")
    slot_bytes_used = slot_bytes(mode)
    if mode == "oracle":
        return {"payload_bytes": 0, "receiver_calls": 0, "sender_calls": 0, "slots": 0}
    if mode == "no_sender":
        return {"payload_bytes": 0, "receiver_calls": 1, "sender_calls": 0, "slots": 0}
    if mode == "text_relay":
        return {
            "payload_bytes": payload_budget_bytes,
            "receiver_calls": 1,
            "sender_calls": 1,
            "slots": 0,
        }
    slots = SLOT_COUNT[mode]
    if slot_bytes_used > payload_budget_bytes:
        raise ValueError(
            f"mode {mode} needs {slot_bytes_used} payload bytes, budget is {payload_budget_bytes}"
        )
    return {"payload_bytes": slot_bytes_used, "receiver_calls": 1, "sender_calls": 1, "slots": slots}
