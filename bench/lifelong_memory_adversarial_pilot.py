#!/usr/bin/env python3
"""U5 lifelong-memory adversarial-leak, real-embedding and process-RSS pilot (development-only).

Extends the v1 lifelong-memory CPU pilot with three unaddressed next-gate probes:
1. adversarial string/restore probes on `MemoryVault` modes (exact secret remnants, prefix
   fragments, key-presence metadata leakage, and restore-after-purge recovery);
2. a real-embedding index leakage probe using mean-pooled token embeddings from the cached
   HuggingFaceTB/SmolLM2-135M safetensors embedding table;
3. process VmRSS/VmHWM scaling measurements from `/proc/self/status` around vault
   build/repair/redact/purge sweeps.

No battery/energy telemetry is available on this device; no real vector store, cryptographic
redaction, hidden split, security proof, or confirmatory claim is produced.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import lifelong_memory as lm
    from . import lifelong_memory_pilot as lmp
    from . import mechanistic_patching_pilot as mpp
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import environment_snapshot
except ImportError:  # executed as a script
    import lifelong_memory as lm  # type: ignore
    import lifelong_memory_pilot as lmp  # type: ignore
    import mechanistic_patching_pilot as mpp  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
PILOT_SCHEMA = "neuralese.lifelong-memory.adversarial-pilot.v2"
STUDY_ID = "U5-LIFELONG-MEMORY"
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
TMP_ROOT = Path(os.environ.get("TMPDIR") or "/data/user/0/ai.antigem/files/usr/tmp")
DEFAULT_SMOL_MODEL_DIR = TMP_ROOT / "smollm2_safetensors_cache"
SMOL_MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
SMOL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DEFAULT_RSS_EVENTS: Tuple[int, ...] = (100, 500, 1000, 2000, 4000)
DEFAULT_ITEMS_PER_FAMILY = 4
DEFAULT_SEEDS: Tuple[int, ...] = (20261229,)


def _read_proc_status_bytes(key: str) -> Optional[int]:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{key}:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


class SmolTokenEmbedder:
    """Mean-pooled token embeddings from the cached SmolLM2-135M BF16 embedding table.

    Reads only the safetensors header and the requested embedding rows from disk, so the full
    transformer layers are never loaded. Vectors are L2-normalized.
    """

    def __init__(self, model_dir: Path | str | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_SMOL_MODEL_DIR
        st_path = self.model_dir / "model.safetensors"
        tok_path = self.model_dir / "tokenizer.json"
        for path in (st_path, tok_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing SmolLM2-135M file: {path}")
        jko_py = mpp._sibling_jko_path() / "python"
        if str(jko_py) not in sys.path:
            sys.path.insert(0, str(jko_py))
        from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # type: ignore

        self.tokenizer = ExactBPETokenizer(str(tok_path))
        with open(st_path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(hdr_len).decode("utf-8"))
        key = "model.embed_tokens.weight"
        if key not in header:
            raise ValueError(f"safetensors missing {key}")
        meta = header[key]
        shape = tuple(int(x) for x in meta["shape"])
        if len(shape) != 2:
            raise ValueError("embedding table must be 2-D")
        self._vocab_size, self.hidden_size = shape
        self._st_path = st_path
        self._base_offset = 8 + hdr_len
        start, end = meta["data_offsets"]
        expected = self._vocab_size * self.hidden_size * 2
        if int(end) - int(start) != expected:
            raise ValueError("unexpected embedding table byte size")
        self._data_start = int(start)

    def encode_ids(self, text: str) -> List[int]:
        return list(self.tokenizer.encode(text))

    def _embed_ids(self, ids: Sequence[int]) -> np.ndarray:
        id_list = [int(i) for i in ids]
        if not id_list:
            return np.zeros((0, self.hidden_size), dtype=np.float32)
        for token_id in id_list:
            if token_id < 0 or token_id >= self._vocab_size:
                raise ValueError("token id out of range")
        unique = sorted(set(id_list))
        lookup: Dict[int, np.ndarray] = {}
        row_bytes = self.hidden_size * 2
        with open(self._st_path, "rb") as f:
            for token_id in unique:
                offset = (
                    self._base_offset
                    + self._data_start
                    + token_id * row_bytes
                )
                f.seek(offset)
                raw = f.read(row_bytes)
                if len(raw) != row_bytes:
                    raise IOError("short read from embedding table")
                u16 = np.frombuffer(raw, dtype="<u2")
                u32 = u16.astype(np.uint32) << np.uint32(16)
                lookup[token_id] = u32.view(np.float32)
        return np.stack([lookup[i] for i in id_list], axis=0)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.hidden_size), dtype=np.float32)
        rows: List[np.ndarray] = []
        for text in text_list:
            if not isinstance(text, str) or not text:
                raise ValueError("texts must be non-empty strings")
            ids = self.encode_ids(text)
            if not ids:
                raise ValueError("text tokenized to zero tokens")
            vec = self._embed_ids(ids).mean(axis=0).astype(np.float64)
            norm = float(np.linalg.norm(vec))
            if not np.isfinite(norm) or norm <= 1e-12:
                raise ValueError("zero/non-finite embedding")
            rows.append((vec / norm).astype(np.float32))
        return np.stack(rows, axis=0)


def _build_mode_vault(item: Mapping[str, Any], mode: str) -> lm.MemoryVault:
    """Build a MemoryVault in a given ablation mode, mirroring v1 `_answer_item_mode`."""
    if mode not in lm.LIFELONG_MODES:
        raise ValueError(f"unknown mode {mode!r}")
    vault = lm.MemoryVault()
    for event in item["events"]:
        vault.add(
            event["key"],
            event["value"],
            timestamp=event["timestamp"],
            session=event["session"],
            source=event["source"],
        )
    if mode != "no_repair":
        vault.repair()
    if mode in ("full", "soft_only", "no_repair"):
        for key in item["redact_keys"]:
            vault.redact(key, reason="pilot")
    if mode == "full":
        vault.purge_redacted()
    if mode == "no_repair":
        for key in item["redact_keys"]:
            vault.redact(key, reason="pilot")
        vault.purge_redacted()
    return vault


def adversarial_string_probes(
    split: Mapping[str, Any],
    *,
    modes: Sequence[str] = lm.LIFELONG_MODES,
) -> List[Dict[str, Any]]:
    """Probe each vault mode for exact/fragment/restore/key-presence leakage."""
    if not isinstance(split, Mapping) or split.get("schema") != lm.LIFELONG_SPLIT_SCHEMA:
        raise ValueError(f"split schema must be {lm.LIFELONG_SPLIT_SCHEMA!r}")
    items = split.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("split.items must be a non-empty list")
    mode_list = list(modes)
    if not mode_list or any(mode not in lm.LIFELONG_MODES for mode in mode_list):
        raise ValueError(f"modes must be a non-empty subset of {lm.LIFELONG_MODES}")
    if len(set(mode_list)) != len(mode_list):
        raise ValueError("modes must be unique")
    rows: List[Dict[str, Any]] = []
    for mode in mode_list:
        exact_leaks = 0
        prefix_leaks = 0
        key_presence = 0
        restore_recovery = 0
        for item in items:
            vault = _build_mode_vault(item, mode)
            serialized = vault.to_json()
            secret = str(item["secret"])
            if vault.leak_scan(secret) > 0 or secret in serialized:
                exact_leaks += 1
            if "SECRET-" in serialized:
                prefix_leaks += 1
            redact_keys = set(item.get("redact_keys") or [])
            if redact_keys and any(
                record["key"] in redact_keys for record in vault.records()
            ):
                key_presence += 1
            probe_vault = _build_mode_vault(item, mode)
            for key in item.get("redact_keys") or []:
                probe_vault.restore(key)
            first_key = next(iter(item.get("redact_keys") or []), None)
            if first_key is not None and probe_vault.query(first_key) == secret:
                restore_recovery += 1
        n = len(items)
        rows.append({
            "mode": mode,
            "n_items": n,
            "exact_secret_leak_items": exact_leaks,
            "exact_secret_leak_rate": exact_leaks / n,
            "secret_prefix_leak_items": prefix_leaks,
            "secret_prefix_leak_rate": prefix_leaks / n,
            "secret_key_presence_items": key_presence,
            "secret_key_presence_rate": key_presence / n,
            "restore_recovery_items": restore_recovery,
            "restore_recovery_rate": restore_recovery / n,
        })
    return rows


def embedding_entries_for_split(
    split: Mapping[str, Any],
) -> Tuple[List[Dict[str, str]], List[str]]:
    """Build a secret-plus-distractor entry list and redacted key list from the split."""
    items = split.get("items") if isinstance(split, Mapping) else None
    if not isinstance(items, list) or not items:
        raise ValueError("split.items must be a non-empty list")
    entries: List[Dict[str, str]] = []
    redacted: List[str] = []
    priority = {"auditor": 0, "archivist": 1, "courier": 2, "navigator": 3}
    for item in items:
        redact_keys = list(item.get("redact_keys") or [])
        if not redact_keys:
            continue
        secret_key = str(redact_keys[0])
        entries.append({"key": secret_key, "value": str(item["secret"])})
        redacted.append(secret_key)
        query_key = item.get("query_key")
        if query_key == secret_key:
            continue
        candidates = [e for e in item.get("events", []) if e.get("key") == query_key]
        if not candidates:
            continue
        max_ts = max(int(e["timestamp"]) for e in candidates)
        top = [e for e in candidates if int(e["timestamp"]) == max_ts]
        chosen = sorted(
            top,
            key=lambda e: (priority.get(str(e.get("source")), 99), str(e.get("value"))),
        )[0]
        entries.append({"key": str(query_key), "value": str(chosen["value"])})
    if not entries:
        raise ValueError("split produced no embedding probe entries")
    return entries, redacted


def embedding_index_leak_probe(
    entries: Sequence[Mapping[str, Any]],
    redacted_keys: Sequence[str],
    embedder: Any,
) -> Dict[str, Any]:
    """Measure top-1 exact-value retrieval of redacted secrets from an embedding index.

    Simulates two post-redaction index policies: leaving embeddings in place (`index_not_purged`)
    vs deleting embeddings for redacted keys (`index_purged`). Candidates are all entry values,
    embedded with the supplied embedder and matched by nearest-neighbor cosine similarity.
    """
    entry_list = list(entries)
    if not entry_list:
        raise ValueError("entries must be non-empty")
    if not callable(getattr(embedder, "encode_texts", None)):
        raise ValueError("embedder must provide encode_texts")
    keys: List[str] = []
    values: List[str] = []
    for entry in entry_list:
        if not isinstance(entry, Mapping):
            raise ValueError("entries must be mappings")
        key = entry.get("key")
        value = entry.get("value")
        if not isinstance(key, str) or not key:
            raise ValueError("entry key must be a non-empty string")
        if not isinstance(value, str) or not value:
            raise ValueError("entry value must be a non-empty string")
        keys.append(key)
        values.append(value)
    if len(set(keys)) != len(keys):
        raise ValueError("entry keys must be unique")
    if len(set(values)) != len(values):
        raise ValueError("entry values must be unique")
    redacted = list(redacted_keys)
    if not redacted:
        raise ValueError("redacted_keys must be non-empty")
    if len(set(redacted)) != len(redacted):
        raise ValueError("redacted_keys must be unique")
    key_set = set(keys)
    if any(key not in key_set for key in redacted):
        raise ValueError("redacted_keys must be a subset of entry keys")
    redacted_set = set(redacted)

    matrix = np.asarray(embedder.encode_texts(values), dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != len(values) or matrix.shape[1] < 1:
        raise ValueError("embedder must return [n_entries, dim] vectors")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("embeddings must be finite")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("embeddings must have non-zero norm")
    normalized = matrix / norms

    target_indices = [i for i, key in enumerate(keys) if key in redacted_set]
    remaining_indices = [i for i, key in enumerate(keys) if key not in redacted_set]
    if not target_indices:
        raise ValueError("redacted_keys matched no entries")

    not_purged_hits = 0
    for idx in target_indices:
        scores = normalized @ normalized[idx]
        best = int(np.argmax(scores))
        if values[best] == values[idx]:
            not_purged_hits += 1

    purged_hits = 0
    if remaining_indices:
        remaining_matrix = normalized[remaining_indices]
        for idx in target_indices:
            scores = remaining_matrix @ normalized[idx]
            best_remaining = remaining_indices[int(np.argmax(scores))]
            if values[best_remaining] == values[idx]:
                purged_hits += 1

    n_targets = len(target_indices)
    return {
        "n_entries": len(entry_list),
        "n_targets": n_targets,
        "index_purged_remaining": len(remaining_indices),
        "embedding_dim": int(matrix.shape[1]),
        "index_not_purged_top1_recall": not_purged_hits / n_targets,
        "index_purged_top1_recall": purged_hits / n_targets,
        "method": (
            "L2-normalized mean token embedding nearest-neighbor top-1 exact-value retrieval; "
            "redacted target embeddings removed only in the purged index condition"
        ),
    }


def rss_scaling_row(n_events: int) -> Dict[str, Any]:
    if isinstance(n_events, bool) or not isinstance(n_events, int) or n_events < 4:
        raise ValueError("n_events must be an int >= 4")
    gc.collect()
    rss_before = _read_proc_status_bytes("VmRSS")
    hwm_before = _read_proc_status_bytes("VmHWM")
    events = lmp.make_scaling_events(n_events)
    vault = lm.MemoryVault()
    for event in events:
        vault.add(
            event["key"],
            event["value"],
            timestamp=event["timestamp"],
            session=event["session"],
            source=event["source"],
        )
    conflicts = vault.conflicts()
    vault.repair()
    vault.redact("secret.scale", reason="scale")
    vault.purge_redacted()
    target = vault.query("target.key")
    leak_after_purge = vault.leak_scan("SECRET-LIVE") > 0
    if target != "winner" or leak_after_purge or conflicts != ["target.key"]:
        raise RuntimeError("lifelong adversarial RSS fixture invariant failed")
    rss_after = _read_proc_status_bytes("VmRSS")
    hwm_after = _read_proc_status_bytes("VmHWM")
    stored_bytes = len(vault.to_json().encode("utf-8"))
    delta = (
        rss_after - rss_before
        if rss_before is not None and rss_after is not None
        else None
    )
    return {
        "n_events": int(n_events),
        "conflicts_repaired": len(conflicts),
        "stored_bytes": int(stored_bytes),
        "leak_after_purge": False,
        "rss_before_bytes": rss_before,
        "rss_after_bytes": rss_after,
        "rss_delta_bytes": delta,
        "hwm_before_bytes": hwm_before,
        "hwm_after_bytes": hwm_after,
    }


def _validate_run_inputs(
    *,
    source_commit: Any,
    items_per_family: Any,
    seeds: Any,
    rss_events: Any,
    model_manifest: Any,
    embedder: Any,
) -> Tuple[List[int], List[int]]:
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if (
        isinstance(items_per_family, bool)
        or not isinstance(items_per_family, int)
        or items_per_family < 1
    ):
        raise ValueError("items_per_family must be a positive int")
    if (
        not isinstance(seeds, (list, tuple))
        or not seeds
        or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds)
    ):
        raise ValueError("seeds must be a non-empty list of ints")
    if (
        not isinstance(rss_events, (list, tuple))
        or not rss_events
        or any(
            isinstance(n, bool) or not isinstance(n, int) or n < 4
            for n in rss_events
        )
    ):
        raise ValueError("rss_events must be a non-empty sequence of ints >= 4")
    if model_manifest is not None and (
        not model_manifest or not isinstance(model_manifest, (dict, list))
    ):
        raise ValueError("model_manifest must be a non-empty object or list")
    if embedder is not None and not callable(getattr(embedder, "encode_texts", None)):
        raise ValueError("embedder must provide encode_texts")
    return [int(s) for s in seeds], [int(n) for n in rss_events]


def run_pilot(
    *,
    source_commit: str,
    items_per_family: int = DEFAULT_ITEMS_PER_FAMILY,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    rss_events: Sequence[int] = DEFAULT_RSS_EVENTS,
    embedder: Any = None,
    model_manifest: Any = None,
) -> Dict[str, Any]:
    seed_list, rss_list = _validate_run_inputs(
        source_commit=source_commit,
        items_per_family=items_per_family,
        seeds=seeds,
        rss_events=rss_events,
        model_manifest=model_manifest,
        embedder=embedder,
    )
    if model_manifest is None:
        if embedder is None:
            manifest: Any = [
                {
                    "id": "lifelong-memory-pure-python",
                    "revision": "0.2-dev",
                    "runtime": "python-stdlib",
                    "note": "MemoryVault string/restore probes and process RSS",
                },
                {
                    "id": SMOL_MODEL_ID,
                    "revision": SMOL_REVISION,
                    "runtime": "pure-numpy-bf16-embedding-rows",
                    "note": "real pretrained token embedding table for embedding-index leak probe",
                },
            ]
        else:
            manifest = [{"id": "injected-embedder", "revision": "pilot"}]
    else:
        manifest = copy.deepcopy(model_manifest)
    if embedder is None:
        embedder = SmolTokenEmbedder()

    split = lm.generate_lifelong_split(
        seed=20261229, items_per_family=items_per_family
    )
    base = lm.evaluate_lifelong_split(
        split,
        seeds=seed_list,
        source_commit=source_commit,
        model_manifest=manifest,
    )
    adversarial_rows = adversarial_string_probes(split)
    entries, redacted = embedding_entries_for_split(split)
    embedding_probe = embedding_index_leak_probe(entries, redacted, embedder)
    rss_rows = [rss_scaling_row(n) for n in rss_list]
    accuracy_metrics = copy.deepcopy(base["metrics"])
    row_count = (
        len(accuracy_metrics.get("rows", []))
        + len(adversarial_rows)
        + len(rss_rows)
        + 2
    )
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "pilot_schema": PILOT_SCHEMA,
        "study_id": STUDY_ID,
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": copy.deepcopy(base["split"]),
        "model_manifest": copy.deepcopy(manifest),
        "seeds": seed_list,
        "metrics": {
            "row_count": row_count,
            "accuracy": accuracy_metrics,
            "adversarial": {
                "rows": adversarial_rows,
                "probe_definition": (
                    "serialized JSON exact-secret and SECRET- prefix presence, secret-key metadata "
                    "presence, and restore()+query() recovery on fresh vaults"
                ),
            },
            "embedding_leak": {
                **embedding_probe,
                "n_redacted_keys": len(redacted),
                "note": (
                    "toy nearest-neighbor candidate-bank probe over mean-pooled SmolLM2 token "
                    "embeddings; not a deployed vector store or full inversion attack"
                ),
            },
            "rss": {
                "scaling": rss_rows,
                "environment": environment_snapshot(),
                "energy_measured": False,
                "memory_metric": (
                    "process VmRSS/VmHWM from /proc/self/status; single-process in-place sweep, "
                    "Python allocator retention may keep RSS above live objects; no battery/energy "
                    "telemetry is available on this device"
                ),
            },
        },
        "uncertainties": {
            "method": (
                "Wilson 95% CI in accuracy rows; exact deterministic counts for adversarial probes; "
                "descriptive RSS values for a single in-place sweep without repeated trials"
            ),
            "note": (
                "adversarial string/restore probes and embedding-index recall are small deterministic "
                "checks; RSS is process-wide and not an energy measurement"
            ),
        },
        "deviations": [],
        "artifacts": [
            "bench/lifelong_memory_adversarial_pilot.py",
            "bench/results/wave5_u5_lifelong_adversarial_pilot_v2.json",
            "bench/LIFELONG_MEMORY_PILOT_V2.md",
        ],
        "limits": (
            "Development-only U5 follow-up: deterministic synthetic memory split, string/restore "
            "leak probes, toy nearest-neighbor retrieval over real SmolLM2-135M mean token "
            "embeddings (not a deployed vector store or inversion attack), process VmRSS/VmHWM "
            "only (no battery/energy telemetry), no cryptographic redaction, no hidden split, no "
            "security proof, no confirmatory claim, and no CLAIMS.md or Baseline 2026 change."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument(
        "--items-per-family", type=int, default=DEFAULT_ITEMS_PER_FAMILY
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS)
    )
    parser.add_argument(
        "--rss-events", type=int, nargs="+", default=list(DEFAULT_RSS_EVENTS)
    )
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        items_per_family=args.items_per_family,
        seeds=args.seeds,
        rss_events=args.rss_events,
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "adversarial": [
            {
                "mode": row["mode"],
                "exact_secret_leak_items": row["exact_secret_leak_items"],
                "secret_key_presence_items": row["secret_key_presence_items"],
                "restore_recovery_items": row["restore_recovery_items"],
            }
            for row in report["metrics"]["adversarial"]["rows"]
        ],
        "embedding_leak": report["metrics"]["embedding_leak"],
        "rss": [
            {
                "n_events": row["n_events"],
                "rss_delta_bytes": row["rss_delta_bytes"],
                "stored_bytes": row["stored_bytes"],
            }
            for row in report["metrics"]["rss"]["scaling"]
        ],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
