# Memory OS development scaffold (`DRAFT-MEMORY-OS`)

`bench/memory_os.py` implements the Wave-3 development generator, unified memory API, baseline
ablations, and Big-Bet result envelope for `bench/prereg/DRAFT-MEMORY-OS.md`. Development-only:
no model embeddings, no device latency/RAM/energy measurement, no hidden split, and no claim.

## Four deterministic families

1. `multi_session_fact` — entity facts across sessions with distractors, stale versions, and aliases.
2. `temporal_update` — out-of-order facts where latest timestamp wins.
3. `contradiction_repair` — equal-timestamp conflicting reports requiring source-priority repair.
4. `compositional_multihop` — resolve one key, then use its value with a suffix to resolve a second key.

`generate_memory_split(seed, items_per_family)` emits `neuralese.memory-os.split.v1` with canonical
`split_hash`. Every item has a deterministic prompt and `spec` (`events` + `query`); oracle/verifier
functions check exact `{"value": ...}` answers.

## Unified API and modes

`MemoryOS` provides:

- `add(key, value, timestamp=..., session=..., source=...)`
- `update(key, value, ...)` (delegates to `add`)
- `query(key)` — latest timestamp value; returns `None` if an unresolved top-timestamp conflict exists
- `conflicts()` — sorted keys with unresolved top-timestamp conflicts
- `repair()` — deterministically excises losing conflict records by source priority
- `stored_bytes()` / `records()` for resource diagnostics

Modes evaluated by `evaluate_memory_split`:

| Mode | Behavior |
| :--- | :--- |
| `unified_repair` | `MemoryOS` + `repair()` |
| `unified_no_repair` | `MemoryOS` without repair (contradiction ablation) |
| `cosine_rag` | lexical-token cosine retrieval over event keys, earlier-timestamp tie break |
| `text_memory` | naive exact-key transcript scan |
| `shuffled_order` | reversed temporal metadata/order control |

`evaluate_memory_split(...)` emits a `neuralese-big-bet-result-v1` envelope with
`study_id="DRAFT-MEMORY-OS"`, per-family/mode/seed success rows + Wilson CI, mean stored bytes,
mode aggregate, `development_only=true`, and `confirmatory_claim=false`.

## Tests

```bash
python3 -m unittest bench.test_memory_os -v
```

Four synthetic tests cover the add/update/query/repair API, deterministic four-family split,
oracle/verifier correctness, ablation behavior, and validator-clean envelope output.

A subsequent real-device pure-Python CPU resource + accuracy pilot is documented in
[`MEMORY_OS_PILOT.md`](MEMORY_OS_PILOT.md) with result artifact
`bench/results/memory_os_cpu_pilot_v1.json` (still no neural model or confirmatory claim).
The indexed-repair follow-up (`_by_key`) is documented in
[`MEMORY_OS_PILOT_V2.md`](MEMORY_OS_PILOT_V2.md) with result
`bench/results/memory_os_cpu_pilot_v2.json`.
