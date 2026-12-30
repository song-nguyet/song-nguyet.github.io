# Lifelong Memory + Reversible Redaction — U5 development scaffold

`bench/lifelong_memory.py` extends the memory-vault idea with source-priority repair, soft
redaction/restore, irreversible purge, serialized leak scanning, and a development-only split with
full/soft-only/no-redaction/no-repair ablations.

Development-only: string-presence leak scan, no model embeddings, no cryptographic redaction, no
hidden split, and no confirmatory claim.

## `MemoryVault`

- `add(key, value, timestamp=..., session=..., source=...)` / `update(...)`
- `query(key)` — latest active value; `None` on unresolved equal-timestamp conflict or redacted key
- `conflicts()` / `repair()` — source-priority resolution (default `auditor > archivist > courier > navigator`)
- `redact(key, reason=...)` — marks active records `redacted` so queries hide them, while values
  remain in the vault (soft redaction)
- `restore(key)` — returns soft-redacted records to active (only before purge)
- `purge_redacted()` — irreversibly clears values of redacted records
- `to_json()` / `leak_scan(secret)` — serialized string occurrence check

## Split and modes

`generate_lifelong_split(seed, items_per_family)` emits `neuralese.lifelong-memory.split.v1` with
`temporal_update`, `poison_conflict`, and `redact_query` items, each carrying a secret key to redact.

`evaluate_lifelong_split(...)` compares:
- `full`: repair + redact + purge (expected success 1.0, zero leaks);
- `soft_only`: repair + redact without purge (success but leak count > 0);
- `no_redact`: repair with no redaction (leaks = number of redaction items);
- `no_repair`: redaction/purge without repair (conflict resolution fails).

Envelope has `study_id = "U5-LIFELONG-MEMORY"` and is `development_only = true`,
`confirmatory_claim = false`.

## Tests

```bash
python3 -m unittest bench.test_lifelong_memory -v
```

Two tests cover add/update/repair/redact/restore/purge/leak-scan behavior and validator-clean
envelope output with redaction/leak contrasts. A CPU resource + redaction development pilot is
documented in [`LIFELONG_MEMORY_PILOT.md`](LIFELONG_MEMORY_PILOT.md). A follow-up covering
adversarial string/restore probes, a real SmolLM2-135M token-embedding index leak probe, and
process VmRSS/VmHWM scaling is documented in
[`LIFELONG_MEMORY_PILOT_V2.md`](LIFELONG_MEMORY_PILOT_V2.md): full/ no-repair remove secret values
and block restore, but all modes retain secret-key metadata; leaving embeddings unpurged gives
12/12 top-1 secret retrieval vs 0/12 after purging; no battery/energy telemetry is available.
Both remain development-only with no security proof or confirmatory claim.
