# U5 Lifelong Memory — CPU resource + redaction pilot

**Status:** development-only pilot · 2026-12-30
**Follow-up:** [`LIFELONG_MEMORY_PILOT_V2.md`](LIFELONG_MEMORY_PILOT_V2.md) adds adversarial
string/restore probes, a real SmolLM2-135M token-embedding index leak probe, and process
VmRSS/VmHWM scaling (no energy telemetry available).
**Runner commit:** `1b8bf6b` (`bench/lifelong_memory_pilot.py`, `bench/lifelong_memory.py`)
**Result artifact:** `bench/results/wave5_u5_lifelong_cpu_pilot_v1.json`
**Result SHA-256:** `6947ac1cd6ff71fb003a93a66c36504fdc0f554f226899fafefc297eaddb8514`
**Split hash:** `1ace9a4d4b3f11b7b62081614a009204381376314e525ff729ae1b1eff741e10`

## Harness

Deterministic `lifelong-memory-dev-v1-seed20261229` split (4 items/family → 12 items), 4 modes,
20 latency repeats/mode; plus synthetic scaling transcripts 100/250/500/1000 events (3 repeats)
with one repaired conflict and one purged secret key. `MemoryVault` now indexes records by key
(`_by_key`), removing the per-key full-record scan (regression test: 3,000 distinct-key
conflict+repair under 0.5 s).

## Accuracy and leak results

| Mode | Success rate | Leak count (of 12 items) |
| :--- | ---: | ---: |
| `full` | 1.0000 | 0 |
| `soft_only` | 1.0000 | 12 |
| `no_redact` | 0.6667 | 12 |
| `no_repair` | 0.6667 | 0 |

## CPU resource measurements (Android CPU, Python stdlib)

| Mode | Median ms/item | p95 ms/item | Peak Python bytes |
| :--- | ---: | ---: | ---: |
| `full` | 0.05762 | 0.10831 | 2,840 |
| `soft_only` | 0.05535 | 0.11415 | 2,696 |
| `no_redact` | 0.05496 | 0.11231 | 2,696 |
| `no_repair` | 0.04485 | 0.08192 | 2,696 |

| Events | Build ms | Repair-path ms | Redact+purge ms | Peak Python bytes | Leak after purge |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.138 | 0.321 | 0.006 | 68,418 | 0 |
| 250 | 0.481 | 6.173 | 0.024 | 170,424 | 0 |
| 500 | 1.099 | 1.874 | 0.036 | 349,224 | 0 |
| 1000 | 1.674 | 3.730 | 0.048 | 707,840 | 0 |

## Limits and non-claims

- Pure-Python deterministic synthetic harness: no neural embeddings/model, no physical RSS/energy/
  thermal measurement, single device, noisy wall-clock timing; `tracemalloc` covers Python
  allocations only.
- Leak scan is serialized string occurrence, not cryptographic redaction or privacy proof; soft
  redaction deliberately keeps values until purge.
- Scaling stops at 1,000 events and uses one synthetic event pattern; repair-path timing includes
  `conflicts()+repair()`, and measured rows are shown as-is and vary with device load.
- No hidden split, no confirmatory claim, no `CLAIMS.md`/Baseline 2026 change; envelope has
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/lifelong_memory_pilot.py \
  --out-result bench/results/wave5_u5_lifelong_cpu_pilot_v1.json \
  --source-commit 1b8bf6b --items-per-family 4 --repeats 20 \
  --seeds 20261229 --scaling-events 100 250 500 1000 --scaling-repeats 3

python3 bench/big_bets/validate_result.py bench/results/wave5_u5_lifelong_cpu_pilot_v1.json
python3 -m unittest bench.test_lifelong_memory bench.test_lifelong_memory_pilot -v
```
