# Memory OS CPU resource pilot v2 — indexed repair follow-up

**Status:** development-only pilot · 2026-12-29
**Runner commit:** `82d3456` (`bench/memory_os.py`, `bench/memory_os_pilot.py`)
**Result artifact:** `bench/results/memory_os_cpu_pilot_v2.json`
**Result SHA-256:** `58fa5697db7d1d1c6bcf1f61a52cc5c8bcfd2dfb825527337c20c4b3e69026d9`
**Split hash:** `db1d2ab7006c447bd9f3b284f236eb4222ef2d5b468b08e2257386c0d14cff9d`

Follow-up to `bench/MEMORY_OS_PILOT.md`: `MemoryOS` now indexes records by key (`_by_key`)
so `conflicts()/repair()/query()` do not rescan all records for every key. Accuracy is unchanged;
the scaling repair path becomes near-linear.

## Scaling comparison (median ms, same 64-item split and 100/250/500/1000-event fixtures)

| Events | v1 repair path ms | v2 repair path ms | v2 build ms | v2 query ms | v2 stored bytes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 4.531 | 0.302 | 0.143 | 0.0032 | 11,652 |
| 250 | 35.126 | 0.750 | 0.371 | 0.0033 | 29,799 |
| 500 | 164.296 | 1.505 | 0.819 | 0.0036 | 60,049 |
| 1000 | 412.408 | 3.090 | 1.638 | 0.0052 | 120,549 |

At 1,000 events, repair drops from ~412 ms to ~3.1 ms (~133× faster in this run), and remains
roughly linear in event count. Accuracy aggregate matches v1 exactly: `unified_repair` 1.0,
`unified_no_repair` 0.7656, `text_memory` 0.2188, `cosine_rag`/`shuffled_order` 0.0.

## Limits and non-claims

- Same development-only synthetic split and Android CPU environment as v1; single device,
  noisy wall-clock timing, `tracemalloc` Python allocations only (not RSS/energy/thermal).
- No neural embeddings/model run; no hidden split or confirmatory claim; no `CLAIMS.md`/Baseline 2026.
- Adds a regression test requiring 3,000 distinct-key conflict+repair to complete under 0.5 s
  (fails on the previous O(N²) scan, passes with indexed lookup).

## Reproduce

```bash
python3 bench/memory_os_pilot.py \
  --out-result bench/results/memory_os_cpu_pilot_v2.json \
  --source-commit 82d3456 \
  --items-per-family 16 --repeats 20 --seeds 20261226 \
  --scaling-events 100 250 500 1000 --scaling-repeats 3

python3 bench/big_bets/validate_result.py bench/results/memory_os_cpu_pilot_v2.json
python3 -m unittest bench.test_memory_os bench.test_memory_os_pilot -v
```
