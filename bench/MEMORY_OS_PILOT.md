# Memory OS CPU/phone resource pilot (`DRAFT-MEMORY-OS`)

**Status:** development-only pilot · 2026-12-29
**Runner commit:** `eff1073` (`bench/memory_os_pilot.py`)
**Result artifact:** `bench/results/memory_os_cpu_pilot_v1.json`
**Result SHA-256:** `c860159d41400efeff40bb27a4c344fcf33efbb4ebcee36325e539597d58a9f8`
**Split hash:** `db1d2ab7006c447bd9f3b284f236eb4222ef2d5b468b08e2257386c0d14cff9d`

This pilot measures the pure-Python `MemoryOS` development scaffold on the current Android CPU
environment: accuracy across the five modes plus wall-clock latency and Python-allocation peak memory.
It does **not** run any neural embedding or pretrained model, and it makes no phone-field,
RSS/energy/thermal, hidden-split, or confirmatory claim.

## Environment and design

- Device snapshot: `Android-13-aarch64-64bit-ELF`, Python `3.14.10`, 8 logical CPUs,
  `/proc/meminfo` `MemTotal` 7,801,024,512 bytes, process `VmRSS` 33,320,960 bytes at snapshot.
- Split: `generate_memory_split(seed=20261226, items_per_family=16)` — 64 items across the four
  deterministic families; seeds `[20261226]`; 5 modes; 20 latency repeats per mode.
- Resource modes time only the answer generation call (`_answer_mode`) per item; correctness is
  verified separately in the same loop. Peak memory is `tracemalloc` peak Python allocation for one
  full pass over the 64 items (not process RSS).
- Scaling sweep: synthetic event transcripts with 100/250/500/1000 events (N-2 distractors plus one
  equal-timestamp conflict on `target.key` resolved by source priority), 3 repeats each, measuring
  `MemoryOS.add` build, `conflicts()+repair()` path, `query`, `stored_bytes`, and tracemalloc peak.

## Accuracy (development split)

| Mode | Success | Wilson 95% CI | Mean stored bytes |
| :--- | ---: | :--- | ---: |
| `unified_repair` | **1.0000** | [0.9434, 1.0000] | 492.9 |
| `unified_no_repair` | 0.7656 | [0.6487, 0.8525] | 492.7 |
| `cosine_rag` | 0.0000 | [0.0000, 0.0566] | 384.7 |
| `text_memory` | 0.2188 | [0.1350, 0.3343] | 120.7 |
| `shuffled_order` | 0.0000 | [0.0000, 0.0566] | 492.7 |

## Per-mode resource measurements

| Mode | Median ms/item | p95 ms/item | Peak Python bytes |
| :--- | ---: | ---: | ---: |
| `unified_repair` | 0.16446 | 0.67138 | 2,402 |
| `unified_no_repair` | 0.07446 | 0.47069 | 2,402 |
| `cosine_rag` | 0.07938 | 0.12592 | 2,267 |
| `text_memory` | 0.05569 | 0.22123 | 846 |
| `shuffled_order` | 0.16808 | 0.73662 | 4,027 |

`unified_repair` and `shuffled_order` pay the extra repair/path cost; all modes are fast on this
64-item synthetic split (sub-millisecond median per item), but single-device wall-clock timings are
noisy and not a confidence interval.

## MemoryOS scaling sweep

| Events | Build median ms | Repair-path median ms | Query median ms | Stored bytes | Peak Python bytes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 2.045 | 4.531 | 0.0283 | 11,652 | 51,682 |
| 250 | 0.965 | 35.126 | 0.0514 | 29,799 | 129,944 |
| 500 | 2.928 | 164.296 | 0.0924 | 60,049 | 268,300 |
| 1000 | 3.609 | 412.408 | 0.1520 | 120,549 | 545,940 |

Build and query are roughly linear over this range, while the `conflicts()+repair()` path grows
superlinearly (~4.5 ms at 100 events to ~412 ms at 1,000 events). The current scaffold scans active
records per key inside `conflicts()`, so this is an implementation limitation to address before any
long-horizon or phone-latency claim; no optimization is claimed in this pilot.

## Limits and non-claims

- Pure-Python deterministic synthetic memory harness: no pretrained embeddings, semantic memory
  model, or neural memory experiment; the 0-good-baseline rows (`cosine_rag`, `shuffled_order`) reflect
  this token-level generator, not a general RAG claim.
- Latency is wall-clock on one Android device without thermal/power control; `tracemalloc` measures
  Python allocations only, not full RSS, GPU, battery, or energy.
- Scaling stops at 1,000 events and uses one synthetic conflict pattern; the superlinear repair
  observation is a development finding, not a phone/real-workload scaling claim.
- Single split seed, no hidden/confirmatory split, no independent reproduction, no `CLAIMS.md` or
  Baseline 2026 change. Envelope is `development_only=true`, `confirmatory_claim=false`.

## Reproduce

```bash
python3 bench/memory_os_pilot.py \
  --out-result bench/results/memory_os_cpu_pilot_v1.json \
  --source-commit eff1073 \
  --items-per-family 16 --repeats 20 --seeds 20261226 \
  --scaling-events 100 250 500 1000 --scaling-repeats 3

python3 bench/big_bets/validate_result.py bench/results/memory_os_cpu_pilot_v1.json
python3 -m unittest bench.test_memory_os_pilot -v
```
