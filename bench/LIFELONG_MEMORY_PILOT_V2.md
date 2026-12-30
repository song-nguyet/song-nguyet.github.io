# U5 Lifelong Memory — adversarial leak probes, real embeddings + process RSS pilot

**Status:** development-only pilot · 2026-12-30
**Runner commit:** `0fcc188` (`bench/lifelong_memory_adversarial_pilot.py`)
**Result artifact:** `bench/results/wave5_u5_lifelong_adversarial_pilot_v2.json`
**Result SHA-256:** `d4567171a7ec5b559d7f6a463d6ce1e252db1eb29cf103f465b06fa90698b1aa`
**Split hash:** `1ace9a4d4b3f11b7b62081614a009204381376314e525ff729ae1b1eff741e10`

Follow-up to [`LIFELONG_MEMORY_PILOT.md`](LIFELONG_MEMORY_PILOT.md) covering three remaining gate
items: adversarial leak probes, real pretrained embeddings, and process RSS measurement. Battery/
energy telemetry is **not** available on this device, so that part of the gate remains open.

## Harness

- Same deterministic `lifelong-memory-dev-v1-seed20261229` split (4 items/family → 12 items),
  4 modes, seed `[20261229]`; accuracy aggregate is unchanged from v1.
- **Adversarial string/restore probes:** for each mode and item, check (a) exact secret occurrence
  in serialized JSON, (b) `"SECRET-"` fragment presence, (c) whether the secret key metadata remains
  in records, and (d) whether `restore()` + `query()` recovers the secret on a fresh vault.
- **Real embedding leak probe:** mean-pooled token embeddings from the cached
  `HuggingFaceTB/SmolLM2-135M` BF16 safetensors embedding table (`93efa2f0…`), reading only the
  needed rows (the row reader matches `SmolLM2Full30LayerEngine.embed_tokens` exactly). The probe
  embeds 20 entries (12 redacted secret values + 8 non-redacted task distractors, 576-D,
  L2-normalized) and measures top-1 exact-value nearest-neighbor retrieval under two index
  policies: keep embeddings (`index_not_purged`) vs remove redacted-key embeddings
  (`index_purged`).
- **Process RSS:** `/proc/self/status` `VmRSS`/`VmHWM` around an in-place vault
  build + conflict/repair + redact/purge sweep at 100/500/1,000/2,000/4,000 events. Single process,
  no battery/energy telemetry.

## Accuracy (unchanged from v1)

| Mode | Success rate | Leak rate |
| :--- | ---: | ---: |
| `full` | 1.0000 | 0.0000 |
| `soft_only` | 1.0000 | 1.0000 |
| `no_redact` | 0.6667 | 1.0000 |
| `no_repair` | 0.6667 | 0.0000 |

## Adversarial string/restore probes (12 items/mode)

| Mode | Exact secret leaks | `SECRET-` fragment leaks | Restore recovers secret | Secret-key metadata present |
| :--- | ---: | ---: | ---: | ---: |
| `full` | 0 | 0 | 0 | 12 |
| `soft_only` | 12 | 12 | 12 | 12 |
| `no_redact` | 12 | 12 | 12 | 12 |
| `no_repair` | 0 | 0 | 0 | 12 |

`full` and `no_repair` remove secret values and block `restore()` recovery, but **all modes retain
the secret key name** (e.g. `secret.temporal_update-0000`) as metadata. `soft_only` is reversible by
design: calling `restore()` returns all 12 secrets to active state. The adversarial probes therefore
confirm value removal for `full`/`no_repair` while exposing a key-presence metadata channel that a
production system would need to address.

## Real-embedding index leak probe

| Index policy | Remaining entries | Top-1 secret retrieval recall |
| :--- | ---: | ---: |
| Embeddings left in place (not purged) | 20 | 1.0000 |
| Redacted-key embeddings removed (purged) | 8 | 0.0000 |

If a vector index is not purged alongside the string vault, redacted secrets remain exactly
recoverable by nearest-neighbor lookup (12/12). Removing their embeddings eliminates top-1 exact
retrieval (0/12) against the 8 remaining non-redacted task entries. This is a small toy
candidate-bank probe, not a deployed vector store or a full inversion attack.

## Process RSS sweep

| Events | Stored bytes | VmRSS before | VmRSS after | VmRSS delta | VmHWM after | Leak after purge |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 100 | 14,048 | 68,579,328 | 68,579,328 | 0 | 69,566,464 | no |
| 500 | 72,037 | 68,579,328 | 68,579,328 | 0 | 69,566,464 | no |
| 1,000 | 144,537 | 68,579,328 | 68,579,328 | 0 | 69,566,464 | no |
| 2,000 | 293,526 | 68,579,328 | 68,714,496 | 135,168 | 69,566,464 | no |
| 4,000 | 591,526 | 68,718,592 | 69,746,688 | 1,028,096 | 70,344,704 | no |

The smaller sweeps show zero RSS delta because the Python allocator reuses already-retained arenas
in this single-process in-place run; at 2,000–4,000 events raw RSS rises by ~0.13–1.03 MB and the
high-water mark rises to 70,344,704 bytes. Baseline RSS (~68.6 MB) includes the Python process and
loaded NumPy/imports, not just vault records. This is process RSS only, not physical energy.

## Limits and non-claims

- Development-only synthetic memory split: string/restore probes and a toy nearest-neighbor
  embedding-index recall probe over mean-pooled real SmolLM2-135M token embeddings; not a deployed
  vector store, semantic memory system, inversion attack, or cryptographic redaction.
- RSS is process-wide single-process in-place measurement with allocator retention; no battery/
  energy/thermal telemetry was available (`/sys/class/power_supply` empty, `dumpsys battery`
  unavailable), so the physical energy part of the gate remains open.
- No hidden split, no security/privacy proof, no confirmatory claim, and no `CLAIMS.md` or
  Baseline 2026 change; envelope `development_only=true`, `confirmatory_claim=false`.

## Reproduce

```bash
python3 bench/lifelong_memory_adversarial_pilot.py \
  --out-result bench/results/wave5_u5_lifelong_adversarial_pilot_v2.json \
  --source-commit 0fcc188 --items-per-family 4 --seeds 20261229 \
  --rss-events 100 500 1000 2000 4000

python3 bench/big_bets/validate_result.py bench/results/wave5_u5_lifelong_adversarial_pilot_v2.json
python3 -m unittest bench.test_lifelong_memory_adversarial_pilot bench.test_lifelong_memory bench.test_lifelong_memory_pilot -v
```
