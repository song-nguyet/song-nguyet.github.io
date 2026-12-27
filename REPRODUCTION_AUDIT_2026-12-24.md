# C28, C34 and C15 Internal Reproduction Audit

**Date:** 2026-12-24
**Status:** author-run internal reruns; external independent reproductions remain 0.

> **Portability note (2026-12-25):** Commit `db35c7d` later replaced hardcoded local sibling-repo paths with `_sibling_repo()` env-var discovery in `bench/run_causal_relay05_l24_lowrank.py` and `bench/run_causal_relay11_blind_prefix.py` (no math, seed, or output changes). The script SHA-256 digests recorded below reflect the pre-`db35c7d` source files run on 2026-12-24.

This audit records isolated reruns of two existing claims. The reruns were executed on the same Android device and by the same author. They test computational repeatability, not independent reproduction.

## C28 - CAUSAL-RELAY-05

Command: `TMPDIR=<fresh-isolated-dir> python3 bench/run_causal_relay05_l24_lowrank.py`. The script was rerun from a project copy with a fresh checkpoint directory. Its code SHA-256 was `57f0bdadcf729241998a62a6eba67afd3235489e4641cb8626f23c8840412ac1`; the hub checkout was at `de98d7909ecda033518db3f553a74ac7ae9d2f61`. Run signature: `0fefe0794d4a1a05`.

| Quantity | Existing report | Isolated rerun |
|---|---:|---:|
| Runtime | 2,921.52 s | 2,233.54 s |
| H1 mean | +0.9267 nats | +0.9267 nats |
| H2 mean | +4.0921 nats | +4.0921 nats |
| H3 OOT mean | +0.8115 nats | +0.8115 nats |
| H4 mean | +3.5909 nats | +3.5909 nats |
| H1-H4 | all supported | all supported |
| Holm-adjusted p | 0.00019999 for each | 0.00019999 for each |

All seed means, confidence intervals, arm summaries, gradient checks, hypotheses and other report fields match; the isolated JSON is archived as [causal_relay_05_report_rerun_20261224.json](bench/causal_relay_05_report_rerun_20261224.json). The only JSON differences are `generated_at` and `runtime_seconds`. The figure is byte-identical (SHA-256 `a3b903ca8352774999e456a0c98dbbf007b4940e1cbf0733e263edc2d5a20d00`). The rerun report SHA-256 is `2fdb755e25fe997fede9561324692025b0ad81bf901fc5d6874f70bf8562ed4c`; the earlier report SHA-256 is `53f0f3f1cfecdc8715bded1e0946d28adb95a355b79a534bf98d31b43ce9e08b`.

The evidence remains limited to the C28 task split and model pair. This author-run rerun is not an external replication.

## C34 - CAUSAL-RELAY-11

Command: `TMPDIR=<fresh-isolated-dir> OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay11_blind_prefix.py --mode run`. The script SHA-256 was `b849a660280b0aa3b063166f53a25b076948f1e6760702dc4192c688fee4b919`; run signature matched the original `12531934424a91ff`.

| Quantity | Existing report | Isolated rerun |
|---|---:|---:|
| Runtime | 2,212.14 s | 3,181.39 s |
| H1 mean / status | −0.0244 nats / unsupported | −0.0244 nats / unsupported |
| H2 mean / status | +1.8197 nats / supported | +1.8197 nats / supported |
| H3 mean / status | +0.1413 nats / unsupported | +0.1413 nats / unsupported |
| H4 mean / status | +0.1289 nats / unsupported | +0.1289 nats / unsupported |

H3 and H4 remain below their preregistered +0.15-nat practical threshold despite adjusted p-values below 0.05; H1 and H2 statuses are unchanged. Every report field other than `generated_at` and `runtime_seconds` matches, including all 10 gradient checks, seed summaries, hypotheses, and exploratory arms. The figure is byte-identical (SHA-256 `7b7b15b9db5c9aa30f0aabe5d037131b966ac729289351b9c91513cdc0705e1e`). The rerun report SHA-256 is `b162be02bd3e0a0bb1614bce142c89c6c00352ab606e727f9894f2cdb8d96ecc`; the original report SHA-256 is `336ea06c534fd47a73f1fba22654cb0dae6e507e302db783ef1f752b819598d6`. The isolated report is archived as [causal_relay_11_report_rerun_20261224.json](bench/causal_relay_11_report_rerun_20261224.json).

The run used the same task/model setup and a fresh checkpoint directory on the same Android device by the same author. Runtime is not a controlled performance comparison because CPU load differed. This rerun is not an external replication.

## C15 - Universal Cognitive Bus

The original C15 script was run twice from separate clean project copies with separate output directories. Command for both runs: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 python/run_neuralesebench_v2_and_split_privacy.py`, with a distinct fresh `TMPDIR` for each. Both runs used commit `a37f09bf4a2732fb505ed9de3f1d4fe9b8e794c4`, script SHA-256 `fc5d1f0ea60794fbefccf573f8eae84b9a18b93d68d79641adac6d0eed700d85`, and fixed training seeds `2026, 2027, 108`. The saved checkpoint SHA-256 in the original repo and both reruns is exactly `62ea68cb29e5dd6cf741aed491872f26ba867eac69c859207208773c9ba50818`.

| Evaluation | Original report | Rerun A | Rerun B |
|---|---:|---:|---:|
| Blind Top-1 / Top-5 | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% |
| Unit-Procrustes Top-1 / Top-5 | 0.00% / 6.25% | 0.00% / 6.25% | 0.00% / 6.25% |
| Trained bus Top-1 / Top-5 | 31.25% / 68.75% | 31.25% / 68.75% | 31.25% / 68.75% |
| Text oracle Top-1 / Top-5 | 68.75% / 87.50% | 68.75% / 87.50% | 68.75% / 87.50% |
| Raw direct-slot inversion | 100.00% | 81.25% | 81.25% |
| After prefix redaction: direct-slot inversion | 0.00% | 0.00% | 0.00% |
| Raw to redacted receiver Top-1 | 68.75% to 68.75% | 68.75% to 68.75% | 68.75% to 68.75% |
| Raw to redacted receiver Top-5 | 87.50% to 81.25% | 87.50% to 81.25% | 87.50% to 81.25% |

The full task rows, training curves and checkpoint metadata match across the original report and both reruns. The only changed result field is the raw inversion rate; runtime also differs. Rerun A took 235.37 s and its report SHA-256 is `e42da78e9e1e69c84ae41f4c47f0eb33ab619a39f26d3a98fa17add5ebdae958`. Rerun B took 293.57 s and its report SHA-256 is `631dfe108c1be57e52b8c2df15b613a791069427e1675aac88af7abddabd6dd9`. Their generated figures are byte-identical (SHA-256 `c7152c0126ff57b36fd4f98934310764e574cc79e87e12f5b2d3c5b7268a84a1`); the two reports are [rerun A](https://github.com/song-nguyet/universal-cognitive-bus/blob/main/artifacts/neuralesebench_v2_telemetry_rerun_20261224_a.json) and [rerun B](https://github.com/song-nguyet/universal-cognitive-bus/blob/main/artifacts/neuralesebench_v2_telemetry_rerun_20261224_b.json), with the [rerun figure](https://github.com/song-nguyet/universal-cognitive-bus/blob/main/assets/ucb_neuralesebench_v2_telemetry_rerun_20261224.png). The original report SHA-256 is `8ca8349a75bc134841957658d53ab9b29ae0d1653dc84072d4c7f95ff8cf3ba4`.

Both reruns therefore reproduce the utility result and the 0% direct-slot result after redaction, but do not reproduce the original 100% raw-inversion baseline. The cause is unresolved: the original report did not record hashes for its model and embedding inputs. Current input hashes are recorded below. The report values should not be silently merged; retain the original report and both rerun reports as separate evidence.

**Measurement-validity note (2026-12-26):** the scrubbed branch sets `h_scrub[:subj_pos + 1] = 0.0` and then checks `h_scrub[subj_pos]` itself against the dictionary. The observed 0% is structurally implied by directly zeroing the exact vector used by this probe; it is not an independent test of leakage from the surviving cloud state. Retain the raw 100.00%/81.25% values as an unresolved provenance discrepancy. Treat scrubbed 0% as a direct-erasure sanity check only. The Top-1/Top-5 continuation metrics remain separate and report 68.75% → 68.75% Top-1 and 87.50% → 81.25% Top-5. To measure residual leakage, train or evaluate an attacker on the surviving `h_cloud_scr`/post-redaction state and held-out subjects, with dictionary, training split, normalization, and baselines frozen in advance.

**Current-cache diagnostic (2026-12-26):** two raw-only offline recomputations of the Part B block, documented in [the diagnostic artifact](docs/company/c15_raw_inversion_diagnostic_2026-12-26.json) and provenance reconciliation, both produce 13/16 (81.25%), exactly matching both reruns. The misses are task indices 8, 10, and 12; one hit has only a 0.006668 gold-versus-runner-up margin. This narrows the reproducible current-cache result and exposes score sensitivity, but does not explain the historical 16/16: the original input hashes and per-task scores were not archived. The archived diagnostic records one pass on Android 13 / Python 3.14.10 / NumPy 2.5.5 / OpenBLAS 0.3.34 with thread variables unset. A second raw-only pass with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` is documented in the provenance reconciliation; per-task outputs were identical (maximum score delta 0.0). This is a narrow two-setting author-run check, not a broad platform/version sensitivity study or an independent reproduction. The diagnostic artifact contains hashes for the current inputs and code.

### Current C15 input manifest

These are the cache files used by both 2026-12-24 reruns; the original report has no corresponding manifest.

| Input | Bytes | SHA-256 |
|---|---:|---|
| SmolLM2 tokenizer | 2,104,556 | `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` |
| SmolLM2 model weights | 269,060,552 | `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` |
| Matched word table | 123,596 | `824974ca5e243d4b2b0ffb08387058ed82ff814dd0ec7ec3bc310933aaf72e15` |
| Qwen embedding matrix | 58,720,384 | `c780077856e31aed151fb13c633ec0da2a419a8430059282bdeb6c639c88affc` |
| GPT-2 embedding matrix | 50,331,776 | `3bf32b185f5c80fb17db36e3f59b5e99cd595dd9c0a1265033f1af5410843df0` |
| SmolLM2 embedding matrix | 37,748,864 | `4796f4c879058fdba093452d6914cb12a1f5e5cb40c1b5d473fd6c708033611f` |

## Reproduction status

C28 and C34 are computationally repeatable under the same author/device setup. C15 utility is repeatable under the current cache; its raw direct-slot inversion baseline differs from the historical report. No external group has independently reproduced any of these results. No code test suite was run; this audit compares the requested research-run outputs and their artifacts.
