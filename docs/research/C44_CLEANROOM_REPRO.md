# C44 clean-room reproduction (`CAUSAL-RELAY-21`)

> **Evidence banner:** C44 evidence is **`internal_self_reported`**. **External independent reproductions: 0** (as of 2026-12-31). A maintainer/author rerun — including the isolated clean-room run recorded below — is still internal evidence and **does not count as external**.
>
> **External call (posted 2026-12-31):** [issue #51 comment](https://github.com/song-nguyet/song-nguyet.github.io/issues/51#issuecomment-8250500553) — seeking an outside runner; external count remains 0.

## Claim summary

- **Claim:** C44 (`CAUSAL-RELAY-21`) — cross-family depth restoration (`S18/Q12` sender-depth restoration in the Qwen2.5-0.5B → SmolLM2-135M pair).
- **Study ID:** `CAUSAL-RELAY-21`.
- **Run signature:** `d2004253ad8908f2`.
- **Pinned hub ref:** `264ff2687af201e1c0bdfa948c2afc1d4cf77168`.
- **Pinned sibling:** `jko-neuralese` @ `83b9416650e1b02816496b8c913aa9ac88a91d00`; bridge bootstrap also needs `neuralese-stego-sspj` @ `1d4a3fcce032af228286a143d8b71250c9c814fa`.
- **Seeds (5):** `24101`, `24102`, `24103`, `24104`, `24105`.
- **Hypotheses and thresholds:** H1 ≥ `1.0`, H2 ≥ `0.3`, H3 ≥ `0.5`, H4 ≥ `1.0` (all four supported on 5/5 positive seeds in the frozen reference).

## Prerequisites

- **Python 3.12+** with pinned CPU dependencies from [`repro/requirements.txt`](../../repro/requirements.txt): **NumPy 2.5.5** and **Pillow 13.0.0** (`pip install -r repro/requirements.txt`).
- **Git** and a POSIX shell (the runner uses `git archive` and pinned clones; no GPU, Docker, or cloud account is required).
- **Sibling `jko-neuralese`** @ `83b9416650e1b02816496b8c913aa9ac88a91d00` (the runner clones/checks out the pinned ref itself if `--jko-dir` is empty). `repro/bootstrap_cache.py` also imports the **`neuralese-stego-sspj`** sibling @ `1d4a3fcce032af228286a143d8b71250c9c814fa` (cloned/checked out automatically by the runner when `--stego-dir` is omitted).
- **Network on the first run:** ~**2 GB** of pinned Hugging Face downloads: `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987` (`model.safetensors` 988,097,824 B, `tokenizer.json` 7,031,645 B, `config.json` 681 B) and `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (`model.safetensors` 269,060,552 B, `tokenizer.json` 2,104,556 B), plus the GPT-2 embedding rows fetched by `repro/bootstrap_cache.py`. After caching, the producers and runner are offline-safe.
- **Disk:** ~**2 GB** temp-dir budget (model caches, bridge files, the transient `qwen_emb_f32.bin` at 544,538,624 B, and `.npz` caches), plus the pinned git checkouts.
- **CPU time:** ~**60–90 min** end-to-end on CPU (the frozen runner reference alone is `2577.05` s).

## One-command run

From the hub checkout (the runner itself materializes a clean temp checkout of the pinned hub ref and isolated `TMPDIR`; it executes every manifest producer in order and never writes to the live tree):

```bash
python3 repro/run_c44_cleanroom.py \
  --manifest repro/c44/manifest.json \
  --work-root "$TMPDIR/c44clean/work" \
  --tmp-root "$TMPDIR/c44clean/tmp" \
  --jko-dir "$TMPDIR/c44clean/jko-neuralese" \
  --json-out "$TMPDIR/c44clean/result.json"
```

- `--stego-dir` defaults to `<work-root parent>/neuralese-stego-sspj` (the pinned stego sibling is cloned there if absent); pass `--stego-dir` explicitly to place it elsewhere.
- `--hub-root` defaults to the manifest's hub checkout (`manifest.json` parents[2]).
- `--dry-run` prints the ordered producer commands and executes nothing; `--keep` retains `work_root` and permits reuse of a non-empty work root (by default the fresh temp checkout/report is removed after the result JSON is written).
- **Exit codes:** `0` = `confirmed`, `1` = `partial` or `did_not_reproduce`, `2` = `blocked` (refusal, pre-stage/pack/producer failure).
- Validate the frozen manifest and any fresh report:

```bash
python3 bench/verify_c44_pack.py \
  --manifest repro/c44/manifest.json \
  --report bench/causal_relay_21_report.json
```

## Expected results

Values below are copied from [`repro/c44/manifest.json`](../../repro/c44/manifest.json) (`expected.hypotheses`, `expected.thresholds`, `tolerances.abs_mean_tol`).

| Hypothesis | Aggregate key | Expected mean | 95% CI | Positive seeds | Threshold | Abs mean tolerance | Supported |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :---: |
| H1 | `H1_ctx_anc_S18_Q12_minus_Q20_dsym` | `2.684169` | `[2.537794, 2.830544]` | 5/5 | ≥ `1.0` | `0.3` | yes |
| H2 | `H2_neg_pol_S18_Q12_minus_Q20_dsym` | `0.344603` | `[0.177162, 0.512044]` | 5/5 | ≥ `0.3` | `0.2` | yes |
| H3 | `H3_v2_S12_orth_Q12_dsym` | `1.464513` | `[1.248774, 1.680251]` | 5/5 | ≥ `0.5` | `0.3` | yes |
| H4 | `H4_v2_S18_Q12_minus_nosnd_logp` | `6.868652` | `[6.561944, 7.175360]` | 5/5 | ≥ `1.0` | `0.4` | yes |

- **Run signature:** `d2004253ad8908f2`.
- **Reference report:** `bench/causal_relay_21_report.json`, SHA-256 `090c7d942cde61318cea90b07056208067d7c42983ba19904f527a3b792cd483` (40,456 B); reference figure `assets/causal_relay_21_sq_depth_restoration.png`, SHA-256 `3495b7c33bd55c4a20fa7d22bb6532eacae59b963544e37adc75454cdc76548b` (115,168 B). These reference pins are for comparison only and are not gated by `verify_pack`.

## Internal clean-room run (record)

The following record is from an **internal rerun only** (`internal_self_reported`, author device). It is **not external** evidence and does not change the external count (0).

> Internal clean-room run (2026-12-29, author device, isolated temp checkout + temp TMPDIR): the full C44 chain was executed from pinned inputs by repro/run_c44_cleanroom.py (pre-fix code fe25664 for the run; report validated PASS by post-fix bench/verify_c44_pack.py). Fresh report in the isolated workdir matched the manifest: run_signature d2004253ad8908f2, H1-H4 all supported (5/5 positive seeds), H1 +2.684169 [2.537794, 2.830544], H2 +0.344603 [0.177162, 0.512044], H3 +1.464513 [1.248774, 1.680251], H4 +6.868652 [6.561944, 7.175360]; generated figure sha256 3495b7c33bd55c4a20fa7d22bb6532eacae59b963544e37adc75454cdc76548b (exact manifest match); runtime_seconds 2577.05. The detached runner process was interrupted after completion before writing its result JSON (no --keep), so raw result JSON/logs from this run are absent; the isolated report was validated directly and is NOT committed (temp workspace). C44 evidence remains internal_self_reported; external reproductions = 0.

## Known limits

- **Single model pair:** C44 covers only the cross-family Qwen2.5-0.5B → SmolLM2-135M pair; it does not establish generalization to other model families or scales.
- **Small item sets:** evaluation uses **64 v2** (`relay_contextual_audit_v2.json`) and **24 OOT** (`relay_oot_paraphrase_v1.json`) items (plus the neutral alignment split `relay_neutral_align_v1.json`); CIs/seed variation do not cover larger unseen distributions.
- **White-box access:** the method uses full model weights/activations from both models; it is not a black-box or API-only result.
- **Narrow H2 margin:** the expected H2 mean `0.344603` sits only `+0.044603` above its `0.30` nats threshold, so a rerun can flip `threshold_met` while remaining within the `0.2` abs mean tolerance.
- **Negative OOT trade-off (known limit, not a failure):** `EXP_oot_S18_Q12_minus_Q20_dsym = -0.264362` and `EXP_oot_S18_Q12_minus_Q20_logp = -0.402178`.
- **No `source_commit` in the report:** `bench/causal_relay_21_report.json` has no `source_commit` field; provenance is pinned via the manifest's `hub_ref`, file hashes, and `run_signature`.
- Additional pack limits recorded in the manifest: validator pass against the checked-in report is a reference comparison only and does not upgrade C44 evidence; pinned HF files must be pre-staged/verified and `TMPDIR=<tmp_root>` exported (the runner does this); the Qwen `config.json` URL is inferred from the pinned-revision pattern and SHA-pinned; `cross_family_safetensors_v2/gpt2_768d_f32_16384.npy` is produced by bridge bootstrap but unused by C44.

## Artifact manifest and array digests

The frozen manifest is [`repro/c44/manifest.json`](../../repro/c44/manifest.json). It pins:

- the **claim, study ID, run signature, hub ref, sibling refs**, and all in-repo producer/runner/split files by path + SHA-256 + size;
- the **pinned Hugging Face files** by immutable-revision URL + SHA-256 + size (and inferred `config.json` URL, SHA-pinned);
- the **expected hypothesis means/CIs/thresholds**, absolute mean tolerances, known OOT limits, reference report/figure pins, and producer order/commands;
- the **artifact array digests** in the clean-room result JSON: for each `.npz` cache and bridge `.npy` file the runner records per-array SHA-256 digests derived from array name + shape + dtype + bytes (sorted), **not** `.npz` file hashes. `.npz` container bytes depend on compression/zlib and are not byte-stable across runs/platforms; array-content digests are the correct cross-run comparator. (The checked-in reference report/figure file hashes above are exact pins for the frozen reference artifacts only.)

## How to file a report

Open a **Reproduction report** issue using [`.github/ISSUE_TEMPLATE/reproducibility_report.yml`](../../.github/ISSUE_TEMPLATE/reproducibility_report.yml) and select **`C44 — CAUSAL-RELAY-21 cross-family depth restoration (clean-room pack)`**. Supply:

- **Repository refs:** hub commit/ref tested, `hub_ref`, `jko-neuralese` @ `83b9416…`, `neuralese-stego-sspj` @ `1d4a3fc…` (and any deviations).
- **Environment:** OS/architecture, Python version, NumPy/Pillow versions, CPU/RAM, disk.
- **Exact commands:** the `run_c44_cleanroom.py` invocation (including `--work-root`, `--tmp-root`, `--jko-dir`, `--stego-dir`, `--json-out`), whether `--keep`/`--dry-run` were used, cache/download state, and `verify_c44_pack.py` output.
- **Claimed vs observed per H1–H4:** mean, 95% CI, positive seeds, threshold, tolerance comparison, plus `supported` for each hypothesis.
- **`run_signature`:** observed signature (must match `d2004253ad8908f2` for the pinned runner).
- **Result JSON link:** link/path to `result.json` (verdict, `evidence_class`, commands, array digests, report comparisons) and, if `--keep` was used, the fresh report/figure.
- **Deviations:** any change to code, versions, data, seeds, hardware, paths, or tolerances (“None” is valid).
- **Runtime and network:** wall-clock time, download size, and whether the run was offline after caching.

A clean “did not reproduce” is a valid and useful result; do not edit a claim to match your run.

**Independence:** a rerun by the maintainer/author (including the internal run recorded above) **does not count as external**. Only an independent outside reproduction enters the external evidence ledger.
