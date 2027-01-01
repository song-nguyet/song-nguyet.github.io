# Reproducing Baseline 2026

This page explains the **one-command internal reproduction** for the three headline JKO v5.0.0 results. It is deliberately narrow: it proves that the released CPU scripts still produce the released metrics from pinned inputs on a clean machine. It does **not** turn a claim into an independent reproduction.

> **External independent reproductions: 0** (as of 2026-12-29). See [CLAIMS.md](CLAIMS.md) and the public call in [Issue #2](https://github.com/song-nguyet/song-nguyet.github.io/issues/2).

## Fastest 60-second check (no HF download, no Rust)

```bash
python3 bench/validate_result.py bench/results/*.json
```

## Quick start

Requirements:

- Python **3.12+** (the pinned NumPy wheel needs it)
- `git`, `make`, and a POSIX shell
- ~1 GB free disk for the workspace and first-run downloads
- Network access on the first run (about **0.45 GB** from GitHub and Hugging Face)

```bash
git clone https://github.com/song-nguyet/song-nguyet.github.io.git
cd song-nguyet.github.io
make repro
```

On first run the harness creates `.repro/`, clones the pinned sources, downloads the pinned Hugging Face files, runs the three scripts, and prints a pass/fail table. Later runs reuse `.repro/` and skip the downloads.

To start over:

```bash
make repro-clean
make repro
```

## Container image (`linux/amd64`)

A prebuilt CPU image is published to GitHub Container Registry only after the
full reproduction passes inside it:

```bash
docker run --rm ghcr.io/song-nguyet/neuralese-repro:latest
```

The image is built from this repository's [`Dockerfile`](Dockerfile) (Python
3.12, pinned NumPy/Pillow, `git`, `make`, DejaVu fonts) and runs the same
`make repro` harness. To keep the report and logs on the host, mount the
workspace:

```bash
docker run --rm -v "$PWD/.repro:/work/.repro" ghcr.io/song-nguyet/neuralese-repro:latest
```

Verified 2026-12-21 in [Repro Container run 50710755624](https://github.com/song-nguyet/song-nguyet.github.io/actions/runs/50710755624):
all three runs passed on Linux x86_64 with Python 3.12.16, NumPy 2.5.5 and
Pillow 13.0.0; image digest `sha256:a26f2d370eee1c881f5dd6b6d99cb3979523c1db776cb975d3f9ef8082d7d213`.
The published image is `linux/amd64` only. On other architectures run
`make repro` directly or build the image locally with
`docker build -t neuralese-repro .`.

## What it runs

| Run | Claim | Script | Checks | Reference time |
| :--- | :--- | :--- | :--- | :--- |
| `adapter` | C03 | `train_smollm2_30layer_latent_cot.py` | 12 (11 + 1 info) | ~145–160 s |
| `relay` | C01, C02 | `train_qwen_to_smollm2_30layer_relay.py` | 13 (12 + 1 info) | ~190 s |
| `bridge` | C04 | `train_cross_family_safetensors_bridge.py` | 18 | ~6.5 min |

Observed on a 7.3 GB Android ARM64 device with an existing cache: **~12 minutes total** for the three runs. A first run adds the downloads; a fast x86 laptop should be quicker.

**43 checks total: 41 gate the pass/fail result and 2 are informational.** Structural values (parameter counts, byte sizes, tensor counts, dataset counts) must match exactly. Metric values use small absolute tolerances defined in [`repro/baseline_v5_metrics.json`](repro/baseline_v5_metrics.json). Checkpoint SHA-256 values are reported for comparison but are **not** required to match across platforms.

The two **INFO** checks are finite-difference gradient diagnostics. They depend on BLAS, floating-point paths, and the finite-difference directions: the author's ARM64 device reported 0.015833 (adapter) and 0.112337 (relay), while two GitHub Actions x86_64 runs reported 0.023869/0.035333 (adapter) and 0.087386/0.084050 (relay). They are useful sanity signals, not headline claims, so they do not gate the result.

One headline value, the adapter's trained mean target probability, is allowed **±1.0 percentage point**: 44.51% on the author's device, 43.71% on x86_64 CI. The adapter's Top-1/Top-5 still match, and both values remain below the direct 0-hop 52.35%, so C03's comparison holds. This is the only widened headline tolerance; it is recorded in the baseline manifest and [CLAIMS.md](CLAIMS.md).

A run passes only if every check passes. The report is written to `.repro/repro_report.json`; logs are in `.repro/logs/`.

## What is pinned

The harness refuses to run if a pinned source or input has changed:

- `jko-neuralese` tag `v5.0.0` at commit `d1171019ae1c8ac3a4b4f2255980e315dbf12427`
- `neuralese-stego-sspj` tag `v2.0.0` at commit `1d4a3fcce032af228286a143d8b71250c9c814fa`
- SHA-256 for every script it executes
- Hugging Face model revisions:
  - `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987`
  - `openai-community/gpt2` @ `607a30d783dfa663caf39e06633721c8d4cfcd7e`
  - `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`
- SHA-256 and size for every cache file (embeddings, matched BPE words, SmolLM2 weights/tokenizer)

If a cache file is missing or fails its hash, the harness removes it and rebuilds it through [`repro/bootstrap_cache.py`](repro/bootstrap_cache.py), which reuses the **released** download/matching helpers and then re-verifies the pinned hash.

The released scripts hard-code Android's `/system/fonts/DroidSans-Bold.ttf` when rendering a **cosmetic telemetry PNG**, after the metrics and checkpoint are written. On hosts without that font, the harness loads [`repro/font_shim/sitecustomize.py`](repro/font_shim/sitecustomize.py), which remaps only that missing display-font path to DejaVu/Liberation. It does not modify the pinned scripts or any metric.

## What “pass” means

A pass means:

- the pinned sources and inputs were verified;
- the released scripts ran to completion on CPU;
- the fresh metrics match the released metrics within the documented tolerance;
- the report and logs were written.

It does **not** mean:

- an independent person reproduced the result (that is the external ledger);
- the result generalizes beyond the small models/tasks in the ledger;
- checkpoint bytes are identical across operating systems, CPUs, or BLAS builds;
- every claim in [CLAIMS.md](CLAIMS.md) is covered (C05–C15 are outside this harness).

The JSON artifacts include runtime fields, so their file hashes will differ even when every metric matches. That is expected. The checkpoint hash is the more useful cross-run signal, and even that can differ across platforms.

## Options

```bash
# Run only one or two claims
python3 repro/run.py --only adapter
python3 repro/run.py --only relay,bridge

# Use an existing pinned cache (useful offline)
python3 repro/run.py --cache-dir /path/to/pinned-cache

# Write the report somewhere else
python3 repro/run.py --json-out /tmp/neuralese-repro.json
```

`make repro` uses the repository's `.repro/` workspace by default. Set `REPRO_WORKDIR` to change it:

```bash
make repro REPRO_WORKDIR=/tmp/neuralese-repro
```

## Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `Python 3.12+ is required` | Install Python 3.12+ and rerun with `PYTHON=python3.12 make repro`. |
| `git clone failed` | Check network access and that the tag is still present. The harness will not fall back to `main`. |
| `failed pinned verification` | Delete the named file under `.repro/cache/` and rerun; upstream may have moved or the download may be corrupt. |
| `NumPy/Pillow are still unavailable` | Install the requirements manually: `python3 -m pip install -r repro/requirements.txt`. |
| `OSError: cannot open resource` when running a script by hand | The released scripts expect an Android font for the telemetry PNG. Use `make repro` (the harness applies the font shim) or install DejaVu fonts/droid fonts locally. |
| Out of memory | Close other applications; the bridge is the largest run (~6.5 min, a few hundred MB resident memory on the test device). |
| Slow first run | The first run downloads ~0.45 GB. Later runs are CPU-only and much faster. |

No GPU, Docker, or cloud account is required. The harness has been exercised on Linux ARM64 (Android/Termux) and is designed for CI on `ubuntu-latest`.

## Why only three runs?

C01–C04 are the claims that can be rerun on CPU in minutes from a small pinned cache. C05 uses the same SmolLM2 cache but is a separate benchmark; C06–C12 and C15 live in their own repositories with their own tests and artifacts; C13 is an Android APK plus benchmark; C14 is communication material. Each claim's evidence line in [CLAIMS.md](CLAIMS.md) points to its script and artifact. Expanding the harness is a Phase 1 task, not a Phase 0 promise.

## Call for independent reproductions

We are openly asking for outside reruns and challenges: **[Issue #2](https://github.com/song-nguyet/song-nguyet.github.io/issues/2)**. Three entry points:

1. run `make repro` (C01–C04) and file a reproduction report;
2. rerun or refute one Phase 1–2 claim C16–C56 from [`bench/`](bench/) (for **C24** `CAUSAL-RELAY-01`, run `python3 bench/run_causal_relay_audit.py` — or restart-safe per-seed mode with `--seed-dir <dir> --only-seed <4101..4105>` followed by `--seed-dir <dir> --aggregate-only` — and verify with `python3 -m unittest bench/test_causal_relay_audit.py -v`; for **C25** `CAUSAL-RELAY-02`, cache pinned `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987` and run `python3 bench/run_causal_relay02.py --extract-only`, `--seed-dir <dir> --only-seed <5101..5105>`, then `--seed-dir <dir> --aggregate-only`; for **C26** `CAUSAL-RELAY-03`, with `qwen_oracle_caps.npz` cached, run `python3 bench/run_causal_relay03.py --seed-dir <dir> --only-seed <6101..6105>` then `--aggregate-only`; for **C27** `CAUSAL-RELAY-04`, run `python3 bench/run_causal_relay04_stitching.py`; for **C28** `CAUSAL-RELAY-05`, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay05_l24_lowrank.py` — supports `--grad-check-only`, `--only-seed <8101..8105>`, and `--aggregate-only` with atomic checkpoints in `$TMPDIR/causal_relay_05_ckpt/`; for **C29** `CAUSAL-RELAY-06`, run `bench/run_causal_relay06_residual_stitch.py` with `--extract-qwen-only`, `--extract-smollm2-only`, `--grad-check-only`, then full run or `--only-seed <9101..9105>` + `--aggregate-only`; for **C30** `CAUSAL-RELAY-07`, run `bench/run_causal_relay07_dualbasis_and_ceiling.py` with `--extract-qwen-logits-only`, `--grad-check-only`, then full run or `--only-seed <10101..10105>` + `--aggregate-only`; for **C31** `CAUSAL-RELAY-08`, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay08_reverse_w2s.py --extract` then `--run` with `--cleanup-mmap` optional after completion, checkpointed in `$TMPDIR/causal_relay_08_ckpt/`; for **C32** `CAUSAL-RELAY-09`, with `qwen_ctx_cache.npz` and `w_ctx_maps.npz` cached, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay09_blind_rescue.py --run`, checkpointed in `$TMPDIR/causal_relay_09_ckpt/`; for **C33** `CAUSAL-RELAY-10`, with `qwen_recv_bounds.npz` cached, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay10_blind_2x2.py --run --cleanup-mmap`, checkpointed in `$TMPDIR/causal_relay_10_ckpt/`; for **C34** `CAUSAL-RELAY-11`, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/extract_causal_relay11_prefix.py`, verify gradients with `python3 bench/run_causal_relay11_blind_prefix.py --mode verify`, then `--mode run`, checkpointed in `$TMPDIR/causal_relay_11_ckpt/`; for **C35** `CAUSAL-RELAY-12`, with `qwen_blind_prefix.npz` cached, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay12_k4_dualbasis.py --mode verify` then `--mode run`, checkpointed in `$TMPDIR/causal_relay_12_ckpt/`; for **C36** `CAUSAL-RELAY-13`, with `qwen_blind_prefix.npz` and `w_ctx_maps.npz` cached, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay13_double_dissociation.py --mode verify` then `--mode run`, checkpointed in `$TMPDIR/causal_relay_13_ckpt/`; for **C37** `CAUSAL-RELAY-14`, with `qwen_recv_bounds.npz` and `w_ctx_rev_maps.npz` cached, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/extract_causal_relay14_prefix.py`, verify gradients with `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/run_causal_relay14_sq_double_dissoc.py --check-grads`, then run without flags, checkpointed in `$TMPDIR/causal_relay_14_ckpt/`; for **C38** `CAUSAL-RELAY-15`, with `smollm2_blind_prefix.npz` and `qwen_neutral_L24.npz` cached, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/extract_causal_relay15_neutral_maps.py`, verify gradients with `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/run_causal_relay15_sq_midlayers.py --check-grads`, then run without flags, checkpointed in `$TMPDIR/causal_relay_15_ckpt/`; for **C39** `CAUSAL-RELAY-16`, with `qwen_blind_prefix.npz` cached, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/extract_causal_relay16_neutral_maps.py`, verify gradients with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay16_qs_midlayers.py --check-grads`, then run without flags, checkpointed in `$TMPDIR/causal_relay_16_ckpt/`; for **C40** `CAUSAL-RELAY-17`, with `qwen_blind_prefix.npz` and `w_ctx_qs_mid_maps.npz` cached, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/extract_causal_relay17_oot_prefix.py`, verify gradients with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay17_oot_and_copyhead.py --check-grads`, then run without flags, checkpointed in `$TMPDIR/causal_relay_17_ckpt/`; for **C41** `CAUSAL-RELAY-18`, with `qwen_blind_prefix.npz`, `oot_blind_qwen_smol.npz`, `w_ctx_rev_mid_maps.npz`, and `qwen_recv_bounds.npz` cached, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/extract_causal_relay18_maps.py`, verify gradients with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay18_2hop_and_samefamily.py --check-grads`, then run with `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`, checkpointed in `$TMPDIR/causal_relay_18_ckpt/`; for **C42** `CAUSAL-RELAY-19`, with `qwen_blind_prefix.npz` and `oot_blind_qwen_smol.npz` cached, verify gradients with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay19_depth_restoration.py --check-grads`, then run with `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`, checkpointed in `$TMPDIR/causal_relay_19_ckpt/`; for **C43** `CAUSAL-RELAY-20` (clean rerun from `f59c6cf` `sig=2dc69e0a3e552eb8`, fixing `540d07a`'s `kl_beta=2.0` CE sign inversion; post-training aggregation fix + chart polish `sig=25376c458a924d32`), run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay20_reg_l12.py --check-grads`, then `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4` (or `--resume-sig 2dc69e0a3e552eb8` against saved checkpoints); for **C44** `CAUSAL-RELAY-21`, run `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/extract_causal_relay21_sq_l12_maps.py`, verify gradients with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay21_sq_depth_restoration.py --check-grads`, then run with `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`, checkpointed in `$TMPDIR/causal_relay_21_ckpt/`; for **C45** `CAUSAL-RELAY-22`, run `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/extract_causal_relay22_sq_l16_map.py`, verify gradients with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay22_sq_sweetspot.py --check-grads`, then run with `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`, checkpointed in `$TMPDIR/causal_relay_22_ckpt/`; for **C46** `CAUSAL-RELAY-23`, run `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/extract_causal_relay23_qs_depths.py`, verify gradients with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay23_qs_depth_ladder.py --check-grads`, then run with `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`, checkpointed in `$TMPDIR/causal_relay_23_ckpt/`; for **C47** `CAUSAL-RELAY-24`, run `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/extract_causal_relay24_sq_fine_grid.py`, verify gradients with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay24_sq_fine_and_ridge.py --check-grads`, then run with `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`, checkpointed in `$TMPDIR/causal_relay_24_ckpt/`; for **C48** `CAUSAL-RELAY-25` (dev-only `DRAFT-K4-BUDGET` `v0.3` pilot), run `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/extract_causal_relay25_k4_pilot.py`, then `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/run_causal_relay25_k4_budget_pilot.py` (or `--resume-sig c23667681a97516f`), checkpointed in `$TMPDIR/causal_relay_25_ckpt/`; for **C49** `CAUSAL-RELAY-26`, download pinned `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775` into `$TMPDIR/qwen25_05b_instruct/`, run `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/extract_causal_relay26_qwen_instruct.py`, verify gradients with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay26_qwen_instruct.py --check-grads`, then run with `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`, checkpointed in `$TMPDIR/causal_relay_26_ckpt/`; for **C50** `CAUSAL-RELAY-27`, download pinned `EleutherAI/pythia-70m` @ `a39f36b100fe8a5377810d56c3f4789b9c53ac42` into `$TMPDIR/pythia_70m/`, run `python3 bench/extract_causal_relay27_pythia.py`, verify gradients with `python3 bench/run_causal_relay27_pythia.py --check-grads`, then run with `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4` (or `--resume-sig fcf8d44b2560deb7`), checkpointed in `$TMPDIR/causal_relay_27_ckpt/`; **note: no PyTorch reference parity ran on Termux**; for **C51** `CAUSAL-RELAY-28` (`C48b`, dev-only shared-codebook 2-family pilot), run `python3 bench/extract_causal_relay28_c48b.py`, verify gradients with `python3 bench/run_causal_relay28_c48b.py --check-grads`, then run with `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4` (or `--resume-sig ec75c82aede36531`), checkpointed in `$TMPDIR/causal_relay_28_ckpt/`; for **C52** `CAUSAL-RELAY-29`, with `$TMPDIR/pythia_70m/`, `causal_relay_23_cache/`, `causal_relay_27_cache/`, and `causal_relay_08_cache/` available, run `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/extract_causal_relay29_pythia_smol.py`, verify gradients with `python3 bench/run_causal_relay29_pythia_smol.py --check-grads`, then run with `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`, checkpointed in `$TMPDIR/causal_relay_29_ckpt/` (**no PyTorch reference parity locally**; run `bash repro/run_pythia70m_parity_cleanroom.sh` on a clean-room PyTorch host); for **C53** `CAUSAL-RELAY-30` (dev-only `DRAFT-K4-BUDGET` `v0.4` ordered 4-family pre-freeze pilot), run `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/extract_causal_relay30_v04_pilot.py`, verify gradients with `python3 bench/run_causal_relay30_v04_pilot.py --check-grads`, then run with `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4` (or `--resume-sig 1b31625f5148cf7d`), checkpointed in `$TMPDIR/causal_relay_30_ckpt/`; for **C54** `CAUSAL-RELAY-31` (dev-only Strong→Weak `Qwen2.5-0.5B L18 → SmolLM2-135M L24` `2×2` anchor-vs-chunk pre-freeze `v0.4` pilot), run `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/extract_causal_relay31_qwen_v04.py`, verify gradients with `python3 bench/run_causal_relay31_qwen_v04.py --check-grads`, then run (or `--resume-sig f3f23a875dccc595`), checkpointed in `$TMPDIR/causal_relay_31_ckpt/`; for **C55** `CAUSAL-RELAY-32` (3-family zero-text 2-hop `Pythia-70M → 4L Qwen2.5 → 6L SmolLM2`), run `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/extract_causal_relay32_3fam_2hop.py`, verify gradients with `python3 bench/run_causal_relay32_3fam_2hop.py --check-grads`, then run with `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`, checkpointed in `$TMPDIR/causal_relay_32_ckpt/`; for **C56** `CAUSAL-RELAY-33` (causal stitching **into** `Pythia-70M L{2,4}` + 6-fold LOPO 30-cell Mechanistic Atlas), run `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 bench/extract_causal_relay33_into_pythia.py`, verify `40/40` double-precision FD gradients with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/run_causal_relay33_into_pythia_and_atlas.py --check-grads`, then run `bench/run_causal_relay33_into_pythia_and_atlas.py`, checkpointed in `$TMPDIR/causal_relay_33_ckpt/`);
3. write an independent NTP v0.3 or NTP v0.4 decoder from [`NTP-v0.3.md`](NTP-v0.3.md) or [`NTP-v0.4.md`](NTP-v0.4.md) alone (v0.3 has one AI-agent wire-level check and no end-to-end decoder; v0.4 has 0 external checks — vectors and ask in [Issue #1](https://github.com/song-nguyet/song-nguyet.github.io/issues/1)).

> **Sibling repository paths (`bench/` scripts only):** If sibling repos are not adjacent to this checkout, set `NEURALESE_SDK_DIR`, `NEURALESE_JKO_DIR`, and/or `NEURALESE_UCB_DIR` to the paths for `neuralese-sdk`, `jko-neuralese`, and `universal-cognitive-bus` respectively. `make repro` (C01–C04) does **not** need these variables.
>
> **Portability commit `db35c7d` `run_signature` shift:** Because `compute_run_signature()` hashes `file_sha256(Path(__file__))`, the `_sibling_repo()` portability refactor in commit `db35c7d` (zero algorithmic/math change) shifted signatures relative to the pre-registration commits. Values below map executed/report signatures to post-refactor signatures and runner SHA-256, pinned to audit HEAD `d8d6253`:
> - **`C39` / `CAUSAL-RELAY-16`** (pre-registered `86c22ce`): `b6056ffc7733aad0` (reported in `bench/causal_relay_16_report.json`) → `c32011e295d85ff0` at `db35c7d`/audit HEAD `d8d6253` (runner SHA-256 `b67d7165cbc8a7b7c403b3082c51772eca4d70f80c22d3f3da4da62742b98878`). Check out `86c22ce` to match the reported signature.
> - **`C40` / `CAUSAL-RELAY-17`** (pre-registered `7c74132` + `aeb21c9`): `1119174095fcec31` (reported in `bench/causal_relay_17_report.json`; first commit-message sig `bac2b42157734eb9`) → `73793c738c6967f0` at `db35c7d`/audit HEAD `d8d6253` (runner SHA-256 `b5635471d5d1c482ce780793ca17b07d8152845544c2fc180fbba6f48ebbc6dc`). Check out `aeb21c9` to match the reported signature.
> - **`C41` / `CAUSAL-RELAY-18`:** executed/report `a2818780d083c461` (`f539426` / `8ce1255`; runner SHA-256 `fe7bee86c562af517df4827263aa019889090ade4ea84b010f676a40f129b86f`, reported in `bench/causal_relay_18_report.json`) → `9ff778cf9862a82d` at `db35c7d` (path-only `_sibling_repo`; runner SHA-256 `c8068780615350bd011a4498d0e7f071e0a1a6b2e48b29bdfe37ebf96cfd8ec8`) → `34d873552b09cae9` after `70081e2` (font fallback + write-JSON-before-chart; runner SHA-256 `e96c5e82bb87693c6e38140c4259a276e125e503000c2fad78c114dd310557ae`, audit HEAD `d8d6253`). Check out `f539426` to match the reported signature.
> - **`C42` / `CAUSAL-RELAY-19`** (pre-registered `059a5f4`, completed in `6c89937`): executed/report `63fd306b036de603` (`059a5f4`; also `--resume-sig`) → `2ccbea9e308abb7c` at `db35c7d`/audit HEAD `d8d6253` (runner SHA-256 `2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb`). Resume/run `CR-19` from `059a5f4` or pass `--resume-sig 63fd306b036de603`.
> - **`C43` / `CAUSAL-RELAY-20`** (run `540d07a` `sig=f6ae738958d3accd` superseded due to `kl_beta=2.0` CE sign inversion; clean rerun checkpoints from `f59c6cf` `sig=2dc69e0a3e552eb8`; post-training line-661 `pair_level_summary` fix + chart label polish gave current runner signature `25376c458a924d32` with zero training/math/seed/threshold change (runner SHA-256 `52801c45ca90649a07c37ea6a1281610ed12c131c06cd87323fb300af001cca3`) — resume `f59c6cf` checkpoints with `--resume-sig 2dc69e0a3e552eb8`).
> - **`C44` / `CAUSAL-RELAY-21`** (pre-registered `3736fe5`, executed/report `sig=d2004253ad8908f2`; current runner signature `d2004253ad8908f2`, runner SHA-256 `d1ae8dbf22601e19f4b2332bffd19b9ccddf8d6134361d521c4f33b5c96c2081`).
> - **`C45` / `CAUSAL-RELAY-22`** (pre-registered `b5c6cd5`, executed/report `sig=7439b2d7fa05614b`; current runner signature `7439b2d7fa05614b`, runner SHA-256 `23bd8ac262510ee4c07ecba4960f7b5eaa816a4c87318dae3c3f3b31b4ee634f`).
> - **`C46` / `CAUSAL-RELAY-23`** (pre-registered `b3d047f`, executed/report `sig=5601ce574a3060e4`, train-only `med||XW||=1.0` scaling; supersedes raw-scale `afd1fbc`; current runner signature `5601ce574a3060e4`, runner SHA-256 `bb27911dfb90931e576e859a64b2cd101f5d4b59763b3e5874e91f1d55dfde7b`).
> - **`C47` / `CAUSAL-RELAY-24`** (pre-registered `012691c` committed before extract/eval, executed/report `sig=1d259d7901d69053`, train-only `med||XW||=1.0` scaling; current runner signature `1d259d7901d69053`, runner SHA-256 `d2ba254b6c544db3dc8f28578e840c6293fad99ecb4fa3cbcb54d1ccb58a1aa4`).
> - **`C48` / `CAUSAL-RELAY-25`** (dev-only `DRAFT-K4-BUDGET` `v0.3` pilot; pre-registered `a0d0af1`, executed checkpoints `sig=c23667681a97516f`; post-training `K4_FAMILIES` bootstrap + exact `df=3` `t`-CI `3b8aa48` + Panel 1 label clamp → `HEAD` `sig=428788a48e3f5675`, zero retraining): resume checkpoints with `--resume-sig c23667681a97516f`.
> - **`C49` / `CAUSAL-RELAY-26`** (pre-registered `3d70268` committed before extract/eval, `sig=11a2f079b3e8b37f`, pinned `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775`): matches `HEAD`.
> - **`C50` / `CAUSAL-RELAY-27`** (pre-registered `42a8ea5` committed before extract/eval, pre-eval fixes `73181cc`/`5c61e8f`, executed checkpoints `sig=fcf8d44b2560deb7`; post-train chart-only label polish → `sig=bce4d6fd3c044ff9`, runner SHA-256 `8293355d54dc7fcbe6198cc6a7ffce96be322972c8cbbc946c6e5115667df16f`, zero retraining; pinned `EleutherAI/pythia-70m` @ `a39f36b100fe8a5377810d56c3f4789b9c53ac42`): resume checkpoints with `--resume-sig fcf8d44b2560deb7`.
> - **`C51` / `CAUSAL-RELAY-28` (`C48b`)** (dev-only shared-codebook 2-family pilot; pre-registered `42a8ea5`, pre-eval FD step fix `a5bcec4`, executed checkpoints `sig=ec75c82aede36531`; post-train chart-only label polish → `sig=98407c85db4aa798`, runner SHA-256 `1f1aea03f199f546868681a4c3f15c53ff6d018c3f71349b0f7e894df72042a9`, zero retraining): resume checkpoints with `--resume-sig ec75c82aede36531`.
> - **`C52` / `CAUSAL-RELAY-29`** (pre-registered `7b00dd3` committed before extract/eval, zero post-prereg edits, executed & current `HEAD` `sig=351a7f0b8e626430`, runner SHA-256 `08240530e58597d61338484aa9ac4d900c48fc912cb364279c51f7768b533adb`, pinned `EleutherAI/pythia-70m` @ `a39f36b100fe8a5377810d56c3f4789b9c53ac42`, manifest `bench/dev/pythia70m_checkpoint_manifest.json`).
> - **`C53` / `CAUSAL-RELAY-30`** (dev-only `DRAFT-K4-BUDGET` `v0.4` ordered 4-family pre-freeze pilot; pre-registered `7b00dd3` committed before `B0`/extract/eval, executed checkpoints `sig=1b31625f5148cf7d`; post-train Panel 3 legend spacing polish → `sig=6b7df61a2ab1fb78`, runner SHA-256 `29253fd7b953ae1e3754e955073b359f864d057805a5da50e73d155517d283b4`, zero retraining): resume checkpoints with `--resume-sig 1b31625f5148cf7d`.
> - **`C54` / `CAUSAL-RELAY-31`** (dev-only Strong→Weak `Qwen2.5-0.5B L18 → SmolLM2-135M L24` `2×2` anchor-vs-chunk pre-freeze `v0.4` pilot; pre-registered `3eb26b5` committed before extract/train, executed checkpoints `sig=f3f23a875dccc595`; post-train `pair_level_summary`/`evaluate_decision_rule` kwargs fix `f757d45` → `HEAD` `sig=f22d21f4e03c33a1`, runner SHA-256 `a1bf11fbf20c8c01ce6876d232d46b98ce5a7fd9863b4471f2f29b92b1c15987`, zero retraining): resume checkpoints with `--resume-sig f3f23a875dccc595`.
> - **`C55` / `CAUSAL-RELAY-32`** (pre-registered `3eb26b5` + pre-eval `f757d45` committed before extract/eval, zero post-eval edits, executed & current `HEAD` `sig=320514f4089babd4`, runner SHA-256 `1bd4eaaff884692c6037d335cc6c9582392d6e21b7556d510e2daa290e74d60b`, pinned `EleutherAI/pythia-70m` @ `a39f36b100fe8a5377810d56c3f4789b9c53ac42`).
> - **`C56` / `CAUSAL-RELAY-33`** (pre-registered `3eb26b5` + pre-eval `f757d45`/`0f26c0c`/`ad6ae90` committed before training/eval, zero post-eval edits, executed & current `HEAD` `sig=5010c5d4d991f01d`, runner SHA-256 `7acb9b36fbc03a52d066fbfda1a99b244e38bca517440bebb1fceba2e815e6b0`, clean-room PyTorch parity runner `repro/run_pythia70m_parity_cleanroom.sh`, external reproductions: `0`).

### C44 clean-room pack

For **C44** (`CAUSAL-RELAY-21`, cross-family depth restoration), the frozen clean-room pack and one-command runner are documented in [`docs/research/C44_CLEANROOM_REPRO.md`](docs/research/C44_CLEANROOM_REPRO.md); evidence remains `internal_self_reported` with 0 external reproductions.

A clean “did not reproduce” is a valid row in the external ledger; every current row is author-run, and there is no payment — only public credit.

## Report a result

After `make repro`, generate a Markdown draft from your local report:

```bash
python3 repro/external_report.py .repro/repro_report.json --out repro_draft.md
```

The helper validates the report shape and summarises environment, run status, gating check counts, failures/info checks, and checkpoint hashes. It is only a draft: external-ledger status changes only after maintainer review of public evidence.

Open a **Reproduction report** issue with the template in `.github/ISSUE_TEMPLATE/reproducibility_report.yml`. Include:

- claim ID and repository/tag;
- your environment (OS, architecture, Python, NumPy/Pillow, CPU/RAM);
- exact commands and whether you used `make repro` or a manual path;
- claimed vs observed values, with units and sample size;
- logs, artifact JSON, checkpoint hashes, or a public branch;
- any deviation from this recipe (versions, seeds, hardware, tolerance).

A clean failure is valuable. Do not edit a claim to match your run; open the issue and we will correct the ledger if needed.

---

*Code is MIT-licensed; this document is CC BY 4.0. See [LICENSE](LICENSE) and [LICENSE-CONTENT](LICENSE-CONTENT).*
