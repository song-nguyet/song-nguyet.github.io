# C44 clean-room prerequisite audit and C39 fallback decision

Audit date: 2026-12-28. Hub worktree `feat/next-big-science-2027` @ `5c4aeb6`;
sibling `../jko-neuralese` @ `83b9416650e1b02816496b8c913aa9ac88a91d00` (read-only);
`../neuralese-sdk` @ `9e7152227d3e9853cf91ab1bfdff01fe100ec78a` (read-only, not needed).
Every producer/command/output claim below was verified against source files
(`file:line`), not prose. Sizes are the author-machine cache sizes observed
2026-12-28 under the default tmp root; uncompressed-`savez` sizes are
deterministic given identical arrays, `savez_compressed` sizes may vary with
the zlib version (array-content digests, not `.npz` byte hashes, are the
correct cross-run comparators).

## Decision: GO for C44 (conditional), C39 fallback NOT invoked

**Decision: use C44.** No C44 prerequisite was found that provably cannot be
regenerated clean-room from pinned files. The brief's decision rule —
*"use C44 if every producer above runs from pinned files in the isolated temp
dir; fall back to C39 only if a C44 prerequisite provably cannot be regenerated
clean-room (missing/unpinned input, nondeterministic extractor)"* — is met,
subject to the pack-side conditions in §4 (pre-stage + SHA-verify pinned HF
files, export `TMPDIR=<tmp_root>`, include the stego sibling needed by
`repro/bootstrap_cache.py`). Reasons:

1. Every C44 producer is a deterministic forward pass / linear-algebra fit over
   pinned inputs (in-repo splits with canonical-SHA assertions in code;
   Qwen files pinned by SHA in `bench/run_causal_relay02.py:81-85`; SmolLM2 and
   bridge files pinned by size+SHA-256+immutable-revision URL in
   `repro/baseline_v5_metrics.json:42-98`). No unpinned input is *required*;
   the one unpinned code path (`ensure_cached` → `resolve/main`) is fully
   neutralizable by pre-staging (§2).
2. No nondeterministic extractor was found: extractors use fixed splits,
   deterministic streaming forwards, and SVD-Procrustes fits. Residual
   cross-platform floating-point variation (BLAS/LAPACK) is the same class the
   baseline manifest already tolerates (`repro/baseline_v5_metrics.json:18`),
   and applies equally to C39.
3. The C39 fallback chain is **not simpler** — it is longer than the brief's
   abbreviated chain, but equal in count to C44 (4 producer commands + runner
   and 4 main `.npz` caches in both chains; §3). The valid argument is equal
   exposure: C39 needs the same bridge files and the same
   `ensure_cached`/`QWEN_DIR`/tmp-layout exposure as C44 (§3). Falling back
   would buy nothing on prerequisites while changing the claim identity.
4. Known traps are all pack-controllable: `TMPDIR` alignment (§2), QWEN_DIR
   has no in-repo producer and must be pre-staged by the pack (§1.1), and
   `run08 --extract` fails late if bridge files are missing (§1, step 2).

Conditions (binding on Tasks 2–3): the pack pre-stages/verifies pinned HF
files itself so `ensure_cached` never downloads; exports `TMPDIR=<tmp_root>`
for every producer/runner invocation; pre-stages
`qwen25_05b_safetensors_cache/` from immutable-revision URLs and verifies
against `EXPECTED_QWEN_SHAS`; generates (or downloads-and-verifies) the three
bridge files via `repro/bootstrap_cache.py` with `--cache-dir <tmp_root>`
(which also needs the `neuralese-stego-sspj` sibling, §1.1). If any of these
provably fails at pack-build time, stop and re-plan — do not silently swap
claim identity to C39.

## 1. C44 producer chain (verified)

Runner `bench/run_causal_relay21_sq_depth_restoration.py` loads:

- `c21 = np.load(CR21_NPZ)` — `run_causal_relay21_sq_depth_restoration.py:338`,
  `CR21_NPZ = TMP_ROOT / "causal_relay_21_cache" / "sq_l12_prefix_and_maps.npz"` (:105)
- `c15 = np.load(CR15_MAPS_NPZ)` — :339,
  `CR15_MAPS_NPZ = TMP_ROOT / "causal_relay_15_cache" / "w_ctx_rev_mid_maps.npz"` (:106)
- `qz = np.load(QWEN_RECV_NPZ)` — :340; `QWEN_RECV_NPZ` imported from
  `run_causal_relay08_reverse_w2s` (:91-96), defined at
  `run_causal_relay08_reverse_w2s.py:129` as `CACHE_DIR / "qwen_recv_bounds.npz"`
  with `CACHE_DIR = TMP_ROOT / "causal_relay_08_cache"` (:126).

`TMP_ROOT = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())` —
`bench/run_causal_relay02.py:86` (imported by all chain scripts).
`QWEN_DIR = TMP_ROOT / "qwen25_05b_safetensors_cache"` — `run_causal_relay02.py:87`.

| # | Command (from temp checkout root) | Output (under `$TMPDIR` unless noted) | Size (author cache) |
|---|---|---|---|
| 0a | pack pre-stage: download Qwen `model.safetensors`+`tokenizer.json` @ rev `060db64…` (URLs `repro/baseline_v5_metrics.json:45-46`) and `config.json` from the **inferred URL** `https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/060db6499f32faf8b98477b0a26969ef7d8b9987/config.json` (pattern inferred from the manifest's other two files; **inferred URL, SHA-pinned**) into `qwen25_05b_safetensors_cache/`; verify all three vs `EXPECTED_QWEN_SHAS` (`run_causal_relay02.py:81-85`; config SHA-256 `479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b` at :82) | `qwen25_05b_safetensors_cache/{config.json,tokenizer.json,model.safetensors}` | 681 B / 7,031,645 B / 988,097,824 B |
| 0b | pack pre-stage: download SmolLM2 `model.safetensors`+`tokenizer.json` @ rev `93efa2f…` (`repro/baseline_v5_metrics.json:88,95`) into `smollm2_safetensors_cache/`; verify size+SHA (`:85-97`) | `smollm2_safetensors_cache/{model.safetensors,tokenizer.json}` | 269,060,552 B / 2,104,556 B |
| 0c | `python3 repro/bootstrap_cache.py --jko-dir <jko> --stego-dir <stego> --cache-dir <tmp_root> --config repro/baseline_v5_metrics.json` | `cross_family_safetensors_v2/{matched3_16384.json,qwen25_05b_emb_16384.npy,smollm2_135m_emb_16384.npy}` (+ GPT-2 file, unused by C44) | 123,596 B / 58,720,384 B / 37,748,864 B |
| 1 | `python3 bench/run_causal_relay06_residual_stitch.py --extract-qwen-only` | `causal_relay_06_cache/qwen_neutral_L24.npz` | 5,835,258 B |
| 2 | `python3 bench/run_causal_relay08_reverse_w2s.py --extract` | `causal_relay_08_cache/qwen_recv_bounds.npz` (+ side artifacts, below) | 38,542,404 B |
| 3 | `python3 bench/extract_causal_relay15_neutral_maps.py` | `causal_relay_15_cache/w_ctx_rev_mid_maps.npz` (+ `meta.json` 2,530 B) | 7,677,646 B |
| 4 | `python3 bench/extract_causal_relay21_sq_l12_maps.py` | `causal_relay_21_cache/sq_l12_prefix_and_maps.npz` (+ `meta.json` 5,877 B) | 15,005,709 B |
| 5a | `python3 bench/run_causal_relay21_sq_depth_restoration.py --check-grads` | (exit 0; no report written) | — |
| 5b | `python3 bench/run_causal_relay21_sq_depth_restoration.py` | `bench/causal_relay_21_report.json` + `assets/causal_relay_21_sq_depth_restoration.png` **in the temp checkout only** | 40,456 B / 115,168 B |

Step details and side artifacts:

1. **CR06 Qwen neutral extraction.** `--extract-qwen-only` dispatches to
   `extract_qwen_neutral_l24()` (`run_causal_relay06_residual_stitch.py:720,727-728`),
   which streams pinned Qwen (`QWEN_DIR`, :144-158) over
   `bench/splits/relay_neutral_align_v1.json` and writes
   `np.savez(QWEN_NEUTRAL_NPZ, Q_fit, Q_val)` (:183;
   `QWEN_NEUTRAL_NPZ` :117). No SmolLM2/`ensure_cached` involvement.
2. **`qwen_recv_bounds.npz` creator: `run_causal_relay08_reverse_w2s.py`
   `cmd_extract()`** (`--extract` flag :1541, :1547-1548), written by
   `np.savez(QWEN_RECV_NPZ, **packed)` (:692). **Its `--extract` path also
   needs `qwen_neutral_L24.npz`** — loaded at :610-613
   (`qn = np.load(QWEN_NEUTRAL_NPZ)`, imported :115-121), so step 1 must
   precede step 2 (brief order is correct and mandatory). **It also needs the
   `BRIDGE_CACHE_DIR` files**, but only late: `build_leak_free_w_lex_v5_rev`
   (:180-204) reads `matched3_16384.json`, `qwen25_05b_emb_16384.npy`,
   `smollm2_135m_emb_16384.npy` (:182-184) and is called at :704 (grad-check
   stage, after `qwen_recv_bounds.npz` is already written at :692) — a pack
   that skips step 0c gets a non-zero exit with the main artifact present.
   `BRIDGE_CACHE_DIR = TMP_ROOT / "cross_family_safetensors_v2"`
   (`bench/run_causal_relay03.py:92`, imported `run_causal_relay08…:99`).
   Side artifacts of `--extract` (all under `causal_relay_08_cache/`):
   `qwen_emb_f32.bin` created by `load_qwen_emb_f32_mmap(create_if_missing=True)`
   (:567; fn :157-177; exact size `151936×896×4 = 544,538,624` B by
   construction, size-checked at :161; absent from the 2026-12-28 author
   cache — budget it transiently (present at exactly 544,538,624 B on the 2026-12-29 recheck); the runner recreates it if missing,
   `run_causal_relay21…:351`), `smollm2_oracle_caps.npz` 1,052,848 B (:583),
   `smollm2_lm_head_stats.npz` 138,950 B + `smollm2_lm_head_meta.json` 1,904 B
   (:595-596), `w_ctx_rev_maps.npz` 4,136,414 B + `w_ctx_rev_meta.json` 1,091 B
   (:642-669), `qwen_b0_oracle.npz` 315,900 B (:700), `grad_checks_meta.json`
   661 B (:815).
3. **CR15 neutral maps.** Loads `qwen_neutral_L24.npz`
   (`extract_causal_relay15_neutral_maps.py:120`, via `QWEN_NEUTRAL_NPZ`
   imported :47-52) and SmolLM2 via `ensure_cached` (:118-119); writes
   `np.savez_compressed(.../w_ctx_rev_mid_maps.npz)` (:150).
4. **CR21 L12 maps.** Streams Qwen L0–L11 itself (:159-180) and loads
   `qwen_neutral_L24.npz` for the `S12 -> Q24` control (:192-194); SmolLM2 via
   `ensure_cached` (:90-91); writes
   `np.savez_compressed(.../sq_l12_prefix_and_maps.npz)` (:224).
5. **CR21 runner.** `--check-grads` still loads all three caches + Qwen
   tokenizer and creates/loads the emb memmap before returning 0
   (`run_causal_relay21…:329-352,390-392`) — it is not cache-free. Full run
   writes `bench/causal_relay_21_report.json` (:614,
   `BENCH_DIR / "causal_relay_21_report.json"`) and
   `assets/causal_relay_21_sq_depth_restoration.png` (:578,:610-612) relative
   to the checkout — hence *temp checkout only* in a clean room. (Author
   report for reference: sig `d2004253ad8908f2`, runtime 2577.05 s,
   file SHA-256 `090c7d94…cd483`.)

Splits are in-repo and hash-asserted in code (canonical SHA vs
`bench/splits/SHA256SUMS`, e.g. neutral `884a52a9…b1`,
v2 `9cf08655…bc0`, OOT `f1d3f54e…b84` in `SHA256SUMS:9-11`;
assertions e.g. `run_causal_relay08…:556-558`).

### 1.1 How the pinned external inputs are produced

- **Bridge files** (`cross_family_safetensors_v2/`): per
  `repro/baseline_v5_metrics.json:59-83`, `pinned_inputs[].produced_by` is
  `repro/bootstrap_cache.py` for `matched3_16384.json` (3-way BPE intersection,
  123,596 B, SHA `824974ca…72e15`), `qwen25_05b_emb_16384.npy` (first 16,384
  BF16 Qwen embedding rows, 58,720,384 B, `c7800778…affc`), and
  `smollm2_135m_emb_16384.npy` (37,748,864 B, `4796f4c8…611f`); the GPT-2 file
  (50,331,776 B) is produced the same way but unused by C44. `bootstrap_cache.py`
  pins every HF URL to immutable revisions from the manifest (`:156-166`),
  downloads SmolLM2 model+tokenizer directly (`:172-175`), builds the
  intersection via `pentalogy_3llm_empirical.load_3way_matched_bpe_words`
  (:186) and embedding rows via `neuralese_stego.cross_family_qwen_smollm.
  fetch_safetensors_rows_bf16` (:200-202, :224-226), and verifies size+SHA-256
  of every output (`verify_generated`, :115-126). **Caveats for the pack:**
  (a) it imports the `neuralese-stego-sspj` sibling (`:150-154`), not only
  jko-neuralese; (b) it sets `TMPDIR = --cache-dir` internally (:145), so
  `--cache-dir` must be the pack `tmp_root` for outputs to land where hub code
  looks (`$TMPDIR/cross_family_safetensors_v2/…`).
- **`QWEN_DIR` (`qwen25_05b_safetensors_cache/`) has no producer in hub code.**
  No script in this repo downloads/populates it; `bootstrap_cache.py` fetches
  only embedding *rows* by URL. The pack must pre-stage
  `config.json`+`tokenizer.json`+`model.safetensors` itself. Exact pack
  producer: `model.safetensors`+`tokenizer.json` from the manifest's
  immutable-rev URLs (`repro/baseline_v5_metrics.json:45-46`); `config.json`
  (which has **no** URL in the manifest and is never fetched by
  `bootstrap_cache.py`) by direct download from the **inferred URL**
  `https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/060db6499f32faf8b98477b0a26969ef7d8b9987/config.json`
  (pattern inferred from the manifest's other two files; **inferred URL,
  SHA-pinned** — SHA-256
  `479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b`,
  `run_causal_relay02.py:82`; cached copy stat-verified 681 B with matching
  SHA-256, 2026-12-29). SHAs for all three:
  `479dcf0c…83484b` / `c0382117…6ce87539` / `88c14255…a0ed342` at
  `run_causal_relay02.py:82-84`). Note `verify_pins()`
  (`run_causal_relay02.py:93-116`) is **never called** by any C44/C39 producer
  or runner (only by `run_causal_relay02.py:579` main) — Qwen pin enforcement
  in the clean room is pack-side only.
- **SmolLM2 cache** (`smollm2_safetensors_cache/`): pinned entries
  `repro/baseline_v5_metrics.json:84-97` (model 269,060,552 B SHA
  `80521b40…55da1`; tokenizer 2,104,556 B SHA `9ca9acdd…e47c`, both
  `kind: download` at immutable rev `93efa2f…`). Author cache sizes match.

## 2. Sibling `JKO_PY` helpers and the `ensure_cached` risk

All chain scripts resolve the sibling via
`_sibling_repo("NEURALESE_JKO_DIR", "jko-neuralese", …) / "python"` inserted on
`sys.path` (e.g. `run_causal_relay21…:57-60`). The four jko-neuralese helpers
in the C44 chain (all present at `../jko-neuralese/python/` @ `83b9416`):

| Helper | Imported by (C44 chain) |
|---|---|
| `full_30layer_latent_cot_benchmark.py` (`ExactBPETokenizer`, `SmolLM2Full30LayerEngine`, `ensure_cached`) | `run_causal_relay21…:73`; `run_causal_relay02.py:68`; `run_causal_relay06…:74`; `run_causal_relay08…:75-78`; `extract_causal_relay15…:41-45`; `extract_causal_relay21…:58-62` |
| `train_cross_family_safetensors_bridge.py` (`l2_norm`, …) | `run_causal_relay02.py:75`; `run_causal_relay03.py:86`; `run_causal_relay05_l24_lowrank.py:105`; `run_causal_relay08…:124` |
| `train_qwen_to_smollm2_30layer_relay.py` (`CrossFamily30LayerRelay`) | `run_causal_relay02.py:76`; `run_causal_relay03.py:87` |
| `train_smollm2_30layer_latent_cot.py` (`forward_and_backward_30layers`, `rotate_half`) | `run_causal_relay02.py:77`; `run_causal_relay03.py:88`; `run_causal_relay04_stitching.py:87`; `run_causal_relay05…:106` |

The runner imports `run_causal_relay02` (`run_causal_relay21…:74-80`), so all
three `train_*` modules must import cleanly in the clean room even though the
runner names only `full_30layer…` directly. Hub-local helper:
`bench/qwen25_streaming.py` (imported by `run_causal_relay02.py:73`,
`run_causal_relay06…:79`, `run_causal_relay08…:80`,
`extract_causal_relay21…:63`).

**Unpinned-download risk (verified).** `ensure_cached` in jko-neuralese
`python/full_30layer_latent_cot_benchmark.py:29-48`:
`HF_BASE = "…/HuggingFaceTB/SmolLM2-135M/resolve/main"` (:29); returns the
cached file if it merely exists with size > 1024 (:35) — **no SHA/revision
check** — otherwise streams `resolve/main` (:37-47). Its cache dir is
`os.environ.get("TMPDIR", "/data/user/0/ai.antigem/files/usr/tmp") +
"smollm2_safetensors_cache"` (:25-28): if `TMPDIR` is unset it escapes the
temp dir to a hardcoded author-machine path, while hub `TMP_ROOT` falls back
to `tempfile.gettempdir()` (`run_causal_relay02.py:86`). Chain call sites
include `extract_causal_relay15…:118-119`, `extract_causal_relay21…:90-91`,
`run_causal_relay08…:560,571`.

**Mitigation (required of the pack, Task 3):** export `TMPDIR=<tmp_root>`
for every invocation (aligns hub `TMP_ROOT` and jko `CACHE_DIR` inside the
isolated dir) and pre-stage verified pinned SmolLM2 files into
`<tmp_root>/smollm2_safetensors_cache/` (size+SHA from
`repro/baseline_v5_metrics.json:85-97`) so `ensure_cached` short-circuits at
:35-36 and never downloads. The pack must verify the pre-staged hashes itself;
`ensure_cached` will not.

## 3. C39 fallback audit (`CAUSAL-RELAY-16`)

Verified against `bench/causal_relay_16_report.json` on disk: SHA-256
`b51a0ab4f39e459f163f916f2c5765177e6735b2abc3a33216828165926c0a9d` (34,230 B),
`run_signature` `b6056ffc7733aad0`, `runtime_seconds` 1143.26 — all match the
brief. Runner `bench/run_causal_relay16_qs_midlayers.py` (docstring :2 "C39")
writes `bench/causal_relay_16_report.json` (:516-517) +
`assets/causal_relay_16_qs_midlayers.png` (:488,:513; 122,318 B on disk).

**Actual C39 producer chain (longer than the brief's abbreviated chain; equal in producer/cache count to C44 — 4 producer commands + runner, 4 main `.npz` caches):**

| # | Command | Output | Size (author cache) |
|---|---|---|---|
| C1 | `python3 bench/run_causal_relay06_residual_stitch.py --extract-qwen-only` | `causal_relay_06_cache/qwen_neutral_L24.npz` (not consumed by extract16; needed by C2's Phase B) | 5,835,258 B |
| C2 | `python3 bench/run_causal_relay06_residual_stitch.py --extract-smollm2-only` | `causal_relay_06_cache/w_ctx_maps.npz` (+ `w_ctx_meta.json` 4,564 B) — `extract_smollm2_and_fit_wctx()` (`run_causal_relay06…:198,306,729-730`) | 16,532,654 B |
| C3 | `python3 bench/extract_causal_relay11_prefix.py` | `causal_relay_11_cache/qwen_blind_prefix.npz` (`:244`) + `meta.json` (`:318`) | 13,392,423 B (+6,244 B) |
| C4 | `python3 bench/extract_causal_relay16_neutral_maps.py` | `causal_relay_16_cache/w_ctx_qs_mid_maps.npz` (`:186`) + `meta.json` (`:194`) | 7,684,809 B (+2,526 B) |
| C5 | `python3 bench/run_causal_relay16_qs_midlayers.py` | `causal_relay_16_report.json` + `assets/causal_relay_16_qs_midlayers.png` (temp checkout only) | 34,230 B / 122,318 B |

Dependency corrections vs the brief: `extract_causal_relay16_neutral_maps.py`
does **not** consume `qwen_blind_prefix.npz` — it streams Qwen L1–L18 itself
(:144-166) and forwards SmolLM2 via `ensure_cached` (:126-127). The
`qwen_blind_prefix.npz` dependency is in the **runner**:
`run_causal_relay16…:312` calls `load_common_assets()`
(`run_causal_relay11_blind_prefix.py:734-764`), which loads
`PREFIX_CACHE_NPZ` (:111,:749) and `PREFIX_META_JSON` (:112,:739), plus
`WCTX_MAPS_NPZ` from run06 (`:748`; imported :107) — hence C2 — plus
`build_leak_free_w_lex_v5(v2, oot)` (:747), which reads the same
`BRIDGE_CACHE_DIR` files (`run_causal_relay03.py:92,99-101`). So C39 needs
the bridge files, `QWEN_DIR` pre-stage, and `ensure_cached` neutralization
exactly as C44 does — equal exposure, equal count (4 producer commands + runner, 4 main `.npz` caches; C2/C3 replace rather than add to C44's step-2/step-3 caches). Fallback therefore does
not reduce clean-room risk; it only changes claim identity (which the brief
forbids doing silently).

## 4. Decision-rule application

Rule (brief): use C44 if every producer runs from pinned files in the isolated
temp dir; fall back to C39 only if a C44 prerequisite provably cannot be
regenerated clean-room. Audit outcome: **GO C44** — every C44 input is either
in-repo/hash-asserted, pinned by SHA+size+immutable URL in
`repro/baseline_v5_metrics.json`, or generatable by a pinned producer
(`repro/bootstrap_cache.py`); the single unpinned path (`ensure_cached`) is
pack-neutralizable; no extractor is nondeterministic beyond tolerated
floating-point variation. Binding pack conditions: (1) `TMPDIR=<tmp_root>`
exported for all steps; (2) Qwen dir pre-staged + verified against
`run_causal_relay02.py:81-85` (no in-repo producer/assertion); (3) SmolLM2
pre-staged + verified, bridge files generated via `bootstrap_cache.py
--cache-dir <tmp_root>` with jko **and** stego siblings present; (4) producers
run in the §1 order (06 → 08 → 15 → 21) inside a temp checkout; (5) ~2.0 GB
temp-dir budget (Qwen ≈988 MB + SmolLM2 ≈271 MB + bridge ≈97 MB excl. GPT-2 +
`qwen_emb_f32.bin` ≈545 MB transient + caches ≈73 MB). If condition (2) or (3)
provably cannot be satisfied, stop and re-plan Tasks 2–4 — do not swap to C39.

## 5. Discrepancies vs brief

1. §1 step 2: bridge files are required by `run08 --extract`, but only at the
   final grad-check stage (`run_causal_relay08…:704` → `:182-184`), after
   `qwen_recv_bounds.npz` is written (:692). `--extract` also requires
   `qwen_neutral_L24.npz` (:610) — brief order (06 before 08) is mandatory.
2. §1 step 2 omits five further `--extract` side artifacts (§1 step 2 list).
3. `qwen_emb_f32.bin`: brief's 544 MB is exact by construction
   (544,538,624 B, `run_causal_relay08…:160`); it is created with
   `create_if_missing=True` by both extract (:567) and the C44 runner
   (`run_causal_relay21…:351`); absent from the 2026-12-28 author-cache listing, present at exactly 544,538,624 B on the 2026-12-29 recheck.
4. §2 (C39): `extract_causal_relay16…` does not depend on
   `qwen_blind_prefix.npz`; the runner does (via `load_common_assets()`),
   and also needs run06 Phase B (`w_ctx_maps.npz`) + bridge files — producer
   of the blind prefix is `bench/extract_causal_relay11_prefix.py:244`.
5. No C44/C39 producer or runner calls `verify_pins()`; SmolLM2 has no
   in-code hash assertion anywhere in the chain (§1.1, §2).
6. `ensure_cached` cache-dir default escapes `TMPDIR` to a hardcoded
   author path when the env var is unset (jko `full_30layer…:25-28`) — the
   pack must export `TMPDIR`, not merely "pre-stage".
7. `repro/bootstrap_cache.py` also needs the `neuralese-stego-sspj` sibling
   (`:150-154`), beyond the jko sources named in the baseline manifest's
   `produced_by` strings.
8. All other brief values verified verbatim: `TMP_ROOT` definition,
   `QWEN_RECV_NPZ`, runner loads (`c21`/`c15`/`qz`), C39 report SHA-256 /
   sig / runtime, bridge `produced_by` provenance.
