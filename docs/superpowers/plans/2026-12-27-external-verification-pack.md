# External Verification Pack — C44 Clean-Room Reproduction + NTP Interop Readiness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship a self-contained, draft-only external verification pack: (1) a pinned clean-room reproduction pack for flagship claim C44 (`CAUSAL-RELAY-21`) that an outsider can run from a fresh checkout without touching author caches, and (2) a frozen NTP v0.1–v0.4 conformance-vector corpus plus a deterministic differential fuzz harness and a draft independent-implementer call — while keeping every evidence counter at zero.

**Architecture:** New files live under `repro/c44/` (manifest + runner) and `bench/` (offline validators/tests, NTP vectors/fuzz). The pack never imports or truncates the author's `$TMPDIR/causal_relay_*` caches: the runner creates an isolated temp checkout + temp `TMPDIR`, pre-stages pinned Hugging Face files by SHA-256, regenerates each prerequisite cache with its original extractor command, runs the C44 runner there, and compares metrics (not file bytes) against the manifest. NTP work freezes the already-published spec vectors into one JSON corpus consumed by a version-dispatched checker and a seeded fuzzer; no sibling repo is modified.

**Tech Stack:** Python 3.12+, standard library, NumPy 2.5.5, Pillow 13.0.0 (only inside the C44 runner's existing chart code), `unittest`. No pytest, no new dependencies, no downloads beyond the two pinned HF files the existing extractors already require.

**Spec:** `docs/superpowers/specs/2026-12-27-next-big-science-design.md` (Track B, §5 B1–B3)

## Global Constraints

- Preserve Baseline 2026 `v5.0.0`, all existing measurements, reports, figures, artifacts, hashes, claims, and audit snapshots. In particular do **not** overwrite `bench/causal_relay_21_report.json` (SHA-256 `090c7d942cde61318cea90b07056208067d7c42983ba19904f527a3b792cd483`) or `assets/causal_relay_21_sq_depth_restoration.png` (`3495b7c33bd55c4a20fa7d22bb6532eacae59b963544e37adc75454cdc76548b`); the clean-room run happens in a temp checkout.
- Do not edit `CLAIMS.md` or add/change any claim row. External independent reproductions = 0, external expert reviews = 0, security audits = 0, Phase 0 remains incomplete. C39–C47 remain `internal_self_reported`; publishing this pack and running it ourselves changes none of that. An internal rerun is labelled `internal_rerun_only`, never "external reproduction".
- Do not modify or stage active C50/C51 (Pythia/C48b) or C15 synthetic/residual files, the untracked spec `docs/superpowers/specs/2026-12-27-next-big-science-design.md`, or the Track A plan. Stage explicit paths only; never `git add -A` / `git add .`. Do not modify sibling repos `../jko-neuralese` (HEAD `83b9416650e1b02816496b8c913aa9ac88a91d00`, untracked Pythia files) or `../neuralese-sdk` (HEAD `9e7152227d3e9853cf91ab1bfdff01fe100ec78a`, dirty worktree) — read/clone pins only.
- Public calls are **drafts only**: prepare issue/README text under `docs/research/` for owner review; do not post issues, comments, or calls externally without final owner approval.
- Cached `.npz` files are not byte-stable (zip timestamps), and the C44 report embeds `generated_at`/`runtime_seconds` and has no `source_commit`/`artifacts`/`limits` fields. Therefore gate on pinned script/split/model hashes + regenerated-array digests + metric tolerances — never on report/cache file SHA-256 equality.
- Run offline tests with `python3 -m unittest ... -v` (or direct script form where the repo's existing tests use it). Do not use pytest. Read actual CI logs before claiming CI success; fetch/rebase before pushing while preserving unrelated dirty files.

## Review Focus

- **Stale or wrong pin:** a manifest hash/revision that disagrees with the file on disk, the split canonical SHA in `bench/splits/SHA256SUMS`, or the C44 runner signature must fail closed. Tested in Tasks 1–2.
- **Clean-room contamination:** the runner must refuse to run against the author checkout or author `$TMPDIR` caches, and must never read/write `causal_relay_{02,06,08,15,21}_cache` outside its isolated temp dir. Tested in Task 3.
- **Tolerance gaming / mislabelling:** verdict logic must require all of H1–H4 `supported` flags to match plus mean-within-tolerance; an internal rerun must be downgradable to `partial`/`did_not_reproduce` and can never emit `external_reproduced`. Tested in Tasks 2–3.
- **Missing prerequisite silently skipped:** every cache producer command in the chain must appear in the manifest and be executed or explicitly failed; a missing extractor output aborts before the runner starts. Tested in Tasks 1 and 3.
- **NTP vector drift / silent skip:** if `../neuralese-sdk` Python modules are absent, vector generation/checking must fail loudly (non-zero exit), never report "skipped = pass". Tested in Tasks 5–6.
- **Fuzz nondeterminism or hidden divergence:** same seed ⇒ identical case list and counts; every divergence is categorized or the run FAILs. Tested in Task 6.

---

## File Map

- Create: `repro/c44/manifest.json`, `repro/run_c44_cleanroom.py`
- Create: `bench/verify_c44_pack.py`, `bench/test_verify_c44_pack.py`, `bench/test_run_c44_cleanroom.py`
- Create: `docs/research/C44_CLEANROOM_REPRO.md`, `docs/research/C39_FALLBACK_AUDIT.md`, `docs/research/NTP_INTEROP_CALL_DRAFT.md`
- Create: `bench/ntp_conformance_vectors.json`, `bench/ntp_vectors.py`, `bench/test_ntp_vectors.py`, `bench/ntp_fuzz.py`, `bench/test_ntp_fuzz.py`
- Modify: `.github/ISSUE_TEMPLATE/reproducibility_report.yml` (add `C42`/`C43`/`C44` options), `REPRO.md` (one pack pointer section), `bench/prereg/DRAFT-NTP-INTEROP.md` (status line only), `.github/workflows/evidence.yml` (new offline test steps)

### Task 1: C44 prerequisite audit and C39 fallback decision

**Files:**
- Create: `docs/research/C39_FALLBACK_AUDIT.md`
- Test: none (read-only audit; its facts are frozen by Task 2 tests)

**Interfaces:**
- Consumes: `bench/run_causal_relay21_sq_depth_restoration.py`, `bench/extract_causal_relay21_sq_l12_maps.py`, `bench/extract_causal_relay15_neutral_maps.py`, `bench/run_causal_relay06_residual_stitch.py`, `bench/run_causal_relay08_reverse_w2s.py`, `repro/baseline_v5_metrics.json`, `bench/splits/SHA256SUMS`, sibling `../jko-neuralese` at `83b9416`.
- Produces: a written producer chain in `C39_FALLBACK_AUDIT.md` §1 with, per artifact, exact command + output path + size; and a go/no-go line for C44 vs C39 fallback.

- [ ] **Step 1: Trace and record the C44 producer chain**

Record and verify against source (do not guess): runner loads `c21` (`causal_relay_21_cache/sq_l12_prefix_and_maps.npz`), `c15` (`causal_relay_15_cache/w_ctx_rev_mid_maps.npz`), `qz` (`qwen_recv_bounds.npz`, constant `QWEN_RECV_NPZ` in `run_causal_relay08_reverse_w2s.py`); `TMP_ROOT = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())`. Producers, in order:
1. `python3 bench/run_causal_relay06_residual_stitch.py --extract-qwen-only` → `causal_relay_06_cache/qwen_neutral_L24.npz` (pinned Qwen dir `QWEN_DIR`).
2. `python3 bench/run_causal_relay08_reverse_w2s.py --extract` → `causal_relay_08_cache/qwen_recv_bounds.npz` (+ `qwen_emb_f32.bin` 544 MB created by `load_qwen_emb_f32_mmap(create_if_missing=True)`); note its `BRIDGE_CACHE_DIR` (`$TMPDIR/cross_family_safetensors_v2`: `matched3_16384.json`, `qwen25_05b_emb_16384.npy`, `smollm2_135m_emb_16384.npy`) inputs and record how they are produced (`repro/bootstrap_cache.py` per `repro/baseline_v5_metrics.json` `pinned_inputs[].produced_by`).
3. `python3 bench/extract_causal_relay15_neutral_maps.py` → `causal_relay_15_cache/w_ctx_rev_mid_maps.npz` (consumes `qwen_neutral_L24.npz`).
4. `python3 bench/extract_causal_relay21_sq_l12_maps.py` → `causal_relay_21_cache/sq_l12_prefix_and_maps.npz` (consumes `qwen_neutral_L24.npz`).
5. `python3 bench/run_causal_relay21_sq_depth_restoration.py --check-grads`, then without flags → `bench/causal_relay_21_report.json` + `assets/causal_relay_21_sq_depth_restoration.png` in the *temp checkout only*.

Also record the four sibling helpers imported via `JKO_PY` (`full_30layer_latent_cot_benchmark.py` incl. unpinned `ensure_cached` → `resolve/main` download risk for SmolLM2; `train_cross_family_safetensors_bridge.py`, `train_qwen_to_smollm2_30layer_relay.py`, `train_smollm2_30layer_latent_cot.py`) and the hub-local `bench/qwen25_streaming.py`. State the mitigation: the pack pre-stages/verifies pinned HF files itself (Task 3) so `ensure_cached` never downloads.

- [ ] **Step 2: Audit the C39 fallback**

For C39 (`CAUSAL-RELAY-16`, runner `bench/run_causal_relay16_qs_midlayers.py`, report `bench/causal_relay_16_report.json` SHA-256 `b51a0ab4f39e459f163f916f2c5765177e6735b2abc3a33216828165926c0a9d`, sig `b6056ffc7733aad0`, runtime `1143.26s`): record its producer chain (`bench/extract_causal_relay16_neutral_maps.py` → `w_ctx_qs_mid_maps.npz`; depends on `qwen_blind_prefix.npz`) and the decision rule: **use C44 if every producer above runs from pinned files in the isolated temp dir; fall back to C39 (same pack shape, its manifest values) only if a C44 prerequisite provably cannot be regenerated clean-room (missing/unpinned input, nondeterministic extractor).** Write the decision + reasons at the top of `C39_FALLBACK_AUDIT.md`. If C39 is chosen, stop and re-plan Tasks 2–4 values — do not silently swap claim identity.

- [ ] **Step 3: Commit**

```bash
git add docs/research/C39_FALLBACK_AUDIT.md
git commit -m "docs(repro): audit C44 clean-room chain and C39 fallback"
```

### Task 2: Frozen C44 manifest and offline pack validator

**Files:**
- Create: `repro/c44/manifest.json`, `bench/verify_c44_pack.py`
- Test: `bench/test_verify_c44_pack.py`

**Interfaces:**
- Produces: `verify_pack(manifest: Mapping, *, hub_root: Path, report_path: Path | None = None) -> dict` returning `{"errors": [...], "warnings": [...], "verdict": "pass"|"fail"}` and CLI `main(argv=None) -> int` (exit 0 pass / 1 fail).
- Manifest schema (exact keys): `schema="neuralese.c44-cleanroom-manifest.v1"`, `claim="C44"`, `study_id="CAUSAL-RELAY-21"`, `run_signature`, `hub_ref` (full 40-hex commit the pack was frozen at), `jko_ref="83b9416650e1b02816496b8c913aa9ac88a91d00"`, `files[]` (`path`, `sha256`, `size` for runner/extractors/hub helpers/`bench/splits/{relay_contextual_audit_v2,relay_oot_paraphrase_v1,relay_neutral_align_v1}.json`), `splits{}` (canonical SHAs: v2 `9cf086557cd68b9eb46d9ae53fe980e686392d24dde53593547091cda8bc6bc0`, OOT `f1d3f54ed21469d3ba02a4a14d3c053c87a0f1c60d9e51993b84a6a60acf5a54`, neutral `884a52a97be06662bb435b9724ca2c59b45a555586ce97a45f4d9979c6fe8ab1`), `hf{}` (per model: `revision`, `files{logical: {url, sha256, size}}` — Qwen2.5-0.5B @ `060db6499f32faf8b98477b0a26969ef7d8b9987` with logical files `config.json`, `tokenizer.json`, `model.safetensors` pinned from `EXPECTED_QWEN_SHAS` in `bench/run_causal_relay02.py`; SmolLM2-135M @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` with file SHAs from `repro/baseline_v5_metrics.json` `pinned_inputs`. Record sizes by hashing/measuring the cached files during this task — never copied from prose), `expected{}` (below), `tolerances{}`, `producers[]` (ordered `{id, command, outputs[]}` from Task 1), `limits[]`, `runtime_reference_seconds=2577.05`.

Expected aggregates (from `bench/causal_relay_21_report.json`, `seed_t_ci95`): H1 mean `2.684169 [2.537794, 2.830544]`, H2 `0.344603 [0.177162, 0.512044]`, H3 `1.464513 [1.248774, 1.680251]`, H4 `6.868652 [6.561944, 7.175360]`; all `positive_seeds=5`; thresholds `{H1:1.0,H2:0.3,H3:0.5,H4:1.0}`; seeds `[24101..24105]`; plus `EXP_oot_S18_Q12_minus_Q20_dsym=-0.264362`, `EXP_oot_S18_Q12_minus_Q20_logp=-0.402178` listed under `known_limits` (negative OOT trade-off is a limit, not a failure). File pins: runner `d1ae8dbf…2081`, extractor21 `d972b0ef…5b3`, report `090c7d94…d483` (reference only — **not** gated), figure `3495b7c3…48b` (reference only).

Tolerances (freeze in manifest; derive from CI half-widths, do not widen after seeing a rerun): `abs_mean_tol = {"H1":0.30,"H2":0.20,"H3":0.30,"H4":0.40}` nats, plus CI-overlap requirement and exact `positive_seeds`/`supported` match. H2 sits only `+0.0446` above its `0.30` threshold — call this out in `limits`.

- [ ] **Step 1: Write failing validator tests**

```python
def test_good_fixture_passes(self): ...          # tiny temp hub + fixture report matching manifest
def test_wrong_runner_hash_fails(self): ...      # mutate one manifest sha256 -> errors mentions path
def test_split_sha_mismatch_fails(self): ...     # canonical sha != SHA256SUMS value
def test_h2_mean_outside_tolerance_fails(self): ...
def test_supported_flag_mismatch_fails(self): ...# H2 supported False -> fail even if mean within tol
def test_internal_label_never_external(self): ...# verdict dict evidence_class stays internal_self_reported
def test_missing_producer_fails(self): ...
```
Use `tempfile` fixtures only; no real model files, no network.

- [ ] **Step 2: Run tests, verify failure**

Run: `python3 -m unittest bench.test_verify_c44_pack -v` — Expected: FAIL (module/manifest absent).

- [ ] **Step 3: Implement manifest + validator**

`verify_pack` checks: every `files[]` entry exists with matching size+SHA-256; `splits` canonical SHAs equal both the manifest and `bench/splits/SHA256SUMS`; `hf` revisions equal `repro/baseline_v5_metrics.json` `hf_revisions`; `producers` ids are exactly the Task 1 chain in order; if `report_path` given: schema `causal-relay-audit/21.0`, `run_signature` matches, seeds/thresholds match, each H1–H4 mean within tolerance AND CI overlaps expected CI AND `positive_seeds`/`hypotheses[h].supported` match. Errors are strings naming the field; warnings never pass a fail. CLI: `python3 bench/verify_c44_pack.py --manifest repro/c44/manifest.json [--report <path>]`.

- [ ] **Step 4: Run tests + validator against the real tree**

```bash
python3 -m unittest bench.test_verify_c44_pack -v
python3 bench/verify_c44_pack.py --manifest repro/c44/manifest.json --report bench/causal_relay_21_report.json
```
Expected: tests PASS; validator PASS against the checked-in report (reference comparison only — this does not upgrade C44 evidence).

- [ ] **Step 5: Commit**

```bash
git add repro/c44/manifest.json bench/verify_c44_pack.py bench/test_verify_c44_pack.py
git commit -m "feat(repro): freeze C44 clean-room manifest and validator"
```

### Task 3: Isolated clean-room runner

**Files:**
- Create: `repro/run_c44_cleanroom.py`
- Test: `bench/test_run_c44_cleanroom.py`

**Interfaces:**
- Produces: `run_cleanroom(*, manifest_path: Path, work_root: Path, tmp_root: Path, jko_dir: Path, hub_root: Path | None = None, keep_workdir: bool = False, dry_run: bool = False, command_runner=...) -> dict` returning `{"verdict": "confirmed"|"partial"|"did_not_reproduce"|"blocked", "evidence_class": "internal_self_reported", "report_path": ..., "comparisons": {...}, "commands": [...]}` and CLI `main(argv=None) -> int` (`--manifest`, `--hub-root`, `--work-root`, `--tmp-root`, `--jko-dir`, `--keep`, `--dry-run`, `--json-out`). `hub_root` defaults to `manifest_path.parents[2]` (repo root for `repro/c44/manifest.json`); the temp checkout is materialized from `hub_root` at `hub_ref` via `git archive`.
- Injects `command_runner(argv, *, cwd, env, timeout) -> CompletedProcess`-compatible callable so tests never execute real extractors.
- Hard refusals: `work_root` inside the author hub checkout, `tmp_root` equal to (or a parent of) any existing `$TMPDIR/causal_relay_*_cache`, or a pre-existing non-empty `work_root` without `--keep` ⇒ `verdict="blocked"`, exit 2, nothing executed.

- [ ] **Step 1: Write failing runner tests (mocked execution)**

Inject a fake `command_runner` recording argv and fabricating outputs (empty `.npz` files, a fixture report JSON). Assert: (a) dry-run prints the exact ordered producer commands from the manifest and executes nothing; (b) refusal cases above return `blocked` and record zero commands; (c) happy path calls, in order: HF pre-stage verification, `python3 bench/run_causal_relay06_residual_stitch.py --extract-qwen-only`, `python3 bench/run_causal_relay08_reverse_w2s.py --extract`, `python3 bench/extract_causal_relay15_neutral_maps.py`, `python3 bench/extract_causal_relay21_sq_l12_maps.py`, runner `--check-grads`, full runner — each with `cwd=<temp checkout>` and env `TMPDIR=<tmp_root>`, `NEURALESE_JKO_DIR=<jko_dir>`; (d) verdict mapping: all within tolerance ⇒ `confirmed`, one H mean out ⇒ `partial`, any `supported` flag differs ⇒ `did_not_reproduce`; (e) `evidence_class` is always `internal_self_reported` regardless of verdict.

- [ ] **Step 2: Run tests, verify failure**

Run: `python3 -m unittest bench.test_run_c44_cleanroom -v` — Expected: FAIL (module absent).

- [ ] **Step 3: Implement runner**

Steps: validate pack (Task 2 validator, must pass) → `git worktree add`/plain copy of `hub_ref` into `work_root` (never the live checkout; `git archive <hub_ref>` is acceptable) + clone/checkout `jko_ref` at `jko_dir` (fail if dirty) → create isolated `tmp_root` layout mirroring `$TMPDIR` expectations (`qwen25_05b_safetensors_cache/`, `smollm2_safetensors_cache/`, `cross_family_safetensors_v2/`, `causal_relay_{06,08,15,21}_cache/`, `causal_relay_21_ckpt/`) → pre-stage pinned HF files into `tmp_root` cache dirs verifying SHA-256 from the manifest (download via manifest URLs only on first run; this is what neutralizes `ensure_cached`'s unpinned `resolve/main`) → run each producer command with timeouts, aborting on first non-zero with the log tail in the result JSON → run grad-check then full runner → load temp-checkout report → compare with Task 2 logic → write result JSON (`--json-out` or `<work_root>/c44_cleanroom_result.json`). Record per-cache array digests (SHA-256 over each array's name+shape+dtype+bytes in sorted order) in the result — these, not `.npz` file hashes, are the cross-run comparators. Delete `work_root` unless `--keep`.

- [ ] **Step 4: Run tests, then one real clean-room run (owner-timeboxed)**

```bash
python3 -m unittest bench.test_run_c44_cleanroom bench.test_verify_c44_pack -v
python3 repro/run_c44_cleanroom.py --manifest repro/c44/manifest.json --work-root "$TMPDIR/c44clean/work" --tmp-root "$TMPDIR/c44clean/tmp" --jko-dir "$TMPDIR/c44clean/jko-neuralese" --json-out "$TMPDIR/c44clean/result.json"
```
Expected: tests PASS; real run (reference runtime `2577.05s` for the runner alone; budget ~60–90 min total CPU, ~2 GB downloads first run) ends with a recorded verdict and array digests. **This is an internal rerun:** commit only code/tests/manifest/docs from this task; record the verdict in the Task 4 doc as internal evidence of pack correctness. If the real run FAILs or exceeds tolerance, keep the result JSON path + failure verbatim in the doc, set the pack status to `blocked`, and trigger the Task 1 fallback decision — do not widen tolerances.

- [ ] **Step 5: Commit**

```bash
git add repro/run_c44_cleanroom.py bench/test_run_c44_cleanroom.py
git commit -m "feat(repro): add isolated C44 clean-room runner"
```

### Task 4: Outsider-facing pack documentation and report intake

**Files:**
- Create: `docs/research/C44_CLEANROOM_REPRO.md`
- Modify: `.github/ISSUE_TEMPLATE/reproducibility_report.yml`, `REPRO.md`

**Interfaces:**
- `C44_CLEANROOM_REPRO.md` sections (exact): title + evidence banner (`internal_self_reported`, external = 0); claim summary (C44, sig `d2004253ad8908f2`, seeds, thresholds); prerequisites (Python 3.12+, NumPy 2.5.5/Pillow 13.0.0 per `repro/requirements.txt`, sibling `jko-neuralese` @ `83b9416`, ~2 GB first-run downloads, ~60–90 min CPU, disk); one-command run (Task 3 CLI); expected results table (H1–H4 means/CIs/tolerances from Task 2); known limits (single model pair, 64 v2 + 24 OOT items, white-box access, narrow H2 margin, negative OOT deltas `-0.264`/`-0.402`, report has no `source_commit` field); artifact manifest pointer (`repro/c44/manifest.json`) + array-digest explanation; how to file a report; explicit statement that a maintainer rerun does not count as external.

- [ ] **Step 1: Write the doc from the frozen manifest (values copied from `repro/c44/manifest.json`, never retyped from memory)**

Include the Task 3 internal-run verdict block verbatim (or `blocked: <reason>` if Task 3 Step 4 failed). Add the report-template fields an outsider must supply: repo refs, environment, exact commands, claimed-vs-observed per H1–H4, `run_signature`, result JSON link, deviations, runtime/network.

- [ ] **Step 2: Wire intake**

In `.github/ISSUE_TEMPLATE/reproducibility_report.yml` add dropdown options `C42 — CAUSAL-RELAY-19 depth restoration`, `C43 — CAUSAL-RELAY-20 regularized L12`, `C44 — CAUSAL-RELAY-21 cross-family depth restoration (clean-room pack)` immediately before `Other / not listed` (fixes the current C41 cliff for the pack's claim). In `REPRO.md` add one short subsection under the C16–C51 call pointing to `docs/research/C44_CLEANROOM_REPRO.md` — no editing of existing signature-map bullets.

- [ ] **Step 3: Verify, commit**

```bash
python3 -m unittest bench.test_verify_c44_pack bench.test_run_c44_cleanroom -v
python3 bench/verify_c44_pack.py --manifest repro/c44/manifest.json --report bench/causal_relay_21_report.json
git diff --check
```
Expected: PASS; `git diff --name-only` shows only the three doc/template paths for this task.

```bash
git add docs/research/C44_CLEANROOM_REPRO.md .github/ISSUE_TEMPLATE/reproducibility_report.yml REPRO.md
git commit -m "docs(repro): publish C44 clean-room instructions and intake"
```

### Task 5: Frozen NTP v0.1–v0.4 conformance vectors

**Files:**
- Create: `bench/ntp_conformance_vectors.json`, `bench/ntp_vectors.py`
- Test: `bench/test_ntp_vectors.py`

**Interfaces:**
- Produces: `build_vector_corpus(sdk_python: Path) -> dict`, `load_corpus(path: Path) -> dict`, `check_corpus(corpus: Mapping, sdk_python: Path) -> dict` (`{"positive_pass": n, "negative_rejected": n, "failures": [...]}`), CLI `main(argv=None) -> int` with `--sdk-python` (default sibling `../neuralese-sdk/python`), `--out`, `--check`.
- Corpus JSON schema: `{"schema":"neuralese.ntp-conformance.v1","sdk_ref":"9e7152227d3e9853cf91ab1bfdff01fe100ec78a","specs":{v01..v04: {"file","sha256"}},"vectors":[{"id","version":"v0.1"|"v0.2"|"v0.3"|"v0.4","kind":"positive"|"negative","frame_hex","expected":"accept"|"reject","category","notes"}]}`.

Vector content (freeze from published specs + `bench/test_ntp_conformance.py`, do not invent new crypto): v0.1 positive `SPEC_V01_HEX` + 6 negatives (`tamper_1bit`, `nan_payload_signed`, `inf_payload_signed`, `reserved_flag_signed`, `missing_mera_flag_signed`, `reserved_witness_signed`); v0.2 positive `SPEC_V02_SEQ1_HEX` + negatives (`tamper_1bit`, `wrong_kid_signed`, `wrong_basis_signed`, `nan_payload_signed`, `zero_seq_signed`, `replay_duplicate_seq1` — replay entries carry `"stateful": true` and are checked against a fresh-window-then-replay sequence, see Step 3); v0.3 positive `SPEC_V03_SEQ1_HEX` + 12 negatives from `run_unit_conformance()` (`tamper_header_1bit`, `tamper_ciphertext_1bit`, `tamper_tag_1bit`, `wrong_kid_signed`, `wrong_basis_signed`, `zero_seq_signed`, `reserved_flag_signed`, `missing_mera_flag_signed`, `reserved_witness_signed`, `nan_payload_signed`, `inf_payload_signed`, `chsh_policy_violation_signed`) + `replay_duplicate_seq1` (stateful, 13 negative checks total); v0.4 positive epoch0/seq1 C2S frame `4e545032051fa2c6…58a32c` (full hex from `NTP-v0.4.md` §4, inputs RFC 7748 §6.1 scalars, nonces `0x11*32`/`0x22*32`, PSK `NTPv0.4-Bench-PSK`) + negatives: `reflection_s2c_as_c2s`, `replay_duplicate`, `old_epoch_after_rotate`, `tamper_ciphertext_1bit`, `low_order_peer_pubkey` (handshake-level, `"kind":"negative","level":"handshake"`), `wrong_psk_confirm`. Record spec file SHA-256s for `NTP.md`, `NTP-v0.2.md`, `NTP-v0.3.md`, `NTP-v0.4.md` at build time.

- [ ] **Step 1: Write failing vector tests**

Assert corpus counts per version, every `frame_hex` decodes to 52 B (v0.1) / 76 B (v0.2–v0.4), positive hexes string-equal the `SPEC_*_HEX` constants and the v0.4 spec vector, `check_corpus` against the real sibling SDK passes 100%, and `check_corpus` with a nonexistent `--sdk-python` raises `FileNotFoundError` (never returns pass). Assert the checked-in JSON equals `build_vector_corpus(...)` canonical content (regeneration is deterministic).

- [ ] **Step 2: Run tests, verify failure**

Run: `python3 -m unittest bench.test_ntp_vectors -v` — Expected: FAIL (module/corpus absent).

- [ ] **Step 3: Implement generator + checker**

Import reference implementations from `sdk_python` (`neuralese_sdk.ntp2`, `.ntp02`, `.ntp03`, `.ntp04`, `.x25519`); if import fails, exit non-zero with the ImportError — no skip path. Reuse the exact mutation recipes from `bench/test_ntp_conformance.py` (`resign_v01/v02`, `craft_v03`, replay via fresh `Ntp02ReplayWindow`/session state) so negatives are byte-identical to the existing conformance runner's. For v0.4 use `Ntp04Session.from_handshake("client"/"server", ...)` with the spec scalars; reflection = server-direction frame fed to server `verify_and_unpack`; old-epoch = frame packed before `rotate()` verified after. `check_corpus` dispatches on `version`, verifying positives unpack and negatives raise `ValueError`.

- [ ] **Step 4: Generate corpus and verify**

```bash
python3 bench/ntp_vectors.py --out bench/ntp_conformance_vectors.json
python3 bench/ntp_vectors.py --check bench/ntp_conformance_vectors.json
python3 -m unittest bench.test_ntp_vectors -v
```
Expected: generation PASS, check reports 4/4 positives accepted and all negatives rejected, tests PASS. Also run the pre-existing `python3 bench/test_ntp_conformance.py` unchanged to confirm no regression (it is not modified by this plan).

- [ ] **Step 5: Commit**

```bash
git add bench/ntp_conformance_vectors.json bench/ntp_vectors.py bench/test_ntp_vectors.py
git commit -m "feat(ntp): freeze v0.1-v0.4 conformance vector corpus"
```

### Task 6: Deterministic differential fuzz harness, draft call, and CI wiring

**Files:**
- Create: `bench/ntp_fuzz.py`, `bench/test_ntp_fuzz.py`, `docs/research/NTP_INTEROP_CALL_DRAFT.md`
- Modify: `bench/prereg/DRAFT-NTP-INTEROP.md` (status line only), `.github/workflows/evidence.yml`

**Interfaces:**
- Produces: `generate_cases(*, seed: int = 20261227, n: int = 10000) -> list[dict]`, `run_differential(cases, *, verify_a, verify_b) -> dict`, CLI `main(argv=None) -> int` (`--seed`, `--n`, `--vectors`, `--json-out`). Case: `{"id","version","category","frame_hex","expected"}` with categories exactly `{truncation, random_bytes, bitflip, header_mutation, replay, reflection}` (reflection only v0.4; replay cases carry a two-step sequence).
- Independent-implementation contract (documented in the draft call): a candidate executable `candidate_verify(version, frame_hex) -> {"accept": bool}` on stdin/stdout JSON lines, or an importable module exposing `verify(version: str, frame: bytes) -> bool`. The harness compares candidate vs reference-SDK oracle; with no candidate, `--n` cases are still generated/classified against the oracle alone and reported as `readiness_only` (never as independent interop).

- [ ] **Step 1: Write failing fuzz tests**

Assert: `generate_cases(seed=20261227, n=200)` is identical across two calls and differs for `seed=20261228`; category counts sum to `n` and every category is non-empty at `n=10000` defaults (sample-check at `n=2000` in-test for speed); all frames hex-decode and replay/reflection cases are well-formed per version; `run_differential` with oracle-vs-oracle yields `unexplained=0`; a deliberately corrupted `verify_b` stub yields categorized divergences and `verdict="fail"`; missing SDK ⇒ `FileNotFoundError`.

- [ ] **Step 2: Run tests, verify failure**

Run: `python3 -m unittest bench.test_ntp_fuzz -v` — Expected: FAIL (module absent).

- [ ] **Step 3: Implement harness**

Generation: `random.Random(seed)` only (no wall-clock/os entropy); start from Task 5 positive frames per version, then apply seeded mutations per category (truncate to seeded length `0..len-1`; random bytes of correct length; single/multi bitflips at seeded offsets; header field mutations — version byte, flags, kid/session, seq=0, witness reserved bit; replay = `[valid, valid]` sequence; reflection = v0.4 S2C frame presented to C2S verifier). Oracle = sibling SDK verify functions (fresh replay window/session per sequence). `run_differential` records `{case_id, category, oracle, candidate, verdict}` per divergence; any `unexplained` divergence (candidate ≠ oracle without a recorded category explanation) ⇒ `verdict="fail"`, exit 1. Output JSON includes `schema="neuralese.ntp-fuzz.v1"`, seed, `n`, per-category counts, `unexplained`, and `mode: "readiness_only"|"differential"`.

- [ ] **Step 4: Draft call + prereg status + CI**

`NTP_INTEROP_CALL_DRAFT.md` (DRAFT banner, owner-approval gate verbatim): goal (independent impl of v0.1–v0.4 from specs alone), independence criterion (implementer must not have authored/modified reference SDK for tested versions; agent-written must be disclosed as such — matching `DRAFT-NTP-INTEROP.md`), frozen artifacts (spec paths+SHA-256s, `bench/ntp_conformance_vectors.json`, fuzz CLI contract above), success criteria (100% positives, 100% negatives, 0 unexplained on frozen fuzz corpus, ≥1 end-to-end interop), reporting template (impl repo/commit, language/deps, per-version table, divergences), and non-claims (not a security audit, no "NTP v1.0", unaudited v0.4 limits from `NTP-v0.4.md` §6). Update `bench/prereg/DRAFT-NTP-INTEROP.md` status to `vector corpus + fuzz harness frozen (readiness); independent implementer sought; not frozen as study` — no hypothesis edits. Add CI steps to `.github/workflows/evidence.yml` after the signature-doc tests:
```yaml
      - name: Run C44 pack validator tests
        run: python3 -m unittest bench.test_verify_c44_pack bench.test_run_c44_cleanroom -v
      - name: Run NTP vector and fuzz tests
        run: python3 -m unittest bench.test_ntp_vectors bench.test_ntp_fuzz -v
```
(Heavy clean-room run is never added to CI; evidence.yml stays offline/fast.)

- [ ] **Step 5: Full local verification**

```bash
python3 -m unittest bench.test_verify_c44_pack bench.test_run_c44_cleanroom bench.test_ntp_vectors bench.test_ntp_fuzz -v
python3 bench/ntp_vectors.py --check bench/ntp_conformance_vectors.json
python3 bench/ntp_fuzz.py --n 2000 --json-out /tmp/ntp_fuzz_smoke.json
python3 bench/verify_c44_pack.py --manifest repro/c44/manifest.json --report bench/causal_relay_21_report.json
```
Expected: all tests PASS, vector check PASS, fuzz smoke `unexplained=0, mode=readiness_only`, pack validator PASS.

- [ ] **Step 6: Commit explicit paths**

```bash
git add bench/ntp_fuzz.py bench/test_ntp_fuzz.py docs/research/NTP_INTEROP_CALL_DRAFT.md bench/prereg/DRAFT-NTP-INTEROP.md .github/workflows/evidence.yml
git commit -m "feat(ntp): add deterministic differential fuzz harness and draft interop call"
```

## Completion Handoff

Do not post the NTP call, the reproduction call, or any issue from this plan alone. After owner approval, fetch/rebase while preserving unrelated dirty files (C15/C50/C51 workstreams untouched), push only the commits containing the explicit paths above, read the actual Evidence CI logs, and report failures/skips verbatim. Closing state must read: external independent reproductions = 0, expert review = 0, security audit = 0, Phase 0 incomplete, C44 still `internal_self_reported` — this pack makes external verification *possible*; it is not itself external verification.
