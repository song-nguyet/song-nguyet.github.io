# Phase 1 Checklist — From Freeze to Checkable

**Snapshot:** 2027-01-01 · **Tracking project:** [Neuralese Hub — Verification & Roadmap #3](https://github.com/users/song-nguyet/projects/3) · **Current status:** [STATUS.md](../STATUS.md)

Use this checklist to execute the 2027 roadmap without widening scope. If more than half of the Phase 1 exit criteria are missed at the end of the phase, shrink to the single most important item: external reproducibility.

## 0. Repo hygiene and truthful status (ongoing)

- [x] Sync local `main` with `origin/main` and move orphan untracked files out of the checkout.
- [x] Publish a single status page: [STATUS.md](../STATUS.md).
- [x] Add `bench/test_status_consistency.py` and run it in the Evidence Integrity Gate workflow.
- [x] Record project work items in project #3 (`#51`–`#55`; `#55` closed).
- [x] Add comprehensive audit runner `bench/full_audit.py` and run it (12/12 checks passed).
- [x] Add `bench/test_claims_structure.py` (unique contiguous Cxx IDs, status labels, non-empty Evidence lines).
- [x] Schedule automatic comprehensive audit every 24 hours via `.github/workflows/full-audit.yml`.
- [ ] Keep `STATUS.md` updated whenever a claim, pilot, or pre-registration changes state.
- [ ] Run the internal audit before every release or evidence-changing push:

```bash
make audit
# or directly:
python3 bench/full_audit.py --root .
# or the fast subset:
python3 bench/verify_evidence.py --root .
python3 bench/test_status_consistency.py -v
```

- [ ] Keep development-only pilots labelled `development_only` / `confirmatory_claim: false`.
- [ ] Do not add a new Decalogy layer or v6 rename before the evidence gate.

## 1. External reproduction pack — issue [#51](https://github.com/song-nguyet/song-nguyet.github.io/issues/51)

- [x] List the headline claims and the exact one-command rerun path for each (see `REPRO.md`).
- [x] Add a report-draft helper: `python3 repro/external_report.py .repro/repro_report.json --out repro_draft.md`.
- [x] Update the reproduction-report issue template through C54–C56.
- [x] Verify the rerun path from a fresh clone / clean CPU environment: GitHub Actions `Repro` workflow passed on `ubuntu-latest` (latest green run on `eb90b1e`, 2027-01-01; `make repro` C01–C04).
- [x] Publish a clear independent-rerun challenge and link the reproduction-report template (Issue #2 + `repro/external_report.py` helper).
- [ ] Recruit at least 3 independent reruns; record both passes and failures in the `CLAIMS.md` external ledger.
- [ ] Mark the first verified external reproduction in `STATUS.md` and remove the zero claim honestly.

**Done when:** ≥3 external reproduction reports exist and the ledger reflects their verdicts.

## 2. NeuraleseBench v2 — issue [#52](https://github.com/song-nguyet/song-nguyet.github.io/issues/52)

- [x] Freeze the JSON result schema and task-card format before new tuning (`bench/result.schema.json`, T01–T06 cards).
- [x] Require model, revision, seeds, compute, environment, limitations, and self-reported flag in every result (schema + task-card docs; remain strict on PR review).
- [x] Add the first three baselines: raw transfer, linear Procrustes, and text chain-of-thought relay (`bench/baselines.md` + B0 diagnostic).
- [x] Define the model matrix target: ≥8 open models across ≥4 families (`bench/README.md`, T06 matrix).
- [x] Require multi-seed results with 95% confidence intervals and pre-registered held-out splits.
- [x] Publish fidelity at matched compute, firewall retention, bandwidth, and covert survival separately; keep composite score secondary.
- [ ] Accept and label at least 1 external leaderboard submission.

**Done when:** Bench v2 is live with ≥8 models, ≥5 baselines, and ≥1 external submission.

## 3. NTP v0.1 RFC — issue [#53](https://github.com/song-nguyet/song-nguyet.github.io/issues/53)

- [x] Turn the frame drafts into a versioned NTP v0.1 RFC-style specification (`NTP.md`: layout, flags, witness, verification order, security caveats, open issues).
  - version, model id + revision, dtype/shape, basis hash, nonce, auth tag, TTL, capability flags;
  - security considerations and failure cases.
- [x] Publish test vectors (`NTP.md` §8 + `bench/ntp_conformance_vectors.json`).
- [x] Write a conformance-suite plan for two implementations (Rust + Python; `bench/test_ntp_conformance.py`, `NTP.md` §10).
- [x] Open a public comment/challenge thread ([Issue #1](https://github.com/song-nguyet/song-nguyet.github.io/issues/1)).
- [x] Record supporting results in `CLAIMS.md` rather than only in README prose (C22).

**Done when:** NTP v0.1 RFC + test vectors + conformance suite are public and linked from the hub.

## 4. Packaging and flagship paper — issue [#54](https://github.com/song-nguyet/song-nguyet.github.io/issues/54)

- [ ] Prepare the `neuralese-sdk` package/wheel (name `neuralese-sdk`; do not collide with unrelated PyPI `neuralese`).
- [x] Verify GitHub Release v4.2.0 wheel + sdist install in clean virtualenvs (see [SDK_RELEASE_VERIFICATION.md](SDK_RELEASE_VERIFICATION.md)).
- [x] Verify local wheel build from SDK `main` still imports NTP v0.5 / interop / translator helpers.
- [x] Migrate deprecated setuptools license metadata in `neuralese-sdk` (`3bfdd6d`).
- [x] Bump SDK package/Cargo version to `4.3.0` for post-v4.2.0 features (`a8b428a`).
- [x] Publish GitHub Release `v4.3.0` with wheel/sdist/CLI/PDF assets and verify clean-venv wheel install (`e078498b…`).
- [ ] Publish to PyPI via owner trusted publisher and test `pip install neuralese-sdk==4.3.0` from PyPI.
- [x] Assemble the flagship empirical paper / arXiv bundle using only claims already in `CLAIMS.md` (workflow artifact run `53097104141` verified: PDF + self-contained tar).
- [x] Add automated arXiv bundle consistency check (`paper/check_bundle.py`: figures, builder, claim range).
- [x] Fix arXiv bundle to self-contained root layout (`paper/build_arxiv_bundle.py`: rewritten `assets/` paths, standalone compile verified in workflow).
- [x] Prepare arXiv metadata and pre-upload checklist in `paper/ARXIV_SUBMISSION.md`.
- [x] Check every headline number has a ledger row, seed, artifact/hash, and limitation (automated claim-citation, claim-structure, evidence-hash and paper-bundle checks).
- [ ] Complete the arXiv #1 submission checklist.

**Done when:** package installs cleanly from a clean environment and the paper bundle passes an evidence/claims audit.

## 5. Weekly execution order

| Week | Focus | Proof of progress |
| :--- | :--- | :--- |
| Week 1 | Repo hygiene, STATUS, external reproduction pack skeleton | Clean audit + checklist + rerun instructions |
| Week 2 | NeuraleseBench v2 schema and first baselines | Schema committed + 3 baseline rows |
| Week 3 | NTP v0.1 RFC draft and test-vector plan | RFC draft + public comment thread |
| Week 4 | Packaging spike, arXiv #1 evidence pass, recruit reruns | Clean install log + paper claim audit + ≥1 external rerun started |

## 6. Phase 1 exit criteria (from ROADMAP.md)

- [ ] ≥3 independent reproductions recorded.
- [ ] NeuraleseBench v2 live with ≥8 models and ≥5 baselines.
- [ ] `neuralese-sdk` installable from a clean environment.
- [ ] NTP v0.1 RFC + conformance suite published.
- [ ] arXiv #1 posted.
- [ ] ≥1 external leaderboard submission.

**Gate rule:** if more than half are missed, shrink the next phase to the single most important item — no new breadth, protect reproducibility.
