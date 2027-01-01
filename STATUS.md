# Neuralese Hub — Current Status

**Snapshot date:** 2027-01-01 · **Repo:** [`song-nguyet/song-nguyet.github.io`](https://github.com/song-nguyet/song-nguyet.github.io) · **Tracking project:** [Neuralese Hub — Verification & Roadmap #3](https://github.com/users/song-nguyet/projects/3)

This page is the single entry point for **what is frozen, what is measured internally, what is still a pilot, and what comes next**. The detailed evidence remains in [CLAIMS.md](CLAIMS.md), [MEASURED.md](MEASURED.md), and [`bench/STATE_OF_NEURALESE.md`](bench/STATE_OF_NEURALESE.md).

## Evidence at a glance

| Area | Scope | Current status | Source |
| :--- | :--- | :--- | :--- |
| **Baseline 2026 (`v5.0.0`)** | C01–C15 | Frozen; measured internally on small models and project-built tasks | [MEASURED.md](MEASURED.md) |
<<<<<<< HEAD
| **Post-freeze claims** | C16–C53 | `measured (internal)`, `demo`, or `formal model`; not independently reproduced | [CLAIMS.md](CLAIMS.md) |
| **CAUSAL-RELAY-31..33** | C54–C56 | Pre-registered and runner/extractor code committed; **results not yet claimed** | Commit `3eb26b5` |
| **Wave 5 pilots** | U1–U9 | 33 valid big-bet pilot envelopes, all `development_only` with `confirmatory_claim: false` | [bench/STATE_OF_NEURALESE.md](bench/STATE_OF_NEURALESE.md) |
=======
| **Post-freeze claims** | C16–C56 | `measured (internal)`, `demo`, or `formal model`; includes 33-study causal-relay series (`CAUSAL-RELAY-01..33`, with C48/C51/C53/C54 explicitly marked development-only pre-freeze pilots and C50/C52/C55/C56 lacking local PyTorch reference parity); not independently reproduced | [CLAIMS.md](CLAIMS.md) |
| **Wave 5 pilots** | U1–U9 | 32 valid big-bet pilot envelopes, all `development_only` with `confirmatory_claim: false` | [bench/STATE_OF_NEURALESE.md](bench/STATE_OF_NEURALESE.md) |
>>>>>>> origin/main
| **Relay Atlas pilot** | DRAFT-RELAY-ATLAS | Development-only negative prediction result; fit-only constant baselines beat the Atlas predictor; freeze remains blocked | [docs/research/RELAY_ATLAS_PILOT.md](docs/research/RELAY_ATLAS_PILOT.md) |
| **External reproductions** | All claims | **0** | [CLAIMS.md](CLAIMS.md#external-reproduction-ledger) |

## Guardrails

- Baseline 2026 is under a 90-day freeze: no new Decalogy layer and no v6 rename before the evidence gate.
- Development-only pilots are never promoted to confirmatory claims without a frozen analysis.
- No headline number without a claims-ledger row, seed, artifact path/hash, and stated limitation.
- Reproducibility comes before breadth.

## Next priorities

Detailed checkboxes, owners/issues, and exit criteria live in [docs/PHASE1_CHECKLIST.md](docs/PHASE1_CHECKLIST.md).

1. **Clean and verify repository state** — keep local checkouts synced to `main`; run `python3 bench/full_audit.py --root .` before evidence-changing pushes, and let the scheduled 24h GitHub Actions full audit run daily.
2. **Keep this status page current** — update the snapshot whenever a claim, pilot, or pre-registration changes state.
3. **External reproduction pack** — make one-command reruns and the independent-report path as clear as possible, then recruit ≥1 external rerun.
4. **NeuraleseBench v2** — freeze the result schema and add the first real baselines.
5. **NTP v0.1 RFC** — turn the frame drafts into a versioned spec with test vectors and a conformance suite.
6. **Packaging and paper** — prepare `neuralese-sdk` installation and the flagship empirical paper from claims already in the ledger.

## How to challenge a claim

Open a **Reproduction report** issue with commands, environment, observed vs claimed values, and evidence. See [CONTRIBUTING.md](CONTRIBUTING.md) and the reproduction instructions in [REPRO.md](REPRO.md).
