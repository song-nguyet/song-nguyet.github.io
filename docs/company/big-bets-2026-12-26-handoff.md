# Big Bets 2027 — Wave-0 Handoff and Owner Decisions

**Date:** 2026-12-26
**Design:** [`docs/superpowers/specs/2026-12-26-neuralese-big-bets-design.md`](../superpowers/specs/2026-12-26-neuralese-big-bets-design.md)
**Plan:** [`docs/superpowers/plans/2026-12-26-neuralese-big-bets.md`](../superpowers/plans/2026-12-26-neuralese-big-bets.md)
**Prereg drafts:** [`bench/prereg/README.md`](../../bench/prereg/README.md)

## Status

- Program design, implementation plan, and eight `DRAFT-*` preregistration drafts are ready for review (hub PR for the docs).
- Wave-0 stdlib helpers are added under `bench/big_bets/`: split manifest hashing, cross-split contamination screening, and Big-Bet result-envelope validation with unit tests.
- **No confirmatory dataset has been generated, no model run has been executed, and no new claim has been added to `CLAIMS.md`.**
- Baseline 2026 `v5.0.0` and existing C01–C49 ledger entries (plus concurrent C50 work) are unchanged.

## Decisions needed before Wave 1 confirmatory runs

1. **Hidden-set custodian:** who holds the sequestered confirmatory split/hash and reveal procedure? Owner-only is allowed for a pilot, but at least one external custodian/reviewer is preferred for confirmatory claims.
2. **Model matrix and resource budget:** approve the candidate small-model list and the maximum disk/time budget for downloads and CPU/Android runs. Any model that cannot be run must be reported as unavailable rather than substituted silently.
3. **Map-fit policy for `DRAFT-UNIVERSAL-TRANSLATOR`:** confirm R1 (vocabulary-only) and R2 (neutral-corpus) definitions and whether both are required for the first confirmatory freeze.
4. **External NTP implementer:** identify or approve the process for recruiting a non-author implementer/agent for `DRAFT-NTP-INTEROP`; without one, do not claim independent interoperability.
5. **Safety review scope:** approve the four threat-model classes, sandbox/dual-use rules, and responsible-release policy for `DRAFT-LATENT-SAFETY`.
6. **Custodian/reviewer for dual-use and safety data:** identify a reviewer who can inspect frozen payload/attack configs before public release.

## Wave-1 execution order (after decisions)

1. `DRAFT-RELAY-ATLAS`: resource/model audit → development pilot → freeze prereg → confirmatory split/run/report.
2. `DRAFT-UNIVERSAL-TRANSLATOR`: map-regime implementation and synthetic tests → pilot → freeze prereg → confirmatory run.
3. `DRAFT-NTP-INTEROP`: frozen vector corpus + differential fuzz harness → recruit independent implementer → conformance run.

## Verification commands

```bash
python3 bench/verify_evidence.py --root . --strict-all-claims
python3 bench/test_verify_evidence.py
python3 -m unittest bench.big_bets.test_big_bets -v
```

All three must pass before opening a Wave-1 study PR.
