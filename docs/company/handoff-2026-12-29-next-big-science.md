# Handoff — Next Big Science 2027 (Relay Atlas pilot + external verification pack) and 2026-12-29 state

**Date:** 2026-12-29 (UTC; local +07)
**Status:** internal evidence only — **not** a claim, **not** an external reproduction. External independent
reproductions = **0**, expert review = **0**, security audit = **0**, Phase 0 incomplete. C39–C47 remain
`internal_self_reported`; Baseline 2026 `v5.0.0` unchanged; `CLAIMS.md` untouched by this workstream.

## What shipped (on `main`)

| PR | Merge commit | Content |
|---|---|---|
| #17 | `9396be6` | Track A `DRAFT-RELAY-ATLAS` dev pilot code + docs; Track B C44 clean-room pack, C39 fallback audit, NTP v0.1–v0.4 vectors/fuzz + draft call; Evidence CI steps (numpy + pinned `neuralese-sdk`) |
| #20 | `8d996c7` | `bench/validate_result.py` dispatches `neuralese-big-bet-result-v1` envelopes to `bench/big_bets/validate_result.py` (fixes Paper CI that had been red since `601ed7a`); `bench/test_validate_result.py` |
| #21 | `774521f` | Full **4×4** `DRAFT-RELAY-ATLAS` development pilot grid (960 rows) integrated with `origin/main`; Evidence CI installs `pillow==13.0.0` and fetches pinned `jko-neuralese@83b9416` |

Standalone snapshot of the Next Big Science files: private repo
`https://github.com/song-nguyet/next-big-science-2027` (commit `36a31a2`, 116 tests OK).

## Track A — `DRAFT-RELAY-ATLAS` development pilot (full 4×4 grid)

- Report: `bench/relay_atlas_pilot_report.json` — 960 rows (source layers (6,12,18,22) × destination layers
  (6,12,18,22), 2 directions, 6 map classes, 5 seeds); all `development_exploratory`; `status=pilot`,
  `evidence_class=internal_self_reported`, `confirmatory_claim=false`; deviation `two_family_pilot`
  (SmolLM2-135M, Qwen2.5-0.5B eligible; Pythia reserved to C50/C51; GPT-2 absent).
- Held-out pair prediction: n=48 observations, 8 held-out pair keys — MAE `0.024769` vs constant baseline
  `0.019217` (worse by `0.005553` nats), Spearman ρ `-0.159792`. **Honest negative** — no predictive or
  scaling-law claim.
- Freeze gate: `bench/relay_atlas_freeze_gate.json` — `freeze_ready: false`, metadata-only; blockers:
  `fewer_than_three_eligible_families`, `owner_approval_missing`, `prereg_sha256_missing`,
  `hidden_split_not_frozen`, `custodian_missing`, `reveal_rule_missing`, `external_reviewer_contact_missing`.
- Note: `docs/research/RELAY_ATLAS_PILOT.md`.

## Track B — external verification pack (draft-only)

- C44 clean-room: `repro/c44/manifest.json`, `bench/verify_c44_pack.py`, `repro/run_c44_cleanroom.py`,
  `docs/research/C39_FALLBACK_AUDIT.md` (GO C44; C39 not invoked), `docs/research/C44_CLEANROOM_REPRO.md`.
  Internal clean-room run validated PASS in a temp checkout; C44 stays `internal_self_reported`; external = 0.
- NTP interop: `bench/ntp_conformance_vectors.json` (4 positives / 31 negatives, stateful replay +
  structured handshake inputs), `bench/ntp_vectors.py`, `bench/ntp_fuzz.py` (`unexplained=0`,
  readiness-only), `docs/research/NTP_INTEROP_CALL_DRAFT.md` (draft only, **not posted**),
  `bench/prereg/DRAFT-NTP-INTEROP.md` status line.

## CI state on `main` (`774521f`)

- Evidence Integrity Gate — success (log: 48 Atlas + 33 C44 + 35 NTP tests OK; existing gates PASS).
- Flagship Empirical Paper & Bench v2 Schema Check — success (all `bench/results/*.json` PASS after PR #20).
- Pages — success.

## Next (owner decisions needed before confirmatory work)

1. **Freeze gate inputs for Relay Atlas:** a third eligible family (download budget), owner approval, frozen
   preregistration + hidden split hash, custodian, reveal rule, external reviewer contact. Without them the
   gate stays blocked and no confirmatory run is authorized.
2. **Public calls:** `docs/research/NTP_INTEROP_CALL_DRAFT.md` and the C44 clean-room call are drafts; posting
   requires explicit owner approval.
3. **Next Big Bet (per `RESEARCH_PROGRAM_2027.md` / big-bets design):** `DRAFT-UNIVERSAL-TRANSLATOR`
   development pilot (reuses cached models and existing map code) is the lowest-cost Wave-1 follow-up once
   the Relay Atlas freeze decision is made. Other drafts remain design-only.
4. **Housekeeping in the local main checkout:** an unrelated session left uncommitted edits (paper, claims,
   CITATION, etc.) and untracked C50/C51/C15 artifacts; do not stage them from this workstream.
