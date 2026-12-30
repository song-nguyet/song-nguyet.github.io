# DRAFT-UNIVERSAL-TRANSLATOR — two-family development pilot

**Status:** development pilot complete; **not frozen**; confirmatory evaluation blocked · 2026-12-30
**Scope deviation:** `two_family_no_unseen_pair` (2 cached families; no unseen model pair/family)
**Evidence class:** `internal_self_reported` · **development_only:** true · **confirmatory_claim:** false

This is a development-only pilot for `DRAFT-UNIVERSAL-TRANSLATOR`. It is not a confirmatory
claim, not a "universal translator"/"any-to-any" result, and does not reopen C01–C49 or any
frozen held-out split. External reproductions, expert review, and security audit remain **0**.

## Artifacts

| Artifact | SHA-256 |
|---|---|
| Dev suite `bench/translator_dev_suite_v1.json` | `b2c3008e8fc81b53e41e83640f2c59dc72d041b8e4ad6e209418d970e9002571` |
| Resource audit `bench/translator_resource_audit.json` | `6ef546c951a2be6a50c74ec83d88ec97fe44eb27155506e58cbe9742d7a37441` |
| Pilot report `bench/universal_translator_pilot_report.json` | `02080b2c637ef07f2ded91b86b0b523a3fe6a9e409b8c0339447ad2ea8728deb` |
| Freeze gate `bench/translator_freeze_gate.json` | `0a484067f39c3c9825072e0ce61d0f6ec1780cec02de792c27281342f5f068eb` |

Report is a valid `neuralese-big-bet-result-v1` envelope (`source_commit` `4f86778`), split
`translator-dev-dd4dcc31d939` (canonical SHA `dd4dcc31d939…f05d`), seeds
`20261227..20261231`, 12 cells (2 directions × layers 18→22 × 6 regimes), all
`development_exploratory`.

## Scope and models

- Eligible (2): `HuggingFaceTB/SmolLM2-135M` @ `93efa2f0…75a2` (576d, 30L) and
  `Qwen/Qwen2.5-0.5B` @ `060db649…9987` (896d, 24L).
- Unavailable: `openai-community/gpt2` (full weights not cached; embeddings only).
- Reserved: `EleutherAI/pythia-70m` (active C50/C51 workstream; weights not cached — config/tokenizer only).
- **Deviation:** only two cached families and no unseen model pair; `unseen_pair_available=false`,
  so no unseen-pair generalization claim is made.

## Design

- Fresh suite: 4 new task families (`month_step`, `number_math`, `antonym_pair`, `rank_step`),
  32 items / 16 scenarios, answer words single-token in both cached tokenizers; contamination
  scan over 12 files / 972 existing rows found 0 exact / 0 near matches.
- Regimes: `raw`, `r1_vocab` (pinned 16,384 shared embedding rows / 4,015 matched words, no
  forward pass), `r2_neutral` (label-free `relay-neutral-align-v1`), `r3_task` (task-fitted
  reference), `random_orthogonal`, `wrong_direction`.
- Controls: `text` (n=32, mean target logprob `-12.671`), `no_sender` (n=32, `-15.657`),
  `shuffled_sender` (n=32, `-15.629`).

## Results (descriptive, dev-only)

Δ_sym means and retention `R = (M_R2 − M_raw)/(M_R3 − M_raw)`:

| Direction | raw | R1 vocab | R2 neutral | R3 task | retention R |
|---|---:|---:|---:|---:|---|
| SmolLM2-135M → Qwen2.5-0.5B | `+0.177120` | `+0.001902` | `+0.053745` | `+0.026856` | undefined (denominator `-0.150264`, negative) |
| Qwen2.5-0.5B → SmolLM2-135M | `-0.003882` | `-0.091364` | `+0.015710` | `+0.010292` | `+1.382254` (defined; denominator `+0.014174`) |

- **H1 (retention):** not supported as a stable claim: one direction has a negative denominator
  (R3 below raw), so retention is undefined; the other direction has a positive point ratio but
  the pilot has no confirmatory CI/threshold and no unseen pair. No retention/scaling claim is made.
- **H2 (R1 positive over raw):** false in both directions (R1 `+0.0019` vs raw `+0.1771`; R1
  `-0.0914` vs raw `-0.0039`).
- **H3 (direction×map):** exploratory only; not tested as confirmatory.
- **Seed deviation:** the run used seeds `20261227..20261231` inherited from the Atlas pilot
  (`seeds_reused_dev_fallback` in report deviations); dev-only, no confirmatory impact.

## Freeze gate — blockers (all currently open)

`freeze_ready=false`; blockers: `fewer_than_three_eligible_families`, `no_unseen_model_pair`,
`owner_approval_missing`, `prereg_sha256_missing`, `hidden_split_not_frozen`, `custodian_missing`,
`reveal_rule_missing`, `external_reviewer_contact_missing`.

The study is not frozen and no confirmatory evaluation is authorized. A genuinely unseen model
pair/family (or owner-approved download), owner approval, frozen preregistration + hidden split
hash, custodian, reveal rule, and external reviewer contact are required first.

## Reproduce

```bash
python3 -m unittest bench.test_translator_maps bench.test_translator_dev_data bench.test_translator_measure bench.test_run_translator_pilot bench.test_translator_freeze -v
python3 bench/run_translator_pilot.py --audit-only --out bench/translator_resource_audit.json
python3 bench/run_translator_pilot.py --run-pilot --audit bench/translator_resource_audit.json --suite bench/translator_dev_suite_v1.json --out bench/universal_translator_pilot_report.json --checkpoint-dir "$TMPDIR/translator_pilot_ckpt"
python3 bench/big_bets/validate_result.py bench/universal_translator_pilot_report.json
python3 bench/check_translator_freeze.py --audit bench/translator_resource_audit.json --report bench/universal_translator_pilot_report.json --out bench/translator_freeze_gate.json
```

Full reduced-grid run took 8m19s on the author device (layers 18→22, 2 directions, 6 regimes,
5 seeds); report contains 12 cells. No hidden split, no downloads, `CLAIMS.md` untouched.
