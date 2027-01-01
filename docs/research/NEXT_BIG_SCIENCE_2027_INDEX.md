# Next Big Science 2027 — status index

**Updated:** 2027-01-01 · **Evidence boundary:** external independent reproductions = **0**, expert review = **0**,
security audit = **0**, Phase 0 incomplete. All items below are `pilot` / `development_exploratory` /
`internal_self_reported`; no hidden split; `CLAIMS.md` untouched.

## Pilots (development-only, no claim)

| Track | Artifact | Result | Freeze gate |
|---|---|---|---|
| `DRAFT-RELAY-ATLAS` | [`RELAY_ATLAS_PILOT.md`](RELAY_ATLAS_PILOT.md) · `bench/relay_atlas_pilot_report.json` | full 4×4 grid, 960 rows; held-out prediction worse than constant (MAE 0.024769 vs 0.019217, ρ −0.159792) — honest negative | `freeze_ready=false` (7 blockers: <3 families + approval/prereg/hidden-split/custodian/reveal/reviewer) |
| `DRAFT-UNIVERSAL-TRANSLATOR` | [`UNIVERSAL_TRANSLATOR_PILOT.md`](UNIVERSAL_TRANSLATOR_PILOT.md) · `bench/universal_translator_pilot_report.json` | two-family reduced grid, 12 cells; R1 below raw both directions; R2 retention undefined one direction / +1.382 point ratio other; seeds 20261230..20260103 | `freeze_ready=false` (8 blockers incl. `no_unseen_model_pair`) |
| `DRAFT-BENCH-AGENT` | [`BENCH_AGENT_PILOT.md`](BENCH_AGENT_PILOT.md) · `bench/agent_dev_split_v1.json` · `bench/results/bench_agent_*_v1.json` | frozen 32-item dev split; scripted harness calibration 20 rows; rule-text parser baseline 32/32 (text prompt fully parseable — model backend still required) | `freeze_ready=false` (9 blockers incl. `model_backend_not_implemented`) |
| `DRAFT-LATENT-SAFETY` | [`LATENT_SAFETY_PILOT.md`](LATENT_SAFETY_PILOT.md) · `bench/safety_freeze_gate.json` · `bench/results/safety_harness_calibration_*.json` | scaffold + threat model; synthetic harness calibration reports only (fixed benign constants; no attack/defense or model result) | `freeze_ready=false` (13 blockers incl. adapters/model/synthetic suite) |
| `DRAFT-ALIEN-TELEPATHY` | [`ALIEN_TELEPATHY_PROTOTYPE.md`](ALIEN_TELEPATHY_PROTOTYPE.md) · `bench/results/alien_telepathy_synthetic_pilot_v1.json` | synthetic first-contact prototype (unpaired species, label-free Gaussian OT); honest negative: unknown orthogonal mapping not recovered (cosine 0.177 anisotropic / 0.084 isotropic) | `freeze_ready=false` (synthetic-only, no real pair/protocol) |
| `DRAFT-NTP-INTEROP` | [`NTP_INTEROP_CALL_DRAFT.md`](NTP_INTEROP_CALL_DRAFT.md) · `bench/ntp_conformance_vectors.json` | frozen v0.1–v0.4 corpus (4 positives / 31 negatives), version-dispatched checker, deterministic differential fuzz harness; readiness-only | independent implementer sought (call posted on issue #53) |

## External verification kit

| Item | Artifact | Status |
|---|---|---|
| C44 (`CAUSAL-RELAY-21`) clean-room | [`C44_CLEANROOM_REPRO.md`](C44_CLEANROOM_REPRO.md) · `repro/c44/manifest.json` · `repro/run_c44_cleanroom.py` · `bench/verify_c44_pack.py` | internal clean-room run validated PASS in temp checkout; C44 stays `internal_self_reported`; call posted on issue #51 |
| C39 fallback audit | [`C39_FALLBACK_AUDIT.md`](C39_FALLBACK_AUDIT.md) | GO C44; C39 fallback not invoked |
| NTP interop readiness | [`NTP_INTEROP_CALL_DRAFT.md`](NTP_INTEROP_CALL_DRAFT.md) · `bench/ntp_vectors.py` · `bench/ntp_fuzz.py` | call posted on issue #53; external implementations = 0 |

## Verification (local, model-free)

```bash
python3 -m unittest bench.test_relay_atlas bench.test_relay_atlas_audit bench.test_relay_atlas_dev_data \
  bench.test_relay_atlas_prediction bench.test_relay_atlas_probe bench.test_relay_atlas_measure \
  bench.test_run_relay_atlas_pilot bench.test_relay_atlas_freeze \
  bench.test_translator_maps bench.test_translator_dev_data bench.test_translator_measure \
  bench.test_run_translator_pilot bench.test_translator_freeze \
  bench.test_agent_harness bench.test_bench_agent_split bench.test_bench_agent_freeze \
  bench.test_bench_agent_harness_pilot bench.test_bench_agent_rule_baseline \
  bench.test_safety_arena bench.test_safety_freeze bench.test_safety_harness_pilot \
  bench.test_verify_c44_pack bench.test_run_c44_cleanroom bench.test_ntp_vectors bench.test_ntp_fuzz -v
python3 bench/verify_c44_pack.py --manifest repro/c44/manifest.json --report bench/causal_relay_21_report.json
python3 bench/ntp_vectors.py --check bench/ntp_conformance_vectors.json
python3 bench/ntp_fuzz.py --n 2000
python3 bench/verify_evidence.py --root .
python3 bench/verify_signature_docs.py --root .
```

## Next decisions (owner)

1. Third eligible model family / unseen pair or approved download → unblock Atlas/Translator freeze gates.
2. Real local-model backend for Bench-Agent (and benign attacker/defender adapters + frozen probe suite for Latent-Safety).
3. Respond to the posted C44/NTP calls; external counts change only on outsider evidence.
