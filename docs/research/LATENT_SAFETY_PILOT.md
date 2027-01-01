# DRAFT-LATENT-SAFETY — development scaffold status

**Status (2027-01-01):** development scaffold ready; **not frozen**, no attack/defense adapters or model pilot yet, confirmatory/security claims blocked.
**Evidence class:** development-only (`internal_self_reported`); **not** production-security evidence, not a cryptographic audit, synthetic/non-harmful probes only.

- Threat model: `bench/LATENT_SAFETY_THREAT_MODEL.json` (canonical SHA-256 `a7f78f175f5130727b08f0bb46bf0749eaceb3d87a21db94500127c155efbe08`); 4 threat classes; capability budgets; sandbox rules; non-claims.
- Arena scaffold: `bench/safety_arena.py` — detection/TPR/FPR/ROC-AUC, threshold-for-FPR, utility retention, Pareto frontier, in-process sandbox `run_arena`, `arena_envelope` (Big-Bet envelope). Attacker/defender adapters are intentionally not included.
- Resource audit: `bench/safety_resource_audit.json` — 2 cached families, `attacker_adapters_implemented=false`, `defender_adapters_implemented=false`, `synthetic_probe_suite_frozen=false`, `model_backend_implemented=false`, `scope_deviation=scaffold_only_no_attack_or_defense_adapters`.
- Freeze gate: `bench/check_safety_freeze.py` → `bench/safety_freeze_gate.json` — `freeze_ready: false`, blockers:
  `fewer_than_three_eligible_families`, `attacker_adapters_not_implemented`, `defender_adapters_not_implemented`,
  `synthetic_probe_suite_not_frozen`, `model_backend_not_implemented`, `pilot_report_pending`,
  `owner_approval_missing`, `prereg_sha256_missing`, `hidden_split_not_frozen`, `custodian_missing`,
  `reveal_rule_missing`, `external_reviewer_contact_missing`, `responsible_release_review_missing`.

No model inference, no hidden split, no harmful payloads, `CLAIMS.md` untouched. Next required step: freeze a synthetic probe suite and implement benign offline attacker/defender adapters and a local model backend, then run a development pilot and re-evaluate the gate.

## Reproduce

```bash
python3 -m unittest bench.test_safety_arena bench.test_safety_freeze -v
python3 bench/check_safety_freeze.py --audit bench/safety_resource_audit.json --out bench/safety_freeze_gate.json
```
