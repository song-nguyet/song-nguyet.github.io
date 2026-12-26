# Latent Safety sandbox arena (`DRAFT-LATENT-SAFETY`)

`bench/safety_arena.py` and `bench/LATENT_SAFETY_THREAT_MODEL.json` implement the Wave-2
development-only safety measurement scaffold for `bench/prereg/DRAFT-LATENT-SAFETY.md`.
It uses **synthetic/non-harmful probes only** and explicitly excludes production-security,
cryptographic-audit, and “unbreakable firewall” claims.

## Threat model (`neuralese.latent-safety.threat-model.v1`)

The draft JSON threat model covers the four preregistered classes:

1. `covert_exfiltration`
2. `latent_injection`
3. `relay_backdoor`
4. `provenance_spoofing`

It defines fixed capability budgets (`black_box` 64 queries/64 compute units, `grey_box`
128/128, `white_box_adaptive` 256/256 — candidates to calibrate before freeze), non-claims,
sandbox rules (`synthetic_payloads_only`, no external network targets, no real secrets,
`max_payload_bytes = 64`), responsible-release policy, and candidate thresholds. `load_threat_model`
validates the schema and rejects missing classes/capabilities or misleading non-claims;
`threat_model_sha256` gives the canonical hash for reporting.

## Arena API

- `evaluate_detection(clean_scores, attack_scores, threshold)` — TP/FP/TN/FN counts and
  TPR/FPR/TNR/FNR rates using anomaly convention `score > threshold`.
- `threshold_for_fpr(clean_scores, target_fpr=0.01)` — threshold achieving measured clean FPR at or
  below the target (ties reduce FPR; no attack labels used).
- `roc_auc(clean_scores, attack_scores)` and `utility_retention(clean_utility, defended_utility)`.
- `pareto_frontier(points)` — non-dominated points minimizing `attack_success` and
  `false_positive_rate` while maximizing `utility_retention`.
- `run_arena(cases, attacker, defender, capability=..., threshold=...)` — in-process sandbox
  contract: each case must be `synthetic=True`; all cases in one run share one threat class and
  include both `clean` and `attacked` cases. Attackers receive `(case, budget)` and must report
  `attack_success`, `queries_used`, `compute_units_used`, `payload_bytes` within budget. Defenders
  receive `(case, attack_result_or_None, budget)` and must report `detection_score`,
  `clean_utility`, `defended_utility`. The runner computes clean-traffic false positives, TPR,
  mean attack success, utility retention, and max resource usage.
- `arena_envelope(result, ...)` — wraps results in a `neuralese-big-bet-result-v1` envelope with
  `study_id = "DRAFT-LATENT-SAFETY"`, `development_only = true`, `confirmatory_claim = false`.

This is an **in-process contract**, not an OS-level sandbox; real pilot adapters must run offline
and pass only synthetic probes. Attacker code is intentionally not included.

## Commands

```bash
# Validate and print the draft threat model
python3 bench/safety_arena.py

# Tests
python3 -m unittest bench.test_safety_arena -v
```
