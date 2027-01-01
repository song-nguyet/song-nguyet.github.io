# U8 Privacy–Utility–Detectability — strict selection on the real embedding channel v15

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V16.md`](PRIVACY_FRONTIER_PILOT_V16.md) pools two
calibration seeds: selects floor 0.08 for Student-t df3 (val 0.99) and 0.015 for real mean
embeddings (val 0.97, width 0.0575), avoiding strict over-correction.
**Runner commit:** `cb62702` (`bench/privacy_embedding_strict_selection_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_embedding_strict_selection_threat_model_v15.json`
**Threat-model SHA-256:** `09fdcf37918071658649b0b51f6dd9b662ebfbdff972c0a0a10edf653d3877bd`
**Result artifact:** `bench/results/wave5_u8_privacy_embedding_strict_selection_v15.json`
**Result SHA-256:** `d972c36e4f1e2d1d94852472fcbe07bdc6c2daa2075ad2a9cd479328f4805469`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V14.md`](PRIVACY_FRONTIER_PILOT_V14.md): applies the
tolerant vs strict floor-selection comparison to the **real mean-token-embedding channel**
(SmolLM2-135M, 576-D, 120/60 × 100 replicate datasets, independent calibration seed `20270101`
and validation seed `20270102`; reference AUC 0.989984). Frozen parameters used exactly (empty
`deviations`).

## Results

| Rule | Floor | Calibration coverage | Validation coverage | Validation width |
| :--- | ---: | ---: | ---: | ---: |
| tolerant 0.01 (v8 rule) | 0.015 | 0.94 | 0.97 | 0.0575 |
| strict 0.00 (v14 rule) | 0.100 | 0.98 | 0.99 | 0.1236 |

## Findings

- **The tolerant rule already meets the real-channel validation target:** floor 0.015 gives
  calibration 0.94 and independent validation **0.97** at width 0.0575.
- **Strict selection over-corrects on this channel:** requiring calibration ≥0.95 selects floor
  **0.100**, raising calibration to 0.98 and validation only from 0.97 to 0.99 while more than
  doubling width (0.0575 → 0.1236). The extra floor is wasted because the tolerant rule's
  validation was already above target.
- **Rule choice is channel/regime-dependent:** strict selection was necessary for heavy-tail
  Student-t df=3 in v14 (tolerant validation 0.89 → strict 0.99), but harmful for the real
  embedding channel where tolerant already validates at 0.97. Use strict only when tolerant
  validation is known to fail; otherwise it inflates intervals unnecessarily.
- **Contextual boundary-6 note:** in v11 the first (smallest) floor 0.005 already gives
  calibration 0.975 ≥ 0.95, so tolerant and strict rules select the same floor there; no
  additional contextual rerun was needed.

## Limits and non-claims

- Development-only pilot on mean-pooled SmolLM2 token embeddings of templated synthetic text,
  120/60 × 100 replicates per seed; heuristic minimum-halfwidth correction; no contextual
  hidden-state validation here, no privacy/security proof, hidden split, confirmatory claim,
  `CLAIMS.md` change, or Baseline 2026 change.
- Envelope `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_embedding_strict_selection_pilot.py \
  --out-result bench/results/wave5_u8_privacy_embedding_strict_selection_v15.json \
  --source-commit cb62702 \
  --threat-model bench/splits/u8_privacy_embedding_strict_selection_threat_model_v15.json \
  --doc bench/PRIVACY_FRONTIER_PILOT_V15.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_embedding_strict_selection_v15.json
python3 -m unittest bench.test_privacy_embedding_strict_selection_pilot bench.test_privacy_embedding_interval_calibration_pilot -v
```
