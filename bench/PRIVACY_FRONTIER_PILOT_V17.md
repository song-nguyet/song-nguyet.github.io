# U8 Privacy–Utility–Detectability — pooled two-seed selection on tail/contextual regimes v17

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V18.md`](PRIVACY_FRONTIER_PILOT_V18.md) evaluates selected
floors on four validation seeds: df3 tolerant mean 0.910 (systematic), df5 (5-D) 0.9275
(systematic, 1/4 seeds met), df5 (8-D) pooled 0.9925, embedding pooled mean 0.965 (3/4).
**Runner commit:** `6aea520` (`bench/privacy_calibration_pooled_regime_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_calibration_pooled_regime_threat_model_v17.json`
**Threat-model SHA-256:** `a277e459d86e1f989feb4a2c81770d80d8007827ed118fa21f90996f963bc632`
**Result artifact:** `bench/results/wave5_u8_privacy_calibration_pooled_regime_v17.json`
**Result SHA-256:** `c69cea216b32198d59db77deaa61e560b3906d45ee58fa39010b8300963c2d09`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V16.md`](PRIVACY_FRONTIER_PILOT_V16.md): extends the
pooled two-seed minimum-halfwidth selection rule to four Student-t tail-severity synthetic
channels (df 3–6, 5-D, coupling 0.25; v16 protocol 2000/100/120/60) and the real SmolLM2-135M
contextual hidden-state channel at boundary 6 (v11 protocol 400/40/50/30). Calibration seeds
`20270101` + `20270103`; separate validation seed `20270102`. Frozen parameters used exactly
(empty `deviations`); contextual rows use an in-process text cache for the same deterministic
forward pass.

## Results (calibration / validation coverage; validation width)

| Channel | Reference AUC | Tolerant 0.01 floor/cal/val | Strict 0.00 floor/cal/val | Pooled-strict floor / cal / val (width) |
| :--- | ---: | :--- | :--- | :--- |
| `student_t_df3_d5_c025` | 0.9253 | 0.05 / 0.94 / 0.89 | 0.08 / 0.98 / 0.99 | **0.08 / 0.985 / 0.99 (0.1581)** |
| `student_t_df4_d5_c025` | 0.9493 | 0.05 / 0.98 / 1.00 | 0.05 / 0.98 / 1.00 | **0.05 / 0.99 / 1.00 (0.1268)** |
| `student_t_df5_d5_c025` | 0.9633 | 0.03 / 0.95 / 0.91 | 0.03 / 0.95 / 0.91 | **0.03 / 0.965 / 0.91 (0.0948)** |
| `student_t_df6_d5_c025` | 0.9688 | 0.03 / 0.99 / 0.97 | 0.03 / 0.99 / 0.97 | **0.03 / 0.98 / 0.97 (0.0821)** |
| `contextual_boundary6` | 0.9984 | 0.005 / 0.975 / 1.00 | 0.005 / 0.975 / 1.00 | **0.005 / 0.9625 / 1.00 (0.0641)** |

## Findings

- **Pooled selection fixes heavy-tail df3 again:** floor 0.08 raises validation from tolerant
  0.89 to **0.99**, matching strict, with pooled calibration 0.985.
- **Pooled selection is not a guarantee:** on `student_t_df5_d5_c025` all three rules select
  floor 0.03 (pooled calibration 0.965 ≥ 0.95) yet validation coverage is **0.91** — a clear
  seed-level under-coverage that pooling two calibration seeds did not catch. This is the
  main negative result of v17.
- **Middle tails and contextual channel are stable:** df4 (all rules floor 0.05, val 1.00) and
  df6 (all rules floor 0.03, val 0.97) are unchanged by pooling; on the contextual boundary-6
  channel all three rules select floor 0.005 with validation 1.000 and width 0.0641, so pooled
  selection does not over-correct an already-calibrated contextual channel (pooled calibration
  0.9625 vs single-seed 0.975).
- **Practical implication:** pooling two calibration seeds is more robust than single-seed
  selection but remains a heuristic finite-sample correction; calibration coverage above target
  can still coexist with validation under-coverage (df5, 0.91). Formal finite-sample coverage
  or additional calibration seeds/larger replicates are still required.

## Limits and non-claims

- Development-only four-channel Student-t tail grid (df 3–6, 5-D, coupling 0.25) plus one
  contextual hidden-state channel (SmolLM2-135M boundary 6, v11 400/40/50/30 protocol); v16
  already covers mean-token embeddings, Laplace, and uniform; no mean-token channel here.
- Minimum-halfwidth correction is heuristic, not a formal guarantee; no privacy/security proof,
  hidden split, confirmatory claim, `CLAIMS.md` change, or Baseline 2026 change; envelope
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_calibration_pooled_regime_pilot.py \
  --out-result bench/results/wave5_u8_privacy_calibration_pooled_regime_v17.json \
  --source-commit 6aea520 \
  --threat-model bench/splits/u8_privacy_calibration_pooled_regime_threat_model_v17.json \
  --doc bench/PRIVACY_FRONTIER_PILOT_V17.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_calibration_pooled_regime_v17.json
python3 -m unittest bench.test_privacy_calibration_pooled_regime_pilot -v
```
