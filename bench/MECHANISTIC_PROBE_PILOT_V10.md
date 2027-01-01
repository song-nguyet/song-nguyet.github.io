# U7 Mechanistic Probe v10 — Qwen2.5-0.5B layer-18 overcomplete SAE baseline pilot

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`MECHANISTIC_PROBE_PILOT_V11.md`](MECHANISTIC_PROBE_PILOT_V11.md) runs the same
SAE baseline at Qwen layer 23: MSE 6.72→0.119, best of 16 selected features Δ +0.0139 vs full
+0.5036 / probe +0.4130 — no single-feature localization there either.
**Runner commit:** `9c3764e` (`bench/mechanistic_sae_overcomplete_pilot.py`)
**Result artifact:** `bench/results/wave5_u7_mechanistic_sae_qwen_l18_overcomplete_v10.json`
**Result SHA-256:** `801643df4f90ea77809309086d1b33c09dfa715dc4bc27a5e068df3647353dad`
**Split hash:** `eea39d15d26c3d4e704c6782abf0a2e3d9d1f52e4ba26971461ff64d174f383d`

Follow-up to [`MECHANISTIC_PROBE_PILOT_V9.md`](MECHANISTIC_PROBE_PILOT_V9.md): repeats the
Qwen2.5-0.5B layer-18 SAE baseline with a **2× overcomplete dictionary** (1792 features vs the
1× 896-feature v9 baseline), same top-k 16, 200 Adam epochs, same 384 layer-18 train token
residuals, same top-16 feature-selection and patch protocol. Development-only; no feature
interpretation, circuit/mechanistic claim, hidden split, or confirmatory claim.

## Harness

- Same 16 train / 12 held-out country-capital facts, 12-token prompts, layer 18; same
  clean−corrupt reference and full/probe/random/no-patch controls.
- **SAE:** dictionary **1792** (2× hidden 896), top-k 16, 200 epochs, lr 1e-3, seed 7, trained on
  all 192 layer-18 token residuals of the 32 train prompts (same token set as v9); train
  reconstruction MSE **305.42 → 0.0203**, mean L0 = 16.
- **Feature selection/patching:** top-16 features by train last-token clean−corrupt activation
  delta projected onto the train-fit centroid probe direction; each feature patched individually
  on test corrupt prompts via activation delta × decoder direction, then continued to readout.

## Results (12 held-out pairs)

Reference test gap **+0.4765**; controls replicate v4/v9 exactly: full patch **+0.3162** (12/12),
probe direction **+0.2898** (11/12), random direction +0.0023 (8/12), no patch 0; probe test
accuracy 0.9167.

| Rank | SAE feature | Train selection score | Mean Δ vs corrupt | Positive pairs |
| ---: | ---: | ---: | ---: | ---: |
| 00 | 795 | +0.01535 | +0.0055 | 3/12 |
| 01 | 1452 | −0.01086 | −0.0000 | 0/12 |
| 02 | 32 | +0.00934 | −0.0001 | 5/12 |
| 03 | 731 | +0.00924 | −0.0000 | 0/12 |
| 04 | 9 | +0.00776 | +0.0011 | 9/12 |
| 05 | 667 | +0.00656 | −0.0012 | 1/12 |
| 06 | 957 | +0.00602 | +0.0022 | 6/12 |
| 07 | 651 | −0.00478 | −0.0000 | 0/12 |
| 08 | 724 | +0.00337 | **+0.0107** | 11/12 |
| 09 | 715 | −0.00326 | +0.0024 | 3/12 |
| 10 | 1604 | +0.00300 | −0.0006 | 6/12 |
| 11 | 575 | +0.00273 | −0.0009 | 7/12 |
| 12 | 54 | +0.00219 | +0.0001 | 4/12 |
| 13 | 79 | +0.00209 | −0.0014 | 4/12 |
| 14 | 259 | +0.00209 | +0.0016 | 6/12 |
| 15 | 28 | +0.00128 | +0.0046 | 9/12 |

## Findings

- **Overcompleteness does not recover a single localizing feature:** best SAE feature Δ is
  **+0.0107** (feature 724, rank 08; 2.2% of the +0.4765 gap), slightly below v9's 1× best
  +0.0139; 8/16 selected features are positive, none exceeds +0.0107, while full patch +0.3162
  and probe direction +0.2898 remain ~30× larger.
- **Healthy training:** MSE drops from 305.42 to 0.0203 with L0=16 on the same 384 train tokens,
  comparable to v9 (324.31→0.0282), so the negative localization result is not a training
  failure.
- **Consistent across 1× and 2× dictionaries:** no single selected SAE feature accounts for the
  layer-18 effect, matching v3–v6 head/MLP/neuron scans; no SAE feature naming/circuit claim.

## Limits and non-claims

- Development-only single-layer, single-seed SAE baseline: 2× dictionary (1792) trained on only
  384 synthetic-prompt token residuals, top-k 16, per-feature additive decoder-direction patch;
  no larger corpus, 4×+ dictionary, multi-layer SAE, feature interpretation, confidence interval,
  hidden split, privacy/security proof, confirmatory claim, or `CLAIMS.md`/Baseline 2026 change;
  envelope `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/mechanistic_sae_overcomplete_pilot.py \
  --out-result bench/results/wave5_u7_mechanistic_sae_qwen_l18_overcomplete_v10.json \
  --source-commit 9c3764e --seeds 7

python3 bench/big_bets/validate_result.py bench/results/wave5_u7_mechanistic_sae_qwen_l18_overcomplete_v10.json
python3 -m unittest bench.test_mechanistic_sae_overcomplete_pilot bench.test_mechanistic_sae_pilot -v
```
