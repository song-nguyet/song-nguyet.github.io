# U7 Mechanistic Probe v11 — Qwen2.5-0.5B layer-23 SAE baseline pilot

**Status:** development-only pilot · 2027-01-01
**Runner commit:** `2333f59` (`bench/mechanistic_sae_layer23_pilot.py`)
**Result artifact:** `bench/results/wave5_u7_mechanistic_sae_qwen_l23_v11.json`
**Result SHA-256:** `7a175105bf9364e61a2892ec7bbbd8db16b3fbf77796bf54a67170008b81a258`
**Split hash:** `e5343e52cb8c9ca34a8d74b82a4ddfdc92af856503e4a299d34a15564799fa76`

Layer-23 follow-up to the layer-18 SAE baselines (v9 1×, v10 2×): runs the same Qwen2.5-0.5B
top-k SAE-baseline protocol at boundary 23 (residual before final layer 24), where v3/v4
reported the strongest full/probe patching signals (+0.5036 / +0.4130). Development-only; no
feature naming, circuit/mechanistic claim, hidden split, or confirmatory claim.

## Harness

- **Model/boundary:** cached `Qwen/Qwen2.5-0.5B` layer 23 residual states; same 16 train / 12
  held-out country-capital facts and 12-token prompts.
- **SAE:** NumPy top-k sparse autoencoder, dictionary 896 (1× hidden), top-k 16, 200 Adam epochs
  (`lr 1e-3`, seed 7), trained on all layer-23 token residuals of the 32 train prompts
  (384 tokens). Train reconstruction MSE **6.72 → 0.119**; mean L0 = 16.
- **Selection/readout:** top-16 features by train last-token clean−corrupt activation delta
  projected onto the train-fit centroid probe direction; each selected feature patched
  individually on test corrupt prompts via activation delta × decoder direction at the
  last-token layer-23 residual, then continued through layer 23 to the final readout.

## Results (12 held-out pairs)

Reference test gap **+0.4765**; controls replicate v3/v4: full patch **+0.5036** (11/12
positive), probe direction **+0.4130** (12/12), random direction −0.0197 (4/12), no patch 0;
probe test accuracy 0.875 (train 0.9688).

| Rank | SAE feature | Train selection score | Mean Δ vs corrupt | Positive pairs |
| ---: | ---: | ---: | ---: | ---: |
| 00 | 835 | +0.02596 | +0.0083 | 6/12 |
| 01 | 568 | +0.02192 | −0.0073 | 3/12 |
| 02 | 530 | +0.01887 | +0.0078 | 7/12 |
| 03 | 355 | +0.01337 | **+0.0139** | 7/12 |
| 04 | 702 | −0.01197 | −0.0238 | 5/12 |
| 05 | 413 | +0.01085 | +0.0000 | 0/12 |
| 06 | 25 | +0.00947 | −0.0002 | 6/12 |
| 07 | 428 | +0.00942 | −0.0035 | 7/12 |
| 08 | 313 | +0.00826 | +0.0018 | 5/12 |
| 09 | 305 | +0.00746 | +0.0054 | 8/12 |
| 10 | 388 | +0.00639 | +0.0000 | 0/12 |
| 11 | 105 | +0.00598 | +0.0023 | 7/12 |
| 12 | 140 | +0.00569 | +0.0021 | 7/12 |
| 13 | 816 | +0.00543 | +0.0000 | 0/12 |
| 14 | 852 | +0.00537 | +0.0000 | 0/12 |
| 15 | 186 | +0.00308 | +0.0078 | 7/12 |

## Findings

- **No single layer-23 SAE feature accounts for the strong layer-23 patching effect:** best
  selected feature Δ is **+0.0139** (feature 355, rank 03; 2.9% of the +0.4765 gap), while
  full patch +0.5036 and probe direction +0.4130 are 30–36× larger. 8/16 selected features are
  positive; feature 702 is −0.0238.
- **Consistent with layer-18 SAE baselines:** v9 (1×) best +0.0139 and v10 (2×) best +0.0107;
  layer 23 also shows no single-feature localization despite healthy SAE training
  (MSE 6.72→0.119, L0=16) and strong full/probe controls.
- **Multi-layer SAE baseline statement:** layer-18 and layer-23 SAE baselines both fail to
  localize the effect to one selected feature under this protocol; no circuit or
  feature-interpretation claim is made.

## Limits and non-claims

- Development-only single-layer layer-23 SAE baseline: 1× dictionary (896) trained on 384
  synthetic-prompt token residuals, top-k 16, per-feature additive decoder-direction patch;
  no 2×/4× layer-23 sweep, larger corpus, multi-layer joint SAE, feature interpretation,
  confidence interval, hidden split, privacy/security proof, confirmatory claim, or
  `CLAIMS.md`/Baseline 2026 change; envelope `development_only = true`,
  `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/mechanistic_sae_layer23_pilot.py \
  --out-result bench/results/wave5_u7_mechanistic_sae_qwen_l23_v11.json \
  --source-commit 2333f59 --seeds 7

python3 bench/big_bets/validate_result.py bench/results/wave5_u7_mechanistic_sae_qwen_l23_v11.json
python3 -m unittest bench.test_mechanistic_sae_layer23_pilot -v
```
