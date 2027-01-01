# U7 Mechanistic Probe v9 — Qwen2.5-0.5B layer-18 SAE baseline pilot

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`MECHANISTIC_PROBE_PILOT_V10.md`](MECHANISTIC_PROBE_PILOT_V10.md) repeats the
layer-18 baseline with a 2× overcomplete dictionary (1792, top-k 16): MSE 305.42→0.0203, best
selected feature Δ +0.0107, 8/16 positive — no single-feature localization either.
**Runner commit:** `679f716` (`bench/mechanistic_sae_pilot.py`)
**Result artifact:** `bench/results/wave5_u7_mechanistic_sae_qwen_l18_v9.json`
**Result SHA-256:** `948a87b800b1ff4a4f5b95369453556eb91d027ed5ee11273baa7a866031c424`
**Split hash:** `c591647acf65c950c1d946de23546b3eefe9e7bcd66f3b8ff1e8bdff73f834f3`

Follow-up to the boundary/component probes in
[`MECHANISTIC_PROBE_PILOT_V4.md`](MECHANISTIC_PROBE_PILOT_V4.md) and the top-16 individual-neuron
scan in [`MECHANISTIC_PROBE_PILOT_V6.md`](MECHANISTIC_PROBE_PILOT_V6.md): adds the missing
sparse-autoencoder (SAE) baseline at Qwen2.5-0.5B layer 18 on the same 16 train / 12 held-out
country-capital facts (12-token prompts). Development-only; no feature-naming, circuit, or
confirmatory claim.

## Harness

- **Model/boundary:** cached `Qwen/Qwen2.5-0.5B` layer 18 residual states; clean/corrupt
  prompts built with the same template and train/test facts as v4/v6.
- **SAE:** NumPy top-k sparse autoencoder, dictionary 896 (1× hidden), top-k 16, 200 Adam epochs
  (`lr 1e-3`, seed 7), trained on all layer-18 token residuals of the 32 train prompts
  (384 tokens). Train reconstruction MSE **324.31 → 0.0282**; mean L0 = 16.
- **Feature selection/readout:** top-16 features by mean train last-token clean−corrupt
  activation delta projected onto the train-fit centroid probe direction. Each selected SAE
  feature is patched individually on test corrupt prompts by adding its test activation delta ×
  decoder direction at the last-token layer-18 residual, then continuing to the final readout.
  Controls: `full_patch`, `probe_direction_patch`, `random_direction_patch`, `no_patch`.

## Reference and controls (12 held-out pairs)

Reference test clean margin 1.3762, corrupt margin 0.8997, **mean gap +0.4765**. Full patch
**+0.3162** (12/12 positive), probe direction **+0.2898** (11/12), random direction +0.0023
(8/12), no patch 0; probe test accuracy 0.9167. These replicate v4 layer-18 values exactly.

## SAE feature results (top selected by train score; patch vs corrupt on 12 held-out pairs)

| Rank | SAE feature | Train selection score | Mean Δ vs corrupt | Positive pairs |
| ---: | ---: | ---: | ---: | ---: |
| 00 | 521 | −0.01486 | −0.0174 | 3/12 |
| 01 | 732 | +0.01045 | +0.0139 | 10/12 |
| 02 | 260 | +0.01008 | +0.0126 | 11/12 |
| 03 | 676 | −0.00497 | +0.0123 | 11/12 |
| 04 | 596 | +0.00408 | +0.0015 | 7/12 |
| 05 | 111 | +0.00366 | −0.0044 | 6/12 |
| 06 | 716 | +0.00324 | −0.0020 | 5/12 |
| 07 | 140 | +0.00256 | −0.0012 | 5/12 |
| 08 | 428 | +0.00243 | +0.0055 | 7/12 |
| 09 | 206 | +0.00221 | +0.0123 | 9/12 |
| 10 | 530 | +0.00198 | +0.0024 | 6/12 |
| 11 | 812 | +0.00182 | −0.0000 | 3/12 |
| 12 | 255 | −0.00142 | +0.0113 | 9/12 |
| 13 | 871 | +0.00096 | −0.0006 | 5/12 |
| 14 | 399 | −0.00005 | −0.0002 | 8/12 |
| 15 | 359 | +0.00004 | −0.0036 | 4/12 |

## Findings

- **No single selected SAE feature accounts for the layer-18 patching effect:** best SAE feature
  Δ is **+0.0139** (feature 732; 2.9% of the +0.4765 gap), while full patch is +0.3162 and probe
  direction +0.2898. 8/16 selected features are positive, none larger than +0.0139.
- **SAE reconstruction is healthy on train tokens:** MSE drops from 324.31 to 0.0282 with L0=16,
  so the negative localization result is not due to an untrained/constant SAE.
- **Consistent with prior component scans:** head/MLP/neuron scans (v3–v6) and this SAE baseline
  all fail to localize the layer-18 effect to one component; the layer-18 full/probe patch
  replicates again exactly. No SAE feature naming, circuit, or mechanistic-interpretability
  claim is made.

## Limits and non-claims

- Development-only single-layer, single-seed SAE baseline: 1× dictionary (896) trained on only
  384 token residuals from 32 synthetic prompts; top-k 16; feature selection by train probe
  projection; per-feature additive decoder-direction patch only; no SAE sweep, dictionary
  expansion sweep, multi-layer SAE, feature interpretation, confidence interval, hidden split,
  privacy/security proof, confirmatory claim, or `CLAIMS.md`/Baseline 2026 change; envelope
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/mechanistic_sae_pilot.py \
  --out-result bench/results/wave5_u7_mechanistic_sae_qwen_l18_v9.json \
  --source-commit 679f716 --seeds 7

python3 bench/big_bets/validate_result.py bench/results/wave5_u7_mechanistic_sae_qwen_l18_v9.json
python3 -m unittest bench.test_mechanistic_sae_pilot -v
```
