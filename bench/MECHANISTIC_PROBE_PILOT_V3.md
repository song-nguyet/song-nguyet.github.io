# U7 Mechanistic Probe v3 — final-layer attention-head/MLP component localization pilot

**Status:** development-only pilot · 2026-12-30
**Follow-up:** [`MECHANISTIC_PROBE_PILOT_V4.md`](MECHANISTIC_PROBE_PILOT_V4.md) scans the earlier
positive layer 18 with continuation through layers 19–23: best head `attn_head_02` +0.0667,
all-heads +0.0414, MLP −0.0081 — more head signal than layer 23 but still no single-head
localization.
**Runner commit:** `b1ced90` (`bench/mechanistic_component_pilot_v3.py`)
**Result artifact:** `bench/results/wave5_u7_mechanistic_component_pilot_v3.json`
**Result SHA-256:** `d85bd684e5b82b8cb215428a73748f79046dcbc6a8bcb0c43a04d203066395ad`
**Split hash:** `155b316a69c7f8f3519227ea4c09b527aae78b8bc269ef16d8d701dc502a40dd`

Follow-up to [`MECHANISTIC_PROBE_PILOT_V2.md`](MECHANISTIC_PROBE_PILOT_V2.md): adds a
last-transformer-layer attention-head/MLP component-patching baseline on Qwen2.5-0.5B. No SAE
baseline was run, and no attention-head/MLP causal-circuit claim is made.

## Harness

- **Model:** `Qwen/Qwen2.5-0.5B` (`060db649…`, pure-numpy BF16 streaming), 24 layers / 14 attention
  heads / 64-D head / 896-D hidden.
- **Split/template:** same 16 train / 12 held-out facts and template as v2; all prompts tokenize to
  12 tokens; target tokens ` yes` = 9834, ` no` = 902.
- **Layer:** last transformer layer index 23 (boundary 23 = residual before layer 23; boundary 24 =
  post-layer-23 residual before final RMSNorm). States were captured for all 56 prompts; component
  extraction reproduced the full layer forward with max absolute difference **0.0**.
- **Patches at the last prompt token:** each of 14 attention-head output slices, the layer-23 MLP
  output, all attention-head outputs together, the full last-token residual at boundary 23, the
  train-fit centroid probe direction, and no patch. Readout is `logit(" yes") − logit(" no")`.
- **Runtime:** 40.6 s for the run; single seed `[7]`; no confidence interval.

## Layer-level controls

- Reference held-out margins: clean **1.3762**, corrupt **0.8997**, mean gap **0.4765**
  (replicates v2).
- Layer-23 centroid probe: train accuracy **0.96875**, held-out accuracy **0.8750**.
- `full_patch` Δ **+0.5036** (11/12 pairs positive); `probe_direction_patch` Δ **+0.4130**
  (12/12 positive) — both replicate v2 at boundary 23.

## Component patches (mean Δ margin vs corrupt; 12 held-out pairs)

| Component | Mean margin | Mean Δ | Positive pairs |
| :--- | ---: | ---: | ---: |
| `full_patch` (layer) | 1.4032 | +0.5036 | 11/12 |
| `probe_direction_patch` (layer) | 1.3127 | +0.4130 | 12/12 |
| `attn_head_01` | 0.9271 | +0.0274 | 6/12 |
| `attn_head_12` | 0.9145 | +0.0148 | 8/12 |
| `attn_head_11` | 0.9136 | +0.0139 | 8/12 |
| `attn_head_05` | 0.9107 | +0.0110 | 7/12 |
| `attn_head_06` | 0.9064 | +0.0067 | 6/12 |
| `attn_head_07` | 0.9045 | +0.0048 | 7/12 |
| `attn_head_09` | 0.9038 | +0.0041 | 9/12 |
| `no_patch` | 0.8997 | 0.0000 | 0/12 |
| `attn_head_02` | 0.8978 | −0.0019 | 7/12 |
| `attn_head_00` | 0.8932 | −0.0064 | 4/12 |
| `attn_head_04` | 0.8905 | −0.0092 | 4/12 |
| `attn_head_08` | 0.8902 | −0.0094 | 6/12 |
| `attn_all_heads` | 0.8829 | −0.0167 | 5/12 |
| `attn_head_03` | 0.8803 | −0.0194 | 5/12 |
| `attn_head_13` | 0.8792 | −0.0205 | 4/12 |
| `attn_head_10` | 0.8781 | −0.0216 | 4/12 |
| `mlp` | 0.7870 | −0.1127 | 5/12 |

## Findings

- **No single last-layer attention head or the MLP captures the layer-level patching effect.**
  The best individual head (`attn_head_01`) recovers only Δ +0.0274 (~5% of the full residual
  patch and ~7% of the probe-direction patch) on 6/12 pairs; 7 of 14 heads are negative.
- **Component outputs are not additive substitutes for residual patching in this protocol:**
  patching all attention-head outputs together gives Δ −0.0167, and patching only the MLP output
  gives Δ −0.1127 on 5/12 positive pairs, while full-residual and probe-direction patches are
  strongly positive. The layer-23 effect therefore does not localize to a single last-layer
  head/MLP output under last-token component patching; cross-layer interactions, earlier-layer
  components, or finer neuron/SAE-level structure remain unmeasured.
- **Honest negative localization result:** this pilot provides no evidence for a single-head or
  MLP cause at layer 23; it does not replace an SAE baseline or support a mechanistic claim.

## Limits and non-claims

- Development-only single-model, single-template, single-seed pilot: component patches only at
  last prompt token of the last transformer layer; effect magnitudes are descriptive without
  confidence intervals; negative/weak component results are reportable.
- No SAE baseline, no multi-layer head/MLP scan, no neuron-level attribution, no hidden split,
  no confirmatory claim, no `CLAIMS.md` or Baseline 2026 change; envelope
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/mechanistic_component_pilot_v3.py \
  --out-result bench/results/wave5_u7_mechanistic_component_pilot_v3.json \
  --source-commit b1ced90 --seeds 7

python3 bench/big_bets/validate_result.py bench/results/wave5_u7_mechanistic_component_pilot_v3.json
python3 -m unittest bench.test_mechanistic_component_pilot_v3 bench.test_mechanistic_patching_pilot_v2 bench.test_mechanistic_patching_pilot -v
```
