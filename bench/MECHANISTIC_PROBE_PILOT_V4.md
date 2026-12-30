# U7 Mechanistic Probe v4 — layer-18 attention-head/MLP component localization pilot

**Status:** development-only pilot · 2026-12-30
**Follow-up:** [`MECHANISTIC_PROBE_PILOT_V5.md`](MECHANISTIC_PROBE_PILOT_V5.md) adds a grouped
MLP neuron scan at layer 18 (16 groups × 304 units): opposite-sign group effects cancel under
whole-MLP patching; best group +0.0365, still far below the layer-level patch.
**Runner commit:** `f3be0d0` (`bench/mechanistic_component_pilot_v4.py`)
**Result artifact:** `bench/results/wave5_u7_mechanistic_component_layer18_pilot_v4.json`
**Result SHA-256:** `c8a5973c7ac799276a7420cfb0bbcc741efe9fcc45f14897cb3faa7d06f890d3`
**Split hash:** `ec1265bb57ce2fa1b88a438bf35dbf854ebc0f9a4e5911ace2b46cf8e3face67`

Follow-up to [`MECHANISTIC_PROBE_PILOT_V3.md`](MECHANISTIC_PROBE_PILOT_V3.md): scans attention
heads and MLP at the earlier positive layer **18** (rather than last layer 23), patching the last
prompt token at boundary 18 and continuing through layers 19–23 before the final readout. No SAE
baseline, no causal-circuit claim.

## Harness

- **Model:** `Qwen/Qwen2.5-0.5B` (`060db649…`, 24 layers, 14 heads, 64-D head, 896-D hidden).
- **Split/template:** same 16 train / 12 held-out facts and 12-token prompt template as v2; target
  tokens ` yes` = 9834, ` no` = 902.
- **Layer:** index 18 (boundary 18 before layer 18; components at last prompt token; continuation
  through layers 19–23; final boundary 24 before final RMSNorm). Component extraction matched the
  layer-18 full forward with max absolute difference **0.0**.
- **Patches:** 14 attention-head output slices, layer-18 MLP output, all attention-head outputs,
  full last-token residual at boundary 18, train-fit centroid probe direction, and no patch.
- **Runtime:** 65.0 s; single seed `[7]`; no confidence interval.

## Layer-level controls

- Reference held-out margins: clean **1.3762**, corrupt **0.8997**, mean gap **0.4765**.
- Layer-18 centroid probe: train accuracy **0.9375**, held-out accuracy **0.9167**.
- `full_patch` Δ **+0.3162** (12/12 positive); `probe_direction_patch` Δ **+0.2898** (11/12
  positive) — both replicate v2 at layer 18.

## Component patches at layer 18 (mean Δ margin vs corrupt; 12 held-out pairs)

| Component | Mean margin | Mean Δ | Positive pairs |
| :--- | ---: | ---: | ---: |
| `full_patch` (layer) | 1.2159 | +0.3162 | 12/12 |
| `probe_direction_patch` (layer) | 1.1895 | +0.2898 | 11/12 |
| `attn_head_02` | 0.9663 | +0.0667 | 11/12 |
| `attn_all_heads` | 0.9411 | +0.0414 | 12/12 |
| `attn_head_08` | 0.9116 | +0.0119 | 9/12 |
| `attn_head_07` | 0.9065 | +0.0069 | 10/12 |
| `attn_head_09` | 0.9006 | +0.0009 | 7/12 |
| `attn_head_00` | 0.8998 | +0.0001 | 5/12 |
| `attn_head_03` | 0.8997 | +0.0000 | 5/12 |
| `attn_head_04` | 0.8997 | +0.0000 | 4/12 |
| `no_patch` | 0.8997 | 0.0000 | 0/12 |
| `attn_head_11` | 0.8987 | −0.0009 | 6/12 |
| `attn_head_01` | 0.8972 | −0.0024 | 5/12 |
| `attn_head_05` | 0.8947 | −0.0050 | 5/12 |
| `attn_head_10` | 0.8937 | −0.0059 | 5/12 |
| `attn_head_13` | 0.8936 | −0.0061 | 3/12 |
| `mlp` | 0.8916 | −0.0081 | 8/12 |
| `attn_head_06` | 0.8887 | −0.0110 | 5/12 |
| `attn_head_12` | 0.8864 | −0.0132 | 1/12 |

## Findings

- **Layer 18 shows more head-level signal than layer 23, but still no single-head localization:**
  `attn_head_02` reaches Δ +0.0667 (11/12 positive), roughly 21% of the full residual patch
  (+0.3162) and 23% of the probe-direction patch (+0.2898); all attention heads together reach
  +0.0414 (12/12 positive), while 10 of 14 heads are near zero or negative.
- **The MLP output at layer 18 is near zero** (−0.0081, 8/12 positive) and does not explain the
  layer-18 layer-level effect; residual/full and probe-direction patches remain much larger than
  any component patch.
- **Cross-layer comparison:** at last layer (v3) best head was +0.0274 and MLP −0.1127; at layer
  18 the best head is +0.0667 and MLP −0.0081. Both layers fail to isolate the layer-level effect
  to a single head/MLP output; earlier-layer/neuron-level or cross-layer interactions remain
  unmeasured. Honest negative/partial localization result.

## Limits and non-claims

- Development-only single-model, single-template, single-seed pilot: component patches at layer
  18 last prompt token with continuation through layers 19–23; descriptive margins without
  confidence intervals; negative/weak/partial component results are reportable.
- No SAE baseline, no full multi-layer scan beyond layers 18 and 23, no neuron-level attribution,
  no hidden split, no confirmatory claim, no `CLAIMS.md` or Baseline 2026 change; envelope
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/mechanistic_component_pilot_v4.py \
  --out-result bench/results/wave5_u7_mechanistic_component_layer18_pilot_v4.json \
  --source-commit f3be0d0 --seeds 7 --layer 18

python3 bench/big_bets/validate_result.py bench/results/wave5_u7_mechanistic_component_layer18_pilot_v4.json
python3 -m unittest bench.test_mechanistic_component_pilot_v4 bench.test_mechanistic_component_pilot_v3 bench.test_mechanistic_patching_pilot_v2 -v
```
