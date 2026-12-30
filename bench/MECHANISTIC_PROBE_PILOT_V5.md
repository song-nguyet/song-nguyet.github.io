# U7 Mechanistic Probe v5 — layer-18 MLP neuron-group scan pilot

**Status:** development-only pilot · 2026-12-30
**Follow-up:** [`MECHANISTIC_PROBE_PILOT_V6.md`](MECHANISTIC_PROBE_PILOT_V6.md) scans the top-16
individual MLP neurons selected on training pairs: neuron 2617 +0.0399 (11/12), 15/16 ≤0.013,
largest train-score candidate −0.0515; still no individual-neuron localization.
**Runner commit:** `7374da5` (`bench/mechanistic_component_pilot_v4.py`)
**Result artifact:** `bench/results/wave5_u7_mechanistic_component_layer18_neurons_pilot_v5.json`
**Result SHA-256:** `b776cc1190318bbed420612d160c624dc9bf78e78c30da2c62f7b72aaa34002d`
**Split hash:** `ec1265bb57ce2fa1b88a438bf35dbf854ebc0f9a4e5911ace2b46cf8e3face67`

Follow-up to [`MECHANISTIC_PROBE_PILOT_V4.md`](MECHANISTIC_PROBE_PILOT_V4.md): adds a grouped
MLP neuron-level scan at layer 18. The Qwen2.5-0.5B SwiGLU intermediate dimension (4864) is split
into 16 equal groups of 304 units; each group's clean-minus-corrupt activation contribution at the
last prompt token is patched and continued through layers 19–23. This is group-level, not
individual-neuron or SAE localization. No causal-circuit claim.

## Harness

- **Model/split:** `Qwen/Qwen2.5-0.5B`, same 16 train / 12 held-out facts and 12-token template;
  target tokens ` yes` = 9834, ` no` = 902.
- **Patches:** all v4 layer-18 components (`full_patch`, `probe_direction_patch`, 14 heads, MLP,
  all-heads) plus 16 MLP activation groups (`mlp_group_00`…`mlp_group_15`), each continuing through
  layers 19–23 before final readout.
- **Component reconstruction:** max absolute difference **0.0** vs layer-18 full forward.
- **Runtime:** 2 min 36 s; single seed `[7]`; no confidence interval.

## Layer-level and head controls (unchanged from v4)

| Component | Mean margin | Mean Δ | Positive pairs |
| :--- | ---: | ---: | ---: |
| `full_patch` (layer 18) | 1.2159 | +0.3162 | 12/12 |
| `probe_direction_patch` (layer 18) | 1.1895 | +0.2898 | 11/12 |
| `attn_head_02` | 0.9663 | +0.0667 | 11/12 |
| `attn_all_heads` | 0.9411 | +0.0414 | 12/12 |
| `mlp` (all groups patched together) | 0.8916 | −0.0081 | 8/12 |

## MLP neuron-group patches (304 intermediate units/group; mean Δ vs corrupt)

| Group | Mean margin | Mean Δ | Positive pairs |
| :--- | ---: | ---: | ---: |
| `mlp_group_12` | 0.9362 | +0.0365 | 10/12 |
| `mlp_group_08` | 0.9301 | +0.0304 | 10/12 |
| `mlp_group_06` | 0.9189 | +0.0193 | 9/12 |
| `mlp_group_01` | 0.9181 | +0.0185 | 9/12 |
| `mlp_group_02` | 0.9175 | +0.0178 | 8/12 |
| `mlp_group_00` | 0.9173 | +0.0176 | 11/12 |
| `mlp_group_13` | 0.9136 | +0.0139 | 8/12 |
| `mlp_group_09` | 0.9101 | +0.0105 | 9/12 |
| `mlp_group_03` | 0.9048 | +0.0051 | 6/12 |
| `mlp_group_04` | 0.9005 | +0.0008 | 5/12 |
| `mlp_group_11` | 0.8932 | −0.0065 | 6/12 |
| `mlp_group_05` | 0.8845 | −0.0152 | 2/12 |
| `mlp_group_07` | 0.8704 | −0.0292 | 0/12 |
| `mlp_group_15` | 0.8673 | −0.0323 | 4/12 |
| `mlp_group_14` | 0.8597 | −0.0400 | 0/12 |
| `mlp_group_10` | 0.8430 | −0.0567 | 2/12 |

## Findings

- **Grouped MLP contributions are heterogeneous and cancel when patched together:** groups 12
  (+0.0365, 10/12) and 8 (+0.0304, 10/12) are the strongest positive slices, while groups 10
  (−0.0567), 14 (−0.0400), 15 (−0.0323), and 7 (−0.0292) are negative; patching all 16 groups
  together (whole MLP) yields −0.0081. Whole-MLP output patching therefore masks opposite-sign
  group effects.
- **No group accounts for the layer-level effect:** the best MLP group (+0.0365) is smaller than
  the best attention head (`attn_head_02`, +0.0667) and far below full residual (+0.3162) or probe
  direction (+0.2898); even the best single component explains only a small fraction of the
  layer-18 patch effect.
- **Still no localized circuit claim:** grouped neuron-level results are partial/heterogeneous;
  individual-neuron or SAE-level structure, other layers, and cross-layer interactions remain
  unmeasured. Negative/partial localization result.

## Limits and non-claims

- Development-only single-model, single-template, single-seed pilot; MLP units are scanned in 16
  equal groups (304 units each), not individually; descriptive margins without confidence
  intervals; negative/weak/partial results are reportable.
- No SAE baseline, no full multi-layer or individual-neuron scan, no causal-circuit claim, no
  hidden split, no confirmatory claim, no `CLAIMS.md` or Baseline 2026 change; envelope
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/mechanistic_component_pilot_v4.py \
  --out-result bench/results/wave5_u7_mechanistic_component_layer18_neurons_pilot_v5.json \
  --source-commit 7374da5 --seeds 7 --layer 18 --mlp-groups 16 \
  --doc bench/MECHANISTIC_PROBE_PILOT_V5.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u7_mechanistic_component_layer18_neurons_pilot_v5.json
python3 -m unittest bench.test_mechanistic_component_pilot_v5 bench.test_mechanistic_component_pilot_v4 bench.test_mechanistic_component_pilot_v3 -v
```
