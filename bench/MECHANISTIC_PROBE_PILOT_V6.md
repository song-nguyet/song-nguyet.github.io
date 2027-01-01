# U7 Mechanistic Probe v6 — layer-18 top-16 individual MLP neuron scan

**Status:** development-only pilot · 2026-12-30
**Follow-up:** [`MECHANISTIC_PROBE_PILOT_V7.md`](MECHANISTIC_PROBE_PILOT_V7.md) checks a third
architecture family (Pythia-70M) at readout only: weak positive clean−corrupt gap (+0.0514
train 12/16; +0.0195 held-out 7/12), no patching/SAE.
**Runner commit:** `1b73230` (`bench/mechanistic_component_pilot_v4.py`)
**Result artifact:** `bench/results/wave5_u7_mechanistic_component_layer18_individual_neurons_pilot_v6.json`
**Result SHA-256:** `8969981de6f1d7ca39cc69757009220e91e9053638961d2da5f15e06203320f5`
**Split hash:** `ec1265bb57ce2fa1b88a438bf35dbf854ebc0f9a4e5911ace2b46cf8e3face67`

Follow-up to [`MECHANISTIC_PROBE_PILOT_V5.md`](MECHANISTIC_PROBE_PILOT_V5.md): drills into
individual MLP neurons at layer 18 for the top-16 candidate units selected on **training pairs
only** by absolute mean projection of their activation-difference contribution onto the
train-fit probe direction. Each selected neuron is patched individually at the last prompt token
and continued through layers 19–23 on the 12 held-out pairs. Development-only; no SAE baseline or
causal-circuit claim.

## Harness

- **Model/split:** `Qwen/Qwen2.5-0.5B`, same 16 train / 12 held-out facts and 12-token template;
  target tokens ` yes` = 9834, ` no` = 902.
- **Candidate selection:** for each of the 4864 SwiGLU intermediate units, score =
  mean over train pairs of `(act_clean − act_corrupt) × (down_column · probe_direction)`; select
  the 16 units with largest `|score|`. Selection uses training pairs only; patches are evaluated
  on held-out pairs. This is a top-16 subset, not an exhaustive 4864-neuron scan.
- **Controls:** v4 layer-18 full/probe/head components on the same run; component reconstruction
  max absolute difference **0.0**.
- **Runtime:** 3 min 33 s; single seed `[7]`; no confidence interval.

## Layer/head controls (same run)

| Component | Mean margin | Mean Δ | Positive pairs |
| :--- | ---: | ---: | ---: |
| `full_patch` (layer 18) | 1.2159 | +0.3162 | 12/12 |
| `probe_direction_patch` (layer 18) | 1.1895 | +0.2898 | 11/12 |
| `attn_head_02` | 0.9663 | +0.0667 | 11/12 |
| `attn_all_heads` | 0.9411 | +0.0414 | 12/12 |

## Top-16 individual neuron patches (layer 18, 12 held-out pairs)

| Rank | Neuron index | Train selection score | Mean margin | Mean Δ | Positive pairs |
| :---: | ---: | ---: | ---: | ---: | ---: |
| 02 | 2617 | +0.01121 | 0.9396 | +0.0399 | 11/12 |
| 03 | 150 | +0.00948 | 0.9059 | +0.0063 | 9/12 |
| 13 | 1798 | −0.00398 | 0.9031 | +0.0034 | 11/12 |
| 09 | 4068 | +0.00445 | 0.9012 | +0.0016 | 11/12 |
| 08 | 4094 | −0.00477 | 0.9010 | +0.0013 | 10/12 |
| 14 | 4694 | −0.00390 | 0.9000 | +0.0003 | 6/12 |
| 11 | 1995 | +0.00409 | 0.8988 | −0.0009 | 4/12 |
| 15 | 1956 | −0.00377 | 0.8987 | −0.0010 | 3/12 |
| 06 | 1443 | −0.00501 | 0.8986 | −0.0011 | 1/12 |
| 12 | 3393 | −0.00407 | 0.8985 | −0.0012 | 4/12 |
| 07 | 2777 | +0.00477 | 0.8965 | −0.0032 | 2/12 |
| 01 | 2244 | −0.01301 | 0.8955 | −0.0041 | 1/12 |
| 04 | 4249 | −0.00866 | 0.8950 | −0.0047 | 0/12 |
| 05 | 4222 | −0.00510 | 0.8950 | −0.0047 | 3/12 |
| 10 | 4441 | −0.00423 | 0.8866 | −0.0131 | 4/12 |
| 00 | 3053 | −0.01410 | 0.8482 | −0.0515 | 1/12 |

## Findings

- **One individual neuron shows a modest positive patching effect:** neuron 2617
  (`mlp_neuron_02`) reaches Δ **+0.0399** (11/12 positive), larger than the best 304-unit group
  (+0.0365) but below the best attention head (`attn_head_02`, +0.0667) and far below full
  residual (+0.3162) or probe-direction (+0.2898) patches.
- **Most selected candidates are negligible or negative:** 15 of 16 top-projection neurons have
  |Δ| ≤ 0.013; the largest-magnitude training-score candidate (neuron 3053, rank 00) gives
  Δ −0.0515 (1/12 positive). Train-projection magnitude does not reliably predict held-out
  positive patching effect.
- **No individual-neuron localization claim:** even the best neuron explains only ~12.6% of the
  full residual patch and ~13.8% of the probe-direction patch; this top-16 subset does not
  exhaust the 4864 intermediate units or other layers, and no SAE feature analysis was run.

## Limits and non-claims

- Development-only single-model, single-template, single-seed pilot; only 16 of 4864 MLP units
  are scanned (chosen by training projection), patches at layer 18 last prompt token with
  continuation through layers 19–23; descriptive margins without confidence intervals.
- No SAE baseline, no exhaustive individual-neuron or multi-layer scan, no causal-circuit claim,
  no hidden split, no confirmatory claim, no `CLAIMS.md` or Baseline 2026 change; envelope
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/mechanistic_component_pilot_v4.py \
  --out-result bench/results/wave5_u7_mechanistic_component_layer18_individual_neurons_pilot_v6.json \
  --source-commit 1b73230 --seeds 7 --layer 18 --neuron-top-k 16 \
  --doc bench/MECHANISTIC_PROBE_PILOT_V6.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u7_mechanistic_component_layer18_individual_neurons_pilot_v6.json
python3 -m unittest bench.test_mechanistic_component_pilot_v6 bench.test_mechanistic_component_pilot_v5 bench.test_mechanistic_component_pilot_v4 -v
```
