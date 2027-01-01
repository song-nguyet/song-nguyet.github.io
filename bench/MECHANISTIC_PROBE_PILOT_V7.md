# U7 Mechanistic Probe v7 — Pythia-70M clean/corrupt readout feasibility pilot

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`MECHANISTIC_PROBE_PILOT_V8.md`](MECHANISTIC_PROBE_PILOT_V8.md) runs boundary
patching at Pythia boundaries 1–6: tiny deltas (max +0.0219), random control comparable to
probe at layers 3–5, probe test accuracy 0.417–0.542 — no robust patching signal.
**Runner commit:** `de8710c` (`bench/mechanistic_pythia_readout_pilot.py`)
**Result artifact:** `bench/results/wave5_u7_mechanistic_pythia70m_readout_pilot_v7.json`
**Result SHA-256:** `d4aee6dbbd2d14189fb7b91f00e340b6f1945abfdd2d6439b8a0755f291a64e1`
**Split hash:** `91be606b8af29fb9e9b9dfd4352bc6cd123e605b00ae8cbc08cc0255ccb00e03`

Third-family check for the U7 country-capital task: pinned `EleutherAI/pythia-70m`
(`a39f36b1…`, GPT-NeoX 6 layers, 512-D, pure-numpy engine, safetensors SHA-256 `ebfa4e2f…`)
on the same 16 train / 12 held-out facts and template as the Qwen/SmolLM2 pilots. This pilot
measures only the direct final-token readout (no boundary patching, centroid probe, or SAE).

## Harness

- **Model:** `EleutherAI/pythia-70m`, 6 layers / 512-D / 8 heads; pinned checkpoint manifest and
  safetensors SHA-256 verified on load.
- **Readout:** direct final-token `logit(" yes") − logit(" no")` after the full 6-layer forward
  (target token ids: ` yes` = 4754, ` no` = 642). Prompt token lengths are **12–15** (variable,
  unlike the 12-token Qwen split).
- **Facts:** same 16 train / 12 held-out country-capital facts; one seed `[7]`; no confidence
  interval.

## Results

| Split | Pairs | Clean mean margin | Corrupt mean margin | Mean gap (clean−corrupt) | Positive-gap pairs |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Train | 16 | 1.4255 | 1.3741 | **+0.0514** | 12/16 |
| Held-out | 12 | 1.3694 | 1.3499 | **+0.0195** | 7/12 |

## Findings

- **Weak positive readout direction in a third architecture family:** Pythia-70M shows a tiny
  positive mean clean−corrupt margin gap on train (+0.0514, 12/16) and held-out (+0.0195, 7/12),
  compared with Qwen2.5-0.5B (+0.4765 held-out gap, v2/v3) and SmolLM2-135M's negative gap
  (−0.2194, 7/12 negative, v2).
- **Gap is very small and not a strong second positive family for mechanistic patching:** both
  clean and corrupt prompts have positive margins (~1.3–1.4), so the gap is only ~1–4% of the
  margin scale and held-out pair direction is only 7/12 positive. Boundary patching/probe
  localization on Pythia was not run; no SAE baseline was run.
- **Feasibility statement only:** this establishes that the readout metric can be evaluated
  on a GPT-NeoX third family with a positive sign, but does not establish robust factual
  representation or a patchable circuit in Pythia-70M.

## Limits and non-claims

- Development-only single-model, single-template, single-seed readout pilot: no boundary
  patching, no centroid probe, no SAE baseline, no mechanistic/circuit claim, no confidence
  interval; variable 12–15-token prompts and a small held-out sample (7/12 positive pairs).
- No hidden split, no privacy/security proof, no confirmatory claim, no `CLAIMS.md` or Baseline
  2026 change; envelope `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/mechanistic_pythia_readout_pilot.py \
  --out-result bench/results/wave5_u7_mechanistic_pythia70m_readout_pilot_v7.json \
  --source-commit de8710c --seeds 7

python3 bench/big_bets/validate_result.py bench/results/wave5_u7_mechanistic_pythia70m_readout_pilot_v7.json
python3 -m unittest bench.test_mechanistic_pythia_readout_pilot -v
```
