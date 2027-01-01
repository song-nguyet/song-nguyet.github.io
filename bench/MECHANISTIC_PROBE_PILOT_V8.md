# U7 Mechanistic Probe v8 — Pythia-70M boundary-patching feasibility pilot

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`MECHANISTIC_PROBE_PILOT_V9.md`](MECHANISTIC_PROBE_PILOT_V9.md) adds the Qwen
layer-18 SAE baseline: top-k SAE trained on 384 train tokens (MSE 324.31→0.0282), best of 16
selected features Δ +0.0139 vs full +0.3162 / probe +0.2898 — no single-feature localization.
**Runner commit:** `663ee0d` (`bench/mechanistic_pythia_patching_pilot.py`)
**Result artifact:** `bench/results/wave5_u7_mechanistic_pythia70m_patching_pilot_v8.json`
**Result SHA-256:** `62467655f62dab9ea7b509d63840605e63f8ce6959237b3ba10c88d820a2ae5a`
**Split hash:** `fbe6c841349e2dd970be5a7e91887e370fb2a0528649cf20cfaf52292e4c9a8b`

Third-family boundary-patching follow-up to the Qwen/SmolLM2 pilots and the v7 Pythia-70M
readout-only check. Pinned `EleutherAI/pythia-70m` (`a39f36b1…`, GPT-NeoX 6 layers, 512-D,
8 heads, safetensors SHA-256 `ebfa4e2f…`) on the same 16 train / 12 held-out country-capital
facts with variable 12–15-token prompts; target ids ` yes` = 4754, ` no` = 642.

## Harness

- **Boundaries:** 1–6 (residual stream before each GPT-NeoX layer; boundary 6 is the residual
  before final LayerNorm and untied output head).
- **Patching:** last-token state of each corrupt prompt is patched with the clean last-token
  state via full vector, train-fit centroid probe direction, deterministic random unit
  direction (one seed), or no patch; patched sequence continues through remaining layers.
- **Readout:** direct final-token `logit(" yes") − logit(" no")`; direct final-norm/unembedding
  logit-lens baseline at each boundary. One seed `[7]`, no confidence interval.

## Reference readout (test 12 pairs)

Clean mean margin 1.3694, corrupt mean margin 1.3499, **mean gap +0.0195** (same as v7;
7/12 positive clean−corrupt pairs).

## Layer summary (mean delta vs corrupt on 12 held-out pairs)

| Boundary | Full patch | Probe direction | Random direction | Probe train / test acc | Logit-lens gap |
| ---: | ---: | ---: | ---: | :--- | ---: |
| 1 | +0.0037 | +0.0011 | −0.0001 | 0.563 / 0.417 | −0.0002 |
| 2 | +0.0050 | −0.0040 | +0.0019 | 0.500 / 0.500 | +0.0041 |
| 3 | +0.0180 | +0.0087 | +0.0080 | 0.531 / 0.542 | +0.0060 |
| 4 | +0.0127 | +0.0082 | +0.0107 | 0.563 / 0.500 | +0.0051 |
| 5 | +0.0140 | +0.0073 | +0.0147 | 0.625 / 0.542 | +0.0101 |
| 6 | +0.0195 | +0.0219 | −0.0060 | 0.656 / 0.500 | +0.0195 |

## Findings

- **No robust boundary-patching signal in Pythia-70M:** deltas are at most ~0.022 margin units
  versus Qwen2.5-0.5B's +0.316 at layer 18; most layers are ≤0.015.
- **Boundary 6 full patch is near-trivial:** replacing the final last-token residual with the
  clean one recovers exactly the reference gap (+0.0195); probe-direction projection at boundary
  6 reaches +0.0219 but the train-fit probe is only 0.656/0.500 train/test accuracy.
- **Random-direction control is comparable to probe direction at layers 3–5:** random delta is
  +0.0080/+0.0107/+0.0147 vs probe +0.0087/+0.0082/+0.0073; test probe accuracy stays near
  chance (0.417–0.542) across all boundaries. The weak v7 readout gap does not yield a
  patch-specific or localized effect.
- **Feasibility statement only:** Pythia-70M remains a weak-readout third family, not a
  robust positive patching second family; no SAE/head/neuron localization was run.

## Limits and non-claims

- Development-only single-model, single-template, single-seed boundary-patching pilot on
  variable 12–15-token prompts and 12 held-out pairs; no confidence interval, no SAE baseline,
  no head/MLP/neuron localization, no mechanistic/circuit claim, no hidden split, no privacy or
  security proof, no confirmatory claim, and no `CLAIMS.md` or Baseline 2026 change; envelope
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/mechanistic_pythia_patching_pilot.py \
  --out-result bench/results/wave5_u7_mechanistic_pythia70m_patching_pilot_v8.json \
  --source-commit 663ee0d --seeds 7

python3 bench/big_bets/validate_result.py bench/results/wave5_u7_mechanistic_pythia70m_patching_pilot_v8.json
python3 -m unittest bench.test_mechanistic_pythia_patching_pilot -v
```
