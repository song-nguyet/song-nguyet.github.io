# U4 Multi-Agent Latent Economy — held-out LLM text-receiver baseline v6

**Status:** development-only pilot · 2027-01-01
**Runner commit:** `ce0e720` (`bench/latent_economy_text_baseline_pilot.py`)
**Result artifact:** `bench/results/wave5_u4_latent_economy_text_baseline_v6.json`
**Result SHA-256:** `acae494c9cbeac43890d59e1d7e4b7885f765f8ee237e86c3113d8a91648d4da`
**Split hash:** `9119431dfb812e28fbd753f057e39e33d5a69c1fb82df696d0b868bc0bd331d6`

Follow-up to [`LATENT_ECONOMY_PILOT_V5.md`](LATENT_ECONOMY_PILOT_V5.md): runs the frozen
SmolLM2-135M as an actual text-prompt receiver on the **same held-out split** (`seed=20261231`,
20 items/family = 60 items) used by the v5 trained latent bus. Development-only; no latent mode
rerun in this artifact, no synergy claim, no confirmatory claim.

## Harness

- **Tasks:** held-out U4 3-family tasks (`sum_chain`, `role_permutation`, `set_intersection`),
  20 items/family, seed `20261231`; option order alternates A/B by item index.
- **Text receiver:** cached `HuggingFaceTB/SmolLM2-135M` (30 layers, 576-D), full multiple-choice
  prompt per item (one full-sequence forward pass); readout margin = `logit(" A") − logit(" B")`
  at the final prompt position (` A` = 330, ` B` = 389); predict A if margin > 0 else B.
- **Modes:** `text_concat`, `single_sender_0`, `single_sender_1`, `no_sender`.

## Results (60 held-out items; Wilson 95% CI)

| Mode | Accuracy | 95% CI | Predicted A-rate | Mean margin | Prompt bytes/item | Fragment bytes/item | Prompt tokens |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `text_concat` | 0.4500 (27/60) | [0.331, 0.575] | 0.583 | +0.111 | 220.92 | 44.85 | 63.8 |
| `single_sender_0` | 0.4000 (24/60) | [0.286, 0.526] | 0.633 | +0.098 | 191.82 | 19.75 | 53.2 |
| `single_sender_1` | 0.5500 (33/60) | [0.425, 0.669] | 0.583 | +0.025 | 191.62 | 19.55 | 53.0 |
| `no_sender` | 0.5000 (30/60) | [0.377, 0.623] | 0.233 | −0.398 | 176.07 | 0.00 | 46.8 |

Per-family accuracy (`sum_chain` / `role_permutation` / `set_intersection`):
`text_concat` 0.50/0.35/0.50; `single_sender_0` 0.50/0.40/0.30; `single_sender_1`
0.50/0.45/0.70; `no_sender` 0.50/0.50/0.50. All CIs overlap chance; `sum_chain` is exactly
10/20 in every mode.

## Findings

- **LLM text receiver is near chance on the held-out multi-sender split:** 0.40–0.55 overall,
  no mode clears chance; adding both sender fragments (`text_concat` 0.45) does not beat the
  no-sender control (0.50). Role/set categories remain at 0.30–0.70 with small n=20/family.
- **Position bias persists in text modes:** predicted A-rate is 0.583–0.633 for text modes yet
  no-sender is 0.233 despite alternating correct A/B order; accuracy still hovers at chance,
  consistent with the earlier A/B-format artifacts in v2/v3.
- **Comparison with v5 trained latent bus on identical items:** v5 reported mean family exact
  0.533 (role 1.00, set 0.60, sum corr 0.979 / exact 0.00) at 18.67 latent bytes/item and
  2.33 encoder forwards + 1 receiver head per item; this text baseline uses 176–221 prompt
  bytes/item and one full 30-layer forward item, with accuracy 0.40–0.55. The latent bus's
  role/set advantage is against a near-chance LLM text receiver under this readout, but the two
  protocols are not cost-matched (different receiver/training/bytes) and sum exact remains 0.00
  for the latent regression head.
- **Feasibility statement only:** this establishes the text baseline on the same held-out split;
  no multi-agent synergy, general latent-protocol, or confirmatory claim.

## Limits and non-claims

- Development-only: one 135M model, 60 synthetic held-out tasks, single seed `[7]`, two-option
  final-layer readout with alternating order, one text full pass/item; no latent mode rerun in
  this artifact, no LLM generation, no cost-matched claim, no hidden split, no confirmatory
  claim, and no `CLAIMS.md` or Baseline 2026 change; envelope `development_only = true`,
  `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/latent_economy_text_baseline_pilot.py \
  --out-result bench/results/wave5_u4_latent_economy_text_baseline_v6.json \
  --source-commit ce0e720 --seeds 7

python3 bench/big_bets/validate_result.py bench/results/wave5_u4_latent_economy_text_baseline_v6.json
python3 -m unittest bench.test_latent_economy_text_baseline_pilot -v
```
