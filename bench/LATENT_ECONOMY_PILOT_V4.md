# U4 Multi-Agent Latent Economy — yes/no candidate-scoring format pilot v4 (A-bias control)

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`LATENT_ECONOMY_PILOT_V5.md`](LATENT_ECONOMY_PILOT_V5.md) trains a 8-byte/sender
latent bus on frozen SmolLM2 contextual sender features: held-out mean family exact 0.533,
role 1.00, set 0.60, sum corr 0.979 / MAE 4.83 (exact 0.00) vs single/no-sender controls.
**Runner commit:** `cedc715` (`bench/latent_economy_yesno_pilot.py`)
**Result artifact:** `bench/results/wave5_u4_latent_economy_yesno_pilot_v4.json`
**Result SHA-256:** `f12cf52d5e51838325b711af34e807022d2aee25967a394c3b1fcb963242a896`
**Split hash:** `6757957c0bc846e4e9131ab0fd2a31b81c5173e23503fd05c011ffd145698210`

Follow-up to [`LATENT_ECONOMY_PILOT_V3.md`](LATENT_ECONOMY_PILOT_V3.md): controls the
A-option position bias observed in the A/B multiple-choice pilots by scoring each candidate
independently with a yes/no prompt. Development-only; no synergy, latent-bus, hidden-split, or
confirmatory claim.

## Harness

- **Tasks:** same `latent-economy-dev-v1-seed20261229` split (4 items/family → 12 items);
  option order alternates A/B but candidate prompts are position-free.
- **Model/readout:** cached `HuggingFaceTB/SmolLM2-135M` (30 layers, 576-D); for each item/mode
  two prompts are scored independently (one with the correct candidate value, one with the wrong
  candidate value): `margin = logit(" yes") − logit(" no")` at the final boundary (` yes` = 9805,
  ` no` = 787). Content preference = `margin(correct) − margin(wrong)`; choose correct if
  preference > 0, tie if 0, else wrong.
- **Modes:** `text_concat`, `single_sender_0`, `single_sender_1`, `no_sender`. **Accounting:**
  2 model calls/item, prompt bytes summed over both candidate prompts, sender fragment bytes
  summed over both prompts; not cost-matched.

## Results (12 items/mode; Wilson 95% CI)

| Mode | Accuracy | 95% CI | Ties | Calls/item | Prompt bytes/item | Fragment bytes/item | Correct mean margin | Wrong mean margin | Mean content preference |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `text_concat` | 0.5000 | [0.2538, 0.7462] | 0 | 2.0 | 471.1 | 88.0 | −0.032 | −0.065 | +0.033 |
| `single_sender_0` | 0.5000 | [0.2538, 0.7462] | 0 | 2.0 | 413.8 | 38.7 | −0.146 | −0.169 | +0.023 |
| `single_sender_1` | 0.5833 | [0.3195, 0.8067] | 0 | 2.0 | 413.1 | 38.0 | −0.171 | −0.239 | +0.068 |
| `no_sender` | 0.5000 | [0.2538, 0.7462] | 0 | 2.0 | 383.1 | 0.0 | −0.336 | −0.379 | +0.042 |

Per-family correct counts (of 4): `text_concat` 2/3/1 (sum/role/set); `single_sender_0` 2/3/1;
`single_sender_1` 2/4/1; `no_sender` 2/3/1.

## Findings

- **A-position bias is controlled but performance stays at chance:** all yes/no margins are
  slightly negative (model tends toward "no"), and content preference is tiny
  (+0.023…+0.068) with 0.50–0.5833 accuracy and zero ties. The single_sender_1 0.5833 is not
  distinguishable from chance on 12 items (CI includes 0.5).
- **Cross-format consistency:** the A/B pilots (SmolLM2 v2, Qwen v3) and this position-free
  yes/no pilot all stay at/near chance; the Qwen A-option bias was a format artifact, not task
  evidence, and removing it exposes no latent multi-sender capability in SmolLM2-135M.
- **Accounting is explicit:** yes/no format doubles calls to 2/item and sums prompt bytes over
  both candidates; no cost-matched or trained latent-bus claim is made.

## Limits and non-claims

- Development-only pilot: one 135M model, 12 synthetic tasks, single seed `[7]`, 2-call yes/no
  scoring; near-chance results with wide Wilson CIs and negative yes/no margins (a "no"-leaning
  calibration shift).
- No trained latent bus, no multi-agent synergy claim, no latent-mode result in this format,
  no hidden split, no `CLAIMS.md` or Baseline 2026 change; envelope `development_only = true`,
  `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/latent_economy_yesno_pilot.py \
  --out-result bench/results/wave5_u4_latent_economy_yesno_pilot_v4.json \
  --source-commit cedc715 --items-per-family 4 --seeds 7 \
  --doc bench/LATENT_ECONOMY_PILOT_V4.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u4_latent_economy_yesno_pilot_v4.json
python3 -m unittest bench.test_latent_economy_yesno_pilot bench.test_latent_economy_small_model_pilot -v
```
