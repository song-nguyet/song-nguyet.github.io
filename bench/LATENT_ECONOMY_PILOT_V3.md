# U4 Multi-Agent Latent Economy — Qwen2.5-0.5B multi-sender feasibility pilot

**Status:** development-only pilot · 2026-12-30
**Follow-up:** [`LATENT_ECONOMY_PILOT_V4.md`](LATENT_ECONOMY_PILOT_V4.md) controls the A-option
position bias with independent yes/no candidate scoring (2 calls/item): accuracy 0.50–0.5833,
tiny content preference, negative yes/no margins — still chance on SmolLM2-135M.
**Runner commit:** `a87f462` (`bench/latent_economy_small_model_pilot.py`)
**Result artifact:** `bench/results/wave5_u4_latent_economy_qwen_pilot_v3.json`
**Result SHA-256:** `46f91405cb6d792d65ca9d98a26e6dcf69be7a8ec3d9a872dbb364a119333dfd`
**Split hash:** `6757957c0bc846e4e9131ab0fd2a31b81c5173e23503fd05c011ffd145698210`

Follow-up to [`LATENT_ECONOMY_PILOT_V2.md`](LATENT_ECONOMY_PILOT_V2.md): runs the same 12
deterministic multi-sender tasks with a second, larger real small model
(`Qwen/Qwen2.5-0.5B`, revision `060db649…`, 24 layers, 896-D) using the same two-option
final-layer logit-lens readout and the same explicit call/byte accounting.

## Harness

- **Tasks:** `latent-economy-dev-v1-seed20261229`, 4 items/family → 12 items (3 families);
  option order alternates A/B by item index (6 correct A, 6 correct B); single seed `[7]`.
- **Readout:** boundary-24 logit-lens margin `logit(" A") − logit(" B")` (option token ids
  ` A` = 362, ` B` = 425) after all 24 layers + final RMSNorm + tied unembedding; predict A if
  margin > 0 else B.
- **Modes/accounting:** `text_concat` (all sender fragments, 1 call), `single_sender_0`,
  `single_sender_1`, `no_sender` (1 call each), and `latent_mean_hidden` (untrained proxy: one
  call per sender fragment, mean of raw float32 last-layer residual vectors of width 896, then the
  same A/B readout). Modes are not call/byte matched (`cost_matched = false`).

## Results (12 items/mode; Wilson 95% CI)

| Mode | Accuracy | 95% CI | Calls/item | Text prompt bytes/item | Fragment bytes/item | Latent bytes/item | Predicted-A rate |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `text_concat` | 0.5000 | [0.2538, 0.7462] | 1.000 | 220.2 | 44.0 | 0.0 | 1.000 |
| `single_sender_0` | 0.5000 | [0.2538, 0.7462] | 1.000 | 191.6 | 19.3 | 0.0 | 1.000 |
| `single_sender_1` | 0.5000 | [0.2538, 0.7462] | 1.000 | 191.2 | 19.0 | 0.0 | 1.000 |
| `no_sender` | 0.5000 | [0.2538, 0.7462] | 1.000 | 176.2 | 0.0 | 0.0 | 1.000 |
| `latent_mean_hidden` | 0.5000 | [0.2538, 0.7462] | 2.333 | 0.0 | 0.0 | 8,362.7 | 0.667 |

Per-family correct counts are 2/4 for every family and every mode. Text modes have positive mean
option margins (`+1.51` to `+1.65`) and always predict A; because correct options are balanced
6 A / 6 B, accuracy is exactly 0.5. The latent mean-hidden proxy predicts A on 2/3 of items and is
also 0.5000.

## Findings

- **Strong A-option bias, no task solving:** Qwen2.5-0.5B's text-mode logit-lens readout always
  selects option A regardless of the sender facts, so accuracy is chance (0.5000) on the balanced
  option set; it shows no evidence of combining sender fragments.
- **Untrained latent mean-hidden proxy remains at chance** (0.5000) while costing 2.33 calls/item
  and 8,362.7 bytes/item (float32 896-D residual vectors), versus ~176–220 prompt bytes and 1 call
  for text modes.
- **Cross-model consistency:** both SmolLM2-135M (v2: 0.42–0.67) and Qwen2.5-0.5B (v3: 0.50 for
  all modes) stay at/near chance on these tasks; no multi-sender synergy or latent-bus benefit is
  demonstrated.
- **Accounting is explicit:** calls and bytes are reported separately; modes are not cost-matched
  and no claim of matched-cost latent communication is made.

## Limits and non-claims

- Development-only pilot: one 0.5B model, 12 synthetic tasks, single seed `[7]`, two-option
  final-layer readout with alternating A/B order; strong A-bias is a pilot-specific confound.
- `latent_mean_hidden` is an untrained mean-of-residual proxy, not a trained latent communication
  protocol; no multi-agent synergy, latent-bus, or confirmatory claim; no hidden split, no
  `CLAIMS.md` or Baseline 2026 change; envelope `development_only = true`,
  `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/latent_economy_small_model_pilot.py \
  --out-result bench/results/wave5_u4_latent_economy_qwen_pilot_v3.json \
  --source-commit a87f462 --items-per-family 4 --seeds 7 \
  --model qwen --doc bench/LATENT_ECONOMY_PILOT_V3.md

python3 bench/big_bets/validate_result.py bench/results/wave5_u4_latent_economy_qwen_pilot_v3.json
python3 -m unittest bench.test_latent_economy_small_model_pilot bench.test_latent_economy -v
```
