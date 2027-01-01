# U4 Multi-Agent Latent Economy — trained/cost-matched latent-bus pilot v5

**Status:** development-only pilot · 2027-01-01
**Follow-up:** [`LATENT_ECONOMY_PILOT_V6.md`](LATENT_ECONOMY_PILOT_V6.md) adds the held-out LLM
text-receiver baseline on the same 60 items: SmolLM2 text_concat 0.45 [0.33,0.58], single
0.40/0.55, no_sender 0.50 (prompt 220.9 bytes/item) — near chance vs latent role 1.00/set 0.60.
**Runner commit:** `a653867` (`bench/latent_economy_trained_bus_pilot.py`)
**Result artifact:** `bench/results/wave5_u4_latent_economy_trained_bus_v5.json`
**Result SHA-256:** `17cb2a0d36d8ab61af10d231d1f19668399f89fb4357f39c5ad0d3da168c3b1d`
**Split hash:** `75ceac554da3e10d0d438ef8fc2b853616f48557577bcc4d5bcc9eeb1b1e8afa`

Follow-up to [`LATENT_ECONOMY_PILOT_V4.md`](LATENT_ECONOMY_PILOT_V4.md): trains a neural
latent-bus protocol instead of using the untrained mean-hidden proxy, with a fixed payload
budget matching the U4 scaffold (`LATENT_BYTES_PER_SENDER = 8`). Development-only; no LLM
text-receiver baseline in this run, no multi-agent synergy claim, no confirmatory claim.

## Harness

- **Splits:** train seed `20261230` (60 items/family = 180 items), held-out test seed `20261231`
  (20 items/family = 60 items); deterministic U4 3-family multi-sender tasks
  (`sum_chain`, `role_permutation`, `set_intersection`).
- **Sender features:** frozen `HuggingFaceTB/SmolLM2-135M` final-layer mean-pooled contextual
  hidden state of each sender fragment (L2-normalized, 576-D); no model fine-tuning.
- **Trained protocol (per family):** linear encoder with slot one-hot → **4-D latent**
  (test-time cast to **float16 = 8 bytes/sender**); receiver tanh MLP (hidden 32) over 3×4-D
  slots; full-batch Adam (`lr 0.01`, 400 epochs, seed `7`). Training final losses: sum MSE
  0.000717, role CE 0.000182, set CE 0.000936; train exact accuracy 0.00 / 1.00 / 1.00.
- **Modes (same trained receiver):** `latent_bus` (all senders), `single_sender_0`,
  `single_sender_1`, `no_sender` (zero latents).

## Results (20 held-out items/family)

| Mode | Mean family exact acc | Sum exact / MAE / corr / ±5 | Role acc | Set acc | Latent bytes/item | Text fragment bytes/item | Encoder calls/item |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `latent_bus` | **0.5333** | 0.00 / **4.83** / **0.979** / 0.60 | **1.00** | **0.60** | 18.67 | 44.85 | 2.333 |
| `single_sender_0` | 0.2167 | 0.00 / 25.49 / 0.623 / 0.10 | 0.30 | 0.35 | 8.00 | 19.75 | 1.000 |
| `single_sender_1` | 0.2667 | 0.00 / 21.53 / 0.440 / 0.05 | 0.50 | 0.30 | 8.00 | 19.55 | 1.000 |
| `no_sender` | 0.1667 | 0.00 / 24.07 / 0.000 / 0.05 | 0.35 | 0.15 | 0.00 | 0.00 | 0.000 |

Wilson 95% CIs for `latent_bus`: role 1.00 [0.839, 1.000], set 0.60 [0.387, 0.781], sum exact
0.00 [0.000, 0.161].

## Findings

- **Trained latent bus carries usable multi-sender task information at the scaffold byte
  budget:** role accuracy 1.00 vs 0.30/0.50/0.35 controls; set accuracy 0.60 vs 0.35/0.30/0.15;
  sum continuous signal MAE 4.83 / correlation 0.979 vs 0.44–0.62 / MAE 21.5–25.5 for
  single-sender controls and zero correlation for no-sender. Multi-sender latents beat
  single-sender and no-sender controls under the same trained receiver.
- **Sum exact-match remains unsolved by the regression head:** train and test exact accuracy
  are both 0.00 despite strong rank/linear correlation and 0.60 tolerance-±5 accuracy; exact
  discrete addition is not achieved by this 4-D float16 regression protocol. Role and set are
  exact on train (1.00) and 1.00/0.60 on held-out test.
- **Cost accounting favors the latent budget:** 8 bytes/sender (4×float16) matches the scaffold
  `LATENT_BYTES_PER_SENDER=8` and averages 18.67 latent bytes/item vs 44.85 bytes/item for
  sender-fragment UTF-8 text on the same items; receiver head executes one small MLP pass per
  item in addition to 2.33 cached-model sender forwards/item. `cost_matched = true` relative to
  the sender-fragment budget; **no full LLM text receiver was run in this pilot**, so this is
  feasibility, not a text-vs-latent superiority or synergy claim.
- **Feasibility statement:** a trained latent bus is viable on this synthetic task suite at
  8 bytes/sender for role/set and continuous sum information, with clear remaining limits on
  exact sum decoding and no hidden-split/confirmatory claim.

## Limits and non-claims

- Development-only: one 135M model providing frozen contextual sender features, 60 train / 20
  test items per family, one training seed `[7]`, synthetic 3-family tasks, test-time float16
  quantization, per-family encoders/receivers; no LLM text-receiver baseline, no hidden split,
  no multi-agent synergy claim, no general latent-interoperability claim, no confirmatory claim,
  and no `CLAIMS.md` or Baseline 2026 change; envelope `development_only = true`,
  `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/latent_economy_trained_bus_pilot.py \
  --out-result bench/results/wave5_u4_latent_economy_trained_bus_v5.json \
  --source-commit a653867 --seeds 7

python3 bench/big_bets/validate_result.py bench/results/wave5_u4_latent_economy_trained_bus_v5.json
python3 -m unittest bench.test_latent_economy_trained_bus_pilot -v
```
