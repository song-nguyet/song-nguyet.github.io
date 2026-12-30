# U4 Multi-Agent Latent Economy — real small-model multi-sender feasibility pilot

**Status:** development-only pilot · 2026-12-30
**Follow-up:** [`LATENT_ECONOMY_PILOT_V3.md`](LATENT_ECONOMY_PILOT_V3.md) runs the same tasks with
Qwen2.5-0.5B: all modes 0.5000 accuracy, with text modes always predicting option A.
**Runner commit:** `c58c365` (`bench/latent_economy_small_model_pilot.py`)
**Result artifact:** `bench/results/wave5_u4_latent_economy_small_model_pilot_v2.json`
**Result SHA-256:** `b151b1187db4305da62a1fef5d46027f3c4ef03257b30b050bb71779424d50dc`
**Split hash:** `6757957c0bc846e4e9131ab0fd2a31b81c5173e23503fd05c011ffd145698210`

Follow-up to the U4 synthetic scaffold: uses a real cached small model
(`HuggingFaceTB/SmolLM2-135M`, revision `93efa2f0…`, pure NumPy, 30 layers, 576-D) to answer the
deterministic 3-family multi-sender tasks via two-option multiple-choice scoring.

## Harness

- **Tasks:** `latent-economy-dev-v1-seed20261229`, 4 items/family → 12 items; each item supplies
  sender fragments plus a correct answer and a deterministic wrong distractor. Option order
  alternates A/B by item index (6 items correct A, 6 correct B).
- **Readout:** final-boundary logit lens after all 30 layers + final RMSNorm + tied unembedding;
  margin = `logit(" A") − logit(" B")` (single-token option ids: ` A` = 330, ` B` = 389); predict
  A if margin > 0 else B. No generation or parsing.
- **Modes and accounting:**
  - `text_concat` — all sender fragments in one prompt (1 model call/task);
  - `single_sender_0`, `single_sender_1` — only fragment 0 / 1 in the prompt (1 call/task);
  - `no_sender` — no fragments (1 call/task);
  - `latent_mean_hidden` — untrained proxy: one forward pass per sender fragment, mean of raw
    float32 last-layer residual vectors (576-D), then the same A/B readout
    (`sender_count × 576 × 4` bytes/item).
- **Cost accounting is reported separately for each mode; modes are not call/byte matched.**
  Text prompt bytes include instructions/options; sender fragment bytes count only fragment text.

## Results (12 items/mode; Wilson 95% CI)

| Mode | Accuracy | 95% CI | Calls/item | Text prompt bytes/item | Fragment bytes/item | Latent bytes/item | Total bytes/item |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `text_concat` | 0.5833 | [0.3195, 0.8067] | 1.000 | 220.2 | 44.0 | 0.0 | 220.2 |
| `single_sender_0` | 0.6667 | [0.3906, 0.8619] | 1.000 | 191.6 | 19.3 | 0.0 | 191.6 |
| `single_sender_1` | 0.5000 | [0.2538, 0.7462] | 1.000 | 191.2 | 19.0 | 0.0 | 191.2 |
| `no_sender` | 0.5000 | [0.2538, 0.7462] | 1.000 | 176.2 | 0.0 | 0.0 | 176.2 |
| `latent_mean_hidden` | 0.4167 | [0.1933, 0.6805] | 2.333 | 0.0 | 0.0 | 5,376.0 | 5,376.0 |

Per-family correct counts (of 4): `text_concat` sum/role/set = 2/3/2; `single_sender_0` = 2/3/3;
`single_sender_1` = 2/2/2; `no_sender` = 2/2/2; `latent_mean_hidden` = 2/2/1.

## Findings

- **Weak/negative real-model feasibility at 135M:** accuracy stays near chance for every mode
  (0.42–0.67, all CIs overlapping 0.5 on 12 items). Concatenating both sender fragments
  (`text_concat` 0.5833) does not beat the single-fragment or no-sender controls, so this pilot
  provides no evidence of multi-sender combination benefit or synergy.
- **Untrained latent mean proxy is not viable as implemented:** averaging raw last-layer
  residuals across separately encoded sender fragments yields 0.4167 accuracy while requiring
  2.33 model calls/item and 5,376 bytes/item (float32 residual vectors), far above the text modes'
  ~176–220 prompt bytes and 1 call/item. No trained latent bus or cost-matched protocol was run.
- **Accounting is explicit:** calls and bytes are reported separately and modes are not
  cost-matched (`cost_matched = false`); the synthetic oracle `latent_bus` from the U4 scaffold
  remains a simulated exact-slot reference, not a real model channel.

## Limits and non-claims

- Development-only pilot: one 135M model, 12 synthetic tasks, two-option final-layer readout,
  alternating A/B order, single seed `[7]`; descriptive accuracy with Wilson CIs, no hidden split,
  no confirmatory claim.
- `latent_mean_hidden` is an untrained mean-of-residual proxy, not a trained latent communication
  protocol; no multi-agent synergy, real latent-bus, multimodal, or production claim; no
  `CLAIMS.md` or Baseline 2026 change; envelope `development_only = true`,
  `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/latent_economy_small_model_pilot.py \
  --out-result bench/results/wave5_u4_latent_economy_small_model_pilot_v2.json \
  --source-commit c58c365 --items-per-family 4 --seeds 7

python3 bench/big_bets/validate_result.py bench/results/wave5_u4_latent_economy_small_model_pilot_v2.json
python3 -m unittest bench.test_latent_economy_small_model_pilot bench.test_latent_economy -v
```
