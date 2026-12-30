# U7 Mechanistic Probe — real-model activation-patching feasibility pilot

**Status:** development-only pilot · 2026-12-30
**Expanded follow-up:** [`MECHANISTIC_PROBE_PILOT_V2.md`](MECHANISTIC_PROBE_PILOT_V2.md) adds a
second model family (SmolLM2-135M), 12 held-out facts and a logit-lens readout baseline.
**Runner commit:** `6c9d472` (`bench/mechanistic_patching_pilot.py`)
**Result artifact:** `bench/results/wave5_u7_mechanistic_patching_pilot_v1.json`
**Result SHA-256:** `74b3edc2dd02452c817ce194e2bdb1d7394756ae023ef420351663820fae8514`
**Split hash:** `7bb5e3fe74eeb2fd3e6a1d83d0861bb9b42ebf5c9aa3699d169bc94dab2a86d7`

## Harness

Real `Qwen/Qwen2.5-0.5B` BF16 weights, pure-numpy layer-streaming runtime on the Android CPU
device (no PyTorch/transformers). Prompt template:

`Is the capital of {country} {stated_capital}? Answer yes or no.`

- 8 train country-capital facts → 16 train prompts (true + false).
- 6 held-out country-capital facts → 12 test prompts (true + false).
- Clean/corrupt pairs share the exact prompt token length (12 tokens) and differ only in the
  capital token; target tokens are ` yes` (id 9834) and ` no` (id 902).
- Readout margin = `logit(" yes") - logit(" no")` at the final prompt token.
- At layer boundaries `6, 12, 18, 23` (residual stream before layer L), the false prompt's
  **last-token** residual is patched with a signal from the true prompt:
  - `full_patch`: replace the whole last-token vector;
  - `probe_direction_patch`: replace only its projection on the centroid-difference probe
    direction `unit(mean_clean − mean_corrupt)` fit on train prompts at that layer;
  - `random_direction_patch`: replace only its projection on a deterministic random unit
    direction per held-out pair;
  - `no_patch`: false prompt unchanged.
- Runtime: 106.9 s; one seed (`7`), no confidence intervals, one model/template.

## Reference margins (full 24-layer model)

| Reference | Mean margin |
| :--- | ---: |
| Clean (true) prompts | 1.1898 |
| Corrupt (false) prompts | 0.6743 |
| Mean clean−corrupt gap | 0.5155 |

One of six held-out pairs (`Turkey/Ankara vs Lisbon`) has a negative clean−corrupt gap
(`−0.1979`); per-pair normalized recovery is unstable on such pairs (see caveats).

## Probe readout on held-out prompts

| Boundary layer | Train accuracy | Held-out accuracy |
| :---: | ---: | ---: |
| 6 | 0.6875 | 0.4167 |
| 12 | 0.9375 | 1.0000 |
| 18 | 1.0000 | 0.9167 |
| 23 | 1.0000 | 0.9167 |

## Activation-patching results (mean over 6 held-out false prompts)

| Layer | Mode | Mean margin | Δ vs corrupt | Δ / mean clean−corrupt gap |
| :---: | :--- | ---: | ---: | ---: |
| 6 | `full_patch` | 0.6809 | +0.0066 | +0.013 |
| 6 | `probe_direction_patch` | 0.6706 | −0.0038 | −0.007 |
| 6 | `random_direction_patch` | 0.6753 | +0.0009 | +0.002 |
| 6 | `no_patch` | 0.6743 | 0.0000 | 0.000 |
| 12 | `full_patch` | 0.6547 | −0.0196 | −0.038 |
| 12 | `probe_direction_patch` | 0.6375 | −0.0368 | −0.071 |
| 12 | `random_direction_patch` | 0.6778 | +0.0034 | +0.007 |
| 12 | `no_patch` | 0.6743 | 0.0000 | 0.000 |
| 18 | `full_patch` | 1.0223 | +0.3480 | +0.675 |
| 18 | `probe_direction_patch` | 0.9807 | +0.3063 | +0.594 |
| 18 | `random_direction_patch` | 0.6775 | +0.0031 | +0.006 |
| 18 | `no_patch` | 0.6743 | 0.0000 | 0.000 |
| 23 | `full_patch` | 1.2006 | +0.5262 | +1.021 |
| 23 | `probe_direction_patch` | 1.1484 | +0.4740 | +0.920 |
| 23 | `random_direction_patch` | 0.6519 | −0.0224 | −0.043 |
| 23 | `no_patch` | 0.6743 | 0.0000 | 0.000 |

## Interpretation and limits

- **Feasibility signal at late layers:** at boundaries 18 and 23, patching the last-token residual
  along the one-dimensional centroid probe direction recovers most of the clean−corrupt margin
  (Δ +0.31 / +0.47; 0.59× / 0.92× the mean gap), comparable to full last-token patching
  (Δ +0.35 / +0.53). Random directions stay near zero (Δ +0.003 / −0.022).
- **Middle-layer last-token patches do not help:** layers 6 and 12 are flat or slightly negative
  despite high held-out probe accuracy at 12. Patching only the final token at layer 12 does not
  reproduce the clean model's earlier-token context, so probe decodability is not sufficient for
  this patch site; this is an honest negative/neutral result for those layers.
- **Non-claims:** development-only small-sample feasibility pilot (6 held-out pairs, single model,
  single template, one seed, last-token patch only); **no SAE baseline**, no head/MLP localization,
  no general mechanistic-interpretability or "real circuit" claim, no hidden split, no confidence
  intervals, no confirmatory claim, and no `CLAIMS.md` / Baseline 2026 change.
- Per-pair `mean_recovery_fraction` in the JSON averages pair-wise `delta / gap`; with one negative
  gap pair it can diverge from the ratio of means shown in the table, so raw Δ and Δ/gap above are
  the primary descriptive summaries.

## Reproduce

```bash
python3 bench/mechanistic_patching_pilot.py \
  --out-result bench/results/wave5_u7_mechanistic_patching_pilot_v1.json \
  --source-commit 6c9d472 --seeds 7 --layers 6 12 18 23

python3 bench/big_bets/validate_result.py bench/results/wave5_u7_mechanistic_patching_pilot_v1.json
python3 -m unittest bench.test_mechanistic_patching_pilot bench.test_mechanistic_probe -v
```
