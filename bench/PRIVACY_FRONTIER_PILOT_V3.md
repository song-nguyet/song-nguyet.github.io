# U8 Privacy–Utility–Detectability — real-embedding adaptive-attacker pilot v3

**Status:** development-only pilot · 2026-12-30
**Follow-up:** [`PRIVACY_FRONTIER_PILOT_V4.md`](PRIVACY_FRONTIER_PILOT_V4.md) adds contextual
hidden states, nonlinear cluster scrub / PCA truncation defenses, and a percentile-vs-BCa
coverage comparison (BCa 0.8000 vs percentile 0.7667 at nominal 0.95).
**Runner commit:** `1d7df22` (`bench/privacy_embedding_pilot.py`)
**Frozen threat model:** `bench/splits/u8_privacy_embedding_threat_model_v3.json`
**Threat-model SHA-256:** `938bfa36c96b45a495d9dceb3beb9cd8fa7dd279b9550595b8f0d322b02b4abb`
**Result artifact:** `bench/results/wave5_u8_privacy_embedding_pilot_v3.json`
**Result SHA-256:** `be359d90c72bd2a1e8cb633dd215eebc10d58ff04ed3b9e6be375cbb5dc0616a`

Follow-up to [`PRIVACY_FRONTIER_PILOT_V2.md`](PRIVACY_FRONTIER_PILOT_V2.md): replaces the
synthetic 5-D feature channel with a **real pretrained embedding channel**, broadens the adaptive
attacker family, and adds an explicit bootstrap calibration-coverage check. Frozen parameters
were used exactly (empty `deviations`).

## Harness

- **Real embedding channel:** mean-pooled token embeddings from the cached
  `HuggingFaceTB/SmolLM2-135M` BF16 safetensors embedding table (576-D, L2-normalized; real
  pretrained token vectors, not contextual hidden states). Templated synthetic text records:
  `Case {idx}: an application from {country} was {status_word} by the review board.`
  with independent balanced utility label `y` (status words) and sensitive label `s` (country
  group), 240 train / 120 test rows per seed, seeds `[7, 11, 13]`.
- **Defense:** train-fit unit sensitive mean-difference direction `v`; erasure
  `x' = x − α (x·v) v` for α ∈ `[0.0, 0.25, 0.5, 0.75, 1.0]`. Utility label `y` is predicted by
  nearest-centroid accuracy on defended embeddings.
- **Attackers:** fixed nearest-centroid leakage attacker plus four defense-aware adaptive
  attackers — diagonal Gaussian NB, standardized ridge linear (λ=1.0), standardized L2 logistic
  regression (λ=1.0, 300 gradient steps), and k=5 cosine kNN.
- **Intervals:** 200-resample percentile bootstrap over held-out rows per seed (AUC resampling
  stratified by sensitive label), pooled across seeds, 95% confidence.
- **Coverage check:** 60 independent synthetic 5-D Gaussian replicates (n_train=120, n_test=60,
  100 bootstrap resamples) checking whether each 95% bootstrap CI for NB AUC contains an
  independent large-sample reference NB AUC (2,000 train / 2,000 test rows; reference 0.9849).

## Results (mean over 3 seeds; 95% pooled bootstrap CI)

| Strength α | Utility | Fixed AUC | NB AUC | Ridge AUC | Logistic AUC | kNN AUC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 1.0000 | 0.9820 [0.944, 1.000] | 0.9820 [0.945, 1.000] | 1.0000 [1.000, 1.000] | 1.0000 [1.000, 1.000] | 0.9595 [0.919, 0.989] |
| 0.25 | 1.0000 | 0.9820 [0.945, 1.000] | 0.9820 [0.949, 1.000] | 1.0000 [1.000, 1.000] | 1.0000 [1.000, 1.000] | 0.9079 [0.846, 0.963] |
| 0.50 | 1.0000 | 0.9820 [0.946, 1.000] | 0.9820 [0.948, 1.000] | 1.0000 [1.000, 1.000] | 1.0000 [1.000, 1.000] | 0.8159 [0.730, 0.905] |
| 0.75 | 1.0000 | 0.9820 [0.947, 1.000] | 0.9820 [0.944, 1.000] | 1.0000 [1.000, 1.000] | 1.0000 [1.000, 1.000] | 0.7425 [0.624, 0.831] |
| 1.00 | 1.0000 | 0.4236 [0.317, 0.515] | 0.4867 [0.436, 0.541] | 0.4787 [0.188, 0.686] | 0.5506 [0.318, 0.773] | 0.7109 [0.592, 0.820] |

On the Pareto frontier (maximize utility; minimize all leakage AUCs), only `defense_1.00` is
non-dominated: utility stays 1.0 at every strength, linear attackers stay at ~0.98–1.0 until the
direction is fully removed at α=1.0, and only α=1.0 reduces fixed/NB/ridge/logistic AUCs to
~0.42–0.55.

## Calibration coverage check

- Reference NB AUC from the independent 2,000-row train/test draw: **0.9849**.
- Across 60 independent 120/60 replicates with 100-resample percentile bootstrap CIs
  (mean CI width 0.0328): **46/60 = 0.7667** of intervals contained the reference value.
- The nominal 95% interval under-covers by ~18 percentage points in this check. The bootstrap
  intervals reported above are therefore descriptive only and should **not** be treated as
  calibrated uncertainty; this check uses the synthetic v2 Gaussian generator, not the embedding
  channel.

## Findings

- **Real token embeddings make the sensitive label nearly linearly separable** (NB/ridge/logistic
  AUC 0.98–1.00 at α=0; fixed/kNN 0.96–0.98) with utility 1.0; partial linear projection removal
  does not weaken adaptive linear attackers (they can rescale the remaining component), while
  kNN leakage declines gradually (0.96 → 0.74 from α=0 to 0.75).
- **Full linear erasure still leaves residual leakage:** at α=1.0, fixed/NB/ridge/logistic
  attackers fall to 0.42–0.55 and utility remains 1.0, but the cosine kNN attacker retains
  0.7109 AUC [0.592, 0.820]. Linear concept erasure does not remove residual local/nonlinear
  structure in mean-pooled embeddings.
- **Intervals are not calibrated in this check:** the 0.7667 coverage fraction warns against
  reading the tight bootstrap CIs as confirmatory or claiming privacy/security.

## Limits and non-claims

- Development-only pilot: mean-pooled token embeddings of templated synthetic text (not
  contextual hidden states), one small model, 3 seeds, a linear erasure defense and five attackers;
  linear erasure is not differential privacy or a formal privacy/security guarantee.
- Coverage check is a finite synthetic-replicate descriptive check, not a coverage theorem for
  the real embedding channel.
- No hidden split, no `CLAIMS.md` or Baseline 2026 change, no confirmatory claim; envelope
  `development_only = true`, `confirmatory_claim = false`.

## Reproduce

```bash
python3 bench/privacy_embedding_pilot.py \
  --out-result bench/results/wave5_u8_privacy_embedding_pilot_v3.json \
  --source-commit 1d7df22

python3 bench/big_bets/validate_result.py bench/results/wave5_u8_privacy_embedding_pilot_v3.json
python3 -m unittest bench.test_privacy_embedding_pilot bench.test_privacy_adaptive_pilot bench.test_privacy_frontier bench.test_privacy_pilot -v
```
