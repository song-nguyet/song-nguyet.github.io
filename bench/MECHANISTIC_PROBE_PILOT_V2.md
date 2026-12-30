# U7 Mechanistic Probe v2 — expanded two-model activation-patching pilot

**Status:** development-only pilot · 2026-12-30
**Follow-up:** [`MECHANISTIC_PROBE_PILOT_V3.md`](MECHANISTIC_PROBE_PILOT_V3.md) adds a final-layer
attention-head/MLP component-patching baseline on Qwen2.5-0.5B: layer-23 full/probe patches
replicate, but no single head (best +0.0274) or MLP (−0.1127) localizes the effect.
**Runner commit:** `b7c7b24` (`bench/mechanistic_patching_pilot_v2.py`)
**Result artifact:** `bench/results/wave5_u7_mechanistic_patching_pilot_v2.json`
**Result SHA-256:** `7cd081df63e54f00e2d98546736e4da3172065c3481c07172c3e65d53ee9ba5b`
**Split hash:** `fff02ac5eaad942fbaa439825cccc6e56c8e387ca406a5a3a40a111d82e79812`

## Harness

Extends the v1 Qwen2.5-0.5B pilot to two real model families on cached BF16 weights, using
pure-numpy runtimes on the Android CPU device (no PyTorch/transformers):

- **Models:** `Qwen/Qwen2.5-0.5B` (24 layers; patch boundaries `6, 12, 18, 23`) and
  `HuggingFaceTB/SmolLM2-135M` (30 layers; patch boundaries `8, 15, 23, 29`).
- **Prompt template:** `Is the capital of {country} {stated_capital}? Answer yes or no.`
- **Split:** 16 train facts (32 prompts) and 12 held-out facts (24 prompts) per model, all
  countries/capitals distinct; prompt length is 12 tokens in both tokenizers, capitals are
  single tokens in both, and ` yes`/` no` target tokens are single tokens (`9834/902` Qwen,
  `9805/787` SmolLM2). Five of six v1 held-out facts remain held out; Turkey is excluded because
  its SmolLM2 prompt is 13 tokens while the rest of the split is 12.
- **Readout:** margin = `logit(" yes") - logit(" no")` at the final prompt token.
- **Interventions:** at each boundary layer, patch the false prompt's last-token residual from
  the true prompt using `full_patch`, `probe_direction_patch` (train-fit centroid linear-head
  direction), `random_direction_patch`, or `no_patch`.
- **Added readout baseline:** direct logit lens — final RMSNorm + tied unembedding applied to the
  boundary last-token state without continuing later layers.
- **SmolLM2 backend verification:** batched layer forward and final readout match
  `SmolLM2Full30LayerEngine.forward_embeds(record_trace=True)` exactly (max abs diff 0.0 on
  tested layer-8/15/23/29/30 traces and final yes/no margin).
- **Runtime:** 141.5 s total (Qwen 106.7 s, SmolLM2 34.8 s); one seed (`7`), no confidence
  intervals.

## Results by model

Reference means are full-model margins over the 12 held-out pairs.

| Model | Clean mean margin | Corrupt mean margin | Mean clean−corrupt gap | Negative-gap pairs |
| :--- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 1.3762 | 0.8997 | 0.4765 | 1/12 |
| SmolLM2-135M | −0.9776 | −0.7582 | −0.2194 | 7/12 |

### Qwen2.5-0.5B — late-layer feasibility signal replicates on 12 held-out pairs

| Layer | Full Δ | Probe-dir Δ | Random-dir Δ | No-patch Δ | Probe test acc. | Logit-lens gap |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | +0.0174 | +0.0021 | +0.0005 | 0.0000 | 0.5000 | −0.0801 |
| 12 | −0.0112 | −0.0258 | +0.0009 | 0.0000 | 0.8333 | +0.0934 |
| 18 | +0.3162 | +0.2898 | +0.0023 | 0.0000 | 0.9167 | +0.8994 |
| 23 | +0.5036 | +0.4130 | −0.0197 | 0.0000 | 0.8750 | +0.5447 |

At boundary 23, the centroid probe direction recovers Δ +0.4130 (0.87× the mean gap), close to
full last-token patching (+0.5036, 1.06×); random direction is −0.0197. Layers 6/12 remain flat
or negative despite high probe test accuracy at layer 12.

### SmolLM2-135M — negative/non-replicating readout

| Layer | Full Δ | Probe-dir Δ | Random-dir Δ | No-patch Δ | Probe test acc. | Logit-lens gap |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | +0.0007 | +0.0048 | −0.0005 | 0.0000 | 0.6250 | +0.0558 |
| 15 | −0.0701 | −0.0544 | −0.0023 | 0.0000 | 0.9167 | +0.0830 |
| 23 | −0.2039 | −0.2110 | −0.0003 | 0.0000 | 0.8333 | −0.0226 |
| 29 | −0.2140 | −0.2346 | −0.0032 | 0.0000 | 0.8333 | −0.3407 |

SmolLM2-135M does not exhibit the Qwen pattern: its clean prompts have lower yes/no margin
than false prompts on average (negative gap on 7/12 pairs), and late-layer patching moves the
margin toward the clean direction—i.e. downward by about −0.21. A negative-gap pair means
per-pair `delta / gap` normalization is unstable and can flip sign (e.g. `mean_recovery_fraction`
is not a reliable summary); the raw Δ values and ratio of means above are the primary descriptors.
This is a cross-family negative result, not a replicated mechanistic effect.

## Interpretation and limits

- **Feasibility is model-specific in this pilot:** Qwen2.5-0.5B's late-layer centroid probe
  direction intervention replicates on the expanded 12-fact held-out split; SmolLM2-135M does
  not show a positive clean−corrupt margin gap on this template, so patching toward clean does
  not improve the answer readout. The probe still decodes the clean/corrupt centroid axis
  (0.83 held-out accuracy at layers 15–29), showing that decodability alone is insufficient.
- **Logit lens is only a readout baseline:** direct final-norm/unembedding margin at boundary 18
  is positive for Qwen (+0.899 gap) but not for SmolLM2; it does not localize a circuit or replace
  an SAE/head-level baseline.
- **Non-claims:** development-only small-sample feasibility pilot (12 held-out facts per model,
  one template, one seed, two models, last-token boundary patches only). **No SAE baseline**, no
  attention-head/MLP localization, no confidence intervals, no hidden split, no general
  mechanistic-interpretability or "real circuit" claim, no confirmatory claim, and no
  `CLAIMS.md` / Baseline 2026 change.
- The split was filtered for tokenizer compatibility (equal prompt length and single-token
  capitals in both tokenizers), which is disclosed as a development selection constraint; it was
  not selected using model correctness.

## Reproduce

```bash
python3 bench/mechanistic_patching_pilot_v2.py \
  --out-result bench/results/wave5_u7_mechanistic_patching_pilot_v2.json \
  --source-commit b7c7b24 --seeds 7 --models qwen25-05b smollm2-135m

python3 bench/big_bets/validate_result.py bench/results/wave5_u7_mechanistic_patching_pilot_v2.json
python3 -m unittest bench.test_mechanistic_patching_pilot_v2 bench.test_mechanistic_patching_pilot bench.test_mechanistic_probe -v
```
