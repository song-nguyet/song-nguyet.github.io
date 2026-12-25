# C40 Protocol Audit — CAUSAL-RELAY-17

**Date:** 2026-12-24

**Evidence class:** internal self-reported. External independent reproductions: 0.
**Status:** 20 arm-seed outputs and report completed. The relay analysis followed a committed runner, with a disclosed pre-registration preprocessing exposure.

## Scope

C40 evaluated Qwen2.5 L12/L18→SmolLM2 L24 on 24 passive/paraphrase OOT items drawn from three existing families (`neg_polarity`, `role_binding`, `update_overwrite`) with answer cues stripped. It also measured a `context_anchor` copy-head diagnostic on 16 existing anchor items. The runner reports 0 training overlap relative to its v2 training split. The study is out-of-template paraphrase transfer on a single directed model pair; it is not new-family or multi-model generalization.

## Registration and timing

- Runner and extractor registration commit: `7c74132cd514d73b99a617183a3a14403796da6b` (2026-12-24 21:00:26 +07), commit message signature `bac2b42157734eb9`.
- Pre-run code amendment: `aeb21c9d691a48ef61ccef87625f2542adc568d2` (21:01:34 +07), adding target-alternative IDs for the copy-head diagnostic. It preceded relay training and evaluation.
- The current runner's `--dry-sig` returned `1119174095fcec31`; the completed report records the same signature.
- The OOT feature cache and plain-text ceiling metrics were created at 20:59:25 +07, before both commits. The cache includes answer-related text-baseline outcomes. This exposure is disclosed as a protocol deviation; the result should not be described as fully blind confirmatory evidence.

## Preregistered outcomes

| Hypothesis | Contrast | Estimate (nats) | Seed support | Holm p | Runner decision |
|---|---|---:|---:|---:|---|
| H1 | OOT `Q12_ridge` symmetric swap contrast > 0.50 | +0.8593; t CI [+0.6750, +1.0435], bootstrap [+0.5144, +1.1932] | 5/5 | 0.0102 | Pass |
| H2 | OOT `Q18_orth` symmetric swap contrast > 0.50 | +0.6015; t CI [+0.5600, +0.6430], bootstrap [+0.3910, +0.8130] | 5/5 | 0.0312 | Pass |
| H3 | v2 `Q12_ridge−Q12_orth` target logP > 0.15 | +0.2622; t CI [+0.0329, +0.4914], bootstrap [+0.0589, +0.4659] | 4/5 | 0.0312 | Pass |
| H4 | OOT `Q12_ridge−Q12_nosnd` target logP > 0.50 | +3.8981; t CI [+3.5310, +4.2653], bootstrap [+3.1660, +4.5905] | 5/5 | 0.0002 | Pass |

H3 is an in-template v2 comparison with fresh seeds, not an OOT contrast. All four runner decisions pass, but these results remain self-reported and the OOT sample spans only three task families.

## Family and copy-head diagnostics

For OOT `Q12_ridge`, family mean `Δ_sym` was `neg_polarity +0.348`, `role_binding +0.003`, and `update_overwrite +2.227`. For `Q18_orth`, it was `+0.287`, `−0.537`, and `+2.055`. The aggregate result therefore hides weak role-binding transfer.

On 16 `context_anchor` items, plain-text SmolLM2 ranked the literal alternative above the target 87.5% of the time and placed that alternative Top-1 62.5% of the time. The Q12 ridge relay reduced alternative Top-1 to 21.25%, while the alternative still outranked the target on 83.75% of items; this is a partial reduction in copy bias, not its removal. **Subsequent self-correction (`C41` / `CAUSAL-RELAY-18`):** `Qwen2.5-0.5B` plain text shows `0.0%` `ALT` Top-1 (`+0.0849` `ΔlogP`), yet splicing `Qwen2.5`'s own `L12 tail4` into `Q20` spikes to `100.0%` `ALT>TGT` (`50.0%` `ALT` Top-1, `+3.9557` `ΔlogP`), overturning attribution to `SmolLM2-135M` alone and pointing to late-layer splice recency/copy-head bias (see [`CLAIMS.md`](CLAIMS.md) `C41` and [`notes/021-same-family-ceiling-2hop-and-recency-bias.md`](notes/021-same-family-ceiling-2hop-and-recency-bias.md), with the `v2_train` `62.5%` `TGT_last` confound disclosed).

## Artifacts

- [Aggregate JSON](bench/causal_relay_17_report.json), SHA-256 `54de3eb48c418edc28dee6835f266b11c0bc5d9e4797506eb2962e4979d034d1`.
- [Figure](assets/causal_relay_17_oot_and_copyhead.png), SHA-256 `b0b437c7980718606b94305d96f5fb6e70309801add4738ad78ec7f55b87f865`.
- [Map/cache inputs, all 20 seed JSONs, and manifest](bench/causal_relay_17_artifacts/manifest.json).
- OOT split SHA-256: `f1d3f54ed21469d3ba02a4a14d3c053c87a0f1c60d9e51993b84a6a60acf5a54`.
- Current source revisions: `run_causal_relay17_oot_and_copyhead.py` at `aeb21c9`; extractor at `7c74132`.

## Interpretation and next step

The study supports relay utility for the tested paraphrase/passive items under its internal decision rule. It does not show transfer to unseen task families, new model families, or all OOT relation types. Seek an independent rerun with the same frozen inputs and analysis. **`DRAFT-K4-BUDGET`** *(de-numbered from draft `C41` / draft `C43`; next free `Cxx / CAUSAL-RELAY-xx` ID assigned only at preregistration freeze — `C41/CR-18`, `C42/CR-19`, `C43/CR-20` are taken and `CR-21` is staged)* should use fully sequestered new families and multiple model-pair strata; preserve C40's pre-registration timing deviation (and `C41`/`CAUSAL-RELAY-18`'s copy-head attribution update) in every citation.
