# DRAFT-K4-BUDGET Model and Runtime Feasibility Audit

> **ID note (2026-12-25):** De-numbered from draft `C41 / CAUSAL-RELAY-18` and draft `C43 / CAUSAL-RELAY-20` to permanent number-free slug **`DRAFT-K4-BUDGET`** (unrun *matched-budget K=4 vs repeated-K1 disjoint families* draft). **ID assignment rule:** assign the next free `Cxx / CAUSAL-RELAY-xx` ID only at preregistration freeze (`C41 / CR-18` and `C42 / CR-19` are shipped, `C43 / CR-20` is pre-registered in commit `540d07a`, and `CR-21` is staged in `bench/extract_causal_relay21_sq_l12_maps.py`).

**Date:** 2026-12-24 (de-numbered to `DRAFT-K4-BUDGET` 2026-12-25)
**Status:** planning audit for `DRAFT-K4-BUDGET`; no `DRAFT-K4-BUDGET` pilot or Pythia forward pass was run. C39 and C40 (and subsequently C41/CAUSAL-RELAY-18; C42/CAUSAL-RELAY-19 is pre-registered) use Qwen2.5/SmolLM2 only; none adds a new causal-forward model family.

## Decision summary

DRAFT-K4-BUDGET may use EleutherAI/pythia-70m as a candidate for a new causal-forward architecture stratum. Pythia appeared in C23 only as an embedding-table input. Completed C38–C41 and pre-registered C42 use Qwen2.5 and SmolLM2; the potential novelty is a first Pythia causal-forward relay in this project, not a model family unseen in the entire claim ledger.

The candidate is small enough to justify an implementation spike, but device feasibility is not established. The codebase has Qwen-specific streaming and a custom pure-NumPy Llama-family SmolLM2 engine. A narrow Pythia-70M GPT-NeoX sender and a reference-parity utility have now been added in jko-neuralese/python; neither has been run against model weights. Do not run the DRAFT-K4-BUDGET development pilot until independent-reference parity checks pass and an on-device resource benchmark is complete.

## Candidate facts from primary model sources

The [Pythia-70M model card](https://huggingface.co/EleutherAI/pythia-70m) labels the model GPT-NeoX and Apache 2.0, says the suite was designed to facilitate scientific research and interpretability, and reports 6 layers, hidden size 512, 8 heads, and 70,426,624 total parameters. The [current files page](https://huggingface.co/EleutherAI/pythia-70m/tree/main) lists a 166 MB model.safetensors and a 2.11 MB tokenizer.json. The current model file page exposes SHA-256 ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15.

main is not an acceptable preregistration pin. Freeze a full 40-character revision and file hashes after the implementation candidate is approved. The Pythia suite card says its main checkpoint corresponds to training step 143000; record the actual model/revision chosen rather than assuming that a branch label is enough.

## Prior-use audit

- C23/T06 used EleutherAI/pythia-160m-deduped only as an embedding table in nearest-neighbour bridge evaluation. The script and task card state that no transformer forward passes were run.
- C24–C41 completed causal relay claims (and pre-registered C42 / CAUSAL-RELAY-19) use Qwen2.5 and SmolLM2. C39–C41 reports are author-run/internal; C40 uses 24 OOT paraphrase/passive items across three existing families. No Pythia causal-forward relay appears in the claim ledger.
- Therefore, a Pythia causal-forward stratum can test a new model family *for the causal-relay protocol*, but must not be described as the first use of Pythia in the project or as an unseen family across all prior claims.

## C39 completed-run audit

C39 was preregistered in main commit `86c22cef853808e035b87f379959ebe23dfc5f42` with run signature `b6056ffc7733aad0`. Its tracked runner completed 25 arm-seed outputs in 1,143.26 seconds on Android 13 (aarch64, Python 3.14.10, NumPy 2.5.5), with 0 new Hugging Face downloads and 20/20 gradient checks passing. Confirmatory outcomes were H1 +1.3805 nats (5/5, Holm p=0.00075), H2 +1.3825 (5/5, p=0.00075), H3 −0.3159 (0/5, p=0.00535; opposite direction), and H4 +5.0357 (5/5, p=0.00020). The held-out split SHA-256 is `9cf086557cd68b9eb46d9ae53fe980e686392d24dde53593547091cda8bc6bc0`; the neutral corpus SHA-256 is `884a52a97be06662bb435b9724ca2c59b45a555586ce97a45f4d9979c6fe8ab1` (1,424 fit / 204 validation). The report SHA-256 is `b51a0ab4f39e459f163f916f2c5765177e6735b2abc3a33216828165926c0a9d`; figure SHA-256 is `a2862cf1c289d4b109e889168a6ae0d0b9ceee93ed8bb8115c33b920f33a5f16`. Exact map files and all 25 seed JSONs are archived with a manifest at `bench/causal_relay_16_artifacts/`. Evidence remains internal/self-reported with no external independent reproduction.

C39 used the existing in-template task set and Qwen2.5→SmolLM2 direction. It supplies directional mid-layer evidence, not new-family generalization or the repeated-K1 matched-budget contrast proposed for DRAFT-K4-BUDGET.

## Local resource and code audit

- Full model weights currently cached: Qwen2.5-0.5B and SmolLM2-135M. A Pythia tokenizer file exists in the temporary bridge cache; no Pythia full model weights were found.
- Available process memory at audit time: about 1.2 GiB; free swap: about 3.3 GiB; free storage on the temporary volume: about 13 GiB. These are snapshots and vary with other Android processes.
- The current runner is custom NumPy code, not a transformers runtime. The available environment has NumPy, but not PyTorch, Transformers, or Safetensors. The SmolLM2 engine hardcodes Llama-family tensor names and 30-layer GQA/RoPE details; Qwen has a separate Qwen2-specific streaming extractor.
- Pythia-70M's published safetensors artifact is listed at 166 MB, so storage is not the apparent blocker. Float32 conversion, activation buffers, mobile memory pressure, and CPU runtime remain unmeasured. A successful load alone would not prove a practical pilot budget.

## Implementation and go/no-go sequence

1. **Pin the model.** Choose one Pythia checkpoint/revision; record config, weights, tokenizer and code hashes. Audit tied/untied embedding and output-head tensors from the actual safetensors manifest.
2. **Sender implementation (done; unvalidated).** The custom NumPy Pythia-70M extractor is in jko-neuralese/python/gpt_neox_streaming.py. The parity utility in jko-neuralese/python/check_pythia70m_parity.py has been hardened to require a full pinned revision and matching SHA-256 values for config, weights, and tokenizer before loading a reference model; it also records script, engine, manifest, and environment hashes/versions. The engine source had previously passed Python syntax compilation; the parity utility was changed after that check; its AST parse has passed, but no bytecode compilation or runtime check has been done. Neither file has been run against model weights. The engine supports pre-layer and post-layer residual taps, position offsets, and greedy next-token extraction; actual tensor layout and numerical parity remain unverified.
3. **Verify numerical behavior.** On fixed public prompts, compare selected hidden states and next-token logits against an independent GPT-NeoX reference implementation. Freeze tolerances and include short/long sequences, position shifts, EOS handling, and control prompts. A numerical match is an engineering check, not an efficacy result.
4. **Measure the device budget.** Record wall time, peak resident memory, swap growth, output stability across repeated runs, thermal state and power mode. Use these measurements to decide whether to use Pythia-70M, move the pilot to a larger host, or replace the candidate before freezing any test data.
5. **Only then run the DRAFT-K4-BUDGET development pilot.** A provisional three-stratum layout is Qwen2.5→SmolLM2, SmolLM2→Qwen2.5, and Pythia-70M→SmolLM2. It gives a reverse-direction pair and one new causal-forward architecture while minimizing the initial GPT-NeoX work to sender extraction. Treat this layout as a proposal, not a frozen model matrix.

## Parity-runner provenance audit (2026-12-25)

A static review found that the earlier parity checker accepted the default label `unrecorded-local-checkpoint` and only warned when artifact files were absent; hashes were calculated after the run and were not compared with expected values. A report could therefore say `PASS` without enforcing the preregistration pin. The updated checker fails before loading if the manifest is not for `EleutherAI/pythia-70m`, does not carry a full 40-character revision SHA, lacks SHA-256 values for `config.json`, `model.safetensors`, or `tokenizer.json`, or any local file differs. It records the checkpoint-manifest hash, parity and engine code hashes, exact artifact hashes, software versions, platform, and thread settings.

This change repairs the provenance gate in source only. The current device still has no Pythia-70M weight file, pinned checkpoint manifest, PyTorch, Transformers, Safetensors, or tokenizers package. The hardened parity script passed a Python AST syntax parse on 2026-12-25. This establishes syntax only; it has not been invoked against any checkpoint, so hidden-state/logit parity remains **unverified**. Do not label the engine as parity-passing or start the pilot until a pinned checkpoint is supplied and the reference run completes.

## Static architecture and parity-coverage audit (2026-12-25)

A static comparison against the official GPT-NeoX implementation confirmed the intended QKV packing, partial RoPE convention, causal attention, parallel residual, and untied output-head structure. The current parity runner schema `pythia70m-numpy-reference-parity/1.3` checks loader missing/mismatched keys, exact input/output embedding loads, all token positions for five fixed cases (including a 64-token sequence and a high-position boundary case), and three forced greedy steps with per-step logits. The engine preserves its default last-token return behavior; an opt-in flag exposes all positions for parity. These are source-level and syntax checks only. The reference weights and dependencies remain unavailable, so no tolerance result or greedy parity result exists.

The current source hashes are parity runner `6a7ad9df96f9bf531dbbcd8244c4656ff4d390b0a4320032371e9223b257426c` and engine `62a1925ba10cbfa388a57913f572051d3d8113c0652f30b44e1a26d773ec8ecf`.

## Statistical design audit (2026-12-25)

The separate [estimand and power audit](DRAFT_K4_BUDGET_POWER_AUDIT_2026-12-25.md) shows that the 90%-power statement needs an explicit alternative above the practical threshold, and that four families cannot support a stable family-population bootstrap claim. Its values are normal/cluster sensitivity calculations only; no outcome variance or pilot effect has been measured.

## Limits

No weights were downloaded and no Pythia inference was attempted. Both scripts passed Python AST parsing, but the parity runner has no runtime or model check. The audit does not establish exact artifact integrity, GPT-NeoX numerical parity, available runtime, power use, or task utility. The separate [DRAFT-K4-BUDGET preregistration draft](bench/PREREG_DRAFT_K4_BUDGET.md) remains a design draft.
