# T06 — Cross-family bridge matrix (8 models, 5 families)

| Field | Value |
| :--- | :--- |
| **Task ID** | `T06` |
| **Family** | cross-family bridge matrix |
| **Claim** | C23 |
| **Split** | `bridge-8model-v1`: 3,798 shared single-token words (3,398 train pool / 400 held-out) |
| **Input** | a word's embedding in a source model (leading-space single token) |
| **Output** | the same word's embedding in a target model, scored by nearest-neighbour retrieval |
| **Models** | 8 open-weight models across 5 families (see table) |
| **Primary metrics** | held-out Top-1 / Top-5 / Top-10 (400-word bank), full-bank Top-1 / Top-5 / Top-10, mean cosine; macro mean over 56 directed pairs; same-family vs cross-family |
| **Budget** | one `d_src × d_tgt` matrix multiply per hop; CPU only; latency reported per word for held-out-bank retrieval |
| **Baselines** | B1 raw truncation/zero-pad, B2 strict SVD Orthogonal Procrustes, B3 text not applicable, B0 not defined |

## Models and pinned inputs

| Key | Hugging Face repo | Revision | Family | Params | Embedding dim | Embedding dtype | Token prefix |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :---: |
| `qwen25_05b` | `Qwen/Qwen2.5-0.5B` | `060db6499f32faf8b98477b0a26969ef7d8b9987` | Qwen2.5 | 494,032,768 | 896 | BF16 | `Ġ` |
| `qwen25_15b` | `Qwen/Qwen2.5-1.5B` | `8faed761d45a263340a0528343f099c05c9a4323` | Qwen2.5 | 1,543,714,304 | 1536 | BF16 | `Ġ` |
| `gpt2` | `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | GPT-2 | 137,022,720 | 768 | F32 | `Ġ` |
| `gpt2_medium` | `openai-community/gpt2-medium` | `6dcaa7a952f72f9298047fd5137cd6e4f05f41da` | GPT-2 | 379,988,992 | 1024 | F32 | `Ġ` |
| `smollm2_135m` | `HuggingFaceTB/SmolLM2-135M` | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | SmolLM2 | 134,515,008 | 576 | BF16 | `Ġ` |
| `smollm2_360m` | `HuggingFaceTB/SmolLM2-360M` | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | SmolLM2 | 361,821,120 | 960 | BF16 | `Ġ` |
| `pythia_160m` | `EleutherAI/pythia-160m-deduped` | `582159a2dfe3e712a8d47ae83dec95ae3bde8e7e` | Pythia | 212,654,688 | 768 | F16 | `Ġ` |
| `tinyllama_11b` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | `fe8a4ea1ffedaf415f4da2f062534de366a451e6` | Llama | 1,100,048,384 | 2048 | BF16 | `▁` |

Only embedding tables are used (no forward passes). Models remain frozen; no weights are fine-tuned.

## Frozen split (`bridge-8model-v1`)

Canonical SHA-256: `7f59682cac28e69dff84f1cba30b87901b39daa92bfeb60a2ed7bec2057d44be` ([`../splits/bridge_8model_v1.json`](../splits/bridge_8model_v1.json)).

- Shared bank: intersection of tokens across all 8 tokenizers that are a single leading-space token (prefix `Ġ`, or `▁` for TinyLlama), ASCII alphabetic, length ≥ 4, within the pinned embedding row window (rows 0–16,383 for the six models fetched as 16,384-row slices; full tables for Pythia and TinyLlama). Words are sorted by Qwen2.5-0.5B token id; the last 400 entries of a `numpy.random.default_rng(20261217)` permutation are held out (3,398 train pool).
- Frozen before any T06 evaluation; no tuning on the 400 held-out words.

## Protocol

For each of the 56 directed pairs `(source, target)`, `source ≠ target`:

1. L2-normalize source and target embeddings over the shared bank.
2. Fit **strict SVD Orthogonal Procrustes** on 2,048 words sampled without replacement from the 3,398-word train pool (seeds `301..305`, same subset per seed across all pairs):
   `W = U Vᵀ` where `U, Σ, Vᵀ = SVD(X_srcᵀ X_tgt)`; this is the semi-orthogonal minimizer of `‖X_src W − X_tgt‖_F` (`WᵀW = I` when `d_src ≥ d_tgt`, `W Wᵀ = I` when `d_src < d_tgt`).
3. Map the 400 held-out source embeddings, L2-normalize, and retrieve by inner product against (a) the 400 held-out target bank and (b) the full 3,798-word target bank. Report Top-1, Top-5, Top-10 and mean cosine for the held-out pair; report full-bank Top-1/Top-5/Top-10.
4. B1 raw control: truncate or zero-pad the source embedding to the target dimension, L2-normalize, retrieve (no training).
5. Aggregate per seed as the unweighted macro mean over the 56 directed pairs (and separately over the 6 same-family and 50 cross-family directed pairs); report mean ± 95% Student-t CI (`df=4`) across the 5 seed-level macros.

`B3` text chain-of-thought is **not applicable**: the surface word is identical in the sender and receiver tokenizers, so a lexical lookup would trivially score 100% while measuring no geometry. `B0` has no 0-hop prompt in this task. This task tests embedding-space identifiability across model families, not sentence reasoning or an end-to-end relay.

## What counts as success

- Any result must report held-out and full-bank numbers side by side (Top-1 with Top-5/Top-10), the B1 control, the same-family vs cross-family split, and the number of pairs at the top.
- The 5 seeds are train-subset replicates on **one** frozen split; they quantify sensitivity to the 2,048-word fit subset, not variability across independent datasets.
- Subsets are unweighted across pairs and dimensions; a family with larger models is not weighted more.

## Non-goals

- Not evidence of general latent reasoning, sentence translation, or semantic composition.
- Not a comparison to text reasoning baselines; tokenization makes the shared-word bank a lexical retrieval task.
- Not evidence that a 30-layer relay works on these extra models; only the embedding geometry is tested here.
- Not external: every T06 row is author-run and `self_reported: true`.

## Submission notes

Reuse the frozen split hash above; changing the bank, token prefixes, subset size or seeds is a new task. Script: [`../run_t06_cross_family_matrix.py`](../run_t06_cross_family_matrix.py); report: [`../t06_bridge_matrix_report.json`](../t06_bridge_matrix_report.json); chart: [`../../assets/t06_cross_family_bridge_matrix.png`](../../assets/t06_cross_family_bridge_matrix.png).
