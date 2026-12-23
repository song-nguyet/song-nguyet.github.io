# CAUSAL-RELAY-02 — Contextual-Sender Cross-Family Causal Relay Audit (Design Spec)

> **Status:** Draft spec (2026-12-23) · **Follows:** `CAUSAL-RELAY-01` (`C24`, static embedding sender) · **Weights needed:** `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987` (`model.safetensors` `988,097,824` bytes / ~942 MiB, `config.json` `681` B, `tokenizer.json` `7.03` MB) — **not downloaded yet**.

## 1. Motivation & Core Scientific Question

`CAUSAL-RELAY-01` (`C24`) proved that a 30-layer `SmolLM2-135M` receiver causally reads the continuous relay slot (`H1 +4.639 nats`, `H2 +5.210`, `H3 +4.136`, Holm `p=0.0002`, reading transition peaking at `L20–L24`), while honestly finding two limitations:

1. **Static sender only:** The sender transmitted a context-free `Qwen2.5-0.5B` token-embedding vector — **zero Qwen transformer layers ran**. So `C24` cannot test whether *contextual* latent thoughts (where information depends on multi-token sender context) outperform 1-word text (`B3`).
2. **No advantage over `B3` text:** At `r=384`, `gold` (`24.17%/50.0%`) trailed `B3` text (`25.0%/58.33%`, `94.98 B`).

**Hypothesis of `CAUSAL-RELAY-02`:** When the *sender* executes real **24-layer `Qwen2.5-0.5B` transformer computation** over a multi-word premise containing **context-disambiguating state** (polysemous entities, coreference/modifier binding, negation, or 2-step relation chains that cannot be captured by a single isolated surface word), a continuous contextual hidden state `h_L^Qwen` transmitted into `SmolLM2-135M` should carry strictly more task-relevant causal information than a single decoded subject word `B3-Top1`.

## 2. Architecture & Memory-Safe Execution (Android ARM64, 7.3 GiB RAM)

- `Qwen2.5-0.5B` (`hidden=896`, `24 layers`, `14 Q heads / 2 KV heads`, `head_dim=64`, `RMSNorm + RoPE + SwiGLU`, BF16 weights on disk = `~942 MiB`).
- Loading full FP32 weights in RAM takes `~2.0 GiB`, which risks Android OOM when combined with `SmolLM2-135M`.
- **Solution — layer-streaming BF16 cache extraction:**
  1. Memory-map `model.safetensors`, cast **one layer at a time** BF16 → FP32, advance hidden states for all prompts in a single batch (`N <= 160`, `seq <= 24`, peak RAM `< 350 MB`), and save `h_L` (`L ∈ {0, 6, 12, 18, 23, 24}`) to compact `.npy` files (`< 4 MB` total).
  2. Free Qwen completely before loading `SmolLM2-135M` (`~846 MB` RSS).
  3. Run the same restart-safe per-seed (`--seed-dir` / `--only-seed` / `--aggregate-only`) causal audit pipeline as `CAUSAL-RELAY-01`.

## 3. Frozen Split (`relay-contextual-audit-v1`, to be frozen BEFORE training)

- **Disjoint held-out lexical items & ambiguous/contextual pairs:**
  - **Family A — Disambiguated / negated state (contextual contrast):** minimal pairs sharing the **exact same target word position** where a preceding modifier/negation flips the answer (`"not hot"` vs `"very hot"`, `"formerly X, now Y"`, `"A gave book to B. Owner:"`).
  - **Family B — 2-entity binding:** two entities appear in the sender context; a single-word `B3-Top1` decode must discard either the relation role or the secondary entity.
  - **Family C — Same 4 `C24` relation templates (anchor check):** direct comparison to `C24` to quantify the contextual vs static-embedding delta (`Δ_ctx = H1_ctx − H1_static`).
- **Baselines (matched sender compute!):**
  - `B0`: Full contextual text fed directly to `SmolLM2-135M` (0-hop oracle).
  - `B1`: Raw truncated/normalized `h_L^Qwen[:576]` (unaligned).
  - `B2`: Leak-free SVD Orthogonal Procrustes fitted on disjoint background contextual states.
  - `B3-Top1`: Real `Qwen2.5-0.5B` greedy **1-token next-word text output** decoded through `lm_head` (same 24-layer sender pass!).
  - `B3-Short`: Real `Qwen2.5-0.5B` **4-token text output** (to test the honest boundary where text still wins!).

## 4. Pre-Registered Confirmatory Hypotheses (5 seeds, Holm-adjusted sign-flip p < 0.05)

- **H1 (`Δ_sym_ctx > 0.20 nats`):** Symmetric swap of contextual sender hidden states flips `SmolLM2-135M` answers on minimal pairs sharing identical receiver suffix.
- **H2 (`Δ_ctx_vs_B3top1 > 0.0 nats`):** Contextual continuous slot beats 1-token decoded `B3-Top1` on held-out mean target log-prob **under matched 24-layer sender compute**.
- **H3 (`drop_slot > 0.10 nats` & `drop_slot − drop_ctrl > 0`):** Edge-level attention KO (`q=T-1 → k=slot`) disrupts the contextual readout selectively.
- **H4 (Layer sweep, exploratory or confirmatory `L18` vs `L24` vs `L0`):** Compare static `L0` embedding vs mid-layer `L12`/`L18` vs final `L24` Qwen representation to test where contextual binding peaks for cross-family transfer.

## 5. Honest Governance & Risks

- Requires explicit user approval before downloading `~942 MiB` of `Qwen/Qwen2.5-0.5B` weights (pinned revision `060db6499f32faf8b98477b0a26969ef7d8b9987`).
- External independent reproductions remain `0` until someone outside the project reruns and reports.
- If `B3-Short` (4-token text) still beats the continuous contextual slot, report that boundary honestly — never bury a negative finding.
- Single model pair (`Qwen2.5-0.5B -> SmolLM2-135M`), synthetic minimal pairs, CPU-only runtime (~45–65 min with 2 restart-safe workers).
