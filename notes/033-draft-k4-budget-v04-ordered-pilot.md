# Note #33 — `CAUSAL-RELAY-30` (`C53`): `DRAFT-K4-BUDGET` `v0.4` ordered 4-family pre-freeze pilot (`72/96` BPE-multiset-identical pairs) — **`1/4` PASS**, `K1` bag shortcut collapses to `+0.002` while `4/4` ordered families favor `K4_chunks`

*2026-12-29 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

> **Honesty & freeze-gate boundary:** **Development-only pre-freeze package** (`not_for_confirmatory_evaluation: true`, `pytorch_reference_parity_verified: false`), **not** a confirmatory freeze of `DRAFT-K4-BUDGET`. Two §I freeze-gate items remain open: (1) executing `jko-neuralese/python/check_pythia70m_parity.py` against [`bench/dev/pythia70m_checkpoint_manifest.json`](../bench/dev/pythia70m_checkpoint_manifest.json) on a PyTorch host, and (2) generating & revealing an independent sequestered confirmatory partition after fixing the sender-side `B0` / slot-selection bottlenecks isolated below.

Pre-registered at [`7b00dd3`](https://github.com/song-nguyet/song-nguyet.github.io/commit/7b00dd3) (committed **before** `B0` screening, extraction, grad-checks, and eval; executed checkpoints `sig=1b31625f5148cf7d`; post-train Panel 3 legend spacing polish `sig=6b7df61a2ab1fb78`, zero retraining; **15/15** steepest-direction gradient checks `3.8e-5`–`1.037e-3 < 0.01`).

![CAUSAL-RELAY-30](../assets/causal_relay_30_v04_ordered_pilot.png)

## 1. `v0.4` ordered 4-family design (`0` overlap, `72/96` BPE-multiset-identical pairs)

Built in [`bench/dev/causal_relay_draft_k4_budget_pool_v0.4.json`](../bench/dev/causal_relay_draft_k4_budget_pool_v0.4.json) (`96` pairs / `192` unique normalized prompts, file SHA-256 `26e1c03adb1eb70de2a05ebb0a8cb63570a88fc476a0ae65e8750f6c66db6509`, canonical SHA-256 `349d823b7cdff3528f2654d3d8724994f60c950349add717792998ca61b587b6`, **`overlap_with_all_prior_pools_and_splits = 0`**):

1. **Four brand-new order-sensitive deductive families** (eliminating `C48`'s 50%-chance `boolean_circuit`/`weighted_route_choice` and `C51`'s bag-membership `set_intersection`):
   - `chain_substitution`: early node initialization vs late overwrite forwarded along a 3-node copy chain (`s_len ≈ 88`).
   - `lifo_register_ops`: 4 ordered stack/buffer writes separated across early vs late chunks (`s_len ≈ 48`).
   - `chronological_custody`: 4-party custody transfer chain `first -> c2 -> c3 -> second` (`s_len ≈ 41`).
   - `ordered_exclusion_v4`: 4-unit 8-clause all-different elimination with disjoint entities & wording from `v0.3`/`c48b` (`s_len ≈ 84`).
2. **Exact BPE token-multiset identity on `72/96` pairs:** Across all 72 pairs (144 prompts) of `chain_substitution`, `lifo_register_ops`, and `chronological_custody`, paired prompts `(x_A, x_B)` have **100% identical BPE token multisets** under `SmolLM2-135M`, `Qwen2.5-0.5B`, and `Pythia-70M` tokenizers (`Counter(tok(x_A)) == Counter(tok(x_B))`), mathematically eliminating any order-blind bag-of-tokens shortcut.
3. **Matched-budget protocol:** Shared codebook `A/B/C/D` across `development_train` (`t0/t1`, 64 pairs / 128 items) and `development_validation` (`t2/t3`, 32 pairs / 64 items); `SmolLM2-135M L18 → Qwen2.5-0.5B L14`, zero-dict `W_orth` (`R²=0.3903`, shared train-only `med‖XW‖: 0.6589→1.0000`), `K4_chunks` vs `K1_mean_repeat4` (`4,608 B` FP16, `4` positions, `100%` interior token coverage, `11,778`p), `K1_mean_single` (`1,152 B`), `K4_shuffle` (`[3,2,1,0]`), and `nosnd_Q14` (`0 B`), **5 fresh seeds `33101..33105`**.

## 2. Plain-text `B0` pre-screen & pre-registered pilot hypotheses (`1/4` PASS)

- **Plain-text `B0` asymmetry (`64` val prompts, disclosed verbatim without post-hoc pool filtering):**
  - **`Qwen2.5-0.5B B0` (receiver, 494M):** **`68.75%` bin** (`20.3% / 92.2%` T1/T5, `−2.427 logP`) — **all `4/4` families above chance** (`chain_substitution 68.8%` [`43.8%` T1], `lifo_register_ops 56.2%`, `chronological_custody 62.5%`, `ordered_exclusion_v4 87.5%` [`37.5%` T1]).
  - **`SmolLM2-135M B0` (sender, 135M):** **`34.38%` bin** (`0.0% / 64.1%` T1/T5, `−3.544 logP`) — solves `ordered_exclusion_v4` (`68.8%`), **but exhibits severe primacy / first-mention copy bias on all 3 BPE-multiset-identical families** (`chain 12.5%`, `custody 25.0%`, `lifo 31.2%`).
- **Pre-registered pilot hypotheses (`32` val pairs, directional pair-level Holm):**
  - **H1 (`Δ_sym(K4_chunks − K1_mean_repeat4) > +0.15`, primary matched-budget `4,608 B`): FAIL (`threshold_met`, `seed_t_ci_low_gt_zero`)** — **`+0.0202 nats`** (`t [−0.0009, +0.0414]`, `pair boot [+0.0151, +0.0253]`, **`4/5` positive seeds**, `mc ext=0/20000`, **`pair Holm p=0.00020`**). Exact `F=4` family-level `t`-CI (`df=3`, `t_0.975=3.18245`): **`+0.0202 [−0.0029, +0.0433]`** with **`4/4` positive families** (`chain +0.0078`, `lifo +0.0132`, `custody +0.0409`, `excl_v4 +0.0191`).
  - **H2 (`Δ_sym(K4_chunks − K4_shuffle) > +0.10`): FAIL (all 5 criteria)** — **`+0.0034 nats`** (`t [−0.0071, +0.0140]`, `pair boot [−0.0018, +0.0083]`, `3/5`, `pair Holm p=0.22354`; `excl_v4 +0.0357` vs `custody −0.0164`).
  - **H3 (`logP(K4_chunks − nosnd_Q14) > +1.00`): PASS** — **`+2.2836 nats`** (`t [+2.2309, +2.3363]`, `pair boot [+2.1819, +2.3852]`, **`5/5`**, `pair Holm p=0.00020`; `df=3` family CI `+2.2836 [+2.2341, +2.3332]`).
  - **H4 (`Δ_sym(K4_chunks − K1_mean_single) > +0.15`): FAIL (`threshold_met` only; 4/5 criteria pass!)** — **`+0.0205 nats`** (`t [+0.0017, +0.0392]`, `pair boot [+0.0154, +0.0255]`, **`4/5`**, `pair Holm p=0.00020`, **`4/4` positive families**).

## 3. Summary table (`5-seed` mean) & concrete freeze-gate lessons

| Arm (`S18→Q14`, `W_orth`) | Bytes | `T1 / T5` | `Bin%` | `logP` | `Δ_sym` | `sw%` | `‖ΔW‖_F` | Family `Δ_sym` (`chain / lifo / cust / excl4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SmolLM2-135M B0` plain text | text | `0.0 / 64.1%` | `34.4%` | `−3.544` | — | — | — | (`12.5 / 31.2 / 25.0 / 68.8%` bin) |
| `Qwen2.5-0.5B B0` plain text | text | **`20.3 / 92.2%`** | **`68.8%`** | `−2.427` | — | — | — | (`68.8 / 56.2 / 62.5 / 87.5%` bin) |
| **`K4_chunks`** (`11,778`p) | `4,608 B` | `0.0 / 100.0%` | **`54.7%`** (`65.6%` pk) | `−2.114` | **`+0.022`** | `0.0%` | `3.124` | **`+0.013 / +0.016 / +0.037 / +0.023`** (`4/4 > 0`) |
| `K1_mean_repeat4` (`11,778`p) | `4,608 B` | `0.0 / 100.0%` | `51.3%` | **`−2.046`** | `+0.002` | `0.0%` | `3.483` | `+0.006 / +0.002 / −0.004 / +0.004` |
| `K1_mean_single` (`1,152 B`) | `1,152 B` | `1.3 / 100.0%` | `49.4%` | `−2.049` | `+0.002` | `0.0%` | `3.589` | `+0.004 / +0.002 / −0.002 / +0.002` |
| `K4_shuffle` (`11,778`p) | `4,608 B` | `0.9 / 100.0%` | `53.1%` | `−2.068` | `+0.019` | `1.3%` | `3.124` | `+0.021 / +0.013 / +0.053 / −0.013` |
| `nosnd_Q14` (`0`p) | `0 B` | `0.0 / 25.0%` | `50.0%` | `−4.398` | `0.000` | `0.0%` | `0.000` | `0 / 0 / 0 / 0` |

**Why `C53` completes the `C48 → C51 → C53` pre-freeze diagnostic trilogy:**
1. **`K1`'s bag shortcut vanishes completely (`+0.112 → +0.002`):** Once `72/96` pairs share identical BPE token multisets, `K1_mean_repeat4` (`+0.0019`, `51.25%` bin) and `K1_mean_single` (`+0.0016`, `49.38%` bin) collapse to zero, while `K4_chunks` stays positive across **`4/4` families (`pair Holm p = 0.00020`)** and lifts binary accuracy **`+20.3 pts` above `SmolLM2-135M`'s primacy-inverted `34.4%` `B0`** (peaking at `65.6%` on `s=33101`).
2. **Two remaining bottlenecks explain the small `+0.0202` effect size (`< 0.15`):** (a) **sender capability bottleneck** — `135M SmolLM2` itself fails `B0` on 3/4 multi-clause families (`34.4%`), whereas `0.5B Qwen2.5` solves all 4/4 (`68.8%`); and (b) **causal-prefix chunk dilution** — averaging `10–21` causal hidden states per chunk blurs single-token entity-code bindings (`‖ΔW‖_F = 3.12–3.59` fits the uniform `1/4` `A–D` prior, `sw = 0%`, and causal prefix nesting makes `K4_shuffle` nearly tie on 3/4 families while dropping `ordered_exclusion_v4` `+0.023 → −0.013`). Any future frozen confirmatory `DRAFT-K4-BUDGET` registration must therefore pair **sender `B0 ≥ 70%` per family** (e.g., `Qwen2.5` sender) with **clause-boundary / entity-aligned `K=4` slots** after Pythia-70M PyTorch parity passes.

*Provenance:* pre-registered `7b00dd3` (executed checkpoints `sig=1b31625f5148cf7d`, `runtime_seconds=3027.86`; post-train Panel 3 legend polish `sig=6b7df61a2ab1fb78`, `140.9s` cached re-render, zero retraining). Report `bench/causal_relay_30_report.json` (`ea015cf5a28ad98cd7ec50da3d26599cef4f74eae5a744c1a14a1bcd037483ca`) · figure `assets/causal_relay_30_v04_ordered_pilot.png` (`43c51473ec698b91cfaf41adbde1db54a1d1ad0025e37b1c0924b852ca41011f`) · runner SHA-256 `29253fd7b953ae1e3754e955073b359f864d057805a5da50e73d155517d283b4`. Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C53`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
