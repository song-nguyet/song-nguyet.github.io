# Note #28 — `CAUSAL-RELAY-25` (`C48`): `DRAFT-K4-BUDGET` dev-only pilot (`v0.3`, matched-budget `K=4` vs `4×K1`) — **`0/4` null result & 3 freeze-gate lessons**

*2026-12-26 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

> **Scope boundary (`bench/PREREG_DRAFT_K4_BUDGET.md` §I):** This is a **development-only pilot** on the exposed `v0.3` prototype pool (`80` pairs / `160` prompts; canonical SHA-256 `091fbaccc13892913bc435450ff0eb677119a5df259d8b6c0105d5a9a471152c`). It is **not** a confirmatory freeze/execution of `DRAFT-K4-BUDGET` (Pythia-70M reference parity and newly sequestered families remain open).

Pre-registered at [`a0d0af1`](https://github.com/song-nguyet/song-nguyet.github.io/commit/a0d0af1) (`2026-12-26 11:06:11 +0700`, committed **before** extract/grad-check/eval; pre-eval extractor fixes `e0ccc14` / `17b8653`; post-training `K4_FAMILIES` bootstrap + exact `df=3` `t`-CI + Panel 1 label polish `3b8aa48` / `sig=428788a48e3f5675`, resuming all 15/15 checkpoints from `c23667681a97516f` with zero retraining). **15/15** gradient checks (`7e-6`–`6.553e-3`), zero new HF downloads, `SmolLM2-135M L18 → Qwen2.5-0.5B L14` (`W_orth_S18_to_Q14` neutral `R²=0.3903`, train-only `med||XW||: 1.075 → 1.0000` shared across all arms), `11,778`p, **5 fresh seeds `28101..28105`**.

![CAUSAL-RELAY-25](../assets/causal_relay_25_k4_budget_pilot.png)

## 1. Pre-registered pilot hypotheses (`0/4` PASS, directional exact `2^16` pair-level Holm)

- **H1 (PRIMARY matched-budget `Δ_sym(K4_distinct − K1_repeat4) > +0.15`, `16` exact pairs): FAIL** — **`−0.0009 nats`** (`t [−0.0022, +0.0003]`, `pair boot [−0.0035, +0.0016]`, `1/5`, `exact ext=46173/65536`, `pair Holm p=1.00000`). Diagnostic `df=3` family-level `t`-CI95: **`−0.0009 [−0.0064, +0.0045]`** (`within_family_sd=0.0056`, `between_family_sd=0.0034`).
- **H2 (`Δ_sym(K4_distinct − K4_shuffle) > +0.10`, `16` exact pairs): FAIL** — **`−0.0001 nats`** (`t [−0.0017, +0.0015]`, `3/5`, `exact ext=35563/65536`, `pair Holm p=1.00000`).
- **H3 (`logP(K4_distinct − nosnd_Q14) > +1.00`, `16` pairs): FAIL** — **`−0.2093 nats`** (`t [−0.2849, −0.1336]`, **`0/5`**, `exact ext=65469/65536`, `pair Holm p=1.00000` — trained `K4` is **worse** than zero-sender!).
- **H4 (`Δ_sym(K4_distinct − K1_single) > +0.15`, `16` exact pairs): FAIL** — **`−0.0010 nats`** (`t [−0.0023, +0.0002]`, `1/5`, `exact ext=46052/65536`, `pair Holm p=1.00000`).

## 2. Plain-text `B0` & 5-seed validation summary (`E/F/G/H` disjoint from train `A/B/C/D`)

| System / Arm | Wire FP16 | `val` T1 / T5 | `val` Bin% | `val` `logP` | `val` `Δ_sym` | `||ΔW||_F` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SmolLM2-135M` `B0` plain text | text | `0.0% / 56.2%` | **`65.6%`** | `−3.660` | — | — |
| `Qwen2.5-0.5B` `B0` plain text | text | **`9.4%`** / `50.0%` | **`65.6%`** | **`−3.148`** | — | — |
| `K4_distinct` (`tail4`, `11,778`p) | `4,608 B` | `0.0% / 0.0%` | `50.0%` | `−5.527` | `−0.0007` | `2.775` |
| `K1_repeat4` (`4×[-2]`, `11,778`p) | `4,608 B` | `0.0% / 0.0%` | `50.0%` | `−5.685` | `+0.0002` | `2.964` |
| `K1_single` (`[-2]`, `11,778`p) | `1,152 B` | `0.0% / 0.0%` | `50.6%` | `−5.716` | `+0.0003` | `2.951` |
| `K4_shuffle` (reversed `tail4`) | `4,608 B` | `0.0% / 0.0%` | `50.0%` | `−5.583` | `−0.0006` | `2.775` |
| `nosnd_Q14` (`0`p) | `0 B` | `0.0% / 50.0%` | `50.0%` | `−5.318` | `0.0000` | `0.000` |

**Per-family plain-text `B0` binary accuracy (identical for both `SmolLM2-135M` and `Qwen2.5-0.5B`!):** `injective_assignment 100.0%`, `set_intersection 62.5%`, **`boolean_circuit 50.0%` (chance)**, **`weighted_route_choice 50.0%` (chance)**.

## 3. Three concrete lessons before freezing confirmatory `DRAFT-K4-BUDGET`

1. **`tail4` carries no answer cue on question-ending deductive prompts:** Unlike `v2` (where `[-5:-1]` includes the polarity/entity word), `v0.3`'s `tail4` sits on generic trailing tokens (`"is listed by every registry"`, `"What is the output code"`, `"has the lower total cost"`).
2. **Disjoint label codebooks (`A/B/C/D` → `E/F/G/H`) expose prior memorization:** Because `development_train` optimizes solely over `' A'..' D'`, the `11,778`p stitcher pushes `||ΔW||_F ≈ 2.8–3.0` onto train-code logits and ignores sender swaps (`sw = 0.0%`), driving held-out `' E'..' H'` `logP` *below* zero-sender (`−5.53` vs `−5.32`).
3. **Screen `B0` solvability before including a task family:** At `135M`/`0.5B` scale, 2 of 4 `v0.3` families (`boolean_circuit`, `weighted_route_choice`) sit at `50.0%` chance even in plain English — any confirmatory `DRAFT-K4-BUDGET` suite must either use larger/capable senders or verify `B0 > 50%` on every sequestered family, and test content/answer-bearing slot selection (not generic question-tail `tail4`).

*Provenance:* pre-registered `a0d0af1` (extractor fixes `e0ccc14`, `17b8653`; post-train agg + chart `3b8aa48` / `sig=428788a48e3f5675`, resuming `c23667681a97516f`; `extract_seconds=250.89`). Report `bench/causal_relay_25_report.json` (`aeb922fe17b1962dfd696d19068aaf2d4ac103dca39120e2ac58e38801f4f067`) · figure `assets/causal_relay_25_k4_budget_pilot.png` (`fead2b8b9bebbc95bcafc114ab5f1e302e0c784e72387ff6c850cf86c1b76331`). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C48`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
