# Note #31 — `CAUSAL-RELAY-28` (`C51` / `C48b`): Shared-codebook 2-family `K4_chunks` vs `4×K1_mean` & `K4_tail4` dev-only pilot — **`1/4` PASS**, cleanly disentangling codebook & slot-position confounds

*2026-12-27 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

> **Scope boundary:** **Development-only diagnostic pilot** (`not_for_confirmatory_evaluation: true`), **not** a confirmatory freeze of `DRAFT-K4-BUDGET`. Reuses exposed `v0.3` templates (`overlap_with_v03_prompts = 28`), `F=2` families (descriptive only — no family-level `t`-CI claimed), and cached `SmolLM2-135M L18 → Qwen2.5-0.5B L14`. Pythia-70M reference parity and newly sequestered families remain open per [`bench/PREREG_DRAFT_K4_BUDGET.md`](../bench/PREREG_DRAFT_K4_BUDGET.md) §I.

Pre-registered at [`42a8ea5`](https://github.com/song-nguyet/song-nguyet.github.io/commit/42a8ea5) (committed **before** extraction, grad-checks, and eval; pre-eval FD step calibration `a5bcec4`, executed checkpoints `sig=ec75c82aede36531`; post-training chart-only label polish `sig=98407c85db4aa798`, zero retraining; **20/20** steepest-direction gradient checks `1.2e-5`–`6.658e-3`).

![CAUSAL-RELAY-28](../assets/causal_relay_28_c48b_shared_pilot.png)

## 1. Design isolating both `C48` confounds

Built in `bench/dev/causal_relay_c48b_shared_pool.json` (`96` pairs / `192` unique normalized prompts, file SHA-256 `c85dd7756de7ce455d525942668894421426c94c0e1ab0e916d4ac17e30f3664`, canonical SHA-256 `6ac835b119413b8a3ba9023a353780d52b991a8325fb2c37e58c2b2bad88e46f`; `v0.1`–`v0.3` untouched):

1. Keeps **only the 2 `B0`-solvable families** from `C48`: `set_intersection` and `injective_assignment` (excludes `boolean_circuit` and `weighted_route_choice`, both `50.0%` chance even in plain text).
2. Uses a **shared codebook `A/B/C/D`** across `development_train` (`t0, t1`, `64` pairs / `128` items, person IDs `00..31`) and `development_validation` (`t2, t3`, `32` pairs / `64` items, person IDs `32..47`).
3. Replaces question-tail `tail4` with **4 contiguous interior chunk means** (`K4_chunks`) vs **4× repeated global interior mean** (`K1_mean_repeat4`) — matching `100%` interior token coverage, `4,608 B` FP16, `4` receiver positions, and `11,778` params — plus `K1_mean_single` (`1,152 B`), `K4_tail4` (`4,608 B` codebook-only control vs `C48`), `K4_shuffle` (reversed `[3,2,1,0]`), and `nosnd_Q14` (`0 B`). Zero-dict neutral `W_orth_S18_to_Q14` (`R²=0.3903`, train-only `med‖XW‖: 0.7202→1.0000`), `5` fresh seeds `31101..31105`.

## 2. Pre-registered pilot hypotheses (`32` pairs — **`1/4` PASS**, directional pair-level Holm)

- **H1 (`Δ_sym(K4_chunks − K1_mean_repeat4) > +0.15`, primary matched-budget `4,608 B`): FAIL (`threshold_met`, `seed_t_ci_low_gt_zero`, `>=4/5`)** — **`+0.0377 nats`** (`t [−0.0311, +0.1065]`, `pair boot [+0.0274, +0.0491]`, `3/5`, `mc ext=70/20000`, `pair Holm p=0.00355`; descriptive `F=2`: `set_intersection −0.0269`, `injective_assignment +0.1023`).
- **H2 (`Δ_sym(K4_chunks − K4_shuffle) > +0.10`): FAIL (`threshold_met`, `seed_t_ci_low_gt_zero`)** — **`+0.0622 nats`** (`t [−0.0012, +0.1255]`, `pair boot [+0.0494, +0.0754]`, **`5/5`**, `mc ext=1/20000`, `pair Holm p=0.00020`; `set_intersection −0.0070`, `injective_assignment +0.1313`).
- **H3 (`logP(K4_chunks − nosnd_Q14) > +1.00`): PASS** — **`+2.3637 nats`** (`t [+2.2969, +2.4305]`, `pair boot [+2.2325, +2.4911]`, **`5/5`**, `mc ext=0/20000`, `pair Holm p=0.00020`; `nosnd_Q14 −4.3981`).
- **H4 (`Δ_sym(K4_chunks − K4_tail4) > +0.15`): FAIL (`threshold_met` only)** — **`+0.1065 nats`** (`t [+0.0382, +0.1747]`, `pair boot [+0.0929, +0.1200]`, **`5/5`**, `mc ext=0/20000`, `pair Holm p=0.00020`; `set_intersection +0.0896`, `injective_assignment +0.1233`).

Exploratory: `K4_chunks − K1_mean_single` **`−0.0055 nats`** (`t [−0.0733, +0.0622]`, `2/5`; `set_intersection −0.1020`, `injective_assignment +0.0909`). `K4_tail4 − nosnd_Q14` **`+2.1780 nats`** (`5/5`).

## 3. Summary table (`5-seed` mean) & key takeaway

| Arm (`S18→Q14`, `W_orth`) | Bytes | `T1 / T5` | `Bin%` | `logP` | `Δ_sym` | `sw%` | `‖ΔW‖_F` | `set_int` / `inj_asg` `Δ_sym` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SmolLM2-135M B0` plain text | text | `0.0 / 75.0%` | **`68.8%`** | `−2.938` | — | — | — | (`53.1%` / `84.4%` bin) |
| `Qwen2.5-0.5B B0` plain text | text | **`26.6 / 100.0%`** | `67.2%` | `−2.151` | — | — | — | (`65.6%` / `68.8%` bin) |
| **`K4_chunks`** (`11,778`p) | `4,608 B` | `3.8 / 100.0%` | **`59.4%`** | `−2.034` | `+0.106` | `3.8%` | `2.149` | `+0.089` / **`+0.124`** |
| `K1_mean_repeat4` (`11,778`p) | `4,608 B` | `3.8 / 100.0%` | `58.1%` | **`−2.000`** | `+0.069` | `4.4%` | `2.051` | `+0.116` / `+0.022` |
| `K1_mean_single` (`11,778`p) | `1,152 B` | **`19.4 / 100.0%`** | `56.2%` | `−2.044` | **`+0.112`** | **`11.9%`** | `1.824` | **`+0.191`** / `+0.033` |
| `K4_tail4` (`11,778`p) | `4,608 B` | `0.0 / 100.0%` | `50.0%` | `−2.220` | `−0.000` | `0.0%` | `2.631` | `−0.001` / `+0.001` |
| `K4_shuffle` (`11,778`p) | `4,608 B` | `1.2 / 100.0%` | `54.1%` | `−2.188` | `+0.044` | `1.9%` | `2.149` | `+0.096` / `−0.007` |
| `nosnd_Q14` (`0`p) | `0 B` | `0.0 / 25.0%` | `50.0%` | `−4.398` | `0.000` | `0.0%` | `0.000` | `0.000` / `0.000` |

**Why `C48b` matters:**
1. **Clean 2-factor dissociation of `C48`'s `0/4` wall:** Fixing the codebook (`A–D` shared) jumps `K4_tail4` `logP` by **`+2.18 nats`** past `nosnd_Q14` (`100%` Top-5), **yet `K4_tail4` stays dead flat at `Δ_sym = 0.0000` / `50.0%` bin / `0%` switch** — proving `tail4` on generic question tokens carried zero pair-discriminative signal! Switching to interior chunk pooling lifts `Δ_sym` to `+0.106..+0.112` (`5/5`, `59.4%` bin, beating `Qwen2.5 B0` `logP −2.151`).
2. **Task-structure split under matched `4,608 B`:** `K4_chunks` fails `H1` overall (`+0.0377`, `3/5`) because `set_intersection` is **order-insensitive bag membership** (where `K1_mean_single` hits **`+0.191 / 19.4% T1`** and beats `K4_chunks` `+0.089`!), whereas **`injective_assignment`** (position-sensitive 8-clause elimination!) gives `K4_chunks` **`+0.124`** vs `K1_mean_repeat4 +0.022`, `K1_mean_single +0.033`, and `K4_shuffle −0.007`! That directly motivates **positional/multi-clause reasoning tasks** (not bag-membership tasks) for any future confirmatory `DRAFT-K4-BUDGET` freeze.

*Provenance:* pre-registered `42a8ea5` (`a5bcec4` pre-eval FD step fix; executed `sig=ec75c82aede36531`, post-train chart polish `sig=98407c85db4aa798`, `runtime_seconds=5973.59` train + `86.8` chart re-render). Report `bench/causal_relay_28_report.json` (`6ead5dbcbde175544b138761c20bf3d7a4531cb727ae27513e32e9a9af56ca46`) · figure `assets/causal_relay_28_c48b_shared_pilot.png` (`3d735d71a432d47f3bd9cad7785cfe3b8a5e5805670af23ddbfcb1ec3a490032`). Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C51`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
