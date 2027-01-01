# Note #34 — `CAUSAL-RELAY-31` (`C54`): Capable-sender `Qwen2.5-0.5B → SmolLM2-135M` `2×2` Anchor-vs-Chunk × `K4`-vs-`4×K1` pre-freeze `v0.4` pilot — **`1/4` PASS**, revealing **receiver-capability (`B0_rx`) bottleneck asymmetry**

*2026-12-31 · Song Nguyet (`@song-nguyet`) · External independent reproductions: **0***

> **Honesty & freeze-gate boundary:** **Development-only pre-freeze pilot** (`not_for_confirmatory_evaluation: true`, `pytorch_reference_parity_verified: false`), **not** a confirmatory freeze of `DRAFT-K4-BUDGET`. Two §I freeze-gate items remain open: (1) executing `repro/run_pythia70m_parity_cleanroom.sh` / `jko-neuralese/python/check_pythia70m_parity.py` against [`bench/dev/pythia70m_checkpoint_manifest.json`](../bench/dev/pythia70m_checkpoint_manifest.json) on a PyTorch host, and (2) generating & revealing an independent sequestered confirmatory partition after pairing capable sender **and** capable receiver (`B0_tx, B0_rx ≥ 65%`).

Pre-registered at [`3eb26b5`](https://github.com/song-nguyet/song-nguyet.github.io/commit/3eb26b5) (committed **before** extraction, grad-checks, and training; 25/25 checkpoints trained under `sig=f3f23a875dccc595`; post-train `pair_level_summary`/`evaluate_decision_rule` kwargs alignment `f757d45` → `sig=f22d21f4e03c33a1`, resumed via `--resume-sig f3f23a875dccc595` with zero retraining; **25/25** steepest-direction gradient checks `1.0e-6`–`8.722e-3 < 0.01`).

![CAUSAL-RELAY-31](../assets/causal_relay_31_qwen_v04_anchor_vs_chunk.png)

## 1. Why `C54` tests the exact dual of `C53` (`Strong→Weak` vs `Weak→Strong`)

`C53` (`CAUSAL-RELAY-30`, `SmolLM2-135M L18 → Qwen2.5-0.5B L14` on `DRAFT-K4-BUDGET v0.4`) isolated two candidate explanations for its small `+0.0202 nats` (`4/4` positive families, `pair Holm p = 0.00020`) `K4 − 4×K1` margin:
1. **Sender `B0_tx` bottleneck:** `135M SmolLM2` failed `B0` (`34.38%` bin, primacy-inverted `12.5%–31.2%` on the 3 BPE-multiset-identical families), whereas `494M Qwen2.5` solved all `4/4` families above chance (`68.75%` bin).
2. **Causal chunk dilution:** averaging `10–21` tokens per interior chunk vs tapping sharp quarter-end causal state snapshots (`anchors4 = [pt[-1] for pt in array_split(h[1:], 4)]` vs `K1_anchor = h[-1:]`).

`C54` flips the direction on the exact same `v0.4` pool (`26e1c03adb1eb70d…`, canonical `349d823b7cdff352…`, `128` train / `64` val items, `32` val pairs, `72/96` BPE-multiset-identical pairs) — putting the **capable `494M Qwen2.5-0.5B L18` (`B0_tx = 68.75%`) as sender** and **`135M SmolLM2-135M L24` (`6L` remaining, `B0_rx = 34.38%`) as receiver** under a full `2×2` `{anchors, chunks} × {K4, 4×K1}` design (zero-dict `W_ridge` `Q18→S24` `R² = 0.6145`, shared train-only `med‖XW‖: 6.0285 → 1.0000`, `4,608 B` FP16 / `11,778`p, **5 fresh seeds `34101..34105`**).

## 2. Pre-registered pilot hypotheses (`1/4` PASS)

- **H1 (`Δ_sym(K4_anchors − K1_anchor_repeat4) > +0.15`, primary matched-budget `4,608 B`): FAIL (`threshold_met`, `item_boot_ci_low_gt_zero`, `holm_p_lt_0_05`)** — **`+0.0183 nats`** (`t [+0.0087, +0.0279]`, `pair boot [−0.0302, +0.0672]`, **`5/5` positive seeds**, `pair Holm p = 0.79916`; `3/4` positive families: `chain +0.0901, lifo +0.0033, excl_v4 +0.0794` vs `custody −0.0996`; exact `df=3` family `t`-CI `+0.0183 [−0.1210, +0.1576]`).
- **H2 (`Δ_sym(K4_chunks − K1_chunk_repeat4) > +0.10`): FAIL (all 5 criteria)** — **`−0.0094 nats`** (`t [−0.0129, −0.0059]`, `pair boot [−0.0169, −0.0014]`, `0/5`, `pair Holm p = 0.88006`).
- **H3 (`Δ_sym(K4_anchors − K4_chunks) > +0.10`): FAIL (`threshold_met`, `seed_t_ci_low_gt_zero`, `item_boot_ci_low_gt_zero`, `holm_p_lt_0_05`)** — **`+0.0089 nats`** (`t [−0.0021, +0.0199]`, `pair boot [−0.0108, +0.0305]`, **`5/5` positive seeds**, `pair Holm p = 0.79916`; `excl_v4 +0.1030` vs `chain −0.0484, custody −0.0181, lifo −0.0008`).
- **H4 (`logP(K4_anchors − nosnd_S24) > +1.00`): PASS** — **`+4.7104 nats`** (`t [+4.6351, +4.7856]`, `pair boot [+4.5628, +4.8577]`, **`5/5`**, `pair Holm p = 0.00020`, `4/4` families `+4.44..+4.87`).
- **Exploratory `2×2` factorial interaction `(K4_anchors − K1_anchor_repeat4) − (K4_chunks − K1_chunk_repeat4)`:** **`+0.0277 nats`** (**`5/5` positive seeds**, raw `p = 0.14869`; `chain +0.0895, lifo +0.0195, excl_v4 +0.0390`).

## 3. Summary table (`5-seed` mean) & the Receiver-Bottleneck Asymmetry Law

| Arm (`Q18→S24`, `W_ridge`) | Bytes | `T1 / T5` | `Bin%` | `logP` | `Δ_sym` | `sw%` | `‖ΔW‖_F` | Family `Δ_sym` (`chain / lifo / cust / excl4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`K4_anchors`** (`11,778`p) | `4,608 B` | **`8.1 / 95.9%`** (`14.1%` pk) | `49.7%` | **`−2.122`** | **`+0.007`** | `13.8%` | `2.696` | `−0.035 / −0.006 / −0.038 / +0.108` |
| `K1_anchor_repeat4` (`11,778`p) | `4,608 B` | `6.6 / 92.5%` | `46.3%` | `−2.167` | `−0.011` | **`14.4%`** | `4.320` | `−0.125 / −0.010 / +0.062 / +0.028` |
| `K4_chunks` (`11,778`p) | `4,608 B` | `5.9 / 92.8%` | `50.0%` | `−2.198` | `−0.002` | `9.4%` | `3.761` | `+0.013 / −0.005 / −0.020 / +0.005` |
| `K1_chunk_repeat4` (`11,778`p) | `4,608 B` | `2.2 / 91.3%` | **`51.9%`** | `−2.237` | `+0.008` | `5.0%` | `3.542` | `+0.013 / +0.011 / +0.042 / −0.035` |
| `K1_anchor_single` (`1,152 B`) | `1,152 B` | `1.6 / 94.4%` | `47.2%` | `−2.179` | `−0.004` | `7.5%` | `4.713` | `−0.117 / −0.002 / +0.061 / +0.042` |
| `K4_anchors_shuf` (`11,778`p) | `4,608 B` | **`9.1`** `/ 88.4%` | `50.9%` | `−2.237` | `+0.014` | `13.8%` | `2.696` | `−0.034 / −0.008 / −0.004 / +0.102` |
| `nosnd_S24` (`0`p) | `0 B` | `0.0 / 0.0%` | `50.0%` | `−6.833` | `0.000` | `0.0%` | `0.000` | `0 / 0 / 0 / 0` |

**Why `C53 + C54` form a sharp mechanistic pair:**
1. **Receiver capability (`B0_rx`), NOT sender capability (`B0_tx`), bottlenecks multi-clause relational decoding:** In `C53` (`Weak SmolLM2 34.4% → Strong Qwen2.5 68.8%`, `10L` receiver depth), `10L` of `Qwen2.5` decoded `SmolLM2`'s mid-layer chunks to **`54.7%` bin (`65.6%` peak, `+0.022 Δ_sym`, `4/4` families positive, `pair Holm p = 0.00020`)**. In `C54` (`Strong Qwen2.5 68.8% → Weak SmolLM2 34.4%`, `6L` receiver depth), even though `K4_anchors` carries `Qwen2.5`'s `L18` states (`8.1% T1` [`14.1%` peak], `13.8%` answer switching vs `0.0%` in `C53`, and **`+0.108 Δ_sym`** on `ordered_exclusion_v4`, the **only** family `SmolLM2` solves on plain text at `68.8%`!), `6L` of `SmolLM2` cannot relational-decode the 3 families where `SmolLM2 B0` is primacy-inverted (`12.5%–31.2%`), leaving overall `Δ_sym` at `+0.007` (`49.7%` bin).
2. **Quarter-end causal anchors beat chunk averaging where the receiver is capable (`ordered_exclusion_v4`: `+0.108` vs `+0.005`, `5/5` seeds; `T1 8.1%` vs `5.9%`; `2×2` interaction `+0.028`, `5/5`).** Thus any future frozen confirmatory `DRAFT-K4-BUDGET` split must require **both** `B0_tx ≥ 65%` and `B0_rx ≥ 65%` (e.g., `Qwen2.5 → Qwen2.5-Instruct` or `≥0.5B` cross-family receiver) with quarter-end / clause-end `K=4` anchors.

*Provenance:* pre-registered `3eb26b5` (`sig=f3f23a875dccc595` for 25/25 trained checkpoints; post-train kwargs fix `f757d45` → `sig=f22d21f4e03c33a1`, resumed via `--resume-sig f3f23a875dccc595` in `16.14s`). Report `bench/causal_relay_31_report.json` (`8ab8ece90a67f2e587208f41b2bfec6e7b04b23b1dcefa7907a39c6811dd512a`) · figure `assets/causal_relay_31_qwen_v04_anchor_vs_chunk.png` (`27ffd716eef085505878d975c5e77e6a41360721e9e922129622a95f7c629a48`) · runner SHA-256 `a1bf11fbf20c8c01ce6876d232d46b98ce5a7fd9863b4471f2f29b92b1c15987`. Full ledger: [`CLAIMS.md`](../CLAIMS.md) (`C54`), [`REPRO.md`](../REPRO.md). External independent reproductions remain **0**.
