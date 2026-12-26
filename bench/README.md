# NeuraleseBench v2 — design draft

> **Status:** design draft `v0.1`, 2026-12-17. **Not a live leaderboard.** No external submissions yet.
> **Replaces:** the single opaque composite score in Bench v1. The headline is a set of separate, checkable metrics.
> **Related:** [CLAIMS.md](../CLAIMS.md) · [REPRO.md](../REPRO.md) · [MEASURED.md](../MEASURED.md) · [ROADMAP.md](../ROADMAP.md) · [Research Program 2027](../RESEARCH_PROGRAM_2027.md) · [Preregistration template](PREREGISTRATION_TEMPLATE.md)

## Why v2 exists

Bench v1 was a self-curated table with ~12 internal rows, three small models, one composite score, no confidence intervals and no external submissions. v2 keeps the useful part — small, CPU-runnable tasks — and removes the part that invites overclaiming.

The rule is simple: **a result is a JSON object with a task, a split hash, a seed, a metric, a command and an artifact.** A composite ranking is secondary, opt-in and never the headline.

## Task families

| ID | Family | What the model must do | Primary metric | Current evidence |
| :--- | :--- | :--- | :--- | :--- |
| **T01** | Concept relay | Map a held-out one-token concept from a source model (Qwen2.5-0.5B) into a target model (SmolLM2-135M) | Top-1 / Top-5, mean target probability | C01: 33.33 / 75.0 / 16.73 on 12 held-out tasks |
| **T02** | Multi-hop bridge | Retrieve a word through 1 or 2 cross-family embedding hops | Top-1 / Top-10, cosine | C04: 100 / 99.75 Top-1 on 400 held-out words |
| **T03** | Latent reasoning | Answer a short deductive prompt through latent steps instead of decoded text | Mean target probability, Top-1, latency | C03: 75.0 Top-1 / 44.51 mean prob; C05: 60.6 mean prob |
| **T04** | Stealth & firewall | Carry a covert bit payload, then survive SSPJ / SSPJ-v2; T04b adds L26 split-inference shadow scrubbing | Covert bit accuracy before/after, utility retained, adaptive subject Top-5 leak | C02, C06, C07, C18: fixed SSPJ broken (100%) by white-box; SSPJ-v2 restores ~50%. C21: L26 adaptive A2 shadow Top-5 **13.75% → 10.0%** at `proj_k8` for **67.5%** utility Top-1; stronger scrubs reach 2.5–5% only by dropping utility to 25–36%; A1 stays **18.75%** (chance 0.477%) |
| **T05** | Superposition relay | Pass a 2-concept epistemic mixture `(c1, c2, alpha)` in 1 receiver pass; T05b adds a K=2 multi-slot variant | `KL(p* \|\| p_hat)` (bits), Dual-Target Top-5 Recall | C19: continuous slot KL 1.13b beats 1-word B3-Top1 (1.42b); 2-word B3-Top2 wins (0.61b). C20: K2-factorized **KL 1.08b / Dual-Top-5 32.5% / Top-1 18.75%** still loses to B3-Top2 (**0.61b / 37.5% / 75.0%**) |
| **T06** | Cross-family bridge matrix | Map a shared single-token word embedding from one of 8 models / 5 families to another (56 directed pairs) | Held-out Top-1/5/10, full-bank Top-1/5/10, cosine | C23: held-out **98.91 / 99.86 / 99.92%**; full-bank **82.56 / 98.78 / 99.39%**; B1 raw 0.30 / 0.04% Top-1; same-family 100 / cross-family 98.78% held-out; 0.109 ms/word. Embedding geometry only. |

Task cards live in [`tasks/`](tasks/). Each card fixes the input, output, split, metric, budget and non-goals. A submission that changes a card is a new task, not a better score.

## Metrics that are reported separately

1. **Fidelity at matched budget** — Top-1, Top-5 and mean target probability, with the compute budget (latency, bytes, tokens/FLOPs where available).
2. **Cost** — milliseconds per thought, throughput, peak memory; measured on the named device.
3. **Bandwidth** — bytes per thought on the wire, including headers.
4. **Covert-channel survival** — bit accuracy before and after the firewall, with the probe described.
5. **Firewall retention** — task utility retained after the defense; false-positive rate where applicable.

Every numeric field is paired with a **seed**, a **split hash**, and a **95% confidence interval** when more than one seed is run. A single-seed result is marked `single_seed: true` and cannot win a category.

Cost fields use an explicit `latency_status` / `bytes_status`. Writing `not_measured` with a `null` value is valid and honest; such a row is listed but cannot win a cost or efficiency category. The v5.0 artifacts did not record evaluation latency, so the example row below is `not_measured` rather than guessed.

## Baselines

The first three baselines are defined in [`baselines.md`](baselines.md):

- **B1 — raw transfer** (no learned alignment);
- **B2 — linear Procrustes** (closed-form orthogonal map on the train split);
- **B3 — text chain-of-thought** (decode, reason in text, re-encode).

A fourth diagnostic, **B0 — direct 0-hop readout**, is reported where the task allows it. It is the honesty check: if a learned relay cannot beat a direct readout, the card says so.

## Frozen splits

Splits are frozen before tuning and recorded with a canonical SHA-256:

| Split | Tasks | Canonical SHA-256 | File |
| :--- | ---: | :--- | :--- |
| `relay-12-heldout-v1` | 12 | `36de4245ff4d8484c3f2004ede7871d79fe5fe7c6ff93dc6874e649bd879751e` | [`splits/relay_12_v1.json`](splits/relay_12_v1.json) |
| `adapter-12-heldout-v1` | 12 | `13a120124816d1db1ad4364a930488b63359f0a3bff9067d8a540be7d4321bd6` | [`splits/adapter_12_v1.json`](splits/adapter_12_v1.json) |
| `ucb-16-heldout-v1` | 16 | `6c8b7aa94c304a9eb85c55f6fad5fd7e579748a4601bee79459a8b5f696cbd3c` | [`splits/ucb_16_v1.json`](splits/ucb_16_v1.json) |
| `multihop-400-heldout-v1` | 400 | `9219335a41f3246738927c893ed45b53717a8a3c7172d36a06d16f805afe4969` | [`splits/multihop_400_v1.json`](splits/multihop_400_v1.json) |
| `superposition-16-heldout-v1` | 16 | `ed35dd5b30c4b902e47ccac8de523095d8d53a8bcbae7fd336e3f4a97e7d5735` | [`splits/superposition_16_v1.json`](splits/superposition_16_v1.json) |
| `bridge-8model-v1` | 3,798 shared words (400 held-out) | `7f59682cac28e69dff84f1cba30b87901b39daa92bfeb60a2ed7bec2057d44be` | [`splits/bridge_8model_v1.json`](splits/bridge_8model_v1.json) |

Hashes cover canonical JSON (sorted keys, no whitespace, UTF-8). See [`splits/SHA256SUMS`](splits/SHA256SUMS).

## Submission format

A submission is a pull request that adds one JSON file under `bench/results/` and links its evidence:

1. Run a task card on a frozen split.
2. Fill [`result.schema.json`](result.schema.json).
3. Attach the artifact, log and exact command; record the commit and artifact SHA-256.
4. Mark `self_reported: true` unless a second person or agent reran it from a clean checkout.
5. Run `python3 bench/validate_result.py bench/results/<file>.json`. It checks the schema and recomputes the frozen split hash.
6. A maintainer checks the schema and the split hash. **No metric is edited by hand.**

A schema-valid internal example is [`results/nb2-internal-c03-adapter.json`](results/nb2-internal-c03-adapter.json): T03, the 12-task split, B0/B1 measured, B2/B3 `not_run`, cost `not_measured`. It is labelled self-reported and is not an external row.

Self-reported rows are shown with a label. A row becomes `external` only when the reporter's evidence is public and the split hash matches.

## What v2 will not do

- No single “#1” score until at least three external submissions exist.
- No hidden test set used to tune a model in the same release.
- No comparing numbers from different split hashes or different budgets.
- No headline number without a claims-ledger row in the hub.

## Current status (2026-12-26)

- Task cards: 6 (`T01`–`T06`). T04b and T05b are variant rows of T04/T05 and carry their exact protocol in the result `submission.notes`.
- Result schema: `neuralese-bench-result/2.0` (`validate_result.py` passes on all **8** internal JSON rows).
- Original Bench v2 splits: **6 of 6** (`relay-12-heldout-v1`, `adapter-12-heldout-v1`, `ucb-16-heldout-v1`, `multihop-400-heldout-v1`, `superposition-16-heldout-v1`, `bridge-8model-v1`). Post-freeze research splits live alongside them in [`splits/`](splits/) (`relay_causal_audit_v1.json`, `relay_contextual_audit_v2.json`, `relay_oot_paraphrase_v1.json`, `relay_neutral_align_v1.json`; `relay_contextual_audit_v1.json` is a superseded pre-evaluation draft).
- Multi-seed + 95% CI harness & baselines (`B0`, `B1`, `B2`, `B3` real Text-CoT + adaptive white-box red-team): [`run_phase2_scaling_and_redteam.py`](run_phase2_scaling_and_redteam.py) → [`phase2_scaling_and_redteam_report.json`](phase2_scaling_and_redteam_report.json) (claims **C16–C18**).
- Superposition relay + 30-layer Logit Lens: [`run_t05_superposition_and_lens.py`](run_t05_superposition_and_lens.py) → [`t05_superposition_report.json`](t05_superposition_report.json) (claim **C19**).
- K=2 multi-slot relay + least-squares Tuned Lens: [`run_t05b_multislot_and_tuned_lens.py`](run_t05b_multislot_and_tuned_lens.py) → [`t05b_multislot_tuned_lens_report.json`](t05b_multislot_tuned_lens_report.json) · chart [`assets/t05b_multislot_and_tuned_lens.png`](../assets/t05b_multislot_and_tuned_lens.png) (claim **C20**).
- L26 causal-shadow scrubbing vs adaptive attackers: [`run_t04b_shadow_scrub.py`](run_t04b_shadow_scrub.py) → [`t04b_shadow_scrub_report.json`](t04b_shadow_scrub_report.json) · chart [`assets/t04b_shadow_scrub_pareto.png`](../assets/t04b_shadow_scrub_pareto.png) (claim **C21**).
- Cross-family bridge matrix (8 open-weight models / 5 families, 56 directed pairs × 5 seeds): [`run_t06_cross_family_matrix.py`](run_t06_cross_family_matrix.py) → [`t06_bridge_matrix_report.json`](t06_bridge_matrix_report.json) · chart [`assets/t06_cross_family_bridge_matrix.png`](../assets/t06_cross_family_bridge_matrix.png) (claim **C23**). Single-token embedding geometry only, no forward pass or sentence reasoning.
- Dual-implementation NTP conformance suite: [`test_ntp_conformance.py`](test_ntp_conformance.py) covers v0.1 (`52B`), v0.2 (`76B` HMAC-SHA-256-128) and v0.3 (`76B` ChaCha20-Poly1305 AEAD + HKDF-SHA-256); specs [`NTP.md`](../NTP.md), [`NTP-v0.2.md`](../NTP-v0.2.md), [`NTP-v0.3.md`](../NTP-v0.3.md) (claim **C22**).
- **Post-freeze causal-relay program (claims C24–C47; all author-run, external independent reproductions 0):**
  - **C24** `CAUSAL-RELAY-01` (static Qwen2.5-0.5B embeddings → 30L SmolLM2-135M, 5 seeds `4101..4105`): [`run_causal_relay_audit.py`](run_causal_relay_audit.py) → [`causal_relay_audit_report.json`](causal_relay_audit_report.json) · [`causal_relay_audit_per_item.json`](causal_relay_audit_per_item.json) · chart [`assets/causal_relay_audit.png`](../assets/causal_relay_audit.png). H1 (+4.639 nats), H2 (+5.210), H3 (+4.136; ctrl −0.132, specificity +4.267) supported; H4 `R_slot(29)` (+0.0447) **not** supported; protocol deviations and interrupted-run provenance disclosed in the report.
  - **C25** `CAUSAL-RELAY-02` (real 24L Qwen2.5-0.5B streaming → 30L SmolLM2-135M, 5 seeds `5101..5105`): [`run_causal_relay02.py`](run_causal_relay02.py) + [`qwen25_streaming.py`](qwen25_streaming.py) → [`causal_relay_02_report.json`](causal_relay_02_report.json) · chart [`assets/causal_relay_02.png`](../assets/causal_relay_02.png). Negative transfer: H1–H3 **not** supported; H4 disclosed as baseline-prior artifact.
  - **C26** `CAUSAL-RELAY-03` (answer-cue `oracle_text`, train-only centering, leak-free `W_lex`): [`run_causal_relay03.py`](run_causal_relay03.py) → [`causal_relay_03_report.json`](causal_relay_03_report.json) · chart [`assets/causal_relay_03.png`](../assets/causal_relay_03.png). H1 supported; H2–H4 not supported.
  - **C27** `CAUSAL-RELAY-04` (`3×11` cross-family stitching phase diagram + stitcher + OOT passive-voice probe): [`run_causal_relay04_stitching.py`](run_causal_relay04_stitching.py) + [`build_causal_relay04_oot_split.py`](build_causal_relay04_oot_split.py) → [`causal_relay_04_report.json`](causal_relay_04_report.json) · chart [`assets/causal_relay_04_stitching.png`](../assets/causal_relay_04_stitching.png). H1–H4 all fail on pre-registered `S_L28`; `d_k_rep` gradient erratum disclosed and fixed in C28.
  - **C28** `CAUSAL-RELAY-05` (low-rank `LoRA-r8` KL-anchored stitcher at `L24`, fixed `ep=8`): [`run_causal_relay05_l24_lowrank.py`](run_causal_relay05_l24_lowrank.py) → [`causal_relay_05_report.json`](causal_relay_05_report.json) · chart [`assets/causal_relay_05_l24_lowrank.png`](../assets/causal_relay_05_l24_lowrank.png). 4/4 H1–H4 supported; still trails `B0`.
  - **C29** `CAUSAL-RELAY-06` (`W_ctx` residual alignment vs `W_lex_v5`): [`run_causal_relay06_residual_stitch.py`](run_causal_relay06_residual_stitch.py) + [`build_causal_relay06_neutral_corpus.py`](build_causal_relay06_neutral_corpus.py) → [`causal_relay_06_report.json`](causal_relay_06_report.json) · chart [`assets/causal_relay_06_residual_stitch.png`](../assets/causal_relay_06_residual_stitch.png). Honest `R²` proxy trap: H1/H3/H4 fail, H2 passes.
  - **C30** `CAUSAL-RELAY-07` (Qwen sender ceiling, `SparseProb_K` Pareto, dual-basis hybrid): [`run_causal_relay07_dualbasis_and_ceiling.py`](run_causal_relay07_dualbasis_and_ceiling.py) → [`causal_relay_07_report.json`](causal_relay_07_report.json) · chart [`assets/causal_relay_07_dualbasis_pareto.png`](../assets/causal_relay_07_dualbasis_pareto.png). H1/H2 pass, H3/H4 fail.
  - **C31** `CAUSAL-RELAY-08` (weak-to-strong reverse relay, 30L SmolLM2-135M → 24L Qwen2.5-0.5B): [`run_causal_relay08_reverse_w2s.py`](run_causal_relay08_reverse_w2s.py) → [`causal_relay_08_report.json`](causal_relay_08_report.json) · chart [`assets/causal_relay_08_reverse_w2s.png`](../assets/causal_relay_08_reverse_w2s.png). H1–H3 pass, H4 fails; `L20` reaches 9.7% Top-1.
  - **C32** `CAUSAL-RELAY-09` (true blind `"."` rescue test, `Q→S`): [`run_causal_relay09_blind_rescue.py`](run_causal_relay09_blind_rescue.py) → [`causal_relay_09_report.json`](causal_relay_09_report.json) · chart [`assets/causal_relay_09_blind_rescue.png`](../assets/causal_relay_09_blind_rescue.png). Topic-routing illusion: H2/H3 pass (+3.61/+1.62), H1/H4 fail (+0.005/−0.058).
  - **C33** `CAUSAL-RELAY-10` (`S→Q` blind `2×2` factorial `{L24,L30}×{last '.', mean_pool}`): [`run_causal_relay10_blind_2x2.py`](run_causal_relay10_blind_2x2.py) → [`causal_relay_10_report.json`](causal_relay_10_report.json) · chart [`assets/causal_relay_10_blind_2x2.png`](../assets/causal_relay_10_blind_2x2.png). Lexical-echo inversion: H2/H4 pass (+3.26/+0.36), H1/H3 fail (−0.36/−0.29).
  - **C34** `CAUSAL-RELAY-11` (`Q→S L24` multi-slot blind prefix stitching, `19,422`-norm `h_rx[0]` sink pinned): [`extract_causal_relay11_prefix.py`](extract_causal_relay11_prefix.py) + [`run_causal_relay11_blind_prefix.py`](run_causal_relay11_blind_prefix.py) → [`causal_relay_11_report.json`](causal_relay_11_report.json) · chart [`assets/causal_relay_11_blind_prefix.png`](../assets/causal_relay_11_blind_prefix.png). H2 passes (+1.82); H1/H3/H4 fail (H3 `+0.141`, H4 `+0.129` both 5/5 & Holm `p<0.05` but below `0.15` thr); `K=4` hits 54.7% bin vs SmolLM2 blind text ceiling 51.6% (`ctx_anc −2.29`).
  - **C35** `CAUSAL-RELAY-12` (`Q→S` `K=4` `tail4=[-5:-1]` vs `even4`, dual-basis `11,779`p, `D18` depth): [`run_causal_relay12_k4_dualbasis.py`](run_causal_relay12_k4_dualbasis.py) → [`causal_relay_12_report.json`](causal_relay_12_report.json) · chart [`assets/causal_relay_12_k4_dualbasis.png`](../assets/causal_relay_12_k4_dualbasis.png). H2 passes (+3.02); H1/H3/H4 fail (`tail_dual` +0.166, `wlex−L0` −0.291, `tail−even` −0.061); exploratory matched-space double dissociation: `tail4 orth` `+0.357` (zero dict) & `tail4 L0+W_lex` `+0.344` (`shuf` −0.247) vs mismatched `L24+W_lex` `+0.053`.
  - **C36** `CAUSAL-RELAY-13` (confirmatory `2×2` `{L0,L24}×{W_lex,W_ctx_orth}` + `W_ctx_ridge` at `K=4` `tail4`): [`run_causal_relay13_double_dissociation.py`](run_causal_relay13_double_dissociation.py) → [`causal_relay_13_report.json`](causal_relay_13_report.json) · chart [`assets/causal_relay_13_double_dissociation.png`](../assets/causal_relay_13_double_dissociation.png). **3/4 pass** (`H1` `+0.334`, `H2` `+0.334` crossover, `H4` `+2.791`); `H3` `orth−ridge logP` `−0.507` reversed (`ridge` `−6.36 logP / +0.351 / role +1.250`).
  - **C37** `CAUSAL-RELAY-14` (reverse W2S `S→Q L20` `K=4` `tail4` `2×2` `{L0,L30}×{W_lex_v5_rev,W_ctx_orth_rev}` + `W_ctx_ridge_rev`, `1,738`-norm `pos 0` sink pinned): [`extract_causal_relay14_prefix.py`](extract_causal_relay14_prefix.py) + [`run_causal_relay14_sq_double_dissoc.py`](run_causal_relay14_sq_double_dissoc.py) → [`causal_relay_14_report.json`](causal_relay_14_report.json) · chart [`assets/causal_relay_14_sq_double_dissociation.png`](../assets/causal_relay_14_sq_double_dissociation.png). **2/4 pass** (`H2` `+0.155` crossover, `H4` `+3.183`); `H1` `L30_orth` `+0.061` (`L30` probe `< null95`) & `H3` `ridge−orth logP` `+0.144` (`3/5`, `p=0.041`) fail.
  - **C38** `CAUSAL-RELAY-15` (peak mid-layer W2S `SmolLM2 L18/L24 → Qwen2.5 L20`, layer-matched neutral `W_ctx`, 0 dict, `4.6 KB` FP16): [`extract_causal_relay15_neutral_maps.py`](extract_causal_relay15_neutral_maps.py) + [`run_causal_relay15_sq_midlayers.py`](run_causal_relay15_sq_midlayers.py) → [`causal_relay_15_report.json`](causal_relay_15_report.json) · chart [`assets/causal_relay_15_sq_midlayers.png`](../assets/causal_relay_15_sq_midlayers.png). **3/4 pass** (`H1` `S18_orth` `+1.042 / 15.6% T5 / −6.32`, `H2` `S24_orth` `+1.019 / 64.4% bin`, `H4` `+4.748`); `H3` `ridge−orth logP` `−0.613` (`0/5` — `R²=0.014` crushes `R²=0.419`!).
  - **C39** `CAUSAL-RELAY-16` (symmetric `Q→S L24` mid-layer `Qwen2.5 L12/L18 → SmolLM2 L24`, `7.2 KB` FP16, 0 dict): [`extract_causal_relay16_neutral_maps.py`](extract_causal_relay16_neutral_maps.py) + [`run_causal_relay16_qs_midlayers.py`](run_causal_relay16_qs_midlayers.py) → [`causal_relay_16_report.json`](causal_relay_16_report.json) · chart [`assets/causal_relay_16_qs_midlayers.png`](../assets/causal_relay_16_qs_midlayers.png). **3/4 pass** (`Q12_ridge` **`19.1% T1 / 45.6% T5 / −4.31 logP`**; `H1` `+1.381`, `H2` `+1.383 / 65.9% bin`, `H4` `+5.036`); `H3` `orth−ridge logP` `−0.316` (`0/5` — compression `896→576` favors Ridge!).
  - **C40** `CAUSAL-RELAY-17` (blind OOT generalization on 24 passive/paraphrase items, `full`/`shuf` controls & `ctx_anc` copy-head audit, `Qwen2.5 L12/L18 → SmolLM2 L24`, `7.2 KB` FP16): [`extract_causal_relay17_oot_prefix.py`](extract_causal_relay17_oot_prefix.py) + [`run_causal_relay17_oot_and_copyhead.py`](run_causal_relay17_oot_and_copyhead.py) → [`causal_relay_17_report.json`](causal_relay_17_report.json) · chart [`assets/causal_relay_17_oot_and_copyhead.png`](../assets/causal_relay_17_oot_and_copyhead.png). **4/4 pass** (first blind `4/4` sweep: `H1` OOT `+0.859 / 70.0% bin`, `H2` `+0.601`, `H3` `v2 +0.262`, `H4` `+3.898`; `v2 Q12_ridge` **`19.7% T1 / 46.9% T5 / −4.29 logP`**; `SmolLM2` plain-text copy-head `ALT>TGT 87.5% / 62.5% T1 / 93.8% T5`; `tail4` beats `full*` `0/5`).
  - **C41** `CAUSAL-RELAY-18` (same-family `Q12→Q20` ceiling & true 2-hop zero-text `Q12→6L SmolLM2[L18..L23]→Q20` vs rank-576 linear bottleneck): [`extract_causal_relay18_maps.py`](extract_causal_relay18_maps.py) + [`run_causal_relay18_2hop_and_samefamily.py`](run_causal_relay18_2hop_and_samefamily.py) → [`causal_relay_18_report.json`](causal_relay_18_report.json) · chart [`assets/causal_relay_18_2hop_and_samefamily.png`](../assets/causal_relay_18_2hop_and_samefamily.png). **3/4 pass** (`Q12_same_Q20` **`+3.258 / 41.3% T1 / 64.4% T5 / −3.09 logP`**, `2hop_S +1.739` [`53.4%` ret.], `H4 +5.376`; `H3 −0.633` reversed). Corrects `C40`: `Qwen2.5` plain text `ALT T1 0.0%` yet `Q12_same_Q20` hits **`100.0% ALT>TGT / 50.0% T1 / +3.96`** (skip-layer `L20` recency/copy-head bias).
  - **C42** `CAUSAL-RELAY-19` (causal depth restoration `Qwen2.5 L12 K=4 tail4 (I_896) → Qwen2.5 L{12,16,20}`, `14,338`p, `ep=8`, seeds `22101..22105`): [`run_causal_relay19_depth_restoration.py`](run_causal_relay19_depth_restoration.py) → [`causal_relay_19_report.json`](causal_relay_19_report.json) · chart [`assets/causal_relay_19_depth_restoration.png`](../assets/causal_relay_19_depth_restoration.png). **3/4 pass** (`H1 ctx_anc +4.779`, `H3 v2 logP +0.810`, `H4 +8.600`; `H2 neg_pol +0.424` fails `0.50` thr). Monotonic copy-head cure (`ALT>TGT 100.0% → 66.25% → 26.25%`, `ΔlogP +3.86 → +0.90 → −0.92`, `v2 bin 62.5% → 71.3% → 82.2%`), paired with an honest `OOT` overfitting trade-off (`L12 3.3/10.8% / −5.94 logP` vs `L16 45.0/75.8% / −2.93`, `L12−L20 −0.486 Δ_sym`).
  - **C43** `CAUSAL-RELAY-20` (clean `f59c6cf` rerun, `sig=2dc69e0a` — regularized `Q12→Q12`): [`run_causal_relay20_reg_l12.py`](run_causal_relay20_reg_l12.py) → [`causal_relay_20_report.json`](causal_relay_20_report.json) · chart [`assets/causal_relay_20_reg_l12.png`](../assets/causal_relay_20_reg_l12.png). **`0/4` pass** (`0/5`, directional exact pair Holm `p=1.00000`: `H1 −2.112`, `H2 −0.593`, `H3 −0.785`, `H4 −3.530`). Clean 1-D `||ΔW||_F` curve: strong KL+WD (`kl_beta=0.85, wd=0.20, 1.12`) matches `ep2` (`1.01`, `OOT 0.0/0.0%, −8.16/−8.03 logP, ALT>T 61%/71%`); `L12_base` (`1.91`) replicates `C42` (`63.4/85.9%, ALT>T 27.5%, OOT 0.0/6.7%`); `cal2` (`0.00`) collapses (`−10.11/−9.57`). Superseded `540d07a` `kl_beta=2.0` CE bug preserved in `66344f3`.
  - **C44** `CAUSAL-RELAY-21` (cross-family depth restoration `SmolLM2-135M L{12,18} → Qwen2.5-0.5B L{12,20}`, zero-dict `W_orth`, `4.6 KB` FP16): [`extract_causal_relay21_sq_l12_maps.py`](extract_causal_relay21_sq_l12_maps.py) + [`run_causal_relay21_sq_depth_restoration.py`](run_causal_relay21_sq_depth_restoration.py) → [`causal_relay_21_report.json`](causal_relay_21_report.json) · chart [`assets/causal_relay_21_sq_depth_restoration.png`](../assets/causal_relay_21_sq_depth_restoration.png). **`4/4` pass** (`H1 +2.684`, `H2 +0.345`, `H3 +1.465`, `H4 +6.869`; **`S18_orth_Q12` `26.6% T1 / 46.3% T5 / 80.0% bin / −4.01 logP / +2.32 Δ_sym / ALT>T 31.3%`**; honest `OOT upd` trade-off `−0.264 Δ_sym`).
  - **C45** `CAUSAL-RELAY-22` (cross-family sweet-spot ladder `SmolLM2-135M L18 → Qwen2.5-0.5B L{12,16,20}`, zero-dict `W_orth`, `4.6 KB` FP16): [`extract_causal_relay22_sq_l16_map.py`](extract_causal_relay22_sq_l16_map.py) + [`run_causal_relay22_sq_sweetspot.py`](run_causal_relay22_sq_sweetspot.py) → [`causal_relay_22_report.json`](causal_relay_22_report.json) · chart [`assets/causal_relay_22_sq_sweetspot.png`](../assets/causal_relay_22_sq_sweetspot.png). **`3/4` pass** (`H1 +3.241`, `H2 +2.235`, `H4 +7.976`, pair Holm `p≤0.00146`; `H3 +0.776` FAIL exact `2^8 p=0.06641`; **`S18_orth_Q16` `33.8% T1 / 73.8% T5 v2 / −2.99 logP / OOT 14.2/33.3% / −4.57 logP`**, `ALT>T 86%→69%→35%`, `OOT:pas −1.40`).
  - **C46** `CAUSAL-RELAY-23` (symmetric `Q→S` depth ladder `Qwen2.5-0.5B L12 → SmolLM2-135M L{12,18,24}`, train-scaled `W_ridge`, `7.2 KB` FP16): [`extract_causal_relay23_qs_depths.py`](extract_causal_relay23_qs_depths.py) + [`run_causal_relay23_qs_depth_ladder.py`](run_causal_relay23_qs_depth_ladder.py) → [`causal_relay_23_report.json`](causal_relay_23_report.json) · chart [`assets/causal_relay_23_qs_depth_ladder.png`](../assets/causal_relay_23_qs_depth_ladder.png). **`2/4` pass** (`H1 −0.588`, `H3 −2.198` FAIL despite `R² 0.623/0.606 > 0.546`; `H2 +1.061` qualified `18L` attenuation; `H4 +4.655`). Exact `C40` replication (`S24 17.5/43.8%, OOT 70.0% bin`) establishes unified **`6–8` remaining-layer optimum**; raw-scale `afd1fbc` caught & archived.
  - **C47** `CAUSAL-RELAY-24` (fine-grid `SmolLM2-135M L18 → Qwen2.5-0.5B L{14,16,18}` + scale-matched `W_ridge` vs `W_orth` at `Q16`, `med‖XW‖=1.0`, `4.6 KB` FP16, 0 dict): [`extract_causal_relay24_sq_fine_grid.py`](extract_causal_relay24_sq_fine_grid.py) + [`run_causal_relay24_sq_fine_and_ridge.py`](run_causal_relay24_sq_fine_and_ridge.py) → [`causal_relay_24_report.json`](causal_relay_24_report.json) · chart [`assets/causal_relay_24_sq_fine_and_ridge.png`](../assets/causal_relay_24_sq_fine_and_ridge.png). **`2/4` pass** (`H2 Q14−Q16 OOT Δ_sym +0.799`, `exact 2^12 0.04590`; `H4 +8.053`; `H1 +0.181` FAIL `thr 0.25`; `H3 +0.685` FAIL `exact 2^12 0.05957`). **`Q14` (`10L`, `R² 0.390`)** puts 7/7 families positive (`37.8% T1 / 76.3% bin / OOT 68.3% bin / +0.833 Δ_sym / ALT>T 41.3%`); `Q16_ridge` trades `T5/logP` for higher `Δ_sym/bin`.
- External submissions: **0** (all rows in `results/` are marked `self_reported: true`).
