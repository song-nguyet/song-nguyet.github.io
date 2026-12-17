# NeuraleseBench v2 — design draft

> **Status:** design draft `v0.1`, 2026-12-17. **Not a live leaderboard.** No external submissions yet.
> **Replaces:** the single opaque composite score in Bench v1. The headline is a set of separate, checkable metrics.
> **Related:** [CLAIMS.md](../CLAIMS.md) · [REPRO.md](../REPRO.md) · [MEASURED.md](../MEASURED.md) · [ROADMAP.md](../ROADMAP.md)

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

## Current status (2026-12-17)

- Task cards: 6 (`T01`–`T06`). T04b and T05b are variant rows of T04/T05 and carry their exact protocol in the result `submission.notes`.
- Result schema: `neuralese-bench-result/2.0` (`validate_result.py` passes on all **8** internal JSON rows).
- Frozen splits: **6 of 6** (`relay-12-heldout-v1`, `adapter-12-heldout-v1`, `ucb-16-heldout-v1`, `multihop-400-heldout-v1`, `superposition-16-heldout-v1`, `bridge-8model-v1`).
- Multi-seed + 95% CI harness & baselines (`B0`, `B1`, `B2`, `B3` real Text-CoT + adaptive white-box red-team): [`run_phase2_scaling_and_redteam.py`](run_phase2_scaling_and_redteam.py) → [`phase2_scaling_and_redteam_report.json`](phase2_scaling_and_redteam_report.json) (claims **C16–C18**).
- Superposition relay + 30-layer Logit Lens: [`run_t05_superposition_and_lens.py`](run_t05_superposition_and_lens.py) → [`t05_superposition_report.json`](t05_superposition_report.json) (claim **C19**).
- K=2 multi-slot relay + least-squares Tuned Lens: [`run_t05b_multislot_and_tuned_lens.py`](run_t05b_multislot_and_tuned_lens.py) → [`t05b_multislot_tuned_lens_report.json`](t05b_multislot_tuned_lens_report.json) · chart [`assets/t05b_multislot_and_tuned_lens.png`](../assets/t05b_multislot_and_tuned_lens.png) (claim **C20**).
- L26 causal-shadow scrubbing vs adaptive attackers: [`run_t04b_shadow_scrub.py`](run_t04b_shadow_scrub.py) → [`t04b_shadow_scrub_report.json`](t04b_shadow_scrub_report.json) · chart [`assets/t04b_shadow_scrub_pareto.png`](../assets/t04b_shadow_scrub_pareto.png) (claim **C21**).
- Cross-family bridge matrix (8 open-weight models / 5 families, 56 directed pairs × 5 seeds): [`run_t06_cross_family_matrix.py`](run_t06_cross_family_matrix.py) → [`t06_bridge_matrix_report.json`](t06_bridge_matrix_report.json) · chart [`assets/t06_cross_family_bridge_matrix.png`](../assets/t06_cross_family_bridge_matrix.png) (claim **C23**). Single-token embedding geometry only, no forward pass or sentence reasoning.
- Dual-implementation NTP conformance suite: [`test_ntp_conformance.py`](test_ntp_conformance.py) covers v0.1 (`52B`), v0.2 (`76B` HMAC-SHA-256-128) and v0.3 (`76B` ChaCha20-Poly1305 AEAD + HKDF-SHA-256); specs [`NTP.md`](../NTP.md), [`NTP-v0.2.md`](../NTP-v0.2.md), [`NTP-v0.3.md`](../NTP-v0.3.md) (claim **C22**).
- External submissions: **0** (all rows in `results/` are marked `self_reported: true`).
