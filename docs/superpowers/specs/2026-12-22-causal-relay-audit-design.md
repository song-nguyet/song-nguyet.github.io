# CAUSAL-RELAY-01 — Causal audit and circuit map of the cross-family continuous relay

- **Design date:** 2026-12-22
- **Status:** Draft for user approval. Builder check completed 2026-12-22 via self-review (subagent unavailable due provider usage limit). No implementation, training or evaluation before approval.
- **Repository:** `song-nguyet.github.io` (`bench/`, docs, report, chart), reusing the pinned engine and relay code from `jko-neuralese` without modifying the frozen Baseline 2026 code.
- **Source pin at design time:** `jko-neuralese` commit `83b9416650e1b02816496b8c913aa9ac88a91d00`; `full_30layer_latent_cot_benchmark.py` SHA-256 `04aec3bd…4abeed`; `train_qwen_to_smollm2_30layer_relay.py` SHA-256 `d6110d15…8ff48`; `train_smollm2_30layer_latent_cot.py` SHA-256 `b8c27644…2994e5`.
- **Pinned local caches (verify at run start):** SmolLM2-135M `model.safetensors` `80521b40…55da1`; `matched3_16384.json` `824974ca…f72e15`; Qwen2.5-0.5B embedding table `c7800778…88affc`; SmolLM2 embedding table `4796f4c8…3611f`.
- **Evidence class after completion:** internal, self-reported, single-machine CPU study. External independent reproductions remain **0**.

---

## 1. Context and intent

The post-freeze Phase 2 results (C16–C23 in [`CLAIMS.md`](../../../CLAIMS.md)) added 5-seed confidence intervals, baselines and an honest T01 result: on the 12-item `relay-12-heldout-v1` split, the `Qwen2.5-0.5B → SSPJ(r=384) → SmolLM2-135M` relay reaches **33.33% Top-1 / 78.33% Top-5** over seeds `2026..2030`, while B3 text relay wins at `r=384`. That number answers *how often* the relay gets a held-out token right. It does **not** answer *why*.

Three facts motivate this study:

1. **The split is very small** (12 held-out items), so every accuracy percentage is coarse and a mechanism claim cannot be separated from prompt priors.
2. **The “Qwen sender” is not a Qwen forward pass.** In the existing code the sender is only the shared-vocabulary row of the Qwen2.5-0.5B token-embedding table (`qwen_all[q_id]`), projected by SSPJ; no Qwen transformer layer or context is run. Any mechanism result is therefore about an **embedding-slot relay**, not about Qwen’s contextual reasoning.
3. **Accuracy alone cannot separate content-specific transfer from perturbation.** A learned slot could shift next-token probabilities by interacting with prompt/answer priors without carrying the subject-specific answer.

**Question.** Does the trained Layer-0 continuous slot causally carry subject-specific answer information that the SmolLM2-135M receiver reads, and where in the receiver (residual stream / attention paths) is that information used?

We answer this with a fresh pre-registered split, five training seeds, null controls, symmetric slot-swap contrasts, activation patching and attention knockout on the real 30-layer receiver. A negative result — e.g. slots do not beat null controls, or the effect is not slot-specific — is a decisive and useful outcome.

---

## 2. Goals, non-goals and anti-goals

### Goals

- **G1 — New frozen evidence.** Build and freeze a larger, lexically disjoint relation split (48 held-out + 64 training items across four relation families) with a canonical SHA-256 **before** any relay is trained on it.
- **G2 — Confirmatory behavioural causation.** Test whether swapping in a donor slot shifts the receiver’s answer preference toward the donor’s answer (symmetric specificity contrast), and whether the gold slot beats zero and norm-matched Gaussian slots.
- **G3 — Causal path localisation.** Test whether the final-query attention edge to the slot is causally necessary and slot-specific, and whether the final transformer layer still causally reads the slot residual.
- **G4 — Circuit map.** Estimate layerwise recovery profiles for slot-residual and final-position-residual patching and a layerwise direct-attention-knockout profile on a pre-registered 16-item stratified subset.
- **G5 — Reproducible artifact.** One deterministic command, strict JSON report, pure-NumPy offline tests, strict JSON (`allow_nan=False`), fixed seeds, 95% CIs, and a claims-ledger entry only after verification.

### Non-goals

- Not a claim that Qwen2.5-0.5B performed contextual reasoning. The sender has no transformer forward pass.
- Not a general reasoning, chain-of-thought or frontier-model claim; four synthetic relation families, one-token answers, one model pair.
- Not a new leaderboard category or a “#1” result.
- Not a security, privacy, stego or protocol claim; no covert payloads in this study.
- Not a modification of the frozen Baseline 2026 claims C01–C23, NTP specs, SDK, Pocket Lab or any other repo.
- Not an attempt to make the relay beat B3 text; baselines are reported as reference, not tuned.

### Anti-goals (failure even if code runs)

- Reporting held-out numbers without a committed split hash, seeds, script and artifact.
- Changing items, thresholds, seeds or intervention definitions after seeing held-out outcomes.
- Calling an exploratory layer profile confirmatory, or cherry-picking the best layer without multiplicity handling.
- Treating an embedding lookup as a contextual sender, or a synthetic split as general reasoning.
- Labelling internal runs as external.
- Hiding a null/negative result behind accuracy or a hand-drawn figure.

---

## 3. Constraints

- **Hardware:** Android aarch64 CPU only, 8 cores, ~7 GiB RAM (~2 GiB available), no GPU; one process at a time. Measured current engine cost on a 15-token prompt: ~0.36 s per forward, ~0.73 s per forward+backward; full SmolLM2 load ~1.5 s. Budget: **60–120 min** for the complete 5-seed study; report actual runtime.
- **Dependencies:** Python 3.14.10 stdlib + NumPy + Pillow only. No PyTorch, scipy, scikit-learn, network downloads or new packages.
- **Assets:** cached SmolLM2-135M BF16 safetensors + tokenizer, shared matched 3-way bank and Qwen/SmolLM2 embedding tables (hashes above). Pin and verify at run start; fail clearly if missing or changed.
- **Frozen baseline:** do not edit existing splits or Baseline 2026 code/claims. New files only; ledger additions after verification go in the post-freeze section.
- **Claims discipline:** no headline number without script, seed, split/artifact SHA-256, CI and explicit limits; external reproductions stay 0.

---

## 4. Approaches considered

| Approach | What it tests | Trade-off | Decision |
| :--- | :--- | :--- | :--- |
| **A. Causal audit + circuit map (selected)** | Whether the continuous slot is causally used for subject-specific content, over a fresh larger split, and where in the receiver | Reuses cached engine and weights; ~1–2 h CPU; strong falsifiability; does not fix the static-sender validity gap | **Selected** |
| **B. Contextual Qwen sender** | Compare real 24-layer Qwen contextual hidden states against static embedding rows | Directly repairs sender validity, but full Qwen weights are not cached, download/storage and CPU-RAM headroom are tight, and it would still need a behavioural/causal protocol | Deferred; separate follow-up |
| **C. Superposition capacity scaling** | K = 1…6 competing concepts in one slot, KL/top-k vs explicit text | Clean scaling story but incremental, more training-heavy and farther from the load-bearing one-token relay claim | Deferred |

The user selected the causal-audit direction. This document fixes the protocol; the builder check was completed by self-review on 2026-12-22 after the reviewer subagent hit a provider usage limit.

---

## 5. Study design

### 5.1 Frozen relation split (`relay-causal-audit-v1`)

A new split file `bench/splits/relay_causal_audit_v1.json` is created and committed **before** any relay training or held-out evaluation. Its canonical SHA-256 is computed exactly as in the existing harness (`json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")`) and recorded in `bench/splits/SHA256SUMS` (append; existing entries untouched). Selection uses only curated relation lists and lexical constraints — **no model calls, embeddings or accuracy feedback**.

**Four relation families** (fixed prefix; common suffix `" is to"`):

| Family ID | Prefix (in-context examples) | Relation |
| :--- | :--- | :--- |
| `opposite` | `Hot is to cold, and day is to night, so` | opposite / antonym |
| `past` | `Go is to went, and see is to saw, so` | present → simple past |
| `capital` | `Spain is to Madrid, and Italy is to Rome, so` | country → capital |
| `category` | `Apple is to fruit, and carrot is to vegetable, so` | item → category |

**Required composition (exact; if impossible under the lexical constraints, stop before training and report — do not relax the constraints):**

| Family | Training items | Held-out items | Held-out circuit subset |
| :--- | ---: | ---: | ---: |
| `opposite` | 24 | 24 | 8 |
| `past` | 24 | 12 | 4 |
| `capital` | 10 | 6 | 2 |
| `category` | 6 | 6 | 2 |
| **Total** | **64** | **48** | **16** |

- **Opposite structure (exact):** both train and held-out use **12 undirected antonym pairs in both directions** (24 directed items each; held-out has exactly 12 undirected pairs, satisfying the ≥12 requirement). All 24 undirected pairs are distinct. This is fixed so the required counts are feasible with the curated pool (32 valid both-direction pairs before quarantine/cross-family removals).
- **Token/bank constraints:** every queried subject must appear as an **exact key** in the shared matched bank (case-sensitive lookup, matching the pinned harness); both `" " + subject` and `" " + target` must encode to exactly **one** SmolLM2 token. For every item the full text prompt must tokenize exactly as `encode(premise) + encode(" " + subject) + encode(suffix)`, so the text and slot prompts have the same length and slot position `s = len(encode(premise))`. A split record stores the leading-space target, e.g. `{ "id": "H01", "family": "opposite", "premise": "Hot is to cold, and day is to night, so", "subject": "north", "bridge": " is to", "target": " south" }`. Subject and target must differ (case-folded, ignoring the leading space); no identity items.
- **Lexical quarantine:** define a queried word as a subject or target string, case-folded and stripped of the leading space. Every queried word may appear in **at most one split** (train xor held-out) and **at most one relation family**. Words may recur within a family/split (e.g., reverse opposite items, a shared category target), but no duplicate `(family, subject, target)` item is allowed, and the pairing rule below prevents pairmate word reuse. The quarantine set is **exactly** `{hot, cold, day, night, go, went, see, saw, spain, madrid, italy, rome, apple, fruit, carrot, vegetable}`; no queried word may equal a quarantine word.
- **Pairing (deterministic):** within each family, sort the selected held-out items by `(subject.casefold(), target.casefold())` (queries without the leading space) and build pairs greedily: take the first unpaired item and pair it with the earliest later unpaired item whose queried-word set is disjoint from it (case-folded; in particular a reverse opposite pair cannot pair with itself). Then assign frozen held-out IDs `H01…H48` in pair order (family blocks in order `opposite, past, capital, category`: each pair gets consecutive IDs, pair 1 → H01/H02, etc.; train IDs `T01…T64` assigned analogously in documented order). This makes the adjacent-ID pairing rule equivalent to the greedy disjoint pairing and removes pairing freedom. Pairs never cross families; both items share the same prefix and suffix.
- **Circuit subset:** exactly 16 items (8/4/2/2 per family as above) selected from the frozen held-out list **before any training** with `rng = np.random.default_rng(20261222)`: iterate families in the order `opposite, past, capital, category`, and for each family draw `selected = rng.permutation(family_ids)[:required_count]` from its ID-sorted held-out items. Sort each selected group by ID and store `heldout_pairs` (item ID pairs), `heldout_circuit_subset_ids` (16 IDs, family-grouped) and family assignment in the split JSON.
- **Metadata:** schema, `split_id: "relay-causal-audit-v1"`, `study_id: "CAUSAL-RELAY-01"`, frozen date, relation family descriptors, task records (`id,family,premise,subject,bridge,target`), pairing, circuit subset, seeds and thresholds.
- Family examples (not the complete list): opposite `north→south`, `summer→winter`; past `make→made`, `write→wrote`; capital `France→Paris`, `Japan→Tokyo`; category `rose→flower`, `chair→furniture`. Caps should be kept as curated; targets are single tokens.

### 5.2 Sender, receiver and training protocol

**Sender (static embedding only).** For subject `x`, take the Qwen2.5-0.5B embedding row, L2-normalize it to `q_unit`, project it onto the top-384 principal subspace of centered normalized Qwen background embeddings (`V_384` from SVD of `Q_bg_unit − mean`, `p = V_384 @ (V_384.T @ q_unit)`), then L2-renormalize `p`. This is the pinned `sspj_proj(·, V_384)` SSPJ rank-384 firewall (no stego perturbation). The resulting 896-D vector is `q_sspj384`. **No Qwen transformer layer, context or hidden state is computed.** This is stated in the report and every claim.

**Leak-free background.** Build the background rows from `matched3_16384` excluding every word whose case-folded form is in the split's queried vocabulary (all 112 items, train and held-out) or the quarantine set. Compute `Q_bg_unit = l2_norm(Q_bg_raw)`, `S_bg_raw` = raw SmolLM2 rows, `S_bg_unit = l2_norm(S_bg_raw)`, and `Q_bg_san = l2_norm((Q_bg_unit @ V_384) @ V_384.T)` (matching the pinned harness). Estimate `V_384`, `W_proc = ridge_warmstart(Q_bg_san, S_bg_unit, reg=12.0)`, the contrastive bridge warm-start, and `native_smol_norm = median(||S_bg_raw||_2)` only on this background (record the row count). Bootstrap/pretrain the SiLU bridge (`ResidualSiLUBridge(W_proc, hidden_dim=384, seed=derived_seed)`, InfoNCE 14 epochs, `tau=0.055`, batch 256, `lr=0.0045·0.9^epoch`, on `Q_bg_san32` → `S_bg_unit32`) per seed.

**Seeds, RNG streams and relay training.** Five seeds `[4101, 4102, 4103, 4104, 4105]`. All per-seed streams use `np.random.default_rng([seed, stream_id])` with fixed stream IDs: `101` for bridge initialisation (`ResidualSiLUBridge` seed = `int(SeedSequence([seed, 101]).generate_state(1, dtype=np.uint32)[0])`), `102` for the background pretraining epoch permutation stream, and `103` for the relay-training epoch permutation stream. Bridge init, background order and training order are therefore independent. Train `CrossFamily30LayerRelay(bridge, base_norm=native_smol_norm)` on the 64 training items for **8 epochs**, batch size 6, AdamW `lr=0.025·0.86^epoch`, exact 30-layer analytical gradient as in the pinned code. Fixed epochs; **no early stopping or model selection on held-out**. Record per-epoch training NLL. The existing finite-difference gradient diagnostic may be recorded on one training item but is informational, not a gate (CPU/BLAS sensitive).

**Baselines (seed-independent, evaluated once on the 48 held-out items; reference only):**

- **B0** — direct full-text 0-hop SmolLM2 readout (`prefix + " " + subject + suffix` tokenized).
- **B1** — raw unaligned transfer: `q_sspj384[:576]`, L2-renormalized to native SmolLM2 norm, injected at Layer 0.
- **B2** — closed-form SVD Orthogonal Procrustes mapping the SSPJ-sanitized Qwen **subject** vector to the SmolLM2 embedding of the same **subject word** (never the answer; no label leakage): `u,_,vt = svd(X.T @ Y)`, `W = u @ vt`, `pvec = q_sspj384 @ W`, renormalized to native norm. Report both fit on the 64 training subjects (`X,Y` from train subjects only) and fit on the leak-free background anchors (`X=Q_bg_san`, `Y=S_bg_unit`). Apply to each held-out subject, renormalize to native norm, insert as the Layer-0 slot.
- **B3** — real text relay at `r=384`: decode `q_sspj384` in the sender (Qwen) space to its nearest word in the full 4,015-word shared bank (`argmax_w cos(q_sspj384, Q_w_unit)`; includes the queried vocabulary, as in the existing B3, and is not an oracle because only the decoded word is sent), send compact UTF-8 JSON `{"premise": premise, "subject": decoded_word, "bridge": " is to"}` (`json.dumps` default separators, same wire format as the pinned harness), re-tokenize `premise + " " + decoded_word + " is to"` and run the 30-layer receiver; report exact decode rate, mean wire bytes, top-1/top-5/target-prob and latency. No held-out labels are used by the decoder.

### 5.3 Measurements and notation

Let `s = len(prefix token ids)` be the slot position, `T-1` the last position (predicts next token), `y_i` the gold target token id, `c_i` the 576-D relay slot for item `i` in a given seed, and `L_i(y; c)` the natural-log softmax probability of token `y` under item `i`’s prompt with slot vector `c`. Accuracies use greedy top-1 / top-5. Effects are reported in **nats** (log-prob), percentage points (accuracy) and, for target probability, percent.

For item `i` with fixed within-family partner `p(i)`, define the **paired swap effects**:

- `Δ_i = ½ [ (L_i(y_i; c_i) − L_i(y_i; c_p)) + (L_i(y_p; c_p) − L_i(y_p; c_i)) ]`
- `Δ_sym = mean_i Δ_i` (48 items)

This compares the same prompt under two slots and averages both the gold-answer gain and the donor-answer loss, cancelling answer priors shared by the two slots.

**Null-slot contrast:** enumerate the 48 held-out items in canonical sorted ID order with zero-based index `idx = 0..47`. For each item let `g_{i,k} = ||c_i|| · z_{i,k}/||z_{i,k}||` for `k=1,2`, where `z_{i,k}` is a 576-D standard-normal vector drawn from `np.random.default_rng([20261222, idx, k])` and `c_i` is that seed's gold slot for the item (so Gaussian vectors are norm-matched per item and seed):

- `Δ_null = mean_i [ L_i(y_i; c_i) − ⅓ ( L_i(y_i; 0) + L_i(y_i; g_{i,1}) + L_i(y_i; g_{i,2}) ) ]`

Also report per-condition top-1/top-5/target-prob (gold vs within-donor, zero, Gaussian, B0–B3).

### 5.4 Confirmatory hypotheses (all four pre-registered)

**Decision rule for every H below.** H is **supported** only if all hold: (a) the pre-registered effect threshold is met; (b) two-sided 95% Student-*t* CI across the 5 seed-level means excludes 0 in the predicted direction; (c) item-level 95% stratified bootstrap CI excludes 0 in that direction; (d) ≥4 of 5 seeds have the predicted sign on the primary effect; (e) the item-level two-sided sign-flip p-value for the **primary effect**, Holm-adjusted across the four primary effects H1–H4, is `< 0.05`. Otherwise the result is **not supported**, and the report states which conditions failed. No thresholds or tests are changed after seeing data. H3's additional slot-specificity difference condition is checked with its own seed-t CI, item-bootstrap CI and ≥4/5 seed sign rule, and is required for H3 support; it is a co-primary contrast, not a fifth test in the Holm family.

| ID | Hypothesis | Primary effect | Supported if |
| :--- | :--- | :--- | :--- |
| **H1** | Slots carry subject-specific answer information | `Δ_sym` (nats) | mean ≥ **0.20 nats** + decision rule |
| **H2** | Slots beat null slots and generic noise | `Δ_null` (nats) | mean ≥ **0.25 nats** + decision rule |
| **H3** | Final-query attention to the slot is causally used and slot-specific | `drop_slot = Δ_sym − Δ_sym^{M_slot}` (nats), where `M_slot` masks key `s` for query `T-1` at all 30 layers; control mask `M_ctrl` masks prefix key `floor(P/2)` (zero-based token index within the prefix) | `drop_slot ≥ 0.10 nats` + decision rule; **and** `drop_slot − drop_ctrl > 0` with seed-t and item-bootstrap CIs lower > 0 and ≥4/5 seeds positive (both masks applied in both prompts) |
| **H4** | The final transformer layer directly reads the residual at the slot position | `R_slot(29)` (nats) | mean ≥ **0.05 nats** + decision rule |

**Definitions for H4.** Let boundary `l` be the residual stream immediately before transformer layer index `l` for `l=0..29` (so `l=0` is the input embeddings, `l=29` is the input to the final/30th layer), and let boundary `l=30` be the residual after layer 29 **before** the final RMSNorm and tied unembedding. Logits are obtained from the (possibly patched) last-position residual at the chosen boundary by running any remaining layers (`l..29`), then final RMSNorm and `embed_tokens @ h_norm`. Thus patching the slot position at `l=30` leaves logits unchanged, while patching the last position at `l=30` replaces the pre-readout residual and reproduces the gold-run logits. In the donor-slot run `B_i` (item `i` prompt, slot `c_{p(i)}`), record residual `h_l[s]` at the slot position, and from the gold-slot run `A_i` record `h_l^{A}[s]`. `M^{(l,slot)}` is `B_i` with `h_l[s]` replaced by `h_l^{A}[s]` before continuing layers `l..29` (or before readout for `l=30`). Then

`R_slot(l) = mean_i ½ [ (L_i(y_i; M^{(l,slot)}) − L_i(y_i; B_i)) + (L_i(y_p; B_i) − L_i(y_p; M^{(l,slot)})) ]`.

H4 uses `l=29` on **all 48 held-out items**. By construction `R_slot(0) = Δ_sym` and `R_slot(30) = 0` (manipulation checks, not hypotheses). For the final-position profile, `M^{(l,final)}` patches only the last-position residual of `B_i` with `h_l^{A}[T-1]`; then `R_final(0) = 0` and `R_final(30) = Δ_sym` (manipulation checks).

### 5.5 Circuit interventions and exploratory layer profiles

All hooks are implemented on the real SmolLM2-135M forward pass without training, with the same math as the pinned engine. Only tests and manipulation checks are run before the held-out evaluation.

- **Residual patching (slot and final position):** at each boundary `l=0…30` (defined as in H4), patch the slot-position residual or the last-position residual in the donor run `B_i` with the corresponding residual from the gold run `A_i`, then continue from boundary `l` to logits. Define `R_slot(l)` (above) and `R_final(l)` for the last-position residual. Manipulation checks: `R_slot(0)=Δ_sym`, `R_slot(30)=0`, `R_final(0)=0`, `R_final(30)=Δ_sym`.
- **Attention knockout:** in a layer, set the attention logits from the selected query position(s) to the selected key position to `−∞` before softmax (the row is renormalised over remaining keys; implement without producing NaNs). `M_slot` blocks query `T-1` → key `s` at all 30 layers; `M_ctrl` blocks query `T-1` → prefix key `floor(P/2)` (zero-based global key index within the prefix, where `P = s`) at all 30 layers. Per-layer exploratory KO masks key `s` from query `T-1` at a single layer `l`.
- **Manipulation check (all-layer full downstream knockout):** block key `s` from **all** queries at positions `>s` (suffix + last) in all 30 layers; key `s` remains visible to query `s` itself. Gold-slot and donor-slot runs must then produce identical logits within `1e-4` max absolute difference (contrast 0). This verifies the hook; it is not a scientific hypothesis.
- **Circuit subset profiles:** on the frozen 16-item circuit subset, define subset effects as means over the 16 subset items using each item's fixed partner `p(i)` from the full held-out pairing, and define `Δ_sym^{subset}` accordingly. Report for each seed and aggregate (95% seed-t CI + stratified item bootstrap, 8/4/2/2 resampling): `R_slot(l)`, `R_final(l)` for `l=0…30`, single-layer KO drop `Δ_sym^{subset} − Δ_sym^{subset,KO_l}` for `l=0…29`, and normalised curves (`R_slot(l)/Δ_sym^{subset}`, `R_final(l)/Δ_sym^{subset}`, KO drop/`Δ_sym^{subset}`; if `|Δ_sym^{subset}| < 1e-9`, report null/undefined rather than dividing). Layerwise pointwise p-values, if shown, must be Holm-adjusted over layers and marked **exploratory**; no layer is declared “the circuit” from these profiles alone. H4 remains the only confirmatory last-layer claim.
- **Cross-family exploratory swap (fixed, exploratory only):** included as a secondary descriptive contrast with no hypothesis. Within each family, sort held-out items by ID; map rank `r` of family `f` to rank `r mod n_next` of the next family in cyclic order `opposite → past → capital → category → opposite`, giving a donor slot `c_d` for every item. Report `Δ_sym^{cross} = mean_i ½[(L_i(y_i;c_i) − L_i(y_i;c_d)) + (L_i(y_d;c_d) − L_i(y_d;c_i))]` with the same seed-t and stratified bootstrap CIs, labelled exploratory. No additional hypotheses or thresholds.

### 5.6 Engineering verification and manipulation checks

Before scoring held-out hypotheses, run and record:

1. Split integrity tests: canonical SHA-256 matches `SHA256SUMS`; pinned source-file and cache SHA-256 values match at run start; counts 64/48 and 24/12/6/6; opposite is 12 undirected pairs × two directions in each split; held-out pairs valid, within family, and pairmates have disjoint queried-word sets; circuit subset 16 with required family counts; no train/held-out/quarantine lexical word overlap and each queried word in at most one family; no subject==target; no duplicate `(family,subject,target)`; all 112 subjects are exact bank keys; all 112 subjects and targets encode to exactly one token with leading space; full-text prompt tokenization equals prefix + subject + suffix token ids; strict JSON finite-only serialization.
2. Unit tests on pure functions (symmetric contrast, bootstrap, CI, pairing, RNG stream derivation, split validators) using synthetic log-probs — no model weights required, so offline/CI tests can run.
3. Engine/hook tests on **training-split prompts** (never held-out scoring): modified forward with no active hook matches stock `engine.forward_embeds` within `1e-4` max absolute logit difference; active mask rows remain probabilities summing to 1; patch boundaries satisfy the identity checks in §5.5 (`R_slot(0)=Δ_sym`, `R_slot(30)=0`, `R_final(0)=0`, `R_final(30)=Δ_sym`, full downstream KO contrast `0`) within `1e-4`.
4. Optional speed optimisation: if a partial-depth forward starts from a cached residual state, it must match the equivalent full hook forward within `1e-4` logits; otherwise use naive full passes.

Any check failure is fixed before held-out evaluation; if a bug is found after held-out scoring, discard and rerun all seeds/conditions, and disclose it in the report.

### 5.7 Statistical analysis

- **Unit of analysis:** item, with seed treated as a training randomisation. For every effect, compute a per-seed mean over the 48 held-out items (or 16 subset items), then the mean and Student-*t* 95% CI across the 5 seed means (`df=4`, two-sided `t=2.7764451051977987`, sample sd with `ddof=1`). Also compute item-level effect means averaged across seeds and a 10,000-resample bootstrap CI with resampling stratified by relation family.
- **Bootstrap details:** use `np.random.default_rng([20261224, effect_index])` where `effect_index` is a fixed index in the documented effect list (report records the mapping), resample the fixed family counts with replacement within each family (48-item analyses: 24/12/6/6; circuit subset: 8/4/2/2), average all resampled item effects with equal weight, and take the 2.5th/97.5th percentiles over 10,000 resamples.
- **Sign-flip test:** two-sided randomization test on the 48 per-item primary effects (averaged across seeds), using `np.random.default_rng([20261225, hypothesis_index])` with fixed indices H1→0, H2→1, H3→2, H4→3: draw 20,000 independent sign vectors `s_b ∈ {−1,+1}^{48}`, compute `S_b = Σ_i s_{b,i} d_i` and `S_obs = Σ_i d_i`, and use `p = (1 + #{|S_b| ≥ |S_obs|}) / 20001`. Holm-adjust the four primary p-values for H1–H4 with the standard step-down procedure. H3's specificity difference gets the same sign-t/bootstrap/sign-flip description but is a co-primary condition, not in the Holm family and not a threshold for its own p-value (its required evidence is CIs lower > 0 and ≥4/5 positive seeds).
- **Descriptives:** per-family effects, per-condition probabilities/accuracies, answer-switch rate (fraction of items whose top-1 changes under donor slot), gold-vs-donor rank, training NLL curves, runtime and latency (`ms/thought`), wire bytes for B3.
- **Strictness:** no seed/item exclusions; no early stopping; no post-hoc thresholds; NaN/Inf forbidden; JSON written with `allow_nan=False`. If any run fails, rerun the full deterministic stage rather than dropping items.
- **Power note:** with 5 seeds and 48 items the seed-t CI is intentionally wide; item bootstrap adds item-level precision but does not replace seed variation. Both are reported regardless of outcome.

### 5.8 Runtime, staging and stop rules

- Target wall-clock: **60–120 min** on CPU. Stage order: (1) split build + freeze + tests; (2) baselines B0–B3 once; (3) 5 seeds warm-start + relay training; (4) behavioural conditions on 48 held-out items per seed (gold swap, null slots, `M_slot`, `M_ctrl`, H4 `l=29` patch); (5) circuit subset profiles (`R_slot`, `R_final`, per-layer KO on 16 items); (6) aggregate, write report + chart, run verification.
- If construction cannot satisfy the split constraints, stop before any model run and report — do not silently reduce N or reuse leaked words.
- If runtime exceeds **4 h** or memory fails, stop and record; do not drop seeds/items or substitute a smaller split. Resume from deterministic stages only if state is saved without inspecting held-out outcomes.
- Frozen items/seeds/hypotheses/thresholds are immutable after held-out evaluation begins. Any infrastructure fix affecting held-out outputs restarts all seeds and conditions.

---

## 6. Outputs and ledger discipline

**Planned files (new only; frozen files untouched until verified):**

- `bench/splits/relay_causal_audit_v1.json` — frozen split, pairing, circuit subset, protocol metadata.
- `bench/splits/SHA256SUMS` — add split hash (append; do not alter existing entries).
- `bench/run_causal_relay_audit.py` — deterministic runner (imports pinned engine from `jko-neuralese`; no edits there).
- `bench/test_causal_relay_audit.py` — offline pure-function/split tests plus optional engine-hook checks when caches exist.
- `bench/causal_relay_audit_report.json` — strict JSON: protocol/pins, environment, split hash, per-seed results, aggregates/CIs, hypothesis decisions + failed criteria, manipulation checks, exploratory profiles, runtime, limitations.
- `bench/causal_relay_audit_per_item.json` — per-item log-probs/ranks/conditions for auditability (strict JSON).
- `assets/causal_relay_audit.png` — one honest figure: effect summary with CIs + layerwise exploratory profiles.
- After **verification only**: add a post-freeze claims-ledger row (**C24**) with numeric results, seeds, artifact SHAs, exact command and limits; update `REPRO.md` with the manual rerun command. Do not change Baseline 2026 rows C01–C23 or `MEASURED.md` frozen snapshot unless separately approved.

**Repro command:** `python3 bench/run_causal_relay_audit.py` (manual; heavy ~1–2 h, needs pinned caches, not part of `make repro`).

**Report schema (required top-level keys):** `schema`, `study_id` (`CAUSAL-RELAY-01`), `generated_at`, `runtime_seconds`, `evidence_class` (`internal_self_reported`), `protocol` (frozen thresholds, seeds, decision rules), `source_pins` (paths/SHA-256/commit), `environment` (python/numpy/platform/cpu/memory), `split` (`split_id`, canonical SHA-256, counts, family counts, background row count, leak checks), `baselines` (B0–B3, including B2 train-fit and background-fit), `per_seed` (seed, training NLL curve, condition metrics, per-item effects, intervention metrics, circuit-subset profile, cross-family exploratory), `aggregates` (for each effect: seed means, seed-t CI, item mean, item bootstrap CI, per-family means, seeds-with-predicted-sign, sign-flip p, Holm p where applicable, threshold, criteria booleans), `hypotheses` (H1–H4 `supported` + failed criteria), `manipulation_checks`, `exploratory_profiles`, `limitations`, `artifacts` (per-item SHA-256, figure SHA-256, command). All floats finite, strict JSON (`allow_nan=False`); no NaN/Inf.

---

## 7. Interpretation table, failure modes and limits

| Outcome | Pre-registered interpretation |
| :--- | :--- |
| H1 supported | The relayed slot is causally content-specific, not merely a generic perturbation; mechanism claim gains support on this split. |
| H1 not supported | Existing T01 accuracy cannot be attributed to subject-specific slot content on this protocol; report as a negative result and do not call it a concept relay without qualification. |
| H2 supported | Gold slots beat zero and norm-matched Gaussian noise, supporting genuine information over null insertion effects. |
| H2 not supported | Gold-slot effects are not separable from generic slot/norm perturbations. |
| H3 supported | Direct attention from the answer position to the slot key at some layer is causally necessary and (under the control contrast) slot-specific. |
| H3 not supported | Content may travel indirectly (e.g. via suffix tokens) or effects are non-specific; profile is exploratory. |
| H4 supported | The final transformer layer still causally reads slot-position residual. |
| H4 not supported | Slot content is transformed/stored before the final layer; this does not negate H1 if H1 holds. |
| Relay accuracy low / near B1 | Report honestly alongside causal effects: sensitivity to slot content is not the same as good task accuracy. |

**Limits (must appear in the report/caveats):**

- Static embedding sender only; **no Qwen contextual computation**; results do not generalise to contextual sender or free-form reasoning.
- 48 one-token held-out items across four hand-curated relation families; same relation templates appear in train and held-out, only lexical items are disjoint (held-out relation types are not tested). Family identity is confounded with the fixed prompt prefix; per-family effects are reported and within-family pairing cancels prefix/answer priors only partially.
- One model pair (Qwen2.5-0.5B embeddings → SmolLM2-135M), one CPU machine, 5 seeds; wide seed CIs; synthetic tasks.
- Hook interventions are causal only under the intervention definition; attention knockout can be off-distribution, and patching shows sufficiency/necessity for the tested path, not a complete circuit or exclusivity.
- Pair matching is one fixed within-family matching; pair sensitivity is exploratory; item bootstrap conditional on the frozen sample.
- Internal self-reported evidence; external independent reproductions, expert review and security audit remain **0**. No new PDA/DOI/version claim in this study.
- Platform-dependent numerics: logit/numerical tolerances are explicit; metric comparisons are primary, not checkpoint byte identity.

---

## 8. What is left to the builder

- Fix the exact curated pair lists and deterministic selection order for the four families inside the split-builder (semantic curation only; no model/embedding calls), verify required counts and quarantine/disjointness, commit and hash the split **before** writing/running model training.
- Choose clean code organisation for pure metric/statistics helpers, engine hooks and the runner; keep tests offline where possible and optional heavy checks gated on cache presence.
- Implement exact RNG streams, strict JSON serialisation, staged progress logging and runtime guard; document the exact command/environment.
- Produce the figure after results; do not pre-draw a positive story. Add the C24 ledger row and REPRO entry only after verification passes.

All scientific choices that affect interpretation — split counts, seeds, sender definition, hypotheses, thresholds, intervention definitions, statistics, stop rules and limits — are fixed above. Thresholds and seeds may not be changed after held-out evaluation begins.

---

## 9. Decision record

- **User decision:** proceed with the causal audit / circuit map direction (recommended option #1).
- **Design calls (vetoable while approving this doc):** stay in `song-nguyet.github.io` without modifying frozen `jko-neuralese`; new frozen split 64/48 across four families (opposite as 12 undirected pairs × both directions per split, pairmates word-disjoint, exact single-token subject/target validation); five seeds `4101..4105` with RNG stream IDs 101/102/103; embedding-only sender explicitly labelled; symmetric paired swap as H1; null-slot contrast as H2; slot-specific direct attention edge as H3; final-layer slot residual patch as H4; confirmatory thresholds 0.20 / 0.25 / 0.10 / 0.05 nats; 16-item circuit subset; fixed cross-family exploratory swap; 60–120 min target with 4 h stop; no new external/DOI claim; C24 only after verified artifacts.
