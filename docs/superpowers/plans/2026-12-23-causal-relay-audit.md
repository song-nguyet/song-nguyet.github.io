# CAUSAL-RELAY-01 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement and run CAUSAL-RELAY-01: freeze a fresh 64-train/48-held-out relation split, train the five-seed cross-family relay, measure confirmatory swap/null/attention/patch effects and exploratory circuit profiles, and publish honest strict-JSON artifacts plus a post-verification claims row.

**Architecture:** A pure-Python/NumPy library (`bench/causal_relay_audit_lib.py`) holds split validation, statistics, strict JSON, and a hooked SmolLM2 forward that exactly matches the pinned engine. A one-shot builder freezes the split before any training. A deterministic runner (`bench/run_causal_relay_audit.py`) imports the pinned `jko-neuralese` engine/relay code without modifying it, runs baselines, five seeds, confirmatory interventions, exploratory circuit profiles, and writes report/per-item JSON plus one PNG figure. `bench/test_causal_relay_audit.py` holds offline unit tests plus cache-gated engine-hook tests.

**Tech Stack:** Python 3.14.10, stdlib (`json`, `hashlib`, `unittest`, `pathlib`, `argparse`, `time`, `platform`), NumPy, Pillow. No PyTorch/scipy/sklearn/network installs.

**Spec:** `docs/superpowers/specs/2026-12-22-causal-relay-audit-design.md` (committed `e0c4f37`, user-approved by "do it yourself, you free" after builder self-review).

## Global Constraints

- Python 3.14.10 + stdlib + NumPy + Pillow only; no new packages, no network downloads during the study.
- Do not modify frozen Baseline 2026 files, splits C01–C23, `NTP-v0.3.md`, SDK, Pocket Lab, or `jko-neuralese`; new files only until the post-verification claims edit.
- Split `relay-causal-audit-v1` must be committed and recorded in `bench/splits/SHA256SUMS` **before** any relay training or held-out evaluation.
- Exact split counts: train 64 (opposite 24, past 24, capital 10, category 6); held-out 48 (24/12/6/6); circuit subset 16 (8/4/2/2).
- Seeds `[4101, 4102, 4103, 4104, 4105]`; RNG conventions: per-seed streams `[seed, 101]` bridge init, `[seed, 102]` bridge pretraining order, `[seed, 103]` relay training order; circuit subset `default_rng(20261222)`; null slots `default_rng([20261222, idx, k])`; bootstrap `default_rng([20261224, effect_index])`; sign-flip `default_rng([20261225, hypothesis_index])`.
- Confirmatory thresholds (nats): H1 `Δ_sym ≥ 0.20`; H2 `Δ_null ≥ 0.25`; H3 `drop_slot ≥ 0.10` plus slot-vs-control specificity; H4 `R_slot(29) ≥ 0.05`. All require seed-t 95% CI > 0, stratified item-bootstrap 95% CI > 0, ≥4/5 positive seeds, Holm-adjusted sign-flip p < 0.05 (four primary tests H1–H4).
- Strict JSON: finite floats only, `allow_nan=False`; all report metrics in nats / percent as spec'd.
- Sender is Qwen2.5-0.5B **static embedding row only**; no Qwen transformer/context. Evidence class is `internal_self_reported`; external independent reproductions remain **0**.
- Target wall-clock 60–120 min on CPU, stop at 4 h; never drop seeds/items or relax constraints. If split constraints are infeasible, stop before training and report.
- Claims edits only after verified artifacts: add C24 post-freeze row + changelog line; do not alter C01–C23. Never claim external reproduction or declare a new `#1`.

## Review Focus

- **Lexical/split leakage:** a queried word crossing train/held-out/families, a quarantine word entering an item, reverse pairmates in a held-out pair, or a subject/target that is not one token at the text boundary; expected behavior is the builder refuses and the validator fails loudly.
- **Hook placement/numerics:** boundary-30 patch is before final RMSNorm/readout, not after; no-hook forward must equal stock logits within `1e-4`; cached-state continuations and KO rows must remain finite/probability-normalized; a wrong boundary or post-softmax mask fails the identity tests.
- **Statistical integrity:** wrong CI multiplier/df, unstratified bootstrap, wrong sign-flip/Holm formulas, or averaging seeds before resampling; expected behavior is exact documented formulas over 48 (or 16) item effects with fixed seeds.
- **Determinism/RNG isolation:** bridge init seed colliding with pretraining permutation or training order, non-recorded random draws, or item-order-dependent RNG streams; expected behavior is identical outputs on repeated calls to pure RNG-derived helpers and documented stream IDs only.
- **Evidence discipline:** NaN/Inf/missing keys in JSON, missing pin checks, baseline decode tokenization mismatch, or turning exploratory layer profiles into confirmatory claims; expected behavior is strict write failure, pin mismatch failure, and explicit `supported`/failed-criteria plus `exploratory` labels.

---

### Task 1: Pure audit library and offline unit tests

**Files:**
- Create: `bench/causal_relay_audit_lib.py`
- Create: `bench/test_causal_relay_audit.py`

**Interfaces:**
- Produces constants: `STUDY_ID="CAUSAL-RELAY-01"`, `SPLIT_ID="relay-causal-audit-v1"`, `FAMILIES=("opposite","past","capital","category")`, `FAMILY_PREMISES`, `COUNTS` (train/held-out/circuit 24/24/8, 24/12/4, 10/6/2, 6/6/2), `QUARANTINE_WORDS`, `SEEDS=[4101,4102,4103,4104,4105]`, `THRESHOLDS={"H1":0.20,"H2":0.25,"H3":0.10,"H4":0.05}`, `T_CRIT_DF4=2.7764451051977987`, `EFFECT_INDEX` mapping, `SOURCE_PINS` (jko commit `83b9416650e1b02816496b8c913aa9ac88a91d00`; hashes `full_30layer_latent_cot_benchmark.py` `04aec3bd...4abeed`, `train_qwen_to_smollm2_30layer_relay.py` `d6110d15...8ff48`, `train_smollm2_30layer_latent_cot.py` `b8c27644...2994e5`, `train_cross_family_safetensors_bridge.py` `3c32a93b...b981`; cache hashes `model.safetensors` `80521b40...55da1`, `tokenizer.json` `9ca9acdd...8e47c`, `matched3_16384.json` `824974ca...f72e15`, `qwen25_05b_emb_16384.npy` `c7800778...88affc`, `smollm2_135m_emb_16384.npy` `4796f4c8...3611f`), `DEFAULT_SMOL_CACHE_DIR`, `DEFAULT_BRIDGE_CACHE_DIR`, `SPLIT_PATH`, `REPORT_PATH`, `PER_ITEM_PATH`, `FIGURE_PATH`.
- Produces pure helpers: `canonical_json_sha256(obj)->str`, `file_sha256(path)->str`, `derive_seed(seed,stream_id)->int`, `stream_rng(seed,stream_id)->np.random.Generator`, `symmetric_effect(l_alt_gold,l_ref_gold,l_ref_partner,l_alt_partner)->float`, `null_contrast(l_gold,l_zero,l_g1,l_g2)->float`, `mean_seed_t_ci(seed_means)->dict`, `stratified_bootstrap_ci(item_effects,families,family_counts,seed,effect_index,n_resamples=10000)->dict`, `sign_flip_pvalue(item_effects,seed,hypothesis_index,n_flips=20000)->float`, `holm_adjust(pvalues)->dict`, `aggregate_effect(per_seed_item_effects,families,family_counts,effect_index,signflip_index=None)->dict`, `evaluate_primary_criteria(agg,threshold,holm_p)->dict`, `positive_evidence(agg)->bool`, `find_sha256sum_entry(path,text)->str|None`, `assert_finite_json(obj)->None`, `write_strict_json(path,obj)->dict`, `log_softmax_f64(logits)->np.ndarray`, `topk_summary(logits,target_id)->dict`.
- Produces split helpers (used by Task 2): `normalise_word(s)->str`, `deterministic_pairs(items)->list[tuple[str,str]]`, `select_circuit_subset(heldout_items)->list[str]`, `validate_split(split_obj,matched_words,tokenize_fn=None,sha256sums_text=None)->dict`, `SplitValidationError(ValueError)`.

- [ ] **Step 1: Write failing pure-function tests in `bench/test_causal_relay_audit.py`**

Use `unittest.TestCase`; insert `bench/` into `sys.path`; test at least:
```python
self.assertEqual(symmetric_effect(0.5, 0.0, 0.4, 0.1), 0.4)
self.assertAlmostEqual(null_contrast(1.0, 0.2, 0.4, 0.6), 0.6)
self.assertAlmostEqual(mean_seed_t_ci([1, 2, 3, 4, 5])["low"], 3 - 2.7764451051977987 * math.sqrt(2.5) / math.sqrt(5))
self.assertEqual(set(holm_adjust({"H1": .01, "H2": .04, "H3": .03, "H4": .5}).keys()), {"H1","H2","H3","H4"})
# p-value sanity: all-positive effects -> small p; mixed symmetric -> not small
self.assertLess(sign_flip_pvalue({f"I{i:02d}": 1.0 for i in range(48)}, 20261225, 0), 0.001)
# bootstrap is deterministic and preserves stratified counts
b1 = stratified_bootstrap_ci(eff, fams, {"opposite":24,"past":12,"capital":6,"category":6}, 20261224, 0)
b2 = stratified_bootstrap_ci(eff, fams, {"opposite":24,"past":12,"capital":6,"category":6}, 20261224, 0)
self.assertEqual(b1, b2)
# strict JSON rejects NaN/Inf
with self.assertRaises(ValueError): write_strict_json(tmp/"bad.json", {"x": float("nan")})
# RNG streams deterministic and independent
self.assertEqual(derive_seed(4101, 101), derive_seed(4101, 101))
self.assertNotEqual(derive_seed(4101, 101), derive_seed(4101, 102))
```
- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 bench/test_causal_relay_audit.py -v`
Expected: import/attribute failure (module/functions missing).

- [ ] **Step 3: Implement `bench/causal_relay_audit_lib.py` to the exact signatures/formulas**

Key pinned formulas: Student-t 95% two-sided CI uses `T_CRIT_DF4`, `ddof=1`; stratified bootstrap resamples `family_counts[f]` items with replacement per family in `FAMILIES` order using `default_rng([seed, effect_index])`, averages all resampled item effects equally, takes 2.5/97.5 percentiles over 10,000; sign-flip uses `default_rng([seed, hypothesis_index])`, 20,000 sign vectors `s_b ∈ {-1,1}^n`, two-sided `p=(1+#(|Σ s_b d| ≥ |Σ d|))/20001`; Holm step-down adjusted p-values over provided dict; `aggregate_effect` requires identical item sets per seed, computes seed means, `mean_seed_t_ci`, averaged-item bootstrap CI, per-family means, `seeds_positive`, and optional sign-flip p; `evaluate_primary_criteria` returns boolean keys `threshold_met`, `seed_ci_positive`, `bootstrap_ci_positive`, `seeds_positive_ge4`, `holm_p_lt_005`, `supported`; `log_softmax_f64` is stable float64; `write_strict_json` recursively rejects bool-as-number? (only floats must be finite), calls `json.dumps(..., allow_nan=False, indent=2, ensure_ascii=False)`, returns `{"bytes":..., "sha256":...}`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 bench/test_causal_relay_audit.py -v`
Expected: all pure tests PASS.

- [ ] **Step 5: Commit**

```bash
git add bench/causal_relay_audit_lib.py bench/test_causal_relay_audit.py
git commit -m "feat: add causal relay audit pure library and tests"
```

---

### Task 2: Curate and freeze the split before any training

**Files:**
- Create: `bench/build_causal_relay_split.py`
- Create: `bench/splits/relay_causal_audit_v1.json`
- Modify: `bench/splits/SHA256SUMS` (append one line; existing lines untouched)
- Modify: `bench/test_causal_relay_audit.py` (split validation/mutation tests)

**Interfaces:**
- Consumes Task 1 `deterministic_pairs`, `select_circuit_subset`, `validate_split`, `canonical_json_sha256`, `SPLIT_PATH`, constants.
- Produces `bench/build_causal_relay_split.py` with `CANDIDATE_POOLS` (curated semantic pairs for four families) and `main()` writing the split and appending `sha256  relay_causal_audit_v1.json`; split JSON schema keys: `schema`, `split_id`, `study_id`, `frozen_on`, `frozen_before`, `source_commit`, `families`, `seeds`, `thresholds`, `quarantine_words`, `train_tasks`, `heldout_tasks`, `heldout_pairs`, `heldout_circuit_subset_ids`.

- [ ] **Step 1: Add split validation/mutation tests first**

Tests load `bench/splits/relay_causal_audit_v1.json`, matched bank, tokenizer when available:
```python
summary = validate_split(obj, set(matched_words), tok.encode, sums_text)
self.assertEqual((summary["n_train"], summary["n_heldout"], summary["n_circuit"]), (64, 48, 16))
self.assertEqual(summary["canonical_sha256"], find_sha256sum_entry("relay_causal_audit_v1.json", sums_text))
```
Mutation cases each `with self.assertRaises(SplitValidationError)`: swap one held-out item word into a train item, put a quarantine word as subject, duplicate `(family,subject,target)`, break reverse-doublet structure in opposite, overlap pairmates' words, alter `heldout_pairs` to pair a reverse pair, alter `heldout_circuit_subset_ids` family count, use a target that is two tokens, include `subject==target`. Token tests use the real cached tokenizer if available, otherwise a deterministic fake `tokenize_fn` over whitespace plus synthetic one-token mapping? Simpler: require real tokenizer exists in this workspace for the split tests; pure tests stay offline, split tests skip with clear message only when cache genuinely absent.

- [ ] **Step 2: Run tests to verify split tests fail**

Run: `python3 bench/test_causal_relay_audit.py -v`
Expected: split-file missing / validation tests FAIL.

- [ ] **Step 3: Implement builder and freeze split**

In builder: use cached matched bank word set + tokenizer only (`word_to_qs` keys exact, `len(tok.encode(" "+subject))==1`, `len(tok.encode(target))==1`, tokenization identity, subject!=target, single-word strings). Build curated candidate pools for all four families (reuse/superset of the recon pools; opposite pool starts from the 32 verified both-direction pairs, past from ~39 valid present→past pairs, capital from verified single-token capitals excluding Spain/Madrid/Italy/Rome, category from verified single-token item→category pairs). Filter quarantine/cross-family collisions deterministically; allocate exact counts: opposite 12 train undirected pairs + 12 held-out pairs (each both directions), past 24/12 directed, capital 10/6, category 6/6; category targets may repeat within a split/family but not cross split/family. If counts cannot be met, exit non-zero listing deficits — never relax constraints.
Assign train IDs `T01..T64` and held-out IDs `H01..H48`; held-out pairs via Task 1 greedy word-disjoint pairing after sorting by `(subject.casefold(), target.casefold())`; circuit subset via Task 1 `select_circuit_subset`. Write split JSON (sorted keys, compact canonical bytes or pretty file whose canonical hash is recorded), append to `SHA256SUMS`. Run `python3 bench/build_causal_relay_split.py`; inspect printed counts and hash.

- [ ] **Step 4: Run tests and verify freeze invariants**

Run: `python3 bench/test_causal_relay_audit.py -v`
Expected: all tests PASS. Also run:
`git diff -- bench/splits/SHA256SUMS` shows only one appended line; `git status --short` shows the new split file.

- [ ] **Step 5: Commit split before any model/training code**

```bash
git add bench/build_causal_relay_split.py bench/causal_relay_audit_lib.py bench/test_causal_relay_audit.py bench/splits/relay_causal_audit_v1.json bench/splits/SHA256SUMS
git commit -m "feat: freeze CAUSAL-RELAY-01 split and append hash"
```

No runner/training execution before this commit exists.

---

### Task 3: Hooked 30-layer forward with exact cached-state continuation

**Files:**
- Modify: `bench/causal_relay_audit_lib.py`
- Modify: `bench/test_causal_relay_audit.py`

**Interfaces:**
- Produces `forward_with_hooks(engine, embeds_or_residual, *, start_layer=0, ko_edges=(), patch_boundary=None, patch_pos=None, patch_vec=None, record_boundaries=(), return_attn=False) -> dict`.
  - `start_layer=0`: input is token embeddings `[S,576]`; `start_layer>0`: input is the residual state at boundary `start_layer` and layers `start_layer..29` run. `patch_boundary` may be `>= start_layer`; transition `l->l+1` runs layer `l`; boundary 30 is after layer 29 before final RMSNorm/tied unembedding. Recorded residuals are the post-patch state entering/read at each boundary. `ko_edges` are `(layer_idx, query_pos, key_pos)` tuples; set those attention logits to `-np.inf` before softmax, finite rows must sum to 1. Returns `{"logits": [49152], "residuals": {boundary: array}, "attn_probs": list|None}`.
- Consumes engine API from pinned `jko-neuralese/python/full_30layer_latent_cot_benchmark.py` (`_rmsnorm`, `_apply_rope`, `cos_cache`, `sin_cache`, `layers`, `final_norm`, `embed_tokens`) and `ExactBPETokenizer`.

- [ ] **Step 1: Write failing tests (cache-gated engine test class)**

Decorate engine tests with `@unittest.skipUnless(SMOL_MODEL.exists() and TOKENIZER.exists() and SPLIT_PATH.exists(), "pinned cache/split unavailable")`. Use **training-split prompts only** from `relay_causal_audit_v1.json`. Assertions:
```python
# no-hook identity
out = forward_with_hooks(eng, emb); ref, _, _ = eng.forward_embeds(emb)
self.assertLess(float(np.max(np.abs(out["logits"] - ref))), 1e-4)
# cached continuation identity for selected boundaries
full = forward_with_hooks(eng, emb, record_boundaries=tuple(range(31)))["logits"]
for l in (0, 7, 15, 29, 30):
    cont = forward_with_hooks(eng, full_rec[l].copy(), start_layer=l)["logits"]
    self.assertLess(float(np.max(np.abs(cont - full))), 1e-4)
# patch boundary 30: slot patch no-op; last-position patch reproduces gold logits
# full downstream KO (all layers, queries > s, key s): gold-slot vs donor-slot logits diff < 1e-4
# KO row sums finite and masked attention weight == 0 using return_attn=True
# partial start at l=29 with last-slot patch matches full patch_boundary=29 call within 1e-4
```
- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 bench/test_causal_relay_audit.py -v`
Expected: `AttributeError`/missing `forward_with_hooks`.

- [ ] **Step 3: Implement `forward_with_hooks`**

Copy the pinned engine forward arithmetic exactly (same RMSNorm order, GQA reshape/repeat, RoPE, scale, `-1e9` causal mask, softmax, output projection, SwiGLU with `-20..20` clamp, tied unembedding). Add boundary recording/patching, `-np.inf` KO edge override, optional attention capture, and `start_layer` handling. For `start_layer>0` with recorded state, reconstruct causal mask over full sequence length `S` and RoPE caches over full `S`; do not slice positions. Ensure patching boundary 0 applies to input before layer 0; boundary 30 applies before final norm.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 bench/test_causal_relay_audit.py -v`
Expected: all tests PASS (engine tests run when caches exist).

- [ ] **Step 5: Commit**

```bash
git add bench/causal_relay_audit_lib.py bench/test_causal_relay_audit.py
git commit -m "feat: add hooked 30-layer forward with exact continuation"
```

---

### Task 4: Deterministic study runner (baselines, five seeds, interventions, circuit profiles, reports)

**Files:**
- Create: `bench/run_causal_relay_audit.py`
- Modify: `bench/causal_relay_audit_lib.py` only if a pure helper is needed; keep helper tests in test file
- Modify: `bench/test_causal_relay_audit.py` for new pure helpers if any

**Interfaces:**
- Consumes Task 1–3 library functions; pinned modules `SmolLM2Full30LayerEngine`, `ExactBPETokenizer`, `softmax_f64`, `ResidualSiLUBridge`, `l2_norm`, `ridge_warmstart`, `CrossFamily30LayerRelay`, `forward_and_backward_30layers`, `CACHE_DIR`.
- Produces runner functions with exact names: `verify_pins()->dict`, `load_assets()->dict`, `prepare_tasks(split,tok,matched,qwen_all,smol_all)->tuple[list,list,dict]`, `build_background(train_tasks,heldout_tasks,matched,qwen_all,smol_all)->dict`, `evaluate_baselines(ctx)->dict`, `train_one_seed(ctx,seed)->dict`, `build_slot_embeds(item,slot_vec)->np.ndarray`, `run_seed_behaviour(ctx,relay,seed)->dict`, `run_seed_circuit(ctx,relay,seed,behav)->dict`, `build_report(...)->tuple[dict,dict]`, `render_causal_relay_audit_chart(report,out_png)->None`, `verify_report_file(path)->dict`, `main()->int`.

- [ ] **Step 1: Write runner skeleton and pure helper tests first**

Add tests for any new pure runner-adjacent functions (e.g., `b2_procrustes_fit(X,Y)` / `native_norm_slots(vec,norm)` if moved to lib). Test `build_slot_embeds` shape/order `[prefix_emb, slot[None,:], suffix_emb]`. Run tests; expect missing-symbol failures.

- [ ] **Step 2: Implement pins, asset loading, and task preparation**

`verify_pins()` checks `jko-neuralese` commit via `git -C` and SHA-256 of the four pinned source files + five cache files, raising `RuntimeError` on mismatch; returns recorded dict. `load_assets()` loads tokenizer/engine/matched/qwen/smol arrays. `prepare_tasks()` verifies split canonical hash in `SHA256SUMS`, validates split with live tokenizer, resolves exact bank rows, computes `q_unit`, `q_sspj384` via `V_384` (must build basis from leak-free background before projecting; build background first or pass basis in), `pfx_ids`, `sfx_ids`, `target_id`, `pfx_emb`, `sfx_emb`. `q_sspj384` is computed with `V_384` from background excluding all 112 queried words + quarantine.

- [ ] **Step 3: Implement background and baselines B0–B3**

`build_background()` excludes all queried words + quarantine (casefold), records `background_rows`, builds `Q_bg_unit`, `S_bg_raw`, `S_bg_unit`, `native_smol_norm=median(norm)`, `V_384` from SVD of centered `Q_bg_unit`, `Q_bg_san=l2_norm((Q_bg_unit@V_384)@V_384.T)`, `W_proc=ridge_warmstart(Q_bg_san,S_bg_unit,reg=12.0)`.
Baselines on 48 held-out: B0 full text `pfx + " " + subj + sfx`; B1 `q_sspj384[:576]` L2-renorm to native norm; B2 Procrustes fitted on 64 train subjects (`X=q_sspj384`, `Y=s_unit` of subject words) and second B2 fitted on background (`X=Q_bg_san`, `Y=S_bg_unit`), apply to `q_sspj384`, renorm to native norm; B3 decode `argmax(Q_all_unit @ q_sspj384)` over full 4,015-word bank, compact `json.dumps({"premise":...,"subject":decoded,"bridge":" is to"})` UTF-8, re-tokenize `f"{premise} {decoded_word}{bridge}"`, run receiver. Record top1/top5/mean target prob pct, latency ms, B3 decode exact pct + mean wire bytes.

- [ ] **Step 4: Implement five-seed training and behavioural stage**

Per seed: derive bridge init seed with `SeedSequence([seed,101]).generate_state(1,dtype=np.uint32)[0]`, `ResidualSiLUBridge(W_proc, hidden_dim=384, seed=...)`, pretrain 14 epochs with `stream_rng(seed,102)` permutations over `Q_bg_san32/S_bg_unit32`, InfoNCE tau 0.055 batch 256 lr `0.0045*0.9**ep`; record pretrain mean loss curve. Train `CrossFamily30LayerRelay(bridge, base_norm=native_smol_norm)` 8 epochs batch 6 lr `0.025*0.86**ep` with `stream_rng(seed,103)` permutation over 64 train tasks; exact pinned gradient via `forward_and_backward_30layers` + `relay.grad_single(d_emb[s], cache)`; record epoch NLL. No held-out model selection.
Behaviour on 48 held-out items (record logprobs needed for labels y_i and y_p): gold slot c_i (A), donor slot c_p (B), zero slot, two Gaussian slots `g=norm(c_i)*z/norm(z)` from `default_rng([20261222,idx,k])`, `M_slot` all-layer KO edge `(l,T-1,s)` on both A/B slots, `M_ctrl` all-layer KO edge `(l,T-1,P//2)` on both A/B slots, H4 `l=29` slot patch (use recorded A boundary-29 slot residual; start from recorded B boundary-29 residual with slot replaced, `start_layer=29`), cross-family donor according to fixed cyclic family/rank map. Compute per-item `Δ_i`, `Δ_null`, `Δ_i^{M_slot}`, `Δ_i^{M_ctrl}`, `drop_slot_i`, `drop_ctrl_i`, `spec_diff_i`, `R_slot_i(29)`, `Δ_cross_i`, condition accuracies/probs, answer-switch rate, gold/donor rank descriptives. Store per-seed item effect dicts keyed by item ID.

- [ ] **Step 5: Implement circuit subset profiles**

For 16 frozen subset items per seed: use partner `p(i)` from full held-out pairing. Record A and B boundary residuals `l=0..30` via `forward_with_hooks(..., record_boundaries=tuple(range(31)))` on gold and donor slot prompts (reuse stored A/B logprobs or recompute from these runs; record consistency). For `l=0..30`: `R_slot(l)` from patched B cached boundary `l` (slot position replaced by A boundary-l slot residual) via `forward_with_hooks(..., start_layer=l)`; `R_final(l)` similarly replacing last position; both averaged over 16 subset items using `symmetric_effect` relative to B. For `l=0..29`: single-layer KO edge `(l,T-1,s)` on both A and B prompts starting from cached boundary-l states (`start_layer=l, ko_edges=((l,T-1,s),)`); compute subset KO Δsym and drop `Δsym_subset - Δsym_subset_KO_l`. Compute normalised curves with `1e-9` denominator guard (`None` if tiny). Manipulation checks: `R_slot(0)` vs subset Δsym, `R_slot(30)≈0`, `R_final(0)≈0`, `R_final(30)` vs subset Δsym within `1e-4`; store max abs deviation.

- [ ] **Step 6: Implement aggregation, hypothesis decisions, strict report/per-item, and main orchestration**

Aggregate each effect across seeds with `aggregate_effect` (48-item family counts 24/12/6/6; subset 8/4/2/2), sign-flip + Holm for H1–H4, `evaluate_primary_criteria`; H3 supported only if H3 primary criteria AND `positive_evidence` for `spec_diff` (seed CI low>0, bootstrap low>0, ≥4/5 seeds positive). Build report with all required spec schema keys (`schema`, `study_id`, `generated_at`, `runtime_seconds`, `evidence_class`, `protocol`, `source_pins`, `environment`, `split`, `baselines`, `per_seed`, `aggregates`, `hypotheses`, `manipulation_checks`, `exploratory_profiles`, `limitations`, `artifacts`) and per-item JSON; write via `write_strict_json` to `bench/causal_relay_audit_report.json` and `bench/causal_relay_audit_per_item.json`. `main()` runs preflight engineering checks (`verify_pins`, split validation, no-hook/hook identity on training prompt, manipulation identity checks) and raises on any failure; records `runtime_seconds` from `time.perf_counter()`; prints compact summary and report path. Render chart call deferred to Task 5 function (implement stub that raises until Task 5? No — implement `render_causal_relay_audit_chart` in Task 5 before full run; Task 4 runner can import it at call time).

- [ ] **Step 7: Syntax/import check and unit tests, then commit**

Run: `python3 -c "import sys; sys.path.insert(0, 'bench'); import run_causal_relay_audit as r; print(r.verify_pins()['jko_python'])"` (expected printed pinned hashes without mismatch) and `python3 bench/test_causal_relay_audit.py -v` (expected PASS). Commit:
```bash
git add bench/run_causal_relay_audit.py bench/causal_relay_audit_lib.py bench/test_causal_relay_audit.py
git commit -m "feat: implement deterministic CAUSAL-RELAY-01 runner"
```

---

### Task 5: Honest chart renderer and report verifier

**Files:**
- Modify: `bench/run_causal_relay_audit.py` (or new `bench/render_causal_relay_audit.py` if file would exceed focus)
- Modify: `bench/test_causal_relay_audit.py`

**Interfaces:**
- Consumes report dict schema from Task 4.
- Produces `render_causal_relay_audit_chart(report,out_png)->None` and `verify_report_file(path)->dict` (checks required keys, strict finite values, split hash matches pinned split, `evidence_class=="internal_self_reported"`, manipulation checks present, hypotheses have `supported` and failed criteria, PNG exists if path given).

- [ ] **Step 1: Write failing tests for verifier/chart**

Create a minimal synthetic report matching required top-level keys and a dummy hypotheses/profiles structure in a temp dir; assert `verify_report_file` returns summary and raises on NaN / missing key / wrong evidence class; call chart renderer with dummy profiles (31 points values, 30 KO points), assert output starts with PNG signature `\x89PNG\r\n\x1a\n` and size > 5 KB. Run tests; expect failures.

- [ ] **Step 2: Implement chart and verifier**

Chart with Pillow: three honest panels — (1) primary effect estimates with 95% seed-t/boot CIs and threshold lines / supported-vs-not status text; (2) `R_slot(l)` and `R_final(l)` curves with bands if available, labelled **exploratory**; (3) single-layer KO drop curve, labelled **exploratory**. Use available font fallback chain and never crash if font missing. Verifier recomputes JSON load with `parse_constant` rejecting NaN/Infinity and validates shape/types/minimum evidence fields.

- [ ] **Step 3: Run tests and import check, commit**

Run: `python3 bench/test_causal_relay_audit.py -v` expected PASS. Commit:
```bash
git add bench/run_causal_relay_audit.py bench/test_causal_relay_audit.py
git commit -m "feat: add causal relay audit chart and report verifier"
```

---

### Task 6: Run the full study and verify artifacts

**Files:**
- Create (generated): `bench/causal_relay_audit_report.json`, `bench/causal_relay_audit_per_item.json`, `assets/causal_relay_audit.png`

- [ ] **Step 1: Pre-run hygiene**

Check free disk/memory and confirm clean git status except Task 1–5 commits; confirm split file commit precedes run. Record start UTC time. Command:
```bash
time python3 bench/run_causal_relay_audit.py > /data/user/0/ai.antigem/files/usr/tmp/causal_relay_audit_run.log 2>&1
```
(Do not tee into repo.) Stop and report if runtime exceeds 4 h or memory fails; never drop items/seeds. If preflight/hook check fails, fix and rerun full deterministic stage (report the bug if held-out scoring had begun).

- [ ] **Step 2: Verify generated artifacts**

Run `python3 -c "import sys; sys.path.insert(0,'bench'); import run_causal_relay_audit as r; print(r.verify_report_file('bench/causal_relay_audit_report.json'))"`; run `python3 bench/test_causal_relay_audit.py -v`; inspect report `hypotheses` (all four with `supported` + failed criteria), `manipulation_checks` all deviations `<1e-4`, runtime, seed curves finite, profile lengths 31/31/30; inspect chart PNG visually; verify per-item JSON finite and same split hash. Record report/per-item/figure SHA-256.

- [ ] **Step 3: Commit generated artifacts**

```bash
git add bench/causal_relay_audit_report.json bench/causal_relay_audit_per_item.json assets/causal_relay_audit.png
git commit -m "feat: add CAUSAL-RELAY-01 verified artifacts"
```

---

### Task 7: Post-verification claims and docs (C24 only after verified artifacts)

**Files:**
- Modify: `CLAIMS.md` (post-freeze section row **C24** + changelog line; do not touch C01–C23)
- Modify: `REPRO.md` (manual heavy-study command and cache requirement note)
- Modify: `bench/README.md` (frozen split table row + status line; optional only with verified numbers)

- [ ] **Step 1: Inspect exact C23/repro/readme formats**

Read the C23 row and post-freeze layout; phrase C24 in the same evidence discipline with: study ID/claim C24, split id + canonical SHA-256, seeds, exact command, report/per-item/figure SHA-256, actual numbers + 95% CIs for H1–H4, supported/not-supported outcomes, limits (static embedding-only sender, 4 synthetic families, 48 one-token items, internal self-reported, external reproductions 0), and note exploratory circuit profiles are not confirmatory.

- [ ] **Step 2: Apply docs edits and verify scope**

Use actual report values only (no rounding that hides failed criteria; quote nats and CIs). Run `git diff -- CLAIMS.md REPRO.md bench/README.md` and verify no Baseline 2026 row changed and external reproduction count remains 0. Run `python3 bench/test_causal_relay_audit.py -v` again.

- [ ] **Step 3: Commit and push**

```bash
git add CLAIMS.md REPRO.md bench/README.md
git commit -m "docs: record CAUSAL-RELAY-01 (C24) with limits"
git fetch origin && git rev-list --left-right --count origin/main...main
git push origin main
```
Verify push succeeded; no actions triggered that need network study; leave all forks untouched.

---

## Self-Review Notes

- **Spec coverage:** split construction/quarantine/pairing/circuit subset (Tasks 1–2), sender/background/training streams/baselines (Task 4), all four hypotheses with exact thresholds/decision rules/stat formulas (Tasks 1, 4), H4 boundary/patch semantics and hook identities (Tasks 3–4), attention knockout/exploratory profiles/cross-family swap (Tasks 3–4), strict JSON/output/ledger discipline (Tasks 4–7), runtime/stop rules (Task 6).
- **Step scan:** each step names the file/signature/test or exact command and expected output; builder leaves only clerical code structure and semantic candidate curation to the implementer, both constrained by validators and stop rule.
- **Type consistency:** `forward_with_hooks` return keys used by Tasks 4–5; `aggregate_effect` and `evaluate_primary_criteria` keys used by report/verifier; `validate_split` returns `canonical_sha256` and counts used by runner/tests.
- **Review Focus tests:** leakage mutations Task 2; hook numerics Task 3; stats formulas Task 1; RNG isolation Task 1/4; strict JSON/pin/evidence checks Tasks 1, 4, 5, 7.
- **Proportion:** plan fixes interfaces, exact formulas, file boundaries, tests and gates; code bodies remain for execution.
