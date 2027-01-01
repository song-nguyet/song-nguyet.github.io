# Wave-5 Big Universe — synthesis and keep/park/retire decisions

**Status:** development synthesis · 2026-12-30
**Scope:** Wave-5 U1–U9 scaffolds, synthetic pilot envelopes, and real/proxy pilots on cached
Qwen2.5-0.5B ↔ SmolLM2-135M neutral activations.
**Evidence rule:** every result below is development-only/internal self-reported; external
independent reproductions remain **0** and no confirmatory claim is created.

## Decision table

| ID | Direction | Evidence produced | Decision | Next gate before any claim |
| :--- | :--- | :--- | :--- | :--- |
| U1 | Information Scaling Law | Synthetic scalar fit passes; geometry-proxy held-out weak (MAE 0.1097 vs constant 0.1223); committed-reports OOT negative v1 (MAE 0.532 vs 0.334, Spearman −0.80) and expanded C14–C26 v2 negative (MAE 0.601 vs 0.288, Spearman −0.43) | **Park** simple `a·I(ρ)` law | More model pairs + real task `Δ_sym` + preregistered prediction; do not tune on same reports |
| U2 | Geometry Probe | 12-cell neutral pilot mostly negative/inconclusive (best single-feature MAE 0.0994 vs constant 0.1191, Spearman 0.133); multivariate skipped (12 cells < 13 required) | **Park** single-metric prediction | ≥13 cells/more families, fixed feature set, task-utility outcome, prereg |
| U3 | Anchor-Free Transport | 12-cell neutral pilot negative: paired ridge R² 0.6061, paired orthogonal 0.5978, anchor-free Gaussian OT R² −0.9242 (near random −0.9996) | **Park** anchor-free claim; keep paired maps | Anchor-free identifiability theory/fresh model pairs; report negative first |
| U4 | Multi-Agent Latent Economy | Synthetic harness; v2 SmolLM2 A/B (0.42–0.67); v3 Qwen A/B all 0.5000 with A-rate 1.0; v4 SmolLM2 yes/no candidate-scoring A-bias control (2 calls/item, 12 tasks): text_concat 0.5000, single_sender 0.5000/0.5833, no_sender 0.5000, 0 ties, mean content preference +0.023…+0.068, negative yes/no margins — still chance; v5 trained/cost-matched latent bus (frozen SmolLM2 contextual sender features, 4×float16=8 bytes/sender, train 60/test 20 per family): held-out mean family exact 0.533 vs single0 0.217/single1 0.267/no_sender 0.167; role 1.00, set 0.60, sum corr 0.979/MAE 4.83/exact 0.00; 18.67 latent vs 44.85 fragment bytes/item; v6 held-out LLM text-receiver baseline on same 60 items: text_concat 0.45 [0.33,0.58], single0 0.40, single1 0.55, no_sender 0.50 — near chance (prompt 176–221 bytes/item; predicted A-rate 0.583/0.633/0.583/0.233) | **Keep as scaffold** | Exact sum decoding, larger task suite/model, matched-receiver cost comparison; no synergy claim |
| U5 | Lifelong Memory + Redaction | Synthetic split + Android CPU pilot; indexed `MemoryVault` repair; full 1.0 success/leak 0 vs no_redact 0.6667/leak 12; v2 adversarial probes: full/no_repair remove values and block restore but all modes keep secret-key metadata; real SmolLM2 embedding-index probe 12/12 top-1 recall unpurged vs 0/12 purged (8 distractors left); VmRSS delta 0–1.03 MB over 100–4,000 events (single process) | **Keep/pilot** | Physical battery/energy telemetry (unavailable here), larger multi-seed adversarial suite/real vector store, cryptographic redaction only if separately built; no security proof |
| U6 | Counterfactual Cross-Modal | Synthetic 4×4 grid counterfactual harness; exact latent BFS 1.0 vs coarse caption 0.0; CPU grid-size pilot 4×4–6×6: latent BFS 1.0, caption 1/6, median 0.036–0.088 ms/item; v2 CPU vision/video audit: Pillow PNG ~0.3–1.2 ms decode/encode median, ffmpeg libx264 4-frame MP4 ~60–72 ms/item (~1.6 KB/item), patch-token reconstruction 1.0 all rows; v3 pretrained ViT-Tiny (`WinKawaks/vit-tiny-patch16-224`) pure-NumPy run: median 199.0 ms/frame, 192-D CLS embedding; 4×4 cell-token linear probe 0.303–0.355 vs chance 0.20 (PCA-16 fp16 32 B best 0.3547), exact grid 0.00; PNG 218.6 B, patch tokens 6 B exact 1.0 | **Keep as scaffold** | Larger/varied-image semantic encoder, video encoder, planner integration; JEPA synthetic track separate; no multimodal claim |
| U7 | Mechanistic Probe | Toy scaffold; Qwen positive at layers 18/23 (SmolLM2 negative gap −0.219); v3 layer-23 components negative; v4 layer-18 full +0.3162/probe +0.2898, head_02 +0.0667, MLP −0.0081; v5 neuron groups opposite-sign cancel; v6 top-16 individual neurons: best +0.0399, 15/16 ≤0.013; v7 Pythia-70M third-family readout only: weak positive gap train +0.0514 (12/16), held-out +0.0195 (7/12); v8 Pythia boundary patching boundaries 1–6: tiny deltas (max +0.0219 boundary 6, boundary-6 full equals gap), random direction comparable to probe at layers 3–5, probe test acc 0.417–0.542 — no robust patching signal; v9 Qwen layer-18 SAE baseline (896 dict 1×, top-k16, 200 epochs; train MSE 324.31→0.0282): 16 selected features, best Δ +0.0139 (2.9% of gap), 8/16 positive vs full +0.3162/probe +0.2898 — no single SAE feature localizes; v10 overcomplete 2× SAE (1792 dict, top-k16, MSE 305.42→0.0203): best feature Δ +0.0107 (2.2% gap), 8/16 positive — still no single-feature localization | **Keep as scaffold** | Needs exhaustive neuron/multi-layer localization, larger/full-corpus or 4×+ SAE sweep, or robust positive patching second family; no mechanistic claim |
| U8 | Privacy–Utility–Detectability Frontier | Synthetic v1; v2 adaptive; v3 mean token; v4/v5 contextual; v6 synthetic calibration smoothed σ=0.25 val 0.975; v7 real mean-embedding (raw NB 0.987/kNN 0.912; linear NB 0.482/kNN 0.677; cluster_8 NB 0.440/kNN 0.608; pca16 util 1.0/kNN 0.5995); v8 channel-specific floor 0.015 val 0.97; v9 combined mean `cluster_8_pca_8` kNN 0.4914; v10 contextual combined kNN 0.5259; v11 contextual boundary-6 floor 0.005 val 1.000; v12 Gaussian robustness floor 0.015 val 0.99–1.00; v13 non-Gaussian df3 tolerant val 0.89; v14 strict fixes df3 val 0.89→0.99 but v15 over-corrects real embedding width 0.0575→0.1236; v16 pooled two-seed selection: df3 floor 0.08 val 0.99, real embedding floor 0.015 val 0.97 width 0.0575, df5 0.05 val 1.0, Laplace/uniform unchanged; v17 tail/contextual pooled: df3 0.08 val 0.99, df4 0.05 val 1.00, df5 0.03 val 0.91 despite pooled cal 0.965, df6 0.03 val 0.97, contextual floor 0.005 val 1.000 (pooling still not a guarantee); v18 4-seed validation: df3 tolerant mean 0.910 vs pooled 0.9875, df5 5-D mean 0.9275 (1/4) systematic, df5 8-D pooled 0.9925, embedding pooled 0.015 mean 0.965 width 0.0567 vs strict 0.100 mean 0.9875 width 0.1232; v19 expanded 6-seed calibration (4 fresh validation seeds): df5 5-D floor 0.03→0.05 val 0.9275→0.985 (4/4), embedding floor 0.015 mean 0.955 (3/4) width 0.0596, df3/df4/df6/Laplace/uniform 4/4 met, df5 8-D floor 0.03 mean 0.9675 (4/4) | **Keep as scaffold** | Formal interval/defense guarantee (heuristic remains); contextual channel under expanded pooling; no privacy/security proof |
| U9 | Latent Distillation / Recurrent Reasoning | Deterministic operation-trace harness; full trace 1.0 vs shallow/final/no-trace controls | **Park** as scaffold only | Costed teacher-student training gate and held-out reasoning families; no model claim |

## Cross-cutting status

- **Structural validation:** all big-bet envelopes pass `bench/big_bets/validate_result.py`; the
  automated [`STATE_OF_NEURALESE.md`](STATE_OF_NEURALESE.md) report tracks the current inventory and
  [`WAVE5_REPRODUCTION.md`](WAVE5_REPRODUCTION.md) records 7/7 deterministic synthetic envelopes
  matching regeneration (internal check only).
- **Replication:** independent external reproductions remain **0**; all numeric results are
  single-device/internal and must be labelled as such.
- **What would be needed to unpark:** frozen preregistration after an independent development
  pilot, sequestered split/custodian, ≥4 model families where the claim is model-level, task
  utility separate from alignment/geometry proxies, and an external rerun request.
- **Do not add more bets before these gates:** Wave-5 stops at scaffolds plus honest negative/weak
  pilots; adding scope now would violate the program stop rules.

## Artifacts

Scaffolds and docs: `bench/{scaling_law,geometry_probe,transport_maps,latent_economy,
lifelong_memory,counterfactual_cross_modal,mechanistic_probe,privacy_frontier,
latent_distillation}.py` and their `.md` files. Pilot artifacts live under `bench/results/` and
are indexed in `bench/STATE_OF_NEURALESE.json`.
