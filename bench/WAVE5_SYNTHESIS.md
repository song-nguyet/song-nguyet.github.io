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
| U4 | Multi-Agent Latent Economy | Deterministic synthetic sender-fragment harness + validator-clean envelope; synergy only for simulated exact slots; v2 SmolLM2-135M (12 tasks): text_concat 0.5833, single-sender 0.6667/0.50, no_sender 0.50, mean-hidden proxy 0.4167; v3 Qwen2.5-0.5B on same tasks: all five modes exactly 0.5000, text modes always predict A (mean margins +1.51–1.65), latent proxy 0.5000 at 2.33 calls / 8,362.7 B/item; calls/bytes reported separately, not cost-matched | **Keep as scaffold** | Trained/cost-matched latent-bus feasibility or larger/format-sensitive task suite with A-bias control; no synergy claim |
| U5 | Lifelong Memory + Redaction | Synthetic split + Android CPU pilot; indexed `MemoryVault` repair; full 1.0 success/leak 0 vs no_redact 0.6667/leak 12; v2 adversarial probes: full/no_repair remove values and block restore but all modes keep secret-key metadata; real SmolLM2 embedding-index probe 12/12 top-1 recall unpurged vs 0/12 purged (8 distractors left); VmRSS delta 0–1.03 MB over 100–4,000 events (single process) | **Keep/pilot** | Physical battery/energy telemetry (unavailable here), larger multi-seed adversarial suite/real vector store, cryptographic redaction only if separately built; no security proof |
| U6 | Counterfactual Cross-Modal | Synthetic 4×4 grid counterfactual harness; exact latent BFS 1.0 vs coarse caption 0.0; CPU grid-size pilot 4×4–6×6: latent BFS 1.0, caption 1/6, median 0.036–0.088 ms/item; v2 CPU vision/video audit: Pillow PNG ~0.3–1.2 ms decode/encode median, ffmpeg libx264 4-frame MP4 ~60–72 ms/item (~1.6 KB/item), patch-token reconstruction 1.0 all rows; no cached pretrained vision encoder weights found | **Keep as scaffold** | Pretrained vision/video encoder run or semantic encoder feasibility with matched budgets; JEPA synthetic track separate; no multimodal claim |
| U7 | Mechanistic Probe | Toy scaffold; Qwen positive at layers 18/23 (SmolLM2 negative gap −0.219); v3 layer-23 components negative; v4 layer-18: full +0.3162 / probe +0.2898, head_02 +0.0667, MLP −0.0081; v5 neuron groups opposite-sign cancel; v6 top-16 individual MLP neurons selected on train: neuron 2617 +0.0399 (11/12), 15/16 ≤0.013, largest train-score candidate −0.0515 — no single neuron explains the layer effect | **Keep as scaffold** | Needs SAE baseline, exhaustive neuron/multi-layer localization or a positive second model family; no mechanistic claim |
| U8 | Privacy–Utility–Detectability Frontier | Synthetic v1; v2 adaptive; v3 mean token; v4/v5 contextual hidden states (v5: cluster_8 NB 0.361/kNN 0.598 at util 0.839; pca16 util 0.861/kNN 0.624); v6 synthetic calibration smoothed σ=0.25 val coverage 0.975; v7 real mean-embedding: raw NB 0.987/kNN 0.912; linear NB 0.482/kNN 0.677; cluster_8 NB 0.440/kNN 0.608; pca16 util 1.0/kNN 0.5995; v8 channel-specific floor 0.015 val coverage **0.97** (width 0.0575) vs percentile 0.71/BCa 0.65/smoothed 0.78; v9 combined cluster+PCA: `cluster_8_pca_8` kNN 0.4914 (util 0.9519), `cluster_8_pca_12` NB 0.5091/ridge 0.3998/kNN 0.5175 (util 0.9630) | **Keep as scaffold** | Validate on contextual channel/other distributions, formal interval guarantee, contextual defense validation; no privacy/security proof |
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
