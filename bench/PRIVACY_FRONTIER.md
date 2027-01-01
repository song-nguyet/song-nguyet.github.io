# Privacy–Utility–Detectability Frontier — U8 development scaffold

`bench/privacy_frontier.py` contains pure-NumPy primitives for a frozen threat-model benchmark:
separately reporting utility, leakage, and detectability instead of collapsing them into one score.

Development-only: synthetic scores only; no production-security, cryptographic, or privacy proof;
no hidden split; no confirmatory claim.

## Primitives

- `roc_auc(positive_scores, negative_scores)` — tie-aware pairwise ROC AUC;
- `tpr_at_fpr(positive_scores, negative_scores, max_fpr=0.05)` — best TPR at or below a target
  false-positive rate;
- `attribute_inference_auc(train_x, train_y, test_x, test_y)` — nearest-centroid Gaussian attacker
  score evaluated by ROC AUC on held-out labelled rows;
- `pareto_frontier(rows, maximize=..., minimize=...)` — non-dominated frontier over explicit
  objectives;
- `build_privacy_report(points, split_id=..., source_commit=..., model_manifest=..., seeds=...)` —
  validator-clean `neuralese-big-bet-result-v1` envelope (`study_id = "U8-PRIVACY-FRONTIER"`).

## Threat-model limits

This scaffold does not define attacker capabilities, adaptive red-team sweeps, calibration
intervals, or responsible-release review. Those remain prerequisites in `DRAFT-LATENT-SAFETY`
before any empirical safety/security study. Utility, leakage, detectability, and bytes must stay
separate claims; passing this scaffold is not a security result.

## Tests

```bash
python3 -m unittest bench.test_privacy_frontier -v
```

Four tests cover ROC AUC/fixed-FPR TPR, separable attribute-inference AUC, dominance/frontier
logic, and validator-clean envelope output.

A synthetic defense-sweep pilot with real attacker/detector computations is documented in
[`PRIVACY_FRONTIER_PILOT.md`](PRIVACY_FRONTIER_PILOT.md) (still no real channel or security claim).
An adaptive-attacker follow-up with a frozen pinned threat model, Gaussian NB / ridge-linear
defense-aware attackers, and pooled percentile bootstrap intervals is documented in
[`PRIVACY_FRONTIER_PILOT_V2.md`](PRIVACY_FRONTIER_PILOT_V2.md): partial scrubbing is neutralized
by adaptive attackers (AUC ~0.99 through strength 0.90), while complete zeroing still leaves
~0.61–0.62 AUC under label coupling. A real-embedding follow-up is documented in
[`PRIVACY_FRONTIER_PILOT_V3.md`](PRIVACY_FRONTIER_PILOT_V3.md): mean-pooled SmolLM2-135M token
embeddings on templated text show near-perfect sensitive-label AUC (0.96–1.0); linear sensitive-
direction erasure at α=1.0 drops fixed/NB/ridge/logistic AUC to 0.42–0.55 while utility stays
1.0, but cosine kNN still retains 0.7109 AUC; a separate synthetic coverage check finds 46/60 =
0.7667 bootstrap-CI coverage for nominal 95%. A contextual hidden-state follow-up is documented in
[`PRIVACY_FRONTIER_PILOT_V4.md`](PRIVACY_FRONTIER_PILOT_V4.md): on final-layer mean-pooled
SmolLM2 hidden states, nonlinear `cluster_8_scrub` dominates linear erasure (utility 0.9778 vs
0.9556; NB/ridge/kNN AUC 0.422/0.424/0.610 vs 0.522/0.612/0.701), `pca_16_truncate` lowers linear
attackers to 0.29–0.46 but kNN stays 0.6844, and BCa improves coverage only to 48/60 = 0.8000 at
nominal 95%. An expanded contextual follow-up is documented in
[`PRIVACY_FRONTIER_PILOT_V5.md`](PRIVACY_FRONTIER_PILOT_V5.md): with 120 train / 60 held-out per
seed (3 seeds), `cluster_8_scrub` yields the lowest leakage (NB 0.3607, ridge 0.3315, kNN 0.5978)
at utility 0.8389; `pca_16_truncate` keeps utility 0.8611 with kNN 0.6237; 200-replicate coverage
confirms under-coverage (percentile 0.7650, BCa 0.8000 at nominal 95%). An interval-calibration
audit is documented in [`PRIVACY_FRONTIER_PILOT_V6.md`](PRIVACY_FRONTIER_PILOT_V6.md): on the
synthetic Gaussian benchmark, a smoothed bootstrap with sigma=0.25 calibrated on one seed raises
independent validation coverage to 0.975 (width 0.0536) versus percentile 0.775 (0.0366) and BCa
0.855 (0.0458) at nominal 95%, at the cost of wider intervals; not yet validated on the real
embedding/contextual channels. A real-embedding follow-up is documented in
[`PRIVACY_FRONTIER_PILOT_V7.md`](PRIVACY_FRONTIER_PILOT_V7.md): on mean-pooled SmolLM2 token
embeddings, `pca_16_truncate` keeps utility 1.0 with kNN 0.5995 while `cluster_8_scrub` lowers
NB 0.4402 at utility 0.9667; transferred sigma=0.25 smoothed bootstrap improves real-channel
interval coverage only to 0.800 (percentile 0.740, BCa 0.660) vs target 0.95 — calibration does
not transfer. A channel-specific interval-calibration follow-up is documented in
[`PRIVACY_FRONTIER_PILOT_V8.md`](PRIVACY_FRONTIER_PILOT_V8.md): calibrating a minimum half-width
floor on real-channel calibration replicates selects floor 0.015 (calibration coverage 0.94) and
reaches independent validation coverage 0.97 (width 0.0575) vs percentile 0.71 (0.0527), BCa 0.65
(0.0626), and smoothed σ=0.25 0.78 (0.0706). A contextual-channel interval-calibration follow-up
is documented in [`PRIVACY_FRONTIER_PILOT_V11.md`](PRIVACY_FRONTIER_PILOT_V11.md): on boundary-6
contextual hidden states (reference AUC 0.99845), floor 0.005 reaches validation coverage 1.000
at width 0.0641 vs percentile 0.550, BCa 0.450, smoothed σ=0.25 0.825 (over-covers; 40
replicates, n_test=30). A distribution-robustness follow-up is documented in
[`PRIVACY_FRONTIER_PILOT_V12.md`](PRIVACY_FRONTIER_PILOT_V12.md): across 3/5/8-D Gaussians and
coupling 0.0/0.25, floor 0.015 is selected in all four and validation coverage is 0.99–1.00
(width 0.0336–0.0406) vs percentile 0.81–0.85 / BCa 0.82–0.90 / smoothed σ=0.25 0.96–0.97. A
non-Gaussian follow-up is documented in
[`PRIVACY_FRONTIER_PILOT_V13.md`](PRIVACY_FRONTIER_PILOT_V13.md): Student-t df=5 (0.98),
Laplace (0.99), and uniform (1.00) validate above target, but heavy-tailed Student-t df=3
calibration 0.94 validates at only 0.89 (negative transfer; all methods 0.84–0.88). A strict-selection follow-up is documented in
[`PRIVACY_FRONTIER_PILOT_V14.md`](PRIVACY_FRONTIER_PILOT_V14.md): requiring calibration ≥0.95
instead of ≥0.94 moves the df=3 floor 0.05→0.08 and validation 0.89→**0.99** (width
0.148→0.158); other distributions unchanged. A strict-selection check on the real embedding
channel is documented in [`PRIVACY_FRONTIER_PILOT_V15.md`](PRIVACY_FRONTIER_PILOT_V15.md):
tolerant floor 0.015 already validates at 0.97 (width 0.0575), while strict selects 0.100 and
raises validation only to 0.99 with width 0.1236 — strict over-corrects when tolerant already
passes. A pooled two-seed selection follow-up is documented in
[`PRIVACY_FRONTIER_PILOT_V16.md`](PRIVACY_FRONTIER_PILOT_V16.md): pooling two calibration seeds
selects floor 0.08 for Student-t df3 (validation 0.99) and floor 0.015 for mean embeddings
(validation 0.97, width 0.0575), avoiding both single-seed failure modes. A tail/contextual
regime follow-up is documented in
[`PRIVACY_FRONTIER_PILOT_V17.md`](PRIVACY_FRONTIER_PILOT_V17.md): on Student-t df 3–6 and the
contextual boundary-6 channel, pooled selection again fixes df3 (val 0.89→0.99) and leaves
contextual at floor 0.005 / val 1.000, but df5 (5-D, coupling 0.25) still validates at 0.91
even with pooled calibration 0.965 — pooling is not a guarantee. A multi-validation-seed
follow-up is documented in
[`PRIVACY_FRONTIER_PILOT_V18.md`](PRIVACY_FRONTIER_PILOT_V18.md): across four validation seeds,
tolerant df3 confirms systematic under-coverage (mean 0.910, 0/4 seeds met), df5 (5-D)
confirms 0.9275 (1/4), pooled fixes df3 (0.9875) and df5 (8-D) (0.9925), and embedding pooled
keeps floor 0.015 / width 0.0567 / mean 0.965 (3/4). An expanded six-seed calibration-pooling
follow-up is documented in
[`PRIVACY_FRONTIER_PILOT_V19.md`](PRIVACY_FRONTIER_PILOT_V19.md): on four fresh validation
seeds, pooling six calibration seeds moves df5 (5-D) floor 0.03→0.05 and validation
0.9275→**0.985** (4/4 seeds), leaves the real embedding channel at floor 0.015 (mean 0.955,
3/4; width 0.0596), and keeps all other channels ≥4/4 seeds met. A combined cluster+PCA
defense follow-up is
documented in [`PRIVACY_FRONTIER_PILOT_V9.md`](PRIVACY_FRONTIER_PILOT_V9.md): `cluster_8_pca_8`
gives kNN AUC 0.4914 at utility 0.9519 and `cluster_8_pca_12` gives NB 0.5091 / ridge 0.3998 /
kNN 0.5175 at utility 0.9630, versus single-stage kNN 0.60–0.68. A contextual-channel
combined-defense follow-up is documented in
[`PRIVACY_FRONTIER_PILOT_V10.md`](PRIVACY_FRONTIER_PILOT_V10.md): on contextual SmolLM2 hidden
states, `cluster_8_pca_8` lowers kNN to 0.5259 at utility 0.8111 while `cluster_8_scrub` keeps
utility 0.8389 with kNN 0.5978 and NB 0.3607. Still heuristic/synthetic-template only, not a
formal guarantee, and still development-only with no privacy/security proof.
