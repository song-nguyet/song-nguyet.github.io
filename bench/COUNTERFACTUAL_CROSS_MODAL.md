# Counterfactual Cross-Modal World-Model Relay — U6 development scaffold

`bench/counterfactual_cross_modal.py` provides deterministic 4×4 visual-grid tasks in three
families (`occluded_path`, `key_route`, `detour_choice`) where a coarse caption reports only
start/goal/counts and omits obstacle/key positions. Exact simulated latent-state BFS solves all
tasks; the caption-only baseline follows a fixed Manhattan path ignoring obstacles/key.

`evaluate_cross_modal(...)` emits a `U6-COUNTERFACTUAL-WORLD-MODEL` result envelope with
`jepa_track_separate=true`, `development_only=true`, and `confirmatory_claim=false`. No pretrained
vision encoder/planner is run; no multimodal or robotics claim is made.

```bash
python3 -m unittest bench.test_counterfactual_cross_modal -v
```

A grid-size CPU feasibility pilot is documented in
[`COUNTERFACTUAL_CROSS_MODAL_PILOT.md`](COUNTERFACTUAL_CROSS_MODAL_PILOT.md). A CPU
vision/video encoder feasibility audit is documented in
[`COUNTERFACTUAL_CROSS_MODAL_PILOT_V2.md`](COUNTERFACTUAL_CROSS_MODAL_PILOT_V2.md): Pillow PNG
and ffmpeg libx264 MP4 encode/decode of synthetic 4×4–6×6 grid frames/clips is CPU-feasible
(PNG ~0.3–1.2 ms median, MP4 ~60–72 ms/item including subprocess startup), deterministic
patch-token reconstruction is 1.0 in all rows, and no pretrained vision/video encoder weights
were found in the scoped cache scan. A pretrained vision-encoder follow-up is documented in
[`COUNTERFACTUAL_CROSS_MODAL_PILOT_V3.md`](COUNTERFACTUAL_CROSS_MODAL_PILOT_V3.md): pinned tiny
ViT `WinKawaks/vit-tiny-patch16-224` pure-NumPy forward runs at median 199.0 ms/frame; a linear
probe recovers 4×4 cell tokens at 0.303–0.355 (chance 0.20; PCA-16 fp16 32 B best 0.3547, exact
grid 0.00) vs deterministic 6 B patch tokens exact 1.0 and PNG 218.6 B. Still synthetic, with no
planner or multimodal claim and `jepa_track_separate = true`.
