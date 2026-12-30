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
[`COUNTERFACTUAL_CROSS_MODAL_PILOT.md`](COUNTERFACTUAL_CROSS_MODAL_PILOT.md) (still synthetic,
no pretrained encoder/planner claim).
