# Cross-Modal development scaffold (`DRAFT-CROSS-MODAL`)

`bench/cross_modal.py` implements the Wave-3 synthetic visual-grid task generator, deterministic
BFS verifier, simulated latent vs text-caption baseline comparison, and metadata-only feasibility
audit for `bench/prereg/DRAFT-CROSS-MODAL.md`. It does **not** run a pretrained encoder/planner
and makes no multimodal/robotics claim; JEPA synthetic tasks remain a separate exploratory track.

## Four deterministic families

1. `grid_planning` — 5×5 grid with obstacles/goal; action sequence must stay in bounds, avoid
   obstacles, reach goal, and not exceed shortest-plan length.
2. `spatial_queries` — row/column obstacle counts or agent-vs-goal relation from grid ground truth.
3. `frame_change` — agent row/column delta between two frames.
4. `composed_plan` — collect a key cell (value 3) before finishing at the goal; BFS over
   `(position, has_key)` states.

`generate_cross_modal_split(seed, items_per_family)` emits `neuralese.cross-modal.split.v1` with
canonical hash. `oracle_answer` and `verify_answer` implement exact verifiers;
`plan_from_features` simulates exact latent state features (a harness sanity baseline, not a model).

## Modes and envelope

`evaluate_cross_modal_split` compares `oracle`, `latent_relay`, `text_caption` (parses only a coarse
caption containing agent/goal coordinates, obstacle row/col counts, and `key_present`), `random_latent`,
and `no_sender`. It emits a `neuralese-big-bet-result-v1` envelope with
`study_id="DRAFT-CROSS-MODAL"`, per-family/mode/seed success rates + Wilson CI, usage,
`jepa_synthetic_track_separate=true`, `development_only=true`, and `confirmatory_claim=false`.

## Feasibility audit

`audit_feasibility(candidates, max_total_bytes=..., max_peak_ram_bytes=...)` validates one encoder
and one planner candidate with pinned `id`, `revision`, `sha256`, size/RAM, and CPU/phone
feasibility flags. It never downloads models or invents hashes; `eligible` is false when metadata
is CPU/phone infeasible or over budget, and the canonical `audit_sha256` binds the submitted
candidate manifest only. This is the gate before any confirmatory cross-modal study.

## Tests

```bash
python3 -m unittest bench.test_cross_modal -v
```

Four synthetic tests cover deterministic split generation, oracle/latent feasibility answers,
caption/control baselines + validator-clean envelope, and metadata feasibility audits.
