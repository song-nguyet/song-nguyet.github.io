# Mechanistic Activation-Patching Probe — U7 development scaffold

`bench/mechanistic_probe.py` constructs a toy two-signal-index linear circuit: clean hidden states
label 1, corrupt states flip the two signal indices and label 0. `fit_linear_probe` fits a linear
probe on training hidden states; `evaluate_mechanistic_split` compares `oracle_patch`,
`probe_patch` (top probe-selected indices), `random_patch` (non-signal index), and `no_patch`.

It emits a `U7-MECHANISTIC-PROBE` envelope (Wilson CIs, `development_only=true`,
`confirmatory_claim=false`). Development-only: synthetic toy circuit, not evidence about real model
circuits or mechanistic interpretability.

```bash
python3 -m unittest bench.test_mechanistic_probe -v
```

A real-model Qwen2.5-0.5B activation-patching feasibility pilot is documented in
[`MECHANISTIC_PROBE_PILOT.md`](MECHANISTIC_PROBE_PILOT.md): at last-token boundaries 18/23 a
centroid probe direction patch recovers most of the true/false margin versus random-direction
control, while layers 6/12 do not help. An expanded two-model pilot is documented in
[`MECHANISTIC_PROBE_PILOT_V2.md`](MECHANISTIC_PROBE_PILOT_V2.md): Qwen replicates at layers
18/23 on 12 held-out facts (probe-direction Δ +0.290/+0.413 vs random ~0), while SmolLM2-135M is
a cross-family negative (clean−corrupt gap −0.219, 7/12 pairs negative). Both remain
development-only with no SAE baseline or mechanistic claim.
