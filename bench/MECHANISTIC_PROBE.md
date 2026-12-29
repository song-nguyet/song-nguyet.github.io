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
