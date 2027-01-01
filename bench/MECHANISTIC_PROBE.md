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
a cross-family negative (clean−corrupt gap −0.219, 7/12 pairs negative). A final-layer
attention-head/MLP component-localization follow-up is documented in
[`MECHANISTIC_PROBE_PILOT_V3.md`](MECHANISTIC_PROBE_PILOT_V3.md): on Qwen2.5-0.5B, layer-23
`full_patch` (+0.5036) and `probe_direction_patch` (+0.4130) replicate v2, but the best single
head (`attn_head_01`) is only +0.0274, `attn_all_heads` is −0.0167, and `mlp` is −0.1127 — no
single last-layer head/MLP localization under this protocol. A layer-18 continuation scan is
documented in [`MECHANISTIC_PROBE_PILOT_V4.md`](MECHANISTIC_PROBE_PILOT_V4.md): layer-18
full/probe patches replicate (+0.3162/+0.2898), best head `attn_head_02` is +0.0667 (11/12),
all-heads +0.0414, MLP −0.0081 — more head signal than layer 23 but still no single-head
localization. A grouped MLP neuron scan at layer 18 is documented in
[`MECHANISTIC_PROBE_PILOT_V5.md`](MECHANISTIC_PROBE_PILOT_V5.md): 16 groups of 304 units show
opposite-sign contributions (`mlp_group_12` +0.0365 and `mlp_group_08` +0.0304 vs group 10 −0.0567)
that cancel under whole-MLP patching (−0.0081); no group accounts for the layer-level effect. A
top-16 individual-neuron follow-up is documented in
[`MECHANISTIC_PROBE_PILOT_V6.md`](MECHANISTIC_PROBE_PILOT_V6.md): neuron 2617 reaches Δ +0.0399
(11/12 positive) while 15/16 candidates have |Δ| ≤ 0.013 and the largest-|train-score| candidate
is −0.0515; no individual neuron explains the layer-level effect. A third-family
clean/corrupt readout check on Pythia-70M is documented in
[`MECHANISTIC_PROBE_PILOT_V7.md`](MECHANISTIC_PROBE_PILOT_V7.md): weak positive gaps on train
(+0.0514, 12/16) and held-out (+0.0195, 7/12). A boundary-patching follow-up is documented in
[`MECHANISTIC_PROBE_PILOT_V8.md`](MECHANISTIC_PROBE_PILOT_V8.md): boundaries 1–6 show tiny
deltas (max +0.0219 at boundary 6; random direction comparable to probe at layers 3–5; probe
test accuracy 0.417–0.542) — no robust patching signal. An SAE baseline at Qwen layer 18 is
documented in [`MECHANISTIC_PROBE_PILOT_V9.md`](MECHANISTIC_PROBE_PILOT_V9.md): top-k SAE
(896 dict, top-k 16, 200 epochs; train MSE 324.31→0.0282) selected 16 features; best feature
Δ +0.0139 (2.9% of +0.4765 gap) vs full +0.3162 / probe +0.2898 — no single SAE feature
localizes the effect. An overcomplete 2× SAE follow-up is documented in
[`MECHANISTIC_PROBE_PILOT_V10.md`](MECHANISTIC_PROBE_PILOT_V10.md): dict 1792/top-k 16 (MSE
305.42→0.0203) gives best feature Δ +0.0107 (2.2% gap), 8/16 positive — still no single
localizing feature. A layer-23 SAE baseline is documented in
[`MECHANISTIC_PROBE_PILOT_V11.md`](MECHANISTIC_PROBE_PILOT_V11.md): dict 896/top-k 16 (MSE
6.72→0.119) gives best feature Δ +0.0139 (2.9% gap) vs full +0.5036 / probe +0.4130 — still no
single-feature localization. All remain development-only with no mechanistic claim.
