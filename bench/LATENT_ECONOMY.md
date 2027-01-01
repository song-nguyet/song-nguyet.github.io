# Multi-Agent Latent Economy — U4 development scaffold

`bench/latent_economy.py` provides deterministic multi-sender tasks where each sender fragment is
insufficient alone, a simulated exact latent bus combines sender slots at small payload accounting,
and a text-concatenation baseline pays the full text bytes.

Development-only: synthetic fragments and simulated decoding; no model/latent encoder run, no
hidden split, and no confirmatory claim.

## Task families

1. `sum_chain` — two senders hold integers; answer is their sum.
2. `role_permutation` — three senders hold `name -> role` pairs; answer is the queried role.
3. `set_intersection` — two senders hold token sets; answer is the single common token.

`generate_economy_split(seed, items_per_family)` emits `neuralese.latent-economy.split.v1`.
`oracle_answer` and `verify_answer` provide exact JSON `{\"value\": ...}` checking.

## Modes and envelope

`evaluate_economy_split(...)` compares:
- `latent_bus` — simulated exact slot combination (payload = 8 bytes/sender in this scaffold);
- `text_concat` — deterministic parse of concatenated fragment text (full text bytes);
- `single_sender_0`, `single_sender_1` — fragment-only ablations;
- `random_slots`, `no_sender` — negative controls.

It emits a `neuralese-big-bet-result-v1` envelope with `study_id = "U4-LATENT-ECONOMY"`, per-family/
mode/seed success rows and Wilson CI, mode aggregate, and `metrics.synergy` contrasts. Payload bytes
are synthetic accounting, not a protocol measurement; no multi-agent synergy claim is made.

## Tests

```bash
python3 -m unittest bench.test_latent_economy -v
```

Two tests cover deterministic split generation/families/verifiers and validator-clean envelope
output with synergy and payload contrasts.

A real small-model multi-sender feasibility pilot is documented in
[`LATENT_ECONOMY_PILOT_V2.md`](LATENT_ECONOMY_PILOT_V2.md): with cached `SmolLM2-135M` and a
two-option final-layer logit readout on 12 synthetic tasks, accuracy is near chance across
`text_concat` (0.5833), single-sender (0.50–0.6667), no-sender (0.50), and an untrained
mean-hidden latent proxy (0.4167); calls and bytes are reported separately and modes are not
cost-matched. A second-model follow-up is documented in
[`LATENT_ECONOMY_PILOT_V3.md`](LATENT_ECONOMY_PILOT_V3.md): Qwen2.5-0.5B scores exactly 0.5000
in every mode on the same 12 tasks, with a strong A-option bias on text modes and an untrained
mean-hidden proxy costing 8,362.7 bytes/item. An A-bias-controlled yes/no candidate-scoring
follow-up is documented in [`LATENT_ECONOMY_PILOT_V4.md`](LATENT_ECONOMY_PILOT_V4.md): on
SmolLM2-135M, 2-call candidate scoring gives 0.5000–0.5833 accuracy with tiny content preference
(+0.023…+0.068) and negative yes/no margins — still chance, no solving. A trained/cost-matched
latent-bus follow-up is documented in
[`LATENT_ECONOMY_PILOT_V5.md`](LATENT_ECONOMY_PILOT_V5.md): frozen SmolLM2 contextual sender
features → per-family linear encoder to 4×float16 (8 bytes/sender) → tanh MLP receiver trained on
60 items/family (test 20/family, separate seed): held-out mean family exact accuracy 0.533 vs
0.217/0.267/0.167 single/no-sender; role 1.00, set 0.60, sum corr 0.979 / MAE 4.83 (exact 0.00);
latent 18.67 bytes/item vs 44.85 bytes sender-fragment text, cost_matched=true; no LLM text
receiver run. A held-out LLM text-receiver baseline is documented in
[`LATENT_ECONOMY_PILOT_V6.md`](LATENT_ECONOMY_PILOT_V6.md): on the same 60 items, frozen
SmolLM2-135M MC text prompts are near chance (text_concat 0.45 [0.33,0.58], single 0.40/0.55,
no_sender 0.50; prompt 220.9 bytes/item), while v5 latent bus has role 1.00/set 0.60 at 18.67
bytes/item (feasibility comparison, different readouts). No synergy claim; still
development-only.
