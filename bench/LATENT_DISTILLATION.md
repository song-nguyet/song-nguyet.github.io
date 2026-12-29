# Latent Distillation / Recurrent Latent Reasoning — U9 development scaffold

`bench/latent_distillation.py` generates deterministic multi-step operation-trace tasks in three
families (`deep_chain`, `state_toggle`, `mixed_hop`). `evaluate_distillation` compares full
`latent_trace`, one-step `shallow_latent`, input-only `final_only`, and `no_trace` controls.

It emits a `U9-LATENT-DISTILLATION` envelope with Wilson CIs, `development_only=true`, and
`confirmatory_claim=false`. Development-only: symbolic operation traces, no model training or
teacher-student latent distillation run; no hidden split or confirmatory claim.

```bash
python3 -m unittest bench.test_latent_distillation -v
```
