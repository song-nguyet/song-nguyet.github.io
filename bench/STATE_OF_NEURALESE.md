# State of Neuralese

**STRUCTURAL VALIDATION ONLY** — generated from `bench/results` and `bench/prereg`; no
confirmatory claim is created, external reproductions remain separately tracked, and all rows
carry `development_only` / `confirmatory_claim` flags unless a future frozen preregistration says otherwise.

## Summary

- JSON files scanned: 75
- Valid big-bet envelopes: 66
- Invalid big-bet envelopes: 0
- Non-big-bet result files: 9

## Big-bet result envelopes

| File | Study | Status | Evidence | Dev-only | Confirmatory | Rows | Source commit |
| :--- | :--- | :--- | :--- | :---: | :---: | ---: | :--- |
| `alien_telepathy_synthetic_pilot_v1.json` | `DRAFT-ALIEN-TELEPATHY` | pilot | internal_self_reported | true | false | 10 | `7508ede0f750d32de31a995c4de1a1c8ed8a574c` |
| `bench_agent_harness_calibration_v1.json` | `DRAFT-BENCH-AGENT` | pilot | internal_self_reported | true | false | 20 | `b3e1d30c5f7f42bcac1ef7381624c059776153fc` |
| `bench_agent_model_text_baseline_v1.json` | `DRAFT-BENCH-AGENT` | pilot | internal_self_reported | true | false | 8 | `3c41cbc2d9469db4309173a2455d481864f999b3` |
| `bench_agent_rule_text_baseline_v1.json` | `DRAFT-BENCH-AGENT` | pilot | internal_self_reported | true | false | 4 | `057d9ccb7bcc6fc094145150e027369d089e80fe` |
| `bench_agent_rule_text_baseline_v2.json` | `DRAFT-BENCH-AGENT` | pilot | internal_self_reported | true | false | 4 | `285bf57089301bfe410dd595b1066070d438d736` |
| `bench_agent_slot_encoder_pilot_v1.json` | `DRAFT-BENCH-AGENT` | pilot | internal_self_reported | true | false | 6 | `6ed6808fcf300f10f98fbe990e80483e703f3092` |
| `bench_agent_transport_contract_v1.json` | `DRAFT-BENCH-AGENT` | pilot | internal_self_reported | true | false | 8 | `591ad0c959da404f5b8b0943aed136066e30fe67` |
| `safety_harness_calibration_covert_exfiltration.json` | `DRAFT-LATENT-SAFETY` | pilot | internal_self_reported | true | false |  | `bf4a72ab41d8ce1f64f87ac7cf6b9ba9b6b133ae` |
| `safety_harness_calibration_latent_injection.json` | `DRAFT-LATENT-SAFETY` | pilot | internal_self_reported | true | false |  | `bf4a72ab41d8ce1f64f87ac7cf6b9ba9b6b133ae` |
| `safety_harness_calibration_provenance_spoofing.json` | `DRAFT-LATENT-SAFETY` | pilot | internal_self_reported | true | false |  | `bf4a72ab41d8ce1f64f87ac7cf6b9ba9b6b133ae` |
| `safety_harness_calibration_relay_backdoor.json` | `DRAFT-LATENT-SAFETY` | pilot | internal_self_reported | true | false |  | `bf4a72ab41d8ce1f64f87ac7cf6b9ba9b6b133ae` |
| `memory_os_cpu_pilot_v1.json` | `DRAFT-MEMORY-OS` | pilot | internal_self_reported | true | false | 29 | `eff1073` |
| `memory_os_cpu_pilot_v2.json` | `DRAFT-MEMORY-OS` | pilot | internal_self_reported | true | false | 29 | `82d3456` |
| `relay_atlas_dev_pilot_neutral_v1.json` | `DRAFT-RELAY-ATLAS` | pilot | internal_self_reported | true | false | 216 | `4a22287` |
| `wave5_u1_scaling_geometry_proxy_v1.json` | `U1-INFORMATION-SCALING` | pilot | internal_self_reported | true | false | 6 | `1977229` |
| `wave5_u1_scaling_pilot_v1.json` | `U1-INFORMATION-SCALING` | pilot | internal_self_reported | true | false | 3 | `f016863` |
| `wave5_u1_scaling_reports_proxy_v1.json` | `U1-INFORMATION-SCALING` | pilot | internal_self_reported | true | false | 5 | `8810237` |
| `wave5_u1_scaling_reports_proxy_v2.json` | `U1-INFORMATION-SCALING` | pilot | internal_self_reported | true | false | 11 | `b543f1c` |
| `geometry_probe_neutral_pilot_v1.json` | `U2-GEOMETRY-PROBE` | pilot | internal_self_reported | true | false | 12 | `193d13e` |
| `transport_pilot_neutral_v1.json` | `U3-ANCHOR-FREE-TRANSPORT` | pilot | internal_self_reported | true | false | 180 | `7bae185` |
| `wave5_u4_latent_economy_pilot_v1.json` | `U4-LATENT-ECONOMY` | pilot | internal_self_reported | true | false | 18 | `f016863` |
| `wave5_u4_latent_economy_qwen_pilot_v3.json` | `U4-LATENT-ECONOMY` | pilot | internal_self_reported | true | false | 5 | `a87f462` |
| `wave5_u4_latent_economy_small_model_pilot_v2.json` | `U4-LATENT-ECONOMY` | pilot | internal_self_reported | true | false | 5 | `c58c365` |
| `wave5_u4_latent_economy_text_baseline_v6.json` | `U4-LATENT-ECONOMY` | pilot | internal_self_reported | true | false | 4 | `ce0e720` |
| `wave5_u4_latent_economy_trained_bus_v5.json` | `U4-LATENT-ECONOMY` | pilot | internal_self_reported | true | false | 12 | `a653867` |
| `wave5_u4_latent_economy_yesno_pilot_v4.json` | `U4-LATENT-ECONOMY` | pilot | internal_self_reported | true | false | 4 | `cedc715` |
| `wave5_u5_lifelong_adversarial_pilot_v2.json` | `U5-LIFELONG-MEMORY` | pilot | internal_self_reported | true | false | 23 | `0fcc188` |
| `wave5_u5_lifelong_cpu_pilot_v1.json` | `U5-LIFELONG-MEMORY` | pilot | internal_self_reported | true | false | 20 | `1b8bf6b` |
| `wave5_u5_lifelong_memory_pilot_v1.json` | `U5-LIFELONG-MEMORY` | pilot | internal_self_reported | true | false | 12 | `f016863` |
| `wave5_u6_counterfactual_cpu_pilot_v1.json` | `U6-COUNTERFACTUAL-WORLD-MODEL` | pilot | internal_self_reported | true | false | 9 | `86c9e9f` |
| `wave5_u6_counterfactual_cross_modal_pilot_v1.json` | `U6-COUNTERFACTUAL-WORLD-MODEL` | pilot | internal_self_reported | true | false | 12 | `f016863` |
| `wave5_u6_cpu_vision_video_audit_v2.json` | `U6-COUNTERFACTUAL-WORLD-MODEL` | pilot | internal_self_reported | true | false | 6 | `0a548ae` |
| `wave5_u6_vit_tiny_grid_encoder_v3.json` | `U6-COUNTERFACTUAL-WORLD-MODEL` | pilot | internal_self_reported | true | false | 4 | `8256b75` |
| `wave5_u7_mechanistic_component_layer18_individual_neurons_pilot_v6.json` | `U7-MECHANISTIC-PROBE` | pilot | internal_self_reported | true | false | 35 | `1b73230` |
| `wave5_u7_mechanistic_component_layer18_neurons_pilot_v5.json` | `U7-MECHANISTIC-PROBE` | pilot | internal_self_reported | true | false | 35 | `7374da5` |
| `wave5_u7_mechanistic_component_layer18_pilot_v4.json` | `U7-MECHANISTIC-PROBE` | pilot | internal_self_reported | true | false | 19 | `f3be0d0` |
| `wave5_u7_mechanistic_component_pilot_v3.json` | `U7-MECHANISTIC-PROBE` | pilot | internal_self_reported | true | false | 19 | `b1ced90` |
| `wave5_u7_mechanistic_patching_pilot_v1.json` | `U7-MECHANISTIC-PROBE` | pilot | internal_self_reported | true | false | 16 | `6c9d472` |
| `wave5_u7_mechanistic_patching_pilot_v2.json` | `U7-MECHANISTIC-PROBE` | pilot | internal_self_reported | true | false | 32 | `b7c7b24` |
| `wave5_u7_mechanistic_probe_pilot_v1.json` | `U7-MECHANISTIC-PROBE` | pilot | internal_self_reported | true | false | 4 | `f016863` |
| `wave5_u7_mechanistic_pythia70m_patching_pilot_v8.json` | `U7-MECHANISTIC-PROBE` | pilot | internal_self_reported | true | false | 24 | `663ee0d` |
| `wave5_u7_mechanistic_pythia70m_readout_pilot_v7.json` | `U7-MECHANISTIC-PROBE` | pilot | internal_self_reported | true | false |  | `de8710c` |
| `wave5_u7_mechanistic_sae_qwen_l18_overcomplete_v10.json` | `U7-MECHANISTIC-PROBE` | pilot | internal_self_reported | true | false | 20 | `9c3764e` |
| `wave5_u7_mechanistic_sae_qwen_l18_v9.json` | `U7-MECHANISTIC-PROBE` | pilot | internal_self_reported | true | false | 20 | `679f716` |
| `wave5_u7_mechanistic_sae_qwen_l23_v11.json` | `U7-MECHANISTIC-PROBE` | pilot | internal_self_reported | true | false | 20 | `2333f59` |
| `wave5_u8_privacy_adaptive_sweep_v2.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 6 | `b8bc165` |
| `wave5_u8_privacy_calibration_audit_v6.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 3 | `23fa0de` |
| `wave5_u8_privacy_calibration_expanded_pooling_v19.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 32 | `ad4c730` |
| `wave5_u8_privacy_calibration_multi_validation_v18.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 24 | `62afeea` |
| `wave5_u8_privacy_calibration_nongaussian_v13.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 16 | `295b8c4` |
| `wave5_u8_privacy_calibration_pooled_regime_v17.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 15 | `6aea520` |
| `wave5_u8_privacy_calibration_pooled_selection_v16.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 15 | `b44795e` |
| `wave5_u8_privacy_calibration_robustness_v12.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 16 | `5aa31d0` |
| `wave5_u8_privacy_calibration_strict_selection_v14.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 8 | `2a7e939` |
| `wave5_u8_privacy_contextual_combined_defense_v10.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 9 | `64dda11` |
| `wave5_u8_privacy_contextual_interval_calibration_v11.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 4 | `49e74dd` |
| `wave5_u8_privacy_contextual_pilot_v4.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 4 | `e7ec36f` |
| `wave5_u8_privacy_contextual_pilot_v5.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 5 | `7945097` |
| `wave5_u8_privacy_defense_sweep_v1.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 6 | `76506f3` |
| `wave5_u8_privacy_embedding_calibration_pilot_v7.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 10 | `879aeb5` |
| `wave5_u8_privacy_embedding_combined_defense_v9.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 9 | `380603d` |
| `wave5_u8_privacy_embedding_interval_calibration_v8.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 4 | `527663d` |
| `wave5_u8_privacy_embedding_pilot_v3.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 5 | `1d7df22` |
| `wave5_u8_privacy_embedding_strict_selection_v15.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 2 | `cb62702` |
| `wave5_u8_privacy_frontier_pilot_v1.json` | `U8-PRIVACY-FRONTIER` | pilot | internal_self_reported | true | false | 3 | `f016863` |
| `wave5_u9_latent_distillation_pilot_v1.json` | `U9-LATENT-DISTILLATION` | pilot | internal_self_reported | true | false | 12 | `f016863` |

## Invalid big-bet envelopes

- None.

## Preregistration drafts

| Draft | File | Status |
| :--- | :--- | :--- |
| `DRAFT-ALIEN-TELEPATHY` | `DRAFT-ALIEN-TELEPATHY.md` | pilot_result_present |
| `DRAFT-BENCH-AGENT` | `DRAFT-BENCH-AGENT.md` | pilot_result_present |
| `DRAFT-CROSS-MODAL` | `DRAFT-CROSS-MODAL.md` | draft_only |
| `DRAFT-INFO-THEORY` | `DRAFT-INFO-THEORY.md` | draft_only |
| `DRAFT-LATENT-SAFETY` | `DRAFT-LATENT-SAFETY.md` | pilot_result_present |
| `DRAFT-MEMORY-OS` | `DRAFT-MEMORY-OS.md` | pilot_result_present |
| `DRAFT-NTP-INTEROP` | `DRAFT-NTP-INTEROP.md` | draft_only |
| `DRAFT-RELAY-ATLAS` | `DRAFT-RELAY-ATLAS.md` | pilot_result_present |
| `DRAFT-UNIVERSAL-TRANSLATOR` | `DRAFT-UNIVERSAL-TRANSLATOR.md` | draft_only |

## Limits

Structural consolidation only: validates big-bet result envelopes and maps DRAFT files; does not rerun experiments, verify external reproductions, or create confirmatory claims.
