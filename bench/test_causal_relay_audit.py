#!/usr/bin/env python3
"""Offline unit tests + cache-gated engine/hook manipulation checks for CAUSAL-RELAY-01."""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"
JKO_PY = Path("/data/user/0/ai.antigem/files/home/projects/jko-neuralese/python")
for p in (BENCH_DIR, JKO_PY):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from causal_relay_stats import (  # noqa: E402
    build_cross_family_donors,
    build_within_family_pairs,
    canonical_json_sha256,
    derive_stream_rng,
    derive_stream_seed,
    evaluate_decision_rule,
    holm_adjust,
    null_slot_contrast,
    residual_patch_recovery,
    select_circuit_subset_ids,
    sign_flip_pvalue,
    stratified_bootstrap_ci95,
    student_t_ci95,
    symmetric_swap_contrast,
    validate_split_object,
)


class TestCausalRelayPureFunctions(unittest.TestCase):
    def test_contrasts_and_identities(self) -> None:
        self.assertAlmostEqual(symmetric_swap_contrast(-1.0, -3.0, -0.5, -2.5), 2.0)
        self.assertAlmostEqual(null_slot_contrast(-1.0, -4.0, -3.0, -2.0), 2.0)
        self.assertAlmostEqual(residual_patch_recovery(-1.0, -3.0, -0.5, -2.5), 2.0)

    def test_student_t_ci95_df4(self) -> None:
        ci = student_t_ci95([1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertAlmostEqual(ci["mean"], 1.0)
        self.assertAlmostEqual(ci["low"], 1.0)
        self.assertAlmostEqual(ci["high"], 1.0)
        ci2 = student_t_ci95([0.0, 1.0, 2.0, 3.0, 4.0])
        # mean=2, sd=sqrt(2.5)=1.5811388, half=2.7764451*sd/sqrt(5)=1.963243
        self.assertAlmostEqual(ci2["mean"], 2.0, places=5)
        self.assertAlmostEqual(ci2["high"] - ci2["mean"], 1.963243, places=4)

    def test_holm_step_down(self) -> None:
        adj = holm_adjust([0.01, 0.04, 0.03, 0.20])
        self.assertAlmostEqual(adj[0], 0.04)
        self.assertAlmostEqual(adj[2], 0.09)
        self.assertAlmostEqual(adj[1], 0.09)
        self.assertAlmostEqual(adj[3], 0.20)

    def test_rng_streams_deterministic_and_distinct(self) -> None:
        s101 = derive_stream_seed(4101, 101)
        s102 = derive_stream_seed(4101, 102)
        s103 = derive_stream_seed(4101, 103)
        self.assertEqual(s101, derive_stream_seed(4101, 101))
        self.assertEqual(len({s101, s102, s103}), 3)
        a = derive_stream_rng(4101, 102).permutation(20)
        b = derive_stream_rng(4101, 102).permutation(20)
        c = derive_stream_rng(4101, 103).permutation(20)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_bootstrap_and_sign_flip(self) -> None:
        effs = [1.0] * 48
        fams = ["opposite"] * 24 + ["past"] * 12 + ["capital"] * 6 + ["category"] * 6
        bci = stratified_bootstrap_ci95(effs, fams, effect_index=0, n_resamples=500)
        self.assertAlmostEqual(bci["low"], 1.0)
        self.assertAlmostEqual(bci["high"], 1.0)
        sf = sign_flip_pvalue(effs, hypothesis_index=0, n_draws=1000)
        self.assertAlmostEqual(sf["p_value"], 1.0 / 1001.0, places=5)
        dec = evaluate_decision_rule([1.0, 1.0, 1.0, 1.0, 1.0], student_t_ci95([1.0] * 5), bci, 0.20, sf["p_value"])
        self.assertTrue(dec["supported"])
        dec_fail = evaluate_decision_rule([0.1, 0.1, 0.1, 0.1, 0.1], student_t_ci95([0.1] * 5), {"low": 0.1}, 0.20, 0.001)
        self.assertFalse(dec_fail["supported"])
        self.assertIn("threshold_met", dec_fail["failed_criteria"])

    def test_frozen_split_integrity(self) -> None:
        sp_path = BENCH_DIR / "splits" / "relay_causal_audit_v1.json"
        if not sp_path.exists():
            self.skipTest("split not yet frozen")
        split = json.loads(sp_path.read_text(encoding="utf-8"))
        tmp = os.environ.get("TMPDIR", "")
        bank = None
        enc = None
        if tmp and Path(f"{tmp}/cross_family_safetensors_v2/matched3_16384.json").exists():
            matched = json.loads(Path(f"{tmp}/cross_family_safetensors_v2/matched3_16384.json").read_text(encoding="utf-8"))
            bank = {m[0] for m in matched}
        if tmp and Path(f"{tmp}/smollm2_safetensors_cache/tokenizer.json").exists():
            from full_30layer_latent_cot_benchmark import ExactBPETokenizer
            enc = ExactBPETokenizer(f"{tmp}/smollm2_safetensors_cache/tokenizer.json").encode
        validate_split_object(split, bank_words=bank, encode_fn=enc)
        canon = canonical_json_sha256(split)
        sums = (BENCH_DIR / "splits" / "SHA256SUMS").read_text(encoding="utf-8")
        self.assertIn(f"{canon}  relay_causal_audit_v1.json", sums)
        # Verify cross-family cyclic donors map every item inside the next family
        cross = build_cross_family_donors(split["heldout_tasks"])
        self.assertEqual(len(cross), 48)
        self.assertEqual(cross, split["cross_family_exploratory_donors"])
        self.assertEqual(len(build_within_family_pairs(split["heldout_tasks"])), 48)
        self.assertEqual(select_circuit_subset_ids(split["heldout_tasks"], 20261222), split["heldout_circuit_subset_ids"])


class TestCausalRelayHooksOnTrainPrompts(unittest.TestCase):
    def test_engine_hooks_and_identities(self) -> None:
        tmp = os.environ.get("TMPDIR", "")
        model_p = Path(f"{tmp}/smollm2_safetensors_cache/model.safetensors")
        tok_p = Path(f"{tmp}/smollm2_safetensors_cache/tokenizer.json")
        if not (model_p.exists() and tok_p.exists()):
            self.skipTest("pinned SmolLM2 cache missing")
        from full_30layer_latent_cot_benchmark import ExactBPETokenizer, SmolLM2Full30LayerEngine
        from run_causal_relay_audit import forward_hooked, run_manipulation_checks_on_train

        engine = SmolLM2Full30LayerEngine(str(model_p))
        tok = ExactBPETokenizer(str(tok_p))
        sp = json.loads((BENCH_DIR / "splits" / "relay_causal_audit_v1.json").read_text(encoding="utf-8"))
        checks = run_manipulation_checks_on_train(engine, tok, sp["train_tasks"][:2])
        self.assertTrue(checks["all_passed"], checks)


if __name__ == "__main__":
    unittest.main()
