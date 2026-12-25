#!/usr/bin/env python3
"""Offline unit tests + cache-gated engine/hook manipulation checks for CAUSAL-RELAY-01."""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"

def _sibling_repo(env_var: str, name: str, url: str) -> Path:
    raw = os.environ.get(env_var)
    repo = Path(raw).expanduser().resolve() if raw else Path(__file__).resolve().parents[2] / name
    if not repo.is_dir():
        raise FileNotFoundError(
            f"Missing sibling repo '{name}' at {repo}. "
            f"Clone {url} or set {env_var}=/path/to/{name}."
        )
    return repo

JKO_PY = _sibling_repo("NEURALESE_JKO_DIR", "jko-neuralese", "https://github.com/song-nguyet/jko-neuralese.git") / "python"
for p in (BENCH_DIR, JKO_PY):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from causal_relay_stats import (  # noqa: E402
    build_cross_family_donors,
    build_within_family_pairs,
    canonical_json_sha256,
    cross_family_single_prompt_contrast,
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
    verify_report_file,
    verify_report_object,
    write_strict_json,
)


def _minimal_valid_report() -> dict:
    eff = {
        "seed_means": [1.0, 1.0, 1.0, 1.0, 1.0],
        "seed_t_ci95": {"mean": 1.0, "std": 0.0, "low": 1.0, "high": 1.0},
        "item_bootstrap_ci95": {"mean": 1.0, "low": 1.0, "high": 1.0, "resamples": 10000, "seed": [20261224, 0]},
        "positive_seeds": 5,
        "threshold_nats": 0.2,
        "criteria": {"threshold_met": True},
    }
    aggs = {
        k: copy.deepcopy(eff)
        for k in (
            "H1_delta_sym", "H2_delta_null", "H3_drop_slot", "H3_spec_diff",
            "H4_r_slot_29", "EXP_cross_family_sym",
        )
    }
    rows31 = [
        {"layer": i, "seed_t_ci95": {"mean": 0.0, "std": 0.0, "low": 0.0, "high": 0.0}, "item_bootstrap_ci95": {"low": 0.0, "high": 0.0}}
        for i in range(31)
    ]
    rows30 = [copy.deepcopy(r) for r in rows31[:30]]
    base = {"top1_pct": 10.0, "top5_pct": 20.0}
    return {
        "schema": "causal-relay-audit/1.0",
        "study_id": "CAUSAL-RELAY-01",
        "generated_at": "2026-12-23T00:00:00Z",
        "runtime_seconds": 10.0,
        "evidence_class": "internal_self_reported",
        "protocol": {"seeds": [4101, 4102, 4103, 4104, 4105]},
        "source_pins": {},
        "environment": {},
        "split": {"split_id": "relay-causal-audit-v1", "canonical_sha256": "0" * 64, "train_count": 64, "heldout_count": 48, "circuit_subset_count": 16},
        "baselines": {
            "B0_direct_0hop_oracle": dict(base),
            "B1_raw_unaligned": dict(base),
            "B2_orth_procrustes_64train": dict(base),
            "B2_orth_procrustes_background": dict(base),
            "B3_text_cot_relay_r384": dict(base),
        },
        "per_seed": [{"seed": s} for s in (4101, 4102, 4103, 4104, 4105)],
        "aggregates": aggs,
        "hypotheses": {h: {"supported": True, "failed_criteria": []} for h in ("H1", "H2", "H3", "H4")},
        "manipulation_checks": {
            "all_passed": True,
            "tolerance": 1e-4,
            "max_abs_logit_diff_no_hook_vs_stock": 0.0,
            "r_slot_0_err": 0.0,
            "r_slot_30_err": 0.0,
            "r_final_0_err": 0.0,
            "r_final_30_err": 0.0,
            "max_abs_logit_diff_full_downstream_ko": 0.0,
        },
        "exploratory_profiles": {
            "R_slot_layers_0_to_30": copy.deepcopy(rows31),
            "R_final_layers_0_to_30": copy.deepcopy(rows31),
            "single_layer_ko_drop_0_to_29": copy.deepcopy(rows30),
        },
        "limitations": ["test"],
        "artifacts": {"command": "python3 bench/run_causal_relay_audit.py"},
        "protocol_deviations": [],
    }


class TestCausalRelayPureFunctions(unittest.TestCase):
    def test_contrasts_and_identities(self) -> None:
        self.assertAlmostEqual(symmetric_swap_contrast(-1.0, -3.0, -0.5, -2.5), 2.0)
        self.assertAlmostEqual(null_slot_contrast(-1.0, -4.0, -3.0, -2.0), 2.0)
        self.assertAlmostEqual(residual_patch_recovery(-1.0, -3.0, -0.5, -2.5), 2.0)
        # Cross-family design-literal contrast uses prompt i for both answer terms.
        self.assertAlmostEqual(cross_family_single_prompt_contrast(-1.0, -3.0, -0.5, -1.5), 1.5)
        # Same-prompt formula equals symmetric swap only when prompts share prefix/suffix;
        # with a different donor prompt the two computed contrasts can differ.
        lit = cross_family_single_prompt_contrast(-1.0, -3.0, -0.5, -1.5)
        two_prompt = symmetric_swap_contrast(-1.0, -3.0, -0.2, -2.0)
        self.assertNotAlmostEqual(lit, two_prompt)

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


class TestStrictJsonAndReportVerifier(unittest.TestCase):
    def test_write_strict_json_rejects_non_finite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            with self.assertRaises(ValueError):
                write_strict_json(p, {"x": float("nan")})
            with self.assertRaises(ValueError):
                write_strict_json(p, {"x": [1.0, float("inf")]})
            self.assertFalse(p.exists())
            sha = write_strict_json(p, {"x": 1.5, "s": "ok"})
            self.assertEqual(len(sha), 64)
            self.assertTrue(p.exists())

    def test_report_verifier_rejects_missing_key_nan_bad_evidence_and_short_profiles(self) -> None:
        good = _minimal_valid_report()
        summary = verify_report_object(good)
        self.assertTrue(summary["verified"])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "report.json"
            write_strict_json(p, good)
            self.assertTrue(verify_report_file(p)["verified"])
            with self.assertRaises(ValueError):
                verify_report_object({k: v for k, v in good.items() if k != "artifacts"})
            bad_ev = copy.deepcopy(good)
            bad_ev["evidence_class"] = "external"
            with self.assertRaises(ValueError):
                verify_report_object(bad_ev)
            bad_nan = copy.deepcopy(good)
            bad_nan["runtime_seconds"] = float("nan")
            with self.assertRaises(ValueError):
                verify_report_object(bad_nan)
            bad_prof = copy.deepcopy(good)
            bad_prof["exploratory_profiles"]["R_slot_layers_0_to_30"].pop()
            with self.assertRaises(ValueError):
                verify_report_object(bad_prof)
            bad_hyp = copy.deepcopy(good)
            bad_hyp["hypotheses"]["H1"]["failed_criteria"] = ["threshold_met"]
            with self.assertRaises(ValueError):
                verify_report_object(bad_hyp)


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


class TestFrozenReportArtifacts(unittest.TestCase):
    def test_report_verifier_on_committed_artifacts(self) -> None:
        rep_path = BENCH_DIR / "causal_relay_audit_report.json"
        if not rep_path.exists():
            self.skipTest("report not generated yet")
        summary = verify_report_file(rep_path, hub_root=HUB_ROOT)
        self.assertTrue(summary["verified"])
        self.assertEqual(summary["split_sha256"], "7296a9ec77ef74109407b5347fa620700feed0ada9d223fbe2b882274f2951c9")


if __name__ == "__main__":
    unittest.main()
