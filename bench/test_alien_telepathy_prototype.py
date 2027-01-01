#!/usr/bin/env python3
"""Synthetic tests for DRAFT-ALIEN-TELEPATHY first-contact mapping prototype."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from bench import alien_telepathy_prototype as at
from bench.big_bets import validate_result


class TestAlienTelepathyPrototype(unittest.TestCase):
    def test_synthetic_species_data_is_deterministic_and_unpaired(self):
        d1 = at._species(7, "anisotropic")
        d2 = at._species(7, "anisotropic")
        for key in d1:
            self.assertTrue((d1[key] == d2[key]).all(), key)
        self.assertEqual(d1["source_fit"].shape, (at.N_FIT, at.DIM))
        self.assertEqual(d1["target_eval"].shape, (at.N_EVAL, at.DIM))
        # source and target fit draws are independently generated (unpaired)
        self.assertFalse((d1["source_fit"] == d1["target_fit"]).all())
        di = at._species(7, "isotropic")
        self.assertFalse((di["source_fit"] == d1["source_fit"]).all())

    def test_pilot_report_valid_and_finite(self):
        r = at.run_pilot(source_commit="abcdef1", seeds=(20261230, 20261231))
        self.assertEqual(validate_result.validate_result(r), [])
        self.assertEqual(r["study_id"], "DRAFT-ALIEN-TELEPATHY")
        self.assertEqual(r["status"], "pilot")
        self.assertEqual(r["evidence_class"], "internal_self_reported")
        self.assertIs(r["development_only"], True)
        self.assertIs(r["confirmatory_claim"], False)
        self.assertEqual(r["metrics"]["row_count"], 4)
        for row in r["metrics"]["rows"]:
            for key in ("gaussian_ot", "identity_control", "random_orthogonal_control"):
                self.assertTrue(math.isfinite(row[key]["cosine_centered"]))
                self.assertTrue(math.isfinite(row[key]["r2_centered"]))
            self.assertEqual(row["label"], "development_exploratory")
        self.assertIn("synthetic_label_free_prototype_only", r["deviations"])
        self.assertIn("no real models", r["limits"])
        for regime in ("anisotropic", "isotropic"):
            summary = r["metrics"]["summary"][regime]
            self.assertLess(summary["mean_cosine"], 0.5, regime)
            self.assertGreater(summary["mean_beacon_cosine"], 0.99, regime)
            self.assertGreater(summary["mean_beacon_r2"], 0.99, regime)
        self.assertTrue(r["metrics"]["hypothesis_target"]["passive_ot_expected_unidentifiable"])
        self.assertTrue(r["metrics"]["hypothesis_target"]["beacon_handshake_expected_identifiable"])


    def test_beacon_sweep_is_deterministic_and_noise_robust(self):
        s1 = at.run_beacon_sweep(seeds=(20261230,))
        s2 = at.run_beacon_sweep(seeds=(20261230,))
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1["rows"]), 2 * len(at.BEACON_SIZES) * len(at.BEACON_NOISE))
        key = "anisotropic|size=8|noise=0.2"
        self.assertIn(key, s1["summary"])
        self.assertGreater(s1["summary"][key]["mean_cosine"], 0.99)
        self.assertEqual(s1["summary"]["anisotropic|size=0|noise=0.0"]["mean_cosine"], 0.0)
        for row in s1["rows"]:
            self.assertTrue(math.isfinite(row["cosine_centered"]))
            self.assertTrue(math.isfinite(row["r2_centered"]))


    def test_spectral_third_moment_passive_method(self):
        sp1 = at.run_spectral_passive(seeds=(20261230, 20261231))
        sp2 = at.run_spectral_passive(seeds=(20261230, 20261231))
        self.assertEqual(sp1, sp2)
        self.assertGreater(sp1["summary"]["mean_cosine"], 0.5)
        self.assertGreater(sp1["summary"]["mean_r2"], 0.0)
        for row in sp1["rows"]:
            self.assertEqual(row["label"], "development_exploratory")
            self.assertTrue(math.isfinite(row["spectral_third_moment"]["cosine_centered"]))


    def test_spectral_sample_noise_sweep(self):
        sw1 = at.run_spectral_sweep(seeds=(20261230,))
        sw2 = at.run_spectral_sweep(seeds=(20261230,))
        self.assertEqual(sw1, sw2)
        self.assertEqual(len(sw1["rows"]), len(at.SPECTRAL_SIZES) * len(at.SPECTRAL_NOISE))
        self.assertGreater(sw1["summary"]["n=128|noise=0.0"]["mean_cosine"], 0.5)
        for row in sw1["rows"]:
            self.assertTrue(math.isfinite(row["cosine_centered"]))
            self.assertTrue(math.isfinite(row["r2_centered"]))

    def test_gate_is_blocked_and_metadata_only(self):
        r = at.run_pilot(source_commit="abcdef1", seeds=(20261230,))
        gate = at.build_gate(report=r)
        self.assertFalse(gate["freeze_ready"])
        self.assertIn("synthetic_prototype_only", gate["blockers"])
        self.assertIn("no_real_model_pair", gate["blockers"])
        self.assertIn("owner_approval_missing", gate["blockers"])
        self.assertTrue(gate["metadata_only"])

    def test_cli_writes_report_and_gate(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "report.json"
            gate = Path(td) / "gate.json"
            self.assertEqual(at.main(["--source-commit", "abcdef1", "--out", str(out), "--gate-out", str(gate)]), 0)
            self.assertEqual(validate_result.validate_result(json.loads(out.read_text())), [])
            self.assertFalse(json.loads(gate.read_text())["freeze_ready"])


if __name__ == "__main__":
    unittest.main()
