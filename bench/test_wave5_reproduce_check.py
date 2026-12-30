#!/usr/bin/env python3
"""Tests for the Wave-5 synthetic pilot reproduction self-check."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from bench import wave5_reproduce_check as wrc


class TestWave5ReproduceCheck(unittest.TestCase):
    def test_committed_synthetic_envelopes_match_regeneration(self):
        bench_dir = Path(__file__).resolve().parent
        report = wrc.check_reproduction(bench_dir / "results", source_commit="f016863", seeds=[7])
        self.assertEqual(report["checked"], 7)
        self.assertEqual(report["mismatched"], [])
        self.assertEqual(len(report["matched"]), 7)
        self.assertTrue(report["all_matched"])

    def test_tampered_envelope_is_reported(self):
        bench_dir = Path(__file__).resolve().parent
        names = [
            "wave5_u1_scaling_pilot_v1.json",
            "wave5_u4_latent_economy_pilot_v1.json",
            "wave5_u5_lifelong_memory_pilot_v1.json",
            "wave5_u6_counterfactual_cross_modal_pilot_v1.json",
            "wave5_u7_mechanistic_probe_pilot_v1.json",
            "wave5_u8_privacy_frontier_pilot_v1.json",
            "wave5_u9_latent_distillation_pilot_v1.json",
        ]
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            for name in names:
                shutil.copy2(bench_dir / "results" / name, rd / name)
            target = rd / names[0]
            payload = json.loads(target.read_text(encoding="utf-8"))
            payload["metrics"]["fitted_scalar"] = 999.0
            target.write_text(json.dumps(payload), encoding="utf-8")
            report = wrc.check_reproduction(rd, source_commit="f016863", seeds=[7])
            self.assertFalse(report["all_matched"])
            self.assertEqual(report["mismatched"], [names[0]])
            self.assertEqual(len(report["matched"]), 6)


if __name__ == "__main__":
    unittest.main()
