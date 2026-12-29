#!/usr/bin/env python3
"""Tests for the Wave-5 synthetic development pilot artifact runner."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bench import run_wave5_pilots as rw
from bench.big_bets.validate_result import validate_result


class TestWave5PilotRunner(unittest.TestCase):
    def test_writes_valid_envelopes_for_all_remaining_studies(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            written = rw.run_all(out_dir=out_dir, source_commit="abcdef1", seeds=[7])
            expected = {
                "U1-INFORMATION-SCALING",
                "U4-LATENT-ECONOMY",
                "U5-LIFELONG-MEMORY",
                "U6-COUNTERFACTUAL-WORLD-MODEL",
                "U7-MECHANISTIC-PROBE",
                "U8-PRIVACY-FRONTIER",
                "U9-LATENT-DISTILLATION",
            }
            self.assertEqual(set(written), expected)
            self.assertEqual(len(written), 7)
            for study_id, path in written.items():
                self.assertTrue(Path(path).is_file(), study_id)
                import json
                payload = json.loads(Path(path).read_text(encoding="utf-8"))
                self.assertEqual(payload["study_id"], study_id)
                self.assertTrue(payload["development_only"])
                self.assertFalse(payload["confirmatory_claim"])
                self.assertEqual(validate_result(payload), [], study_id)

    def test_rejects_bad_source_commit(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                rw.run_all(out_dir=Path(td), source_commit="not-hex", seeds=[7])


if __name__ == "__main__":
    unittest.main()
