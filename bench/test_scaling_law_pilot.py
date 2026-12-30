#!/usr/bin/env python3
"""Tests for the U1 scaling-law real-proxy pilot built from geometry-probe rows."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from bench import scaling_law as sl
from bench import scaling_law_pilot as slp
from bench.big_bets.validate_result import validate_result


def _fixture(path: Path, n: int) -> None:
    rows = []
    for i in range(n):
        rho = 0.2 + 0.08 * i
        rows.append({
            "cell_id": f"cell-{i:02d}",
            "features": {"mean_canonical_correlation": rho},
            "outcome": 1.5 * sl.gaussian_mutual_information_bits(rho),
        })
    payload = {"schema_version": "neuralese-big-bet-result-v1", "study_id": "U2-GEOMETRY-PROBE", "metrics": {"rows": rows}}
    path.write_text(json.dumps(payload), encoding="utf-8")


class TestScalingLawPilot(unittest.TestCase):
    def test_builds_valid_proxy_envelope_from_geometry_rows(self):
        with tempfile.TemporaryDirectory() as td:
            report_path = Path(td) / "geometry.json"
            _fixture(report_path, 6)
            report = slp.run_pilot(
                report_path,
                source_commit="abcdef1",
                model_manifest=[{"id": "synthetic-proxy", "revision": "rev-1"}],
                seeds=[7],
            )
            self.assertEqual(report["study_id"], "U1-INFORMATION-SCALING")
            self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
            self.assertEqual(report["metrics"]["row_count"], 3)
            self.assertAlmostEqual(report["metrics"]["fitted_scalar"], 1.5, places=6)
            self.assertTrue(math.isfinite(report["metrics"]["heldout"]["mi_scalar"]["mae"]))
            self.assertTrue(report["development_only"])
            self.assertFalse(report["confirmatory_claim"])
            self.assertEqual(validate_result(report), [])

    def test_rejects_missing_or_too_few_rows(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                slp.run_pilot(Path(td) / "missing.json", source_commit="abcdef1", model_manifest=[{"id": "m"}], seeds=[7])
            report_path = Path(td) / "geometry.json"
            _fixture(report_path, 3)
            with self.assertRaises(ValueError):
                slp.run_pilot(report_path, source_commit="abcdef1", model_manifest=[{"id": "m"}], seeds=[7])


if __name__ == "__main__":
    unittest.main()
