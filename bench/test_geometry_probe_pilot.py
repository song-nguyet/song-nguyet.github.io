#!/usr/bin/env python3
"""Tests for the U2 real-neutral-cells geometry probe runner."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from bench import geometry_probe_pilot as gpp
from bench.big_bets.validate_result import validate_result


def _write_cell(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    fit_src = rng.normal(size=(40, 3))
    val_src = rng.normal(size=(12, 3))
    q = np.eye(3) * 1.3
    fit_tgt = fit_src @ q + 0.1 * rng.normal(size=(40, 3)) + 0.5
    val_tgt = val_src @ q + 0.1 * rng.normal(size=(12, 3)) + 0.5
    np.savez(path, fit_source=fit_src, fit_target=fit_tgt, val_source=val_src, val_target=val_tgt)


class TestGeometryPilotRunner(unittest.TestCase):
    def test_loads_cells_and_emits_valid_envelope(self):
        with tempfile.TemporaryDirectory() as td:
            cells_dir = Path(td) / "cells"
            cells_dir.mkdir()
            for i in range(4):
                _write_cell(cells_dir / f"pair_{i}_l{i}_to_l{i+1}.npz", i)
            cells = gpp.load_cells(cells_dir)
            self.assertEqual(len(cells), 4)
            self.assertEqual(cells[0]["cell_id"], "pair_0_l0_to_l1")
            self.assertIn("outcome", cells[0])
            report = gpp.run_pilot(
                cells_dir,
                split_id="geometry-neutral-dev-v1",
                source_commit="abcdef1",
                model_manifest=[{"id": "synthetic-cell", "revision": "rev-1"}],
                seeds=[7],
            )
            self.assertEqual(report["study_id"], "U2-GEOMETRY-PROBE")
            self.assertEqual(report["metrics"]["row_count"], 4)
            self.assertEqual(report["metrics"]["outcome_key"], "outcome")
            self.assertIn("predictions", report["metrics"])
            self.assertEqual(validate_result(report), [])

    def test_rejects_missing_or_empty_cells_dir(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                gpp.load_cells(Path(td) / "missing")
            with self.assertRaises(ValueError):
                gpp.load_cells(Path(td))


if __name__ == "__main__":
    unittest.main()
