#!/usr/bin/env python3
"""Tests for the U3 real-neutral-cells anchor-free transport pilot runner."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from bench import transport_pilot as tp
from bench.big_bets.validate_result import validate_result


def _write_cell(path: Path, seed: int, ds: int = 5, dt: int = 4) -> None:
    rng = np.random.default_rng(seed)
    fit_src = rng.normal(size=(40, ds))
    val_src = rng.normal(size=(10, ds))
    w = rng.normal(size=(ds, dt))
    fit_tgt = fit_src @ w + 0.2 * rng.normal(size=(40, dt)) + 0.5
    val_tgt = val_src @ w + 0.2 * rng.normal(size=(10, dt)) + 0.5
    np.savez(path, fit_source=fit_src, fit_target=fit_tgt, val_source=val_src, val_target=val_tgt)


class TestTransportPilot(unittest.TestCase):
    def test_loads_cells_and_runs_envelope(self):
        with tempfile.TemporaryDirectory() as td:
            cells_dir = Path(td) / "cells"
            cells_dir.mkdir()
            for i in range(3):
                _write_cell(cells_dir / f"cell_{i}.npz", i)
            cells = tp.load_cells(cells_dir)
            self.assertEqual(len(cells), 3)
            self.assertEqual(cells[0]["cell_id"], "cell_0")
            report = tp.run_pilot(
                cells_dir,
                split_id="transport-synthetic-dev-v1",
                source_commit="abcdef1",
                model_manifest=[{"id": "synthetic-transport", "revision": "rev-1"}],
                seeds=[7],
                max_dim=4,
            )
            self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
            self.assertEqual(report["study_id"], "U3-ANCHOR-FREE-TRANSPORT")
            self.assertTrue(report["development_only"])
            self.assertFalse(report["confirmatory_claim"])
            self.assertEqual(report["metrics"]["row_count"], 3 * len(tp.METHODS) * 1)
            self.assertEqual(set(report["metrics"]["aggregate"]), set(tp.METHODS))
            for row in report["metrics"]["rows"]:
                self.assertTrue(np.isfinite(row["alignment"]["r2_centered"]))
                self.assertTrue(np.isfinite(row["alignment"]["cosine_centered"]))
            self.assertEqual(validate_result(report), [])

    def test_rejects_missing_or_empty_cells_dir(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                tp.load_cells(Path(td) / "missing")
            with self.assertRaises(ValueError):
                tp.load_cells(Path(td))


if __name__ == "__main__":
    unittest.main()
