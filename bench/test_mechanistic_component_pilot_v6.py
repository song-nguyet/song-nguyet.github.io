#!/usr/bin/env python3
"""Tests for the U7 layer-18 top-k individual MLP neuron scan (v6 extension)."""
from __future__ import annotations

import unittest

import numpy as np

from bench import mechanistic_component_pilot_v4 as mcp4
from bench.big_bets.validate_result import validate_result
from bench.test_mechanistic_component_pilot_v4 import FakeLayerBackend


class TestMechanisticComponentPilotV6(unittest.TestCase):
    def test_neuron_scan_rows_and_artifacts(self):
        backend = FakeLayerBackend()
        artifacts = [
            "bench/mechanistic_component_pilot_v4.py",
            "bench/results/test_v6.json",
            "bench/MECHANISTIC_PROBE_PILOT_V6.md",
        ]
        report = mcp4.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-layer-backend", "revision": "unit"}],
            seeds=(7,),
            backend=backend,
            layer_index=1,
            train_facts=(("France", "Paris"), ("Japan", "Tokyo")),
            test_facts=(("Italy", "Rome"), ("Spain", "Madrid")),
            neuron_scan_top_k=4,
            artifacts=artifacts,
        )
        self.assertEqual(validate_result(report), [])
        rows = {row["mode"]: row for row in report["metrics"]["rows"]}
        for rank in range(4):
            key = f"mlp_neuron_{rank:02d}"
            self.assertIn(key, rows)
            row = rows[key]
            self.assertEqual(row["component_type"], "mlp_neuron")
            self.assertIsInstance(row["neuron_index"], int)
            self.assertTrue(0 <= row["neuron_index"] < 16)
            self.assertTrue(np.isfinite(row["selection_score"]))
            self.assertTrue(np.isfinite(row["mean_delta_vs_corrupt"]))
        self.assertEqual(report["metrics"]["neuron_scan_top_k"], 4)
        self.assertEqual(len(report["metrics"]["rows"]), 7 + 4)
        self.assertEqual(report["artifacts"], artifacts)
        indices = [rows[f"mlp_neuron_{r:02d}"]["neuron_index"] for r in range(4)]
        self.assertEqual(len(set(indices)), 4)

    def test_neuron_scan_validation(self):
        backend = FakeLayerBackend()
        kwargs = dict(
            source_commit="abcdef1",
            model_manifest=[{"id": "m"}],
            seeds=(7,),
            backend=backend,
            layer_index=1,
            train_facts=(("France", "Paris"), ("Japan", "Tokyo")),
            test_facts=(("Italy", "Rome"), ("Spain", "Madrid")),
        )
        with self.assertRaises(ValueError):
            mcp4.run_pilot(**{**kwargs, "neuron_scan_top_k": 0})
        with self.assertRaises(ValueError):
            mcp4.run_pilot(**{**kwargs, "neuron_scan_top_k": -2})
        with self.assertRaises(ValueError):
            mcp4.run_pilot(**{**kwargs, "neuron_scan_top_k": 99})


if __name__ == "__main__":
    unittest.main()
