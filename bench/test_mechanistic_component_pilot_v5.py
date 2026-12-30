#!/usr/bin/env python3
"""Tests for the U7 layer-18 MLP neuron-group scan (v5 extension)."""
from __future__ import annotations

import unittest

import numpy as np

from bench import mechanistic_component_pilot_v4 as mcp4
from bench.big_bets.validate_result import validate_result
from bench.test_mechanistic_component_pilot_v4 import FakeLayerBackend


class TestMechanisticComponentPilotV5(unittest.TestCase):
    def test_mlp_group_rows_and_artifact_override(self):
        backend = FakeLayerBackend()
        artifacts = [
            "bench/mechanistic_component_pilot_v4.py",
            "bench/results/test_v5.json",
            "bench/MECHANISTIC_PROBE_PILOT_V5.md",
        ]
        report = mcp4.run_pilot(
            source_commit="abcdef1",
            model_manifest=[{"id": "fake-layer-backend", "revision": "unit"}],
            seeds=(7,),
            backend=backend,
            layer_index=1,
            train_facts=(("France", "Paris"), ("Japan", "Tokyo")),
            test_facts=(("Italy", "Rome"), ("Spain", "Madrid")),
            mlp_group_count=4,
            artifacts=artifacts,
        )
        self.assertEqual(validate_result(report), [])
        rows = {row["mode"]: row for row in report["metrics"]["rows"]}
        for group in range(4):
            key = f"mlp_group_{group:02d}"
            self.assertIn(key, rows)
            self.assertEqual(rows[key]["component_type"], "mlp_group")
            self.assertEqual(rows[key]["group_index"], group)
            self.assertEqual(rows[key]["layer"], 1)
            self.assertTrue(np.isfinite(rows[key]["mean_delta_vs_corrupt"]))
        self.assertEqual(report["metrics"]["mlp_group_count"], 4)
        self.assertEqual(len(report["metrics"]["rows"]), 7 + 4)
        self.assertEqual(report["artifacts"], artifacts)

    def test_mlp_group_validation(self):
        backend = FakeLayerBackend()
        with self.assertRaises(ValueError):
            mcp4.run_pilot(
                source_commit="abcdef1",
                model_manifest=[{"id": "m"}],
                seeds=(7,),
                backend=backend,
                layer_index=1,
                train_facts=(("France", "Paris"), ("Japan", "Tokyo")),
                test_facts=(("Italy", "Rome"), ("Spain", "Madrid")),
                mlp_group_count=0,
            )
        with self.assertRaises(ValueError):
            mcp4.run_pilot(
                source_commit="abcdef1",
                model_manifest=[{"id": "m"}],
                seeds=(7,),
                backend=backend,
                layer_index=1,
                train_facts=(("France", "Paris"), ("Japan", "Tokyo")),
                test_facts=(("Italy", "Rome"), ("Spain", "Madrid")),
                mlp_group_count=-1,
            )


if __name__ == "__main__":
    unittest.main()
