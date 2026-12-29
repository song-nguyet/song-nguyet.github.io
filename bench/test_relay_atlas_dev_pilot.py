#!/usr/bin/env python3
"""Tests for the real-model-neutral Relay Atlas development pilot builder."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bench import build_relay_atlas_dev_pilot as builder
from bench import relay_atlas_core as core


class TestAtlasPilotBuilder(unittest.TestCase):
    def test_build_payload_writes_npz_cells_and_runs_atlas(self):
        rng = np.random.default_rng(0)
        src_fit = rng.normal(size=(12, 4)).astype(np.float32)
        src_val = rng.normal(size=(4, 4)).astype(np.float32)
        tgt_fit = src_fit @ rng.normal(size=(4, 3)).astype(np.float32)
        tgt_val = src_val @ rng.normal(size=(4, 3)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            payload = builder.build_payload(
                [
                    {
                        "pair_key": "sender_to_receiver",
                        "pair_id": "sender->receiver",
                        "direction": "sender_to_receiver",
                        "sender": {"id": "sender", "revision": "rev-s", "hidden_dim": 4, "layers": 2},
                        "receiver": {"id": "receiver", "revision": "rev-r", "hidden_dim": 3, "layers": 2},
                        "cells": [
                            {
                                "src_layer": 1,
                                "dst_layer": 2,
                                "fit_source": src_fit,
                                "fit_target": tgt_fit,
                                "val_source": src_val,
                                "val_target": tgt_val,
                            }
                        ],
                    }
                ],
                split_id="test-atlas-dev",
                source_commit="abcdef1",
                model_manifest=[{"id": "sender", "revision": "rev-s"}],
                seeds=[0],
                map_classes=["raw", "orthogonal"],
                ridge_grid=[0.1, 1.0],
                out_dir=out_dir,
            )
            self.assertEqual(payload["schema"], core.ATLAS_INPUT_SCHEMA)
            cell = payload["pairs"][0]["cells"][0]
            self.assertEqual(cell["arrays_npz"], "cells/sender_to_receiver_l1_to_l2.npz")
            arr_path = out_dir / cell["arrays_npz"]
            self.assertTrue(arr_path.is_file())
            with np.load(arr_path, allow_pickle=False) as z:
                self.assertEqual(
                    sorted(z.files),
                    ["fit_source", "fit_target", "val_source", "val_target"],
                )
                np.testing.assert_allclose(z["fit_source"], src_fit)
            report = core.run_atlas_sweep(payload, base_dir=out_dir)
            self.assertEqual(report["study_id"], "DRAFT-RELAY-ATLAS")
            self.assertEqual(report["metrics"]["row_count"], 2)
            self.assertTrue(report["development_only"])
            self.assertFalse(report["confirmatory_claim"])
            # Payload JSON must itself be JSON-serializable (no numpy arrays left inline).
            json.dumps(payload)

    def test_build_payload_rejects_bad_dimensions(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                builder.build_payload(
                    [
                        {
                            "pair_key": "bad",
                            "pair_id": "bad",
                            "direction": "x",
                            "sender": {"id": "sender", "revision": "rev-s", "hidden_dim": 5, "layers": 2},
                            "receiver": {"id": "receiver", "revision": "rev-r", "hidden_dim": 3, "layers": 2},
                            "cells": [
                                {
                                    "src_layer": 1,
                                    "dst_layer": 2,
                                    "fit_source": np.zeros((6, 4)),
                                    "fit_target": np.zeros((6, 3)),
                                    "val_source": np.zeros((2, 4)),
                                    "val_target": np.zeros((2, 3)),
                                }
                            ],
                        }
                    ],
                    split_id="bad",
                    source_commit="abcdef1",
                    model_manifest=[{"id": "sender"}],
                    seeds=[0],
                    map_classes=["raw"],
                    ridge_grid=[0.1],
                    out_dir=Path(td),
                )

    def test_build_payload_rejects_path_traversal_pair_key(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "run"
            with self.assertRaises(ValueError):
                builder.build_payload(
                    [
                        {
                            "pair_key": "../outside",
                            "pair_id": "bad-path",
                            "direction": "x",
                            "sender": {"id": "sender", "revision": "rev-s", "hidden_dim": 2, "layers": 2},
                            "receiver": {"id": "receiver", "revision": "rev-r", "hidden_dim": 2, "layers": 2},
                            "cells": [
                                {
                                    "src_layer": 1,
                                    "dst_layer": 2,
                                    "fit_source": np.ones((4, 2)),
                                    "fit_target": np.ones((4, 2)),
                                    "val_source": np.ones((2, 2)),
                                    "val_target": np.ones((2, 2)),
                                }
                            ],
                        }
                    ],
                    split_id="bad-path",
                    source_commit="abcdef1",
                    model_manifest=[{"id": "sender"}],
                    seeds=[0],
                    map_classes=["raw"],
                    ridge_grid=[0.1],
                    out_dir=out_dir,
                )
            self.assertFalse((Path(td) / "outside_l1_to_l2.npz").exists())

    def test_select_ridge_mult_uses_only_fit_inner_split(self):
        rng = np.random.default_rng(4)
        src = rng.normal(size=(40, 4))
        tgt = src @ rng.normal(size=(4, 3)) + 0.01 * rng.normal(size=(40, 3))
        chosen = builder.select_ridge_mult(src, tgt, ridge_grid=(0.01, 0.1, 1.0), inner_fraction=0.25)
        self.assertIn(chosen, (0.01, 0.1, 1.0))
        self.assertEqual(chosen, builder.select_ridge_mult(src, tgt, ridge_grid=(0.01, 0.1, 1.0), inner_fraction=0.25))
        with self.assertRaises(ValueError):
            builder.select_ridge_mult(src[:3], tgt[:3], ridge_grid=(0.1,), inner_fraction=0.5)

    def test_build_payload_emits_fixed_ridge_mult(self):
        rng = np.random.default_rng(5)
        src_fit = rng.normal(size=(12, 4)).astype(np.float32)
        src_val = rng.normal(size=(4, 4)).astype(np.float32)
        tgt_fit = src_fit @ rng.normal(size=(4, 3)).astype(np.float32)
        tgt_val = src_val @ rng.normal(size=(4, 3)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            payload = builder.build_payload(
                [
                    {
                        "pair_key": "s_to_r",
                        "pair_id": "s->r",
                        "direction": "s_to_r",
                        "sender": {"id": "s", "revision": "rs", "hidden_dim": 4, "layers": 2},
                        "receiver": {"id": "r", "revision": "rr", "hidden_dim": 3, "layers": 2},
                        "cells": [
                            {
                                "src_layer": 1,
                                "dst_layer": 2,
                                "ridge_mult": 0.5,
                                "fit_source": src_fit,
                                "fit_target": tgt_fit,
                                "val_source": src_val,
                                "val_target": tgt_val,
                            }
                        ],
                    }
                ],
                split_id="ridge-fixed",
                source_commit="abcdef1",
                model_manifest=[{"id": "s"}],
                seeds=[0],
                map_classes=["ridge"],
                ridge_grid=[0.1, 1.0],
                out_dir=out_dir,
            )
            cell = payload["pairs"][0]["cells"][0]
            self.assertEqual(cell["ridge_mult"], 0.5)
            report = core.run_atlas_sweep(payload, base_dir=out_dir)
            row = report["metrics"]["rows"][0]
            self.assertEqual(row["map_fit"]["ridge_mult"], 0.5)


if __name__ == "__main__":
    unittest.main()
