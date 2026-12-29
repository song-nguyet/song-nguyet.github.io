"""Synthetic tests for the DRAFT-RELAY-ATLAS development scaffold (no real model data or claims)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bench import relay_atlas_core as core
from bench import run_relay_atlas as runner


def _synthetic_cell(rng: np.random.Generator, ds: int = 4, dt: int = 5, n_fit: int = 36, n_val: int = 18):
    fit_src = rng.normal(size=(n_fit, ds))
    if ds <= dt:
        q, _ = np.linalg.qr(rng.normal(size=(dt, ds)))
        q = q.T
    else:
        q, _ = np.linalg.qr(rng.normal(size=(ds, dt)))
    if ds == dt and np.linalg.det(q) < 0:
        q[:, -1] *= -1.0
    base = fit_src @ q
    fit_tgt = base * 1.25 + rng.normal(scale=0.02, size=(n_fit, dt)) + 0.5
    val_src = rng.normal(size=(n_val, ds))
    val_tgt = (val_src @ q) * 1.25 + rng.normal(scale=0.02, size=(n_val, dt)) + 0.5
    return {
        "fit": {"source": fit_src.tolist(), "target": fit_tgt.tolist()},
        "val": {"source": val_src.tolist(), "target": val_tgt.tolist()},
    }


def _payload():
    rng = np.random.default_rng(20261226)
    return {
        "schema": core.ATLAS_INPUT_SCHEMA,
        "split_id": "relay-atlas-synthetic-dev-v1",
        "source_commit": "abcdef1",
        "model_manifest": [
            {"id": "tiny-src", "revision": "rev-src", "hidden_dim": 4, "layers": 2},
            {"id": "tiny-tgt", "revision": "rev-tgt", "hidden_dim": 5, "layers": 2},
        ],
        "seeds": [7],
        "map_classes": ["raw", "orthogonal", "ridge", "cca", "random_orthogonal", "wrong_direction"],
        "ridge_grid": [0.01, 0.1, 1.0],
        "pairs": [
            {
                "pair_id": "tiny-src->tiny-tgt",
                "direction": "src_to_tgt",
                "sender": {"id": "tiny-src", "revision": "rev-src", "hidden_dim": 4, "layer": 1},
                "receiver": {"id": "tiny-tgt", "revision": "rev-tgt", "hidden_dim": 5, "layer": 1},
                "cells": [
                    {
                        "src_layer": 1,
                        "dst_layer": 1,
                        "observed_delta_sym": {"orthogonal": 0.42, "raw": 0.1},
                        **_synthetic_cell(rng),
                    },
                    {
                        "src_layer": 0,
                        "dst_layer": 1,
                        **_synthetic_cell(rng),
                    },
                ],
            }
        ],
    }


class TestAtlasCore(unittest.TestCase):
    def test_orthogonal_fit_recovers_shared_signal_and_beats_raw(self):
        rng = np.random.default_rng(3)
        src = rng.normal(size=(60, 5))
        q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
        if np.linalg.det(q) < 0:
            q[:, -1] *= -1.0
        val_src = rng.normal(size=(30, 5))
        target = (src @ q) * 1.4 + 0.3
        val_tgt = (val_src @ q) * 1.4 + 0.3
        fit = core.fit_atlas_map("orthogonal", src, target)
        self.assertEqual(fit.matrix.shape, (5, 5))
        metrics = core.evaluate_alignment(val_src, val_tgt, fit)
        self.assertGreater(metrics["r2_centered"], 0.99)
        self.assertGreater(metrics["cosine_centered"], 0.99)
        raw_fit = core.fit_atlas_map("raw", src, target)
        raw_metrics = core.evaluate_alignment(val_src, val_tgt, raw_fit)
        self.assertLess(raw_metrics["cosine_centered"], metrics["cosine_centered"])

    def test_ridge_cca_and_controls_shapes_and_finiteness(self):
        rng = np.random.default_rng(5)
        src = rng.normal(size=(50, 4))
        tgt = (src @ rng.normal(size=(4, 6))).tolist()
        tgt = np.asarray(tgt) + 0.1 * rng.normal(size=(50, 6))
        vs = rng.normal(size=(20, 4))
        vt = np.asarray(vs @ rng.normal(size=(4, 6)))
        for map_class in ("raw", "orthogonal", "ridge", "cca", "random_orthogonal", "wrong_direction"):
            fit = core.fit_atlas_map(
                map_class, src, tgt, val_source=vs, val_target=vt,
                ridge_grid=(0.01, 0.1, 1.0), seed=11,
            )
            self.assertEqual(fit.matrix.shape, (4, 6), map_class)
            self.assertTrue(np.all(np.isfinite(fit.matrix)), map_class)
            out = fit.apply(vs)
            self.assertEqual(out.shape, (20, 6), map_class)
            self.assertTrue(np.all(np.isfinite(out)), map_class)
        r1 = core.fit_atlas_map("random_orthogonal", src, tgt, seed=1)
        r2 = core.fit_atlas_map("random_orthogonal", src, tgt, seed=1)
        r3 = core.fit_atlas_map("random_orthogonal", src, tgt, seed=2)
        np.testing.assert_array_equal(r1.matrix, r2.matrix)
        self.assertFalse(np.array_equal(r1.matrix, r3.matrix))
        with self.assertRaises(ValueError):
            core.fit_atlas_map("not-a-map", src, tgt)

    def test_prediction_metrics(self):
        out = core.evaluate_prediction([1.0, 2.0, 3.0, 4.0], [1.1, 2.0, 2.7, 4.2])
        self.assertEqual(out["n"], 4)
        self.assertAlmostEqual(out["mae"], 0.15, places=5)
        self.assertGreater(out["spearman_rho"], 0.95)
        self.assertGreaterEqual(out["constant_baseline_mae"], 0.0)
        with self.assertRaises(ValueError):
            core.evaluate_prediction([1.0], [1.0])
        with self.assertRaises(ValueError):
            core.evaluate_prediction([1.0, 2.0], [1.0, float("nan")])

    def test_sweep_joins_observed_metrics_and_labels_development_only(self):
        payload = _payload()
        report = core.run_atlas_sweep(payload)
        self.assertEqual(report["schema_version"], core.RESULT_ENVELOPE_SCHEMA)
        self.assertEqual(report["study_id"], "DRAFT-RELAY-ATLAS")
        self.assertEqual(report["status"], "pilot")
        self.assertEqual(report["evidence_class"], "internal_self_reported")
        self.assertEqual(report["source_commit"], "abcdef1")
        self.assertEqual(report["split"]["split_id"], "relay-atlas-synthetic-dev-v1")
        self.assertEqual(len(report["split"]["split_sha256"]), 64)
        self.assertEqual(report["seeds"], [7])
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        rows = report["metrics"]["rows"]
        self.assertEqual(len(rows), 2 * 6)
        orth = [r for r in rows if r["map_class"] == "orthogonal" and r["src_layer"] == 1][0]
        self.assertGreater(orth["alignment"]["cosine_centered"], 0.95)
        self.assertEqual(orth["observed_delta_sym"], 0.42)
        row0 = [r for r in rows if r["map_class"] == "raw" and r["src_layer"] == 1][0]
        self.assertEqual(row0["observed_delta_sym"], 0.1)
        self.assertFalse(orth["label"] == "confirmatory")
        self.assertEqual(orth["label"], "development_exploratory")
        self.assertEqual(orth["seed"], 7)
        self.assertEqual(report["metrics"]["row_count"], len(rows))

    def test_multi_seed_uses_every_seed_and_varies_random_maps(self):
        payload = _payload()
        payload["seeds"] = [7, 8]
        report = core.run_atlas_sweep(payload)
        rows = report["metrics"]["rows"]
        self.assertEqual(len(rows), 2 * 6 * 2)
        self.assertEqual(report["seeds"], [7, 8])
        seeds_seen = {r["seed"] for r in rows}
        self.assertEqual(seeds_seen, {7, 8})
        rand_rows = [r for r in rows if r["map_class"] == "random_orthogonal"]
        self.assertEqual(len(rand_rows), 4)
        by_seed = {r["seed"]: r for r in rand_rows if r["src_layer"] == 1}
        self.assertNotEqual(
            by_seed[7]["alignment"]["cosine_centered"],
            by_seed[8]["alignment"]["cosine_centered"],
        )

    def test_split_hash_binds_arrays_and_rejects_bogus_expected_hash(self):
        payload = _payload()
        report1 = core.run_atlas_sweep(payload)
        # Supplying the correct expected split hash is accepted.
        payload["split_sha256"] = report1["split"]["split_sha256"]
        report_ok = core.run_atlas_sweep(payload)
        self.assertEqual(report_ok["split"]["split_sha256"], report1["split"]["split_sha256"])
        # Supplying a bogus expected split hash is rejected.
        bad = _payload()
        bad["split_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            core.run_atlas_sweep(bad)
        # Changing .npz array contents changes the computed split hash.
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            p = _payload()
            cell = p["pairs"][0]["cells"][0]
            fit_src = np.asarray(cell["fit"]["source"])
            fit_tgt = np.asarray(cell["fit"]["target"])
            val_src = np.asarray(cell["val"]["source"])
            val_tgt = np.asarray(cell["val"]["target"])
            npz_path = td / "block.npz"
            np.savez(npz_path, fit_source=fit_src, fit_target=fit_tgt, val_source=val_src, val_target=val_tgt)
            del cell["fit"], cell["val"]
            cell["arrays_npz"] = "block.npz"
            r_before = core.run_atlas_sweep(p, base_dir=td)
            np.savez(npz_path, fit_source=fit_src + 1.0, fit_target=fit_tgt, val_source=val_src, val_target=val_tgt)
            r_after = core.run_atlas_sweep(p, base_dir=td)
            self.assertNotEqual(r_before["split"]["split_sha256"], r_after["split"]["split_sha256"])
            p["split_sha256"] = r_before["split"]["split_sha256"]
            with self.assertRaises(ValueError):
                core.run_atlas_sweep(p, base_dir=td)

    def test_npz_cell_arrays_supported(self):
        payload = _payload()
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cell = payload["pairs"][0]["cells"][0]
            fit_src = np.asarray(cell["fit"]["source"])
            fit_tgt = np.asarray(cell["fit"]["target"])
            val_src = np.asarray(cell["val"]["source"])
            val_tgt = np.asarray(cell["val"]["target"])
            np.savez(td / "block.npz", fit_source=fit_src, fit_target=fit_tgt, val_source=val_src, val_target=val_tgt)
            del cell["fit"], cell["val"]
            cell["arrays_npz"] = "block.npz"
            report = core.run_atlas_sweep(payload, base_dir=td)
            self.assertEqual(len(report["metrics"]["rows"]), 2 * 6)

    def test_runner_cli_roundtrip(self):
        payload = _payload()
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "input.json"
            out_path = Path(tmp) / "report.json"
            in_path.write_text(json.dumps(payload), encoding="utf-8")
            rc = runner.main(["--input", str(in_path), "--out", str(out_path)])
            self.assertEqual(rc, 0)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(report["study_id"], "DRAFT-RELAY-ATLAS")
            self.assertEqual(len(report["metrics"]["rows"]), 12)

    def test_fixed_cell_ridge_mult_skips_grid_selection(self):
        payload = _payload()
        payload["seeds"] = [7]
        payload["map_classes"] = ["ridge"]
        payload["pairs"][0]["cells"][0]["ridge_mult"] = 0.01
        payload["pairs"][0]["cells"][1]["ridge_mult"] = 1.0
        report = core.run_atlas_sweep(payload)
        rows = report["metrics"]["rows"]
        self.assertEqual(len(rows), 2)
        by_layer = {r["src_layer"]: r for r in rows}
        self.assertEqual(by_layer[1]["map_fit"]["ridge_mult"], 0.01)
        self.assertEqual(by_layer[0]["map_fit"]["ridge_mult"], 1.0)

        bad_payload = _payload()
        bad_payload["pairs"][0]["cells"][0]["ridge_mult"] = 0.0
        with self.assertRaises(ValueError):
            core.run_atlas_sweep(bad_payload)

        bad_payload2 = _payload()
        bad_payload2["pairs"][0]["cells"][0]["ridge_mult"] = True
        with self.assertRaises(ValueError):
            core.run_atlas_sweep(bad_payload2)


if __name__ == "__main__":
    unittest.main()
