#!/usr/bin/env python3
"""Unit tests for pair-level exact/directional statistics helpers in causal_relay_stats.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from causal_relay_stats import (  # noqa: E402
    collapse_symmetric_pairs,
    evaluate_decision_rule,
    exact_sign_flip_pvalue,
    holm_adjust,
    null_slot_contrast,
    pair_level_summary,
    residual_patch_recovery,
    sign_flip_pvalue,
    stratified_bootstrap_ci95,
    student_t_ci95,
    symmetric_swap_contrast,
)


class TestPairLevelStats(unittest.TestCase):
    def test_exact_sign_flip_matches_c41_context_anchor_2_of_256(self) -> None:
        # C41 context_anchor (HA00..HA07): 8 symmetric pairs, all 8/8 negative.
        ha_item_vals = [-3.95, -3.95, -4.10, -4.10, -3.60, -3.60, -4.40, -4.40,
                        -3.20, -3.20, -4.55, -4.55, -3.85, -3.85, -4.00, -4.00]
        ha_pair_ids = [f"HA0{i}" for i in range(8) for _ in range(2)]
        pair_vals = collapse_symmetric_pairs(ha_item_vals, ha_pair_ids)
        self.assertEqual(len(pair_vals), 8)

        res_two = exact_sign_flip_pvalue(pair_vals, alternative="two-sided")
        self.assertEqual(res_two["method"], "exact_sign_flip")
        self.assertEqual(res_two["n"], 8)
        self.assertEqual(res_two["n_draws"], 256)
        self.assertEqual(res_two["extreme_draws"], 2)
        self.assertAlmostEqual(res_two["p_value"], 2.0 / 256.0, places=12)
        self.assertAlmostEqual(res_two["p_value"], 0.0078125, places=12)

        res_less = exact_sign_flip_pvalue(pair_vals, alternative="less")
        self.assertEqual(res_less["extreme_draws"], 1)
        self.assertAlmostEqual(res_less["p_value"], 1.0 / 256.0, places=12)

        res_gt = exact_sign_flip_pvalue(pair_vals, alternative="greater")
        self.assertEqual(res_gt["extreme_draws"], 256)
        self.assertAlmostEqual(res_gt["p_value"], 1.0, places=12)

        summary = pair_level_summary(ha_item_vals, ha_pair_ids, alternative="two-sided")
        self.assertEqual(summary["n_items"], 16)
        self.assertEqual(summary["n_pairs"], 8)
        self.assertAlmostEqual(summary["p_value"], 0.0078125, places=12)
        self.assertTrue(summary["direction_negative"])
        self.assertFalse(summary["direction_positive"])
        self.assertIsNone(summary["pair_bootstrap_ci95"])

    def test_exact_sign_flip_edge_cases(self) -> None:
        # All zeros -> every flip matches observed sum 0.0
        z = exact_sign_flip_pvalue([0.0, 0.0, 0.0], alternative="two-sided")
        self.assertEqual(z["n_draws"], 8)
        self.assertEqual(z["extreme_draws"], 8)
        self.assertAlmostEqual(z["p_value"], 1.0, places=12)

        # Tiny scale values (below 1e-12 absolute) must not collapse due to fixed abs tolerance
        tiny = exact_sign_flip_pvalue([1e-15, 1e-15], alternative="two-sided")
        self.assertEqual(tiny["n_draws"], 4)
        self.assertEqual(tiny["extreme_draws"], 2)
        self.assertAlmostEqual(tiny["p_value"], 0.5, places=12)
        tiny_gt = exact_sign_flip_pvalue([1e-15, 1e-15], alternative="greater")
        self.assertEqual(tiny_gt["extreme_draws"], 1)
        self.assertAlmostEqual(tiny_gt["p_value"], 0.25, places=12)

        # n > 16 must raise ValueError
        with self.assertRaises(ValueError):
            exact_sign_flip_pvalue([1.0] * 17)
        with self.assertRaises(ValueError):
            exact_sign_flip_pvalue([])
        with self.assertRaises(ValueError):
            exact_sign_flip_pvalue([1.0, float("nan")])
        with self.assertRaises(ValueError):
            exact_sign_flip_pvalue([1.0, 2.0], alternative="invalid")

    def test_collapse_symmetric_pairs_reduces_64_to_32_and_validates(self) -> None:
        # Interleaved symmetric pairs (n=64 -> n=32) within default tol=1e-9
        base = [float(i + 1) * 0.125 for i in range(32)]
        vals = base + [v + 5e-10 for v in base]
        pair_ids = [f"P{i:02d}" for i in range(32)] + [f"P{i:02d}" for i in range(32)]
        collapsed = collapse_symmetric_pairs(vals, pair_ids)
        self.assertEqual(len(collapsed), 32)
        for got, exp in zip(collapsed, base):
            self.assertAlmostEqual(got, exp, delta=1e-9)

        # Mismatched pair members beyond tolerance must raise ValueError
        bad_vals = list(vals)
        bad_vals[32 + 5] = base[5] + 1e-6
        with self.assertRaises(ValueError) as ctx:
            collapse_symmetric_pairs(bad_vals, pair_ids)
        self.assertIn("P05", str(ctx.exception))

        # Singleton / triplet / length mismatch / non-finite / negative tol
        with self.assertRaises(ValueError):
            collapse_symmetric_pairs([1.0, 1.0, 1.0], ["A", "A", "B"])
        with self.assertRaises(ValueError):
            collapse_symmetric_pairs([1.0, 1.0, 1.0], ["A", "A", "A"])
        with self.assertRaises(ValueError):
            collapse_symmetric_pairs([1.0, 1.0], ["A"])
        with self.assertRaises(ValueError):
            collapse_symmetric_pairs([float("inf"), float("inf")], ["A", "A"])
        with self.assertRaises(ValueError):
            collapse_symmetric_pairs([1.0, 1.0], ["A", "A"], tol=-1e-9)

    def test_directional_greater_blocks_reversed_effects_like_c41_h3(self) -> None:
        # Case 1: exact regime (n_pairs=8, strongly negative like reversed effect)
        neg8_vals = [-0.8, -0.8, -0.6, -0.6, -0.7, -0.7, -0.9, -0.9,
                     -0.5, -0.5, -0.65, -0.65, -0.75, -0.75, -0.85, -0.85]
        neg8_ids = [f"H{i}" for i in range(8) for _ in range(2)]
        res8 = pair_level_summary(neg8_vals, neg8_ids, alternative="greater")
        self.assertGreaterEqual(res8["p_value"], 0.05)
        self.assertAlmostEqual(res8["p_value"], 1.0, places=12)
        self.assertFalse(res8["direction_matches_alternative"])
        self.assertTrue(res8["direction_negative"])

        # Case 2: MC regime (n_items=64 -> n_pairs=32, mean ~ -0.63 like C41 H3_v2_2hop_S_minus_lin_dsym)
        fams_pair = (
            ["neg_polarity"] * 8
            + ["role_binding"] * 8
            + ["update_overwrite"] * 8
            + ["context_anchor"] * 8
        )
        pair_eff = (
            [-0.03] * 8
            + [-2.64] * 8
            + [-0.74] * 8
            + [0.89] * 8
        )
        vals64 = [v for v in pair_eff for _ in range(2)]
        ids64 = [f"P{i:02d}" for i in range(32) for _ in range(2)]
        fams64 = [f for f in fams_pair for _ in range(2)]

        # Two-sided flags reversed effect as p < 0.05 (illustrating the C41 H3 pitfall)
        res_two = pair_level_summary(vals64, ids64, fams=fams64, alternative="two-sided", effect_index=2, n_draws=2000, n_resamples=500)
        self.assertEqual(res_two["n_pairs"], 32)
        self.assertEqual(res_two["sign_flip"]["method"], "mc_sign_flip")
        self.assertLess(res_two["p_value"], 0.05)

        # Directional "greater" prevents reversed effect from reporting p < 0.05
        res_gt = pair_level_summary(vals64, ids64, fams=fams64, alternative="greater", effect_index=2, n_draws=2000, n_resamples=500)
        self.assertEqual(res_gt["n_pairs"], 32)
        self.assertEqual(res_gt["sign_flip"]["method"], "mc_sign_flip")
        self.assertGreater(res_gt["p_value"], 0.95)
        self.assertFalse(res_gt["direction_matches_alternative"])
        self.assertIsNotNone(res_gt["pair_bootstrap_ci95"])
        self.assertLess(res_gt["pair_bootstrap_ci95"]["high"], 0.0)

        # Family mismatch within a pair must raise ValueError
        bad_fams = list(fams64)
        bad_fams[1] = "context_anchor"
        with self.assertRaises(ValueError):
            pair_level_summary(vals64, ids64, fams=bad_fams, alternative="greater", n_draws=100, n_resamples=100)

    def test_pair_level_summary_cr01_family_bootstrap_matches_existing(self) -> None:
        # 24 pairs across CR-01 FAMILY_ORDER should delegate identically to stratified_bootstrap_ci95
        fams_pair = ["opposite"] * 12 + ["past"] * 6 + ["capital"] * 3 + ["category"] * 3
        pair_eff = [1.0 + 0.1 * i for i in range(24)]
        vals48 = [v for v in pair_eff for _ in range(2)]
        ids48 = [f"Q{i:02d}" for i in range(24) for _ in range(2)]
        fams48 = [f for f in fams_pair for _ in range(2)]

        summary = pair_level_summary(vals48, ids48, fams=fams48, alternative="greater", effect_index=1, n_draws=1000, n_resamples=500)
        ref_boot = stratified_bootstrap_ci95(pair_eff, fams_pair, effect_index=1, n_resamples=500)
        self.assertEqual(summary["pair_bootstrap_ci95"], ref_boot)
        self.assertTrue(summary["direction_matches_alternative"])
        self.assertLess(summary["p_value"], 0.05)

    def test_existing_functions_backward_compatible(self) -> None:
        self.assertAlmostEqual(symmetric_swap_contrast(-1.0, -3.0, -0.5, -2.5), 2.0)
        self.assertAlmostEqual(null_slot_contrast(-1.0, -4.0, -3.0, -2.0), 2.0)
        self.assertAlmostEqual(residual_patch_recovery(-1.0, -3.0, -0.5, -2.5), 2.0)
        ci = student_t_ci95([1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertEqual((ci["mean"], ci["low"], ci["high"]), (1.0, 1.0, 1.0))
        adj = holm_adjust([0.01, 0.04, 0.03, 0.20])
        self.assertAlmostEqual(adj[0], 0.04)
        self.assertAlmostEqual(adj[1], 0.09)
        self.assertAlmostEqual(adj[2], 0.09)
        self.assertAlmostEqual(adj[3], 0.20)
        sf = sign_flip_pvalue([1.0] * 16, hypothesis_index=0, n_draws=500)
        self.assertIn("s_obs", sf)
        self.assertIn("extreme_draws", sf)
        self.assertIn("n_draws", sf)
        self.assertIn("p_value", sf)
        self.assertIn("seed", sf)
        self.assertAlmostEqual(sf["p_value"], 1.0 / 501.0, places=6)
        bci = stratified_bootstrap_ci95(
            [1.0] * 48,
            ["opposite"] * 24 + ["past"] * 12 + ["capital"] * 6 + ["category"] * 6,
            effect_index=0,
            n_resamples=200,
        )
        self.assertAlmostEqual(bci["low"], 1.0)
        dec = evaluate_decision_rule([1.0] * 5, ci, bci, 0.2, sf["p_value"])
        self.assertTrue(dec["supported"])


if __name__ == "__main__":
    unittest.main()
