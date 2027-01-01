from __future__ import annotations

import unittest
from statistics import median

from bench import relay_atlas_prediction as prediction


def _observations(split_by_key: dict[str, str]) -> list[dict]:
    rows = []
    for index, (pair_key, split) in enumerate(sorted(split_by_key.items())):
        src_depth = (index % 7) / 8.0
        dst_depth = ((index * 3) % 9) / 10.0
        for map_index, map_class in enumerate(("raw", "orthogonal")):
            rows.append({
                "pair_key": pair_key,
                "split": split,
                "map_class": map_class,
                "direction": pair_key.split("|", 1)[0],
                "src_depth_frac": src_depth,
                "dst_depth_frac": dst_depth,
                "layer_offset": dst_depth - src_depth,
                "dim_ratio": 1.0 + (index % 3) * 0.25,
                "observed_delta_sym": 0.15 + 0.5 * src_depth + 0.3 * dst_depth + 0.1 * map_index,
            })
    return rows


class TestRelayAtlasPrediction(unittest.TestCase):
    def test_group_split_fit_and_holdout_prediction(self):
        pair_keys = [f"sender-{index}->receiver-{index}|L4->L8" for index in range(32)]
        split = prediction.split_model_pairs(pair_keys)
        self.assertEqual(set(split.values()), {"fit", "holdout"})
        self.assertEqual(len(split), len(pair_keys))
        self.assertEqual(sum(value == "holdout" for value in split.values()), 8)
        self.assertEqual(split, prediction.split_model_pairs(reversed(pair_keys)))

        observations = _observations(split)
        train = [item for item in observations if item["split"] == "fit"]
        heldout = [item for item in observations if item["split"] == "holdout"]
        model = prediction.fit_pair_predictor(train, l2=1e-9)
        self.assertTrue(set(model["train_pair_keys"]).isdisjoint({item["pair_key"] for item in heldout}))
        evaluated = prediction.evaluate_pair_prediction(model, heldout, seeds=(7, 8, 9))
        self.assertEqual(evaluated["metrics"]["n"], len(heldout))
        self.assertTrue({"mae", "constant_baseline_mae", "mae_improvement_vs_constant", "spearman_rho"}.issubset(evaluated["metrics"]))
        self.assertEqual(len(evaluated["bootstrap_by_seed"]), 3)

    def test_rejects_training_on_heldout_or_overlapping_pairs(self):
        keys = [f"s-{index}->r-{index}|L1->L2" for index in range(8)]
        split = prediction.split_model_pairs(keys)
        observations = _observations(split)
        with self.assertRaises(ValueError):
            prediction.fit_pair_predictor(observations)

        train = [item for item in observations if item["split"] == "fit"]
        heldout = [item for item in observations if item["split"] == "holdout"]
        model = prediction.fit_pair_predictor(train)
        heldout[0] = {**heldout[0], "pair_key": train[0]["pair_key"]}
        with self.assertRaises(ValueError):
            prediction.evaluate_pair_prediction(model, heldout, seeds=(1,))

    def test_constant_baseline_is_fit_median_even_when_holdout_labels_change(self):
        rows = _observations({"fit-pair": "fit", "holdout-pair": "holdout"})
        train = [row for row in rows if row["split"] == "fit"]
        heldout = [dict(row, observed_delta_sym=10.0) for row in rows if row["split"] == "holdout"]
        model = prediction.fit_pair_predictor(train)
        expected = median(row["observed_delta_sym"] for row in train)
        for label in (10.0, -10.0):
            changed = [dict(row, observed_delta_sym=label) for row in heldout]
            report = prediction.evaluate_pair_prediction(model, changed, seeds=(1,))
            self.assertEqual(report["constant_baseline"], {"method": "fit_median", "value": expected})
            metrics = report["metrics"]
            self.assertAlmostEqual(metrics["constant_baseline_mae"], abs(label - expected))
            self.assertAlmostEqual(metrics["mae_improvement_vs_constant"], abs(label - expected) - metrics["mae"])
        del model["fit_target_median"]
        with self.assertRaisesRegex(ValueError, "refit"):
            prediction.evaluate_pair_prediction(model, heldout, seeds=(1,))

    def test_bootstrap_resamples_pair_clusters_and_reports_leave_one_out(self):
        keys = [f"source-{index}->target-{index}|L{index}->L{index + 1}" for index in range(8)]
        split = prediction.split_model_pairs(keys)
        observations = _observations(split)
        train = [row for row in observations if row["split"] == "fit"]
        heldout = [row for row in observations if row["split"] == "holdout"]
        report = prediction.evaluate_pair_prediction(
            prediction.fit_pair_predictor(train), heldout, seeds=(17,)
        )
        bootstrap = report["bootstrap_by_seed"][0]
        self.assertEqual(bootstrap["resampling_unit"], "heldout_pair_key")
        self.assertEqual(bootstrap["n_clusters"], report["heldout_pair_count"])
        self.assertEqual(len(report["leave_one_pair_out"]), report["heldout_pair_count"])
        self.assertIn("mae_improvement_vs_constant", bootstrap)

    def test_bootstrap_is_reproducible_and_seed_sensitive(self):
        keys = [f"source-{index}->target-{index}|L{index % 4}->L{index % 6}" for index in range(20)]
        split = prediction.split_model_pairs(keys)
        observations = _observations(split)
        model = prediction.fit_pair_predictor([row for row in observations if row["split"] == "fit"])
        heldout = [row for row in observations if row["split"] == "holdout"]

        first = prediction.evaluate_pair_prediction(model, heldout, seeds=(101, 202))
        repeated = prediction.evaluate_pair_prediction(model, heldout, seeds=(101, 202))
        different = prediction.evaluate_pair_prediction(model, heldout, seeds=(102, 203))

        self.assertEqual(first, repeated)
        self.assertNotEqual(first["bootstrap_by_seed"], different["bootstrap_by_seed"])

    def test_split_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            prediction.split_model_pairs(["only-one"])
        with self.assertRaises(ValueError):
            prediction.split_model_pairs(["a", "a"])
        with self.assertRaises(ValueError):
            prediction.split_model_pairs(["a", "b"], holdout_fraction=0)


if __name__ == "__main__":
    unittest.main()
