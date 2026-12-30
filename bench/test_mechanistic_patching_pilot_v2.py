#!/usr/bin/env python3
"""Tests for the expanded multi-model U7 activation-patching feasibility pilot."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

import numpy as np

from bench import mechanistic_patching_pilot as mpp
from bench import mechanistic_patching_pilot_v2 as mpp2
from bench.big_bets.validate_result import validate_result


class FakePatchingBackend:
    """Deterministic fake backend: clean/corrupt differs in last-token scalar signal."""

    def __init__(self, model_key: str, dim: int = 4) -> None:
        self.model_key = model_key
        self.dim = dim
        facts = list(mpp2.TRAIN_FACTS) + list(mpp2.TEST_FACTS)
        self._capital = {country: capital for country, capital in facts}

    def encode(self, text: str) -> list[int]:
        if text == " yes":
            return [1]
        if text == " no":
            return [0]
        match = re.fullmatch(r"Is the capital of (\w+) (\w+)\? Answer yes or no\.", text)
        if not match:
            raise AssertionError(f"unexpected prompt: {text!r}")
        country, stated = match.groups()
        signal = 1 if self._capital.get(country) == stated else 0
        return [0, signal]

    def capture_states(self, sequences, boundary_layers):
        arr = np.asarray(sequences, dtype=np.int64)
        batch, seq_len = arr.shape
        signal = np.where(arr[:, -1] == 1, 1.0, -1.0)
        out = {}
        for layer in boundary_layers:
            h = np.zeros((batch, seq_len, self.dim), dtype=np.float64)
            if layer == mpp2.MODEL_SPECS[self.model_key]["final_layer"]:
                h[:, -1, 0] = 5.0 * signal
            else:
                h[:, -1, 0] = signal
            out[int(layer)] = h
        return out

    def continue_margin(
        self, boundary_layer: int, hidden_batch: np.ndarray, yes_id: int, no_id: int
    ) -> np.ndarray:
        return np.asarray(hidden_batch, dtype=np.float64)[:, -1, 0]

    def logit_lens_margin(
        self, hidden_batch: np.ndarray, yes_id: int, no_id: int
    ) -> np.ndarray:
        return np.asarray(hidden_batch, dtype=np.float64)[:, -1, 0]


class TestMechanisticPatchingPilotV2(unittest.TestCase):
    def test_expanded_facts_and_model_specs(self):
        self.assertGreaterEqual(len(mpp2.TRAIN_FACTS), 16)
        self.assertEqual(len(mpp2.TEST_FACTS), 12)
        train_countries = {c for c, _ in mpp2.TRAIN_FACTS}
        test_countries = {c for c, _ in mpp2.TEST_FACTS}
        self.assertFalse(train_countries & test_countries)
        all_capitals = [k for _, k in mpp2.TRAIN_FACTS + mpp2.TEST_FACTS]
        self.assertEqual(len(all_capitals), len(set(all_capitals)))
        # At least most v1 held-out facts stay held out, with larger held-out total.
        v1_test = {c for c, _ in mpp.TEST_FACTS}
        self.assertGreaterEqual(len((v1_test - {"Turkey"}) & test_countries), 5)
        allowed_capitals = {k for _, k in mpp2.TRAIN_FACTS + mpp2.TEST_FACTS}
        self.assertEqual(mpp2.pilot_split_payload()["split_id"], mpp2.SPLIT_ID)
        self.assertNotEqual(mpp2.pilot_split_sha256(), mpp.pilot_split_sha256())
        for key, spec in mpp2.MODEL_SPECS.items():
            self.assertIn(key, {"qwen25-05b", "smollm2-135m"})
            self.assertTrue(spec["layers"])
            self.assertLess(max(spec["layers"]), spec["final_layer"])
            self.assertGreaterEqual(spec["layers"][0], 1)
        self.assertEqual(mpp2.MODEL_SPECS["qwen25-05b"]["final_layer"], 24)
        self.assertEqual(mpp2.MODEL_SPECS["smollm2-135m"]["final_layer"], 30)
        self.assertEqual(allowed_capitals, {k for _, k in mpp2.TRAIN_FACTS + mpp2.TEST_FACTS})

    def test_analyze_patching_supports_non_qwen_final_layer(self):
        n_prompts, seq_len, dim = 8, 2, 3
        states = {}
        for layer in (8, 15, 30):
            arr = np.zeros((n_prompts, seq_len, dim), dtype=np.float64)
            if layer == 30:
                arr[:, -1, 0] = [5.0, 5.0, -5.0, -5.0, 5.0, 5.0, -5.0, -5.0]
            else:
                arr[:, -1, 0] = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0]
            states[layer] = arr

        def fake_continue(layer, hidden):
            return hidden[:, -1, 0]

        metrics = mpp.analyze_patching(
            states,
            train_clean_indices=[0, 1],
            train_corrupt_indices=[2, 3],
            test_clean_indices=[4, 5],
            test_corrupt_indices=[6, 7],
            test_pair_ids=["a", "b"],
            continue_margin=fake_continue,
            layers=(8, 15),
            seeds=(7,),
            final_layer=30,
        )
        rows = {(r["layer"], r["mode"]): r for r in metrics["rows"]}
        self.assertAlmostEqual(rows[(8, "probe_direction_patch")]["mean_margin"], 1.0)
        self.assertAlmostEqual(rows[(8, "no_patch")]["mean_margin"], -5.0)

    def test_run_pilot_multi_model_envelope_and_summary(self):
        report = mpp2.run_pilot(
            source_commit="abcdef1",
            seeds=(7,),
            model_keys=("qwen25-05b", "smollm2-135m"),
            backend_factory=lambda key: FakePatchingBackend(key),
            artifacts=["bench/mechanistic_patching_pilot_v2.py"],
        )
        metrics = report["metrics"]
        self.assertEqual(metrics["row_count"], 32)
        self.assertEqual(set(metrics["models"]), {"qwen25-05b", "smollm2-135m"})
        self.assertEqual(len(report["model_manifest"]), 2)
        self.assertEqual(report["split"]["split_id"], mpp2.SPLIT_ID)
        self.assertEqual(report["split"]["split_sha256"], mpp2.pilot_split_sha256())
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        summary = metrics["summary_by_model_layer"]
        for key in ("qwen25-05b", "smollm2-135m"):
            spec = mpp2.MODEL_SPECS[key]
            self.assertEqual(set(summary[key]), {str(layer) for layer in spec["layers"]})
            for layer_summary in summary[key].values():
                self.assertAlmostEqual(layer_summary["probe_direction_delta"], 6.0)
                self.assertAlmostEqual(layer_summary["full_delta"], 6.0)
                self.assertLess(
                    abs(layer_summary["random_direction_delta"]),
                    abs(layer_summary["probe_direction_delta"]),
                )
                self.assertAlmostEqual(layer_summary["no_patch_delta"], 0.0)
                self.assertAlmostEqual(layer_summary["probe_test_accuracy"], 1.0)
        self.assertEqual(validate_result(report), [])

    def test_summary_helper_handles_missing_probe(self):
        rows = [
            {"layer": 8, "mode": "full_patch", "mean_delta_vs_corrupt": 0.25},
            {"layer": 8, "mode": "probe_direction_patch", "mean_delta_vs_corrupt": 0.20},
            {"layer": 8, "mode": "random_direction_patch", "mean_delta_vs_corrupt": 0.01},
            {"layer": 8, "mode": "no_patch", "mean_delta_vs_corrupt": 0.0},
        ]
        out = mpp2.summarize_model_layer(
            rows,
            probe_by_layer={"8": {"test_accuracy": 0.75, "train_accuracy": 0.9}},
            layers=(8,),
            reference={"mean_margin_gap": 0.5},
            logit_lens_by_layer={"8": {"clean_mean_margin": 1.2, "corrupt_mean_margin": 0.4}},
        )
        self.assertAlmostEqual(out["8"]["full_delta"], 0.25)
        self.assertAlmostEqual(out["8"]["probe_direction_delta"], 0.20)
        self.assertAlmostEqual(out["8"]["random_direction_delta"], 0.01)
        self.assertAlmostEqual(out["8"]["full_delta_over_gap"], 0.5)
        self.assertAlmostEqual(out["8"]["probe_direction_delta_over_gap"], 0.4)
        self.assertEqual(out["8"]["probe_test_accuracy"], 0.75)
        self.assertAlmostEqual(
            out["8"]["logit_lens_gap_at_boundary"], 0.8
        )

    def test_real_tokenizers_if_cached(self):
        import os
        import sys

        tmp = Path(os.environ.get("TMPDIR") or "/data/user/0/ai.antigem/files/usr/tmp")
        qdir = tmp / "qwen25_05b_safetensors_cache"
        sdir = tmp / "smollm2_safetensors_cache"
        jko = Path(__file__).resolve().parents[2] / "jko-neuralese" / "python"
        if not (
            jko.is_dir()
            and (qdir / "tokenizer.json").is_file()
            and (sdir / "tokenizer.json").is_file()
        ):
            self.skipTest("cached tokenizers or sibling jko-neuralese unavailable")
        if str(jko) not in sys.path:
            sys.path.insert(0, str(jko))
        from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # type: ignore

        for key, tdir in (("qwen25-05b", qdir), ("smollm2-135m", sdir)):
            tok = ExactBPETokenizer(str(tdir / "tokenizer.json"))
            self.assertEqual(len(tok.encode(" yes")), 1)
            self.assertEqual(len(tok.encode(" no")), 1)
            lengths = set()
            for country, capital in mpp2.TRAIN_FACTS + mpp2.TEST_FACTS:
                prompt = mpp2.build_prompt(country, capital)
                ids = tok.encode(prompt)
                lengths.add(len(ids))
                self.assertEqual(len(tok.encode(" " + capital)), 1)
            self.assertEqual(lengths, {12}, msg=key)


if __name__ == "__main__":
    unittest.main()
