from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bench import relay_atlas_core as core
from bench.big_bets.validate_result import validate_result
from bench.run_relay_atlas_pilot import run_pilot


class FakeAtlasModel:
    def __init__(self, model_id: str, hidden_dim: int, *, vocab_size: int = 16):
        self.id = model_id
        self.revision = f"{model_id}-rev"
        self.hidden_dim = hidden_dim
        self.num_layers = 4
        self.vocab_size = vocab_size
        self.logprob_calls = 0
        self._words = {}

    def token_id(self, word: str) -> int:
        if word not in self._words:
            self._words[word] = len(self._words) % self.vocab_size
        return self._words[word]

    def _token_count(self, text: str) -> int:
        return 6 + (len(text) % 3)

    def _row(self, text: str, index: int, layer: int) -> np.ndarray:
        seed = hashlib.sha256(f"{self.id}|{text}|{index}|{layer}".encode()).digest()
        values = np.frombuffer(seed[: self.hidden_dim * 4], dtype=np.uint32).astype(np.float64)
        return np.sin(values * 0.001 + index + layer).astype(np.float32)

    def boundary(self, text: str, layer: int) -> np.ndarray:
        count = self._token_count(text)
        return np.stack([self._row(text, index, layer) for index in range(count)], axis=0)

    def logprobs_from_boundary(self, boundary, layer, prefix_slots=None):
        self.logprob_calls += 1
        h = np.asarray(boundary, dtype=np.float64)
        total = float(h.sum())
        if prefix_slots is not None:
            slots = np.asarray(prefix_slots, dtype=np.float64)
            if slots.shape[0] != 4 or slots.shape[1] != h.shape[1]:
                raise ValueError("bad prefix shape")
            total += float((slots * np.linspace(1.0, 2.0, 4)[:, None]).sum())
        base = np.arange(self.vocab_size, dtype=np.float64) * 0.11
        signal = math.sin(total * 0.37 + layer * 0.29)
        return -(base + 0.5) + signal * (1.0 + 0.05 * np.arange(self.vocab_size))


def _suite():
    return {
        "schema": "neuralese.relay-atlas.dev-suite.v1",
        "seed": 7,
        "evidence_class": "development_exploratory",
        "task_families": ["fam"],
        "alignment": {
            "fit": [{"id": f"a{i}", "text": f"Neutral alignment sentence number {i}."} for i in range(4)],
            "val": [{"id": f"v{i}", "text": f"Validation alignment sentence number {i}."} for i in range(2)],
        },
        "items": [
            {
                "id": "item-1", "scenario_id": "sc-1", "family": "fam", "variant": "1",
                "sender_prompt": "First clue sentence with enough words.",
                "receiver_prompt": "Choose alpha or beta for the first scenario.",
                "target": "alpha", "alternate": "beta",
            },
            {
                "id": "item-2", "scenario_id": "sc-1", "family": "fam", "variant": "2",
                "sender_prompt": "Second clue sentence with enough words.",
                "receiver_prompt": "Choose alpha or beta for the first scenario.",
                "target": "beta", "alternate": "alpha",
            },
            {
                "id": "item-3", "scenario_id": "sc-2", "family": "fam", "variant": "1",
                "sender_prompt": "Third clue sentence with enough words.",
                "receiver_prompt": "Choose gamma or delta for the second scenario.",
                "target": "gamma", "alternate": "delta",
            },
            {
                "id": "item-4", "scenario_id": "sc-2", "family": "fam", "variant": "2",
                "sender_prompt": "Fourth clue sentence with enough words.",
                "receiver_prompt": "Choose gamma or delta for the second scenario.",
                "target": "delta", "alternate": "gamma",
            },
        ],
    }


def _models():
    return {
        "fake/A": FakeAtlasModel("fake/A", 8),
        "fake/B": FakeAtlasModel("fake/B", 6),
    }


def _audit(eligible_ids=("fake/A", "fake/B")):
    return {
        "schema": "neuralese.relay-atlas-resource-audit.v1",
        "eligible": [{"id": model_id} for model_id in eligible_ids],
        "unavailable": [],
        "reserved": [{"id": "EleutherAI/pythia-70m", "reason": "active C50/C51 workstream"}],
        "eligible_count": len(eligible_ids),
    }


class TestRunRelayAtlasPilot(unittest.TestCase):
    def test_run_pilot_builds_schema_valid_development_report(self):
        suite = _suite()
        with tempfile.TemporaryDirectory() as tmp:
            report = run_pilot(
                audit=_audit(),
                suite=suite,
                models=_models(),
                seeds=(101, 102),
                source_commit="abc1234",
                source_layers=(1,),
                dest_layers=(2,),
                map_classes=("orthogonal", "ridge", "random_orthogonal"),
                cache_dir=Path(tmp) / "cache",
            )

        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "DRAFT-RELAY-ATLAS")
        self.assertEqual(report["status"], "pilot")
        self.assertEqual(report["evidence_class"], "internal_self_reported")
        self.assertIs(report["development_only"], True)
        self.assertIs(report["confirmatory_claim"], False)
        self.assertEqual(report["source_commit"], "abc1234")

        rows = report["metrics"]["rows"]
        self.assertTrue(rows)
        self.assertTrue(all(row["label"] == "development_exploratory" for row in rows))
        self.assertTrue(all(math.isfinite(row["observed_delta_sym"]) for row in rows))

        self.assertEqual(validate_result(report), [])
        self.assertIn("pair_prediction", report["metrics"])
        pair_prediction = report["metrics"]["pair_prediction"]
        self.assertEqual(pair_prediction["evaluation"]["metrics"]["n"], 3)
        self.assertEqual(len(pair_prediction["evaluation"]["bootstrap_by_seed"]), 5)
        self.assertIn("controls", report["metrics"])
        self.assertIn("two_family_pilot", report["deviations"])

        suite_sha256 = core.canonical_json_sha256(suite)
        self.assertEqual(report["artifacts"]["suite_sha256"], suite_sha256)
        self.assertIn(suite_sha256, str(report["artifacts"]))

    def test_run_pilot_rejects_audit_with_fewer_than_two_eligible_families(self):
        with self.assertRaises(ValueError):
            run_pilot(
                audit=_audit(eligible_ids=("fake/A",)),
                suite=_suite(),
                models=_models(),
                seeds=(101,),
                source_commit="abc1234",
                source_layers=(1,),
                dest_layers=(2,),
                map_classes=("orthogonal",),
            )

    def test_run_pilot_rejects_empty_audit(self):
        with self.assertRaises(ValueError):
            run_pilot(
                audit=_audit(eligible_ids=()),
                suite=_suite(),
                models=_models(),
                seeds=(101,),
                source_commit="abc1234",
                source_layers=(1,),
                dest_layers=(2,),
                map_classes=("orthogonal",),
            )


if __name__ == "__main__":
    unittest.main()
