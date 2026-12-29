from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from collections import Counter

import numpy as np

from bench import relay_atlas_core as core
from bench import relay_atlas_measure as measure


class FakeAtlasModel:
    def __init__(self, model_id: str, hidden_dim: int, *, vocab_size: int = 16, bad_target=None, short_prompt=False, bad_dim=False):
        self.id = model_id
        self.revision = f"{model_id}-rev"
        self.hidden_dim = hidden_dim
        self.num_layers = 4
        self.vocab_size = vocab_size
        self.bad_target = bad_target
        self.short_prompt = short_prompt
        self.bad_dim = bad_dim
        self.logprob_calls = 0
        self._words = {}

    def token_id(self, word: str) -> int:
        if word == self.bad_target:
            return self.vocab_size + 7
        if word not in self._words:
            self._words[word] = len(self._words) % self.vocab_size
        return self._words[word]

    def _token_count(self, text: str) -> int:
        if self.short_prompt and text.startswith("SHORT"):
            return 4
        return 6 + (len(text) % 3)

    def _row(self, text: str, index: int, layer: int) -> np.ndarray:
        seed = hashlib.sha256(f"{self.id}|{text}|{index}|{layer}".encode()).digest()
        values = np.frombuffer(seed[: self.hidden_dim * 4], dtype=np.uint32).astype(np.float64)
        width = self.hidden_dim + (1 if self.bad_dim else 0)
        base = np.resize(values, width)
        return np.sin(base * 0.001 + index + layer).astype(np.float32)

    def boundary(self, text: str, layer: int) -> np.ndarray:
        count = self._token_count(text)
        return np.stack([self._row(text, index, layer) for index in range(count)], axis=0)

    def _logprobs(self, boundary, layer, prefix_slots=None):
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

    def logprobs_from_boundary(self, boundary, layer, prefix_slots=None):
        self.logprob_calls += 1
        return self._logprobs(boundary, layer, prefix_slots)


class FakeBatchAtlasModel(FakeAtlasModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_calls = 0
        self.boundaries_batch_calls = 0

    def score_pairs_batch(self, cases):
        self.batch_calls += 1
        pairs = []
        for boundary, layer, prefix_slots, target_id, alternate_id in cases:
            logprobs = self._logprobs(boundary, layer, prefix_slots)
            pairs.append((float(logprobs[target_id]), float(logprobs[alternate_id])))
        return pairs

    def boundaries_batch(self, texts, layers):
        self.boundaries_batch_calls += 1
        return [
            {int(layer): self.boundary(str(text), int(layer)) for layer in layers}
            for text in texts
        ]


def _suite(*, short_prompt: bool = False, bad_target: str | None = None):
    first_sender = "SHORT clue for first item" if short_prompt else "First clue sentence with enough words."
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
                "sender_prompt": first_sender,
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
        "_bad_target": bad_target,
    }


def _models(**kwargs):
    bad_target = kwargs.get("bad_target")
    short_prompt = bool(kwargs.get("short_prompt"))
    return {
        "fake/A": FakeAtlasModel("fake/A", 8, bad_target=bad_target, short_prompt=short_prompt),
        "fake/B": FakeAtlasModel("fake/B", 6, bad_target=bad_target, short_prompt=short_prompt),
    }


class TestRelayAtlasMeasure(unittest.TestCase):
    def test_measure_pilot_emits_payload_cells_and_controls(self):
        suite = _suite()
        models = _models()
        out = measure.measure_pilot(
            suite,
            models,
            seeds=(20261227, 20261228),
            source_layers=(1,),
            dest_layers=(2,),
            map_classes=("orthogonal", "random_orthogonal"),
        )

        self.assertEqual(out["payload"]["schema"], core.ATLAS_INPUT_SCHEMA)
        self.assertEqual(len(out["payload"]["pairs"]), 2)
        self.assertEqual(len(out["payload"]["pairs"][0]["cells"]), 1)
        cell = out["payload"]["pairs"][0]["cells"][0]
        self.assertEqual(cell["observed_delta_sym"].keys(), {"orthogonal", "random_orthogonal"})
        self.assertTrue(all(math.isfinite(v) for v in cell["observed_delta_sym"].values()))
        self.assertTrue({"text", "no_sender", "shuffled_sender", "random_map"} <= set(out["controls"]))
        for control in out["controls"].values():
            self.assertTrue(math.isfinite(control["mean_target_logprob"]))
            self.assertTrue(math.isfinite(control["mean_target_minus_alternate"]))
            self.assertGreater(control["n"], 0)

        sweep = core.run_atlas_sweep(out["payload"])
        self.assertEqual(sweep["metrics"]["row_count"], 2 * 1 * 2 * 2)

    def test_invalid_target_token_raises_value_error(self):
        suite = _suite()
        suite["items"][0]["target"] = "not-in-vocabulary"
        models = _models(bad_target="not-in-vocabulary")
        with self.assertRaises(ValueError):
            measure.measure_pilot(
                suite, models, seeds=(1,), source_layers=(1,), dest_layers=(2,),
                map_classes=("orthogonal",),
            )

    def test_short_prompt_raises_value_error(self):
        suite = _suite(short_prompt=True)
        with self.assertRaises(ValueError):
            measure.measure_pilot(
                suite, _models(short_prompt=True), seeds=(1,), source_layers=(1,), dest_layers=(2,),
                map_classes=("orthogonal",),
            )

    def test_mismatched_boundary_dimension_raises_value_error(self):
        models = _models()
        models["fake/A"].bad_dim = True
        with self.assertRaises(ValueError):
            measure.measure_pilot(
                _suite(), models, seeds=(1,), source_layers=(1,), dest_layers=(2,),
                map_classes=("orthogonal",),
            )

    def test_context_caches_only_scored_pair_values(self):
        model = FakeAtlasModel("fake/A", 8)
        ctx = measure._Context({"fake/A": model})
        item = _suite()["items"][0]
        target = model.token_id(item["target"])
        alternate = model.token_id(item["alternate"])
        first = ctx.scored_pair(model, item, 2, None, target, alternate)
        second = ctx.scored_pair(model, item, 2, None, target, alternate)
        self.assertEqual(first, second)
        self.assertEqual(model.logprob_calls, 1)
        self.assertEqual(len(ctx._scores), 1)
        cached = next(iter(ctx._scores.values()))
        self.assertIsInstance(cached, tuple)
        self.assertEqual(len(cached), 2)

    def test_identical_matrices_reuse_cached_receiver_evaluations(self):
        suite = _suite()
        one = _models()
        out_one = measure.measure_pilot(
            suite, one, seeds=(101,), source_layers=(1,), dest_layers=(2,),
            map_classes=("orthogonal",),
        )
        calls_one = sum(model.logprob_calls for model in one.values())

        two = _models()
        out_two = measure.measure_pilot(
            suite, two, seeds=(101, 102), source_layers=(1,), dest_layers=(2,),
            map_classes=("orthogonal",),
        )
        calls_two = sum(model.logprob_calls for model in two.values())

        self.assertEqual(calls_two, calls_one)
        self.assertEqual(
            out_one["payload"]["pairs"][0]["cells"][0]["observed_delta_sym"],
            out_two["payload"]["pairs"][0]["cells"][0]["observed_delta_sym"],
        )

    def test_batched_models_reproduce_single_call_measurements(self):
        suite = _suite()
        singles = _models()
        batch_models = {
            "fake/A": FakeBatchAtlasModel("fake/A", 8),
            "fake/B": FakeBatchAtlasModel("fake/B", 6),
        }
        kwargs = dict(
            seeds=(20261227, 20261228),
            source_layers=(1,),
            dest_layers=(2,),
            map_classes=("orthogonal", "random_orthogonal"),
        )
        single_out = measure.measure_pilot(suite, singles, **kwargs)
        batch_out = measure.measure_pilot(suite, batch_models, **kwargs)

        self.assertEqual(batch_out, single_out)
        self.assertGreater(batch_models["fake/A"].batch_calls, 0)
        self.assertGreater(batch_models["fake/B"].batch_calls, 0)
        self.assertEqual(batch_models["fake/A"].logprob_calls, 0)
        self.assertEqual(batch_models["fake/B"].logprob_calls, 0)
        self.assertGreater(batch_models["fake/A"].boundaries_batch_calls, 0)

    def test_measure_pilot_checkpoint_resumes_without_rescoring(self):
        suite = _suite()
        kwargs = dict(
            seeds=(20261227, 20261228),
            source_layers=(1,),
            dest_layers=(2,),
            map_classes=("orthogonal", "random_orthogonal"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            first_models = _models()
            first = measure.measure_pilot(suite, first_models, checkpoint_dir=tmp, **kwargs)
            second_models = _models()
            second = measure.measure_pilot(suite, second_models, checkpoint_dir=tmp, **kwargs)
            self.assertEqual(second, first)
            self.assertEqual(sum(model.logprob_calls for model in second_models.values()), 0)

    def test_measure_pilot_checkpoint_rejects_mismatched_suite(self):
        kwargs = dict(
            seeds=(20261227,),
            source_layers=(1,),
            dest_layers=(2,),
            map_classes=("orthogonal",),
        )
        with tempfile.TemporaryDirectory() as tmp:
            measure.measure_pilot(_suite(), _models(), checkpoint_dir=tmp, **kwargs)
            changed = _suite()
            changed["seed"] = 8
            with self.assertRaises(ValueError):
                measure.measure_pilot(changed, _models(), checkpoint_dir=tmp, **kwargs)

    def test_context_batch_scores_are_cached_and_reused(self):
        model = FakeBatchAtlasModel("fake/A", 8)
        ctx = measure._Context({"fake/A": model})
        item = _suite()["items"][0]
        target = model.token_id(item["target"])
        alternate = model.token_id(item["alternate"])
        request = {
            "receiver": model,
            "prompt_text": item["receiver_prompt"],
            "item_id": item["id"],
            "dst_layer": 2,
            "prefix_slots": None,
            "target_id": target,
            "alternate_id": alternate,
        }
        first = ctx.score_requests([request])
        second = ctx.score_requests([dict(request), dict(request)])
        self.assertEqual(first, second[:1])
        self.assertEqual(second, first * 2)
        self.assertEqual(model.batch_calls, 1)
        self.assertEqual(model.logprob_calls, 0)
        self.assertEqual(ctx._scores[(model.id, 2, item["id"], "none")], first[0])


if __name__ == "__main__":
    unittest.main()
