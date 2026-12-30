#!/usr/bin/env python3
"""Model-free tests for DRAFT-UNIVERSAL-TRANSLATOR measurement."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bench import translator_measure as measure

QWEN = "Qwen/Qwen2.5-0.5B"
SMOLLM = "HuggingFaceTB/SmolLM2-135M"


class FakeTranslatorModel:
    def __init__(self, model_id: str, hidden_dim: int, *, vocab_size: int = 32, num_layers: int = 30):
        self.id = model_id
        self.revision = f"{model_id}-rev"
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        self._words: dict[str, int] = {}
        self.logprob_calls = 0
        self.boundary_calls = 0

    def token_id(self, word: str) -> int:
        if word not in self._words:
            self._words[word] = len(self._words) % self.vocab_size
        return self._words[word]

    def boundary(self, text: str, layer: int) -> np.ndarray:
        self.boundary_calls += 1
        text = str(text)
        count = max(8, 5 + len(text) % 5)
        rows = []
        for index in range(count):
            digest = hashlib.sha256(f"{self.id}|{layer}|{index}|{text}".encode("utf-8")).digest()
            base = np.frombuffer(digest[: self.hidden_dim * 4], dtype=np.uint32).astype(np.float64)
            base = np.resize(base, self.hidden_dim)
            rows.append(np.sin(base * 0.001 + index * 0.13 + layer * 0.07).astype(np.float32))
        return np.stack(rows, axis=0)

    def logprobs_from_boundary(self, boundary, layer, prefix_slots=None):
        self.logprob_calls += 1
        hidden = np.asarray(boundary, dtype=np.float64)
        total = float(hidden.sum())
        if prefix_slots is not None:
            slots = np.asarray(prefix_slots, dtype=np.float64)
            if slots.shape != (4, self.hidden_dim) or not np.isfinite(slots).all():
                raise ValueError("bad prefix slots")
            total += float((slots * np.linspace(0.5, 1.5, 4)[:, None]).sum())
        base = np.arange(self.vocab_size, dtype=np.float64) * 0.17
        signal = math.sin(total * 0.31 + layer * 0.19)
        return -(base + 0.4) + signal * (1.0 + 0.03 * np.arange(self.vocab_size))


def _models():
    return {
        QWEN: FakeTranslatorModel(QWEN, 8, num_layers=24),
        SMOLLM: FakeTranslatorModel(SMOLLM, 6, num_layers=30),
    }


def _suite():
    items = []
    for s in range(40, 44):
        scenario = f"sc-{s}"
        items.append({
            "id": f"item-{s}-1", "scenario_id": scenario, "family": "fam", "variant": "1",
            "sender_prompt": f"Sender clue number {s} alpha variant one.",
            "receiver_prompt": f"Receiver question for scenario {s} one?",
            "target": "alpha", "alternate": "beta",
        })
        items.append({
            "id": f"item-{s}-2", "scenario_id": scenario, "family": "fam", "variant": "2",
            "sender_prompt": f"Sender clue number {s} omega variant two.",
            "receiver_prompt": f"Receiver question for scenario {s} two?",
            "target": "beta", "alternate": "alpha",
        })
    return {
        "schema": "neuralese.translator-dev-suite.v1",
        "seed": 7,
        "task_families": ["fam"],
        "answer_sets": {"fam": ["alpha", "beta"]},
        "items": items,
    }


def _neutral_corpus():
    sentences = []
    for split, count in (("fit", 3), ("val", 2)):
        for i in range(count):
            sentences.append({
                "id": f"{split}-{i}",
                "split": split,
                "text": f"Neutral {split} sentence number {i} with words.",
                "aligned_pairs": [[1, 1], [2, 2], [3, 3]],
            })
    return {"corpus_id": "test-neutral", "sentences": sentences}


def _vocab_embeddings(row_count: int = 12):
    rng = np.random.default_rng(11)
    return {
        QWEN: rng.normal(size=(row_count, 8)),
        SMOLLM: rng.normal(size=(row_count, 6)),
    }


class TestTranslatorMeasure(unittest.TestCase):
    def _run(self, **kwargs):
        params = dict(
            seeds=(101, 102),
            source_layers=(1,),
            dest_layers=(2,),
            neutral_corpus=_neutral_corpus(),
            vocab_embeddings=_vocab_embeddings(),
        )
        params.update(kwargs)
        return measure.measure_translator(_suite(), _models(), **params)

    def test_all_regimes_share_items_layers_seeds_endpoints_and_call_counts(self):
        models = _models()
        out = measure.measure_translator(
            _suite(), models,
            seeds=(101, 102), source_layers=(1,), dest_layers=(2,),
            neutral_corpus=_neutral_corpus(), vocab_embeddings=_vocab_embeddings(),
        )
        self.assertEqual(out["schema"], measure.MEASURE_SCHEMA)
        self.assertEqual(len(out["fit_scenarios"]), 2)
        self.assertEqual(len(out["eval_scenarios"]), 2)
        self.assertEqual(len(out["fit_item_ids"]), 4)
        self.assertEqual(len(out["eval_item_ids"]), 4)
        self.assertEqual(out["regimes"], list(measure.REGIMES))
        self.assertEqual(len(out["cells"]), 2 * len(measure.REGIMES))
        eval_items = out["eval_item_ids"]
        eval_pairs = len(out["eval_scenarios"])
        per_seed_queries = len(eval_items) + 2 * eval_pairs
        for cell in out["cells"]:
            self.assertIn(cell["regime"], measure.REGIMES)
            self.assertEqual(cell["item_ids"], eval_items)
            self.assertEqual(cell["seeds"], [101, 102])
            self.assertEqual([row["seed"] for row in cell["per_seed"]], [101, 102])
            self.assertEqual(cell["receiver_queries_per_seed"], per_seed_queries)
            self.assertTrue(all(math.isfinite(row["delta_sym"]) for row in cell["per_seed"]))
            self.assertTrue(math.isfinite(cell["delta_sym"]))
        by_direction: dict[str, list[dict]] = {}
        for cell in out["cells"]:
            by_direction.setdefault(cell["direction"], []).append(cell)
        self.assertEqual(set(by_direction), {f"{SMOLLM}->{QWEN}", f"{QWEN}->{SMOLLM}"})
        for direction, cells in by_direction.items():
            self.assertEqual({c["regime"] for c in cells}, set(measure.REGIMES))
            self.assertEqual(len({(c["src_layer"], c["dst_layer"]) for c in cells}), 1)
            self.assertEqual(len({tuple(c["item_ids"]) for c in cells}), 1)
            self.assertEqual(len({c["receiver_queries_per_seed"] for c in cells}), 1)
            self.assertEqual(len({c["sender_id"] for c in cells}), 1)
            self.assertEqual(len({c["receiver_id"] for c in cells}), 1)
        for control in out["controls"].values():
            self.assertGreater(control["n"], 0)
            self.assertTrue(math.isfinite(control["mean_target_logprob"]))
            self.assertTrue(math.isfinite(control["mean_target_minus_alternate"]))
        # controls contribute (no_sender + text + shuffled) 3*4 calls to each receiver;
        # every regime contributes seeds*(own+swap)=2*(4+4)=16 calls per receiver.
        expected = 3 * len(eval_items) + len(measure.REGIMES) * 2 * per_seed_queries
        self.assertEqual(models[QWEN].logprob_calls, expected)
        self.assertEqual(models[SMOLLM].logprob_calls, expected)

    def test_checkpoint_reuse_skips_receiver_and_boundary_calls(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt"
            first = self._run(checkpoint_dir=ckpt)
            models = _models()
            second = measure.measure_translator(
                _suite(), models,
                seeds=(101, 102), source_layers=(1,), dest_layers=(2,),
                neutral_corpus=_neutral_corpus(), vocab_embeddings=_vocab_embeddings(),
                checkpoint_dir=ckpt,
            )
            self.assertEqual(first["cells"], second["cells"])
            self.assertEqual(first["controls"], second["controls"])
            self.assertEqual(sum(m.logprob_calls for m in models.values()), 0)
            self.assertEqual(sum(m.boundary_calls for m in models.values()), 0)
            state = json.loads((ckpt / "state.json").read_text(encoding="utf-8"))
            state["signature"] = "0" * 64
            (ckpt / "state.json").write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaises(ValueError):
                measure.measure_translator(
                    _suite(), _models(),
                    seeds=(101, 102), source_layers=(1,), dest_layers=(2,),
                    neutral_corpus=_neutral_corpus(), vocab_embeddings=_vocab_embeddings(),
                    checkpoint_dir=ckpt,
                )

    def test_missing_pinned_embedding_raises_before_fit(self):
        with tempfile.TemporaryDirectory() as td:
            models = _models()
            with self.assertRaises(FileNotFoundError):
                measure.measure_translator(
                    _suite(), models,
                    seeds=(1,), source_layers=(1,), dest_layers=(2,),
                    neutral_corpus=_neutral_corpus(),
                    embedding_cache_dir=Path(td), embedding_pins=None,
                )
            self.assertEqual(sum(m.logprob_calls for m in models.values()), 0)
            self.assertEqual(sum(m.boundary_calls for m in models.values()), 0)

    def test_incorrect_pinned_embedding_sha_raises_before_fit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            matched = [[f"w{i}", i, i, i] for i in range(10)]
            (root / "matched3_16384.json").write_text(json.dumps(matched), encoding="utf-8")
            np.save(root / "qwen25_05b_emb_16384.npy", np.zeros((10, 8), dtype=np.float32))
            np.save(root / "smollm2_135m_emb_16384.npy", np.zeros((10, 6), dtype=np.float32))
            pins = {}
            for name in measure.R1_FILES:
                data = (root / name).read_bytes()
                pins[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            pins["qwen25_05b_emb_16384.npy"]["sha256"] = "0" * 64
            models = _models()
            with self.assertRaises(ValueError):
                measure.measure_translator(
                    _suite(), models,
                    seeds=(1,), source_layers=(1,), dest_layers=(2,),
                    neutral_corpus=_neutral_corpus(),
                    embedding_cache_dir=root, embedding_pins=pins,
                )
            self.assertEqual(sum(m.logprob_calls for m in models.values()), 0)
            self.assertEqual(sum(m.boundary_calls for m in models.values()), 0)
            # Wrong size also fails before any fit/model use.
            pins["qwen25_05b_emb_16384.npy"]["size"] += 1
            pins["qwen25_05b_emb_16384.npy"]["sha256"] = hashlib.sha256(
                (root / "qwen25_05b_emb_16384.npy").read_bytes()
            ).hexdigest()
            with self.assertRaises(ValueError):
                measure.measure_translator(
                    _suite(), models,
                    seeds=(1,), source_layers=(1,), dest_layers=(2,),
                    neutral_corpus=_neutral_corpus(),
                    embedding_cache_dir=root, embedding_pins=pins,
                )
            self.assertEqual(models[QWEN].boundary_calls, 0)

    def test_valid_temp_pinned_embeddings_run(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            matched = [[f"w{i}", i, i, i] for i in range(10)]
            (root / "matched3_16384.json").write_text(json.dumps(matched), encoding="utf-8")
            rng = np.random.default_rng(3)
            np.save(root / "qwen25_05b_emb_16384.npy", rng.normal(size=(10, 8)).astype(np.float32))
            np.save(root / "smollm2_135m_emb_16384.npy", rng.normal(size=(10, 6)).astype(np.float32))
            pins = {}
            for name in measure.R1_FILES:
                data = (root / name).read_bytes()
                pins[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            out = measure.measure_translator(
                _suite(), _models(),
                seeds=(1,), source_layers=(1,), dest_layers=(2,),
                neutral_corpus=_neutral_corpus(),
                embedding_cache_dir=root, embedding_pins=pins,
            )
            self.assertEqual(len(out["cells"]), 2 * len(measure.REGIMES))

    def test_bad_target_token_id_raises(self):
        class BadModel(FakeTranslatorModel):
            def token_id(self, word: str) -> int:
                if word == "alpha":
                    return 999
                return super().token_id(word)

        models = _models()
        models[QWEN] = BadModel(QWEN, 8, num_layers=24)
        with self.assertRaises(ValueError):
            measure.measure_translator(
                _suite(), models,
                seeds=(1,), source_layers=(1,), dest_layers=(2,),
                neutral_corpus=_neutral_corpus(), vocab_embeddings=_vocab_embeddings(),
            )

    def test_invalid_suite_and_layers_raise(self):
        with self.assertRaises(ValueError):
            measure.measure_translator(
                {"items": []}, _models(),
                seeds=(1,), source_layers=(1,), dest_layers=(2,),
                neutral_corpus=_neutral_corpus(), vocab_embeddings=_vocab_embeddings(),
            )
        with self.assertRaises(ValueError):
            measure.measure_translator(
                _suite(), _models(),
                seeds=(1,), source_layers=(99,), dest_layers=(2,),
                neutral_corpus=_neutral_corpus(), vocab_embeddings=_vocab_embeddings(),
            )


if __name__ == "__main__":
    unittest.main()
