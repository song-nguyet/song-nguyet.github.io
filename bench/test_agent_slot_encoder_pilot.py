"""Model-free tests for the Bench-Agent SmolLM2 slot encoder-decoder pilot."""
from __future__ import annotations

import re
import unittest

import numpy as np

from bench import agent_slot_encoder_pilot as pilot
from bench.big_bets import validate_result


class FakeEmbedder:
    hidden_size = 16
    model_id = "fake-fragment-feature-model"
    revision = "test-only"
    runtime = "injected-fake"

    def encode_texts(self, texts):
        rows = []
        for text in texts:
            match = re.search(r"fragment (\d+) contributes value=(\d+)", str(text))
            if not match:
                raise ValueError(f"unexpected fragment text: {text!r}")
            idx, val = int(match.group(1)), int(match.group(2))
            row = [0.0] * self.hidden_size
            row[0] = val / 5.0
            row[1] = (val / 5.0) ** 2
            row[2 + idx] = 1.0
            row[5 + val - 1] = 1.0
            row[10 + idx] = float(idx)
            row[13] = float(val)
            row[14] = float(idx) / 2.0
            row[15] = 1.0
            rows.append(row)
        return np.asarray(rows, dtype=np.float64)


class FakeQwenBackend:
    num_layers = 24
    hidden_size = 4

    def __init__(self):
        self.calls = []

    def encode(self, text):
        return [ord(ch) % 13 + 1 for ch in str(text)]

    def capture_states(self, sequences, layers):
        self.calls.append(([list(seq) for seq in sequences], list(layers)))
        frames = []
        for seq in sequences:
            frames.append([[tok, tok * 2, tok + 1, tok - 1] for tok in seq])
        return {24: np.asarray(frames, dtype=np.float64)}


class FakeQwenFeatureEmbedder(FakeEmbedder):
    model_id = "Qwen/Qwen2.5-0.5B"
    revision = "060db6499f32faf8b98477b0a26969ef7d8b9987"
    runtime = "test-qwen"


class TestSlotEncoderPilot(unittest.TestCase):
    def test_fragment_sum_split_is_deterministic_and_answers_sum(self):
        s1 = pilot.generate_fragment_sum_split(seed=7, items_per_family=12)
        s2 = pilot.generate_fragment_sum_split(seed=7, items_per_family=12)
        s3 = pilot.generate_fragment_sum_split(seed=8, items_per_family=12)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertEqual(s1["split_id"], "bench-agent-fragment-sum-slot-v1-seed7")
        self.assertEqual(len(s1["items"]), 12)
        for item in s1["items"]:
            self.assertEqual(len(item["fragments"]), 3)
            vals = [int(re.search(r"value=(\d+)", frag["text"]).group(1)) for frag in item["fragments"]]
            self.assertEqual(sum(vals), item["answer"])
            self.assertTrue(3 <= item["answer"] <= 15)
        self.assertEqual(len(pilot.split_hash(s1)), 64)

    def test_qwen_embedder_groups_lengths_and_mean_pools_in_order(self):
        backend = FakeQwenBackend()
        embedder = pilot.QwenHiddenEmbedder(backend=backend)
        texts = ["ab", "a", "abc", "xy"]
        got = embedder.encode_texts(texts)
        self.assertEqual(got.shape, (4, 4))
        for i, text in enumerate(texts):
            toks = backend.encode(text)
            want = [
                float(np.mean([t for t in toks])),
                float(np.mean([t * 2 for t in toks])),
                float(np.mean([t + 1 for t in toks])),
                float(np.mean([t - 1 for t in toks])),
            ]
            np.testing.assert_allclose(got[i], want)
        self.assertEqual(embedder.hidden_size, 4)
        self.assertEqual(embedder.model_id, "Qwen/Qwen2.5-0.5B")
        self.assertEqual(embedder.revision, "060db6499f32faf8b98477b0a26969ef7d8b9987")
        # Texts of different lengths must be captured in separate batches.
        self.assertEqual(len(backend.calls), 3)
        self.assertTrue(all(layers == [24] for _, layers in backend.calls))

    def test_qwen_model_deviations_and_manifest_are_selected(self):
        report = pilot.run_pilot(
            source_commit="abcdef1",
            embedder=FakeQwenFeatureEmbedder(),
            train_items=4,
            test_items=4,
            epochs=2,
            seeds=(7,),
        )
        self.assertEqual(validate_result.validate_result(report), [])
        self.assertIn("one_cached_sender_model_qwen25_05b", report["deviations"])
        self.assertNotIn("one_cached_sender_model_smollm2", report["deviations"])
        self.assertEqual(report["model_manifest"][0]["id"], "Qwen/Qwen2.5-0.5B")
        self.assertEqual(report["model_manifest"][0]["hidden_size"], 16)
        self.assertIn("bench/results/bench_agent_slot_encoder_qwen_pilot_v1.json", report["artifacts"])
        self.assertNotIn("bench/results/bench_agent_slot_encoder_pilot_v1.json", report["artifacts"])
        smol = pilot.run_pilot(
            source_commit="abcdef1",
            embedder=FakeEmbedder(),
            train_items=4,
            test_items=4,
            epochs=1,
            seeds=(7,),
        )
        self.assertIn("bench/results/bench_agent_slot_encoder_pilot_v1.json", smol["artifacts"])

    def test_qwen_default_output_and_overwrite_guard(self):
        self.assertEqual(pilot.DEFAULT_QWEN_OUT, pilot.BENCH_DIR / "results" / "bench_agent_slot_encoder_qwen_pilot_v1.json")
        self.assertNotEqual(pilot.DEFAULT_QWEN_OUT, pilot.DEFAULT_OUT)
        before = pilot.DEFAULT_OUT.read_bytes()
        rc = pilot.main([
            "--sender-model", "qwen",
            "--source-commit", "abcdef1",
            "--out", str(pilot.DEFAULT_OUT),
        ])
        self.assertEqual(rc, 2)
        self.assertEqual(pilot.DEFAULT_OUT.read_bytes(), before)

    def test_train_and_test_id_sets_are_disjoint(self):
        train = pilot.generate_fragment_sum_split(seed=20261230, items_per_family=12)
        test = pilot.generate_fragment_sum_split(seed=20270101, items_per_family=12)
        train_item_ids = {item["id"] for item in train["items"]}
        test_item_ids = {item["id"] for item in test["items"]}
        train_frag_ids = {frag["id"] for item in train["items"] for frag in item["fragments"]}
        test_frag_ids = {frag["id"] for item in test["items"] for frag in item["fragments"]}
        self.assertFalse(train_item_ids & test_item_ids)
        self.assertFalse(train_frag_ids & test_frag_ids)

    def test_run_pilot_rejects_same_train_and_test_seed(self):
        with self.assertRaises(ValueError):
            pilot.run_pilot(
                source_commit="abcdef1",
                embedder=FakeEmbedder(),
                train_seed=20261230,
                test_seed=20261230,
                train_items=4,
                test_items=4,
                epochs=1,
            )

    def test_slot_shuffle_control_is_not_identity_for_prone_seeds(self):
        raw = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
        for seed in (0, 4, 5, 17, 21, 38):
            with self.subTest(seed=seed):
                shuffled = pilot._mode_slots(raw, "slot_shuffle", seed, item_id=f"item-{seed}")
                self.assertNotEqual(shuffled, raw)

    def test_run_pilot_fake_embedder_report_contracts_and_controls(self):
        report = pilot.run_pilot(
            source_commit="abcdef1",
            embedder=FakeEmbedder(),
            train_items=120,
            test_items=20,
            epochs=600,
            seeds=(7,),
        )
        self.assertEqual(validate_result.validate_result(report), [])
        self.assertEqual(report["study_id"], "DRAFT-BENCH-AGENT")
        self.assertEqual(report["status"], "pilot")
        self.assertEqual(report["evidence_class"], "internal_self_reported")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        expected_split = pilot.generate_fragment_sum_split(seed=20270101, items_per_family=20)
        self.assertEqual(report["split"]["split_id"], expected_split["split_id"])
        self.assertEqual(report["split"]["split_sha256"], pilot.split_hash(expected_split))
        self.assertEqual(report["seeds"], [7])
        for needle in (
            "synthetic_fragment_sum_contract_only",
            "one_cached_sender_model_smollm2",
            "no_llm_text_receiver_baseline",
            "small_trained_receiver_mlp",
        ):
            self.assertIn(needle, report["deviations"])
        self.assertIn("not Bench-Agent v2", report["limits"])
        self.assertIn("not a latent-bus superiority claim", report["limits"])
        self.assertIn("no confirmatory claim", report["limits"])
        modes = report["metrics"]["modes"]
        self.assertEqual(set(modes), set(pilot.MODES))
        self.assertEqual(modes["latent_bus_k3"]["accounting"]["latent_payload_bytes_per_item"], 48)
        self.assertEqual(modes["latent_k1"]["accounting"]["latent_payload_bytes_per_item"], 16)
        self.assertEqual(modes["no_sender"]["accounting"]["latent_payload_bytes_per_item"], 0)
        agg = report["metrics"]["aggregate"]
        self.assertGreater(agg["latent_bus_k3"]["success_rate"], agg["no_sender"]["success_rate"])
        self.assertGreater(agg["latent_bus_k3"]["success_rate"], agg["latent_k1"]["success_rate"])
        self.assertGreaterEqual(agg["latent_bus_k3"]["success_rate"], 0.8)

    def test_run_pilot_is_deterministic_for_same_seed(self):
        kwargs = dict(
            source_commit="abcdef1",
            embedder=FakeEmbedder(),
            train_items=20,
            test_items=10,
            epochs=25,
            seeds=(7,),
        )
        self.assertEqual(pilot.run_pilot(**kwargs), pilot.run_pilot(**kwargs))


if __name__ == "__main__":
    unittest.main()
