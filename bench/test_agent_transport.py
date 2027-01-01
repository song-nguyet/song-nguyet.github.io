"""Tests for the DRAFT-BENCH-AGENT latent transport contract scaffold (stdlib only)."""
from __future__ import annotations

import json
import math
import unittest

from bench import agent_transport as at
from bench import agent_transport_pilot as pilot
from bench.big_bets import validate_result


class TestAgentTransport(unittest.TestCase):
    def test_slot_roundtrip_is_exactly_sixteen_bytes(self):
        values = [0.0, 0.25, -1.5, 42.125]
        data = at.encode_slot(values)
        self.assertEqual(len(data), at.SLOT_BYTES)
        self.assertEqual(at.SLOT_BYTES, 16)
        decoded = at.decode_slot(data)
        for got, want in zip(decoded, values):
            self.assertTrue(math.isclose(got, want, abs_tol=1e-6))

    def test_slot_codec_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            at.encode_slot([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            at.encode_slot([0.0, float("nan"), 1.0, 2.0])
        with self.assertRaises(ValueError):
            at.encode_slot([0.0, float("inf"), 1.0, 2.0])
        with self.assertRaises(ValueError):
            at.decode_slot(b"short")
        with self.assertRaises(ValueError):
            at.decode_slot(b"\x00" * 17)

    def test_encode_slots_concatenates_and_digest_is_deterministic(self):
        slots = [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]
        raw = at.encode_slots(slots)
        self.assertEqual(len(raw), 32)
        self.assertEqual(at.slot_digest(slots), at.slot_digest([list(s) for s in slots]))
        self.assertEqual(len(at.slot_digest(slots)), 64)
        self.assertNotEqual(at.slot_digest(slots), at.slot_digest(list(reversed(slots))))

    def test_fragment_slots_are_deterministic_and_seeded(self):
        a = at.fragment_slots(0, "frag-0", 1, seed=0)
        b = at.fragment_slots(0, "frag-0", 1, seed=0)
        c = at.fragment_slots(0, "frag-0", 1, seed=1)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 1)
        self.assertEqual(len(a[0]), at.FOCUS_VALUES)
        self.assertTrue(all(math.isfinite(x) for x in a[0]))
        with self.assertRaises(ValueError):
            at.fragment_slots(0, "frag", 4)

    def test_repeated_k1_repeats_first_slot_without_mutating_input(self):
        slots = [[1.0, 2.0, 3.0, 4.0], [9.0, 9.0, 9.0, 9.0]]
        repeated = at.repeated_k1_slots(slots, 3)
        self.assertEqual(repeated, [slots[0], slots[0], slots[0]])
        self.assertEqual(at.encode_slots(repeated), at.encode_slots(repeated)[:16] * 3)
        self.assertEqual(slots[1], [9.0, 9.0, 9.0, 9.0])

    def test_random_and_shuffle_slots_are_seeded(self):
        r1 = at.random_slots(3, seed=7)
        r2 = at.random_slots(3, seed=7)
        r3 = at.random_slots(3, seed=8)
        self.assertEqual(r1, r2)
        self.assertNotEqual(r1, r3)
        self.assertEqual(len(r1), 3)
        self.assertTrue(all(len(row) == at.FOCUS_VALUES for row in r1))
        base = at.random_slots(3, seed=13)
        self.assertEqual(at.shuffle_slots(base, seed=4), at.shuffle_slots(base, seed=4))
        self.assertEqual(sorted(map(tuple, at.shuffle_slots(base, seed=4))), sorted(map(tuple, base)))

    def test_slot_bytes_and_text_oracle_usage_contract(self):
        self.assertEqual(at.slot_bytes("latent_k1"), 16)
        self.assertEqual(at.slot_bytes("latent_bus_k3"), 48)
        for mode in ("text_relay", "oracle", "no_sender"):
            self.assertEqual(at.slot_bytes(mode), 0)
        with self.assertRaises(ValueError):
            at.slot_bytes("unknown_mode")
        text = at.latent_usage("text_relay", payload_budget_bytes=21)
        self.assertEqual(text, {"payload_bytes": 21, "receiver_calls": 1, "sender_calls": 1, "slots": 0})
        oracle = at.latent_usage("oracle")
        self.assertEqual(oracle, {"payload_bytes": 0, "receiver_calls": 0, "sender_calls": 0, "slots": 0})
        with self.assertRaises(ValueError):
            at.latent_usage("text_relay", payload_budget_bytes=-1)

    def test_documented_public_signatures_accept_positional_dim_and_seed(self):
        self.assertEqual(
            at.fragment_slots(0, "frag", 1, at.FOCUS_VALUES, 0),
            at.fragment_slots(0, "frag", 1, dim=at.FOCUS_VALUES, seed=0),
        )
        self.assertEqual(at.random_slots(3, at.FOCUS_VALUES, 7), at.random_slots(3, dim=at.FOCUS_VALUES, seed=7))
        base = at.random_slots(3, seed=7)
        self.assertEqual(at.shuffle_slots(base, 3), at.shuffle_slots(base, seed=3))

    def test_latent_usage_matches_budget_contract(self):
        k1 = at.latent_usage("latent_k1")
        self.assertEqual(k1, {"payload_bytes": 16, "receiver_calls": 1, "sender_calls": 1, "slots": 1})
        k3 = at.latent_usage("latent_bus_k3")
        self.assertEqual(k3, {"payload_bytes": 48, "receiver_calls": 1, "sender_calls": 1, "slots": 3})
        none = at.latent_usage("no_sender")
        self.assertEqual(none, {"payload_bytes": 0, "receiver_calls": 1, "sender_calls": 0, "slots": 0})
        with self.assertRaises(ValueError):
            at.latent_usage("latent_bus_k3", payload_budget_bytes=32)
        with self.assertRaises(ValueError):
            at.latent_usage("unknown_mode")
        with self.assertRaises(ValueError):
            at.latent_usage("latent_k1", payload_budget_bytes=-1)


class TestSyntheticTransportPilot(unittest.TestCase):
    def test_synthetic_split_is_deterministic_and_has_fragments_and_queries(self):
        s1 = pilot.synthetic_split()
        s2 = pilot.synthetic_split()
        self.assertEqual(s1, s2)
        self.assertEqual(s1["split_id"], "bench-agent-synthetic-fragment-sum-v1")
        self.assertEqual(len(s1["items"]), 6)
        for item in s1["items"]:
            self.assertEqual(len(item["fragments"]), 3)
            self.assertTrue(item["query"].startswith("sum"))
            self.assertTrue(all("value=" in frag["text"] for frag in item["fragments"]))
            self.assertIsInstance(item["answer"], int)

    def test_sender_and_receiver_use_only_fragment_text_and_slot_bytes(self):
        sender = pilot.SyntheticSender()
        receiver = pilot.ExactSyntheticReceiver()
        slots = [sender.encode_fragment("value=5", i, 0) for i in range(3)]
        # Each sender call returns one slot vector; receiver sees only query + wire bytes.
        slot0 = at.encode_slot(slots[0])
        result = receiver.decode_answer("sum all fragment values", slot0)
        self.assertEqual(result, {"value": 5})
        with self.assertRaises(ValueError):
            sender.encode_fragment("no value here", 0, 0)

    def test_exact_beats_lossy_and_report_validates(self):
        report = pilot.build_report(source_commit="abcdef1")
        self.assertEqual(report, pilot.build_report(source_commit="abcdef1"))
        self.assertEqual(validate_result.validate_result(report), [])
        self.assertEqual(report["study_id"], "DRAFT-BENCH-AGENT")
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])
        self.assertIn("synthetic_transport_only", report["deviations"])
        self.assertIn("no_real_model_splice", report["deviations"])
        self.assertIn("contract_scaffold_not_protocol_measurement", report["deviations"])
        self.assertIn("not a model", report["limits"])
        self.assertIn("not a protocol measurement", report["limits"])
        agg = report["metrics"]["aggregate"]
        self.assertEqual(agg["latent_bus_k3_exact"]["success_rate"], 1.0)
        self.assertLess(agg["latent_bus_k3_lossy_mean"]["success_rate"], 1.0)
        self.assertEqual(agg["slot_shuffle"]["success_rate"], 1.0)
        self.assertLess(agg["latent_k1"]["success_rate"], 1.0)
        self.assertLess(agg["no_sender"]["success_rate"], 1.0)

    def test_cli_writes_valid_deterministic_report(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "report.json"
            self.assertEqual(pilot.main(["--source-commit", "abcdef1", "--out", str(out)]), 0)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(validate_result.validate_result(payload), [])
            self.assertEqual(payload, pilot.build_report(source_commit="abcdef1"))


if __name__ == "__main__":
    unittest.main()
