"""Tests for the DRAFT-BENCH-AGENT latent transport contract scaffold (stdlib only)."""
from __future__ import annotations

import math
import unittest

from bench import agent_transport as at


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


if __name__ == "__main__":
    unittest.main()
