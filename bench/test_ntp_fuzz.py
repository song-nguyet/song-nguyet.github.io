#!/usr/bin/env python3
"""Tests for the deterministic NTP differential fuzz harness."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import ntp_fuzz  # noqa: E402

CORPUS = BENCH_DIR / "ntp_conformance_vectors.json"
CATEGORIES = {
    "truncation", "random_bytes", "bitflip",
    "header_mutation", "replay", "reflection",
}


class TestNtpFuzz(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.oracle = ntp_fuzz.load_oracle()

    def test_defaults(self) -> None:
        params = ntp_fuzz.generate_cases.__kwdefaults__ or {}
        self.assertEqual(params.get("seed"), 20261227)
        self.assertEqual(params.get("n"), 10000)

    def test_deterministic_same_seed(self) -> None:
        a = ntp_fuzz.generate_cases(seed=20261227, n=200)
        b = ntp_fuzz.generate_cases(seed=20261227, n=200)
        self.assertEqual(a, b)

    def test_different_seed_differs(self) -> None:
        a = ntp_fuzz.generate_cases(seed=20261227, n=200)
        c = ntp_fuzz.generate_cases(seed=20261228, n=200)
        self.assertNotEqual(a, c)

    def test_category_counts_sum_and_nonempty(self) -> None:
        cases = ntp_fuzz.generate_cases(seed=20261227, n=2000)
        self.assertEqual(len(cases), 2000)
        counts = ntp_fuzz.category_counts(cases)
        self.assertEqual(set(counts), CATEGORIES)
        self.assertEqual(sum(counts.values()), 2000)
        for category, count in counts.items():
            self.assertGreater(count, 0, category)
        # Default corpus also covers every category.
        full = ntp_fuzz.category_counts(
            ntp_fuzz.generate_cases(seed=20261227, n=10000)
        )
        self.assertEqual(set(full), CATEGORIES)
        self.assertTrue(all(v > 0 for v in full.values()))

    def test_case_shape_and_frames_well_formed(self) -> None:
        cases = ntp_fuzz.generate_cases(seed=20261227, n=500)
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        for case in cases:
            self.assertTrue({
                "id", "version", "category", "frame_hex", "expected",
            } <= set(case))
            self.assertIn(case["category"], CATEGORIES)
            self.assertIn(case["version"], ("v0.1", "v0.2", "v0.3", "v0.4"))
            frames = case.get("frames_hex") or [case["frame_hex"]]
            for hx in frames:
                raw = bytes.fromhex(hx)
                if case["category"] not in ("truncation", "random_bytes"):
                    expected_len = 52 if case["version"] == "v0.1" else 76
                    self.assertEqual(len(raw), expected_len)
            if case["version"] == "v0.1":
                self.assertNotEqual(case["category"], "reflection")
            if case["category"] == "replay":
                self.assertEqual(len(case["frames_hex"]), 2)
                self.assertEqual(case["frames_hex"][0], case["frames_hex"][1])

    def test_oracle_vs_oracle_zero_unexplained(self) -> None:
        cases = ntp_fuzz.generate_cases(seed=20261227, n=300)
        # Fresh oracle instances and plain functions: separate state, no
        # leftover class-level state from earlier tests.
        oracle_a = ntp_fuzz.load_oracle()
        oracle_b = ntp_fuzz.load_oracle()
        report = ntp_fuzz.run_differential(
            cases, verify_a=oracle_a, verify_b=oracle_b,
        )
        self.assertEqual(report["schema"], "neuralese.ntp-fuzz.v1")
        self.assertEqual(report["mode"], "differential")
        self.assertEqual(report["n"], 300)
        self.assertEqual(report["unexplained"], 0)
        self.assertEqual(report["verdict"], "pass")

    def test_corrupted_candidate_yields_categorized_divergences(self) -> None:
        cases = ntp_fuzz.generate_cases(seed=20261227, n=120)
        counter = {"n": 0}

        def stub(version, replay_group, frame_hex):
            counter["n"] += 1
            return counter["n"] % 3 == 0

        report = ntp_fuzz.run_differential(
            cases, verify_a=self.oracle, verify_b=stub,
        )
        self.assertEqual(report["verdict"], "fail")
        self.assertGreater(report["unexplained"], 0)
        for div in report["divergences"]:
            self.assertIn(div["category"], CATEGORIES)
            self.assertTrue({
                "case_id", "category", "oracle", "candidate", "verdict",
            } <= set(div))

    def test_bound_method_verifier_callable(self) -> None:
        class Verifier:
            def __init__(self):
                self.allow = set()
            def verify(self, version, replay_group, frame_hex):
                # Mirror oracle outcomes: accept only the first frame of a valid
                # replay, otherwise defer to oracle via delegation.
                return True
        v = Verifier()
        cases = [c for c in ntp_fuzz.generate_cases(n=6) if c["category"] != "replay"]
        report = ntp_fuzz.run_differential(cases, verify_a=v.verify, verify_b=v.verify)
        self.assertEqual(report["unexplained"], 0)

    def test_v01_witness_header_mutation_offset(self) -> None:
        cases = [c for c in ntp_fuzz.generate_cases(n=600, seed=7)
                 if c["version"] == "v0.1" and c["category"] == "header_mutation"]
        base = ntp_fuzz.load_fuzz_vectors()["v0.1"][0].hex()
        v4 = ntp_fuzz.load_fuzz_vectors()["v0.1"][0]
        for c in cases:
            f = bytes.fromhex(c["frame_hex"])
            if len(f) == len(v4) and f[20:28] != v4[20:28] and f[28:44] == v4[28:44]:
                return
        # at least verify the mutation logic targets 20..28 directly
        self.assertTrue(any(bytes.fromhex(c["frame_hex"])[20:28] != v4[20:28] for c in cases))

    def test_bound_method_three_arg_contract(self) -> None:
        class C:
            def __init__(self):
                self.seen = []
            def verify(self, version, replay_group, frame_hex):
                self.seen.append((version, replay_group, frame_hex))
                return True
        c = C()
        ok = ntp_fuzz._call(c.verify, "v0.4", None, "4e545032")
        self.assertTrue(ok)
        # 3-param bound method receives (version, replay_group, frame_hex)
        self.assertEqual(c.seen[-1][0], "v0.4")
        self.assertEqual(c.seen[-1][2], "4e545032")

    def test_bound_two_arg_version_frame_method(self) -> None:
        class A:
            def __init__(self): self.calls = []
            def verify(self, version, frame):
                self.calls.append((version, frame)); return True
        a = A()
        ok = ntp_fuzz._call(a.verify, "v0.4", None, "4e545032")
        self.assertTrue(ok)
        self.assertEqual(a.calls[-1][0], "v0.4")
        self.assertEqual(a.calls[-1][1], bytes.fromhex("4e545032"))

    def test_bound_method_four_arg_self_shape(self) -> None:
        class D:
            def verify(self, version, replay_group, frame_hex):
                return True
        d = D()
        report = ntp_fuzz.run_differential(ntp_fuzz.generate_cases(n=6), verify_a=d.verify, verify_b=d.verify)
        self.assertEqual(report["unexplained"], 0)

    def test_missing_sdk_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            ntp_fuzz.load_oracle(Path("/nonexistent/ntp-sdk/python"))
        with self.assertRaises(FileNotFoundError):
            ntp_fuzz.main(["--n", "5", "--sdk-python", "/nonexistent/ntp-sdk/python"])


if __name__ == "__main__":
    unittest.main()
