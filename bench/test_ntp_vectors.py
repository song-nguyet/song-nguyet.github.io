#!/usr/bin/env python3
"""Tests for the frozen NTP v0.1-v0.4 conformance vector corpus and checker."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import ntp_vectors  # noqa: E402

SDK_PY = REPO_ROOT.parent / "neuralese-sdk" / "python"
CORPUS_PATH = BENCH_DIR / "ntp_conformance_vectors.json"

SPEC_V04_SEQ1_HEX = (
    "4e545032051fa2c6400004000100000000000000b60c95c8695b2746"
    "0fc779dd4b4c73c0ff033e37d9020000ab36203f9f1cec6c3f3287d5"
    "6a5fc3989710b8b6339263278ffabeef6a58a32c"
)

EXPECTED_COUNTS = {
    "v0.1": {"positive": 1, "negative": 6, "total": 7},
    "v0.2": {"positive": 1, "negative": 6, "total": 7},
    "v0.3": {"positive": 1, "negative": 13, "total": 14},
    "v0.4": {"positive": 1, "negative": 6, "total": 7},
}


class TestNtpConformanceVectors(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = ntp_vectors.load_corpus(CORPUS_PATH)
        cls.vectors = cls.corpus["vectors"]

    def test_schema_and_sdk_ref(self) -> None:
        self.assertEqual(self.corpus["schema"], "neuralese.ntp-conformance.v1")
        self.assertEqual(
            self.corpus["sdk_ref"], "9e7152227d3e9853cf91ab1bfdff01fe100ec78a"
        )
        self.assertEqual(set(self.corpus["specs"]), {"v01", "v02", "v03", "v04"})
        self.assertIn("level", self.corpus["schema_notes"])
        self.assertIn("stateful", self.corpus["schema_notes"])

    def test_spec_hashes_match_files(self) -> None:
        expected_files = {
            "v01": "NTP.md",
            "v02": "NTP-v0.2.md",
            "v03": "NTP-v0.3.md",
            "v04": "NTP-v0.4.md",
        }
        for key, filename in expected_files.items():
            entry = self.corpus["specs"][key]
            self.assertEqual(entry["file"], filename)
            digest = hashlib.sha256((REPO_ROOT / filename).read_bytes()).hexdigest()
            self.assertEqual(entry["sha256"], digest)

    def test_counts_per_version(self) -> None:
        for version, counts in EXPECTED_COUNTS.items():
            entries = [v for v in self.vectors if v["version"] == version]
            self.assertEqual(len(entries), counts["total"], version)
            self.assertEqual(
                sum(1 for v in entries if v["kind"] == "positive"),
                counts["positive"],
                version,
            )
            self.assertEqual(
                sum(1 for v in entries if v["kind"] == "negative"),
                counts["negative"],
                version,
            )
        self.assertEqual(len(self.vectors), 35)

    def test_frame_lengths(self) -> None:
        for vector in self.vectors:
            if vector.get("level") == "handshake":
                self.assertNotIn("frame_hex", vector, vector["id"])
                continue
            raw = bytes.fromhex(vector["frame_hex"])
            expected_len = 52 if vector["version"] == "v0.1" else 76
            self.assertEqual(len(raw), expected_len, vector["id"])

    def test_vector_fields_and_unique_ids(self) -> None:
        ids = [v["id"] for v in self.vectors]
        self.assertEqual(len(ids), len(set(ids)))
        required = {"id", "version", "kind", "expected", "category", "notes"}
        for vector in self.vectors:
            self.assertTrue(required.issubset(vector), vector["id"])
            if vector.get("level") == "handshake":
                self.assertNotIn("frame_hex", vector)
                self.assertIsInstance(vector.get("input"), dict, vector["id"])
            else:
                self.assertIn("frame_hex", vector)
            self.assertIn(vector["expected"], ("accept", "reject"))
            if vector["kind"] == "positive":
                self.assertEqual(vector["expected"], "accept")
            else:
                self.assertEqual(vector["expected"], "reject")

    def test_positive_hexes_match_frozen_spec_constants(self) -> None:
        import test_ntp_conformance as runner

        positives = {v["version"]: v for v in self.vectors if v["kind"] == "positive"}
        self.assertEqual(positives["v0.1"]["frame_hex"], runner.SPEC_V01_HEX)
        self.assertEqual(positives["v0.2"]["frame_hex"], runner.SPEC_V02_SEQ1_HEX)
        self.assertEqual(positives["v0.3"]["frame_hex"], runner.SPEC_V03_SEQ1_HEX)
        self.assertEqual(positives["v0.4"]["frame_hex"], SPEC_V04_SEQ1_HEX)

    def test_negative_hexes_match_existing_runner_recipes(self) -> None:
        import test_ntp_conformance as runner

        _, neg01, neg02, neg03 = runner.run_unit_conformance()
        for version, expected_map in (
            ("v0.1", neg01),
            ("v0.2", neg02),
            ("v0.3", neg03),
        ):
            negatives = {
                v["id"].split("-negative-", 1)[1]: v["frame_hex"]
                for v in self.vectors
                if v["version"] == version and v["kind"] == "negative"
            }
            for name, frame_hex in expected_map.items():
                self.assertIn(name, negatives, f"{version} missing {name}")
                self.assertEqual(negatives[name], frame_hex, f"{version} {name}")

    def test_replay_vectors_are_stateful(self) -> None:
        stateful = {v["id"] for v in self.vectors if v.get("stateful")}
        self.assertIn("v0.2-negative-replay_duplicate_seq1", stateful)
        self.assertIn("v0.3-negative-replay_duplicate_seq1", stateful)
        self.assertIn("v0.4-negative-replay_duplicate", stateful)

    def test_v04_handshake_level_negative(self) -> None:
        by_id = {v["id"]: v for v in self.vectors}
        vec = by_id["v0.4-negative-low_order_peer_pubkey"]
        self.assertEqual(vec["kind"], "negative")
        self.assertEqual(vec["level"], "handshake")
        self.assertNotIn("frame_hex", vec)
        self.assertEqual(vec["input"]["type"], "x25519_handshake")
        self.assertEqual(vec["input"]["peer_pub_hex"], "00" * 32)
        self.assertEqual(len(bytes.fromhex(vec["input"]["c_nonce_hex"])), 32)
        wrong_psk = by_id["v0.4-negative-wrong_psk_confirm"]
        self.assertEqual(wrong_psk["level"], "handshake")
        self.assertNotIn("frame_hex", wrong_psk)
        self.assertEqual(wrong_psk["input"]["type"], "psk_confirm")
        self.assertEqual(len(bytes.fromhex(wrong_psk["input"]["received_s_confirm_hex"])), 32)

    def test_check_corpus_fails_missing_version(self) -> None:
        corpus = copy.deepcopy(self.corpus)
        corpus["vectors"] = [v for v in corpus["vectors"] if v["version"] != "v0.4"]
        report = ntp_vectors.check_corpus(corpus, SDK_PY)
        self.assertTrue(
            any("missing version v0.4" in f for f in report["failures"]),
            report["failures"],
        )

    def test_check_corpus_fails_v01_only_corpus(self) -> None:
        corpus = copy.deepcopy(self.corpus)
        corpus["vectors"] = [v for v in corpus["vectors"] if v["version"] == "v0.1"]
        report = ntp_vectors.check_corpus(corpus, SDK_PY)
        for version in ("v0.2", "v0.3", "v0.4"):
            self.assertTrue(
                any(f"missing version {version}" in f for f in report["failures"]),
                report["failures"],
            )

    def test_check_corpus_fails_missing_kind_coverage(self) -> None:
        corpus = copy.deepcopy(self.corpus)
        corpus["vectors"] = [
            v for v in corpus["vectors"]
            if not (v["version"] == "v0.2" and v["kind"] == "positive")
        ]
        report = ntp_vectors.check_corpus(corpus, SDK_PY)
        self.assertTrue(
            any("v0.2 has no positive vectors" in f for f in report["failures"]),
            report["failures"],
        )

    def test_check_corpus_fails_handshake_vector_with_frame_hex(self) -> None:
        corpus = copy.deepcopy(self.corpus)
        positive = next(v for v in corpus["vectors"] if v["kind"] == "positive" and v["version"] == "v0.4")
        target = next(
            v for v in corpus["vectors"] if v["id"] == "v0.4-negative-low_order_peer_pubkey"
        )
        target["frame_hex"] = positive["frame_hex"]
        report = ntp_vectors.check_corpus(corpus, SDK_PY)
        self.assertTrue(
            any("must omit frame_hex" in f for f in report["failures"]),
            report["failures"],
        )

    def test_check_corpus_fails_handshake_vector_missing_input(self) -> None:
        corpus = copy.deepcopy(self.corpus)
        target = next(
            v for v in corpus["vectors"] if v["id"] == "v0.4-negative-wrong_psk_confirm"
        )
        del target["input"]
        report = ntp_vectors.check_corpus(corpus, SDK_PY)
        self.assertTrue(
            any("missing input object" in f for f in report["failures"]),
            report["failures"],
        )

    def test_check_corpus_applies_handshake_inputs(self) -> None:
        sdk = ntp_vectors._load_sdk(SDK_PY)
        valid_peer = sdk.x25519.x25519_public_key(ntp_vectors.V04_CLIENT_PRIV).hex()
        corpus = copy.deepcopy(self.corpus)
        target = next(
            v for v in corpus["vectors"] if v["id"] == "v0.4-negative-low_order_peer_pubkey"
        )
        target["input"]["peer_pub_hex"] = valid_peer
        report = ntp_vectors.check_corpus(corpus, SDK_PY)
        self.assertTrue(
            any("expected handshake rejection" in f for f in report["failures"]),
            report["failures"],
        )

        corpus2 = copy.deepcopy(self.corpus)
        target2 = next(
            v for v in corpus2["vectors"] if v["id"] == "v0.4-negative-wrong_psk_confirm"
        )
        target2["input"]["wrong_psk_hex"] = target2["input"]["psk_hex"]
        report2 = ntp_vectors.check_corpus(corpus2, SDK_PY)
        self.assertTrue(
            any("does not match wrong-PSK derivation" in f for f in report2["failures"]),
            report2["failures"],
        )

    def test_check_corpus_passes_against_real_sdk(self) -> None:
        report = ntp_vectors.check_corpus(self.corpus, SDK_PY)
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["positive_pass"], 4)
        self.assertEqual(report["negative_rejected"], 31)

    def test_check_corpus_missing_sdk_raises_file_not_found(self) -> None:
        missing = Path("/nonexistent/neuralese-sdk/python")
        with self.assertRaises(FileNotFoundError):
            ntp_vectors.check_corpus(self.corpus, missing)

    def test_build_vector_corpus_missing_sdk_raises_file_not_found(self) -> None:
        missing = Path("/nonexistent/neuralese-sdk/python")
        with self.assertRaises(FileNotFoundError):
            ntp_vectors.build_vector_corpus(missing)

    def test_checked_in_corpus_matches_deterministic_regeneration(self) -> None:
        rebuilt = ntp_vectors.build_vector_corpus(SDK_PY)
        self.assertEqual(self.corpus, rebuilt)
        expected_text = ntp_vectors.serialize_corpus(rebuilt)
        self.assertEqual(CORPUS_PATH.read_text(encoding="utf-8"), expected_text)

    def test_cli_generate_and_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "vectors.json"
            self.assertEqual(
                ntp_vectors.main(
                    ["--sdk-python", str(SDK_PY), "--out", str(out)]
                ),
                0,
            )
            self.assertEqual(
                out.read_text(encoding="utf-8"),
                CORPUS_PATH.read_text(encoding="utf-8"),
            )
            self.assertEqual(
                ntp_vectors.main(
                    ["--sdk-python", str(SDK_PY), "--check", str(out)]
                ),
                0,
            )

    def test_cli_check_fails_incomplete_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corpus = copy.deepcopy(self.corpus)
            corpus["vectors"] = [v for v in corpus["vectors"] if v["version"] != "v0.4"]
            path = Path(td) / "incomplete.json"
            path.write_text(ntp_vectors.serialize_corpus(corpus), encoding="utf-8")
            rc = ntp_vectors.main(["--sdk-python", str(SDK_PY), "--check", str(path)])
            self.assertNotEqual(rc, 0)

    def test_cli_missing_sdk_is_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "vectors.json"
            rc = ntp_vectors.main(
                ["--sdk-python", "/nonexistent/neuralese-sdk/python", "--out", str(out)]
            )
            self.assertNotEqual(rc, 0)
            self.assertFalse(out.exists())
            rc_check = ntp_vectors.main(
                [
                    "--sdk-python", "/nonexistent/neuralese-sdk/python",
                    "--check", str(CORPUS_PATH),
                ]
            )
            self.assertNotEqual(rc_check, 0)


if __name__ == "__main__":
    unittest.main()
