#!/usr/bin/env python3
"""Tests for the frozen NTP v0.1-v0.4 conformance vector corpus and checker."""
from __future__ import annotations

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
            raw = bytes.fromhex(vector["frame_hex"])
            expected_len = 52 if vector["version"] == "v0.1" else 76
            self.assertEqual(len(raw), expected_len, vector["id"])

    def test_vector_fields_and_unique_ids(self) -> None:
        ids = [v["id"] for v in self.vectors]
        self.assertEqual(len(ids), len(set(ids)))
        required = {"id", "version", "kind", "frame_hex", "expected", "category", "notes"}
        for vector in self.vectors:
            self.assertTrue(required.issubset(vector), vector["id"])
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
        wrong_psk = by_id["v0.4-negative-wrong_psk_confirm"]
        self.assertEqual(wrong_psk["level"], "handshake")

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

    def test_cli_missing_sdk_is_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "vectors.json"
            rc = ntp_vectors.main(
                ["--sdk-python", "/nonexistent/neuralese-sdk/python", "--out", str(out)]
            )
            self.assertNotEqual(rc, 0)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
