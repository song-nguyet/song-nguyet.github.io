"""Stdlib tests for Wave-0 Big-Bet infrastructure."""
import json
import tempfile
import unittest
from pathlib import Path

from bench.big_bets import contamination, manifest, validate_result


class TestManifest(unittest.TestCase):
    def test_manifest_hashes_and_metadata(self):
        payload = {"split_id": "demo-v1", "items": [{"prompt": "a"}, {"prompt": "b"}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "split.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            m = manifest.build_manifest(p)
        self.assertEqual(m["schema"], "neuralese-split-manifest-v1")
        self.assertEqual(m["split_id"], "demo-v1")
        self.assertEqual(m["item_count"], 2)
        self.assertEqual(len(m["split_sha256"]), 64)
        self.assertEqual(len(m["file_sha256"]), 64)
        self.assertEqual(m["split_sha256"], manifest.canonical_json_sha256(payload))


class TestContamination(unittest.TestCase):
    def test_exact_and_near_cross_split(self):
        payload = {
            "train": [{"prompt": "The quick brown fox jumps over the lazy dog"}],
            "test": [
                {"prompt": "the quick brown fox jumps over the lazy dog"},
                {"prompt": "The quick brown fox jumps over a lazy dog today"},
                {"prompt": "completely unrelated astronomy sentence"},
            ],
        }
        report = contamination.scan(payload, threshold=0.8, min_tokens=3)
        self.assertEqual(report["extracted_rows"], 4)
        self.assertEqual(len(report["exact_cross_split"]), 1)
        self.assertGreaterEqual(len(report["near_cross_split"]), 1)
        self.assertGreaterEqual(report["cross_split_count"], 2)

    def test_clean_split(self):
        payload = {
            "train": [{"prompt": "alpha beta gamma delta"}],
            "test": [{"prompt": "epsilon zeta eta theta"}],
        }
        report = contamination.scan(payload, threshold=0.9, min_tokens=3)
        self.assertEqual(report["cross_split_count"], 0)


class TestResultEnvelope(unittest.TestCase):
    def _valid(self):
        return {
            "schema_version": validate_result.SCHEMA_VERSION,
            "study_id": "DRAFT-DEMO",
            "status": "pilot",
            "evidence_class": "internal_self_reported",
            "source_commit": "abcdef1",
            "split": {"split_id": "demo-v1", "split_sha256": "a" * 64},
            "model_manifest": [{"id": "tiny", "revision": "abc"}],
            "seeds": [0, 1],
            "metrics": {"delta_sym": 0.1},
            "uncertainties": {"delta_sym_ci95": [-0.1, 0.3]},
            "deviations": [],
            "artifacts": ["artifacts/demo.json"],
            "limits": "synthetic unit-test envelope only",
        }

    def test_valid(self):
        self.assertEqual(validate_result.validate_result(self._valid()), [])

    def test_missing_limit_and_bad_fields(self):
        d = self._valid()
        d["limits"] = "   "
        d["source_commit"] = "XYZ"
        d["seeds"] = ["1"]
        errors = validate_result.validate_result(d)
        self.assertTrue(any("limits" in e for e in errors))
        self.assertTrue(any("source_commit" in e for e in errors))
        self.assertTrue(any("seeds" in e for e in errors))

    def test_split_dir_hash_check(self):
        split_payload = {"split_id": "demo-v1", "items": [{"prompt": "x"}]}
        d = self._valid()
        d["split"]["split_sha256"] = validate_result.canonical_json_sha256(split_payload)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "demo.json"
            p.write_text(json.dumps(split_payload), encoding="utf-8")
            self.assertEqual(validate_result.validate_result(d, split_dir=Path(tmp)), [])
            d["split"]["split_sha256"] = "b" * 64
            errors = validate_result.validate_result(d, split_dir=Path(tmp))
            self.assertTrue(any("split hash mismatch" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
