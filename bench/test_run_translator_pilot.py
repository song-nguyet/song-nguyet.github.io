#!/usr/bin/env python3
"""Model-free tests for the DRAFT-UNIVERSAL-TRANSLATOR audit stage."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bench import run_translator_pilot as runner


def _pin(tmp: Path, model_id: str, rel: str, content: bytes) -> dict:
    path = tmp / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return {
        "id": model_id,
        "revision": "0" * 40,
        "hidden_dim": 4,
        "num_layers": 2,
        "files": {
            "weights": {
                "path": rel,
                "size": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        },
    }


class TestTranslatorAudit(unittest.TestCase):
    def test_two_verified_families_record_scope_deviation_and_no_freeze(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pins = {
                "family_a": _pin(tmp, "family-a", "a/model.bin", b"weights-a"),
                "family_b": _pin(tmp, "family-b", "b/model.bin", b"weights-b"),
            }
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
                audit = runner.audit_translator_models(tmp, pins=pins)
        self.assertEqual(audit["schema"], "neuralese.translator-resource-audit.v1")
        self.assertEqual([m["id"] for m in audit["eligible"]], ["family-a", "family-b"])
        self.assertEqual(audit["eligible_count"], 2)
        self.assertEqual(audit["scope_deviation"], "two_family_no_unseen_pair")
        self.assertIs(audit["unseen_pair_available"], False)
        self.assertIs(audit["freeze_ready"], False)
        self.assertIs(audit["downloads_attempted"], False)
        self.assertTrue(any(r["id"] == "EleutherAI/pythia-70m" for r in audit["reserved"]))

    def test_missing_file_marks_family_unavailable(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pins = {
                "family_a": _pin(tmp, "family-a", "a/model.bin", b"weights-a"),
                "family_b": _pin(tmp, "family-b", "b/model.bin", b"weights-b"),
            }
            (tmp / "b/model.bin").unlink()
            audit = runner.audit_translator_models(tmp, pins=pins)
        self.assertEqual(audit["eligible_count"], 1)
        self.assertEqual(len(audit["unavailable"]), 1)
        self.assertEqual(audit["scope_deviation"], "insufficient_families")
        self.assertIs(audit["freeze_ready"], False)


if __name__ == "__main__":
    unittest.main()
