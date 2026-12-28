from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench import relay_atlas_audit
from bench import relay_atlas_core


def _pin(root: Path, model_id: str, content: bytes, relative_path: str) -> dict:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return {
        "id": model_id,
        "revision": f"{model_id}-revision",
        "hidden_dim": 8,
        "num_layers": 4,
        "files": {
            "weights": {
                "path": relative_path,
                "size": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        },
    }


class TestRelayAtlasAudit(unittest.TestCase):
    def test_audits_two_local_families_and_keeps_freeze_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pins = {
                "family-a": _pin(root, "family-a", b"weights-a", "a/model.bin"),
                "family-b": _pin(root, "family-b", b"weights-b", "b/model.bin"),
            }
            reserved = [{"id": "family-c", "reason": "active C50/C51 workstream"}]

            audit = relay_atlas_audit.audit_models(root, pins=pins, reserved=reserved)

        self.assertEqual([model["id"] for model in audit["eligible"]], ["family-a", "family-b"])
        self.assertEqual(audit["eligible_count"], 2)
        self.assertFalse(audit["resource_gate_ready"])
        self.assertFalse(audit["freeze_ready"])
        self.assertEqual(audit["scope_deviation"], "two_family_pilot")
        self.assertEqual(audit["reserved"][0]["reason"], "active C50/C51 workstream")
        self.assertFalse(audit["downloads_attempted"])

    def test_marks_corrupt_and_missing_model_files_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corrupt = _pin(root, "corrupt", b"weights-original", "corrupt/model.bin")
            (root / "corrupt/model.bin").write_bytes(b"weights-corrupt!")
            missing = {
                "id": "missing",
                "revision": "missing-revision",
                "hidden_dim": 8,
                "num_layers": 4,
                "files": {
                    "weights": {
                        "path": "missing/model.bin",
                        "size": 5,
                        "sha256": hashlib.sha256(b"valid").hexdigest(),
                    }
                },
            }

            audit = relay_atlas_audit.audit_models(root, pins={"corrupt": corrupt, "missing": missing})

        self.assertEqual(audit["eligible"], [])
        reasons = {item["id"]: [error["reason"] for error in item["errors"]] for item in audit["unavailable"]}
        self.assertIn("sha256_mismatch", reasons["corrupt"])
        self.assertIn("missing_file", reasons["missing"])

    def test_audit_never_attempts_network_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pins = {"family-a": _pin(root, "family-a", b"weights-a", "a/model.bin")}
            with patch("urllib.request.urlopen", side_effect=AssertionError("network access is forbidden")) as urlopen:
                audit = relay_atlas_audit.audit_models(root, pins=pins)

        urlopen.assert_not_called()
        self.assertEqual(audit["eligible_count"], 1)

    def test_public_cell_seed_preserves_existing_digest(self):
        expected = int.from_bytes(hashlib.sha256(b"20261227|pair|cell").digest()[:8], "little")
        self.assertEqual(relay_atlas_core.cell_seed(20261227, "pair|cell"), expected)
        self.assertEqual(relay_atlas_core._cell_seed(20261227, "pair|cell"), expected)


if __name__ == "__main__":
    unittest.main()
