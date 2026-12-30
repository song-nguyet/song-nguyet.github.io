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
from bench.test_translator_measure import (
    QWEN,
    SMOLLM,
    _models as fake_models,
    _neutral_corpus,
    _suite as fake_suite,
    _vocab_embeddings,
)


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


def _audit_for_models(models):
    eligible = []
    for model_id, model in sorted(models.items()):
        eligible.append({
            "id": model_id,
            "revision": model.revision,
            "hidden_dim": model.hidden_dim,
            "num_layers": model.num_layers,
            "files": {},
        })
    return {
        "schema": runner.AUDIT_SCHEMA,
        "eligible": eligible,
        "unavailable": [],
        "reserved": [],
        "eligible_count": len(eligible),
        "minimum_eligible_for_freeze": runner.MINIMUM_ELIGIBLE_FOR_FREEZE,
        "scope_deviation": "two_family_no_unseen_pair" if len(eligible) == 2 else "insufficient_families",
        "unseen_pair_available": False,
        "freeze_ready": False,
        "downloads_attempted": False,
        "tmp_root": "/unused",
        "resources": {},
    }


class TestTranslatorPilotRunner(unittest.TestCase):
    def test_run_pilot_emits_schema_valid_report(self):
        models = fake_models()
        audit = _audit_for_models(models)
        report = runner.run_pilot(
            audit=audit,
            suite=fake_suite(),
            models=models,
            seeds=(101, 102),
            source_commit="abcdef1",
            source_layers=(1,),
            dest_layers=(2,),
            neutral_corpus=_neutral_corpus(),
            vocab_embeddings=_vocab_embeddings(),
        )
        self.assertEqual(runner.validate_result(report), [])
        self.assertEqual(report["schema_version"], "neuralese-big-bet-result-v1")
        self.assertEqual(report["study_id"], "DRAFT-UNIVERSAL-TRANSLATOR")
        self.assertEqual(report["status"], "pilot")
        self.assertEqual(report["evidence_class"], "internal_self_reported")
        self.assertIs(report["development_only"], True)
        self.assertIs(report["confirmatory_claim"], False)
        self.assertIn("two_family_no_unseen_pair", report["deviations"])
        self.assertEqual(report["seeds"], [101, 102])
        self.assertIn("16,384", " ".join(report["limits"]))
        self.assertIn("unseen-pair", " ".join(report["limits"]))
        self.assertEqual(report["metrics"]["cell_count"], 2 * len(runner.measure.REGIMES))
        self.assertEqual(len(report["metrics"]["cells"]), report["metrics"]["cell_count"])
        self.assertEqual(set(report["metrics"]["retention"]), {f"{QWEN}->{SMOLLM}", f"{SMOLLM}->{QWEN}"})
        for item in report["metrics"]["retention"].values():
            self.assertIn("retention", item)
            self.assertIn("defined", item["retention"])
            self.assertEqual(len(item["per_seed"]), 2)
        self.assertTrue(report["artifacts"])
        self.assertEqual(report["split"]["split_sha256"], runner.measure.canonical_json_sha256(fake_suite()))


    def test_default_seeds_match_plan(self):
        self.assertEqual(
            tuple(runner.PILOT_SEEDS),
            (20261230, 20261231, 20260101, 20260102, 20260103),
        )
        self.assertEqual(tuple(runner.measure.PILOT_SEEDS), tuple(runner.PILOT_SEEDS))

    def test_one_or_zero_eligible_family_raises(self):
        models = fake_models()
        audit = _audit_for_models(models)
        audit["eligible"] = audit["eligible"][:1]
        audit["eligible_count"] = 1
        with self.assertRaises(ValueError):
            runner.run_pilot(
                audit=audit, suite=fake_suite(), models=models,
                seeds=(1,), source_commit="abcdef1",
                neutral_corpus=_neutral_corpus(), vocab_embeddings=_vocab_embeddings(),
            )
        audit["eligible"] = []
        audit["eligible_count"] = 0
        with self.assertRaises(ValueError):
            runner.run_pilot(
                audit=audit, suite=fake_suite(), models=models,
                seeds=(1,), source_commit="abcdef1",
                neutral_corpus=_neutral_corpus(), vocab_embeddings=_vocab_embeddings(),
            )

    def test_missing_or_incorrect_pinned_embedding_sha_raises_before_fit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models = fake_models()
            audit = _audit_for_models(models)
            with self.assertRaises(FileNotFoundError):
                runner.run_pilot(
                    audit=audit, suite=fake_suite(), models=models,
                    seeds=(1,), source_commit="abcdef1",
                    source_layers=(1,), dest_layers=(2,),
                    neutral_corpus=_neutral_corpus(),
                    embedding_cache_dir=root,
                )
            self.assertEqual(sum(m.logprob_calls for m in models.values()), 0)
            matched = [[f"w{i}", i, i, i] for i in range(10)]
            (root / "matched3_16384.json").write_text(json.dumps(matched), encoding="utf-8")
            import numpy as np
            np.save(root / "qwen25_05b_emb_16384.npy", np.zeros((10, 8), dtype=np.float32))
            np.save(root / "smollm2_135m_emb_16384.npy", np.zeros((10, 6), dtype=np.float32))
            pins = {}
            for name in runner.measure.R1_FILES:
                data = (root / name).read_bytes()
                pins[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            pins["matched3_16384.json"]["sha256"] = "f" * 64
            with self.assertRaises(ValueError):
                runner.run_pilot(
                    audit=audit, suite=fake_suite(), models=models,
                    seeds=(1,), source_commit="abcdef1",
                    source_layers=(1,), dest_layers=(2,),
                    neutral_corpus=_neutral_corpus(),
                    embedding_cache_dir=root, embedding_pins=pins,
                )
            self.assertEqual(sum(m.logprob_calls for m in models.values()), 0)
            self.assertEqual(sum(m.boundary_calls for m in models.values()), 0)

    def test_invalid_source_commit_raises(self):
        models = fake_models()
        audit = _audit_for_models(models)
        with self.assertRaises(ValueError):
            runner.run_pilot(
                audit=audit, suite=fake_suite(), models=models,
                seeds=(1,), source_commit="NOT-A-COMMIT",
                neutral_corpus=_neutral_corpus(), vocab_embeddings=_vocab_embeddings(),
            )


if __name__ == "__main__":
    unittest.main()
