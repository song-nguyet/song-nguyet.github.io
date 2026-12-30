from __future__ import annotations

import importlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from bench import relay_atlas_audit, relay_atlas_probe, translator_dev_data

_REPO_BENCH = Path(__file__).resolve().parent
_SPLITS_DIR = _REPO_BENCH / "splits"
_ATLAS_SUITE = _REPO_BENCH / "relay_atlas_dev_suite_v1.json"


def _cached_tokenizer_paths() -> tuple[Path | None, Path | None]:
    root = Path(os.environ.get("TMPDIR", Path.home() / "tmp"))
    paths = []
    for key in ("smollm2_135m", "qwen25_05b"):
        rel = relay_atlas_audit.DEFAULT_PINS[key]["files"]["tokenizer"]["path"]
        candidate = root / rel
        paths.append(candidate if candidate.is_file() else None)
    return paths[0], paths[1]


_SMOLLM2_TOKENIZER, _QWEN_TOKENIZER = _cached_tokenizer_paths()
_BOTH_TOKENIZERS_CACHED = _SMOLLM2_TOKENIZER is not None and _QWEN_TOKENIZER is not None


class TestTranslatorDevData(unittest.TestCase):
    def test_builds_exact_counts_and_fresh_families(self):
        suite = translator_dev_data.build_suite()
        self.assertEqual(suite["schema"], "neuralese.translator-dev-suite.v1")
        self.assertEqual(suite["seed"], 20261230)
        families = suite["task_families"]
        self.assertEqual(families, ["month_step", "number_math", "antonym_pair", "rank_step"])
        self.assertEqual(len(families), 4)
        self.assertEqual(len(set(families)), 4)
        self.assertFalse(set(families) & translator_dev_data.FORBIDDEN_FAMILIES)
        self.assertEqual(len(suite["items"]), 32)
        self.assertEqual(len({item["id"] for item in suite["items"]}), 32)
        self.assertEqual(len({item["scenario_id"] for item in suite["items"]}), 16)
        for family in families:
            self.assertEqual(len([item for item in suite["items"] if item["family"] == family]), 8)
            self.assertEqual(
                len({item["scenario_id"] for item in suite["items"] if item["family"] == family}),
                4,
            )
        for scenario_id in {item["scenario_id"] for item in suite["items"]}:
            pair = [item for item in suite["items"] if item["scenario_id"] == scenario_id]
            self.assertEqual(len(pair), 2)
            self.assertEqual(pair[0]["target"], pair[1]["alternate"])
            self.assertEqual(pair[1]["target"], pair[0]["alternate"])
        for item in suite["items"]:
            self.assertIn(item["target"], suite["answer_sets"][item["family"]])
            self.assertIn(item["alternate"], suite["answer_sets"][item["family"]])

    def test_rebuild_is_deterministic_and_matches_committed_json(self):
        first = translator_dev_data.build_suite()
        second = translator_dev_data.build_suite(20261230)
        self.assertEqual(first, second)
        committed = json.loads((_REPO_BENCH / "translator_dev_suite_v1.json").read_text(encoding="utf-8"))
        self.assertEqual(first, committed)
        self.assertEqual(
            translator_dev_data.canonical_sha256(first),
            translator_dev_data.canonical_sha256(committed),
        )

    def test_rejects_duplicate_ids_and_normalized_prompts(self):
        suite = translator_dev_data.build_suite()
        suite["items"][1]["id"] = suite["items"][0]["id"]
        duplicate_prompt = "  " + suite["items"][0]["sender_prompt"].upper() + "  "
        suite["items"][2]["receiver_prompt"] = duplicate_prompt
        with tempfile.TemporaryDirectory() as tmp:
            atlas = Path(tmp) / "atlas.json"
            atlas.write_text(json.dumps({"items": []}), encoding="utf-8")
            report = translator_dev_data.scan_existing(suite, Path(tmp), atlas)
            self.assertTrue(any("duplicate item id" in error for error in report["structural_errors"]))
            self.assertTrue(any("duplicate normalized prompt" in error for error in report["structural_errors"]))
            self.assertTrue(report["in_suite_exact_duplicates"])
            with self.assertRaises(ValueError):
                translator_dev_data.assert_clean(suite, Path(tmp), atlas)

    def test_exact_and_near_matches_against_temp_split_are_rejected(self):
        suite = translator_dev_data.build_suite()
        prompt = suite["items"][0]["sender_prompt"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            atlas = tmp_path / "atlas.json"
            atlas.write_text(json.dumps({"items": []}), encoding="utf-8")

            exact_dir = tmp_path / "exact"
            exact_dir.mkdir()
            (exact_dir / "split.json").write_text(
                json.dumps({"items": [{"prompt": prompt}]}),
                encoding="utf-8",
            )
            exact_report = translator_dev_data.scan_existing(suite, exact_dir, atlas)
            self.assertTrue(exact_report["exact_matches"])
            with self.assertRaises(ValueError):
                translator_dev_data.assert_clean(suite, exact_dir, atlas)

            near_dir = tmp_path / "near"
            near_dir.mkdir()
            # Same token set with extra filler words -> distinct normalized text, Jaccard 1.0.
            near_prompt = prompt + " indeed"
            (near_dir / "split.json").write_text(
                json.dumps({"items": [{"prompt": near_prompt}]}),
                encoding="utf-8",
            )
            near_report = translator_dev_data.scan_existing(suite, near_dir, atlas)
            self.assertFalse(near_report["exact_matches"])
            self.assertTrue(near_report["near_matches"])
            self.assertTrue(all(match["jaccard"] >= 0.9 for match in near_report["near_matches"]))
            with self.assertRaises(ValueError):
                translator_dev_data.assert_clean(suite, near_dir, atlas)

    def test_match_against_atlas_suite_is_rejected(self):
        suite = translator_dev_data.build_suite()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            atlas = tmp_path / "atlas.json"
            atlas.write_text(
                json.dumps({"items": [{"sender_prompt": suite["items"][0]["receiver_prompt"]}]}),
                encoding="utf-8",
            )
            report = translator_dev_data.scan_existing(suite, tmp_path / "no-splits", atlas)
            self.assertTrue(report["exact_matches"])
            self.assertTrue(any(match["split"].startswith("atlas:") for match in report["exact_matches"]))
            with self.assertRaises(ValueError):
                translator_dev_data.assert_clean(suite, tmp_path / "no-splits", atlas)

    def test_committed_suite_has_zero_matches_against_repo_splits_and_atlas(self):
        suite = json.loads((_REPO_BENCH / "translator_dev_suite_v1.json").read_text(encoding="utf-8"))
        report = translator_dev_data.scan_existing(suite, _SPLITS_DIR, _ATLAS_SUITE)
        self.assertEqual(report["structural_errors"], [])
        self.assertEqual(report["exact_matches"], [])
        self.assertEqual(report["near_matches"], [])
        self.assertEqual(report["in_suite_exact_duplicates"], [])
        self.assertEqual(report["in_suite_near_matches"], [])
        translator_dev_data.assert_clean(suite, _SPLITS_DIR, _ATLAS_SUITE)

    @unittest.skipUnless(
        _BOTH_TOKENIZERS_CACHED,
        "both cached tokenizer files must exist under $TMPDIR",
    )
    def test_suite_answer_words_are_single_tokens_in_cached_tokenizers(self):
        suite = translator_dev_data.build_suite()
        words = sorted({
            word
            for item in suite["items"]
            for word in (item["target"], item["alternate"])
        })
        self.assertTrue(words)
        relay_atlas_probe._jko_python_path()
        tokenizer_module = importlib.import_module("full_30layer_latent_cot_benchmark")
        for tokenizer_path in (_SMOLLM2_TOKENIZER, _QWEN_TOKENIZER):
            tokenizer = tokenizer_module.ExactBPETokenizer(str(tokenizer_path))
            for word in words:
                token_id = relay_atlas_probe.require_single_token(tokenizer, word)
                self.assertIsInstance(token_id, int)
                self.assertGreaterEqual(token_id, 0)

    def test_cli_writes_clean_suite_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "suite.json"
            code = translator_dev_data.main(["--out", str(out)])
            self.assertEqual(code, 0)
            self.assertTrue(out.is_file())
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload, translator_dev_data.build_suite())
            self.assertEqual(translator_dev_data.main(["--out", str(out)]), 2)


if __name__ == "__main__":
    unittest.main()
