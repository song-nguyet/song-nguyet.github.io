#!/usr/bin/env python3
"""Fast unit tests for bench/diagnose_c15_raw_inversion.py.

All default tests are synthetic fixtures and run in well under a second.
The slow full recomputation is env-gated (C15_RUN_INTEGRATION=1) and skipped
by default; importing the diagnostic module never triggers model loading.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import numpy as np  # noqa: E402

import diagnose_c15_raw_inversion as diag  # noqa: E402


def _fake_meta(path: str, sha_char: str) -> dict:
    return {
        "path": path,
        "size_bytes": 12345,
        "sha256": sha_char * 64,
        "mtime_iso": "2026-12-26T00:00:00Z",
        "mtime_epoch": 1798243200.0,
    }


def _make_row(
    index: int,
    *,
    hit: bool,
    miss_mode: int,
    gold_added: bool,
    vocab_size_after: int,
) -> dict:
    """Build one internally consistent synthetic per-task row."""
    if hit:
        scores = np.array([0.90, 0.72, 0.55, 0.30, 0.10, -0.05], dtype=np.float32)
        gold_slot = 0
    elif miss_mode == 2:
        scores = np.array([0.88, 0.69, 0.50, 0.20, -0.10, -0.30], dtype=np.float32)
        gold_slot = 1
    else:
        scores = np.array([0.83, 0.66, 0.41, 0.22, -0.20, -0.40], dtype=np.float32)
        gold_slot = 2

    gold_id = (50000 if gold_added else 20000) + index
    distractors = iter([81000 + index * 10 + j for j in range(5)])
    candidate_ids = []
    for slot in range(6):
        candidate_ids.append(gold_id if slot == gold_slot else next(distractors))
    res = diag.analyze_scores(scores, candidate_ids, gold_id)
    token_map = {cid: f" tok{slot}" for slot, cid in enumerate(candidate_ids)}

    oracle_ids = [1000 + k for k in range(12)]
    oracle_ids[9] = gold_id
    ex_src, ex_dst, q_sub, ans = "cold", "warm", f"subject{index}", f" answer{index}"
    return {
        "index": index,
        "domain": "Synthetic",
        "ex_src": ex_src,
        "ex_dst": ex_dst,
        "q_sub": q_sub,
        "ans": ans,
        "prompt": diag.oracle_prompt(ex_src, ex_dst, q_sub),
        "oracle_ids": oracle_ids,
        "subj_pos": 9,
        "gold_id": gold_id,
        "gold_token": token_map[gold_id],
        "target_id": 7000 + index,
        "target_token": f" ans{index}",
        "pred_index": res["pred_index"],
        "pred_id": res["pred_id"],
        "pred_token": token_map[res["pred_id"]],
        "hit": res["hit"],
        "gold_rank": res["gold_rank"],
        "top1_score": res["top1_score"],
        "gold_score": res["gold_score"],
        "margin": res["margin"],
        "runner_up_index": res["runner_up_index"],
        "runner_up_id": res["runner_up_id"],
        "runner_up_token": token_map[res["runner_up_id"]],
        "runner_up_score": res["runner_up_score"],
        "runner_up_gap": res["runner_up_gap"],
        "gold_added_to_vocab": gold_added,
        "vocab_size_after_task": vocab_size_after,
    }


def make_valid_diagnostic(n_tasks: int = 16, hit_count: int = 13, growth: int = 11) -> dict:
    """Build a valid synthetic diagnostic object (13/16 default)."""
    rows = []
    running = 1024
    for i in range(n_tasks):
        added = i < growth
        if added:
            running += 1
        hit = i < hit_count
        miss_mode = 2 if (i - hit_count) % 2 == 0 else 3
        rows.append(
            _make_row(
                i,
                hit=hit,
                miss_mode=miss_mode,
                gold_added=added,
                vocab_size_after=running,
            )
        )
    additions = [
        {"task_index": r["index"], "token_id": r["gold_id"], "token": r["gold_token"]}
        for r in rows
        if r["gold_added_to_vocab"]
    ]
    return {
        "schema": diag.SCHEMA,
        "schema_version": diag.SCHEMA_VERSION,
        "kind": diag.KIND,
        "status_note": "synthetic fixture; internal diagnostics not a claim",
        "generated_at_utc": "2026-12-26T00:00:00Z",
        "script": _fake_meta("bench/diagnose_c15_raw_inversion.py", "a"),
        "inputs": {
            key: _fake_meta(f"/synthetic/{key}", chr(ord("b") + idx))
            for idx, key in enumerate(diag.REQUIRED_INPUT_KEYS)
        },
        "runtime_seconds": 1.25,
        "timings": {
            "input_metadata_seconds": 0.01,
            "module_import_seconds": 0.02,
            "bank_build_seconds": 0.5,
            "task_eval_seconds": 0.2,
            "total_computation_seconds": 1.25,
        },
        "environment": {
            "python_version": "3.14.0",
            "python_implementation": "CPython",
            "python_executable": "/usr/bin/python3",
            "numpy_version": "2.5.5",
            "platform": "synthetic-platform",
            "system": "Linux",
            "release": "synthetic",
            "machine": "synthetic",
            "processor": "synthetic",
            "cpu_count": 4,
            "tmpdir_env": "/tmp",
            "cache_base_dir": "/synthetic-cache",
            "thread_env": {name: None for name in diag.THREAD_ENV_VARS},
            "blas": {"name": "synthetic", "version": "0.0"},
        },
        "method": {
            "description": "synthetic fixture for validator tests",
            "edge_layers": [0, diag.SPLIT_LAYER],
        },
        "initial_vocab_count": 1024,
        "final_vocab_count": 1024 + growth,
        "expected_initial_vocab_count": 1024,
        "expected_final_vocab_count": 1035,
        "vocab_growth": growth,
        "vocab_additions": additions,
        "summary": diag.summarize_tasks(rows),
        "tasks": rows,
    }


class NormalizeRowsTests(unittest.TestCase):
    def test_1d_normalization(self):
        out = diag.normalize_rows(np.array([3.0, 4.0], dtype=np.float32))
        self.assertEqual(out.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(out)), 1.0, places=6)
        np.testing.assert_allclose(out, np.array([0.6, 0.8], dtype=np.float32), atol=1e-6)

    def test_zero_vector_stays_zero_and_finite(self):
        out = diag.normalize_rows(np.zeros(4, dtype=np.float32))
        np.testing.assert_array_equal(out, np.zeros(4, dtype=np.float32))
        self.assertTrue(bool(np.all(np.isfinite(out))))

    def test_2d_rows_are_unit_norm_with_zero_row_preserved(self):
        mat = np.array([[3.0, 4.0], [0.0, 0.0], [5.0, 12.0]], dtype=np.float32)
        out = diag.normalize_rows(mat)
        self.assertEqual(out.shape, mat.shape)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(out[0]), 1.0, atol=1e-6)
        np.testing.assert_allclose(out[1], np.zeros(2, dtype=np.float32))
        np.testing.assert_allclose(out[2], np.array([5.0 / 13.0, 12.0 / 13.0], dtype=np.float32), atol=1e-6)

    def test_scale_invariance(self):
        v = np.array([1.0, -2.0, 0.5, 4.0], dtype=np.float32)
        np.testing.assert_allclose(
            diag.normalize_rows(v * 9.0), diag.normalize_rows(v), atol=1e-6
        )

    def test_rejects_bad_ndim(self):
        with self.assertRaises(ValueError):
            diag.normalize_rows(np.float32(1.0))
        with self.assertRaises(ValueError):
            diag.normalize_rows(np.zeros((2, 2, 2), dtype=np.float32))


class ScoresAndArgmaxTests(unittest.TestCase):
    def test_compute_scores_values_and_dtype(self):
        bank = np.eye(3, dtype=np.float32)
        probe = np.array([0.8, 0.6, 0.0], dtype=np.float32)
        scores = diag.compute_scores(bank, probe)
        self.assertEqual(scores.shape, (3,))
        self.assertEqual(scores.dtype, np.float32)
        np.testing.assert_allclose(scores, np.array([0.8, 0.6, 0.0], dtype=np.float32), atol=1e-6)

    def test_compute_scores_errors(self):
        with self.assertRaises(ValueError):
            diag.compute_scores(np.eye(3, dtype=np.float32), np.zeros(2, dtype=np.float32))
        with self.assertRaises(ValueError):
            diag.compute_scores(np.zeros((3,), dtype=np.float32), np.zeros(3, dtype=np.float32))
        with self.assertRaises(ValueError):
            diag.compute_scores(np.zeros((0, 3), dtype=np.float32), np.zeros(3, dtype=np.float32))

    def test_analyze_scores_hit(self):
        scores = np.array([0.93, 0.71, 0.22, -0.10], dtype=np.float32)
        res = diag.analyze_scores(scores, [10, 11, 12, 13], 10)
        self.assertTrue(res["hit"])
        self.assertEqual(res["pred_id"], 10)
        self.assertEqual(res["pred_index"], 0)
        self.assertEqual(res["gold_rank"], 1)
        self.assertEqual(res["runner_up_id"], 11)
        self.assertEqual(res["runner_up_index"], 1)
        self.assertAlmostEqual(res["top1_score"], 0.93, places=6)
        self.assertAlmostEqual(res["gold_score"], 0.93, places=6)
        self.assertAlmostEqual(res["runner_up_score"], 0.71, places=6)
        self.assertAlmostEqual(res["margin"], 0.22, places=5)
        self.assertAlmostEqual(res["runner_up_gap"], 0.22, places=5)

    def test_analyze_scores_miss_rank2_and_rank3(self):
        scores = np.array([0.88, 0.69, 0.50, 0.20], dtype=np.float32)
        res2 = diag.analyze_scores(scores, [20, 21, 22, 23], 21)
        self.assertFalse(res2["hit"])
        self.assertEqual(res2["pred_id"], 20)
        self.assertEqual(res2["gold_rank"], 2)
        self.assertEqual(res2["runner_up_id"], 21)
        self.assertEqual(res2["runner_up_id"], 21)
        self.assertAlmostEqual(res2["margin"], 0.69 - 0.88, places=5)
        self.assertLess(res2["margin"], 0.0)

        res3 = diag.analyze_scores(scores, [20, 21, 22, 23], 22)
        self.assertFalse(res3["hit"])
        self.assertEqual(res3["gold_rank"], 3)
        self.assertEqual(res3["runner_up_id"], 21)
        self.assertAlmostEqual(res3["margin"], 0.50 - 0.88, places=5)
        self.assertAlmostEqual(res3["runner_up_gap"], 0.88 - 0.69, places=5)

    def test_analyze_scores_errors(self):
        scores = np.array([0.9, 0.8], dtype=np.float32)
        with self.assertRaises(ValueError):
            diag.analyze_scores(scores, [1, 2], 99)
        with self.assertRaises(ValueError):
            diag.analyze_scores(scores, [1], 1)
        with self.assertRaises(ValueError):
            diag.analyze_scores(np.array([0.9], dtype=np.float32), [1], 1)
        bad = np.array([0.9, np.nan], dtype=np.float32)
        with self.assertRaises(ValueError):
            diag.analyze_scores(bad, [1, 2], 1)

    def test_synthetic_end_to_end_hit_and_miss(self):
        bank = np.array([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        probe = np.array([0.3, 0.4, 0.1], dtype=np.float32)
        scores = diag.compute_scores(diag.normalize_rows(bank), diag.normalize_rows(probe))
        res_hit = diag.analyze_scores(scores, [101, 102, 103], 102)
        self.assertTrue(res_hit["hit"])
        self.assertEqual(res_hit["pred_id"], 102)
        self.assertEqual(res_hit["gold_rank"], 1)
        self.assertEqual(res_hit["runner_up_id"], 101)
        res_miss = diag.analyze_scores(scores, [101, 102, 103], 103)
        self.assertFalse(res_miss["hit"])
        self.assertEqual(res_miss["gold_rank"], 3)
        self.assertLess(res_miss["margin"], 0.0)


class MetricAndSummaryTests(unittest.TestCase):
    def test_compute_pct_examples(self):
        self.assertEqual(diag.compute_pct(13, 16), 81.25)
        self.assertEqual(diag.compute_pct(16, 16), 100.0)
        self.assertEqual(diag.compute_pct(0, 16), 0.0)
        self.assertEqual(diag.compute_pct(1, 3), 33.33)
        self.assertIsInstance(diag.compute_pct(13, 16), float)

    def test_compute_pct_errors(self):
        with self.assertRaises(ValueError):
            diag.compute_pct(17, 16)
        with self.assertRaises(ValueError):
            diag.compute_pct(-1, 16)
        with self.assertRaises(ValueError):
            diag.compute_pct(1, 0)
        with self.assertRaises(TypeError):
            diag.compute_pct(True, 16)  # type: ignore[arg-type]

    def test_summarize_tasks_13_of_16(self):
        obj = make_valid_diagnostic()
        s = obj["summary"]
        self.assertEqual(s["n_tasks"], 16)
        self.assertEqual(s["hit_count"], 13)
        self.assertEqual(s["pct"], 81.25)
        self.assertEqual(s["expected_rerun_pct"], 81.25)
        self.assertTrue(s["matches_rerun"])
        self.assertEqual(s["hit_indices"], list(range(13)))
        self.assertEqual(s["miss_indices"], [13, 14, 15])
        self.assertEqual(s["gold_rank_histogram"], {"1": 13, "2": 2, "3": 1})
        hit_margins = [r["margin"] for r in obj["tasks"] if r["hit"]]
        self.assertAlmostEqual(
            s["mean_margin_on_hits"], round(sum(hit_margins) / len(hit_margins), 6), places=9
        )
        self.assertGreater(s["mean_margin_on_hits"], 0.0)

    def test_summarize_tasks_mismatch_with_expected_rerun(self):
        obj = make_valid_diagnostic()
        s = diag.summarize_tasks(obj["tasks"], expected_rerun_pct=100.0)
        self.assertEqual(s["pct"], 81.25)
        self.assertEqual(s["expected_rerun_pct"], 100.0)
        self.assertFalse(s["matches_rerun"])

    def test_summarize_tasks_12_of_16(self):
        obj = make_valid_diagnostic(hit_count=12)
        s = obj["summary"]
        self.assertEqual(s["hit_count"], 12)
        self.assertEqual(s["pct"], 75.0)
        self.assertEqual(s["expected_rerun_pct"], 81.25)
        self.assertFalse(s["matches_rerun"])

    def test_summarize_tasks_empty_raises(self):
        with self.assertRaises(ValueError):
            diag.summarize_tasks([])


class VocabAndTaskSpecTests(unittest.TestCase):
    def test_register_candidate_id(self):
        ids = [10, 11, 12]
        self.assertEqual(diag.register_candidate_id(ids, 11), (False, 1))
        self.assertEqual(ids, [10, 11, 12])
        self.assertEqual(diag.register_candidate_id(ids, 99), (True, 3))
        self.assertEqual(ids, [10, 11, 12, 99])
        self.assertEqual(diag.register_candidate_id(ids, 99), (False, 3))
        self.assertEqual(ids, [10, 11, 12, 99])

    def test_vocab_append_growth_simulation_1024_to_1035(self):
        ids = list(range(1024))
        # 5 golds already present in the first 1024, 11 new golds appended in task order.
        task_gold_ids = [0, 1, 2, 5000, 3, 4, 5001, 5002, 5003, 5004, 5005, 5006, 5007, 5008, 5009, 5010]
        added_flags = []
        vocab_sizes = []
        for gold in task_gold_ids:
            added, _idx = diag.register_candidate_id(ids, gold)
            added_flags.append(added)
            vocab_sizes.append(len(ids))
        self.assertEqual(sum(added_flags), 11)
        self.assertEqual(len(ids), 1035)
        self.assertEqual(vocab_sizes[0], 1024)
        self.assertEqual(vocab_sizes[-1], 1035)
        self.assertEqual(added_flags[:5], [False, False, False, True, False])

    def test_task_specs_mapping_from_unseen_tuples(self):
        unseen = [
            ("Spatial", "cold", "warm", "north", " south"),
            ("WorldGeo", "England", "London", "France", " Paris"),
        ]
        specs = diag.task_specs_from_unseen(unseen)
        self.assertEqual(len(specs), 2)
        self.assertEqual(specs[0]["domain"], "Spatial")
        self.assertEqual(specs[0]["ex_src"], "cold")
        self.assertEqual(specs[0]["ex_dst"], "warm")
        self.assertEqual(specs[0]["q_sub"], "north")
        self.assertEqual(specs[0]["ans"], " south")
        self.assertEqual(specs[0]["prompt"], "Analogy: cold is to warm, and north is to")
        self.assertEqual(specs[1]["domain"], "WorldGeo")
        self.assertEqual(specs[1]["ex_src"], "England")
        self.assertEqual(specs[1]["ex_dst"], "London")
        self.assertEqual(specs[1]["q_sub"], "France")
        self.assertEqual(specs[1]["ans"], " Paris")
        self.assertEqual(
            specs[1]["prompt"], "Analogy: England is to London, and France is to"
        )

    def test_task_specs_rejects_bad_row_length(self):
        with self.assertRaises(ValueError):
            diag.task_specs_from_unseen([("Spatial", "cold", "warm", "north")])


class ValidatorTests(unittest.TestCase):
    def assert_invalid(self, obj, *, require_expected=True, msg_contains=None):
        with self.assertRaises(diag.DiagnosticValidationError) as cm:
            diag.validate_diagnostic(obj, require_expected=require_expected)
        if msg_contains is not None:
            self.assertIn(msg_contains, str(cm.exception))
        return cm.exception

    def test_valid_fixture_passes(self):
        obj = make_valid_diagnostic()
        self.assertTrue(diag.validate_diagnostic(obj))
        self.assertTrue(diag.validate_diagnostic(obj, require_expected=False))

    def test_valid_fixture_survives_strict_json_roundtrip(self):
        obj = make_valid_diagnostic()
        text = json.dumps(obj, allow_nan=False)
        loaded = json.loads(text, parse_constant=diag._reject_constant)
        self.assertTrue(diag.validate_diagnostic(loaded))
        self.assertEqual(loaded, obj)

    def test_mutation_tamper_summary_hit_count(self):
        obj = make_valid_diagnostic()
        obj["summary"]["hit_count"] = 14
        self.assert_invalid(obj, msg_contains="summary")

    def test_mutation_tamper_summary_pct(self):
        obj = make_valid_diagnostic()
        obj["summary"]["pct"] = 87.5
        self.assert_invalid(obj, msg_contains="summary")

    def test_mutation_tamper_expected_rerun_pct(self):
        obj = make_valid_diagnostic()
        obj["summary"]["expected_rerun_pct"] = 100.0
        self.assert_invalid(obj, msg_contains="expected_rerun_pct")

    def test_mutation_flip_one_row_hit_only(self):
        obj = make_valid_diagnostic()
        obj["tasks"][0]["hit"] = False
        exc = self.assert_invalid(obj)
        self.assertTrue(
            "summary" in str(exc) or "hit" in str(exc),
            f"unexpected error text: {exc}",
        )

    def test_mutation_flip_one_row_hit_and_recompute_summary(self):
        obj = make_valid_diagnostic()
        obj["tasks"][0]["hit"] = False
        obj["summary"] = diag.summarize_tasks(obj["tasks"])
        self.assertEqual(obj["summary"]["hit_count"], 12)
        # Row-level consistency catches the contradiction immediately; the fully
        # consistent 12/16 fixture is separately rejected by the expectation gate.
        self.assert_invalid(obj, msg_contains="hit")

    def test_mutation_change_one_hit_expectation_12_of_16(self):
        alt = make_valid_diagnostic(hit_count=12)
        self.assertEqual(alt["summary"]["hit_count"], 12)
        self.assertEqual(alt["summary"]["pct"], 75.0)
        self.assertFalse(alt["summary"]["matches_rerun"])
        self.assertEqual(alt["summary"], diag.summarize_tasks(alt["tasks"]))
        self.assert_invalid(alt, require_expected=True, msg_contains="hit_count")
        self.assertTrue(diag.validate_diagnostic(alt, require_expected=False))

    def test_mutation_inject_nan_and_infinity(self):
        obj = make_valid_diagnostic()
        obj["tasks"][0]["top1_score"] = float("nan")
        self.assert_invalid(obj, msg_contains="non-finite")

        obj2 = make_valid_diagnostic()
        obj2["runtime_seconds"] = float("inf")
        self.assert_invalid(obj2, msg_contains="non-finite")

        obj3 = make_valid_diagnostic()
        obj3["method"]["note"] = float("-inf")
        self.assert_invalid(obj3, msg_contains="non-finite")

        obj4 = make_valid_diagnostic()
        obj4["tasks"][0]["top1_score"] = float("nan")
        with self.assertRaises(ValueError):
            json.dumps(obj4, allow_nan=False)

    def test_mutation_vocab_counts_and_additions(self):
        cases = []
        obj = make_valid_diagnostic()
        obj["final_vocab_count"] = 1034
        cases.append(("final mismatch", obj))

        obj = make_valid_diagnostic()
        obj["initial_vocab_count"] = 1023
        cases.append(("initial mismatch", obj))

        obj = make_valid_diagnostic()
        obj["expected_final_vocab_count"] = 1034
        cases.append(("expected mismatch", obj))

        obj = make_valid_diagnostic()
        obj["vocab_additions"] = obj["vocab_additions"][:-1]
        cases.append(("additions length", obj))

        obj = make_valid_diagnostic()
        obj["tasks"][0]["gold_added_to_vocab"] = False
        cases.append(("added flag mismatch", obj))

        obj = make_valid_diagnostic()
        obj["tasks"][0]["vocab_size_after_task"] = 1024
        cases.append(("cumulative vocab size", obj))

        for label, bad in cases:
            with self.subTest(label=label):
                self.assert_invalid(bad)

    def test_mutation_tamper_row_fields(self):
        obj = make_valid_diagnostic()
        obj["tasks"][0]["margin"] = 0.99
        self.assert_invalid(obj, msg_contains="margin")

        obj = make_valid_diagnostic()
        obj["tasks"][0]["gold_rank"] = 2
        self.assert_invalid(obj)

        obj = make_valid_diagnostic()
        obj["tasks"][0]["subj_pos"] = 8
        self.assert_invalid(obj)

        obj = make_valid_diagnostic()
        del obj["tasks"][0]["gold_rank"]
        self.assert_invalid(obj, msg_contains="missing fields")

        obj = make_valid_diagnostic()
        obj["tasks"][1]["pred_id"] = 999999
        self.assert_invalid(obj)

    def test_mutation_tamper_metadata_and_schema(self):
        obj = make_valid_diagnostic()
        obj["inputs"]["model"]["sha256"] = "not-a-sha"
        self.assert_invalid(obj, msg_contains="sha256")

        obj = make_valid_diagnostic()
        obj["script"]["sha256"] = "0" * 63
        self.assert_invalid(obj, msg_contains="sha256")

        obj = make_valid_diagnostic()
        obj["kind"] = "claim"
        self.assert_invalid(obj, msg_contains="kind")

        obj = make_valid_diagnostic()
        obj["schema_version"] = "9.9"
        self.assert_invalid(obj, msg_contains="schema_version")

        obj = make_valid_diagnostic()
        obj["generated_at_utc"] = "2026-12-26 00:00:00"
        self.assert_invalid(obj, msg_contains="generated_at_utc")

        obj = make_valid_diagnostic()
        del obj["method"]
        self.assert_invalid(obj, msg_contains="missing top-level fields")

    def test_mutation_non_dict_root(self):
        for bad in ([], "string", 3, None):
            with self.subTest(root_type=type(bad).__name__):
                with self.assertRaises(diag.DiagnosticValidationError):
                    diag.validate_diagnostic(bad)


class StrictJsonTests(unittest.TestCase):
    def test_load_strict_json_accepts_valid_fixture(self):
        obj = make_valid_diagnostic()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "valid.json"
            path.write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")
            loaded = diag.load_strict_json(path)
        self.assertTrue(diag.validate_diagnostic(loaded))

    def test_load_strict_json_rejects_nonfinite_constants(self):
        with tempfile.TemporaryDirectory() as td:
            for const in ("NaN", "Infinity", "-Infinity"):
                with self.subTest(const=const):
                    path = Path(td) / f"bad_{const}.json"
                    path.write_text('{"schema": "x", "value": ' + const + "}", encoding="utf-8")
                    with self.assertRaises(ValueError):
                        diag.load_strict_json(path)


class OptionalIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("C15_RUN_INTEGRATION") == "1",
        "slow full recomputation disabled by default; set C15_RUN_INTEGRATION=1 to run",
    )
    def test_full_recomputation_matches_expected(self):
        cache_base = Path(os.environ.get("TMPDIR", diag.DEFAULT_CACHE_BASE))
        required = [
            cache_base / "smollm2_safetensors_cache" / "tokenizer.json",
            cache_base / "smollm2_safetensors_cache" / "model.safetensors",
            cache_base / "cross_family_safetensors_v2" / "matched3_16384.json",
        ]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            self.skipTest(f"pinned caches absent: {missing}")
        obj = diag.run_diagnostic(diag.DEFAULT_UCB_ROOT, diag.DEFAULT_JKO_ROOT, cache_base)
        diag.validate_diagnostic(obj)
        self.assertEqual(obj["summary"]["hit_count"], 13)
        self.assertEqual(obj["summary"]["pct"], 81.25)
        self.assertEqual(obj["initial_vocab_count"], 1024)
        self.assertEqual(obj["final_vocab_count"], 1035)


if __name__ == "__main__":
    unittest.main(verbosity=2)
