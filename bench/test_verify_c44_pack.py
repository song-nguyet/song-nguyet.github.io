#!/usr/bin/env python3
"""Tests for the offline C44 clean-room pack validator.

Fixtures are tiny temporary hubs/reports only: no real model files,
no network, and no modification of the real repo.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent

if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from verify_c44_pack import EXPECTED_PRODUCER_IDS, main, verify_pack  # noqa: E402

RUNNER_PATH = "bench/run_causal_relay21_sq_depth_restoration.py"
BASELINE_PATH = "repro/baseline_v5_metrics.json"
SPLIT_FILES = [
    "relay_contextual_audit_v2.json",
    "relay_oot_paraphrase_v1.json",
    "relay_neutral_align_v1.json",
]
QWEN_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
SMOLLM2_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
AGGREGATE_KEYS = {
    "H1": "H1_ctx_anc_S18_Q12_minus_Q20_dsym",
    "H2": "H2_neg_pol_S18_Q12_minus_Q20_dsym",
    "H3": "H3_v2_S12_orth_Q12_dsym",
    "H4": "H4_v2_S18_Q12_minus_nosnd_logp",
}
EXPECTED_MEANS = {
    "H1": (2.684169, 2.537794, 2.830544),
    "H2": (0.344603, 0.177162, 0.512044),
    "H3": (1.464513, 1.248774, 1.680251),
    "H4": (6.868652, 6.561944, 7.175360),
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _canonical_sha256(obj: object) -> str:
    payload = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _file_entry(root: Path, rel_path: str) -> dict:
    path = root / rel_path
    return {
        "path": rel_path,
        "sha256": _sha256_file(path),
        "size": path.stat().st_size,
    }


def _make_hub(root: Path) -> Path:
    hub = root / "hub"
    (hub / "bench" / "splits").mkdir(parents=True)
    (hub / "repro").mkdir(parents=True)

    runner = hub / RUNNER_PATH
    runner.parent.mkdir(parents=True, exist_ok=True)
    runner.write_text("# fixture runner\n", encoding="utf-8")

    sums_lines = []
    for name in SPLIT_FILES:
        obj = {"fixture_split": name, "items": [{"id": "a"}]}
        _write_json(hub / "bench" / "splits" / name, obj)
        sums_lines.append(f"{_canonical_sha256(obj)}  {name}")
    (hub / "bench" / "splits" / "SHA256SUMS").write_text(
        "\n".join(sums_lines) + "\n", encoding="utf-8"
    )

    _write_json(
        hub / BASELINE_PATH,
        {
            "hf_revisions": {
                "Qwen/Qwen2.5-0.5B": {"revision": QWEN_REVISION},
                "HuggingFaceTB/SmolLM2-135M": {"revision": SMOLLM2_REVISION},
            }
        },
    )
    return hub


def _make_manifest(hub: Path) -> dict:
    files = [_file_entry(hub, RUNNER_PATH)]
    files.append(_file_entry(hub, BASELINE_PATH))
    splits = {}
    for name in SPLIT_FILES:
        rel_path = f"bench/splits/{name}"
        files.append(_file_entry(hub, rel_path))
        obj = json.loads((hub / rel_path).read_text(encoding="utf-8"))
        splits[name] = _canonical_sha256(obj)

    dummy_file = {
        "url": "https://example.invalid/fixture",
        "sha256": "0" * 64,
        "size": 1,
    }
    return {
        "schema": "neuralese.c44-cleanroom-manifest.v1",
        "claim": "C44",
        "study_id": "CAUSAL-RELAY-21",
        "run_signature": "fixture-signature",
        "hub_ref": "a" * 40,
        "jko_ref": "83b9416650e1b02816496b8c913aa9ac88a91d00",
        "files": files,
        "splits": splits,
        "hf": {
            "Qwen/Qwen2.5-0.5B": {
                "revision": QWEN_REVISION,
                "files": {
                    "config.json": dict(dummy_file),
                    "tokenizer.json": dict(dummy_file),
                    "model.safetensors": dict(dummy_file),
                },
            },
            "HuggingFaceTB/SmolLM2-135M": {
                "revision": SMOLLM2_REVISION,
                "files": {
                    "model.safetensors": dict(dummy_file),
                    "tokenizer.json": dict(dummy_file),
                },
            },
        },
        "expected": {
            "seeds": [24101, 24102, 24103, 24104, 24105],
            "thresholds": {"H1": 1.0, "H2": 0.3, "H3": 0.5, "H4": 1.0},
            "hypotheses": {
                h: {
                    "aggregate_key": AGGREGATE_KEYS[h],
                    "mean": EXPECTED_MEANS[h][0],
                    "ci95_low": EXPECTED_MEANS[h][1],
                    "ci95_high": EXPECTED_MEANS[h][2],
                    "positive_seeds": 5,
                    "supported": True,
                }
                for h in ("H1", "H2", "H3", "H4")
            },
            "known_limits": {
                "EXP_oot_S18_Q12_minus_Q20_dsym": -0.264362,
                "EXP_oot_S18_Q12_minus_Q20_logp": -0.402178,
            },
        },
        "tolerances": {
            "abs_mean_tol": {"H1": 0.30, "H2": 0.20, "H3": 0.30, "H4": 0.40}
        },
        "producers": [
            {"id": pid, "command": "python3 fixture", "outputs": []}
            for pid in EXPECTED_PRODUCER_IDS
        ],
        "limits": ["fixture limit"],
        "runtime_reference_seconds": 2577.05,
    }


def _make_report() -> dict:
    aggregates = {}
    for h, key in AGGREGATE_KEYS.items():
        mean, low, high = EXPECTED_MEANS[h]
        aggregates[key] = {
            "seed_t_ci95": {"mean": mean, "low": low, "high": high},
            "positive_seeds": 5,
        }
    return {
        "schema": "causal-relay-audit/21.0",
        "study_id": "CAUSAL-RELAY-21",
        "run_signature": "fixture-signature",
        "evidence_class": "internal_self_reported",
        "design": {
            "seeds": [24101, 24102, 24103, 24104, 24105],
            "thresholds_nats": {"H1": 1.0, "H2": 0.3, "H3": 0.5, "H4": 1.0},
        },
        "aggregates": aggregates,
        "hypotheses": {
            h: {"supported": True, "positive_seeds": 5}
            for h in ("H1", "H2", "H3", "H4")
        },
    }


class VerifyC44PackTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.hub = _make_hub(self.root)
        self.manifest = _make_manifest(self.hub)
        self.report_path = self.root / "report.json"
        _write_json(self.report_path, _make_report())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_report(self, report: dict) -> Path:
        _write_json(self.report_path, report)
        return self.report_path

    def test_good_fixture_passes(self) -> None:
        result = verify_pack(
            self.manifest, hub_root=self.hub, report_path=self.report_path
        )
        self.assertEqual(result["verdict"], "pass", result)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["evidence_class"], "internal_self_reported")

    def test_wrong_runner_hash_fails(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        for entry in manifest["files"]:
            if entry["path"] == RUNNER_PATH:
                entry["sha256"] = "0" * 64
        result = verify_pack(
            manifest, hub_root=self.hub, report_path=self.report_path
        )
        self.assertEqual(result["verdict"], "fail")
        self.assertTrue(
            any(RUNNER_PATH in error for error in result["errors"]), result
        )

    def test_split_sha_mismatch_fails(self) -> None:
        sums_path = self.hub / "bench" / "splits" / "SHA256SUMS"
        text = sums_path.read_text(encoding="utf-8").replace(
            self.manifest["splits"]["relay_contextual_audit_v2.json"], "0" * 64
        )
        sums_path.write_text(text, encoding="utf-8")
        result = verify_pack(
            self.manifest, hub_root=self.hub, report_path=self.report_path
        )
        self.assertEqual(result["verdict"], "fail")
        self.assertTrue(
            any(
                "relay_contextual_audit_v2.json" in error
                for error in result["errors"]
            ),
            result,
        )

    def test_h2_mean_outside_tolerance_fails(self) -> None:
        report = _make_report()
        key = AGGREGATE_KEYS["H2"]
        report["aggregates"][key]["seed_t_ci95"]["mean"] += 1.0
        result = verify_pack(
            self.manifest,
            hub_root=self.hub,
            report_path=self._write_report(report),
        )
        self.assertEqual(result["verdict"], "fail")
        self.assertTrue(any("H2" in error for error in result["errors"]), result)

    def test_supported_flag_mismatch_fails(self) -> None:
        report = _make_report()
        report["hypotheses"]["H2"]["supported"] = False
        result = verify_pack(
            self.manifest,
            hub_root=self.hub,
            report_path=self._write_report(report),
        )
        self.assertEqual(result["verdict"], "fail")
        self.assertTrue(
            any(
                "H2" in error and "supported" in error
                for error in result["errors"]
            ),
            result,
        )

    def test_internal_label_never_external(self) -> None:
        result = verify_pack(
            self.manifest, hub_root=self.hub, report_path=self.report_path
        )
        self.assertEqual(result["evidence_class"], "internal_self_reported")
        self.assertNotIn("external", result["evidence_class"])

        report = _make_report()
        report["evidence_class"] = "external_reproduced"
        result = verify_pack(
            self.manifest,
            hub_root=self.hub,
            report_path=self._write_report(report),
        )
        self.assertEqual(result["evidence_class"], "internal_self_reported")
        self.assertEqual(result["verdict"], "fail")

    def test_missing_producer_fails(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["producers"] = manifest["producers"][:-1]
        result = verify_pack(
            manifest, hub_root=self.hub, report_path=self.report_path
        )
        self.assertEqual(result["verdict"], "fail")
        self.assertTrue(
            any("producers" in error for error in result["errors"]), result
        )

    def test_ci_non_overlap_fails(self) -> None:
        report = _make_report()
        key = AGGREGATE_KEYS["H1"]
        report["aggregates"][key]["seed_t_ci95"]["low"] = 100.0
        report["aggregates"][key]["seed_t_ci95"]["high"] = 101.0
        result = verify_pack(
            self.manifest,
            hub_root=self.hub,
            report_path=self._write_report(report),
        )
        self.assertEqual(result["verdict"], "fail")
        self.assertTrue(any("H1" in error for error in result["errors"]), result)

    def test_reference_files_not_gated(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["expected"]["reference_files"] = {
            "report": {
                "path": RUNNER_PATH,
                "sha256": "0" * 64,
                "size": 999999,
            }
        }
        result = verify_pack(
            manifest, hub_root=self.hub, report_path=self.report_path
        )
        self.assertEqual(result["verdict"], "pass", result)
        self.assertTrue(result["warnings"], result)

    def test_missing_model_revision_fails(self) -> None:
        for mutate in ("missing", "null"):
            with self.subTest(mutate=mutate):
                manifest = copy.deepcopy(self.manifest)
                entry = manifest["hf"]["Qwen/Qwen2.5-0.5B"]
                if mutate == "missing":
                    del entry["revision"]
                else:
                    entry["revision"] = None
                result = verify_pack(
                    manifest, hub_root=self.hub, report_path=self.report_path
                )
                self.assertEqual(result["verdict"], "fail", result)
                self.assertTrue(
                    any(
                        "hf.Qwen/Qwen2.5-0.5B.revision" in error
                        for error in result["errors"]
                    ),
                    result,
                )

    def test_non_mapping_report_fails(self) -> None:
        self.report_path.write_text("[]\n", encoding="utf-8")
        result = verify_pack(
            self.manifest, hub_root=self.hub, report_path=self.report_path
        )
        self.assertEqual(result["verdict"], "fail", result)
        self.assertTrue(
            any("report" in error for error in result["errors"]), result
        )

    def test_nan_mean_report_fails(self) -> None:
        report = _make_report()
        key = AGGREGATE_KEYS["H2"]
        report["aggregates"][key]["seed_t_ci95"]["mean"] = float("nan")
        result = verify_pack(
            self.manifest,
            hub_root=self.hub,
            report_path=self._write_report(report),
        )
        self.assertEqual(result["verdict"], "fail", result)
        self.assertTrue(any("H2" in error for error in result["errors"]), result)

    def test_nan_tolerance_fails(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["tolerances"]["abs_mean_tol"]["H2"] = float("nan")
        result = verify_pack(
            manifest, hub_root=self.hub, report_path=self.report_path
        )
        self.assertEqual(result["verdict"], "fail", result)
        self.assertTrue(
            any(
                "tolerances.abs_mean_tol.H2" in error
                for error in result["errors"]
            ),
            result,
        )

    def test_cli_exit_codes(self) -> None:
        manifest_path = self.hub / "repro" / "c44" / "manifest.json"
        _write_json(manifest_path, self.manifest)
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(
                [
                    "--manifest",
                    str(manifest_path),
                    "--report",
                    str(self.report_path),
                ]
            )
        self.assertEqual(code, 0)

        bad = copy.deepcopy(self.manifest)
        bad["producers"] = bad["producers"][:-1]
        _write_json(manifest_path, bad)
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(
                [
                    "--manifest",
                    str(manifest_path),
                    "--report",
                    str(self.report_path),
                ]
            )
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
