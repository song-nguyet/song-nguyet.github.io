#!/usr/bin/env python3
"""Tests for bench/verify_signature_docs.py.

Synthetic fixtures live in temporary directories and never touch the real
repository. The final CLI test runs the gate plus tests against the real
checkout so CI also guards the committed C39-C47 documentation pins.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import contextlib
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import verify_signature_docs as vsd  # noqa: E402

RUNNER_TEMPLATE = """#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from causal_relay_stats import file_sha256
from shared_consts import BASE, ITEMS, LIMIT, NESTED

LABEL = {label!r}
SEEDS = (101, 102)
FLAGS = [BASE, LIMIT]


def compute_run_signature() -> str:
    payload = {{
        "script_sha256": file_sha256(Path(__file__)),
        "v2_split_sha256": {split_sha!r},
        "label": LABEL,
        "seeds": SEEDS,
        "flags": list(FLAGS),
        "items": list(ITEMS),
        "nested": NESTED,
        "base_plus_one": BASE + 1,
    }}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
"""

HELPER_BASE = """BASE = 5
LIMIT = 2 ** 3
"""

SHARED_CONSTS = """from helper_base import BASE, LIMIT

ITEMS = ("alpha", "beta")
NESTED = {"z": [1, 2], "a": ("x", "y")}
"""

STATS_STUB = """def file_sha256(path):
    raise AssertionError("runner must not be imported or executed")
"""

SPLIT_SHA = "a" * 64


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _manual_signature(runner_path: Path, claim: str) -> str:
    payload = {
        "script_sha256": hashlib.sha256(runner_path.read_bytes()).hexdigest(),
        "v2_split_sha256": SPLIT_SHA,
        "label": claim,
        "seeds": (101, 102),
        "flags": [5, 8],
        "items": ["alpha", "beta"],
        "nested": {"z": [1, 2], "a": ("x", "y")},
        "base_plus_one": 6,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _bullet(spec: dict[str, object]) -> str:
    claim = spec["claim"]
    study = spec["study"]
    executed = spec["executed_signature"]
    current = spec["current_signature"]
    sha = spec["runner_sha256"]
    audit = spec.get("audit_head")
    audit_part = f", audit HEAD `{audit}`" if audit else ""
    return (
        f"> - **`{claim}` / `{study}`** (pre-registered `aaaaaaa`): "
        f"executed/report `{executed}` -> current runner signature `{current}` "
        f"(runner SHA-256 `{sha}`{audit_part})."
    )


def _c42_pin_line(spec: dict[str, object], prefix: str) -> str:
    return (
        f"{prefix} **`C42` (`CAUSAL-RELAY-19`)** (`sig={spec['executed_signature']}`; "
        f"post-`db35c7d` audit HEAD `{spec['audit_head']}` yields `{spec['current_signature']}` "
        f"due to `_sibling_repo()`, runner SHA-256 `{spec['runner_sha256']}`)."
    )


def build_fixture(root: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Create a synthetic 3-claim repo (C39, C42, C44) with docs and reports."""
    bench = root / "bench"
    _write(bench / "helper_base.py", HELPER_BASE)
    _write(bench / "shared_consts.py", SHARED_CONSTS)
    _write(bench / "causal_relay_stats.py", STATS_STUB)

    raw_specs: list[dict[str, object]] = [
        {
            "claim": "C39",
            "study": "CAUSAL-RELAY-16",
            "runner": "bench/run_causal_relay16_qs_midlayers.py",
            "report": "bench/causal_relay_16_report.json",
            "executed_signature": "aaaaaaaaaaaaaaaa",
            "audit_head": "d8d6253",
        },
        {
            "claim": "C42",
            "study": "CAUSAL-RELAY-19",
            "runner": "bench/run_causal_relay19_depth_restoration.py",
            "report": "bench/causal_relay_19_report.json",
            "executed_signature": "bbbbbbbbbbbbbbbb",
            "audit_head": "d8d6253",
            "check_roadmap_research": True,
        },
        {
            "claim": "C44",
            "study": "CAUSAL-RELAY-21",
            "runner": "bench/run_causal_relay21_sq_depth_restoration.py",
            "report": "bench/causal_relay_21_report.json",
            "executed_signature": "cccccccccccccccc",
        },
    ]
    specs: list[dict[str, object]] = []
    for raw in raw_specs:
        spec = dict(raw)
        runner_path = root / str(spec["runner"])
        _write(
            runner_path,
            RUNNER_TEMPLATE.format(label=spec["claim"], split_sha=SPLIT_SHA),
        )
        spec["runner_sha256"] = hashlib.sha256(runner_path.read_bytes()).hexdigest()
        spec["current_signature"] = _manual_signature(runner_path, str(spec["claim"]))
        _write(
            root / str(spec["report"]),
            json.dumps(
                {
                    "study_id": spec["study"],
                    "run_signature": spec["executed_signature"],
                },
                indent=2,
            )
            + "\n",
        )
        specs.append(spec)

    repro_lines = [
        "# Reproducing Baseline 2026 — fixture",
        "",
        "> **Portability commit `db35c7d` `run_signature` shift:** pinned to audit HEAD `d8d6253`:",
    ]
    repro_lines.extend(_bullet(spec) for spec in specs)
    repro_lines.append("> - **`C48` / `CAUSAL-RELAY-25`** (out-of-scope fixture): matches `HEAD`.")
    _write(root / "REPRO.md", "\n".join(repro_lines) + "\n")

    c42 = next(spec for spec in specs if spec["claim"] == "C42")
    _write(
        root / "ROADMAP.md",
        "# Roadmap fixture\n\n" + _c42_pin_line(c42, "- Pre-registered plans:") + "\n",
    )
    _write(
        root / "RESEARCH_PROGRAM_2027.md",
        "# Research program fixture\n\n"
        + _c42_pin_line(c42, "Shipped `C41` and pre-registered:")
        + "\n",
    )
    return specs, {"c42": c42}


def _replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise AssertionError(f"fixture mutation anchor count != 1 in {path}: {old!r}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def _errors_for(root: Path, specs: list[dict[str, object]]) -> list[str]:
    errors, _results = vsd.check_repo(root, specs)
    return errors


class EvaluateSignatureTests(unittest.TestCase):
    def test_fixture_signature_matches_independent_manual_calculation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs, _ = build_fixture(root)
            for spec in specs:
                signature, runner_sha, payload = vsd.compute_runner_signature(
                    root / str(spec["runner"])
                )
                self.assertEqual(signature, spec["current_signature"])
                self.assertEqual(runner_sha, spec["runner_sha256"])
                self.assertEqual(payload["script_sha256"], spec["runner_sha256"])
                self.assertEqual(payload["flags"], [5, 8])
                self.assertEqual(payload["base_plus_one"], 6)
                self.assertEqual(payload["items"], ["alpha", "beta"])
                self.assertEqual(payload["nested"], {"z": [1, 2], "a": ("x", "y")})

    def test_unsupported_return_formula_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = Path(tmp) / "runner.py"
            _write(
                runner,
                "import hashlib\nimport json\n\n"
                "def compute_run_signature():\n"
                "    payload = {'a': 1}\n"
                "    return hashlib.sha256(json.dumps(payload, sort_keys=False).encode('utf-8')).hexdigest()[:16]\n",
            )
            with self.assertRaises(vsd.SignatureDocError) as ctx:
                vsd.compute_runner_signature(runner)
            self.assertIn("unsupported compute_run_signature() formula", str(ctx.exception))

    def test_unresolved_payload_field_is_rejected_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = Path(tmp) / "runner.py"
            _write(
                runner,
                "import hashlib\nimport json\nfrom pathlib import Path\n\n"
                "def compute_x():\n"
                "    return 1\n\n"
                "def compute_run_signature():\n"
                "    payload = {'script_sha256': file_sha256(Path(__file__)), 'x': compute_x()}\n"
                "    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()[:16]\n",
            )
            with self.assertRaises(vsd.SignatureDocError) as ctx:
                vsd.compute_runner_signature(runner)
            self.assertIn("unresolved payload field(s) ['x']", str(ctx.exception))

    def test_file_sha_helper_requires_path_dunder_file_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = Path(tmp) / "runner.py"
            _write(
                runner,
                "import hashlib\nimport json\n\n"
                "def compute_run_signature():\n"
                "    payload = {'script_sha256': file_sha256('other.txt')}\n"
                "    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()[:16]\n",
            )
            with self.assertRaises(vsd.SignatureDocError) as ctx:
                vsd.compute_runner_signature(runner)
            self.assertIn("script_sha256", str(ctx.exception))


class CheckRepoFailureTests(unittest.TestCase):
    def test_good_fixture_passes_and_out_of_scope_head_wording_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs, _ = build_fixture(root)
            errors, results = vsd.check_repo(root, specs)
            self.assertEqual(errors, [])
            self.assertEqual([r["claim"] for r in results], ["C39", "C42", "C44"])
            self.assertTrue(all("computed_signature" in r for r in results))

    def test_report_signature_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs, _ = build_fixture(root)
            report = root / "bench/causal_relay_19_report.json"
            _replace_once(report, '"bbbbbbbbbbbbbbbb"', '"0000000000000000"')
            errors = _errors_for(root, specs)
            self.assertTrue(
                any("[report:C42]" in e and "pinned executed/report signature" in e for e in errors),
                errors,
            )

    def test_stale_head_wording_in_repro_bullet_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs, _ = build_fixture(root)
            repro = root / "REPRO.md"
            line = _bullet(specs[2])
            _replace_once(repro, line, line[:-2] + " matches `HEAD`.")
            errors = _errors_for(root, specs)
            self.assertTrue(
                any("[doc] REPRO.md C44" in e and "stale bare HEAD" in e for e in errors),
                errors,
            )

    def test_missing_runner_sha_in_repro_bullet_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs, _ = build_fixture(root)
            repro = root / "REPRO.md"
            sha = str(specs[2]["runner_sha256"])
            _replace_once(repro, f"runner SHA-256 `{sha}`", "runner SHA-256 missing")
            errors = _errors_for(root, specs)
            self.assertTrue(
                any(
                    "[doc] REPRO.md C44" in e
                    and f"missing required pin token '{sha}'" in e
                    for e in errors
                ),
                errors,
            )

    def test_stale_head_language_in_roadmap_and_research_fails(self) -> None:
        for rel in ("ROADMAP.md", "RESEARCH_PROGRAM_2027.md"):
            with self.subTest(rel=rel), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                specs, _ = build_fixture(root)
                _replace_once(
                    root / rel,
                    "audit HEAD `d8d6253` yields",
                    "`HEAD` yields",
                )
                errors = _errors_for(root, specs)
                self.assertTrue(
                    any(f"[doc] {rel} C42" in e and "stale bare HEAD" in e for e in errors),
                    errors,
                )
                self.assertTrue(
                    any(
                        f"[doc] {rel} C42" in e
                        and "missing required pin token 'audit HEAD `d8d6253`'" in e
                        for e in errors
                    ),
                    errors,
                )

    def test_missing_runner_sha_in_roadmap_and_research_fails(self) -> None:
        for rel in ("ROADMAP.md", "RESEARCH_PROGRAM_2027.md"):
            with self.subTest(rel=rel), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                specs, _ = build_fixture(root)
                sha = str(specs[1]["runner_sha256"])
                _replace_once(root / rel, f"runner SHA-256 `{sha}`", "runner SHA-256 missing")
                errors = _errors_for(root, specs)
                self.assertTrue(
                    any(
                        f"[doc] {rel} C42" in e and f"missing required pin token '{sha}'" in e
                        for e in errors
                    ),
                    errors,
                )

    def test_runner_source_change_triggers_drift_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs, _ = build_fixture(root)
            runner = root / "bench/run_causal_relay21_sq_depth_restoration.py"
            _replace_once(runner, "FLAGS = [BASE, LIMIT]", "FLAGS = [BASE, LIMIT, 7]")
            errors = _errors_for(root, specs)
            drift_errors = [e for e in errors if e.startswith("[drift:C44]")]
            self.assertGreaterEqual(len(drift_errors), 2, errors)
            self.assertTrue(any("runner SHA-256" in e for e in drift_errors), errors)
            self.assertTrue(any("compute_run_signature()" in e for e in drift_errors), errors)
            self.assertTrue(all("update docs and CLAIM_SPECS pins" in e for e in drift_errors))

    def test_missing_required_docs_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs, _ = build_fixture(root)
            (root / "ROADMAP.md").unlink()
            errors = _errors_for(root, specs)
            self.assertIn("[doc] missing required doc ROADMAP.md", errors)


class CliTests(unittest.TestCase):
    def test_cli_real_repo_passes_with_internal_scope_wording(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(BENCH_DIR / "verify_signature_docs.py"),
                "--root",
                str(REPO_ROOT),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("SIGNATURE DOC DRIFT CHECK", proc.stdout)
        self.assertIn("Not an independent reproduction", proc.stdout)
        self.assertIn("External independent reproductions: 0", proc.stdout)
        self.assertIn("C39-C47 remain internal_self_reported", proc.stdout)
        self.assertIn("Phase 0 is not complete", proc.stdout)
        self.assertIn("RESULT: PASS (9 runner signatures recomputed", proc.stdout)
        self.assertIn("external independent reproductions remain 0", proc.stdout)

    def test_cli_missing_root_returns_nonzero(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = vsd.main(["--root", "/definitely/not/a/real/repo-root"])
        self.assertEqual(code, 1)
        self.assertIn("--root is not a directory", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
