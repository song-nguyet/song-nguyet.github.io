#!/usr/bin/env python3
"""Fast stdlib-only tests for bench/audit_c39_c42_provenance.py.

Uses synthetic temp fixture repos (with a real temp git repository), applies
mutations to copied fixtures, and verifies the audit/validator/CLI catches each
required failure without touching the real repository.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import contextlib
import copy
import hashlib
import io
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_c39_c42_provenance as audit  # noqa: E402

FIXTURE_SPECS = {
    "C39": {
        "report": "bench/causal_relay_16_report.json",
        "figure": "assets/causal_relay_16_qs_midlayers.png",
        "script": "bench/run_causal_relay16_qs_midlayers.py",
    },
    "C40": {
        "report": "bench/causal_relay_17_report.json",
        "figure": "assets/causal_relay_17_oot_and_copyhead.png",
        "script": "bench/run_causal_relay17_oot_and_copyhead.py",
    },
    "C41": {
        "report": "bench/causal_relay_18_report.json",
        "figure": "assets/causal_relay_18_2hop_and_samefamily.png",
        "script": "bench/run_causal_relay18_2hop_and_samefamily.py",
    },
    "C42": {
        "report": "bench/causal_relay_19_report.json",
        "figure": "assets/causal_relay_19_depth_restoration.png",
        "script": "bench/run_causal_relay19_depth_restoration.py",
    },
}


def _git(root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(root)] + list(args),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def build_fixture(root: Path) -> dict:
    """Build a clean synthetic 4-claim repo with real prereg commits."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "bench").mkdir()
    (root / "assets").mkdir()
    (root / audit.PROTOCOL_AUDIT_FILENAME).write_text(
        "# Synthetic C40 Protocol Audit\n\nSynthetic timing audit fixture for C40 / CR-17.\n",
        encoding="utf-8",
    )
    data = {}
    for cid in audit.CLAIM_IDS:
        exp = audit.EXPECTED[cid]
        spec = FIXTURE_SPECS[cid]
        fi = root / spec["figure"]
        fi.write_bytes(b"\x89PNG\r\n\x1a\nsynthetic-figure-" + exp["study_num"].encode())
        fig_sha = hashlib.sha256(fi.read_bytes()).hexdigest()
        script_abs = root / spec["script"]
        script_abs.write_text(
            f"#!/usr/bin/env python3\nprint('synthetic fixture {cid}')\n",
            encoding="utf-8",
        )
        design = {
            "in_template_sha256": hashlib.sha256(b"fixture-in-template").hexdigest(),
            "seeds": list(exp["seeds"]),
            "fixed_epochs": 8,
        }
        if cid != "C39":
            design["oot_split_sha256"] = hashlib.sha256(b"fixture-oot-split").hexdigest()
        hypotheses = {}
        for hk in audit.HYPOTHESIS_KEYS:
            supported = not (cid == "C39" and hk == "H3")
            hypotheses[hk] = {
                "supported": supported,
                "failed_criteria": [] if supported else ["threshold_met"],
                "positive_seeds": 5 if supported else 0,
                "checks": {"threshold_met": supported},
            }
        report = {
            "schema": "synthetic-causal-relay-report/1.0",
            "study_id": exp["study_id"],
            "direction": "synthetic-fixture",
            "run_signature": exp["run_signature"],
            "generated_at": "2026-01-01T00:00:00Z",
            "runtime_seconds": 1.25,
            "evidence_class": "internal_self_reported",
            "environment": {
                "os": "FixtureOS",
                "cpu": "fixture64",
                "python": "3.14.0",
                "numpy": "0.0.0",
            },
            "design": design,
            "hypotheses": hypotheses,
            "figure_path": spec["figure"],
            "figure_sha256": fig_sha,
        }
        report_abs = root / spec["report"]
        report_abs.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        rep_sha = hashlib.sha256(report_abs.read_bytes()).hexdigest()
        data[cid] = {"report_sha": rep_sha, "figure_sha": fig_sha, **spec}

    _git(root, "init", "-q")
    _git(root, "config", "user.email", "fixture@example.invalid")
    _git(root, "config", "user.name", "Fixture")
    _git(root, "add", "bench", "assets", audit.PROTOCOL_AUDIT_FILENAME)
    _git(root, "commit", "-q", "-m", "synthetic base fixture")
    commits = {}
    for cid in audit.CLAIM_IDS:
        marker = root / f"prereg_{cid}.txt"
        marker.write_text(f"prereg marker {cid}\n", encoding="utf-8")
        _git(root, "add", marker.name)
        _git(root, "commit", "-q", "-m", f"prereg({cid}) synthetic fixture")
        commits[cid] = _git(root, "rev-parse", "HEAD")

    table_lines = [
        "| Claim | Study | Summary | Evidence | Script |",
        "|---|---|---|---|---|",
    ]
    for cid in audit.CLAIM_IDS:
        table_lines.append(
            f"| **{cid}** | {audit.EXPECTED[cid]['study_id']}: synthetic fixture claim | "
            f"fixture | measured (internal) | `{data[cid]['script']}` |"
        )
    sections = []
    for cid in audit.CLAIM_IDS:
        exp = audit.EXPECTED[cid]
        sec = data[cid]
        sha7 = commits[cid][:7]
        extra_limit = ""
        extra_evidence = ""
        if cid == "C40":
            extra_limit = (
                " **disclosed pre-registration timing deviation:** synthetic fixture note; "
                f"see [`{audit.PROTOCOL_AUDIT_FILENAME}`]({audit.PROTOCOL_AUDIT_FILENAME})."
            )
        elif cid == "C41":
            extra_limit = (
                " *(Pair-level audit caveat: synthetic fixture note about unique-pair reanalysis.)* "
                "Path-only `db35c7d` `_sibling_repo` `run_signature` shift: "
                f"`{audit.SHIFT_SIG_C41}` / `{audit.SHIFT_SIG_C42}`."
            )
        elif cid == "C42":
            extra_limit = (
                " Path-only `db35c7d` `_sibling_repo` refactor (zero math/seed/threshold changes)."
            )
        sections.append(
            f"## {cid} — {exp['study_id']}: synthetic fixture claim for {cid}\n\n"
            f"**Measured.** Pre-registered at [`{sha7}`](https://example.invalid/repo/commit/{sha7}) "
            f"with `sig={exp['run_signature']}` and fixture seeds."
            f"{extra_limit}\n\n"
            "**Not measured / limits.** Synthetic author-run/self-reported fixture; "
            "external independent reproductions: **0**.\n\n"
            f"**Evidence.** `{sec['script']}` (pre-registered `{sha7}`, `sig={exp['run_signature']}`)"
            f"{extra_evidence} · report `{sec['report']}` (`{sec['report_sha']}`) · "
            f"figure `{sec['figure']}` (`{sec['figure_sha']}`).\n"
        )
    claims_text = "\n".join(table_lines) + "\n\n" + "\n".join(sections)
    (root / "CLAIMS.md").write_text(claims_text, encoding="utf-8")
    _git(root, "add", "CLAIMS.md")
    _git(root, "commit", "-q", "-m", "add synthetic fixture CLAIMS.md")
    return {"commits": commits, "data": data}


class AuditC39C42ProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._fixture_tmp = tempfile.TemporaryDirectory(prefix="audit-c39-c42-fixture-")
        cls.fixture_root = Path(cls._fixture_tmp.name) / "repo"
        cls.fixture_data = build_fixture(cls.fixture_root)

    @classmethod
    def tearDownClass(cls):
        cls._fixture_tmp.cleanup()

    def setUp(self):
        self._case_tmp = tempfile.TemporaryDirectory(prefix="audit-c39-c42-case-")
        self.case_dir = Path(self._case_tmp.name)
        self.root = self.case_dir / "repo"
        shutil.copytree(self.fixture_root, self.root)
        self.out = self.case_dir / "audit-out.json"

    def tearDown(self):
        self._case_tmp.cleanup()

    # helpers -------------------------------------------------------------
    def _run_main(self, argv):
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc = audit.main(argv)
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def _claims_text(self) -> str:
        return (self.root / "CLAIMS.md").read_text(encoding="utf-8")

    def _parsed(self):
        return audit.parse_claims_markdown(self._claims_text())

    def _rewrite_report(self, cid: str, mutator) -> str:
        parsed = self._parsed()
        report_rel = parsed[cid]["report_path"]
        report_abs = self.root / report_rel
        obj = json.loads(report_abs.read_text(encoding="utf-8"))
        mutator(obj)
        report_abs.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        new_sha = hashlib.sha256(report_abs.read_bytes()).hexdigest()
        pat = re.compile(
            r"(report\s+`" + re.escape(report_rel) + r"`\s*\(\s*`?)[0-9a-f]{64}(`?\s*\))"
        )
        new_text, count = pat.subn(lambda m: m.group(1) + new_sha + m.group(2), self._claims_text(), count=1)
        self.assertEqual(count, 1, "expected exactly one report hash occurrence")
        (self.root / "CLAIMS.md").write_text(new_text, encoding="utf-8")
        return new_sha

    # tests ---------------------------------------------------------------
    def test_parser_anchors_and_valid_fixture(self):
        obj = audit.run_audit(self.root)
        audit.validate_audit(obj)
        self.assertEqual(obj["schema"], audit.SCHEMA)
        self.assertEqual(obj["kind"], "internal_audit_not_claim")
        self.assertEqual(obj["summary"]["n_claims"], 4)
        self.assertEqual(obj["summary"]["hard_error_count"], 0)
        self.assertEqual(obj["summary"]["status"], "PASS_WITH_DISCLOSED_CAVEATS")
        self.assertTrue(obj["repo"]["git_available"])
        self.assertEqual(len(obj["repo"]["head"]), 40)
        lines = self._claims_text().splitlines()
        for c in obj["claims"]:
            cid = c["claim_id"]
            anchor = c["claims_anchor"]
            self.assertTrue(anchor["line_start"] >= 1)
            self.assertEqual(anchor["line_start"], anchor["heading_line"])
            self.assertTrue(lines[anchor["line_start"] - 1].startswith(f"## {cid} "))
            self.assertEqual(lines[anchor["evidence_line"] - 1], anchor["evidence_snippet"])
            self.assertTrue(anchor["evidence_snippet"].startswith("**Evidence.**"))
            self.assertTrue(anchor["table_snippet"].startswith(f"| **{cid}**"))
            self.assertEqual(c["study_id"], audit.EXPECTED[cid]["study_id"])
            self.assertEqual(c["expected_study_id"], c["study_id"])
            self.assertEqual(c["expected_seeds"], audit.EXPECTED[cid]["seeds"])
            self.assertTrue(c["seeds_match"])
            self.assertTrue(c["report_hash_match"])
            self.assertTrue(c["figure_hashes_match"])
            self.assertTrue(c["figure_path_match"])
            self.assertTrue(c["signature_match"])
            self.assertTrue(c["signature_mentioned_in_claim"])
            self.assertTrue(all(s["exists"] for s in c["scripts"]))
            self.assertTrue(all(pc["exists"] and pc["type"] == "commit" for pc in c["prereg_commits"]))
            self.assertEqual(c["verification_state"], "verified_match")
            gap_ids = [g["id"] for g in c["gaps"]]
            self.assertIn("model_tokenizer_revision_manifest_absent", gap_ids)
            self.assertIn("runner_head_signature_not_recomputed", gap_ids)
            # Synthetic fixture has no artifacts dir under root.
            self.assertIn("artifacts_dir_absent_under_root", gap_ids)
        by_id = {c["claim_id"]: c for c in obj["claims"]}
        self.assertFalse(by_id["C39"]["disclosed_caveats"]["c40_timing_deviation"]["detected"])
        self.assertTrue(by_id["C40"]["disclosed_caveats"]["c40_timing_deviation"]["detected"])
        self.assertTrue(by_id["C40"]["cited_protocol_audit_exists"])
        self.assertTrue(by_id["C41"]["disclosed_caveats"]["c41_pair_level_audit"]["detected"])
        shift41 = by_id["C41"]["disclosed_caveats"]["c41_c42_path_only_signature_shift"]
        shift42 = by_id["C42"]["disclosed_caveats"]["c41_c42_path_only_signature_shift"]
        self.assertTrue(shift41["detected"])
        self.assertEqual(shift41["documented_post_refactor_signature"], audit.SHIFT_SIG_C41)
        self.assertEqual(shift42["documented_post_refactor_signature"], audit.SHIFT_SIG_C42)
        self.assertFalse(shift41["post_refactor_signature_recomputed"])
        self.assertFalse(shift42["post_refactor_signature_recomputed"])
        self.assertTrue(shift41["post_refactor_signature_mentioned_in_section"])
        self.assertTrue(shift42["detected"])
        self.assertFalse(shift42["post_refactor_signature_mentioned_in_section"])
        self.assertTrue(shift42["post_refactor_signature_mentioned_in_claims"])
        self.assertEqual(by_id["C39"]["hypotheses_summary"]["H3"], False)
        self.assertEqual(by_id["C39"]["hypotheses_summary"]["n_supported"], 3)
        for rel in ("CLAIMS.md", audit.PROTOCOL_AUDIT_FILENAME):
            self.assertIn(rel, obj["inputs"])

    def test_parser_is_heading_anchored_not_fixed_lines(self):
        before = audit.run_audit(self.root)
        old_line = before["claims"][0]["claims_anchor"]["line_start"]
        shifted_text = "# extra preamble\n\n" * 4 + self._claims_text()
        (self.root / "CLAIMS.md").write_text(shifted_text, encoding="utf-8")
        after = audit.run_audit(self.root)
        self.assertEqual(after["claims"][0]["claims_anchor"]["line_start"], old_line + 8)
        self.assertEqual(after["summary"]["hard_error_count"], 0)

    def test_valid_fixture_cli_and_verify_only(self):
        status_before = _git(self.root, "status", "--porcelain", "--untracked-files=all")
        rc, out_s, err_s = self._run_main(["--root", str(self.root), "--out", str(self.out)])
        self.assertEqual(rc, 0, err_s)
        self.assertIn("status=PASS_WITH_DISCLOSED_CAVEATS", out_s)
        self.assertTrue(self.out.is_file())
        raw_before = self.out.read_bytes()
        obj = audit.load_strict_json(self.out)
        audit.validate_audit(obj)
        self.assertEqual(_git(self.root, "status", "--porcelain", "--untracked-files=all"), status_before)
        leftovers = list(self.case_dir.glob("*.tmp"))
        self.assertEqual(leftovers, [])

        rc2, out2, err2 = self._run_main(["--verify-only", str(self.out)])
        self.assertEqual(rc2, 0, err2)
        self.assertTrue(out2.startswith("OK:"))
        self.assertEqual(self.out.read_bytes(), raw_before)

        bad = copy.deepcopy(obj)
        bad["summary"]["hard_error_count"] = 99
        bad_path = self.case_dir / "bad.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        bad_raw = bad_path.read_bytes()
        rc3, out3, err3 = self._run_main(["--verify-only", str(bad_path)])
        self.assertEqual(rc3, 1)
        self.assertIn("INVALID:", err3)
        self.assertEqual(bad_path.read_bytes(), bad_raw)

        nan_path = self.case_dir / "nan.json"
        nan_path.write_text('{"schema": NaN}', encoding="utf-8")
        rc4, _, err4 = self._run_main(["--verify-only", str(nan_path)])
        self.assertEqual(rc4, 1)
        self.assertIn("INVALID:", err4)

    def test_strict_finite_helpers_and_validator_reject_nonfinite(self):
        for token in ("NaN", "Infinity", "-Infinity", "1e999"):
            p = self.case_dir / f"nf_{token.replace('-', 'm')}.json"
            p.write_text('{"x": ' + token + "}", encoding="utf-8")
            with self.assertRaises(ValueError):
                audit.load_strict_json(p)
        p_list = self.case_dir / "list.json"
        p_list.write_text("[1, 2, 3]", encoding="utf-8")
        with self.assertRaises(ValueError):
            audit.load_strict_json(p_list)
        obj = audit.run_audit(self.root)
        bad = copy.deepcopy(obj)
        bad["runtime_seconds"] = float("nan")
        with self.assertRaises(audit.AuditValidationError) as cm:
            audit.validate_audit(bad)
        self.assertIn("non-finite", str(cm.exception))
        bad2 = copy.deepcopy(obj)
        bad2["claims"][0]["report_hash_match"] = False
        with self.assertRaises(audit.AuditValidationError):
            audit.validate_audit(bad2)

    def test_report_hash_mismatch_exit_1_writes_fail_output(self):
        report_abs = self.root / FIXTURE_SPECS["C39"]["report"]
        report_abs.write_text(report_abs.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        rc, _, _ = self._run_main(["--root", str(self.root), "--out", str(self.out)])
        self.assertEqual(rc, 1)
        self.assertTrue(self.out.is_file())
        obj = audit.load_strict_json(self.out)
        audit.validate_audit(obj)
        c39 = obj["claims"][0]
        self.assertFalse(c39["report_hash_match"])
        self.assertTrue(any("report_hash_mismatch" in e for e in c39["hard_errors"]))
        self.assertEqual(c39["status"], "FAIL")
        self.assertEqual(obj["summary"]["status"], "FAIL")
        self.assertFalse(obj["summary"]["all_hashes_match"])
        self.assertGreaterEqual(obj["summary"]["hard_error_count"], 1)

    def test_figure_hash_mismatch_missing_path_and_missing_file(self):
        fig_abs = self.root / FIXTURE_SPECS["C39"]["figure"]
        fig_abs.write_bytes(fig_abs.read_bytes() + b"tamper")
        self._rewrite_report("C40", lambda r: r.pop("figure_path"))
        fig42 = self.root / FIXTURE_SPECS["C42"]["figure"]
        fig42.unlink()
        obj = audit.run_audit(self.root)
        audit.validate_audit(obj)
        by_id = {c["claim_id"]: c for c in obj["claims"]}
        c39, c40, c42 = by_id["C39"], by_id["C40"], by_id["C42"]
        self.assertTrue(c39["figure_exists"])
        self.assertFalse(c39["figure_hashes_match"])
        self.assertTrue(any("figure_hash_mismatch" in e for e in c39["hard_errors"]))
        self.assertIsNone(c40["figure_path_from_report"])
        self.assertFalse(c40["figure_path_match"])
        self.assertFalse(c40["figure_exists"])
        self.assertTrue(any("figure_path_mismatch" in e for e in c40["hard_errors"]))
        self.assertFalse(c42["figure_exists"])
        self.assertTrue(any("figure_missing" in e for e in c42["hard_errors"]))
        self.assertFalse(obj["summary"]["all_figures_match"])
        self.assertEqual(obj["summary"]["status"], "FAIL")

    def test_missing_cited_script_is_hard_error(self):
        script_abs = self.root / FIXTURE_SPECS["C42"]["script"]
        script_abs.unlink()
        obj = audit.run_audit(self.root)
        audit.validate_audit(obj)
        c42 = obj["claims"][3]
        self.assertFalse(c42["scripts"][0]["exists"])
        self.assertTrue(any("script_missing" in e for e in c42["hard_errors"]))
        self.assertFalse(obj["summary"]["all_scripts_exist"])
        self.assertEqual(c42["status"], "FAIL")

    def test_missing_prereg_commit_is_hard_error(self):
        text = self._claims_text()
        old_sha = self.fixture_data["commits"]["C39"][:7]
        text = text.replace(f"/commit/{old_sha}", "/commit/deadbeef")
        (self.root / "CLAIMS.md").write_text(text, encoding="utf-8")
        obj = audit.run_audit(self.root)
        audit.validate_audit(obj)
        c39 = obj["claims"][0]
        self.assertEqual(c39["prereg_commits"][0]["sha"], "deadbeef")
        self.assertFalse(c39["prereg_commits"][0]["exists"])
        self.assertTrue(any("prereg_commit_missing" in e for e in c39["hard_errors"]))
        self.assertFalse(obj["summary"]["all_commits_exist"])
        self.assertEqual(obj["summary"]["status"], "FAIL")
        self.assertTrue(obj["repo"]["git_available"])

    def test_git_unavailable_is_hard_error_not_silent_pass(self):
        shutil.rmtree(self.root / ".git")
        obj = audit.run_audit(self.root)
        audit.validate_audit(obj)
        self.assertFalse(obj["repo"]["git_available"])
        self.assertFalse(obj["summary"]["all_commits_exist"])
        self.assertEqual(obj["summary"]["status"], "FAIL")
        for c in obj["claims"]:
            self.assertFalse(any(pc["exists"] for pc in c["prereg_commits"]))
            self.assertTrue(any("git_unavailable" in e for e in c["hard_errors"]))
        rc, _, _ = self._run_main(["--root", str(self.root), "--out", str(self.out)])
        self.assertEqual(rc, 1)
        out_obj = audit.load_strict_json(self.out)
        self.assertEqual(out_obj["summary"]["status"], "FAIL")

    def test_report_field_mutations_study_evidence_signature_seeds(self):
        self._rewrite_report("C39", lambda r: r.__setitem__("study_id", "CAUSAL-RELAY-99"))
        self._rewrite_report("C40", lambda r: r.__setitem__("evidence_class", "external_reproduction"))
        self._rewrite_report(
            "C41", lambda r: r.__setitem__("run_signature", "ffffffffffffffff")
        )

        def bad_seeds(r):
            r["design"]["seeds"] = [21101, 21102, 21103, 21104, 21104]

        self._rewrite_report("C42", bad_seeds)
        obj = audit.run_audit(self.root)
        audit.validate_audit(obj)
        by_id = {c["claim_id"]: c for c in obj["claims"]}
        c39, c40, c41, c42 = by_id["C39"], by_id["C40"], by_id["C41"], by_id["C42"]
        self.assertEqual(c39["report_study_id"], "CAUSAL-RELAY-99")
        self.assertTrue(any("study_id_mismatch" in e for e in c39["hard_errors"]))
        self.assertEqual(c40["report_evidence_class"], "external_reproduction")
        self.assertTrue(any("evidence_class_mismatch" in e for e in c40["hard_errors"]))
        self.assertEqual(c41["report_run_signature"], "ffffffffffffffff")
        self.assertFalse(c41["signature_match"])
        self.assertTrue(any("run_signature_mismatch" in e for e in c41["hard_errors"]))
        self.assertFalse(c42["seeds_match"])
        self.assertEqual(c42["seeds"][-1], 21104)
        self.assertTrue(any("seeds_mismatch" in e for e in c42["hard_errors"]))
        self.assertEqual(obj["summary"]["status"], "FAIL")
        self.assertEqual(obj["summary"]["hard_error_claims"], ["C39", "C40", "C41", "C42"])

    def test_hypothesis_supported_failed_criteria_inconsistency(self):
        def mutate(r):
            r["hypotheses"]["H1"]["supported"] = False
            r["hypotheses"]["H1"]["failed_criteria"] = []

        self._rewrite_report("C40", mutate)
        obj = audit.run_audit(self.root)
        audit.validate_audit(obj)
        c40 = obj["claims"][1]
        h1 = c40["hypotheses"]["H1"]
        self.assertFalse(h1["consistent"])
        self.assertTrue(any("hypothesis_inconsistent" in e for e in c40["hard_errors"]))
        self.assertFalse(obj["summary"]["all_hypotheses_consistent"])
        self.assertEqual(obj["summary"]["status"], "FAIL")

    def test_summary_and_validator_consistency_mutations(self):
        obj = audit.run_audit(self.root)
        bad = copy.deepcopy(obj)
        bad["summary"]["hard_error_count"] = 7
        with self.assertRaises(audit.AuditValidationError) as cm:
            audit.validate_audit(bad)
        self.assertIn("summary.hard_error_count", str(cm.exception))

        bad = copy.deepcopy(obj)
        bad["summary"]["status"] = "PASS"
        with self.assertRaises(audit.AuditValidationError) as cm:
            audit.validate_audit(bad)
        self.assertIn("summary.status", str(cm.exception))

        bad = copy.deepcopy(obj)
        bad["summary"]["all_commits_exist"] = False
        with self.assertRaises(audit.AuditValidationError):
            audit.validate_audit(bad)

        bad = copy.deepcopy(obj)
        bad["claims"][0]["figure_hashes_match"] = False
        with self.assertRaises(audit.AuditValidationError):
            audit.validate_audit(bad)

        bad = copy.deepcopy(obj)
        bad["claims"][0]["hard_errors"].append("spurious_error")
        bad["summary"]["hard_error_count"] = 1
        bad["summary"]["hard_error_claims"] = ["C39"]
        bad["summary"]["status"] = "FAIL"
        bad["claims"][0]["status"] = "FAIL"
        bad["claims"][0]["verification_state"] = "mismatch"
        with self.assertRaises(audit.AuditValidationError):
            audit.validate_audit(bad)

        bad = copy.deepcopy(obj)
        bad["claims"][0]["expected_seeds"] = [1, 2, 3, 4, 5]
        with self.assertRaises(audit.AuditValidationError):
            audit.validate_audit(bad)

        ok_copy = copy.deepcopy(obj)
        audit.validate_audit(ok_copy)

    def test_nan_in_report_is_rejected_as_nonfinite_report(self):
        self._rewrite_report("C42", lambda r: r.__setitem__("runtime_seconds", float("nan")))
        obj = audit.run_audit(self.root)
        audit.validate_audit(obj)
        c42 = obj["claims"][3]
        self.assertFalse(c42["report_strict_finite"])
        self.assertIsNone(c42["report_study_id"])
        self.assertTrue(any("report_parse_error" in e and "non-finite" in e for e in c42["hard_errors"]))
        self.assertEqual(obj["summary"]["status"], "FAIL")
        text = audit.serialize_audit(obj)
        parsed = audit._json_loads_strict(text, source="<test>")
        self.assertEqual(parsed["summary"]["status"], "FAIL")
        rc, _, _ = self._run_main(["--root", str(self.root), "--out", str(self.out)])
        self.assertEqual(rc, 1)
        self.assertTrue(self.out.is_file())
        audit.validate_audit(audit.load_strict_json(self.out))

    def test_setup_errors_missing_markdown_and_unparseable_exit_2_no_write(self):
        (self.root / "CLAIMS.md").unlink()
        with self.assertRaises(audit.AuditSetupError):
            audit.run_audit(self.root)
        rc, _, err = self._run_main(["--root", str(self.root), "--out", str(self.out)])
        self.assertEqual(rc, 2)
        self.assertIn("ERROR:", err)
        self.assertFalse(self.out.exists())

        root2 = self.case_dir / "repo2"
        shutil.copytree(self.fixture_root, root2)
        text = (root2 / "CLAIMS.md").read_text(encoding="utf-8")
        broken = text.replace("**Evidence.**", "**Evidence-removed**", 1)
        self.assertNotEqual(text, broken)
        (root2 / "CLAIMS.md").write_text(broken, encoding="utf-8")
        out2 = self.case_dir / "out2.json"
        with self.assertRaises(audit.AuditSetupError):
            audit.run_audit(root2)
        rc2, _, err2 = self._run_main(["--root", str(root2), "--out", str(out2)])
        self.assertEqual(rc2, 2)
        self.assertIn("ERROR:", err2)
        self.assertFalse(out2.exists())


if __name__ == "__main__":
    unittest.main()
