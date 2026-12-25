#!/usr/bin/env python3
"""Tests for the offline evidence-integrity gate.

Fixtures are built in temporary directories and never modify the real repo.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
GATE = BENCH_DIR / "verify_evidence.py"

if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from verify_evidence import REQUIRED_REPORTS, canonical_json_sha256, raw_sha256  # noqa: E402

FLAG_PATTERNS = {
    "C24": (True, True, True, False),
    "C25": (False, False, False, True),
    "C26": (True, False, False, False),
    "C27": (False, False, False, False),
    "C28": (True, True, True, True),
    "C29": (False, True, False, False),
    "C30": (True, True, False, False),
    "C31": (True, True, True, False),
}


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def make_fixture(root: Path) -> dict[str, object]:
    """Create a minimal self-consistent repo for the gate."""
    bench = root / "bench"
    splits = bench / "splits"
    assets = root / "assets"
    splits.mkdir(parents=True)
    assets.mkdir(parents=True)

    split_rel = "bench/splits/relay_causal_audit_v1.json"
    split_obj = {"split_id": "relay-causal-audit-v1", "items": [{"id": "a"}, {"id": "b"}]}
    split_path = root / split_rel
    split_path.write_text(json.dumps(split_obj, indent=2) + "\n", encoding="utf-8")
    split_hash = canonical_json_sha256(split_obj)
    (splits / "SHA256SUMS").write_text(
        f"{split_hash}  relay_causal_audit_v1.json\n", encoding="utf-8"
    )

    claims = [
        "# CLAIMS — test fixture",
        "",
        "> **External independent reproductions:** **0**",
        "",
    ]
    meta: dict[str, object] = {
        "hashes": {},
        "paths": {},
        "claims": root / "CLAIMS.md",
        "split_hash": split_hash,
        "split_rel": split_rel,
    }
    hashes: dict[str, str] = meta["hashes"]  # type: ignore[assignment]
    paths: dict[str, str] = meta["paths"]  # type: ignore[assignment]

    for idx, (claim, (report_rel, study_id)) in enumerate(REQUIRED_REPORTS.items()):
        fig_rel = f"assets/{claim.lower()}_fixture.png"
        fig_bytes = f"figure-{claim}\n".encode("utf-8")
        (root / fig_rel).write_bytes(fig_bytes)
        fig_sha = hashlib.sha256(fig_bytes).hexdigest()

        seeds = [4101 + idx * 100 + j for j in range(5)]
        artifacts: dict[str, str] = {
            "command": "python3 bench/fixture.py",
            "report_path": report_rel,
            "figure_path": fig_rel,
            "figure_sha256": fig_sha,
        }
        report: dict[str, object] = {
            "schema": "fixture/1.0",
            "study_id": study_id,
            "evidence_class": "internal_self_reported",
            "hypotheses": {},
            "artifacts": artifacts,
        }
        flags = FLAG_PATTERNS[claim]
        report["hypotheses"] = {
            f"H{i + 1}": {
                "supported": bool(flag),
                "failed_criteria": [] if flag else ["threshold_met"],
            }
            for i, flag in enumerate(flags)
        }

        if claim == "C24":
            report["protocol"] = {"seeds": seeds}
            per_item_rel = "bench/causal_relay_audit_per_item.json"
            _write_json(root / per_item_rel, {"items": [], "study_id": study_id})
            artifacts["per_item_path"] = per_item_rel
            artifacts["per_item_sha256"] = raw_sha256(root / per_item_rel)
            paths[f"{claim}:per_item"] = per_item_rel
        elif claim in ("C25", "C26"):
            report["split"] = {"seeds": seeds}
        elif claim == "C27":
            report["splits"] = {"seeds": seeds}
        else:
            report["design"] = {"seeds": seeds}

        report_path = root / report_rel
        _write_json(report_path, report)
        report_sha = raw_sha256(report_path)
        hashes[claim] = report_sha
        paths[claim] = report_rel

        claims.append(f"## {claim} — fixture study")
        claims.append("")
        evidence = [
            f"report `{report_rel}` (`{report_sha}`)",
            f"figure `{fig_rel}` (`{fig_sha}`)",
        ]
        if claim == "C24":
            per_item_rel = paths["C24:per_item"]
            assert isinstance(per_item_rel, str)
            evidence.append(
                f"per-item `{per_item_rel}` (`{raw_sha256(root / per_item_rel)}`)"
            )
            evidence.append(f"split `{split_rel}` (`{split_hash}`)")
        claims.append("**Evidence.** " + " · ".join(evidence))
        claims.append("")

    claims_path = root / "CLAIMS.md"
    claims_path.write_text("\n".join(claims), encoding="utf-8")
    return meta


def run_gate(root: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(GATE), "--root", str(root), *extra],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def update_claim_hash(meta: dict[str, object], claim: str, root: Path) -> None:
    """Rewrite CLAIMS.md hash for a claim after intentionally editing its report."""
    claims_path = Path(meta["claims"])  # type: ignore[arg-type]
    hashes: dict[str, str] = meta["hashes"]  # type: ignore[assignment]
    paths: dict[str, str] = meta["paths"]  # type: ignore[assignment]
    report_rel = paths[claim]
    assert isinstance(report_rel, str)
    old_hash = hashes[claim]
    new_hash = raw_sha256(root / report_rel)
    text = claims_path.read_text(encoding="utf-8")
    assert old_hash in text
    claims_path.write_text(text.replace(old_hash, new_hash, 1), encoding="utf-8")
    hashes[claim] = new_hash


class VerifyEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.meta = make_fixture(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_valid_fixture_passes_with_internal_only_banner(self) -> None:
        cp = run_gate(self.root)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("INTERNAL CONSISTENCY AUDIT ONLY", cp.stdout)
        self.assertIn("External independent reproductions: 0", cp.stdout)
        self.assertIn("8 C24–C31 reports", cp.stdout)
        self.assertIn("RESULT: PASS (0 errors", cp.stdout)

    def test_shortened_hash_prefix_is_supported(self) -> None:
        claims_path = Path(self.meta["claims"])  # type: ignore[arg-type]
        hashes: dict[str, str] = self.meta["hashes"]  # type: ignore[assignment]
        full = hashes["C24"]
        shortened = full[:12] + "…"
        text = claims_path.read_text(encoding="utf-8")
        claims_path.write_text(text.replace(full, shortened, 1), encoding="utf-8")
        cp = run_gate(self.root)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)

    def test_nan_json_is_rejected(self) -> None:
        paths: dict[str, str] = self.meta["paths"]  # type: ignore[assignment]
        report_rel = paths["C24"]
        assert isinstance(report_rel, str)
        (self.root / report_rel).write_text('{"schema": NaN}\n', encoding="utf-8")
        cp = run_gate(self.root)
        self.assertNotEqual(cp.returncode, 0)
        output = cp.stdout + cp.stderr
        self.assertIn("strict-json", output)
        self.assertIn(report_rel, output)
        self.assertIn("NaN", output)

    def test_infinity_json_is_rejected(self) -> None:
        paths: dict[str, str] = self.meta["paths"]  # type: ignore[assignment]
        report_rel = paths["C26"]
        assert isinstance(report_rel, str)
        (self.root / report_rel).write_text('{"x": Infinity}\n', encoding="utf-8")
        cp = run_gate(self.root)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("Infinity", cp.stdout + cp.stderr)

    def test_bad_claims_hash_is_rejected(self) -> None:
        claims_path = Path(self.meta["claims"])  # type: ignore[arg-type]
        hashes: dict[str, str] = self.meta["hashes"]  # type: ignore[assignment]
        paths: dict[str, str] = self.meta["paths"]  # type: ignore[assignment]
        old = hashes["C24"]
        new = "0" * 64
        text = claims_path.read_text(encoding="utf-8")
        claims_path.write_text(text.replace(old, new, 1), encoding="utf-8")
        cp = run_gate(self.root)
        self.assertNotEqual(cp.returncode, 0)
        output = cp.stdout + cp.stderr
        self.assertIn("hash mismatch", output)
        self.assertIn(paths["C24"], output)  # type: ignore[arg-type]

    def test_missing_artifact_is_rejected(self) -> None:
        paths: dict[str, str] = self.meta["paths"]  # type: ignore[assignment]
        report_rel = paths["C25"]
        assert isinstance(report_rel, str)
        report = json.loads((self.root / report_rel).read_text(encoding="utf-8"))
        figure_rel = report["artifacts"]["figure_path"]
        (self.root / figure_rel).unlink()
        cp = run_gate(self.root)
        self.assertNotEqual(cp.returncode, 0)
        output = cp.stdout + cp.stderr
        self.assertIn("missing", output)
        self.assertIn(figure_rel, output)

    def test_split_sha256sums_mismatch_is_rejected(self) -> None:
        sums_path = self.root / "bench" / "splits" / "SHA256SUMS"
        sums_path.write_text(
            f"{'f' * 64}  relay_causal_audit_v1.json\n", encoding="utf-8"
        )
        cp = run_gate(self.root)
        self.assertNotEqual(cp.returncode, 0)
        output = cp.stdout + cp.stderr
        self.assertIn("[sha256sums]", output)
        self.assertIn("relay_causal_audit_v1.json", output)
        self.assertIn("canonical mismatch", output)

    def test_missing_seed_provenance_is_rejected(self) -> None:
        paths: dict[str, str] = self.meta["paths"]  # type: ignore[assignment]
        report_rel = paths["C28"]
        assert isinstance(report_rel, str)
        report = json.loads((self.root / report_rel).read_text(encoding="utf-8"))
        del report["design"]["seeds"]
        _write_json(self.root / report_rel, report)
        update_claim_hash(self.meta, "C28", self.root)
        cp = run_gate(self.root)
        self.assertNotEqual(cp.returncode, 0)
        output = cp.stdout + cp.stderr
        self.assertIn("missing seed provenance", output)
        self.assertIn(report_rel, output)

    def test_missing_hypothesis_flag_is_rejected(self) -> None:
        paths: dict[str, str] = self.meta["paths"]  # type: ignore[assignment]
        report_rel = paths["C27"]
        assert isinstance(report_rel, str)
        report = json.loads((self.root / report_rel).read_text(encoding="utf-8"))
        del report["hypotheses"]["H4"]
        _write_json(self.root / report_rel, report)
        update_claim_hash(self.meta, "C27", self.root)
        cp = run_gate(self.root)
        self.assertNotEqual(cp.returncode, 0)
        output = cp.stdout + cp.stderr
        self.assertIn("hypotheses keys must be H1–H4", output)
        self.assertIn(report_rel, output)

    def test_inconsistent_hypothesis_flag_is_rejected(self) -> None:
        paths: dict[str, str] = self.meta["paths"]  # type: ignore[assignment]
        report_rel = paths["C29"]
        assert isinstance(report_rel, str)
        report = json.loads((self.root / report_rel).read_text(encoding="utf-8"))
        report["hypotheses"]["H1"] = {
            "supported": True,
            "failed_criteria": ["threshold_met"],
        }
        _write_json(self.root / report_rel, report)
        update_claim_hash(self.meta, "C29", self.root)
        cp = run_gate(self.root)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("supported=true but failed_criteria", cp.stdout + cp.stderr)

    def test_external_path_skipped_with_warning_not_error(self) -> None:
        claims_path = Path(self.meta["claims"])  # type: ignore[arg-type]
        text = claims_path.read_text(encoding="utf-8")
        text += (
            "\nExternal note: artifact `artifacts/not-in-this-hub.safetensors` "
            f"(`{'a' * 64}`) is tracked in the parent repo.\n"
        )
        claims_path.write_text(text, encoding="utf-8")
        cp = run_gate(self.root)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("[external-skip]", cp.stdout)
        self.assertIn("artifacts/not-in-this-hub.safetensors", cp.stdout)

    def test_canonical_bridge_pair_is_extracted_hashed_and_gated(self) -> None:
        split_rel = "bench/splits/relay_neutral_align_v1.json"
        split_obj = {"split_id": "neutral-fixture", "items": [{"id": "x"}]}
        _write_json(self.root / split_rel, split_obj)
        digest = canonical_json_sha256(split_obj)
        claims_path = Path(self.meta["claims"])  # type: ignore[arg-type]
        original = claims_path.read_text(encoding="utf-8")

        claims_path.write_text(
            original
            + f"\nNeutral corpus `{split_rel}` (canonical `{digest}`).\n",
            encoding="utf-8",
        )
        ok = run_gate(self.root)
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

        wrong = "e" * 64
        claims_path.write_text(
            original
            + f"\nNeutral corpus `{split_rel}` (canonical `{wrong}`).\n",
            encoding="utf-8",
        )
        cp = run_gate(self.root)
        self.assertNotEqual(cp.returncode, 0)
        output = cp.stdout + cp.stderr
        self.assertIn("hash mismatch", output)
        self.assertIn("canonical-json", output)
        self.assertIn(split_rel, output)

    def test_plain_space_external_bridge_warns_not_silent(self) -> None:
        claims_path = Path(self.meta["claims"])  # type: ignore[arg-type]
        text = claims_path.read_text(encoding="utf-8")
        text += "\nModel file `model.safetensors` " + "`" + ("c" * 12) + "…`.\n"
        claims_path.write_text(text, encoding="utf-8")
        cp = run_gate(self.root)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("[external-skip]", cp.stdout)
        self.assertIn("model.safetensors", cp.stdout)

    def test_out_of_scope_mismatch_warns_by_default_and_fails_strict_all(self) -> None:
        extra_rel = "bench/out_of_scope_fixture.json"
        _write_json(self.root / extra_rel, {"note": "valid json"})
        claims_path = Path(self.meta["claims"])  # type: ignore[arg-type]
        text = claims_path.read_text(encoding="utf-8")
        text += (
            "\n## C32 — fixture out-of-scope\n\n"
            f"**Evidence.** report `{extra_rel}` (`{'b' * 64}`).\n"
        )
        claims_path.write_text(text, encoding="utf-8")

        cp = run_gate(self.root)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("[claims:out-of-scope]", cp.stdout)
        self.assertIn(extra_rel, cp.stdout)

        strict = run_gate(self.root, "--strict-all-claims")
        self.assertNotEqual(strict.returncode, 0)
        self.assertIn("[claims]", strict.stdout)
        self.assertIn("hash mismatch", strict.stdout)

    def test_real_repo_passes(self) -> None:
        cp = run_gate(REPO_ROOT)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("INTERNAL CONSISTENCY AUDIT ONLY", cp.stdout)
        self.assertIn("External independent reproductions: 0", cp.stdout)
        self.assertIn("8 C24–C31 reports", cp.stdout)


if __name__ == "__main__":
    unittest.main()
