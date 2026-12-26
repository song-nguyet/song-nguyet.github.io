#!/usr/bin/env python3
"""Offline provenance audit for claims C39-C42 (CAUSAL-RELAY-16..19).

INTERNAL read-only audit, NOT a new claim and NOT an external reproduction.
External independent reproductions remain 0; Phase 0 remains incomplete.

The audit parses CLAIMS.md by ``## C39``..``## C42`` headings (not fixed line
numbers), checks report/figure hashes, report strict-finite JSON and schema,
design seeds, hypothesis/failed_criteria consistency, cited scripts, prereg
commit links, and disclosed caveats. It never edits inputs, never uses the
network/GPU/models, and writes only the requested ``--out`` file atomically
after validating the serialized output.

Usage:
    python3 -B bench/audit_c39_c42_provenance.py \\
        --root . --out docs/company/c39-c42-relay-provenance-audit-2026-12-26.json
    python3 -B bench/audit_c39_c42_provenance.py --verify-only <json>
"""

from __future__ import annotations

import sys

# Never write __pycache__ into bench/ or any read-only dependency tree.
sys.dont_write_bytecode = True

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import posixpath
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA = "c39-c42-relay-provenance-audit/1.0"
SCHEMA_VERSION = "1.0"
KIND = "internal_audit_not_claim"
STATUS_NOTE = (
    "Internal read-only provenance audit of C39-C42 (CAUSAL-RELAY-16..19); "
    "NOT a new claim and NOT an external independent reproduction. "
    "External independent reproductions = 0, expert review = 0, security audit = 0; "
    "Phase 0 remains incomplete. Author-run/self-reported evidence only. "
    "Status PASS/PASS_WITH_DISCLOSED_CAVEATS covers only the automated checks in this JSON "
    "(claimed report/figure hashes, report strict-finite/schema/seeds/hypotheses, cited "
    "scripts and prereg commits, and presence of known disclosures); documented gaps remain "
    "open in per-claim gaps and are not cleared by this status."
)

DEFAULT_ROOT = "."
DEFAULT_OUT = "docs/company/c39-c42-relay-provenance-audit-2026-12-26.json"
CLAIMS_REL = "CLAIMS.md"
CLAIM_IDS = ("C39", "C40", "C41", "C42")
EXPECTED_EVIDENCE_CLASS = "internal_self_reported"
PROTOCOL_AUDIT_FILENAME = "C40_PROTOCOL_AUDIT_2026-12-24.md"
SHIFT_SIG_C41 = "9ff778cf9862a82d"
SHIFT_SIG_C42 = "2ccbea9e308abb7c"
HYPOTHESIS_KEYS = ("H1", "H2", "H3", "H4")
CAVEAT_KEYS = (
    "c40_timing_deviation",
    "c41_pair_level_audit",
    "c41_c42_path_only_signature_shift",
)

EXPECTED: Dict[str, Dict[str, Any]] = {
    "C39": {
        "study_id": "CAUSAL-RELAY-16",
        "run_signature": "b6056ffc7733aad0",
        "seeds": [19101, 19102, 19103, 19104, 19105],
        "study_num": "16",
    },
    "C40": {
        "study_id": "CAUSAL-RELAY-17",
        "run_signature": "1119174095fcec31",
        "seeds": [20101, 20102, 20103, 20104, 20105],
        "study_num": "17",
    },
    "C41": {
        "study_id": "CAUSAL-RELAY-18",
        "run_signature": "a2818780d083c461",
        "seeds": [21101, 21102, 21103, 21104, 21105],
        "study_num": "18",
    },
    "C42": {
        "study_id": "CAUSAL-RELAY-19",
        "run_signature": "63fd306b036de603",
        "seeds": [22101, 22102, 22103, 22104, 22105],
        "study_num": "19",
    },
}

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
HEX16_BOUND_RE = re.compile(r"(?<![0-9a-f])[0-9a-f]{16}(?![0-9a-f])")

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent.parent


class AuditSetupError(RuntimeError):
    """Unverifiable/unparseable audit inputs (CLI exit 2, no output written)."""


class AuditValidationError(ValueError):
    """Structural/consistency failure of an audit JSON object."""

    def __init__(self, errors: List[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def _finite_errors(obj: Any, path: str = "$") -> List[str]:
    errors: List[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                errors.append(f"non-string object key at {path}: {k!r}")
            errors.extend(_finite_errors(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            errors.extend(_finite_errors(v, f"{path}[{i}]"))
    return errors


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant rejected: {value}")


def _check_strict_object(obj: Any, source: str) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"{source}: root must be a JSON object, got {type(obj).__name__}")
    errors = _finite_errors(obj)
    if errors:
        raise ValueError(f"{source}: " + "; ".join(errors))
    return obj


def _json_loads_strict(text: str, source: str = "<string>") -> Dict[str, Any]:
    try:
        obj = json.loads(text, parse_constant=_reject_constant)
    except Exception as exc:
        raise ValueError(f"{source}: invalid strict JSON: {exc}") from exc
    return _check_strict_object(obj, source)


def load_strict_json(path: Any) -> Dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        try:
            obj = json.load(fh, parse_constant=_reject_constant)
        except Exception as exc:
            raise ValueError(f"{p}: invalid strict JSON: {exc}") from exc
    return _check_strict_object(obj, str(p))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_meta(path: Path) -> Optional[Dict[str, Any]]:
    try:
        st = path.stat()
        with path.open("rb") as fh:
            data = fh.read()
    except OSError:
        return None
    return {
        "size": len(data),
        "sha256": _sha256_bytes(data),
        "mtime_iso": _dt.datetime.fromtimestamp(
            st.st_mtime, tz=_dt.timezone.utc
        ).isoformat().replace("+00:00", "Z"),
    }


def _now_utc() -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm_rel(rel: Any) -> Optional[str]:
    """Return normalized safe relative POSIX path, or None."""
    if not isinstance(rel, str):
        return None
    s = rel.strip()
    if not s or s.startswith("/") or "\\" in s or re.match(r"^[A-Za-z]:", s):
        return None
    if any(part == ".." for part in s.split("/")):
        return None
    norm = posixpath.normpath(s)
    if norm in ("", ".", "..") or norm.startswith("/") or norm.startswith("../"):
        return None
    return norm


def _record_input(inputs: Dict[str, Any], root: Path, rel: str) -> Optional[Dict[str, Any]]:
    norm = _norm_rel(rel)
    if norm is None:
        return None
    path = root / norm
    if not path.is_file():
        return None
    meta = _file_meta(path)
    if meta is None:
        return None
    rec = {"size": meta["size"], "sha256": meta["sha256"], "mtime_iso": meta["mtime_iso"]}
    inputs[norm] = rec
    return rec


def _is_int(v: Any) -> bool:
    return type(v) is int


def _is_number(v: Any) -> bool:
    return (type(v) is int or type(v) is float) and math.isfinite(float(v))


def _seeds_window_valid(seeds: Any) -> bool:
    if not isinstance(seeds, list) or len(seeds) != 5:
        return False
    if not all(_is_int(x) for x in seeds):
        return False
    return len(set(seeds)) == 5 and seeds == sorted(seeds)


def _seeds_match(seeds: Any, expected: Any) -> bool:
    return bool(_seeds_window_valid(expected) and _seeds_window_valid(seeds) and seeds == expected)


def _hypotheses_summary(hypotheses: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    n_supported = 0
    n_failed = 0
    for key in HYPOTHESIS_KEYS:
        entry = hypotheses.get(key) if isinstance(hypotheses, dict) else None
        supported = entry.get("supported") if isinstance(entry, dict) else None
        if type(supported) is not bool:
            supported = None
        out[key] = supported
        if supported is True:
            n_supported += 1
        elif supported is False:
            n_failed += 1
    out["n_supported"] = n_supported
    out["n_failed"] = n_failed
    return out


def _verification_state(errors: List[str]) -> str:
    if not errors:
        return "verified_match"
    mismatch_markers = (
        "mismatch",
        "inconsistent",
        "schema_error",
        "parse_error",
        "not_mentioned",
        "not_commit",
    )
    if any(any(m in e for m in mismatch_markers) for e in errors):
        return "mismatch"
    return "unverifiable_gap"


def _script_meta() -> Dict[str, Any]:
    data = SCRIPT_PATH.read_bytes()
    try:
        rel = SCRIPT_PATH.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel = str(SCRIPT_PATH)
    return {"path": rel, "sha256": _sha256_bytes(data), "size": len(data)}


def _run_git(root: Path, args: List[str], timeout: int = 15) -> Tuple[Optional[subprocess.CompletedProcess], Optional[str]]:
    env = os.environ.copy()
    env["GIT_OPTIONAL_LOCKS"] = "0"
    try:
        proc = subprocess.run(
            ["git", "-C", str(root)] + list(args),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return proc, None


def _git_snapshot(root: Path) -> Dict[str, Any]:
    proc, err = _run_git(root, ["rev-parse", "--is-inside-work-tree"])
    if err is not None or proc is None or proc.returncode != 0 or proc.stdout.strip() != "true":
        detail = err or ((proc.stderr or proc.stdout).strip() if proc else "not a git worktree")
        return {
            "head": None,
            "branch": None,
            "status_short": "",
            "git_available": False,
            "git_error": detail or "not a git worktree",
        }
    head_proc, _ = _run_git(root, ["rev-parse", "HEAD"])
    branch_proc, _ = _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"])
    status_proc, _ = _run_git(root, ["status", "--porcelain", "--untracked-files=all"])
    head = head_proc.stdout.strip() if head_proc and head_proc.returncode == 0 else None
    branch = branch_proc.stdout.strip() if branch_proc and branch_proc.returncode == 0 else None
    status_short = (
        status_proc.stdout.rstrip("\n") if status_proc and status_proc.returncode == 0 else ""
    )
    return {
        "head": head,
        "branch": branch,
        "status_short": status_short,
        "git_available": True,
        "git_error": None,
    }


def _check_commits(root: Path, shas: List[str], git_available: bool) -> Dict[str, Dict[str, Any]]:
    """Verify all commit shas via cat-file -t; batch subject lookup read-only."""
    unique = list(dict.fromkeys(shas))
    out: Dict[str, Dict[str, Any]] = {}
    if not git_available:
        for sha in unique:
            out[sha] = {
                "sha": sha,
                "exists": False,
                "type": None,
                "resolved_sha": None,
                "subject": None,
                "error": "git_unavailable",
            }
        return out
    for sha in unique:
        res: Dict[str, Any] = {
            "sha": sha,
            "exists": False,
            "type": None,
            "resolved_sha": None,
            "subject": None,
            "error": None,
        }
        proc, err = _run_git(root, ["cat-file", "-t", sha])
        if err is not None or proc is None:
            res["error"] = f"git_unavailable:{err}"
        elif proc.returncode != 0:
            res["error"] = "commit_not_found"
        else:
            obj_type = proc.stdout.strip()
            res["type"] = obj_type
            if obj_type != "commit":
                res["error"] = "not_a_commit"
            else:
                res["exists"] = True
        out[sha] = res
    existing = [sha for sha in unique if out[sha]["exists"]]
    if existing:
        proc, err = _run_git(root, ["log", "--no-walk", "--format=%H%x1f%s"] + existing)
        if err is None and proc is not None and proc.returncode == 0:
            pairs = []
            for line in proc.stdout.splitlines():
                if "\x1f" in line:
                    full, subj = line.split("\x1f", 1)
                    pairs.append((full.strip(), subj.strip()))
            for sha in existing:
                match = next((p for p in pairs if p[0].lower().startswith(sha.lower())), None)
                if match is not None:
                    out[sha]["resolved_sha"] = match[0]
                    out[sha]["subject"] = match[1]
    return out


_HEADING_RE = re.compile(r"^##\s+(C\d+)\s+[—–-]\s*(.*?)\s*$")
_ANY_H2_RE = re.compile(r"^##\s+")
_REPORT_EVIDENCE_RE = re.compile(
    r"report\s+`([^`\n]+)`\s*\(\s*`?([0-9a-fA-F]{64})`?\s*\)"
)
_FIGURE_EVIDENCE_RE = re.compile(
    r"figure\s+`([^`\n]+)`\s*\(\s*`?([0-9a-fA-F]{64})`?\s*\)"
)
_SCRIPT_EVIDENCE_RE = re.compile(r"`(bench/[^`\s]+\.py)`")
_COMMIT_URL_RE = re.compile(r"/commit/([0-9a-fA-F]{7,40})")
_STUDY_ID_RE = re.compile(r"\b(CAUSAL-RELAY-\d+)\b")


def _line_anchors(lines: List[str], line_start: int, pattern: re.Pattern) -> List[Dict[str, Any]]:
    out = []
    for j, line in enumerate(lines):
        if pattern.search(line):
            out.append({"line": line_start + j, "snippet": line})
    return out


def parse_claims_markdown(text: str) -> Dict[str, Dict[str, Any]]:
    lines = text.splitlines()
    matches: List[Tuple[int, str, str, str]] = []
    for idx, line in enumerate(lines):
        m = _HEADING_RE.match(line)
        if m:
            matches.append((idx, m.group(1), m.group(2), line))
    sections: Dict[str, Dict[str, Any]] = {}
    for cid in CLAIM_IDS:
        hits = [m for m in matches if m[1] == cid]
        if len(hits) != 1:
            raise AuditSetupError(
                f"CLAIMS.md: expected exactly one '## {cid}' section, found {len(hits)}"
            )
        start_idx, _, heading_title, heading_line_text = hits[0]
        end_idx = len(lines)
        for j in range(start_idx + 1, len(lines)):
            if _ANY_H2_RE.match(lines[j]):
                end_idx = j
                break
        sec_lines = lines[start_idx:end_idx]
        sec_text = "\n".join(sec_lines)
        line_start = start_idx + 1
        line_end = end_idx

        evidence_rel = None
        evidence_block: List[str] = []
        for j, line in enumerate(sec_lines):
            if line.strip().startswith("**Evidence.**"):
                evidence_rel = j
                evidence_block = [line]
                k = j + 1
                while k < len(sec_lines) and sec_lines[k].strip() and not sec_lines[k].strip().startswith("**"):
                    evidence_block.append(sec_lines[k])
                    k += 1
                break
        if evidence_rel is None:
            raise AuditSetupError(f"CLAIMS.md {cid}: missing '**Evidence.**' line")
        evidence_line = line_start + evidence_rel
        evidence_snippet = sec_lines[evidence_rel]
        evidence_text = " ".join(evidence_block)

        rep_matches = _REPORT_EVIDENCE_RE.findall(evidence_text)
        if len(rep_matches) != 1:
            raise AuditSetupError(
                f"CLAIMS.md {cid}: expected one report path+sha256 in Evidence, found {len(rep_matches)}"
            )
        fig_matches = _FIGURE_EVIDENCE_RE.findall(evidence_text)
        if len(fig_matches) != 1:
            raise AuditSetupError(
                f"CLAIMS.md {cid}: expected one figure path+sha256 in Evidence, found {len(fig_matches)}"
            )
        report_rel_raw, report_sha = rep_matches[0]
        figure_rel_raw, figure_sha = fig_matches[0]
        report_rel = _norm_rel(report_rel_raw)
        figure_rel = _norm_rel(figure_rel_raw)
        if report_rel is None:
            raise AuditSetupError(f"CLAIMS.md {cid}: unsafe/invalid report path {report_rel_raw!r}")
        if figure_rel is None:
            raise AuditSetupError(f"CLAIMS.md {cid}: unsafe/invalid figure path {figure_rel_raw!r}")

        scripts: List[str] = []
        for raw in _SCRIPT_EVIDENCE_RE.findall(sec_text):
            norm = _norm_rel(raw)
            if norm is None or not norm.startswith("bench/") or not norm.endswith(".py"):
                raise AuditSetupError(f"CLAIMS.md {cid}: unsafe script path {raw!r}")
            if norm not in scripts:
                scripts.append(norm)
        if not scripts:
            raise AuditSetupError(f"CLAIMS.md {cid}: no cited bench/*.py script found")

        commits = [m.group(1).lower() for m in _COMMIT_URL_RE.finditer(sec_text)]
        if not commits:
            raise AuditSetupError(f"CLAIMS.md {cid}: no /commit/<sha> URL found")

        heading_study_m = _STUDY_ID_RE.search(heading_title)
        heading_study = heading_study_m.group(1) if heading_study_m else None
        table_line = None
        table_snippet = None
        table_study = None
        table_re = re.compile(r"^\|\s*\*{0,2}" + re.escape(cid) + r"\*{0,2}\s*\|")
        for idx, line in enumerate(lines):
            if table_re.match(line):
                table_line = idx + 1
                table_snippet = line
                m_study = _STUDY_ID_RE.search(line)
                if m_study:
                    table_study = m_study.group(1)
                break
        if heading_study is None and table_study is None:
            raise AuditSetupError(
                f"CLAIMS.md {cid}: could not find CAUSAL-RELAY-nn study id in heading/table row"
            )

        sections[cid] = {
            "claim_id": cid,
            "heading": heading_title,
            "heading_line": line_start,
            "line_end": line_end,
            "heading_snippet": heading_line_text,
            "section_text": sec_text,
            "evidence_line": evidence_line,
            "evidence_snippet": evidence_snippet,
            "report_path": report_rel,
            "report_sha256": report_sha.lower(),
            "figure_path": figure_rel,
            "figure_sha256": figure_sha.lower(),
            "scripts": scripts,
            "commit_shas": commits,
            "heading_study_id": heading_study,
            "table_line": table_line,
            "table_snippet": table_snippet,
            "table_study_id": table_study,
            "script_anchor_lines": [a["line"] for a in _line_anchors(sec_lines, line_start, _SCRIPT_EVIDENCE_RE)],
            "commit_anchor_lines": [a["line"] for a in _line_anchors(sec_lines, line_start, _COMMIT_URL_RE)],
        }
    return sections


def _validate_hypothesis_entry(raw: Any) -> Tuple[bool, bool, Dict[str, Any], Optional[str]]:
    supported = raw.get("supported") if isinstance(raw, dict) else None
    failed = raw.get("failed_criteria") if isinstance(raw, dict) else None
    pos = raw.get("positive_seeds") if isinstance(raw, dict) else None
    reduced: Dict[str, Any] = {
        "supported": supported if type(supported) is bool else None,
        "failed_criteria": failed if isinstance(failed, list) else None,
        "positive_seeds": pos if _is_int(pos) else None,
        "consistent": False,
    }
    if not isinstance(raw, dict):
        return False, False, reduced, "entry is not an object"
    errs = []
    if type(supported) is not bool:
        errs.append("supported must be bool")
    if not isinstance(failed, list):
        errs.append("failed_criteria must be list")
    elif not all(isinstance(x, str) for x in failed):
        errs.append("failed_criteria items must be strings")
    if not _is_int(pos) or pos < 0:
        errs.append("positive_seeds must be non-negative int")
    if errs:
        return False, False, reduced, "; ".join(errs)
    consistent = (supported == (len(failed) == 0))
    reduced["consistent"] = consistent
    return True, consistent, reduced, None


def _observe_artifacts(root: Path, study_num: str) -> Dict[str, Any]:
    rel_dir = f"bench/causal_relay_{study_num}_artifacts"
    abs_dir = root / rel_dir
    exists = abs_dir.is_dir()
    files: List[str] = []
    if exists:
        try:
            files = sorted(
                p.relative_to(abs_dir).as_posix()
                for p in abs_dir.rglob("*")
                if p.is_file()
            )
        except OSError:
            files = []
    raw_re = re.compile(r"(per[_-]?item|item[_-]?(?:result|results|output|outputs|log|logs)|raw[_-]?(?:item|eval|score))", re.I)
    has_manifest = "manifest.json" in files
    has_checkpoints = any(f.startswith("checkpoints/") and re.search(r"_s\d+\.json$", f) for f in files)
    raw_present = any(raw_re.search(f) for f in files)
    return {
        "dir": rel_dir,
        "exists": exists,
        "file_count": len(files),
        "has_manifest_json": has_manifest,
        "has_per_seed_checkpoints": has_checkpoints,
        "raw_per_item_artifacts_present": raw_present,
    }


def _observe_environment(report: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[str], Dict[str, Any]]:
    env_raw = report.get("environment") if isinstance(report, dict) else None
    env = env_raw if isinstance(env_raw, dict) else None
    env_keys = sorted(env.keys()) if isinstance(env, dict) else []
    env_manifest_like = [k for k in env_keys if re.search(r"(model|tokenizer|revision|manifest)", k, re.I)]
    all_keys: List[str] = []

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(k, str):
                    all_keys.append(k)
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(report)
    key_re = re.compile(
        r"(?:model|tokenizer).*(?:revision|manifest|commit|sha|hash)|"
        r"(?:revision|manifest).*(?:model|tokenizer)",
        re.I,
    )
    manifest_like_keys = sorted(set(k for k in all_keys if key_re.search(k)))
    has_manifest = bool(env_manifest_like or manifest_like_keys)
    obs = {
        "environment": env,
        "environment_keys": env_keys,
        "environment_manifest_like_keys": env_manifest_like,
        "manifest_like_keys": manifest_like_keys,
        "environment_has_model_or_tokenizer_manifest": has_manifest,
    }
    return obs, env_keys, {"manifest_like_keys": manifest_like_keys, "has_manifest": has_manifest}


def _caveats_for_claim(
    cid: str,
    parsed: Dict[str, Any],
    root: Path,
    inputs: Dict[str, Any],
    all_claims_text: str,
) -> Tuple[Dict[str, Any], bool]:
    sec = parsed["section_text"]
    sec_lower = sec.lower()
    line_start = parsed["heading_line"]
    sec_lines = sec.splitlines()

    def anchors(pattern: re.Pattern) -> Tuple[List[int], List[Dict[str, Any]]]:
        items = _line_anchors(sec_lines, line_start, pattern)
        return [a["line"] for a in items], items

    timing_detected = cid == "C40" and (
        "pre-registration timing deviation" in sec_lower or "timing deviation" in sec_lower
    )
    timing_lines, timing_anchors = anchors(re.compile(r"pre-registration timing deviation|timing deviation", re.I))
    protocol_ref = cid == "C40" and (PROTOCOL_AUDIT_FILENAME in sec)
    protocol_path = PROTOCOL_AUDIT_FILENAME if protocol_ref else None
    protocol_exists = bool(protocol_ref and (root / PROTOCOL_AUDIT_FILENAME).is_file())
    if protocol_exists:
        _record_input(inputs, root, PROTOCOL_AUDIT_FILENAME)
    if timing_detected:
        if protocol_exists:
            timing_note = (
                "Disclosed pre-registration timing deviation is stated in C40 and "
                f"{PROTOCOL_AUDIT_FILENAME} exists; recorded as observed caveat, not a hard error."
            )
        elif protocol_ref:
            timing_note = (
                "Disclosed pre-registration timing deviation is stated in C40 but "
                f"{PROTOCOL_AUDIT_FILENAME} was not found under root; recorded as caveat/gap."
            )
        else:
            timing_note = "Disclosed pre-registration timing deviation is stated in C40; no protocol-audit filename reference parsed."
    else:
        timing_note = "No disclosed C40 pre-registration timing deviation statement found in this claim section."
    c40_caveat = {
        "detected": bool(timing_detected),
        "protocol_audit_referenced": bool(protocol_ref),
        "protocol_audit_path": protocol_path,
        "protocol_audit_exists": bool(protocol_exists),
        "anchor_lines": timing_lines,
        "anchors": timing_anchors,
        "note": timing_note,
    }

    pair_detected = cid == "C41" and bool(
        re.search(r"pair[- ]level audit caveat|pair[- ]level audit", sec, re.I)
    )
    pair_lines, pair_anchors = anchors(re.compile(r"pair[- ]level audit", re.I))
    c41_pair_caveat = {
        "detected": bool(pair_detected),
        "anchor_lines": pair_lines,
        "anchors": pair_anchors,
        "note": (
            "Disclosed C41 pair-level audit caveat is stated (symmetric-swap duplication / "
            "unique-pair reanalysis); recorded as observed caveat, not a hard error."
            if pair_detected
            else "No disclosed C41 pair-level audit caveat statement found in this claim section."
        ),
    }

    db_mentioned = "db35c7d" in sec
    sibling_mentioned = "_sibling_repo" in sec
    path_only_detected = cid in ("C41", "C42") and db_mentioned and sibling_mentioned
    shift_expected = SHIFT_SIG_C41 if cid == "C41" else (SHIFT_SIG_C42 if cid == "C42" else None)
    shift_lines, shift_anchors = anchors(re.compile(r"db35c7d|_sibling_repo|run_signature|" + re.escape(SHIFT_SIG_C41) + "|" + re.escape(SHIFT_SIG_C42)))
    shift_in_section = bool(shift_expected and shift_expected in sec)
    shift_in_claims = bool(shift_expected and shift_expected in all_claims_text)
    shift_note = (
        "Disclosed path-only `_sibling_repo` refactor via db35c7d is mentioned; "
        "executed report signature remains the pinned expectation and any post-refactor "
        "signature shift is recorded as an observed caveat, never a hash error. "
        "The documented post-refactor signature is recorded as written in CLAIMS.md "
        "and is NOT recomputed from current HEAD by this script; staleness is a gap."
        if path_only_detected
        else "No disclosed db35c7d/_sibling_repo path-only signature-shift caveat in this claim section."
    )
    c41_c42_shift = {
        "detected": bool(path_only_detected),
        "db35c7d_mentioned": bool(db_mentioned),
        "sibling_repo_mentioned": bool(sibling_mentioned),
        "documented_post_refactor_signature": shift_expected,
        "post_refactor_signature_recomputed": False,
        "post_refactor_signature_mentioned_in_section": shift_in_section,
        "post_refactor_signature_mentioned_in_claims": shift_in_claims,
        "anchor_lines": shift_lines,
        "anchors": shift_anchors,
        "note": shift_note,
    }
    caveats = {
        "c40_timing_deviation": c40_caveat,
        "c41_pair_level_audit": c41_pair_caveat,
        "c41_c42_path_only_signature_shift": c41_c42_shift,
    }
    protocol_audit_exists = bool(protocol_ref and protocol_exists)
    return caveats, protocol_audit_exists


def _audit_claim(
    root: Path,
    cid: str,
    parsed: Dict[str, Any],
    inputs: Dict[str, Any],
    git_info: Dict[str, Any],
    commit_cache: Dict[str, Dict[str, Any]],
    all_claims_text: str,
) -> Dict[str, Any]:
    expected = EXPECTED[cid]
    expected_study = expected["study_id"]
    expected_sig = expected["run_signature"]
    expected_seeds = expected["seeds"]
    hard_errors: List[str] = []

    claims_anchor = {
        "path": CLAIMS_REL,
        "heading": parsed["heading_snippet"],
        "heading_line": parsed["heading_line"],
        "line_start": parsed["heading_line"],
        "line_end": parsed["line_end"],
        "section_heading": parsed["heading"],
        "evidence_line": parsed["evidence_line"],
        "evidence_snippet": parsed["evidence_snippet"],
        "table_line": parsed["table_line"],
        "table_snippet": parsed["table_snippet"],
        "script_anchor_lines": parsed["script_anchor_lines"],
        "commit_anchor_lines": parsed["commit_anchor_lines"],
    }

    for label, value in (("heading", parsed["heading_study_id"]), ("table", parsed["table_study_id"])):
        if value is not None and value != expected_study:
            hard_errors.append(
                f"study_id_mismatch: claim {label} study id {value!r} != expected {expected_study!r}"
            )

    report_rel = parsed["report_path"]
    report_abs = root / report_rel
    report_exists = report_abs.is_file()
    report_sha_claimed = parsed["report_sha256"]
    report_sha_actual: Optional[str] = None
    report_hash_match = False
    report_strict_finite = False
    report: Optional[Dict[str, Any]] = None
    if report_exists:
        rec = _record_input(inputs, root, report_rel)
        if rec is not None:
            report_sha_actual = rec["sha256"]
            report_hash_match = (report_sha_actual == report_sha_claimed)
            if not report_hash_match:
                hard_errors.append(
                    f"report_hash_mismatch: {report_rel} actual {report_sha_actual} != claimed {report_sha_claimed}"
                )
        try:
            report = load_strict_json(report_abs)
            report_strict_finite = True
        except Exception as exc:
            hard_errors.append(f"report_parse_error: {report_rel}: {exc}")
    else:
        hard_errors.append(f"report_missing: {report_rel}")

    report_study_id: Optional[str] = None
    report_evidence_class: Optional[str] = None
    report_run_signature: Optional[str] = None
    signature_match = False
    if report is not None:
        raw_study = report.get("study_id")
        if isinstance(raw_study, str):
            report_study_id = raw_study
            if raw_study != expected_study:
                hard_errors.append(
                    f"study_id_mismatch: report study_id {raw_study!r} != expected {expected_study!r}"
                )
        else:
            hard_errors.append("study_id_mismatch: report study_id missing or not a string")
        raw_ev = report.get("evidence_class")
        if isinstance(raw_ev, str):
            report_evidence_class = raw_ev
            if raw_ev != EXPECTED_EVIDENCE_CLASS:
                hard_errors.append(
                    f"evidence_class_mismatch: report evidence_class {raw_ev!r} != {EXPECTED_EVIDENCE_CLASS!r}"
                )
        else:
            hard_errors.append("evidence_class_mismatch: report evidence_class missing or not a string")
        raw_sig = report.get("run_signature")
        if isinstance(raw_sig, str):
            report_run_signature = raw_sig
            signature_match = (raw_sig == expected_sig)
            if not signature_match:
                hard_errors.append(
                    f"run_signature_mismatch: report run_signature {raw_sig!r} != expected {expected_sig!r}"
                )
        else:
            hard_errors.append("run_signature_mismatch: report run_signature missing or not a string")
    else:
        signature_match = False

    sig_mentions = list(dict.fromkeys(HEX16_BOUND_RE.findall(parsed["section_text"])))
    signature_mentioned = bool(
        re.search(rf"(?<![0-9a-f]){re.escape(expected_sig)}(?![0-9a-f])", parsed["section_text"])
    )
    if not signature_mentioned:
        hard_errors.append(
            f"run_signature_not_mentioned_in_claim: {expected_sig} does not appear in CLAIMS.md {cid} section"
        )

    # Figure checks (from report figure_path relative to root).
    figure_path_claimed = parsed["figure_path"]
    figure_sha_claimed = parsed["figure_sha256"]
    figure_path_from_report: Optional[str] = None
    figure_sha_report: Optional[str] = None
    if report is not None:
        raw_fp = report.get("figure_path")
        if isinstance(raw_fp, str):
            figure_path_from_report = raw_fp
        raw_fs = report.get("figure_sha256")
        if isinstance(raw_fs, str):
            figure_sha_report = raw_fs
    fig_report_norm = _norm_rel(figure_path_from_report) if figure_path_from_report is not None else None
    fig_claim_norm = _norm_rel(figure_path_claimed)
    figure_path_match = bool(fig_report_norm is not None and fig_claim_norm is not None and fig_report_norm == fig_claim_norm)
    if report is not None:
        if figure_path_from_report is None:
            hard_errors.append("figure_path_mismatch: report figure_path missing or not a string")
        elif fig_report_norm is None:
            hard_errors.append(f"figure_path_mismatch: unsafe figure_path {figure_path_from_report!r}")
        elif not figure_path_match:
            hard_errors.append(
                f"figure_path_mismatch: report {fig_report_norm!r} != claim {fig_claim_norm!r}"
            )
        if figure_sha_report is None or not HEX64_RE.match(figure_sha_report):
            hard_errors.append("figure_hash_mismatch: report figure_sha256 missing or invalid 64-hex")

    figure_exists = False
    figure_sha_actual: Optional[str] = None
    figure_hashes_match = False
    if report is not None and fig_report_norm is not None:
        fig_abs = root / fig_report_norm
        if fig_abs.is_file():
            rec = _record_input(inputs, root, fig_report_norm)
            if rec is not None:
                figure_exists = True
                figure_sha_actual = rec["sha256"]
                all_equal = (
                    figure_sha_report is not None
                    and HEX64_RE.match(figure_sha_report)
                    and HEX64_RE.match(figure_sha_claimed)
                    and figure_sha_actual == figure_sha_report == figure_sha_claimed
                )
                figure_hashes_match = bool(all_equal)
                if not figure_hashes_match:
                    hard_errors.append(
                        "figure_hash_mismatch: "
                        f"actual {figure_sha_actual} / report {figure_sha_report} / claimed {figure_sha_claimed}"
                    )
        else:
            hard_errors.append(f"figure_missing: {fig_report_norm}")

    # Design seeds / design hashes.
    design = report.get("design") if isinstance(report, dict) else None
    seeds_raw = design.get("seeds") if isinstance(design, dict) else None
    seeds_match = _seeds_match(seeds_raw, expected_seeds)
    if report is not None and not seeds_match:
        hard_errors.append(
            f"seeds_mismatch: report design.seeds {seeds_raw!r} != expected {expected_seeds!r}"
        )
    design_hashes = {
        "in_template_sha256": (
            design.get("in_template_sha256")
            if isinstance(design, dict) and isinstance(design.get("in_template_sha256"), str)
            else None
        ),
        "oot_split_sha256": (
            design.get("oot_split_sha256")
            if isinstance(design, dict) and isinstance(design.get("oot_split_sha256"), str)
            else None
        ),
    }
    # Hypotheses H1..H4 (schema + supported <=> failed_criteria consistency).
    hypotheses_out: Dict[str, Any] = {}
    if report is None:
        for hk in HYPOTHESIS_KEYS:
            hypotheses_out[hk] = {
                "supported": None,
                "failed_criteria": None,
                "positive_seeds": None,
                "consistent": False,
            }
    else:
        raw_h = report.get("hypotheses")
        if not isinstance(raw_h, dict):
            hard_errors.append("hypothesis_schema_error: report.hypotheses missing or not an object")
            for hk in HYPOTHESIS_KEYS:
                hypotheses_out[hk] = {
                    "supported": None,
                    "failed_criteria": None,
                    "positive_seeds": None,
                    "consistent": False,
                }
        else:
            for hk in HYPOTHESIS_KEYS:
                entry = raw_h.get(hk)
                valid, consistent, reduced, err = _validate_hypothesis_entry(entry)
                hypotheses_out[hk] = reduced
                if not valid:
                    hard_errors.append(f"hypothesis_schema_error: {hk}: {err}")
                elif not consistent:
                    hard_errors.append(
                        f"hypothesis_inconsistent: {hk}: supported={reduced['supported']!r} "
                        f"but failed_criteria={reduced['failed_criteria']!r}"
                    )
    hypotheses_summary = _hypotheses_summary(hypotheses_out)

    # Cited scripts.
    scripts_out: List[Dict[str, Any]] = []
    for script_rel in parsed["scripts"]:
        script_abs = root / script_rel
        if script_abs.is_file():
            rec = _record_input(inputs, root, script_rel)
            if rec is not None:
                scripts_out.append(
                    {
                        "path": script_rel,
                        "exists": True,
                        "sha256": rec["sha256"],
                        "size": rec["size"],
                    }
                )
                continue
        scripts_out.append({"path": script_rel, "exists": False, "sha256": None, "size": None})
        hard_errors.append(f"script_missing: {script_rel}")

    # Prereg/commit URLs.
    commits_out: List[Dict[str, Any]] = []
    for sha in parsed["commit_shas"]:
        res = dict(commit_cache.get(sha) or {
            "sha": sha,
            "exists": False,
            "type": None,
            "resolved_sha": None,
            "subject": None,
            "error": "commit_not_checked",
        })
        commits_out.append(res)
        if not res["exists"]:
            if not git_info.get("git_available"):
                hard_errors.append(f"git_unavailable: cannot verify prereg commit {sha}")
            elif res.get("error") == "not_a_commit":
                hard_errors.append(
                    f"prereg_commit_not_commit: {sha} has git type {res.get('type')!r}"
                )
            else:
                hard_errors.append(f"prereg_commit_missing: {sha}")

    disclosed_caveats, protocol_audit_exists = _caveats_for_claim(
        cid, parsed, root, inputs, all_claims_text
    )

    env_obs, env_keys, env_info = _observe_environment(report)
    local_artifacts = _observe_artifacts(root, expected["study_num"])
    observations = dict(env_obs)
    observations.update(
        {
            "design_hashes": design_hashes,
            "local_artifacts": local_artifacts,
        }
    )

    gaps: List[Dict[str, Any]] = []
    if not env_info["has_manifest"]:
        gaps.append(
            {
                "id": "model_tokenizer_revision_manifest_absent",
                "status": "unverifiable_gap",
                "severity": "medium",
                "detail": (
                    f"report.environment keys={env_keys}; no model/tokenizer revision or "
                    "manifest field was found in report JSON, so upstream model/tokenizer "
                    "revisions cannot be tied to this offline artifact by this audit."
                ),
                "needed_evidence": (
                    "Pinned upstream model/tokenizer revisions or content hashes plus a "
                    "download/input manifest."
                ),
            }
        )
    if not local_artifacts["exists"]:
        gaps.append(
            {
                "id": "artifacts_dir_absent_under_root",
                "status": "unverifiable_gap",
                "severity": "medium",
                "detail": (
                    f"No artifacts directory {local_artifacts['dir']!r} exists under root; "
                    "checkpoints/artifacts kept only outside the repository cannot be "
                    "hashed or manifested by this offline root-scoped audit."
                ),
                "needed_evidence": (
                    "Commit artifacts/checkpoints or add a hash manifest under the repository "
                    "for this study's run outputs and input caches."
                ),
            }
        )
    if not local_artifacts["raw_per_item_artifacts_present"]:
        if local_artifacts["exists"]:
            detail = (
                f"Local artifacts dir {local_artifacts['dir']!r} has "
                f"{local_artifacts['file_count']} file(s) (manifest/checkpoints/maps); "
                "no raw per-item evaluation artifact was found in its filenames."
            )
        else:
            detail = (
                f"No local artifacts directory {local_artifacts['dir']!r} was found under "
                "root; raw per-item/per-seed evaluation artifacts are not present under root."
            )
        gaps.append(
            {
                "id": "raw_per_item_artifacts_not_found_locally",
                "status": "unverifiable_gap",
                "severity": "medium",
                "detail": detail,
                "needed_evidence": (
                    "Per-item/per-seed raw prediction logs or hashes sufficient to "
                    "recompute aggregate report values independently."
                ),
            }
        )
    gaps.append(
        {
            "id": "environment_snapshot_limited",
            "status": "unverifiable_gap",
            "severity": "low",
            "detail": (
                f"report.environment records only keys={env_keys}; no full package "
                "lockfile, OS build, accelerator details, or runtime command line is recorded."
            ),
            "needed_evidence": (
                "Full environment/package lockfile and command-line/runtime metadata for "
                "this run."
            ),
        }
    )
    gaps.append(
        {
            "id": "runner_head_signature_not_recomputed",
            "status": "unverifiable_gap",
            "severity": "medium",
            "detail": (
                "This audit verifies report.run_signature against the pinned executed "
                "signature and its mention in CLAIMS.md, but it does not recompute "
                "compute_run_signature() at current HEAD from runner source; therefore "
                "current-HEAD signature documentation/staleness is not settled here."
            ),
            "needed_evidence": (
                "Recompute each runner signature from the current HEAD blob and compare it "
                "with the executed and documented HEAD signatures, recording any drift."
            ),
        }
    )
    any_caveat = any(bool(c.get("detected")) for c in disclosed_caveats.values())
    if hard_errors:
        status = "FAIL"
    elif any_caveat:
        status = "PASS_WITH_DISCLOSED_CAVEATS"
    else:
        status = "PASS"
    verification_state = _verification_state(hard_errors)

    claim = {
        "claim_id": cid,
        "heading": parsed["heading"],
        "claims_anchor": claims_anchor,
        "study_id": expected_study,
        "expected_study_id": expected_study,
        "heading_study_id": parsed["heading_study_id"],
        "table_study_id": parsed["table_study_id"],
        "report_path": report_rel,
        "report_exists": report_exists,
        "report_strict_finite": report_strict_finite,
        "report_sha256_claimed": report_sha_claimed,
        "report_sha256_actual": report_sha_actual,
        "report_hash_match": report_hash_match,
        "figure_path_claimed": figure_path_claimed,
        "figure_path_from_report": figure_path_from_report,
        "figure_exists": figure_exists,
        "figure_sha256_claimed": figure_sha_claimed,
        "figure_sha256_report": figure_sha_report,
        "figure_sha256_actual": figure_sha_actual,
        "figure_hashes_match": figure_hashes_match,
        "figure_path_match": figure_path_match,
        "scripts": scripts_out,
        "prereg_commits": commits_out,
        "report_study_id": report_study_id,
        "report_evidence_class": report_evidence_class,
        "report_run_signature": report_run_signature,
        "expected_run_signature": expected_sig,
        "signature_match": signature_match,
        "signature_mentions": sig_mentions,
        "signature_mentioned_in_claim": signature_mentioned,
        "seeds": seeds_raw,
        "expected_seeds": expected_seeds,
        "seeds_match": seeds_match,
        "design_hashes": design_hashes,
        "hypotheses": hypotheses_out,
        "hypotheses_summary": hypotheses_summary,
        "disclosed_caveats": disclosed_caveats,
        "cited_protocol_audit_exists": protocol_audit_exists,
        "observations": observations,
        "gaps": gaps,
        "hard_errors": hard_errors,
        "verification_state": verification_state,
        "status": status,
    }
    return claim


def _build_summary(claims: List[Dict[str, Any]]) -> Dict[str, Any]:
    hard_error_claims = [c["claim_id"] for c in claims if c.get("hard_errors")]
    hard_error_count = sum(len(c.get("hard_errors") or []) for c in claims)
    disclosed = {
        key: any(
            bool(((c.get("disclosed_caveats") or {}).get(key) or {}).get("detected"))
            for c in claims
        )
        for key in CAVEAT_KEYS
    }
    status = (
        "FAIL"
        if hard_error_count > 0
        else ("PASS_WITH_DISCLOSED_CAVEATS" if any(disclosed.values()) else "PASS")
    )
    return {
        "n_claims": len(claims),
        "hard_error_count": hard_error_count,
        "hard_error_claims": hard_error_claims,
        "claims_checked": len(claims),
        "all_hashes_match": all(
            bool(c.get("report_hash_match")) and bool(c.get("figure_hashes_match")) for c in claims
        ),
        "all_figures_match": all(
            bool(c.get("figure_exists"))
            and bool(c.get("figure_path_match"))
            and bool(c.get("figure_hashes_match"))
            for c in claims
        ),
        "all_commits_exist": all(
            all(
                isinstance(pc, dict) and pc.get("exists") is True and pc.get("type") == "commit"
                for pc in (c.get("prereg_commits") or [])
            )
            and bool(c.get("prereg_commits"))
            for c in claims
        ),
        "all_scripts_exist": all(
            all(isinstance(s, dict) and s.get("exists") is True for s in (c.get("scripts") or []))
            and bool(c.get("scripts"))
            for c in claims
        ),
        "all_hypotheses_consistent": all(
            all(
                isinstance((c.get("hypotheses") or {}).get(hk), dict)
                and (c.get("hypotheses") or {}).get(hk, {}).get("consistent") is True
                for hk in HYPOTHESIS_KEYS
            )
            for c in claims
        ),
        "disclosed_caveats": disclosed,
        "gap_claims": [c["claim_id"] for c in claims if c.get("gaps")],
        "status": status,
    }


def run_audit(root: Any) -> Dict[str, Any]:
    started = time.perf_counter()
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise AuditSetupError(f"root directory not found: {root_path}")
    claims_path = root_path / CLAIMS_REL
    if not claims_path.is_file():
        raise AuditSetupError(f"missing required markdown file: {claims_path}")
    try:
        text = claims_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AuditSetupError(f"cannot read {claims_path}: {exc}") from exc
    parsed_sections = parse_claims_markdown(text)
    all_claims_text = "\n".join(parsed_sections[cid]["section_text"] for cid in CLAIM_IDS)
    inputs: Dict[str, Any] = {}
    _record_input(inputs, root_path, CLAIMS_REL)
    git_info = _git_snapshot(root_path)
    all_commit_shas = [
        sha for cid in CLAIM_IDS for sha in parsed_sections[cid]["commit_shas"]
    ]
    commit_cache = _check_commits(root_path, all_commit_shas, bool(git_info.get("git_available")))
    claims_out: List[Dict[str, Any]] = []
    for cid in CLAIM_IDS:
        claims_out.append(
            _audit_claim(
                root_path,
                cid,
                parsed_sections[cid],
                inputs,
                git_info,
                commit_cache,
                all_claims_text,
            )
        )
    summary = _build_summary(claims_out)
    elapsed = round(time.perf_counter() - started, 6)
    out = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "status_note": STATUS_NOTE,
        "generated_at_utc": _now_utc(),
        "runtime_seconds": elapsed,
        "script": _script_meta(),
        "repo": git_info,
        "root": str(root_path),
        "inputs": inputs,
        "claims": claims_out,
        "summary": summary,
    }
    validate_audit(out, require_expected=True)
    return out


def validate_audit(obj: Any, require_expected: bool = True) -> None:
    """Validate audit structure/consistency; raise AuditValidationError on failure."""
    finite = _finite_errors(obj)
    if finite:
        raise AuditValidationError(finite)
    if not isinstance(obj, dict):
        raise AuditValidationError(["root must be a JSON object"])
    errors: List[str] = []

    def err(msg: str) -> None:
        errors.append(msg)

    def is_hex64(v: Any) -> bool:
        return isinstance(v, str) and bool(HEX64_RE.match(v))

    if obj.get("schema") != SCHEMA:
        err(f"schema must be {SCHEMA!r}, got {obj.get('schema')!r}")
    if obj.get("schema_version") != SCHEMA_VERSION:
        err(f"schema_version must be {SCHEMA_VERSION!r}")
    if obj.get("kind") != KIND:
        err(f"kind must be {KIND!r}")
    if not isinstance(obj.get("status_note"), str) or not obj.get("status_note"):
        err("status_note must be a non-empty string")
    if not isinstance(obj.get("generated_at_utc"), str) or not obj.get("generated_at_utc"):
        err("generated_at_utc must be a non-empty string")
    rt = obj.get("runtime_seconds")
    if not _is_number(rt) or rt < 0:
        err("runtime_seconds must be a finite non-negative number")
    if not isinstance(obj.get("root"), str) or not obj.get("root"):
        err("root must be a non-empty string")
    script = obj.get("script")
    if not isinstance(script, dict):
        err("script must be an object")
    else:
        if not isinstance(script.get("path"), str) or not script.get("path"):
            err("script.path must be a non-empty string")
        if not is_hex64(script.get("sha256")):
            err("script.sha256 must be 64-hex")
        if not _is_int(script.get("size")) or script.get("size") < 0:
            err("script.size must be a non-negative int")
    repo = obj.get("repo")
    if not isinstance(repo, dict):
        err("repo must be an object")
    else:
        if type(repo.get("git_available")) is not bool:
            err("repo.git_available must be bool")
        if not isinstance(repo.get("status_short"), str):
            err("repo.status_short must be string")
        for k in ("head", "branch"):
            if repo.get(k) is not None and not isinstance(repo.get(k), str):
                err(f"repo.{k} must be string or null")
        if repo.get("git_available") is True:
            if not isinstance(repo.get("head"), str) or not repo.get("head"):
                err("repo.head must be non-empty when git_available is true")
            if not isinstance(repo.get("branch"), str) or not repo.get("branch"):
                err("repo.branch must be non-empty when git_available is true")
    inputs = obj.get("inputs")
    if not isinstance(inputs, dict):
        err("inputs must be an object")
    else:
        for k, v in inputs.items():
            if not isinstance(k, str) or _norm_rel(k) is None:
                err(f"inputs key is not a safe relative path: {k!r}")
            if not isinstance(v, dict):
                err(f"inputs[{k!r}] must be an object")
                continue
            if not _is_int(v.get("size")) or v.get("size") < 0:
                err(f"inputs[{k!r}].size must be non-negative int")
            if not is_hex64(v.get("sha256")):
                err(f"inputs[{k!r}].sha256 must be 64-hex")
            if not isinstance(v.get("mtime_iso"), str) or not v.get("mtime_iso"):
                err(f"inputs[{k!r}].mtime_iso must be non-empty string")

    claims = obj.get("claims")
    if not isinstance(claims, list):
        err("claims must be a list")
        claims = []
    if require_expected and len(claims) != 4:
        err(f"claims must contain exactly 4 claims, got {len(claims)}")
    ids = [c.get("claim_id") if isinstance(c, dict) else None for c in claims]
    if require_expected and ids != list(CLAIM_IDS):
        err(f"claims claim_id order must be {list(CLAIM_IDS)}, got {ids!r}")
    claim_info: List[Dict[str, Any]] = []
    for idx, c in enumerate(claims):
        ctx = f"claims[{idx}]"
        if not isinstance(c, dict):
            err(f"{ctx} must be an object")
            continue
        cid = c.get("claim_id")
        if not isinstance(cid, str) or not cid:
            err(f"{ctx}.claim_id must be non-empty string")
            cid = f"<invalid-{idx}>"
        else:
            ctx = f"claim {cid}"
        exp = EXPECTED.get(cid) if cid in EXPECTED else None
        if require_expected and exp is None:
            err(f"{ctx}: unexpected claim_id {cid!r}")
        if not isinstance(c.get("heading"), str) or not c.get("heading"):
            err(f"{ctx}: heading must be non-empty string")
        anchor = c.get("claims_anchor")
        if not isinstance(anchor, dict):
            err(f"{ctx}: claims_anchor must be an object")
        else:
            if not isinstance(anchor.get("path"), str) or not anchor.get("path"):
                err(f"{ctx}: claims_anchor.path must be non-empty string")
            for k in ("line_start", "line_end", "heading_line", "evidence_line"):
                if not _is_int(anchor.get(k)) or anchor.get(k) < 1:
                    err(f"{ctx}: claims_anchor.{k} must be positive int")
            if (
                _is_int(anchor.get("line_start"))
                and _is_int(anchor.get("line_end"))
                and anchor.get("line_end") < anchor.get("line_start")
            ):
                err(f"{ctx}: claims_anchor.line_end < line_start")
            for k in ("heading", "section_heading", "evidence_snippet"):
                if not isinstance(anchor.get(k), str) or not anchor.get(k):
                    err(f"{ctx}: claims_anchor.{k} must be non-empty string")
            if anchor.get("table_line") is not None:
                if not _is_int(anchor.get("table_line")) or anchor.get("table_line") < 1:
                    err(f"{ctx}: claims_anchor.table_line must be positive int or null")
                if not isinstance(anchor.get("table_snippet"), str):
                    err(f"{ctx}: claims_anchor.table_snippet must be string when table_line set")
            for k in ("script_anchor_lines", "commit_anchor_lines"):
                v = anchor.get(k)
                if not isinstance(v, list) or not all(_is_int(x) and x >= 1 for x in v):
                    err(f"{ctx}: claims_anchor.{k} must be list of positive ints")

        study_id = c.get("study_id")
        expected_study_id = c.get("expected_study_id")
        if not isinstance(study_id, str) or not study_id:
            err(f"{ctx}: study_id must be non-empty string")
        if not isinstance(expected_study_id, str) or not expected_study_id:
            err(f"{ctx}: expected_study_id must be non-empty string")
        if isinstance(study_id, str) and isinstance(expected_study_id, str) and study_id != expected_study_id:
            err(f"{ctx}: study_id != expected_study_id")
        if require_expected and exp is not None:
            if study_id != exp["study_id"]:
                err(f"{ctx}: study_id {study_id!r} != expected {exp['study_id']!r}")
            if expected_study_id != exp["study_id"]:
                err(f"{ctx}: expected_study_id {expected_study_id!r} != {exp['study_id']!r}")
        heading_study = c.get("heading_study_id")
        table_study = c.get("table_study_id")
        if heading_study is not None and not isinstance(heading_study, str):
            err(f"{ctx}: heading_study_id must be string or null")
        if table_study is not None and not isinstance(table_study, str):
            err(f"{ctx}: table_study_id must be string or null")
        if isinstance(heading_study, str) and heading_study != expected_study_id:
            err(f"{ctx}: heading_study_id {heading_study!r} != {expected_study_id!r}")
        if isinstance(table_study, str) and table_study != expected_study_id:
            err(f"{ctx}: table_study_id {table_study!r} != {expected_study_id!r}")

        report_path = c.get("report_path")
        if not isinstance(report_path, str) or _norm_rel(report_path) is None:
            err(f"{ctx}: report_path must be safe relative path")
        report_exists = c.get("report_exists")
        report_strict = c.get("report_strict_finite")
        report_hash_match = c.get("report_hash_match")
        for k, v in (("report_exists", report_exists), ("report_strict_finite", report_strict), ("report_hash_match", report_hash_match)):
            if type(v) is not bool:
                err(f"{ctx}: {k} must be bool")
        report_sha_claimed = c.get("report_sha256_claimed")
        report_sha_actual = c.get("report_sha256_actual")
        if not is_hex64(report_sha_claimed):
            err(f"{ctx}: report_sha256_claimed must be 64-hex")
        if report_sha_actual is not None and not is_hex64(report_sha_actual):
            err(f"{ctx}: report_sha256_actual must be 64-hex or null")
        if report_exists is True and not is_hex64(report_sha_actual):
            err(f"{ctx}: report_sha256_actual required when report_exists=true")
        if report_exists is False and report_sha_actual is not None:
            err(f"{ctx}: report_sha256_actual must be null when report_exists=false")
        if report_hash_match is True:
            if not (report_exists is True and is_hex64(report_sha_actual) and report_sha_actual == report_sha_claimed):
                err(f"{ctx}: report_hash_match=true inconsistent with existence/hashes")

        report_study_id = c.get("report_study_id")
        report_evidence_class = c.get("report_evidence_class")
        report_run_signature = c.get("report_run_signature")
        expected_run_signature = c.get("expected_run_signature")
        signature_match = c.get("signature_match")
        signature_mentioned = c.get("signature_mentioned_in_claim")
        for k, v in (("report_study_id", report_study_id), ("report_evidence_class", report_evidence_class), ("report_run_signature", report_run_signature)):
            if v is not None and not isinstance(v, str):
                err(f"{ctx}: {k} must be string or null")
        if not isinstance(expected_run_signature, str) or not expected_run_signature:
            err(f"{ctx}: expected_run_signature must be non-empty string")
        for k, v in (("signature_match", signature_match), ("signature_mentioned_in_claim", signature_mentioned)):
            if type(v) is not bool:
                err(f"{ctx}: {k} must be bool")
        if require_expected and exp is not None and expected_run_signature != exp["run_signature"]:
            err(f"{ctx}: expected_run_signature {expected_run_signature!r} != {exp['run_signature']!r}")
        if isinstance(expected_run_signature, str) and type(signature_match) is bool:
            if signature_match != (report_run_signature == expected_run_signature):
                err(f"{ctx}: signature_match inconsistent with report_run_signature/expected_run_signature")
        sig_mentions = c.get("signature_mentions")
        if not isinstance(sig_mentions, list) or not all(isinstance(x, str) for x in sig_mentions):
            err(f"{ctx}: signature_mentions must be list of strings")
        if isinstance(report_study_id, str) and isinstance(expected_study_id, str) and report_study_id != expected_study_id:
            pass  # tolerated as a mismatch flagged by hard_errors below
        if isinstance(report_evidence_class, str) and report_evidence_class != EXPECTED_EVIDENCE_CLASS:
            pass

        fig_path_claimed = c.get("figure_path_claimed")
        fig_path_report = c.get("figure_path_from_report")
        if not isinstance(fig_path_claimed, str) or _norm_rel(fig_path_claimed) is None:
            err(f"{ctx}: figure_path_claimed must be safe relative path")
        if fig_path_report is not None and not isinstance(fig_path_report, str):
            err(f"{ctx}: figure_path_from_report must be string or null")
        fig_sha_claimed = c.get("figure_sha256_claimed")
        fig_sha_report = c.get("figure_sha256_report")
        fig_sha_actual = c.get("figure_sha256_actual")
        if not is_hex64(fig_sha_claimed):
            err(f"{ctx}: figure_sha256_claimed must be 64-hex")
        for k, v in (("figure_sha256_report", fig_sha_report), ("figure_sha256_actual", fig_sha_actual)):
            if v is not None and not is_hex64(v):
                err(f"{ctx}: {k} must be 64-hex or null")
        fig_exists = c.get("figure_exists")
        fig_path_match = c.get("figure_path_match")
        fig_hashes_match = c.get("figure_hashes_match")
        for k, v in (("figure_exists", fig_exists), ("figure_path_match", fig_path_match), ("figure_hashes_match", fig_hashes_match)):
            if type(v) is not bool:
                err(f"{ctx}: {k} must be bool")
        comp_path_match = bool(
            isinstance(fig_path_report, str)
            and _norm_rel(fig_path_report) is not None
            and _norm_rel(fig_path_report) == _norm_rel(fig_path_claimed)
        )
        if type(fig_path_match) is bool and fig_path_match != comp_path_match:
            err(f"{ctx}: figure_path_match inconsistent with claimed/report paths")
        if fig_exists is True and not is_hex64(fig_sha_actual):
            err(f"{ctx}: figure_sha256_actual required when figure_exists=true")
        if fig_exists is False and fig_sha_actual is not None:
            err(f"{ctx}: figure_sha256_actual must be null when figure_exists=false")
        if fig_hashes_match is True:
            if not (
                fig_exists is True
                and is_hex64(fig_sha_actual)
                and is_hex64(fig_sha_report)
                and fig_sha_actual == fig_sha_report == fig_sha_claimed
            ):
                err(f"{ctx}: figure_hashes_match=true inconsistent with existence/hashes")
        seeds_expected = c.get("expected_seeds")
        seeds_val = c.get("seeds")
        seeds_match = c.get("seeds_match")
        if not _seeds_window_valid(seeds_expected):
            err(f"{ctx}: expected_seeds must be 5 unique ascending ints")
        if require_expected and exp is not None and seeds_expected != exp["seeds"]:
            err(f"{ctx}: expected_seeds {seeds_expected!r} != {exp['seeds']!r}")
        if type(seeds_match) is not bool:
            err(f"{ctx}: seeds_match must be bool")
        elif seeds_match != _seeds_match(seeds_val, seeds_expected):
            err(f"{ctx}: seeds_match inconsistent with seeds/expected_seeds")

        dh = c.get("design_hashes")
        if not isinstance(dh, dict):
            err(f"{ctx}: design_hashes must be object")
        else:
            for k in ("in_template_sha256", "oot_split_sha256"):
                v = dh.get(k)
                if v is not None and not is_hex64(v):
                    err(f"{ctx}: design_hashes.{k} must be 64-hex or null")

        hypotheses = c.get("hypotheses")
        hyp_consistent_all = True
        if not isinstance(hypotheses, dict):
            err(f"{ctx}: hypotheses must be object")
            hypotheses = {}
            hyp_consistent_all = False
        for hk in HYPOTHESIS_KEYS:
            entry = hypotheses.get(hk)
            if not isinstance(entry, dict):
                err(f"{ctx}: hypotheses.{hk} missing or not object")
                hyp_consistent_all = False
                continue
            missing_keys = [k for k in ("supported", "failed_criteria", "positive_seeds", "consistent") if k not in entry]
            if missing_keys:
                err(f"{ctx}: hypotheses.{hk} missing keys {missing_keys}")
                hyp_consistent_all = False
                continue
            h_sup = entry.get("supported")
            h_fc = entry.get("failed_criteria")
            h_pos = entry.get("positive_seeds")
            h_cons = entry.get("consistent")
            if type(h_cons) is not bool:
                err(f"{ctx}: hypotheses.{hk}.consistent must be bool")
                hyp_consistent_all = False
                continue
            types_ok = (
                type(h_sup) is bool
                and isinstance(h_fc, list)
                and all(isinstance(x, str) for x in h_fc)
                and _is_int(h_pos)
                and h_pos >= 0
            )
            if types_ok:
                expected_cons = (h_sup == (len(h_fc) == 0))
                if h_cons != expected_cons:
                    err(
                        f"{ctx}: hypotheses.{hk}.consistent={h_cons} inconsistent with "
                        f"supported={h_sup}/failed_criteria={h_fc!r}"
                    )
                if not expected_cons and h_cons is True:
                    hyp_consistent_all = False
            else:
                if h_cons is True:
                    err(f"{ctx}: hypotheses.{hk}.consistent=true requires bool supported, string-list failed_criteria, non-negative int positive_seeds")
                    hyp_consistent_all = False
            if h_cons is not True:
                hyp_consistent_all = False
        if not isinstance(hypotheses.get("H1"), dict) or not all(isinstance(hypotheses.get(hk), dict) for hk in HYPOTHESIS_KEYS):
            hyp_consistent_all = False
        hs = c.get("hypotheses_summary")
        expected_hs = _hypotheses_summary(hypotheses if isinstance(hypotheses, dict) else {})
        if not isinstance(hs, dict):
            err(f"{ctx}: hypotheses_summary must be object")
        elif hs != expected_hs:
            err(f"{ctx}: hypotheses_summary does not match hypotheses/recomputed summary")

        caveats = c.get("disclosed_caveats")
        caveat_detected: Dict[str, bool] = {k: False for k in CAVEAT_KEYS}
        if not isinstance(caveats, dict):
            err(f"{ctx}: disclosed_caveats must be object")
        else:
            for ck in CAVEAT_KEYS:
                ce = caveats.get(ck)
                if not isinstance(ce, dict):
                    err(f"{ctx}: disclosed_caveats.{ck} missing or not object")
                    continue
                if type(ce.get("detected")) is not bool:
                    err(f"{ctx}: disclosed_caveats.{ck}.detected must be bool")
                else:
                    caveat_detected[ck] = ce.get("detected") is True
                if not isinstance(ce.get("note"), str) or not ce.get("note"):
                    err(f"{ctx}: disclosed_caveats.{ck}.note must be non-empty string")
                if ck == "c41_c42_path_only_signature_shift":
                    dpost = ce.get("documented_post_refactor_signature")
                    if dpost is not None and not isinstance(dpost, str):
                        err(f"{ctx}: documented_post_refactor_signature must be string or null")
                    if type(ce.get("post_refactor_signature_recomputed")) is not bool:
                        err(f"{ctx}: post_refactor_signature_recomputed must be bool")
        if type(c.get("cited_protocol_audit_exists")) is not bool:
            err(f"{ctx}: cited_protocol_audit_exists must be bool")

        scripts = c.get("scripts")
        scripts_all_exist = bool(scripts)
        if not isinstance(scripts, list) or not scripts:
            err(f"{ctx}: scripts must be non-empty list")
            scripts = []
            scripts_all_exist = False
        for si, s in enumerate(scripts):
            if not isinstance(s, dict):
                err(f"{ctx}: scripts[{si}] must be object")
                scripts_all_exist = False
                continue
            sp = s.get("path")
            if not isinstance(sp, str) or _norm_rel(sp) is None or not sp.startswith("bench/") or not sp.endswith(".py"):
                err(f"{ctx}: scripts[{si}].path must be a safe bench/*.py path")
            sx = s.get("exists")
            if type(sx) is not bool:
                err(f"{ctx}: scripts[{si}].exists must be bool")
                scripts_all_exist = False
                continue
            if sx is True:
                if not is_hex64(s.get("sha256")):
                    err(f"{ctx}: scripts[{si}].sha256 must be 64-hex when exists")
                if not _is_int(s.get("size")) or s.get("size") < 0:
                    err(f"{ctx}: scripts[{si}].size must be non-negative int when exists")
            else:
                scripts_all_exist = False

        commits = c.get("prereg_commits")
        commits_all_exist = bool(commits)
        if not isinstance(commits, list) or not commits:
            err(f"{ctx}: prereg_commits must be non-empty list")
            commits = []
            commits_all_exist = False
        for pi, pc in enumerate(commits):
            if not isinstance(pc, dict):
                err(f"{ctx}: prereg_commits[{pi}] must be object")
                commits_all_exist = False
                continue
            sha = pc.get("sha")
            if not isinstance(sha, str) or not COMMIT_SHA_RE.match(sha):
                err(f"{ctx}: prereg_commits[{pi}].sha must be 7-40 lowercase hex")
            px = pc.get("exists")
            if type(px) is not bool:
                err(f"{ctx}: prereg_commits[{pi}].exists must be bool")
                commits_all_exist = False
                continue
            if px is True:
                if pc.get("type") != "commit":
                    err(f"{ctx}: prereg_commits[{pi}].type must be 'commit' when exists=true")
                    commits_all_exist = False
                if "subject" in pc and pc.get("subject") is not None and not isinstance(pc.get("subject"), str):
                    err(f"{ctx}: prereg_commits[{pi}].subject must be string or null")
            else:
                commits_all_exist = False

        gaps = c.get("gaps")
        if not isinstance(gaps, list):
            err(f"{ctx}: gaps must be list")
            gaps = []
        else:
            for gi, g in enumerate(gaps):
                if not isinstance(g, dict):
                    err(f"{ctx}: gaps[{gi}] must be object")
                    continue
                for k in ("id", "status", "severity", "detail", "needed_evidence"):
                    if not isinstance(g.get(k), str) or not g.get(k):
                        err(f"{ctx}: gaps[{gi}].{k} must be non-empty string")
        if not isinstance(c.get("observations"), dict):
            err(f"{ctx}: observations must be object")

        hard_errors = c.get("hard_errors")
        if not isinstance(hard_errors, list) or not all(isinstance(x, str) and x for x in hard_errors):
            err(f"{ctx}: hard_errors must be list of non-empty strings")
            hard_errors = [x for x in hard_errors if isinstance(x, str)] if isinstance(hard_errors, list) else []
        status = c.get("status")
        any_caveat_here = any(caveat_detected.values())
        expected_status = "FAIL" if hard_errors else ("PASS_WITH_DISCLOSED_CAVEATS" if any_caveat_here else "PASS")
        if status != expected_status:
            err(f"{ctx}: status {status!r} != expected {expected_status!r}")
        vstate = c.get("verification_state")
        expected_vstate = _verification_state(hard_errors)
        if vstate != expected_vstate:
            err(f"{ctx}: verification_state {vstate!r} != expected {expected_vstate!r}")

        core_ok = bool(
            report_exists is True
            and report_strict is True
            and report_hash_match is True
            and report_study_id == expected_study_id
            and report_evidence_class == EXPECTED_EVIDENCE_CLASS
            and signature_match is True
            and signature_mentioned is True
            and fig_exists is True
            and fig_path_match is True
            and fig_hashes_match is True
            and seeds_match is True
            and hyp_consistent_all is True
            and scripts_all_exist is True
            and commits_all_exist is True
            and (heading_study == expected_study_id if heading_study is not None else True)
            and (table_study == expected_study_id if table_study is not None else True)
        )
        if core_ok and hard_errors:
            err(f"{ctx}: hard_errors must be empty when all required checks pass")
        if not core_ok and not hard_errors:
            err(f"{ctx}: hard_errors must be non-empty when a required check fails")

        claim_info.append(
            {
                "claim_id": cid,
                "hard_errors": hard_errors,
                "report_hash_match": report_hash_match is True,
                "figure_hashes_match": fig_hashes_match is True,
                "figure_exists": fig_exists is True,
                "figure_path_match": fig_path_match is True,
                "commits_all_exist": commits_all_exist,
                "scripts_all_exist": scripts_all_exist,
                "hypotheses_consistent": hyp_consistent_all,
                "caveats": caveat_detected,
                "has_gaps": bool(gaps),
            }
        )
    summary = obj.get("summary")
    if not isinstance(summary, dict):
        err("summary must be an object")
    else:
        exp_summary = {
            "n_claims": len(claims),
            "hard_error_count": sum(len(x["hard_errors"]) for x in claim_info),
            "hard_error_claims": [x["claim_id"] for x in claim_info if x["hard_errors"]],
            "claims_checked": len(claims),
            "all_hashes_match": all(
                x["report_hash_match"] and x["figure_hashes_match"] for x in claim_info
            ),
            "all_figures_match": all(
                x["figure_exists"] and x["figure_path_match"] and x["figure_hashes_match"]
                for x in claim_info
            ),
            "all_commits_exist": all(x["commits_all_exist"] for x in claim_info),
            "all_scripts_exist": all(x["scripts_all_exist"] for x in claim_info),
            "all_hypotheses_consistent": all(x["hypotheses_consistent"] for x in claim_info),
            "disclosed_caveats": {
                ck: any(x["caveats"].get(ck, False) for x in claim_info) for ck in CAVEAT_KEYS
            },
            "gap_claims": [x["claim_id"] for x in claim_info if x["has_gaps"]],
            "status": (
                "FAIL"
                if any(x["hard_errors"] for x in claim_info)
                else (
                    "PASS_WITH_DISCLOSED_CAVEATS"
                    if any(
                        val for x in claim_info for val in x["caveats"].values()
                    )
                    else "PASS"
                )
            ),
        }
        for key, val in exp_summary.items():
            if key not in summary:
                err(f"summary.{key} missing")
            elif summary.get(key) != val:
                err(f"summary.{key} inconsistent: got {summary.get(key)!r}, expected {val!r}")
        # Also check no hard_errors/status contradiction across top-level summary/claims.
        if isinstance(summary.get("disclosed_caveats"), dict):
            for ck in CAVEAT_KEYS:
                if type(summary["disclosed_caveats"].get(ck)) is not bool:
                    err(f"summary.disclosed_caveats.{ck} must be bool")

    if errors:
        raise AuditValidationError(errors)


def serialize_audit(obj: Dict[str, Any]) -> str:
    try:
        text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise AuditValidationError([f"cannot serialize audit with allow_nan=False: {exc}"]) from exc
    # Validate the exact parsed-back JSON before any write.
    parsed_back = _json_loads_strict(text, source="<serialized audit>")
    validate_audit(parsed_back, require_expected=True)
    return text


def write_audit_atomic(obj: Dict[str, Any], out_path: Any) -> None:
    text = serialize_audit(obj)
    target = Path(out_path)
    parent = target.parent
    if not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, target)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def verify_audit_file(path: Any) -> Tuple[bool, str]:
    try:
        obj = load_strict_json(path)
        validate_audit(obj, require_expected=True)
    except Exception as exc:
        return False, f"INVALID: {exc}"
    summary = obj.get("summary", {})
    return True, (
        f"OK: {path} schema={obj.get('schema')} status={summary.get('status')} "
        f"claims={len(obj.get('claims', []))} hard_errors={summary.get('hard_error_count')}"
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline read-only provenance audit for C39-C42 (internal audit, not a claim)."
    )
    parser.add_argument("--root", default=DEFAULT_ROOT, help="repository root (default: .)")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output JSON path (default: {DEFAULT_OUT})")
    parser.add_argument(
        "--verify-only",
        metavar="JSON",
        default=None,
        help="validate an existing audit JSON only; print OK/error and exit 0/1 without writing",
    )
    args = parser.parse_args(argv)

    if args.verify_only is not None:
        ok, message = verify_audit_file(args.verify_only)
        print(message, file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1

    try:
        obj = run_audit(args.root)
        write_audit_atomic(obj, args.out)
    except (AuditSetupError, AuditValidationError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    summary = obj["summary"]
    print(
        f"AUDIT status={summary['status']} claims={summary['n_claims']} "
        f"hard_errors={summary['hard_error_count']} out={args.out}"
    )
    return 0 if summary["hard_error_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
