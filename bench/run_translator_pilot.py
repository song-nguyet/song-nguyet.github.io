#!/usr/bin/env python3
"""DRAFT-UNIVERSAL-TRANSLATOR development pilot CLI (audit stage; no downloads, no claims).

Development-only: two cached model families only, scope deviation
`two_family_no_unseen_pair`, no hidden split, no confirmatory claim.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

try:
    from . import relay_atlas_audit as atlas_audit
except ImportError:  # script mode
    import relay_atlas_audit as atlas_audit

AUDIT_SCHEMA = "neuralese.translator-resource-audit.v1"
MINIMUM_ELIGIBLE_FOR_FREEZE = 3
SCOPE_DEVIATION = "two_family_no_unseen_pair"


def audit_translator_models(
    tmp_root: Path | str,
    *,
    pins: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Read-only cached-model audit for the translator development pilot."""
    base = atlas_audit.audit_models(tmp_root, pins=pins)
    eligible = list(base["eligible"])
    unavailable = list(base["unavailable"])
    # Pythia-70M has only tokenizer/config cached locally (no weights) and is
    # reserved to the active C50/C51 workstream; keep both facts explicit in a
    # single reserved record (avoid duplicating the base audit entry).
    reserved = [r for r in base["reserved"] if r.get("id") != "EleutherAI/pythia-70m"]
    pythia_tokens = Path(tmp_root).expanduser().resolve() / "pythia_70m"
    reserved.append({
        "id": "EleutherAI/pythia-70m",
        "local_cache": "pythia_70m",
        "reason": "active C50/C51 workstream; full weights not cached (config/tokenizer only)"
        if pythia_tokens.is_dir() else "active C50/C51 workstream",
    })
    eligible_count = len(eligible)
    unseen_pair_available = False
    return {
        "schema": AUDIT_SCHEMA,
        "eligible": eligible,
        "unavailable": unavailable,
        "reserved": reserved,
        "eligible_count": eligible_count,
        "minimum_eligible_for_freeze": MINIMUM_ELIGIBLE_FOR_FREEZE,
        "scope_deviation": SCOPE_DEVIATION if eligible_count == 2 else (
            "insufficient_families" if eligible_count < 2 else None
        ),
        "unseen_pair_available": unseen_pair_available,
        "freeze_ready": False,
        "downloads_attempted": False,
        "tmp_root": base["tmp_root"],
        "resources": base.get("resources", {}),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true", help="write the read-only resource audit")
    parser.add_argument(
        "--tmp-root",
        type=Path,
        default=Path(os.environ.get("TMPDIR", Path.home() / "tmp")),
        help="local cache root to inspect",
    )
    parser.add_argument("--out", type=Path, default=None, help="new output JSON path")
    args = parser.parse_args(argv)
    if not args.audit_only:
        parser.error("only --audit-only is implemented in this task")
    if args.out is None:
        parser.error("--out is required with --audit-only")
    if args.out.exists():
        print(f"error: refusing to overwrite existing report: {args.out}", file=sys.stderr)
        return 2
    report = audit_translator_models(args.tmp_root)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(json.dumps({
        "out": str(args.out),
        "eligible_count": report["eligible_count"],
        "scope_deviation": report["scope_deviation"],
        "unseen_pair_available": report["unseen_pair_available"],
        "freeze_ready": report["freeze_ready"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
