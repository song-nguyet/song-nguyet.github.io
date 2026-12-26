#!/usr/bin/env python3
"""DRAFT-RELAY-ATLAS development sweep runner (pure-NumPy; no model inference or claims).

Reads a development-input JSON manifest containing fit/validation activation blocks (inline or
referenced `.npz`), sweeps map classes per pair/direction/layer cell, and writes a Big-Bet
result envelope. See `bench/relay_atlas_core.py` for the input schema and limits.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import relay_atlas_core as core
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script: python3 bench/run_relay_atlas.py
    import relay_atlas_core as core  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

__all__ = ["main", "run_relay_atlas"]


def run_relay_atlas(payload: Mapping[str, Any], base_dir: Optional[Path | str] = None) -> dict:
    return core.run_atlas_sweep(payload, base_dir=base_dir)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="development-input JSON manifest")
    parser.add_argument("--out", type=Path, default=None, help="optional output result JSON path")
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"error: cannot read input JSON {args.input}: {exc}", file=sys.stderr)
        return 2
    try:
        report = run_relay_atlas(payload, base_dir=args.input.parent)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.out is not None:
        digest = write_strict_json(args.out, report)
        print(json.dumps({"out": str(args.out), "sha256": digest, "rows": report["metrics"]["row_count"]}))
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
