#!/usr/bin/env python3
"""Reproduction self-check for the 7 deterministic synthetic Wave-5 pilot envelopes.

Regenerates U1/U4/U5/U6/U7/U8/U9 envelopes in a temporary directory with the committed source
commit + seeds and compares parsed JSON to the committed artifacts. Excludes CPU-timed pilots
(non-deterministic wall-clock) and real-activation pilots (need external cell caches). This is an
internal reproducibility check, not an external independent reproduction.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from .run_wave5_pilots import run_all
except ImportError:  # executed as a script
    from run_wave5_pilots import run_all  # type: ignore

CHECK_SCHEMA = "neuralese.wave5-reproduce-check.v1"
DEFAULT_SOURCE_COMMIT = "f016863"
DEFAULT_SEEDS = (7,)
SCOPE = (
    "7 deterministic synthetic Wave-5 envelopes (U1/U4/U5/U6/U7/U8/U9); excludes CPU-timed and "
    "real-activation pilots; internal check only, not an external reproduction."
)


def check_reproduction(
    results_dir: Path,
    *,
    source_commit: str = DEFAULT_SOURCE_COMMIT,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> Dict[str, Any]:
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        raise ValueError(f"results_dir not found: {results_dir}")
    with tempfile.TemporaryDirectory() as td:
        written = run_all(out_dir=Path(td), source_commit=source_commit, seeds=list(seeds))
        matched: List[str] = []
        mismatched: List[str] = []
        missing: List[str] = []
        for _study_id, regenerated_path_str in sorted(written.items()):
            regenerated_path = Path(regenerated_path_str)
            name = regenerated_path.name
            committed_path = results_dir / name
            if not committed_path.is_file():
                missing.append(name)
                mismatched.append(name)
                continue
            try:
                committed = json.loads(committed_path.read_text(encoding="utf-8"))
                regenerated = json.loads(regenerated_path.read_text(encoding="utf-8"))
            except Exception:
                mismatched.append(name)
                continue
            if committed == regenerated:
                matched.append(name)
            else:
                mismatched.append(name)
    return {
        "schema": CHECK_SCHEMA,
        "source_commit": source_commit,
        "seeds": [int(s) for s in seeds],
        "checked": len(written),
        "matched": sorted(matched),
        "mismatched": sorted(mismatched),
        "missing": sorted(missing),
        "all_matched": not mismatched,
        "scope": SCOPE,
        "limits": (
            "Regenerates deterministic synthetic envelopes with the same source commit/seeds; "
            "does not verify CPU timing pilots, real activation pilots, model outputs, or external "
            "independent reproduction."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=BENCH_DIR / "results")
    parser.add_argument("--source-commit", default=DEFAULT_SOURCE_COMMIT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--out-report", type=Path, default=None)
    args = parser.parse_args(argv)
    report = check_reproduction(
        args.results_dir,
        source_commit=args.source_commit,
        seeds=args.seeds,
    )
    if args.out_report is not None:
        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        args.out_report.write_text(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({
        "checked": report["checked"],
        "matched": len(report["matched"]),
        "mismatched": report["mismatched"],
        "all_matched": report["all_matched"],
    }))
    return 0 if report["all_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
