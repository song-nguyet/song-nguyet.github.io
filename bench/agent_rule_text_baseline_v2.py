#!/usr/bin/env python3
"""Run the v1 surface rule-text parser over the harder v2 split as a ceiling probe.

Non-model development evidence only. The parser never reads task spec/oracle metadata.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

try:
    from . import agent_harness as ah
    from . import agent_rule_text_baseline as baseline_v1
    from .big_bets.validate_result import validate_result
except ImportError:  # script mode
    import agent_harness as ah
    import agent_rule_text_baseline as baseline_v1
    from big_bets.validate_result import validate_result

SPLIT = BENCH_DIR / "agent_dev_split_v2.json"
DEFAULT_OUT = BENCH_DIR / "results" / "bench_agent_rule_text_baseline_v2.json"


def build_report(*, source_commit: str, split_path: Path = SPLIT) -> Dict[str, Any]:
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    backend = baseline_v1.RuleTextBackend()
    report = ah.evaluate_split(
        split,
        backend,
        modes=("text_relay",),
        seeds=[0],
        source_commit=source_commit,
        model_manifest=[{"id": "rule-text-parser-v1-on-v2", "revision": "calibration-only"}],
    )
    report["deviations"] = ["rule_text_parser_baseline_v1_on_v2"]
    report["limits"] = (
        "Development-only non-model ceiling probe: the v1 surface rule-text parser run on the "
        "harder v2 split. not a model or latent-bus result, not empirical agent performance, "
        "no confirmatory claim."
    )
    report["artifacts"] = [
        "bench/agent_rule_text_baseline_v2.py",
        "bench/agent_rule_text_baseline.py",
        "bench/agent_harness.py",
        "bench/agent_harness_v2.py",
        "bench/agent_dev_split_v2.json",
    ]
    errors = validate_result(report)
    if errors:
        raise ValueError(f"invalid v2 baseline report: {errors}")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    report = build_report(source_commit=args.source_commit, split_path=args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "aggregate": report["metrics"]["aggregate"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
