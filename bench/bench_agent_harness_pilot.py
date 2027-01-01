#!/usr/bin/env python3
"""Deterministic calibration-only pilot for DRAFT-BENCH-AGENT harness.

Uses the frozen dev split and a scripted calibration backend (prompt->oracle
answer lookup) to exercise all modes/budgets/envelope paths. NOT a model run,
NOT empirical agent performance, and NOT a latent-bus result.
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
    from .big_bets.validate_result import validate_result
except ImportError:  # script mode
    import agent_harness as ah
    from big_bets.validate_result import validate_result

DEV_SPLIT = BENCH_DIR / "agent_dev_split_v1.json"
DEFAULT_OUT = BENCH_DIR / "results" / "bench_agent_harness_calibration_v1.json"


class CalibrationBackend:
    """Scripted harness-calibration backend keyed on exact prompt text."""

    def __init__(self, split: Dict[str, Any]) -> None:
        self._answers = {t["prompt"]: ah.oracle_answer(t) for t in split["items"]}

    def solve(self, prompt: str, *, mode: str, budget: Dict[str, int], seed: int) -> Dict[str, Any]:
        if prompt not in self._answers:
            raise ValueError("unknown calibration prompt")
        answer = json.dumps(self._answers[prompt], sort_keys=True, separators=(",", ":"))
        return {
            "answer": answer,
            "payload_bytes": min(len(answer.encode("utf-8")), int(budget["payload_bytes"])),
            "receiver_calls": 1 if budget["receiver_calls"] >= 1 else 0,
            "sender_calls": 1 if budget["sender_calls"] >= 1 else 0,
            "slots": 1 if budget["slots"] >= 1 else 0,
        }


def build_report(*, source_commit: str, split_path: Path = DEV_SPLIT) -> Dict[str, Any]:
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    backend = CalibrationBackend(split)
    report = ah.evaluate_split(
        split,
        backend,
        modes=ah.MODES,
        seeds=[0],
        source_commit=source_commit,
        model_manifest=[{"id": "scripted-harness-calibration", "revision": "calibration-only"}],
    )
    report["deviations"] = ["scripted_backend_harness_calibration_only"]
    report["limits"] = (
        "Development-only harness calibration: scripted prompt->oracle backend with fixed answers, "
        "not a model run, not empirical agent performance, not latent-bus/security evidence, and "
        "no confirmatory claim."
    )
    report["artifacts"] = [
        "bench/bench_agent_harness_pilot.py",
        "bench/agent_harness.py",
        "bench/agent_dev_split_v1.json",
    ]
    errors = validate_result(report)
    if errors:
        raise ValueError(f"invalid calibration report: {errors}")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--split", type=Path, default=DEV_SPLIT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    report = build_report(source_commit=args.source_commit, split_path=args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "rows": report["metrics"]["row_count"], "aggregate": report["metrics"]["aggregate"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
