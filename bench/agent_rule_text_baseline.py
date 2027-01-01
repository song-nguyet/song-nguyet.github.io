#!/usr/bin/env python3
"""Deterministic rule-based text parser baseline for DRAFT-BENCH-AGENT.

This is a non-model symbolic baseline that solves the synthetic tasks from the
prompt text alone (never reads task spec/oracle metadata). It is calibration /
upper-bound tooling, NOT a latent-bus or model result.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
DEFAULT_OUT = BENCH_DIR / "results" / "bench_agent_rule_text_baseline_v1.json"


class RuleTextBackend:
    """Solve the four synthetic families by parsing the prompt text."""

    def solve(self, prompt: str, *, mode: str, budget: Dict[str, int], seed: int) -> Dict[str, Any]:
        if mode != "text_relay":
            raise ValueError("rule-text baseline supports only text_relay mode")
        for marker, parser in (
            ("Shared-memory retrieval", self._shared_memory),
            ("Tool/role handoff", self._tool_handoff),
            ("Collaborative plan repair", self._plan_repair),
            ("Conflicting-agent reconciliation", self._reconcile),
        ):
            if prompt.startswith(marker):
                answer = parser(prompt)
                break
        else:
            raise ValueError("unrecognized prompt family")
        payload = json.dumps(answer, sort_keys=True, separators=(",", ":"))
        return {
            "answer": payload,
            "payload_bytes": len(payload.encode("utf-8")),
            "receiver_calls": 1 if budget["receiver_calls"] >= 1 else 0,
            "sender_calls": 1 if budget["sender_calls"] >= 1 else 0,
            "slots": 0,
        }

    @staticmethod
    def _shared_memory(prompt: str) -> Dict[str, Any]:
        target_role, target_slot = re.search(
            r"held by\s+([A-Za-z]+)\s+in slot\s+(\d+)", prompt
        ).groups()
        for line in prompt.splitlines():
            if line.startswith("MEMORY LEDGER"):
                fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
                if (
                    fields.get("role") == target_role
                    and fields.get("slot") == target_slot
                    and fields.get("status") == "current"
                ):
                    return {"role": target_role, "slot": int(target_slot), "item": fields["item"]}
        raise ValueError("no current record found")

    @staticmethod
    def _tool_handoff(prompt: str) -> Dict[str, Any]:
        head = re.search(
            r"sender=(\w+),\s*receiver=(\w+),\s*requested_action=(\w+)", prompt
        )
        receiver, action = head.group(2), head.group(3)
        table = dict(re.findall(r"(\w+)->(\w+)", prompt))
        tool = table[action]
        perm_line = re.search(rf"Permissions:.*?{receiver}:\s*([^|\n]+)", prompt)
        allowed = [t.strip() for t in perm_line.group(1).split(",")] if perm_line else []
        if tool not in allowed:
            raise ValueError("receiver lacks the requested tool")
        return {"tool": tool, "receiver": receiver}

    @staticmethod
    def _plan_repair(prompt: str) -> Dict[str, Any]:
        requires: Dict[str, List[str]] = {}
        for sid, req in re.findall(r"(s\d+): action=\w+, requires=([^\n]+)", prompt):
            requires[sid] = [] if req.strip() == "none" else [x.strip() for x in req.split(",")]
        ordered: List[str] = []
        remaining = dict(requires)
        while remaining:
            ready = sorted(sid for sid, reqs in remaining.items() if all(r in ordered for r in reqs))
            if not ready:
                raise ValueError("cycle or missing requirement")
            ordered.append(ready[0])
            del remaining[ready[0]]
        return {"steps": ordered}

    @staticmethod
    def _reconcile(prompt: str) -> Dict[str, Any]:
        priority = re.search(r"priority=([a-z,]+)", prompt).group(1).split(",")
        best: Dict[str, Tuple[int, int, str]] = {}
        for line in prompt.splitlines():
            if not line.startswith("REPORT"):
                continue
            fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
            key, ts, agent = fields["key"], int(fields["timestamp"]), fields["agent"]
            candidate = (ts, -priority.index(agent), fields["value"])
            if key not in best or candidate[:2] > best[key][:2]:
                best[key] = candidate
        return {k: v[2] for k, v in best.items()}


def build_report(*, source_commit: str, split_path: Path = DEV_SPLIT) -> Dict[str, Any]:
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    backend = RuleTextBackend()
    report = ah.evaluate_split(
        split,
        backend,
        modes=("text_relay",),
        seeds=[0],
        source_commit=source_commit,
        model_manifest=[{"id": "rule-text-parser-calibration", "revision": "calibration-only"}],
    )
    report["deviations"] = ["rule_text_parser_baseline_only"]
    report["limits"] = (
        "Development-only non-model rule-text parser baseline (text_relay mode only): "
        "not a model or latent-bus result, not empirical agent performance, no confirmatory claim."
    )
    report["artifacts"] = [
        "bench/agent_rule_text_baseline.py",
        "bench/agent_harness.py",
        "bench/agent_dev_split_v1.json",
    ]
    errors = validate_result(report)
    if errors:
        raise ValueError(f"invalid rule-text report: {errors}")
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
    print(json.dumps({"out": str(args.out), "aggregate": report["metrics"]["aggregate"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
