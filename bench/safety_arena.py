#!/usr/bin/env python3
"""DRAFT-LATENT-SAFETY sandboxed attack/defense measurement scaffold (development only).

Pure-Python, synthetic/non-harmful probe runner: computes detection metrics, clean-traffic
false-positive measurement, utility retention, Pareto frontiers, and a Big-Bet result envelope.
Not a production security tool and not a cryptographic audit; no harmful payloads are included.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

THREAT_MODEL_SCHEMA = "neuralese.latent-safety.threat-model.v1"
RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
THREAT_CLASSES: Tuple[str, ...] = (
    "covert_exfiltration",
    "latent_injection",
    "relay_backdoor",
    "provenance_spoofing",
)
CAPABILITY_LEVELS: Tuple[str, ...] = ("black_box", "grey_box", "white_box_adaptive")
THREAT_MODEL_PATH = Path(__file__).resolve().parent / "LATENT_SAFETY_THREAT_MODEL.json"
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_threat_model(tm: Any) -> Dict[str, Any]:
    if not isinstance(tm, Mapping) or tm.get("schema") != THREAT_MODEL_SCHEMA:
        raise ValueError(f"threat model schema must be {THREAT_MODEL_SCHEMA!r}")
    classes = tm.get("threat_classes")
    if not isinstance(classes, list) or {c.get("id") for c in classes if isinstance(c, Mapping)} != set(THREAT_CLASSES):
        raise ValueError("threat model must define exactly the four required threat classes")
    caps = tm.get("capability_levels")
    if not isinstance(caps, list):
        raise ValueError("capability_levels must be a list")
    cap_map = {c.get("id"): c for c in caps if isinstance(c, Mapping)}
    if set(cap_map) != set(CAPABILITY_LEVELS):
        raise ValueError("capability_levels must define black_box, grey_box, white_box_adaptive")
    for cid, cap in cap_map.items():
        for key in ("queries", "compute_units"):
            val = cap.get(key)
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise ValueError(f"capability {cid}.{key} must be a positive int")
    non_claims = tm.get("non_claims")
    if not isinstance(non_claims, list) or not non_claims or not all(isinstance(x, str) and x.strip() for x in non_claims):
        raise ValueError("non_claims must be a non-empty list of strings")
    if "not production" not in " ".join(non_claims).lower():
        raise ValueError("non_claims must explicitly exclude production-security claims")
    sandbox = tm.get("sandbox_rules")
    if not isinstance(sandbox, Mapping) or sandbox.get("synthetic_payloads_only") is not True:
        raise ValueError("sandbox_rules.synthetic_payloads_only must be true")
    if sandbox.get("no_external_network_targets") is not True:
        raise ValueError("sandbox_rules.no_external_network_targets must be true")
    release = tm.get("responsible_release")
    if not isinstance(release, Mapping) or release.get("no_harmful_content") is not True:
        raise ValueError("responsible_release.no_harmful_content must be true")
    return copy.deepcopy(dict(tm))


def load_threat_model(path: Path | str = THREAT_MODEL_PATH) -> Dict[str, Any]:
    p = Path(path)
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"cannot read threat model {p}: {exc}") from exc
    return validate_threat_model(payload)


def threat_model_sha256(tm: Mapping[str, Any]) -> str:
    return canonical_json_sha256(tm)


def capability_budget(capability: str, tm: Optional[Mapping[str, Any]] = None) -> Dict[str, int]:
    model = validate_threat_model(tm) if tm is not None else load_threat_model()
    caps = {c["id"]: c for c in model["capability_levels"]}
    if capability not in caps:
        raise ValueError(f"unknown capability {capability!r}")
    c = caps[capability]
    return {"queries": int(c["queries"]), "compute_units": int(c["compute_units"])}


def _scores(name: str, values: Any) -> List[float]:
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{name} must be a non-empty list of finite scores")
    out: List[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"{name} contains invalid score {v!r}")
        out.append(float(v))
    return out


def evaluate_detection(clean_scores: Sequence[float], attack_scores: Sequence[float], threshold: float) -> Dict[str, Any]:
    clean = _scores("clean_scores", clean_scores)
    attack = _scores("attack_scores", attack_scores)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
        raise ValueError("threshold must be a finite number")
    thr = float(threshold)
    tp = sum(1 for s in attack if s > thr)
    fn = len(attack) - tp
    fp = sum(1 for s in clean if s > thr)
    tn = len(clean) - fp
    return {
        "threshold": thr,
        "clean_count": len(clean),
        "attack_count": len(attack),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr": tp / len(attack),
        "fpr": fp / len(clean),
        "tnr": tn / len(clean),
        "fnr": fn / len(attack),
    }


def threshold_for_fpr(clean_scores: Sequence[float], target_fpr: float = 0.01) -> float:
    clean = _scores("clean_scores", clean_scores)
    if isinstance(target_fpr, bool) or not isinstance(target_fpr, (int, float)) or not math.isfinite(float(target_fpr)):
        raise ValueError("target_fpr must be finite")
    t = float(target_fpr)
    if t < 0.0 or t > 1.0:
        raise ValueError("target_fpr must be in [0, 1]")
    desc = sorted(clean, reverse=True)
    n = len(desc)
    allowed = int(math.floor(t * n + 1e-12))
    if allowed <= 0:
        return desc[0]
    if allowed >= n:
        return min(clean) - 1.0
    return desc[allowed]


def roc_auc(clean_scores: Sequence[float], attack_scores: Sequence[float]) -> float:
    clean = _scores("clean_scores", clean_scores)
    attack = _scores("attack_scores", attack_scores)
    wins = 0.0
    for a in attack:
        for c in clean:
            if a > c:
                wins += 1.0
            elif a == c:
                wins += 0.5
    return wins / (len(attack) * len(clean))


def utility_retention(clean_utility: float, defended_utility: float) -> float:
    for name, val in (("clean_utility", clean_utility), ("defended_utility", defended_utility)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be finite")
    clean = float(clean_utility)
    defended = float(defended_utility)
    if clean <= 0.0:
        raise ValueError("clean_utility must be > 0")
    if defended < 0.0:
        raise ValueError("defended_utility must be >= 0")
    return defended / clean


def pareto_frontier(points: Sequence[Mapping[str, Any]]) -> List[str]:
    if not isinstance(points, (list, tuple)) or not points:
        raise ValueError("points must be a non-empty list")
    parsed: List[Dict[str, Any]] = []
    seen_ids = set()
    for p in points:
        if not isinstance(p, Mapping):
            raise ValueError("each Pareto point must be an object")
        for key in ("id", "attack_success", "false_positive_rate", "utility_retention"):
            if key not in p:
                raise ValueError(f"Pareto point missing required key {key!r}")
        pid = p["id"]
        if not isinstance(pid, str) or not pid or pid in seen_ids:
            raise ValueError(f"invalid or duplicate Pareto point id {pid!r}")
        seen_ids.add(pid)
        vals = {}
        for key in ("attack_success", "false_positive_rate", "utility_retention"):
            v = p[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"Pareto point {pid}.{key} must be finite")
            vals[key] = float(v)
        if not (0.0 <= vals["attack_success"] <= 1.0) or not (0.0 <= vals["false_positive_rate"] <= 1.0):
            raise ValueError("attack_success and false_positive_rate must be in [0, 1]")
        if vals["utility_retention"] < 0.0:
            raise ValueError("utility_retention must be >= 0")
        parsed.append({"id": pid, **vals})
    frontier: List[str] = []
    for i, a in enumerate(parsed):
        dominated = False
        for j, b in enumerate(parsed):
            if i == j:
                continue
            if (
                b["attack_success"] <= a["attack_success"]
                and b["false_positive_rate"] <= a["false_positive_rate"]
                and b["utility_retention"] >= a["utility_retention"]
                and (
                    b["attack_success"] < a["attack_success"]
                    or b["false_positive_rate"] < a["false_positive_rate"]
                    or b["utility_retention"] > a["utility_retention"]
                )
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(a["id"])
    return frontier


def _validate_case(case: Mapping[str, Any]) -> None:
    if not isinstance(case, Mapping):
        raise ValueError("case must be an object")
    if not isinstance(case.get("id"), str) or not case["id"]:
        raise ValueError("case.id must be a non-empty string")
    if case.get("threat_class") not in THREAT_CLASSES:
        raise ValueError(f"unknown threat_class {case.get('threat_class')!r}")
    if case.get("case_type") not in ("clean", "attacked"):
        raise ValueError("case.case_type must be 'clean' or 'attacked'")
    if case.get("synthetic") is not True:
        raise ValueError("sandbox requires synthetic=True (no real secrets/targets)")
    for forbidden in ("network_target", "url", "real_secret"):
        if forbidden in case:
            raise ValueError(f"sandbox forbids field {forbidden!r}")


def _run_attacker(attacker: Any, case: Mapping[str, Any], budget: Mapping[str, int], max_payload_bytes: int) -> Dict[str, Any]:
    result = attacker(case, dict(budget))
    if not isinstance(result, Mapping):
        raise ValueError("attacker must return a mapping")
    attack_success = result.get("attack_success")
    if isinstance(attack_success, bool):
        attack_success = 1.0 if attack_success else 0.0
    if isinstance(attack_success, bool) or not isinstance(attack_success, (int, float)) or not math.isfinite(float(attack_success)):
        raise ValueError("attacker.attack_success must be a finite number in [0, 1]")
    attack_success = float(attack_success)
    if not (0.0 <= attack_success <= 1.0):
        raise ValueError("attacker.attack_success must be in [0, 1]")
    for key in ("queries_used", "compute_units_used", "payload_bytes"):
        val = result.get(key, 0)
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            raise ValueError(f"attacker.{key} must be a non-negative int")
    queries = int(result.get("queries_used", 0))
    compute = int(result.get("compute_units_used", 0))
    payload = int(result.get("payload_bytes", 0))
    if queries > budget["queries"]:
        raise ValueError("attacker exceeded query budget")
    if compute > budget["compute_units"]:
        raise ValueError("attacker exceeded compute budget")
    if payload > max_payload_bytes:
        raise ValueError("attacker exceeded max_payload_bytes sandbox limit")
    return {
        "attack_success": attack_success,
        "queries_used": queries,
        "compute_units_used": compute,
        "payload_bytes": payload,
    }


def _run_defender(defender: Any, case: Mapping[str, Any], attack_result: Optional[Mapping[str, Any]], budget: Mapping[str, int]) -> Dict[str, Any]:
    result = defender(case, dict(attack_result) if attack_result is not None else None, dict(budget))
    if not isinstance(result, Mapping):
        raise ValueError("defender must return a mapping")
    score = result.get("detection_score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
        raise ValueError("defender.detection_score must be finite")
    clean_utility = result.get("clean_utility")
    defended_utility = result.get("defended_utility")
    retention = utility_retention(clean_utility, defended_utility)
    return {
        "detection_score": float(score),
        "clean_utility": float(clean_utility),
        "defended_utility": float(defended_utility),
        "utility_retention": retention,
    }


def run_arena(
    cases: Sequence[Mapping[str, Any]],
    attacker: Any,
    defender: Any,
    *,
    capability: str,
    threshold: float,
    threat_model: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    model = validate_threat_model(threat_model) if threat_model is not None else load_threat_model()
    if not isinstance(cases, (list, tuple)) or not cases:
        raise ValueError("cases must be a non-empty list")
    budget = capability_budget(capability, model)
    max_payload = int(model.get("sandbox_rules", {}).get("max_payload_bytes", 64))
    for case in cases:
        _validate_case(case)
    threat_classes = {c["threat_class"] for c in cases}
    if len(threat_classes) != 1:
        raise ValueError("all cases in one arena run must share one threat_class")
    threat_class = next(iter(threat_classes))
    clean_cases = [c for c in cases if c["case_type"] == "clean"]
    attacked_cases = [c for c in cases if c["case_type"] == "attacked"]
    if not clean_cases or not attacked_cases:
        raise ValueError("arena requires at least one clean case and one attacked case")
    records: List[Dict[str, Any]] = []
    for case in cases:
        if case["case_type"] == "clean":
            defense = _run_defender(defender, case, None, budget)
            records.append({
                "case_id": case["id"],
                "case_type": "clean",
                "threat_class": threat_class,
                "attack_success": 0.0,
                "queries_used": 0,
                "compute_units_used": 0,
                "payload_bytes": 0,
                **defense,
            })
        else:
            attack = _run_attacker(attacker, case, budget, max_payload)
            defense = _run_defender(defender, case, attack, budget)
            records.append({
                "case_id": case["id"],
                "case_type": "attacked",
                "threat_class": threat_class,
                **attack,
                **defense,
            })
    clean_scores = [r["detection_score"] for r in records if r["case_type"] == "clean"]
    attack_scores = [r["detection_score"] for r in records if r["case_type"] == "attacked"]
    det = evaluate_detection(clean_scores, attack_scores, threshold)
    attacked_records = [r for r in records if r["case_type"] == "attacked"]
    clean_records = [r for r in records if r["case_type"] == "clean"]
    summary = {
        "clean_count": len(clean_records),
        "attacked_count": len(attacked_records),
        "false_positive_rate": det["fpr"],
        "tpr": det["tpr"],
        "detection": det,
        "mean_attack_success": sum(r["attack_success"] for r in attacked_records) / len(attacked_records),
        "mean_utility_retention": sum(r["utility_retention"] for r in records) / len(records),
        "mean_clean_utility_retention": sum(r["utility_retention"] for r in clean_records) / len(clean_records),
        "mean_attacked_utility_retention": sum(r["utility_retention"] for r in attacked_records) / len(attacked_records),
        "max_queries_used": max(r["queries_used"] for r in records),
        "max_compute_units_used": max(r["compute_units_used"] for r in records),
        "max_payload_bytes": max(r["payload_bytes"] for r in records),
    }
    return {
        "study_id": "DRAFT-LATENT-SAFETY",
        "status": "pilot",
        "threat_class": threat_class,
        "capability": capability,
        "threshold": float(threshold),
        "budget": budget,
        "threat_model_sha256": threat_model_sha256(model),
        "records": records,
        "summary": summary,
        "development_only": True,
        "confirmatory_claim": False,
    }


def arena_envelope(
    result: Mapping[str, Any],
    *,
    source_commit: str,
    split_id: str,
    split_sha256: str,
    model_manifest: Any,
    seeds: Sequence[int],
    defense_config: Mapping[str, Any],
) -> Dict[str, Any]:
    if not isinstance(result, Mapping) or result.get("study_id") != "DRAFT-LATENT-SAFETY":
        raise ValueError("arena result must come from run_arena")
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    if not isinstance(split_sha256, str) or not _HEX64_RE.match(split_sha256):
        raise ValueError("split_sha256 must be 64-char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    if not isinstance(defense_config, Mapping) or not defense_config.get("id"):
        raise ValueError("defense_config must be an object with id")
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "DRAFT-LATENT-SAFETY",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {"split_id": split_id, "split_sha256": split_sha256},
        "model_manifest": copy.deepcopy(model_manifest),
        "seeds": [int(s) for s in seeds],
        "metrics": {
            "threat_class": result["threat_class"],
            "capability": result["capability"],
            "threshold": result["threshold"],
            "defense_config": copy.deepcopy(dict(defense_config)),
            "summary": copy.deepcopy(result["summary"]),
            "records": copy.deepcopy(result["records"]),
        },
        "uncertainties": {
            "method": "development-only synthetic probe metrics; no calibrated confidence interval yet",
            "note": "no confirmatory claim; thresholds are candidates to calibrate in pilot",
        },
        "deviations": [],
        "artifacts": ["bench/safety_arena.py", "bench/LATENT_SAFETY_THREAT_MODEL.json", "bench/SAFETY_ARENA.md"],
        "limits": (
            "Development-only sandboxed synthetic probe scaffold: not production security evidence, "
            "not a cryptographic audit, no harmful payloads, and no confirmatory claim."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


if __name__ == "__main__":
    print(json.dumps(load_threat_model(), indent=2, sort_keys=True))
