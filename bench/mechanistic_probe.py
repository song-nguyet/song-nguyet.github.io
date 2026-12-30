#!/usr/bin/env python3
"""U7 Mechanistic activation-patching development scaffold.

Synthetic circuit: hidden state has two causal signal indices and noise indices; clean examples
label 1, corrupt examples flip the signal and label 0. A linear probe fitted on training rows is
used to select patch indices; oracle/probe/random/no-patch modes are compared via exact verifier.
Development-only; no real model mechanistic claim.
"""
from __future__ import annotations

import copy
import hashlib
import math
import random
import re
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
DIM = 4
SIGNAL_INDICES = (0, 1)
MODES = ("oracle_patch", "probe_patch", "random_patch", "no_patch")


def canonical_json_sha256(payload: Any) -> str:
    import json

    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _label(h: Sequence[float]) -> int:
    return 1 if float(h[0]) + float(h[1]) > 0.0 else 0


def generate_mechanistic_split(seed: int = 20261229, n_train: int = 24, n_test: int = 12) -> Dict[str, Any]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    if isinstance(n_train, bool) or not isinstance(n_train, int) or n_train < 4:
        raise ValueError("n_train must be an int >= 4")
    if isinstance(n_test, bool) or not isinstance(n_test, int) or n_test < 2:
        raise ValueError("n_test must be an int >= 2")
    rng = random.Random(seed)
    train = []
    for i in range(n_train):
        label = i % 2
        sign = 1.0 if label == 1 else -1.0
        h = [
            sign * (1.5 + rng.uniform(-0.2, 0.2)),
            sign * (1.5 + rng.uniform(-0.2, 0.2)),
            rng.uniform(-0.15, 0.15),
            rng.uniform(-0.15, 0.15),
        ]
        train.append({"hidden": h, "label": label})
    test = []
    for i in range(n_test):
        base = rng.uniform(1.5, 2.5)
        clean = [
            base + rng.uniform(0.0, 0.2),
            base + rng.uniform(0.0, 0.2),
            rng.uniform(-0.2, 0.2),
            rng.uniform(-0.2, 0.2),
        ]
        corrupt = list(clean)
        corrupt[0] = -clean[0]
        corrupt[1] = -clean[1]
        test.append({
            "id": f"test-{i:04d}",
            "clean_hidden": clean,
            "corrupt_hidden": corrupt,
            "clean_label": _label(clean),
            "corrupt_label": _label(corrupt),
            "signal_indices": list(SIGNAL_INDICES),
            "random_index": 2 + (i % 2),
        })
    return {
        "schema": "neuralese.mechanistic.split.v1",
        "split_id": f"mechanistic-dev-v1-seed{seed}",
        "seed": int(seed),
        "dimension": DIM,
        "signal_indices": list(SIGNAL_INDICES),
        "train": train,
        "test": test,
    }


def fit_linear_probe(train_rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    if not isinstance(train_rows, (list, tuple)) or not train_rows:
        raise ValueError("train_rows must be a non-empty sequence")
    xs = []
    ys = []
    for row in train_rows:
        h = row.get("hidden")
        y = row.get("label")
        if not isinstance(h, (list, tuple)) or len(h) != DIM:
            raise ValueError(f"hidden must have length {DIM}")
        if isinstance(y, bool) or y not in (0, 1):
            raise ValueError("label must be 0 or 1")
        xs.append([1.0] + [float(v) for v in h])
        ys.append(float(y))
    design = np.asarray(xs, dtype=np.float64)
    target = np.asarray(ys, dtype=np.float64)
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    return coef[1:]


def _patch(corrupt: Sequence[float], clean: Sequence[float], indices: Sequence[int]) -> List[float]:
    out = [float(v) for v in corrupt]
    for idx in indices:
        out[int(idx)] = float(clean[int(idx)])
    return out


def _answer(item: Mapping[str, Any], mode: str, probe_weights: np.ndarray) -> Dict[str, Any]:
    clean = item["clean_hidden"]
    corrupt = item["corrupt_hidden"]
    if mode == "oracle_patch":
        patched = _patch(corrupt, clean, item["signal_indices"])
    elif mode == "probe_patch":
        top = sorted(range(len(probe_weights)), key=lambda i: abs(float(probe_weights[i])), reverse=True)[: len(item["signal_indices"])]
        patched = _patch(corrupt, clean, top)
    elif mode == "random_patch":
        patched = _patch(corrupt, clean, [int(item["random_index"])])
    elif mode == "no_patch":
        patched = list(corrupt)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return {"value": _label(patched)}


def verify_answer(item: Mapping[str, Any], answer: Any) -> Dict[str, Any]:
    if not isinstance(answer, Mapping):
        return {"passed": False, "reason": "answer must be object"}
    if answer.get("value") == item["clean_label"]:
        return {"passed": True, "reason": "matches clean label"}
    return {"passed": False, "reason": f"expected {item['clean_label']!r}, got {answer.get('value')!r}"}


def _wilson(successes: int, n: int) -> List[float]:
    p = successes / n
    z = 1.959963984540054
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z2 / (4 * n)) / n) / denom
    lower = max(0.0, center - half)
    upper = min(1.0, center + half)
    if successes == 0:
        lower = 0.0
    if successes == n:
        upper = 1.0
    return [lower, upper]


def evaluate_mechanistic_split(
    split: Mapping[str, Any],
    *,
    split_id: str,
    source_commit: str,
    model_manifest: Any,
    seeds: Sequence[int],
) -> Dict[str, Any]:
    if not isinstance(split, Mapping) or not isinstance(split.get("train"), list) or not isinstance(split.get("test"), list):
        raise ValueError("split must contain train and test lists")
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    weights = fit_linear_probe(split["train"])
    rows = []
    aggregate = {}
    for mode in MODES:
        for seed in seeds:
            passed = sum(1 for item in split["test"] if verify_answer(item, _answer(item, mode, weights))["passed"])
            n = len(split["test"])
            rows.append({
                "mode": mode,
                "seed": int(seed),
                "n_items": n,
                "successes": passed,
                "success_rate": passed / n,
                "ci95": _wilson(passed, n),
            })
            agg = aggregate.setdefault(mode, {"successes": 0, "n": 0})
            agg["successes"] += passed
            agg["n"] += n
    for mode, agg in aggregate.items():
        agg["success_rate"] = agg["successes"] / agg["n"]
        agg["ci95"] = _wilson(agg["successes"], agg["n"])
    probe_top = sorted(range(len(weights)), key=lambda i: abs(float(weights[i])), reverse=True)[: len(SIGNAL_INDICES)]
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "U7-MECHANISTIC-PROBE",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {"split_id": split_id, "split_sha256": canonical_json_sha256({"split_id": split_id, "train": split["train"], "test": split["test"]})},
        "model_manifest": copy.deepcopy(model_manifest),
        "seeds": [int(s) for s in seeds],
        "metrics": {
            "row_count": len(rows),
            "rows": rows,
            "aggregate": aggregate,
            "probe_top_indices": [int(i) for i in probe_top],
            "probe_weights": [round(float(w), 12) for w in weights],
        },
        "uncertainties": {
            "method": "exact synthetic verifier; Wilson 95% CI per mode/seed row and aggregate",
            "note": "development-only synthetic circuit; no real model activation or confirmatory claim",
        },
        "deviations": [],
        "artifacts": ["bench/mechanistic_probe.py", "bench/MECHANISTIC_PROBE.md"],
        "limits": (
            "Development-only synthetic activation-patching scaffold: a toy two-index linear circuit, "
            "not a real mechanistic interpretability claim or hidden split."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }
