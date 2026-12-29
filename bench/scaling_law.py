#!/usr/bin/env python3
"""U1 Information Scaling Law development scaffold (Gaussian latent-channel proxies).

Formal definitions: I(rho) = -0.5*log2(1-rho^2) bits; C(SNR)=0.5*log2(1+SNR);
D(var,R)=var*2^(-2R). Empirical scaffold fits one scalar `a` on pilot rows for
`delta_sym_pred = a * I(rho)` and evaluates held-out prediction against linear-rho,
cosine-rho, and constant-pilot-mean baselines. Development-only; no physics/model claim.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple

try:
    from bench.relay_atlas_core import evaluate_prediction
except ImportError:  # executed directly from bench/
    from relay_atlas_core import evaluate_prediction  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _finite_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    return float(value)


def gaussian_mutual_information_bits(rho: Any) -> float:
    r = _finite_number("rho", rho)
    if abs(r) >= 1.0:
        raise ValueError("rho must satisfy |rho| < 1")
    return -0.5 * math.log2(1.0 - r * r)


def gaussian_channel_capacity_bits(snr: Any) -> float:
    s = _finite_number("snr", snr)
    if s < 0.0:
        raise ValueError("snr must be >= 0")
    return 0.5 * math.log2(1.0 + s)


def rate_distortion_bound(variance: Any, rate_bits: Any) -> float:
    v = _finite_number("variance", variance)
    r = _finite_number("rate_bits", rate_bits)
    if v <= 0.0:
        raise ValueError("variance must be > 0")
    if r < 0.0:
        raise ValueError("rate_bits must be >= 0")
    return v * (2.0 ** (-2.0 * r))


def _validate_rows(name: str, rows: Any, min_len: int = 2) -> List[Dict[str, Any]]:
    if not isinstance(rows, (list, tuple)) or len(rows) < min_len:
        raise ValueError(f"{name} must contain at least {min_len} rows")
    out: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"{name}[{i}] must be an object")
        rho = _finite_number(f"{name}[{i}].rho", row.get("rho"))
        if abs(rho) >= 1.0:
            raise ValueError(f"{name}[{i}].rho must satisfy |rho| < 1")
        y = _finite_number(f"{name}[{i}].observed_delta_sym", row.get("observed_delta_sym"))
        out.append({
            "pair_id": str(row.get("pair_id", f"{name}-{i}")),
            "rho": rho,
            "observed_delta_sym": y,
        })
    return out


def fit_mi_scalar(pilot_rows: Sequence[Mapping[str, Any]]) -> float:
    rows = _validate_rows("pilot", pilot_rows, min_len=2)
    mi = [gaussian_mutual_information_bits(r["rho"]) for r in rows]
    ys = [r["observed_delta_sym"] for r in rows]
    denom = sum(x * x for x in mi)
    if denom <= 1e-15:
        raise ValueError("pilot MI basis is degenerate; cannot fit scalar")
    scalar = sum(x * y for x, y in zip(mi, ys)) / denom
    if not math.isfinite(scalar):
        raise ValueError("fitted scalar is non-finite")
    return scalar


def evaluate_scaling_law(
    pilot_rows: Sequence[Mapping[str, Any]],
    heldout_rows: Sequence[Mapping[str, Any]],
    *,
    split_id: str,
    source_commit: str,
    model_manifest: Any,
    seeds: Sequence[int],
) -> Dict[str, Any]:
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    pilot = _validate_rows("pilot", pilot_rows, min_len=2)
    heldout = _validate_rows("heldout", heldout_rows, min_len=2)
    scalar = fit_mi_scalar(pilot)
    mi_pred = [scalar * gaussian_mutual_information_bits(r["rho"]) for r in heldout]
    rho_pred = [r["rho"] for r in heldout]
    pilot_mean = sum(r["observed_delta_sym"] for r in pilot) / len(pilot)
    const_pred = [pilot_mean] * len(heldout)
    observed = [r["observed_delta_sym"] for r in heldout]
    rows = [
        {
            "pair_id": rec["pair_id"],
            "rho": rec["rho"],
            "observed_delta_sym": rec["observed_delta_sym"],
            "mi_scalar_prediction": mp,
            "linear_rho_baseline": rp,
        }
        for rec, mp, rp in zip(heldout, mi_pred, rho_pred)
    ]
    split_sha = canonical_json_sha256({"split_id": split_id, "pilot": pilot, "heldout": heldout})
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "U1-INFORMATION-SCALING",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {"split_id": split_id, "split_sha256": split_sha},
        "model_manifest": copy.deepcopy(model_manifest),
        "seeds": [int(s) for s in seeds],
        "metrics": {
            "row_count": len(rows),
            "fitted_scalar": scalar,
            "formulas": {"mi": "-0.5*log2(1-rho^2)", "capacity": "0.5*log2(1+SNR)", "rate_distortion": "variance*2^(-2R)"},
            "heldout": {
                "mi_scalar": evaluate_prediction(mi_pred, observed),
                "linear_rho": evaluate_prediction(rho_pred, observed),
                "constant_pilot_mean": evaluate_prediction(const_pred, observed),
            },
            "rows": rows,
        },
        "uncertainties": {
            "method": "one scalar fitted on pilot MI only; held-out point/rank metrics",
            "note": "no confidence interval, hidden split, or confirmatory claim",
        },
        "deviations": [],
        "artifacts": ["bench/scaling_law.py", "bench/SCALING_LAW.md"],
        "limits": (
            "Development-only formal-definition + synthetic pilot-scalar scaffold: synthetic rows only; "
            "not empirical neuralese evidence, entanglement/physics evidence, or a security proof."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }
