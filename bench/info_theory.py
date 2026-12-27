#!/usr/bin/env python3
"""DRAFT-INFO-THEORY formal definitions + one-scalar pilot-fitted prediction envelope.

Formal objects (Gaussian latent-channel proxies):
- Gaussian mutual information: I(rho) = -0.5 * log2(1 - rho^2) bits for |rho| < 1.
- Gaussian channel capacity: C(SNR) = 0.5 * log2(1 + SNR) bits/channel-use.
- Gaussian rate-distortion bound: D(R, var) = var * 2^(-2R).

Empirical prediction (development scaffold): task utility follows
`delta_sym_pred = a * I(rho)` with exactly one scalar `a` fitted on disjoint pilot pairs;
baselines are linear-in-rho (one scalar) and raw cosine identity. No physics/security claim.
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


def gaussian_mutual_information(rho: float) -> float:
    if isinstance(rho, bool) or not isinstance(rho, (int, float)) or not math.isfinite(float(rho)):
        raise ValueError("rho must be finite")
    r = float(rho)
    if abs(r) >= 1.0:
        raise ValueError("rho must satisfy |rho| < 1")
    return -0.5 * math.log2(1.0 - r * r)


def gaussian_channel_capacity(snr: float) -> float:
    if isinstance(snr, bool) or not isinstance(snr, (int, float)) or not math.isfinite(float(snr)):
        raise ValueError("snr must be finite")
    s = float(snr)
    if s < 0.0:
        raise ValueError("snr must be >= 0")
    return 0.5 * math.log2(1.0 + s)


def rate_distortion_bound(rate_bits: float, variance: float) -> float:
    for name, val in (("rate_bits", rate_bits), ("variance", variance)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be finite")
    r = float(rate_bits)
    v = float(variance)
    if r < 0.0:
        raise ValueError("rate_bits must be >= 0")
    if v <= 0.0:
        raise ValueError("variance must be > 0")
    return v * (2.0 ** (-2.0 * r))


def _validate_pairs(name: str, records: Any, min_len: int = 2) -> List[Dict[str, Any]]:
    if not isinstance(records, (list, tuple)) or len(records) < min_len:
        raise ValueError(f"{name} must contain at least {min_len} records")
    out: List[Dict[str, Any]] = []
    for i, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"{name}[{i}] must be an object")
        for key in ("rho", "observed_delta_sym"):
            if key not in rec:
                raise ValueError(f"{name}[{i}] missing {key!r}")
        rho = rec["rho"]
        y = rec["observed_delta_sym"]
        if isinstance(rho, bool) or not isinstance(rho, (int, float)) or not math.isfinite(float(rho)):
            raise ValueError(f"{name}[{i}].rho must be finite")
        if abs(float(rho)) >= 1.0:
            raise ValueError(f"{name}[{i}].rho must satisfy |rho| < 1")
        if isinstance(y, bool) or not isinstance(y, (int, float)) or not math.isfinite(float(y)):
            raise ValueError(f"{name}[{i}].observed_delta_sym must be finite")
        out.append({
            "pair_id": str(rec.get("pair_id", f"{name}-{i}")),
            "rho": float(rho),
            "observed_delta_sym": float(y),
        })
    return out


def _basis(record: Mapping[str, Any], predictor: str) -> float:
    if predictor == "mi":
        return gaussian_mutual_information(record["rho"])
    if predictor == "rho":
        return float(record["rho"])
    raise ValueError(f"unknown predictor {predictor!r}")


def fit_pilot_scalar(pilot_records: Sequence[Mapping[str, Any]], *, predictor: str = "mi") -> float:
    pilot = _validate_pairs("pilot", pilot_records, min_len=2)
    if predictor not in ("mi", "rho"):
        raise ValueError(f"unknown predictor {predictor!r}")
    basis = [_basis(r, predictor) for r in pilot]
    y = [r["observed_delta_sym"] for r in pilot]
    denom = sum(b * b for b in basis)
    if denom <= 1e-15:
        raise ValueError("pilot basis is degenerate; cannot fit scalar")
    scalar = sum(b * v for b, v in zip(basis, y)) / denom
    if not math.isfinite(scalar):
        raise ValueError("fitted scalar is non-finite")
    return scalar


def predict_records(records: Sequence[Mapping[str, Any]], scalar: float, *, predictor: str = "mi") -> List[float]:
    parsed = _validate_pairs("records", records, min_len=1)
    if isinstance(scalar, bool) or not isinstance(scalar, (int, float)) or not math.isfinite(float(scalar)):
        raise ValueError("scalar must be finite")
    return [float(scalar) * _basis(r, predictor) for r in parsed]


def evaluate_info_theory(
    pilot_pairs: Sequence[Mapping[str, Any]],
    heldout_pairs: Sequence[Mapping[str, Any]],
    *,
    source_commit: str,
    model_manifest: Any,
    seeds: Sequence[int] = (0,),
    predictor: str = "mi",
    split_id: str = "info-theory-synthetic-heldout-dev-v1",
) -> Dict[str, Any]:
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not model_manifest or not isinstance(model_manifest, (dict, list)):
        raise ValueError("model_manifest must be a non-empty object or list")
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError("seeds must be a non-empty list of ints")
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id must be a non-empty string")
    pilot = _validate_pairs("pilot", pilot_pairs, min_len=2)
    heldout = _validate_pairs("heldout", heldout_pairs, min_len=2)
    scalar = fit_pilot_scalar(pilot, predictor=predictor)
    info_pred = predict_records(heldout, scalar, predictor=predictor)
    # Linear-in-rho baseline: one scalar slope fitted only on pilot.
    rho_basis = [_basis(r, "rho") for r in pilot]
    y_pilot = [r["observed_delta_sym"] for r in pilot]
    rho_denom = sum(b * b for b in rho_basis)
    linear_slope = sum(b * v for b, v in zip(rho_basis, y_pilot)) / rho_denom if rho_denom > 1e-15 else 0.0
    linear_pred = [linear_slope * r["rho"] for r in heldout]
    cosine_pred = [r["rho"] for r in heldout]
    observed = [r["observed_delta_sym"] for r in heldout]
    pilot_mean = sum(y_pilot) / len(y_pilot)

    heldout_metrics = {
        "info_prediction": evaluate_prediction(info_pred, observed),
        "linear_interpolation": evaluate_prediction(linear_pred, observed),
        "cosine_identity": evaluate_prediction(cosine_pred, observed),
        "constant_pilot_mean": {
            "n": len(observed),
            "mae": sum(abs(o - pilot_mean) for o in observed) / len(observed),
            "spearman_rho": 0.0,
        },
    }
    rows = []
    for rec, ip, lp, cp in zip(heldout, info_pred, linear_pred, cosine_pred):
        rows.append({
            "pair_id": rec["pair_id"],
            "rho": rec["rho"],
            "observed_delta_sym": rec["observed_delta_sym"],
            "info_prediction": ip,
            "linear_interpolation": lp,
            "cosine_identity": cp,
        })
    split = {"split_id": split_id, "split_sha256": canonical_json_sha256({"pilot": pilot, "heldout": heldout})}
    return {
        "schema_version": RESULT_ENVELOPE_SCHEMA,
        "study_id": "DRAFT-INFO-THEORY",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": split,
        "model_manifest": copy.deepcopy(model_manifest),
        "seeds": [int(s) for s in seeds],
        "metrics": {
            "predictor": predictor,
            "fitted_scalar": scalar,
            "pilot_n": len(pilot),
            "heldout_n": len(heldout),
            "heldout": heldout_metrics,
            "rows": rows,
        },
        "uncertainties": {
            "method": "development-only point/rank metrics on synthetic held-out records",
            "note": "one scalar fitted on pilot only; no confidence interval or confirmatory claim",
        },
        "deviations": [],
        "artifacts": ["bench/info_theory.py", "bench/INFO_THEORY.md"],
        "limits": (
            "Development-only formal-definition + pilot-scalar prediction scaffold: synthetic inputs only, "
            "not empirical neuralese or physical/entanglement/security evidence, no confirmatory claim."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }
