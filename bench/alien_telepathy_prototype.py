#!/usr/bin/env python3
"""DRAFT-ALIEN-TELEPATHY — synthetic first-contact latent mapping prototype.

Development-only, synthetic/non-harmful prototype: two simulated species have
no shared tokenizer and no paired samples, only unpaired latent observations.
Tests whether label-free Gaussian optimal-transport mapping can align their
spaces. No real model, no empirical or confirmatory claim, no security claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

try:
    from . import relay_atlas_core as core
    from . import transport_maps as tm
    from .big_bets.validate_result import validate_result
except ImportError:  # script mode
    import relay_atlas_core as core
    import transport_maps as tm
    from big_bets.validate_result import validate_result

STUDY_ID = "DRAFT-ALIEN-TELEPATHY"
SCHEMA = "neuralese-big-bet-result-v1"
PILOT_SEEDS = (20261230, 20261231, 20260101, 20260102, 20260103)
DIM = 6
N_FIT = 128
N_EVAL = 64
BEACON_PAIRS = 16
BEACON_SIZES = (0, 2, 4, 8, 16, 32)
BEACON_NOISE = (0.0, 0.05, 0.2)
SPECTRAL_SIZES = (32, 64, 128, 256)
SPECTRAL_NOISE = (0.0, 0.05, 0.2)
REGIMES = ("anisotropic", "isotropic")


def _orthogonal(rng: np.random.Generator, d: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    q = q * np.sign(np.diag(r))[None, :]
    if np.linalg.det(q) < 0:
        q[:, -1] *= -1.0
    return q


def _species(seed: int, regime: str, n_fit: int = N_FIT, n_eval: int = N_EVAL) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    d = DIM
    scales = np.array([1.0, 1.35, 1.8, 2.4, 3.1, 4.0]) if regime == "anisotropic" else np.ones(d)
    a = np.diag(scales)
    rot = _orthogonal(rng, d)
    b = a @ rot
    # Unpaired observations: each species draws independent latent z.
    z_src = rng.normal(size=(n_fit, d))
    z_tgt = rng.normal(size=(n_fit, d))
    src_fit = z_src @ a
    tgt_fit = z_tgt @ b
    z_eval = rng.normal(size=(n_eval, d))
    src_eval = z_eval @ a
    tgt_eval = z_eval @ b
    # Active first-contact handshake: shared beacon latent patterns observed
    # simultaneously by both species (paired anchors, no shared tokenizer).
    z_beacon = rng.normal(size=(BEACON_PAIRS, d))
    return {
        "source_fit": src_fit,
        "target_fit": tgt_fit,
        "source_eval": src_eval,
        "target_eval": tgt_eval,
        "source_beacon": z_beacon @ a,
        "target_beacon": z_beacon @ b,
    }


def _control_identity(data: Dict[str, np.ndarray]) -> tm.GaussianOTMap:
    d = data["source_fit"].shape[1]
    return tm.GaussianOTMap(
        np.eye(d),
        data["source_fit"].mean(axis=0),
        data["target_fit"].mean(axis=0),
        {"method": "identity_control"},
    )


def _random_orthogonal(seed: int, data: Dict[str, np.ndarray]) -> tm.GaussianOTMap:
    rng = np.random.default_rng(int(seed) ^ 0x5EED)
    d = data["source_fit"].shape[1]
    return tm.GaussianOTMap(
        _orthogonal(rng, d),
        data["source_fit"].mean(axis=0),
        data["target_fit"].mean(axis=0),
        {"method": "random_orthogonal_control"},
    )


def _score(fit: tm.GaussianOTMap, data: Dict[str, np.ndarray]) -> Dict[str, float]:
    m = tm.evaluate_map(data["source_eval"], data["target_eval"], fit)
    return {"cosine_centered": round(m["cosine_centered"], 6), "r2_centered": round(m["r2_centered"], 6)}


def _fit_beacon_with_size(seed: int, regime: str, size: int, noise: float) -> Dict[str, float]:
    data = _species(seed, regime)
    d = DIM
    rng = np.random.default_rng(int(seed) ^ (int(size) << 8) ^ int(round(noise * 1e6)))
    scales = np.array([1.0, 1.35, 1.8, 2.4, 3.1, 4.0]) if regime == "anisotropic" else np.ones(d)
    a = np.diag(scales)
    # Recreate the same hidden rotation used by _species via its eval covariance relation:
    # instead of guessing, fit directly on paired beacons sampled from separate synthetic data.
    # We use the same _species arrays when size == BEACON_PAIRS; for the sweep generate a fresh
    # species seed with a deterministic rotation and expose paired beacon observations.
    rng2 = np.random.default_rng(int(seed))
    rot = _orthogonal(rng2, d)
    b = a @ rot
    if size <= 0:
        return {"cosine_centered": 0.0, "r2_centered": -1.0}
    z = rng2.normal(size=(int(size), d))
    src = z @ a
    tgt = z @ b
    if noise > 0.0:
        tgt = tgt + rng.normal(scale=noise, size=tgt.shape)
    fit = core.fit_atlas_map("orthogonal", src, tgt, seed=int(seed))
    m = tm.evaluate_map(data["source_eval"], data["target_eval"], fit)
    return {"cosine_centered": round(float(m["cosine_centered"]), 6), "r2_centered": round(float(m["r2_centered"]), 6)}


def run_beacon_sweep(*, seeds=PILOT_SEEDS) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for regime in REGIMES:
        for seed in seeds:
            for size in BEACON_SIZES:
                for noise in BEACON_NOISE:
                    score = _fit_beacon_with_size(seed, regime, size, noise)
                    rows.append({
                        "regime": regime, "seed": int(seed), "beacon_size": size,
                        "noise": noise, "label": "development_exploratory", **score,
                    })
    summary: Dict[str, Any] = {}
    for regime in REGIMES:
        for size in BEACON_SIZES:
            for noise in BEACON_NOISE:
                sub = [r for r in rows if r["regime"] == regime and r["beacon_size"] == size and r["noise"] == noise]
                summary[f"{regime}|size={size}|noise={noise}"] = {
                    "mean_cosine": round(float(np.mean([r["cosine_centered"] for r in sub])), 6),
                    "mean_r2": round(float(np.mean([r["r2_centered"] for r in sub])), 6),
                    "n_seeds": len(sub),
                }
    return {"schema": "neuralese.alien-beacon-sweep.v1", "sizes": list(BEACON_SIZES),
            "noise_levels": list(BEACON_NOISE), "rows": rows, "summary": summary}


def _skewed_species(seed: int, n_fit: int = N_FIT, n_eval: int = N_EVAL) -> Dict[str, np.ndarray]:
    """Non-Gaussian (centered exponential) anisotropic species for third-moment sign recovery."""
    rng = np.random.default_rng(int(seed) ^ 0x51A7)
    d = DIM
    scales = np.array([1.0, 1.35, 1.8, 2.4, 3.1, 4.0])
    a = np.diag(scales)
    rot = _orthogonal(rng, d)
    b = a @ rot

    def draw(n: int) -> np.ndarray:
        return rng.exponential(1.0, size=(n, d)) - 1.0

    z_eval = draw(n_eval)
    return {
        "source_fit": draw(n_fit) @ a,
        "target_fit": draw(n_fit) @ b,
        "source_eval": z_eval @ a,
        "target_eval": z_eval @ b,
    }


def fit_spectral_third_moment(source_fit: Any, target_fit: Any) -> core.AtlasMap:
    """Passive spectral covariance alignment with third-moment sign disambiguation."""
    src = np.asarray(source_fit, dtype=np.float64)
    tgt = np.asarray(target_fit, dtype=np.float64)
    if src.ndim != 2 or tgt.ndim != 2 or src.shape[1] != tgt.shape[1] or src.shape[0] < 3 or tgt.shape[0] < 3:
        raise ValueError("spectral alignment needs 2D matching columns and >=3 rows")
    if not (np.isfinite(src).all() and np.isfinite(tgt).all()):
        raise ValueError("spectral alignment inputs must be finite")
    ms, mt = src.mean(0), tgt.mean(0)
    cs, ct = np.cov(src, rowvar=False), np.cov(tgt, rowvar=False)
    _, vs = np.linalg.eigh(cs)
    _, vt = np.linalg.eigh(ct)
    zs = (src - ms) @ vs
    zt = (tgt - mt) @ vt
    m3s = (zs ** 3).mean(0)
    m3t = (zt ** 3).mean(0)
    signs = np.where(m3s * m3t >= 0.0, 1.0, -1.0)
    w = vs @ np.diag(signs) @ vt.T
    return core.AtlasMap(w, ms, mt, {"method": "spectral_third_moment", "n_pairs": int(src.shape[0])})


def run_spectral_sweep(*, seeds=PILOT_SEEDS) -> Dict[str, Any]:
    rows = []
    for seed in seeds:
        for size in SPECTRAL_SIZES:
            for noise in SPECTRAL_NOISE:
                data = _skewed_species(seed, n_fit=int(size))
                if noise > 0.0:
                    rng = np.random.default_rng(int(seed) ^ int(size) ^ int(round(noise * 1e6)))
                    data = dict(data)
                    data["target_fit"] = data["target_fit"] + rng.normal(scale=noise, size=data["target_fit"].shape)
                fit = fit_spectral_third_moment(data["source_fit"], data["target_fit"])
                score = _score(fit, data)
                rows.append({"seed": int(seed), "n_fit": int(size), "noise": float(noise),
                             "label": "development_exploratory", **score})
    summary = {}
    for size in SPECTRAL_SIZES:
        for noise in SPECTRAL_NOISE:
            sub = [r for r in rows if r["n_fit"] == size and r["noise"] == noise]
            summary[f"n={size}|noise={noise}"] = {
                "mean_cosine": round(float(np.mean([r["cosine_centered"] for r in sub])), 6),
                "mean_r2": round(float(np.mean([r["r2_centered"] for r in sub])), 6),
            }
    return {"schema": "neuralese.alien-spectral-sample-sweep.v1", "sizes": list(SPECTRAL_SIZES),
            "noise_levels": list(SPECTRAL_NOISE), "rows": rows, "summary": summary}


def run_spectral_passive(*, seeds=PILOT_SEEDS) -> Dict[str, Any]:
    rows = []
    for seed in seeds:
        data = _skewed_species(seed)
        fit = fit_spectral_third_moment(data["source_fit"], data["target_fit"])
        score = _score(fit, data)
        ident = _score(_control_identity(data), data)
        rows.append({
            "seed": int(seed), "label": "development_exploratory",
            "spectral_third_moment": score, "identity_control": ident,
        })
    return {
        "schema": "neuralese.alien-spectral-passive.v1",
        "rows": rows,
        "summary": {
            "mean_cosine": round(float(np.mean([r["spectral_third_moment"]["cosine_centered"] for r in rows])), 6),
            "mean_r2": round(float(np.mean([r["spectral_third_moment"]["r2_centered"] for r in rows])), 6),
            "mean_identity_cosine": round(float(np.mean([r["identity_control"]["cosine_centered"] for r in rows])), 6),
        },
        "note": "Non-Gaussian skewed synthetic species; passive spectral covariance alignment with third-moment sign disambiguation. Not a real-model or universal claim.",
    }


def run_pilot(*, source_commit: str, seeds=PILOT_SEEDS) -> Dict[str, Any]:
    if not isinstance(source_commit, str) or len(source_commit) < 7:
        raise ValueError("source_commit must be a hex commit string")
    rows: List[Dict[str, Any]] = []
    for regime in REGIMES:
        for seed in seeds:
            data = _species(seed, regime)
            try:
                fit = tm.fit_gaussian_ot_map(data["source_fit"], data["target_fit"])
                score = _score(fit, data)
                error = None
            except ValueError as exc:
                score = {"cosine_centered": float("nan"), "r2_centered": float("nan")}
                error = str(exc)
            if not (math.isfinite(score["cosine_centered"]) and math.isfinite(score["r2_centered"])):
                raise ValueError(f"non-finite fit score ({regime}, seed={seed}): {error}")
            identity = _score(_control_identity(data), data)
            random_orth = _score(_random_orthogonal(seed, data), data)
            beacon_fit = core.fit_atlas_map(
                "orthogonal", data["source_beacon"], data["target_beacon"],
                seed=int(seed),
            )
            beacon = _score(beacon_fit, data)
            rows.append({
                "regime": regime,
                "seed": int(seed),
                "label": "development_exploratory",
                "n_fit_unpaired_per_species": N_FIT,
                "n_eval_paired": N_EVAL,
        "n_beacon_pairs": BEACON_PAIRS,
                "gaussian_ot": score,
                "beacon_handshake": beacon,
                "identity_control": identity,
                "random_orthogonal_control": random_orth,
            })
    summary: Dict[str, Any] = {}
    for regime in REGIMES:
        sub = [r for r in rows if r["regime"] == regime]
        summary[regime] = {
            "mean_cosine": round(float(np.mean([r["gaussian_ot"]["cosine_centered"] for r in sub])), 6),
            "mean_r2": round(float(np.mean([r["gaussian_ot"]["r2_centered"] for r in sub])), 6),
            "mean_identity_cosine": round(float(np.mean([r["identity_control"]["cosine_centered"] for r in sub])), 6),
            "mean_random_cosine": round(float(np.mean([r["random_orthogonal_control"]["cosine_centered"] for r in sub])), 6),
            "mean_beacon_cosine": round(float(np.mean([r["beacon_handshake"]["cosine_centered"] for r in sub])), 6),
            "mean_beacon_r2": round(float(np.mean([r["beacon_handshake"]["r2_centered"] for r in sub])), 6),
        }
    split = {
        "split_id": "alien-telepathy-synthetic-v1",
        "dim": DIM,
        "n_fit_per_species": N_FIT,
        "n_eval_paired": N_EVAL,
        "n_beacon_pairs": BEACON_PAIRS,
        "regimes": list(REGIMES),
        "seeds": [int(s) for s in seeds],
    }
    split_sha = hashlib.sha256(
        json.dumps(split, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    sweep = run_beacon_sweep(seeds=tuple(seeds))
    spectral = run_spectral_passive(seeds=tuple(seeds))
    spectral_sweep = run_spectral_sweep(seeds=tuple(seeds))
    report = {
        "schema_version": SCHEMA,
        "study_id": STUDY_ID,
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {"split_id": split["split_id"], "split_sha256": split_sha},
        "model_manifest": [{"id": "synthetic-species-latents", "revision": "synthetic-only"}],
        "seeds": [int(s) for s in seeds],
        "metrics": {
            "row_count": len(rows),
            "rows": rows,
            "summary": summary,
            "beacon_sweep": {"sizes": sweep["sizes"], "noise_levels": sweep["noise_levels"], "summary": sweep["summary"]},
            "spectral_passive": spectral,
            "spectral_passive_sweep": {"sizes": spectral_sweep["sizes"],
                                       "noise_levels": spectral_sweep["noise_levels"],
                                       "summary": spectral_sweep["summary"]},
            "hypothesis_target": {
                "passive_ot_expected_unidentifiable": (
                    summary["anisotropic"]["mean_cosine"] < 0.5
                    and summary["isotropic"]["mean_cosine"] < 0.5
                ),
                "beacon_handshake_expected_identifiable": (
                    summary["anisotropic"]["mean_beacon_cosine"] > 0.99
                    and summary["isotropic"]["mean_beacon_cosine"] > 0.99
                ),
                "spectral_passive_non_gaussian_expected_improved": spectral["summary"]["mean_cosine"] > 0.5,
            },
        },
        "uncertainties": {
            "note": "synthetic prototype only; descriptive seed spread, no confirmatory inference"
        },
        "deviations": [
            "synthetic_label_free_prototype_only",
            "synthetic_beacon_handshake_added",
            "synthetic_non_gaussian_spectral_protocol",
            "no_real_model_latents",
            "no_shared_tokenizer_assumption_tested",
        ],
        "artifacts": [
            "bench/alien_telepathy_prototype.py",
            "bench/transport_maps.py",
        ],
        "limits": (
            "Synthetic first-contact latent-mapping prototype only: no real models, no real species, "
            "no shared tokenizer, no protocol standard, no security/privacy claim, and no confirmatory claim. "
            "Passive Gaussian OT mapping is unidentifiable under isotropic covariance by design; "
            "the synthetic beacon handshake assumes both species observe 16 paired beacon patterns, "
            "which is an active protocol assumption, not passive zero-shot telepathy. "
            "The spectral third-moment variant assumes skewed non-Gaussian synthetic latents for sign recovery."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }
    errors = validate_result(report)
    if errors:
        raise ValueError(f"invalid pilot report: {errors}")
    return report


def build_gate(*, report: Dict[str, Any]) -> Dict[str, Any]:
    blockers = [
        "synthetic_prototype_only",
        "no_real_model_pair",
        "no_shared_protocol_freeze",
        "owner_approval_missing",
        "prereg_sha256_missing",
        "hidden_split_not_frozen",
        "custodian_missing",
        "reveal_rule_missing",
        "external_reviewer_contact_missing",
    ]
    return {
        "schema": "neuralese.alien-telepathy-freeze-gate.v1",
        "freeze_ready": False,
        "blockers": blockers,
        "metadata_only": True,
        "note": (
            "Prototype gate: synthetic evidence cannot authorize a confirmatory claim. "
            "Needs real model pairs, frozen protocol/split, owner approval, custodian, reveal rule, "
            "and external reviewer before any freeze."
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--out", type=Path, default=BENCH_DIR / "results" / "alien_telepathy_synthetic_pilot_v1.json")
    parser.add_argument("--gate-out", type=Path, default=BENCH_DIR / "alien_telepathy_freeze_gate.json")
    args = parser.parse_args(argv)
    report = run_pilot(source_commit=args.source_commit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    gate = build_gate(report=report)
    args.gate_out.write_text(json.dumps(gate, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "gate": str(args.gate_out), "summary": report["metrics"]["summary"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
