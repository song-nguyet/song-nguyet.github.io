#!/usr/bin/env python3
"""U8 v8 channel-specific interval calibration pilot on real embeddings (development-only).

Compares percentile, BCa, sigma=0.25 smoothed bootstrap, and a channel-calibrated
minimum-halfwidth percentile interval on a real pretrained embedding channel (SmolLM2-135M
mean token embeddings, 576-D). Calibration replicates (seed 20270101) choose the smallest
half-width floor reaching target minus tolerance; validation uses an independent seed set
(20270102) against an independent 2,000-row reference NB AUC.

Development-only; frozen threat model in
`bench/splits/u8_privacy_embedding_interval_calibration_threat_model_v8.json`; heuristic
correction, not a formal coverage guarantee; no privacy/security proof or confirmatory claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import privacy_adaptive_pilot as pap
    from . import privacy_calibration_pilot as pcal
    from . import privacy_contextual_pilot as pcp
    from . import privacy_embedding_calibration_pilot as pecp
    from . import privacy_frontier as pf
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import privacy_adaptive_pilot as pap  # type: ignore
    import privacy_calibration_pilot as pcal  # type: ignore
    import privacy_contextual_pilot as pcp  # type: ignore
    import privacy_embedding_calibration_pilot as pecp  # type: ignore
    import privacy_frontier as pf  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u8-privacy-embedding-interval-calibration-v8"
THREAT_MODEL_PATH = (
    BENCH_DIR
    / "splits"
    / "u8_privacy_embedding_interval_calibration_threat_model_v8.json"
)
THREAT_MODEL_V11_PATH = (
    BENCH_DIR
    / "splits"
    / "u8_privacy_contextual_interval_calibration_threat_model_v11.json"
)
METHODS: Tuple[str, ...] = (
    "percentile",
    "bca",
    "smoothed_percentile",
    "min_halfwidth_percentile",
)
DEFAULT_REFERENCE_ROWS = 2000
DEFAULT_REFERENCE_SEED = 20261231
DEFAULT_CALIBRATION_SEED = 20270101
DEFAULT_VALIDATION_SEED = 20270102
DEFAULT_REPLICATES = 100
DEFAULT_N_TRAIN = 120
DEFAULT_N_TEST = 60
DEFAULT_BOOTSTRAP_RESAMPLES = 100
CONFIDENCE = 0.95
DEFAULT_SIGMA = 0.25
DEFAULT_FLOOR_GRID: Tuple[float, ...] = (
    0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15,
)
DEFAULT_TARGET_COVERAGE = 0.95
DEFAULT_TOLERANCE = 0.01


def load_threat_model(path: Path | str | None = None) -> Dict[str, Any]:
    tm_path = Path(path) if path is not None else THREAT_MODEL_PATH
    if not tm_path.is_file():
        raise FileNotFoundError(f"Missing frozen threat model: {tm_path}")
    model = json.loads(tm_path.read_text(encoding="utf-8"))
    if not isinstance(model, dict) or not isinstance(model.get("split_id"), str) or not re.fullmatch(
        r"u8-privacy-(?:embedding|contextual)-interval-calibration-v\d+",
        model["split_id"],
    ):
        raise ValueError("frozen interval calibration threat model wrong split_id")
    return model


def threat_model_sha256(path: Path | str | None = None) -> str:
    return pf.canonical_json_sha256(load_threat_model(path))


class SmolBoundaryHiddenEmbedder:
    """Early-stop SmolLM2 contextual hidden states at a chosen boundary, mean-pooled."""

    def __init__(
        self,
        model_dir: Path | str | None = None,
        *,
        boundary: int = 6,
    ) -> None:
        try:
            from .mechanistic_patching_pilot_v2 import (
                SmolPatchingBackend,
                _smol_layer_forward_batch,
            )
        except ImportError:  # executed as a script
            from mechanistic_patching_pilot_v2 import (  # type: ignore
                SmolPatchingBackend,
                _smol_layer_forward_batch,
            )
        self.backend = SmolPatchingBackend(model_dir=model_dir)
        self.hidden_size = int(self.backend.hidden_size)
        self.boundary = int(boundary)
        if self.boundary < 1 or self.boundary > int(self.backend.num_layers):
            raise ValueError("boundary must be in [1, num_layers]")
        self._forward = _smol_layer_forward_batch

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.hidden_size), dtype=np.float32)
        if any(not isinstance(t, str) or not t for t in text_list):
            raise ValueError("texts must be non-empty strings")
        sequences = [list(self.backend.encode(t)) for t in text_list]
        if any(not seq for seq in sequences):
            raise ValueError("text tokenized to zero tokens")
        groups: Dict[int, List[int]] = {}
        for i, seq in enumerate(sequences):
            groups.setdefault(len(seq), []).append(i)
        out = np.zeros((len(text_list), self.hidden_size), dtype=np.float32)
        for _, indices in groups.items():
            group_seqs = [sequences[i] for i in indices]
            h = self.backend._embed_sequences(group_seqs)
            for layer_idx in range(self.boundary):
                h = self._forward(
                    h,
                    self.backend._layers[layer_idx],
                    self.backend._cos,
                    self.backend._sin,
                    self.backend.num_heads,
                    self.backend.num_kv_heads,
                    self.backend.head_dim,
                    self.backend.eps,
                )
            mean = h.mean(axis=1).astype(np.float64)
            norms = np.linalg.norm(mean, axis=1, keepdims=True)
            if np.any(norms <= 1e-12) or not np.all(np.isfinite(norms)):
                raise ValueError("zero/non-finite contextual embedding")
            normalized = (mean / norms).astype(np.float32)
            for pos, original_idx in enumerate(indices):
                out[original_idx] = normalized[pos]
        return out


def expand_interval(
    point: float, lo: float, hi: float, floor: float
) -> Tuple[float, float]:
    pt = float(point)
    radius = max(pt - float(lo), float(hi) - pt, float(floor))
    if radius < 0.0 or not math.isfinite(radius):
        raise ValueError("invalid interval radius")
    return max(0.0, pt - radius), min(1.0, pt + radius)


def _precompute_replicates(
    embedder: Any,
    *,
    base_seed: int,
    replicates: int,
    n_train: int,
    n_test: int,
    bootstrap_resamples: int,
) -> Dict[str, Any]:
    labels_list: List[np.ndarray] = []
    scores_list: List[np.ndarray] = []
    points: List[float] = []
    boots: List[np.ndarray] = []
    for rep in range(replicates):
        split = pecp._make_split(
            embedder, n_train, n_test, base_seed * 10000 + rep * 2 + 1
        )
        scores = pap.gaussian_nb_scores(
            split["x_tr"], split["s_tr"], split["x_te"]
        )
        labels_list.append(split["s_te"])
        scores_list.append(scores)
        points.append(float(pap._auc_from_scores(split["s_te"], scores)))
        boots.append(
            pap._bootstrap_auc_samples(
                split["s_te"],
                scores,
                np.random.default_rng(rep + 12345),
                bootstrap_resamples,
            )
        )
    return {
        "labels": labels_list,
        "scores": scores_list,
        "points": np.asarray(points, dtype=np.float64),
        "boots": boots,
    }


def _intervals_for_method(
    data: Mapping[str, Any],
    method: str,
    *,
    confidence: float,
    sigma: Optional[float] = None,
    floor: Optional[float] = None,
) -> List[Tuple[float, float]]:
    alpha = (1.0 - confidence) / 2.0
    intervals: List[Tuple[float, float]] = []
    for rep, (labels, scores, point, boot) in enumerate(
        zip(data["labels"], data["scores"], data["points"], data["boots"])
    ):
        if method == "percentile":
            lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
        elif method == "bca":
            lo, hi = pcp.bca_auc_interval(
                labels, scores, boot, confidence
            )
        elif method == "smoothed_percentile":
            if sigma is None:
                raise ValueError("smoothed_percentile requires sigma")
            s_boot = pcal.smoothed_bootstrap_auc_samples(
                labels,
                scores,
                float(sigma),
                np.random.default_rng(rep + 12345 + 1),
                int(len(boot)),
            )
            lo, hi = np.quantile(s_boot, [alpha, 1.0 - alpha])
        elif method == "min_halfwidth_percentile":
            if floor is None:
                raise ValueError("min_halfwidth_percentile requires floor")
            lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
            lo, hi = expand_interval(float(point), float(lo), float(hi), float(floor))
        else:  # pragma: no cover
            raise ValueError(f"unknown interval method {method!r}")
        intervals.append((float(lo), float(hi)))
    return intervals


def _coverage_of(
    intervals: Sequence[Tuple[float, float]], reference_auc: float
) -> Dict[str, Any]:
    covered = 0
    widths: List[float] = []
    for lo, hi in intervals:
        widths.append(float(hi - lo))
        if lo <= reference_auc <= hi:
            covered += 1
    return {
        "coverage": covered / len(intervals) if intervals else 0.0,
        "mean_width": float(np.mean(widths)) if widths else None,
    }


def _validate_inputs(
    *,
    source_commit: Any,
    model_manifest: Any,
    embedder: Any,
    reference_rows: Any,
    replicates: Any,
    n_train: Any,
    n_test: Any,
    bootstrap_resamples: Any,
    floor_grid: Any,
    target_coverage: Any,
    tolerance: Any,
    sigma: Any,
) -> Tuple[List[float], float, float, float]:
    if not isinstance(source_commit, str) or not HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if model_manifest is not None and (
        not model_manifest or not isinstance(model_manifest, (dict, list))
    ):
        raise ValueError("model_manifest must be a non-empty object or list")
    if embedder is not None and not callable(getattr(embedder, "encode_texts", None)):
        raise ValueError("embedder must provide encode_texts")
    if (
        isinstance(reference_rows, bool)
        or not isinstance(reference_rows, int)
        or reference_rows < 8
        or reference_rows % 2 != 0
    ):
        raise ValueError("reference_rows must be an even int >= 8")
    for name, value in (("n_train", n_train), ("n_test", n_test)):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 8
            or value % 2 != 0
        ):
            raise ValueError(f"{name} must be an even int >= 8")
    for name, value in (
        ("replicates", replicates),
        ("bootstrap_resamples", bootstrap_resamples),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive int")
    if not isinstance(floor_grid, (list, tuple)) or not floor_grid:
        raise ValueError("floor_grid must be non-empty")
    floors: List[float] = []
    for value in floor_grid:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("floor_grid values must be finite numbers")
        v = float(value)
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError("floor_grid values must be in [0, 1]")
        floors.append(v)
    floors = sorted(set(floors))
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise ValueError("sigma must be a finite number")
    sig = float(sigma)
    if not math.isfinite(sig) or sig < 0.0:
        raise ValueError("sigma must be non-negative finite")
    if (
        isinstance(target_coverage, bool)
        or not isinstance(target_coverage, (int, float))
        or not math.isfinite(float(target_coverage))
        or not (0.0 < float(target_coverage) < 1.0)
    ):
        raise ValueError("target_coverage must be in (0, 1)")
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(float(tolerance))
        or float(tolerance) < 0.0
        or float(tolerance) >= 1.0
    ):
        raise ValueError("tolerance must be in [0, 1)")
    return floors, sig, float(target_coverage), float(tolerance)


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    embedder: Any = None,
    threat_model_path: Path | str | None = None,
    artifacts: Optional[Sequence[str]] = None,
    reference_rows: Optional[int] = None,
    replicates: Optional[int] = None,
    n_train: Optional[int] = None,
    n_test: Optional[int] = None,
    bootstrap_resamples: Optional[int] = None,
    floor_grid: Optional[Sequence[float]] = None,
    target_coverage: Optional[float] = None,
    tolerance: Optional[float] = None,
    sigma: Optional[float] = None,
) -> Dict[str, Any]:
    tm_path = (
        Path(threat_model_path)
        if threat_model_path is not None
        else THREAT_MODEL_PATH
    )
    frozen = load_threat_model(tm_path)
    ref_cfg = frozen["reference"]
    rep_cfg = frozen["replicates"]
    floor_cfg = frozen["min_halfwidth_percentile"]
    r_rows = int(ref_cfg["rows"]) if reference_rows is None else reference_rows
    r_reps = (
        int(rep_cfg["replicates"]) if replicates is None else replicates
    )
    r_train = int(rep_cfg["n_train"]) if n_train is None else n_train
    r_test = int(rep_cfg["n_test"]) if n_test is None else n_test
    r_boot = (
        int(rep_cfg["bootstrap_resamples"])
        if bootstrap_resamples is None
        else bootstrap_resamples
    )
    r_floors_in = (
        tuple(float(x) for x in floor_cfg["floor_grid"])
        if floor_grid is None
        else floor_grid
    )
    r_target = (
        float(floor_cfg["target_coverage"])
        if target_coverage is None
        else target_coverage
    )
    r_tol = (
        float(floor_cfg["tolerance"]) if tolerance is None else tolerance
    )
    r_sigma = (
        float(frozen["smoothed_bootstrap"]["sigma"]) if sigma is None else sigma
    )
    floors, sig, target, tol = _validate_inputs(
        source_commit=source_commit,
        model_manifest=model_manifest,
        embedder=embedder,
        reference_rows=r_rows,
        replicates=r_reps,
        n_train=r_train,
        n_test=r_test,
        bootstrap_resamples=r_boot,
        floor_grid=r_floors_in,
        target_coverage=r_target,
        tolerance=r_tol,
        sigma=r_sigma,
    )
    if model_manifest is None:
        manifest: Any = [
            {
                "id": frozen["embedding_channel"]["model_id"],
                "revision": frozen["embedding_channel"]["revision"],
                "runtime": "pure-numpy-fp32-batched",
                "note": frozen["embedding_channel"]["method"],
            }
        ]
    else:
        manifest = copy.deepcopy(model_manifest)
    if embedder is None:
        embedder = pecp.CachedTokenEmbedder()

    cal_seed = int(rep_cfg["calibration_seed"])
    val_seed = int(rep_cfg["validation_seed"])
    ref_seed = int(ref_cfg["seed"])
    deviations: List[str] = []
    if r_rows != int(ref_cfg["rows"]):
        deviations.append("reference_rows differs from frozen threat model")
    if r_reps != int(rep_cfg["replicates"]):
        deviations.append("replicates differs from frozen threat model")
    if r_train != int(rep_cfg["n_train"]):
        deviations.append("n_train differs from frozen threat model")
    if r_test != int(rep_cfg["n_test"]):
        deviations.append("n_test differs from frozen threat model")
    if r_boot != int(rep_cfg["bootstrap_resamples"]):
        deviations.append("bootstrap_resamples differs from frozen threat model")
    if floors != sorted(float(x) for x in floor_cfg["floor_grid"]):
        deviations.append("floor_grid differs from frozen threat model")
    if abs(target - float(floor_cfg["target_coverage"])) > 1e-12:
        deviations.append("target_coverage differs from frozen threat model")
    if abs(tol - float(floor_cfg["tolerance"])) > 1e-12:
        deviations.append("tolerance differs from frozen threat model")
    if abs(sig - float(frozen["smoothed_bootstrap"]["sigma"])) > 1e-12:
        deviations.append("sigma differs from frozen threat model")

    ref_split = pecp._make_split(embedder, r_rows, r_rows, ref_seed)
    ref_scores = pap.gaussian_nb_scores(
        ref_split["x_tr"], ref_split["s_tr"], ref_split["x_te"]
    )
    reference_auc = float(pap._auc_from_scores(ref_split["s_te"], ref_scores))
    cal = _precompute_replicates(
        embedder,
        base_seed=cal_seed,
        replicates=r_reps,
        n_train=r_train,
        n_test=r_test,
        bootstrap_resamples=r_boot,
    )
    val = _precompute_replicates(
        embedder,
        base_seed=val_seed,
        replicates=r_reps,
        n_train=r_train,
        n_test=r_test,
        bootstrap_resamples=r_boot,
    )

    cal_pct = _intervals_for_method(cal, "percentile", confidence=CONFIDENCE)
    val_pct = _intervals_for_method(val, "percentile", confidence=CONFIDENCE)
    cal_bca = _intervals_for_method(cal, "bca", confidence=CONFIDENCE)
    val_bca = _intervals_for_method(val, "bca", confidence=CONFIDENCE)
    cal_sm = _intervals_for_method(
        cal, "smoothed_percentile", confidence=CONFIDENCE, sigma=sig
    )
    val_sm = _intervals_for_method(
        val, "smoothed_percentile", confidence=CONFIDENCE, sigma=sig
    )
    floor_search: List[Dict[str, Any]] = []
    selected_floor: Optional[float] = None
    selected_met = False
    for floor in floors:
        cal_intervals = [
            expand_interval(float(point), float(lo), float(hi), floor)
            for point, (lo, hi) in zip(cal["points"], cal_pct)
        ]
        stats_cal = _coverage_of(cal_intervals, reference_auc)
        floor_search.append({
            "floor": float(floor),
            "calibration_coverage": stats_cal["coverage"],
            "calibration_mean_width": stats_cal["mean_width"],
        })
    target_eff = max(0.0, target - tol)
    candidates = [
        rec for rec in floor_search if rec["calibration_coverage"] >= target_eff
    ]
    if candidates:
        selected_rec = min(candidates, key=lambda rec: rec["floor"])
        selected_met = True
    else:
        selected_rec = max(
            floor_search,
            key=lambda rec: (rec["calibration_coverage"], -(rec["calibration_mean_width"] or 0.0)),
        )
    selected_floor = float(selected_rec["floor"])
    cal_floor = [
        expand_interval(float(point), float(lo), float(hi), selected_floor)
        for point, (lo, hi) in zip(cal["points"], cal_pct)
    ]
    val_floor = [
        expand_interval(float(point), float(lo), float(hi), selected_floor)
        for point, (lo, hi) in zip(val["points"], val_pct)
    ]

    method_data = [
        (
            "percentile",
            None,
            None,
            _coverage_of(cal_pct, reference_auc),
            _coverage_of(val_pct, reference_auc),
        ),
        (
            "bca",
            None,
            None,
            _coverage_of(cal_bca, reference_auc),
            _coverage_of(val_bca, reference_auc),
        ),
        (
            "smoothed_percentile",
            sig,
            None,
            _coverage_of(cal_sm, reference_auc),
            _coverage_of(val_sm, reference_auc),
        ),
        (
            "min_halfwidth_percentile",
            None,
            selected_floor,
            _coverage_of(cal_floor, reference_auc),
            _coverage_of(val_floor, reference_auc),
        ),
    ]
    rows: List[Dict[str, Any]] = []
    for method, sigma_value, floor_value, cal_stats, val_stats in method_data:
        rows.append({
            "method": method,
            "sigma": sigma_value,
            "floor": floor_value,
            "calibration_coverage": float(cal_stats["coverage"]),
            "calibration_mean_width": float(cal_stats["mean_width"]),
            "validation_coverage": float(val_stats["coverage"]),
            "validation_mean_width": float(val_stats["mean_width"]),
            "calibration_met_target": bool(
                cal_stats["coverage"] >= target - tol
            ),
            "validation_met_target": bool(
                val_stats["coverage"] >= target
            ),
        })
    try:
        tm_rel = tm_path.resolve().relative_to(BENCH_DIR.parent.resolve()).as_posix()
    except ValueError:
        tm_rel = str(tm_path)
    return {
        "schema_version": pf.RESULT_ENVELOPE_SCHEMA,
        "study_id": "U8-PRIVACY-FRONTIER",
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {
            "split_id": frozen["split_id"],
            "split_sha256": pf.canonical_json_sha256(frozen),
            "threat_model_path": tm_rel,
        },
        "model_manifest": manifest,
        "seeds": [cal_seed, val_seed],
        "metrics": {
            "row_count": len(rows),
            "rows": rows,
            "reference_auc": reference_auc,
            "selected_floor": selected_floor,
            "selection_met_target": selected_met,
            "floor_search": floor_search,
            "target_coverage": target,
            "tolerance": tol,
            "sigma": sig,
            "calibration": {
                "replicates": int(r_reps),
                "n_train": int(r_train),
                "n_test": int(r_test),
                "bootstrap_resamples": int(r_boot),
                "reference_rows": int(r_rows),
                "seed": cal_seed,
            },
            "validation": {
                "replicates": int(r_reps),
                "n_train": int(r_train),
                "n_test": int(r_test),
                "bootstrap_resamples": int(r_boot),
                "reference_rows": int(r_rows),
                "seed": val_seed,
            },
            "embedding_channel": {
                "model_id": frozen["embedding_channel"]["model_id"],
                "revision": frozen["embedding_channel"]["revision"],
                "method": frozen["embedding_channel"]["method"],
                "layer_boundary": frozen["embedding_channel"].get("layer_boundary"),
                "hidden_size": int(getattr(embedder, "hidden_size", 0) or 0),
            },
            "harness": {
                "interval_methods": list(METHODS),
                "selection_rule": floor_cfg["selection_rule"],
                "smoothed_bootstrap": frozen["smoothed_bootstrap"]["definition"],
                "min_halfwidth_definition": floor_cfg["definition"],
                "metric": ref_cfg["metric"],
                "confidence": CONFIDENCE,
            },
        },
        "uncertainties": {
            "method": (
                "channel-specific calibration on real embedding replicate seed and "
                "independent validation replicate seed against a large-sample reference AUC"
            ),
            "note": (
                "minimum-halfwidth expansion is a heuristic correction; validation is on "
                "the synthetic templated real-embedding channel only"
            ),
        },
        "deviations": deviations,
        "artifacts": list(artifacts)
        if artifacts is not None
        else [
            "bench/privacy_embedding_interval_calibration_pilot.py",
            "bench/splits/u8_privacy_embedding_interval_calibration_threat_model_v8.json",
            "bench/results/wave5_u8_privacy_embedding_interval_calibration_v8.json",
            "bench/PRIVACY_FRONTIER_PILOT_V8.md",
        ],
        "limits": (
            "Development-only U8 pilot: real pretrained mean-pooled SmolLM2 token embeddings "
            "on templated synthetic text; percentile, BCa, sigma=0.25 smoothed bootstrap, and "
            "channel-calibrated minimum-halfwidth percentile interval; independent calibration/"
            "validation seeds and large-sample reference AUC; heuristic correction not a "
            "formal coverage guarantee; no contextual-channel validation, privacy/security "
            "proof, hidden split, confirmatory claim, CLAIMS.md change, or Baseline 2026 change."
        ),
        "development_only": True,
        "confirmatory_claim": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--threat-model", type=Path, default=None)
    parser.add_argument("--channel", choices=("token", "contextual"), default="token")
    parser.add_argument("--doc", default="bench/PRIVACY_FRONTIER_PILOT_V8.md")
    args = parser.parse_args(argv)
    tm_path = args.threat_model if args.threat_model is not None else THREAT_MODEL_PATH
    frozen = load_threat_model(tm_path)
    try:
        tm_rel = Path(tm_path).resolve().relative_to(
            BENCH_DIR.parent.resolve()
        ).as_posix()
    except ValueError:
        tm_rel = str(tm_path)
    embedder = None
    if args.channel == "contextual":
        boundary = int(frozen["embedding_channel"].get("layer_boundary", 6))
        embedder = SmolBoundaryHiddenEmbedder(boundary=boundary)
    report = run_pilot(
        source_commit=args.source_commit,
        embedder=embedder,
        threat_model_path=tm_path,
        artifacts=[
            "bench/privacy_embedding_interval_calibration_pilot.py",
            tm_rel,
            args.out_result.as_posix(),
            args.doc,
        ],
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "selected_floor": report["metrics"]["selected_floor"],
        "reference_auc": report["metrics"]["reference_auc"],
        "summary": [
            {
                "method": row["method"],
                "floor": row["floor"],
                "sigma": row["sigma"],
                "cal_cov": round(row["calibration_coverage"], 4),
                "val_cov": round(row["validation_coverage"], 4),
                "val_width": round(row["validation_mean_width"], 4),
            }
            for row in report["metrics"]["rows"]
        ],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
