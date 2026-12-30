#!/usr/bin/env python3
"""DRAFT-UNIVERSAL-TRANSLATOR development pilot CLI (audit stage; no downloads, no claims).

Development-only: two cached model families only, scope deviation
`two_family_no_unseen_pair`, no hidden split, no confirmatory claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

try:
    from . import relay_atlas_audit as atlas_audit
    from . import relay_atlas_probe as probe
    from . import translator_measure as measure
    from . import translator_maps as tm
    from .big_bets.validate_result import validate_result
except ImportError:  # script mode
    import relay_atlas_audit as atlas_audit
    import relay_atlas_probe as probe
    import translator_measure as measure
    import translator_maps as tm
    from big_bets.validate_result import validate_result

AUDIT_SCHEMA = "neuralese.translator-resource-audit.v1"
MINIMUM_ELIGIBLE_FOR_FREEZE = 3
SCOPE_DEVIATION = "two_family_no_unseen_pair"
STUDY_ID = "DRAFT-UNIVERSAL-TRANSLATOR"
RESULT_SCHEMA = "neuralese-big-bet-result-v1"
PILOT_SEEDS = (20261230, 20261231, 20260101, 20260102, 20260103)
DEFAULT_SOURCE_LAYERS = (18,)
DEFAULT_DEST_LAYERS = (22,)
_HEX_RE = re.compile(r"^[0-9a-f]{7,40}$")


def audit_translator_models(
    tmp_root: Path | str,
    *,
    pins: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Read-only cached-model audit for the translator development pilot."""
    base = atlas_audit.audit_models(tmp_root, pins=pins)
    eligible = list(base["eligible"])
    unavailable = list(base["unavailable"])
    # Pythia-70M has only tokenizer/config cached locally (no weights) and is
    # reserved to the active C50/C51 workstream; keep both facts explicit in a
    # single reserved record (avoid duplicating the base audit entry).
    reserved = [r for r in base["reserved"] if r.get("id") != "EleutherAI/pythia-70m"]
    pythia_tokens = Path(tmp_root).expanduser().resolve() / "pythia_70m"
    reserved.append({
        "id": "EleutherAI/pythia-70m",
        "local_cache": "pythia_70m",
        "reason": "active C50/C51 workstream; full weights not cached (config/tokenizer only)"
        if pythia_tokens.is_dir() else "active C50/C51 workstream",
    })
    eligible_count = len(eligible)
    unseen_pair_available = False
    return {
        "schema": AUDIT_SCHEMA,
        "eligible": eligible,
        "unavailable": unavailable,
        "reserved": reserved,
        "eligible_count": eligible_count,
        "minimum_eligible_for_freeze": MINIMUM_ELIGIBLE_FOR_FREEZE,
        "scope_deviation": SCOPE_DEVIATION if eligible_count == 2 else (
            "insufficient_families" if eligible_count < 2 else None
        ),
        "unseen_pair_available": unseen_pair_available,
        "freeze_ready": False,
        "downloads_attempted": False,
        "tmp_root": base["tmp_root"],
        "resources": base.get("resources", {}),
    }



def _eligible_ids(audit: Mapping[str, Any]) -> list[str]:
    if not isinstance(audit, Mapping):
        raise ValueError("audit must be a mapping")
    eligible = audit.get("eligible")
    if not isinstance(eligible, list) or len(eligible) < 2:
        raise ValueError("at least two eligible model families are required for the pilot")
    count = audit.get("eligible_count", len(eligible))
    if isinstance(count, bool) or not isinstance(count, int) or count != len(eligible):
        raise ValueError("audit eligible_count must match the eligible list length")
    if count <= 1:
        raise ValueError("at least two eligible model families are required for the pilot")
    ids: list[str] = []
    for descriptor in eligible:
        if not isinstance(descriptor, Mapping) or not isinstance(descriptor.get("id"), str) or not descriptor["id"]:
            raise ValueError("every eligible audit entry needs a non-empty id")
        ids.append(descriptor["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("eligible audit ids must be unique")
    return sorted(ids)


def _validate_models(
    audit: Mapping[str, Any],
    eligible_ids: Sequence[str],
    models: Mapping[str, Any],
) -> None:
    if not isinstance(models, Mapping):
        raise ValueError("models must be a mapping keyed by family id")
    eligible_by_id = {descriptor["id"]: descriptor for descriptor in audit["eligible"]}
    missing = [model_id for model_id in eligible_ids if model_id not in models]
    if missing:
        raise ValueError(f"models missing eligible families: {missing}")
    extra = sorted(set(models) - set(eligible_ids))
    if extra:
        raise ValueError(f"models include families outside the eligible audit: {extra}")
    for model_id in sorted(models):
        model = models[model_id]
        descriptor = eligible_by_id[model_id]
        for field in ("revision", "hidden_dim", "num_layers"):
            if field in descriptor and getattr(model, field, None) != descriptor[field]:
                raise ValueError(
                    f"model {model_id} field {field} mismatch: model={getattr(model, field, None)!r} "
                    f"audit={descriptor[field]!r}"
                )


def _layers(value: Optional[Sequence[int]], default: Sequence[int], name: str) -> tuple[int, ...]:
    if value is None:
        resolved = tuple(default)
    else:
        resolved = tuple(value)
    if not resolved or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in resolved):
        raise ValueError(f"{name} must be a non-empty sequence of non-negative ints")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{name} must be unique")
    return resolved


def _retention_summary(cells: Sequence[Mapping[str, Any]], seeds: Sequence[int]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for cell in cells:
        grouped.setdefault(str(cell["direction"]), {}).setdefault(str(cell["regime"]), []).append(dict(cell))
    result: dict[str, Any] = {}
    for direction in sorted(grouped):
        regimes = grouped[direction]
        means = {
            regime: float(sum(float(c["delta_sym"]) for c in values) / len(values))
            for regime, values in regimes.items()
        }
        if not {"raw", "r2_neutral", "r3_task"} <= set(means):
            continue
        ratio = tm.retention_ratio(means["raw"], means["r2_neutral"], means["r3_task"])
        per_seed: list[dict[str, Any]] = []
        for index, seed in enumerate(seeds):
            values = {}
            for regime in ("raw", "r2_neutral", "r3_task"):
                cell = regimes[regime][0]
                entry = next(
                    (row for row in cell["per_seed"] if int(row["seed"]) == int(seed)),
                    None,
                )
                if entry is None:
                    entry = cell["per_seed"][index]
                values[regime] = float(entry["delta_sym"])
            seed_ratio = tm.retention_ratio(values["raw"], values["r2_neutral"], values["r3_task"])
            per_seed.append({
                "seed": int(seed),
                "raw": values["raw"],
                "r2_neutral": values["r2_neutral"],
                "r3_task": values["r3_task"],
                "retention": seed_ratio,
            })
        result[direction] = {
            "raw": means["raw"],
            "r1_vocab": means.get("r1_vocab"),
            "r2_neutral": means["r2_neutral"],
            "r3_task": means["r3_task"],
            "retention": ratio,
            "per_seed": per_seed,
            "r1_positive_over_raw": bool(
                means.get("r1_vocab") is not None and means["r1_vocab"] > means["raw"]
            ),
        }
    return result


def _assert_finite(value: Any, path: str = "report") -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite value at {path}")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _assert_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_finite(item, f"{path}[{index}]")


def run_pilot(
    *,
    audit: Mapping[str, Any],
    suite: Mapping[str, Any],
    models: Mapping[str, Any],
    seeds: Sequence[int] = PILOT_SEEDS,
    source_commit: str,
    source_layers: Sequence[int] = DEFAULT_SOURCE_LAYERS,
    dest_layers: Sequence[int] = DEFAULT_DEST_LAYERS,
    cache_dir: Optional[Path | str] = None,
    checkpoint_dir: Optional[Path | str] = None,
    neutral_corpus: Any = None,
    embedding_cache_dir: Optional[Path | str] = None,
    embedding_pins: Optional[Mapping[str, Any]] = None,
    vocab_embeddings: Optional[Mapping[str, Any]] = None,
    model_roles: Optional[Mapping[str, str]] = None,
    measure_fn: Any = None,
) -> dict[str, Any]:
    """Run the development pilot with explicit models and return a schema-valid report."""
    if not isinstance(source_commit, str) or not _HEX_RE.match(source_commit):
        raise ValueError("source_commit must be a 7-40 character lowercase hex digest")
    if not isinstance(suite, Mapping) or not suite.get("items"):
        raise ValueError("suite must be a non-empty mapping")
    eligible_ids = _eligible_ids(audit)
    _validate_models(audit, eligible_ids, models)
    seed_values = list(seeds)
    if not seed_values or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seed_values):
        raise ValueError("seeds must be a non-empty sequence of integers")
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("seeds must be unique")
    layers_src = _layers(source_layers, DEFAULT_SOURCE_LAYERS, "source_layers")
    layers_dst = _layers(dest_layers, DEFAULT_DEST_LAYERS, "dest_layers")

    measure_kwargs: dict[str, Any] = dict(
        seeds=seed_values,
        source_layers=layers_src,
        dest_layers=layers_dst,
        cache_dir=cache_dir,
    )
    if checkpoint_dir is not None:
        measure_kwargs["checkpoint_dir"] = checkpoint_dir
    if neutral_corpus is not None:
        measure_kwargs["neutral_corpus"] = neutral_corpus
    if embedding_cache_dir is not None:
        measure_kwargs["embedding_cache_dir"] = embedding_cache_dir
    if embedding_pins is not None:
        measure_kwargs["embedding_pins"] = embedding_pins
    if vocab_embeddings is not None:
        measure_kwargs["vocab_embeddings"] = vocab_embeddings
    if model_roles is not None:
        measure_kwargs["model_roles"] = model_roles
    fn = measure.measure_translator if measure_fn is None else measure_fn
    measured = fn(suite, models, **measure_kwargs)
    if not isinstance(measured, Mapping) or "cells" not in measured or "controls" not in measured:
        raise ValueError("measure_fn must return cells and controls")
    cells = measured["cells"]
    if not isinstance(cells, list) or not cells:
        raise ValueError("measurement produced no cells")
    for cell in cells:
        for field in ("direction", "sender_id", "receiver_id", "src_layer", "dst_layer", "regime", "item_ids", "seeds"):
            if field not in cell:
                raise ValueError(f"measurement cell missing {field}")
        if cell["regime"] not in measure.REGIMES:
            raise ValueError(f"unknown regime {cell['regime']!r}")
        if not isinstance(cell.get("per_seed"), list) or not cell["per_seed"]:
            raise ValueError("measurement cell missing per-seed delta_sym")
        if not math.isfinite(float(cell.get("delta_sym", float("nan")))):
            raise ValueError("measurement cell has non-finite delta_sym")

    retention = _retention_summary(cells, seed_values)
    scope = {
        "eligible_families": eligible_ids,
        "family_count": len(eligible_ids),
        "development_only": True,
        "confirmatory_claim": False,
        "regimes": list(measure.REGIMES),
    }
    metrics = {
        "cell_count": len(cells),
        "cells": copy.deepcopy(cells),
        "retention": retention,
        "controls": copy.deepcopy(dict(measured["controls"])),
        "scope": scope,
    }
    per_cell_ranges = []
    for cell in cells:
        values = [float(row["delta_sym"]) for row in cell["per_seed"]]
        per_cell_ranges.append({
            "direction": cell["direction"],
            "src_layer": int(cell["src_layer"]),
            "dst_layer": int(cell["dst_layer"]),
            "regime": cell["regime"],
            "mean_delta_sym": float(cell["delta_sym"]),
            "seed_min": float(min(values)),
            "seed_max": float(max(values)),
            "seed_spread": float(max(values) - min(values)),
            "n_seeds": len(values),
            "per_seed_values": values,
        })
    uncertainties = {
        "per_cell_seed_ranges": per_cell_ranges,
        "note": (
            "Development-only two-family pilot; per-seed ranges are descriptive summaries, "
            "not confidence intervals or confirmatory inference."
        ),
    }
    deviations = [SCOPE_DEVIATION]
    scope_dev = audit.get("scope_deviation")
    if isinstance(scope_dev, str) and scope_dev and scope_dev not in deviations:
        deviations.append(scope_dev)
    if tuple(layers_src) != DEFAULT_SOURCE_LAYERS or tuple(layers_dst) != DEFAULT_DEST_LAYERS:
        deviations.append(
            "reduced_grid_dev_fallback: source_layers="
            + repr(list(layers_src))
            + ", dest_layers="
            + repr(list(layers_dst))
        )
    if seed_values != list(PILOT_SEEDS):
        deviations.append(f"reduced_seeds_dev_fallback: seeds={seed_values!r}")
    artifacts = {
        "suite_sha256": measure.canonical_json_sha256(suite),
        "audit_sha256": measure.canonical_json_sha256(audit),
        "runner_path": "bench/run_translator_pilot.py",
        "runner_sha256": measure._sha256_file(Path(__file__).resolve()),
        "measurement_module_path": "bench/translator_measure.py",
        "measurement_module_sha256": measure._sha256_file(Path(measure.__file__).resolve()),
        "neutral_corpus_sha256": measured.get("neutral_corpus_sha256"),
        "report_path": "bench/universal_translator_pilot_report.json",
    }
    limits = [
        "Development-only pilot with evidence_class internal_self_reported; no confirmatory claim.",
        f"Only {len(eligible_ids)} eligible cached model families were measured; no unseen model pair exists, so no unseen-pair generalization claim is made.",
        "R1 vocabulary-frozen map is restricted to the pinned 16,384 shared embedding rows (4,015 matched words); no forward pass is used and no unseen-pair claim is made.",
        "R3 task-fitted reference is a development-only reference fitted on one half of the development scenarios and evaluated on the other half; it is not allowed in a deployment claim.",
        "R2 neutral-corpus map reuses the frozen task-agnostic relay-neutral-align-v1 corpus; no task labels or answers are used in its fit.",
        "The hidden confirmatory split was not created, opened, or accessed; the freeze gate remains blocked.",
        "Controls are descriptive mean target log-probabilities and margins only; no confidence intervals or significance claims are made.",
    ]
    model_manifest = [
        {
            "id": models[model_id].id,
            "revision": models[model_id].revision,
            "hidden_dim": models[model_id].hidden_dim,
            "num_layers": models[model_id].num_layers,
        }
        for model_id in sorted(models)
    ]
    report = {
        "schema_version": RESULT_SCHEMA,
        "study_id": STUDY_ID,
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": {
            "split_id": f"translator-dev-{measure.canonical_json_sha256(suite)[:12]}",
            "split_sha256": measure.canonical_json_sha256(suite),
        },
        "model_manifest": model_manifest,
        "seeds": seed_values,
        "metrics": metrics,
        "uncertainties": uncertainties,
        "deviations": deviations,
        "artifacts": artifacts,
        "limits": limits,
        "development_only": True,
        "confirmatory_claim": False,
        "row_count": len(cells),
    }
    _assert_finite(report)
    errors = validate_result(report)
    if errors:
        raise ValueError(f"pilot report failed schema validation: {errors}")
    return report

def _parse_int_csv(value: str) -> tuple[int, ...]:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a comma-separated list of integers")
    parts = [part.strip() for part in value.split(",")]
    if any(not part for part in parts):
        raise ValueError(f"invalid integer list: {value!r}")
    try:
        return tuple(int(part, 10) for part in parts)
    except ValueError as exc:
        raise ValueError(f"invalid integer list: {value!r}") from exc


def _resolve_descriptor(descriptor: Mapping[str, Any], audit_root: Path) -> dict[str, Any]:
    resolved = copy.deepcopy(dict(descriptor))
    files = resolved.get("files")
    if isinstance(files, dict):
        for record in files.values():
            if isinstance(record, dict) and isinstance(record.get("path"), str):
                path = Path(record["path"])
                if not path.is_absolute():
                    record["path"] = str((audit_root / path).resolve())
    return resolved


def _load_models(audit: Mapping[str, Any], tmp_root: Path) -> dict[str, Any]:
    models: dict[str, Any] = {}
    for descriptor in audit["eligible"]:
        resolved = _resolve_descriptor(descriptor, tmp_root)
        models[descriptor["id"]] = probe.open_family_model(resolved, tmp_root)
    return models


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true", help="write the read-only resource audit")
    parser.add_argument("--run-pilot", action="store_true", help="run the reduced-grid development pilot")
    parser.add_argument(
        "--tmp-root",
        type=Path,
        default=Path(os.environ.get("TMPDIR", Path.home() / "tmp")),
        help="local cache root to inspect",
    )
    parser.add_argument("--suite", type=Path, default=Path("bench/translator_dev_suite_v1.json"))
    parser.add_argument("--audit", type=Path, default=Path("bench/translator_resource_audit.json"))
    parser.add_argument("--out", type=Path, default=None, help="new output JSON path")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="optional resumable checkpoint dir")
    parser.add_argument("--source-layers", type=_parse_int_csv, default=None)
    parser.add_argument("--dest-layers", type=_parse_int_csv, default=None)
    parser.add_argument("--seeds", type=_parse_int_csv, default=None)
    parser.add_argument("--source-commit", default=None)
    parser.add_argument("--allow-dirty-unrelated", action="store_true")
    args = parser.parse_args(argv)
    if args.audit_only and args.run_pilot:
        parser.error("choose only one of --audit-only or --run-pilot")
    if not args.audit_only and not args.run_pilot:
        parser.error("one of --audit-only or --run-pilot is required")
    if args.out is None:
        parser.error("--out is required")
    if args.out.exists():
        print(f"error: refusing to overwrite existing report: {args.out}", file=sys.stderr)
        return 2
    if args.audit_only:
        report = audit_translator_models(args.tmp_root)
        text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(json.dumps({
            "out": str(args.out),
            "eligible_count": report["eligible_count"],
            "scope_deviation": report["scope_deviation"],
            "unseen_pair_available": report["unseen_pair_available"],
            "freeze_ready": report["freeze_ready"],
        }))
        return 0

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    if audit.get("schema") != AUDIT_SCHEMA:
        raise ValueError(f"audit schema must be {AUDIT_SCHEMA!r}")
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    tmp_root = args.tmp_root.expanduser().resolve()
    head = _git("rev-parse", "HEAD")
    source_commit = args.source_commit or head
    if source_commit != _git("rev-parse", source_commit):
        raise ValueError("--source-commit must resolve in this repository")
    dirty = _git("status", "--porcelain")
    if dirty and not args.allow_dirty_unrelated:
        raise ValueError(
            "working tree has uncommitted or untracked files; commit them or pass "
            "--allow-dirty-unrelated when only unrelated pre-existing files are dirty"
        )
    models = _load_models(audit, tmp_root)
    pilot_kwargs: dict[str, Any] = dict(
        audit=audit,
        suite=suite,
        models=models,
        source_commit=source_commit,
        checkpoint_dir=args.checkpoint_dir,
    )
    if args.source_layers is not None:
        pilot_kwargs["source_layers"] = args.source_layers
    if args.dest_layers is not None:
        pilot_kwargs["dest_layers"] = args.dest_layers
    if args.seeds is not None:
        pilot_kwargs["seeds"] = args.seeds
    report = run_pilot(**pilot_kwargs)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    errors = validate_result(report)
    if errors:
        raise ValueError(f"pilot report failed schema validation: {errors}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(json.dumps({
        "out": str(args.out),
        "cells": report["row_count"],
        "deviations": report["deviations"],
        "confirmatory_claim": report["confirmatory_claim"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
