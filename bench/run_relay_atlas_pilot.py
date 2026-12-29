#!/usr/bin/env python3
"""Run the development-only two-family Relay Atlas pilot and emit a schema-valid report."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

try:
    from . import relay_atlas_audit as audit_mod
    from . import relay_atlas_core as core
    from . import relay_atlas_dev_data as dev_data
    from . import relay_atlas_measure as measure
    from . import relay_atlas_prediction as prediction
    from . import relay_atlas_probe as probe
    from .big_bets.validate_result import validate_result
    from .causal_relay_stats import assert_all_finite, file_sha256, write_strict_json
except ImportError:
    import relay_atlas_audit as audit_mod
    import relay_atlas_core as core
    import relay_atlas_dev_data as dev_data
    import relay_atlas_measure as measure
    import relay_atlas_prediction as prediction
    import relay_atlas_probe as probe
    from big_bets.validate_result import validate_result
    from causal_relay_stats import assert_all_finite, file_sha256, write_strict_json

STUDY_ID = "DRAFT-RELAY-ATLAS"
PILOT_SEEDS = measure.PILOT_SEEDS
_HEX_RE = re.compile(r"^[0-9a-f]{7,40}$")


def _layers(value: Optional[Sequence[int]], default: Sequence[int], name: str) -> tuple[int, ...]:
    resolved = tuple(default if value is None else value)
    if not resolved or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in resolved):
        raise ValueError(f"{name} must be a non-empty sequence of non-negative ints")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{name} must be unique")
    return resolved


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


def _eligible_ids(audit: Mapping[str, Any]) -> list[str]:
    if not isinstance(audit, Mapping):
        raise ValueError("audit must be a mapping")
    eligible = audit.get("eligible")
    if not isinstance(eligible, list) or len(eligible) < 2:
        raise ValueError("at least two eligible model families are required for the pilot")
    count = audit.get("eligible_count", len(eligible))
    if not isinstance(count, int) or isinstance(count, bool) or count != len(eligible):
        raise ValueError("audit eligible_count must match the eligible list length")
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
) -> list[str]:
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
    return list(eligible_ids)


def _pair_key_from_row(row: Mapping[str, Any]) -> str:
    sender = row["sender"]["id"]
    receiver = row["receiver"]["id"]
    return f"{sender}->{receiver}|L{row['src_layer']}->L{row['dst_layer']}"


def _per_cell_seed_ranges(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    ranges: list[dict[str, Any]] = []
    for pair in payload.get("pairs", []):
        pair_id = pair["pair_id"]
        for cell in pair.get("cells", []):
            seed_map = cell.get("seed_delta_sym") or {}
            for map_class, observed in sorted(cell.get("observed_delta_sym", {}).items()):
                raw_values = seed_map.get(map_class, [observed])
                values = [float(value) for value in raw_values]
                if not values or any(not math.isfinite(value) for value in values):
                    raise ValueError(f"invalid per-seed values for {pair_id} {map_class}")
                ranges.append({
                    "pair_id": pair_id,
                    "src_layer": int(cell["src_layer"]),
                    "dst_layer": int(cell["dst_layer"]),
                    "map_class": map_class,
                    "observed_mean": float(observed),
                    "seed_min": float(min(values)),
                    "seed_max": float(max(values)),
                    "seed_spread": float(max(values) - min(values)),
                    "n_seeds": len(values),
                    "per_seed_values": values,
                })
    return ranges


def _cache_manifest(cache_dir: Optional[Path | str]) -> dict[str, Any]:
    if cache_dir is None:
        return {"files": [], "count": 0}
    root = Path(cache_dir).expanduser().resolve()
    entries: list[dict[str, Any]] = []
    if root.is_dir():
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            entries.append({
                "path": str(path.relative_to(root)),
                "size": int(path.stat().st_size),
                "sha256": file_sha256(path),
            })
    return {"files": entries, "count": len(entries)}


def _validate_rows(sweep: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = sweep.get("metrics", {}).get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("sweep produced no rows")
    for row in rows:
        observed = row.get("observed_delta_sym")
        if observed is None or not isinstance(observed, (int, float)) or isinstance(observed, bool) or not math.isfinite(float(observed)):
            raise ValueError("every sweep row must have a finite observed_delta_sym")
        if row.get("label") != "development_exploratory":
            raise ValueError("every sweep row must be labelled development_exploratory")
    return rows


def _pair_prediction(sweep: Mapping[str, Any], seeds: Sequence[int]) -> dict[str, Any]:
    rows = sweep["metrics"]["rows"]
    pair_keys = sorted({_pair_key_from_row(row) for row in rows})
    pair_split = prediction.split_model_pairs(pair_keys)
    observations = prediction.build_observations(sweep, pair_split)
    train_rows = [row for row in observations if row["split"] == "fit"]
    heldout_rows = [row for row in observations if row["split"] == "holdout"]
    if len(train_rows) < 2 or len(heldout_rows) < 2:
        raise ValueError(
            f"insufficient fit/holdout observations for pair prediction: "
            f"{len(train_rows)} fit, {len(heldout_rows)} holdout"
        )
    model = prediction.fit_pair_predictor(train_rows, l2=1e-6)
    evaluation = prediction.evaluate_pair_prediction(model, heldout_rows, seeds=seeds)
    evaluation["pair_split"] = pair_split
    evaluation["pair_key_count"] = len(pair_keys)
    evaluation["fit_observation_count"] = len(train_rows)
    evaluation["holdout_observation_count"] = len(heldout_rows)
    return evaluation


def _deviations(audit: Mapping[str, Any], sweep: Mapping[str, Any]) -> list[str]:
    deviations = [str(item) for item in sweep.get("deviations") or []]
    scope = audit.get("scope_deviation")
    if isinstance(scope, str) and scope and scope not in deviations:
        deviations.append(scope)
    if len(audit.get("eligible", [])) == 2 and "two_family_pilot" not in deviations:
        deviations.append("two_family_pilot")
    for item in audit.get("reserved", []) or []:
        if not isinstance(item, Mapping):
            continue
        model_id = str(item.get("id", ""))
        if "pythia" in model_id.lower():
            note = (
                f"Pythia-70M reserved for active C50/C51 workstream "
                f"({model_id}); excluded from this two-family pilot"
            )
            if not any("Pythia" in existing for existing in deviations):
                deviations.append(note)
    return deviations


def run_pilot(
    *,
    audit: Mapping[str, Any],
    suite: Mapping[str, Any],
    models: Mapping[str, Any],
    seeds: Sequence[int] = PILOT_SEEDS,
    source_commit: str,
    measure_fn: Any = measure.measure_pilot,
    source_layers: Optional[Sequence[int]] = None,
    dest_layers: Optional[Sequence[int]] = None,
    map_classes: Optional[Sequence[str]] = None,
    cache_dir: Optional[Path | str] = None,
    checkpoint_dir: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Run the development pilot with explicit models and return a validated report."""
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
    layers_src = _layers(source_layers, measure.SOURCE_LAYERS, "source_layers")
    layers_dst = _layers(dest_layers, measure.DEST_LAYERS, "dest_layers")
    classes = tuple(core.VALID_MAP_CLASSES if map_classes is None else map_classes)

    measure_kwargs: dict[str, Any] = dict(
        seeds=seed_values,
        source_layers=layers_src,
        dest_layers=layers_dst,
        map_classes=classes,
        cache_dir=cache_dir,
    )
    if checkpoint_dir is not None:
        measure_kwargs["checkpoint_dir"] = checkpoint_dir
    measured = measure_fn(suite, models, **measure_kwargs)
    if not isinstance(measured, Mapping) or "payload" not in measured or "controls" not in measured:
        raise ValueError("measure_fn must return payload and controls")
    payload = measured["payload"]
    sweep_base = Path(cache_dir).expanduser().resolve() if cache_dir is not None else None
    sweep = core.run_atlas_sweep(payload, base_dir=sweep_base)
    rows = _validate_rows(sweep)

    pair_prediction = _pair_prediction(sweep, seed_values)
    per_cell_ranges = _per_cell_seed_ranges(payload)
    cache_manifest = _cache_manifest(cache_dir)
    cache_manifest_sha = core.canonical_json_sha256(cache_manifest)

    metrics = dict(sweep["metrics"])
    metrics["controls"] = copy.deepcopy(dict(measured["controls"]))
    metrics["pair_prediction"] = pair_prediction
    metrics["scope"] = {
        "eligible_families": eligible_ids,
        "family_count": len(eligible_ids),
        "development_only": True,
        "confirmatory_claim": False,
    }

    uncertainties = {
        "prediction_bootstrap": pair_prediction["bootstrap_by_seed"],
        "per_cell_seed_ranges": per_cell_ranges,
        "narrow_scope_note": (
            "Development-only two-family pilot; intervals are descriptive bootstrap summaries "
            "over fresh development pair groups, not confirmatory inference."
        ),
    }

    artifacts = {
        "suite_path": "bench/relay_atlas_dev_suite_v1.json",
        "suite_sha256": dev_data.canonical_sha256(suite),
        "audit_path": "bench/relay_atlas_resource_audit.json",
        "audit_sha256": core.canonical_json_sha256(audit),
        "runner_path": "bench/run_relay_atlas_pilot.py",
        "runner_sha256": file_sha256(Path(__file__).resolve()),
        "measurement_module_path": "bench/relay_atlas_measure.py",
        "measurement_module_sha256": file_sha256(Path(measure.__file__).resolve()),
        "cache_manifest_sha256": cache_manifest_sha,
        "cache_manifest_entry_count": int(cache_manifest["count"]),
        "cache_files": cache_manifest["files"],
    }

    limits = [
        "Development-only pilot with evidence_class internal_self_reported; no confirmatory claim.",
        f"Only {len(eligible_ids)} eligible model families were measured; freeze requires at least 3.",
        "Maps are zero-shot Ridge/orthogonal/CCA-style fits on fresh neutral alignment sentences; no fine-tuning.",
        "Task prompts are fresh development items but no universal pretraining-contamination guarantee is claimed.",
        "The hidden confirmatory split was not created, opened, or accessed; the freeze gate remains blocked.",
        "Controls are descriptive mean target log-probabilities and margins only.",
    ]

    deviations = _deviations(audit, sweep)
    if tuple(layers_src) != tuple(measure.SOURCE_LAYERS) or tuple(layers_dst) != tuple(measure.DEST_LAYERS):
        deviations.append(
            "reduced_grid_dev_fallback: source_layers="
            + repr(list(layers_src))
            + ", dest_layers="
            + repr(list(layers_dst))
        )
    if seed_values != list(measure.PILOT_SEEDS):
        deviations.append(f"reduced_seeds_dev_fallback: seeds={seed_values!r}")

    report = {
        "schema_version": sweep["schema_version"],
        "study_id": STUDY_ID,
        "status": "pilot",
        "evidence_class": "internal_self_reported",
        "source_commit": source_commit,
        "split": copy.deepcopy(sweep["split"]),
        "model_manifest": copy.deepcopy(sweep["model_manifest"]),
        "seeds": seed_values,
        "metrics": metrics,
        "uncertainties": uncertainties,
        "deviations": deviations,
        "artifacts": artifacts,
        "limits": limits,
        "development_only": True,
        "confirmatory_claim": False,
        "row_count": len(rows),
    }
    assert_all_finite(report)
    errors = validate_result(report)
    if errors:
        raise ValueError(f"pilot report failed schema validation: {errors}")
    return report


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


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def _load_models(audit: Mapping[str, Any], tmp_root: Path) -> dict[str, Any]:
    raw_root = audit.get("tmp_root")
    if not isinstance(raw_root, str) or not raw_root:
        raise ValueError("audit must record tmp_root for resolving cached model paths")
    audit_root = Path(raw_root).expanduser().resolve()
    models: dict[str, Any] = {}
    for descriptor in audit["eligible"]:
        resolved = _resolve_descriptor(descriptor, audit_root)
        models[descriptor["id"]] = probe.open_family_model(resolved, tmp_root)
    return models


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=Path("bench/relay_atlas_dev_suite_v1.json"))
    parser.add_argument("--audit", type=Path, default=Path("bench/relay_atlas_resource_audit.json"))
    parser.add_argument("--out", type=Path, default=Path("bench/relay_atlas_pilot_report.json"))
    parser.add_argument("--tmp-root", type=Path, default=Path(".relay_atlas_dev_cache"))
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="optional directory for resumable per-cell measurement checkpoints",
    )
    parser.add_argument(
        "--source-layers",
        type=_parse_int_csv,
        default=None,
        help="optional comma-separated source layer override; recorded as reduced_grid_dev_fallback",
    )
    parser.add_argument(
        "--dest-layers",
        type=_parse_int_csv,
        default=None,
        help="optional comma-separated destination layer override; recorded as reduced_grid_dev_fallback",
    )
    parser.add_argument(
        "--seeds",
        type=_parse_int_csv,
        default=None,
        help="optional comma-separated seed override; recorded as reduced_seeds_dev_fallback",
    )
    parser.add_argument("--source-commit", default=None)
    parser.add_argument("--allow-dirty-unrelated", action="store_true")
    args = parser.parse_args(argv)

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    if audit.get("schema") != audit_mod.AUDIT_SCHEMA:
        raise ValueError(f"audit schema must be {audit_mod.AUDIT_SCHEMA!r}")

    head = _git("rev-parse", "HEAD")
    source_commit = args.source_commit or head
    if source_commit != head:
        raise ValueError(f"--source-commit {source_commit!r} does not match git HEAD {head!r}")
    dirty = _git("status", "--porcelain")
    if dirty and not args.allow_dirty_unrelated:
        raise ValueError(
            "working tree has uncommitted or untracked files; commit them or pass "
            "--allow-dirty-unrelated when only unrelated pre-existing files are dirty"
        )

    tmp_root = args.tmp_root.expanduser().resolve()
    models = _load_models(audit, tmp_root)
    cache_dir = tmp_root / "measure_arrays"
    pilot_kwargs: dict[str, Any] = dict(
        audit=audit,
        suite=suite,
        models=models,
        source_commit=source_commit,
        cache_dir=cache_dir,
        checkpoint_dir=args.checkpoint_dir,
    )
    if args.source_layers is not None:
        pilot_kwargs["source_layers"] = args.source_layers
    if args.dest_layers is not None:
        pilot_kwargs["dest_layers"] = args.dest_layers
    if args.seeds is not None:
        pilot_kwargs["seeds"] = args.seeds
    report = run_pilot(**pilot_kwargs)
    digest = write_strict_json(args.out, report)
    print(json.dumps({
        "out": str(args.out),
        "sha256": digest,
        "rows": report["row_count"],
        "deviation": "two_family_pilot",
        "confirmatory_claim": report["confirmatory_claim"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
