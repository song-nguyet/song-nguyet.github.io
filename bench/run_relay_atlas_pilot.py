#!/usr/bin/env python3
"""Run the DRAFT-RELAY-ATLAS two-family development pilot and emit a schema-valid report.

Development only: no hidden/confirmatory split exists for this study, the report
status stays ``pilot`` with evidence class ``internal_self_reported``, and every
sweep row is labelled ``development_exploratory``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

try:
    from . import relay_atlas_core as core
    from . import relay_atlas_prediction as prediction
    from . import relay_atlas_measure as measure_mod
    from .big_bets.validate_result import validate_result
    from .relay_atlas_measure import DEST_LAYERS, PILOT_SEEDS, SOURCE_LAYERS, measure_pilot
except ImportError:  # script mode: bench/ is on sys.path
    import relay_atlas_core as core
    import relay_atlas_prediction as prediction
    import relay_atlas_measure as measure_mod
    from big_bets.validate_result import validate_result
    from relay_atlas_measure import DEST_LAYERS, PILOT_SEEDS, SOURCE_LAYERS, measure_pilot

STUDY_ID = "DRAFT-RELAY-ATLAS"
UNCERTAINTY_NOTE = (
    "Development pilot only: per-cell seed ranges and pair-prediction bootstrap "
    "intervals are descriptive diagnostics over the pilot seeds, not confirmatory "
    "confidence intervals. Scope is limited to two model families, one fresh "
    "development suite, and zero-shot maps; no hidden or confirmatory split exists."
)
LIMITS = [
    "Exploratory development pilot only (status=pilot); no confirmatory claim is made.",
    "Two model families only (deviation: two_family_pilot); the three-family freeze gate is not met.",
    "Zero-shot prefix-relay maps fitted on development alignment rows only; no task training.",
    "No guarantee against pretraining contamination; the suite was screened only against local splits.",
    "No hidden or confirmatory split exists for this study; results must not be cited as confirmatory evidence.",
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path(__file__).resolve().parents[1]))
    except ValueError:
        return str(path)


def _cache_manifest(cache_dir: Optional[Path]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    if cache_dir is not None and cache_dir.is_dir():
        for path in sorted(cache_dir.iterdir(), key=lambda item: item.name):
            if path.is_file():
                entries.append({
                    "name": path.name,
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256_file(path),
                })
    return {
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "files": entries,
        "manifest_sha256": core.canonical_json_sha256(entries),
    }


def _pythia_note(audit: Mapping[str, Any]) -> str:
    reserved = audit.get("reserved")
    if isinstance(reserved, list):
        for entry in reserved:
            if isinstance(entry, Mapping) and "pythia" in str(entry.get("id", "")).lower():
                reason = entry.get("reason")
                suffix = f" ({reason})" if isinstance(reason, str) and reason else ""
                return f"pythia_reserved: {entry.get('id')} reserved{suffix} and excluded from this pilot"
    return "pythia_reserved: EleutherAI/pythia-70m reserved for active C50/C51 workstream and excluded from this pilot"


def _pair_prediction(report: Mapping[str, Any], *, bootstrap_seeds: Sequence[int]) -> dict[str, Any]:
    rows = report["metrics"]["rows"]
    pair_keys = sorted({
        f"{row['sender']['id']}->{row['receiver']['id']}|L{row['src_layer']}->L{row['dst_layer']}"
        for row in rows
    })
    split = prediction.split_model_pairs(pair_keys)
    observations = prediction.build_observations(report, split)
    fit_observations = [obs for obs in observations if obs["split"] == "fit"]
    heldout_observations = [obs for obs in observations if obs["split"] == "holdout"]
    predictor = prediction.fit_pair_predictor(fit_observations)
    evaluation = prediction.evaluate_pair_prediction(
        predictor, heldout_observations, seeds=tuple(bootstrap_seeds),
    )
    return {
        "schema": evaluation["schema"],
        "pair_keys": pair_keys,
        "split": split,
        "predictor": predictor,
        "evaluation": evaluation,
    }


def _cell_seed_ranges(payload: Mapping[str, Any], report: Mapping[str, Any], seeds: Sequence[int]) -> dict[str, Any]:
    ranges: dict[str, Any] = {}
    seed_list = [int(seed) for seed in seeds]
    for pair in payload.get("pairs", []):
        for cell in pair.get("cells", []):
            per_class = cell.get("seed_delta_sym")
            if not isinstance(per_class, Mapping):
                continue
            for map_class, values in per_class.items():
                numeric = [float(value) for value in values]
                ranges[f"{pair['pair_id']}|L{cell['src_layer']}->L{cell['dst_layer']}|{map_class}"] = {
                    "seeds": seed_list,
                    "values": numeric,
                    "min": min(numeric),
                    "max": max(numeric),
                }
    if not ranges:
        grouped: dict[str, list[float]] = {}
        for row in report["metrics"]["rows"]:
            if row.get("observed_delta_sym") is None:
                continue
            key = (
                f"{row['pair_id']}|L{row['src_layer']}->L{row['dst_layer']}|{row['map_class']}"
            )
            grouped.setdefault(key, []).append(float(row["observed_delta_sym"]))
        for key, values in grouped.items():
            ranges[key] = {"seeds": seed_list, "values": values, "min": min(values), "max": max(values)}
    return ranges


def run_pilot(
    *,
    audit: Mapping[str, Any],
    suite: Mapping[str, Any],
    models: Mapping[str, Any],
    seeds: Sequence[int] = PILOT_SEEDS,
    source_commit: str,
    measure_fn=measure_pilot,
    source_layers: Sequence[int] = SOURCE_LAYERS,
    dest_layers: Sequence[int] = DEST_LAYERS,
    map_classes: Sequence[str] = core.VALID_MAP_CLASSES,
    cache_dir: Optional[Path | str] = None,
    bootstrap_seeds: Sequence[int] = PILOT_SEEDS,
    suite_path: Optional[Path | str] = None,
    audit_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Measure the pilot cells, sweep the maps, and assemble a validated result report."""
    if not isinstance(audit, Mapping):
        raise ValueError("audit must be a mapping")
    eligible = audit.get("eligible")
    if not isinstance(eligible, list) or len(eligible) < 2:
        count = len(eligible) if isinstance(eligible, list) else 0
        raise ValueError(
            f"Relay Atlas pilot requires at least 2 eligible model families; audit shows {count}"
        )
    eligible_ids = {entry.get("id") for entry in eligible if isinstance(entry, Mapping)}
    if len(eligible_ids) != len(eligible) or None in eligible_ids:
        raise ValueError("audit eligible entries must each carry a model id")
    missing = eligible_ids - set(models)
    if missing:
        raise ValueError(f"audit-eligible models were not opened: {sorted(missing)}")

    cache_root = Path(cache_dir).expanduser() if cache_dir is not None else None
    measured = measure_fn(
        suite,
        models,
        seeds=tuple(seeds),
        source_layers=tuple(source_layers),
        dest_layers=tuple(dest_layers),
        map_classes=tuple(map_classes),
        cache_dir=cache_root,
        source_commit=source_commit,
    )
    payload = measured["payload"]
    controls = measured["controls"]

    report = core.run_atlas_sweep(payload, base_dir=cache_root)
    report["metrics"]["controls"] = controls
    report["metrics"]["pair_prediction"] = _pair_prediction(
        report, bootstrap_seeds=bootstrap_seeds,
    )
    report["uncertainties"] = {
        "note": UNCERTAINTY_NOTE,
        "seeds": [int(seed) for seed in seeds],
        "cell_seed_ranges": _cell_seed_ranges(payload, report, seeds),
        "pair_prediction_bootstrap": report["metrics"]["pair_prediction"]["evaluation"]["bootstrap_by_seed"],
    }
    report["deviations"] = ["two_family_pilot", _pythia_note(audit)]
    report["limits"] = list(LIMITS)
    report["artifacts"] = {
        "suite_sha256": core.canonical_json_sha256(suite),
        "suite_path": str(suite_path) if suite_path is not None else None,
        "audit_sha256": core.canonical_json_sha256(audit),
        "audit_path": str(audit_path) if audit_path is not None else None,
        "runner": {
            "path": _repo_relative(Path(__file__)),
            "sha256": _sha256_file(Path(__file__)),
        },
        "measurement_module": {
            "path": _repo_relative(Path(measure_mod.__file__)),
            "sha256": _sha256_file(Path(measure_mod.__file__)),
        },
        "cache_manifest": _cache_manifest(cache_root),
    }
    report["development_only"] = True
    report["confirmatory_claim"] = False

    errors = validate_result(report)
    if errors:
        raise ValueError("run_pilot produced an invalid result envelope: " + "; ".join(errors))
    return report


def _git_head(repo_root: Path) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    head = result.stdout.strip()
    return head or None


def _open_models(audit: Mapping[str, Any], fallback_root: Path) -> dict[str, Any]:
    try:
        from . import relay_atlas_probe as probe
    except ImportError:
        import relay_atlas_probe as probe
    audit_root = audit.get("tmp_root")
    root = Path(str(audit_root)).expanduser() if isinstance(audit_root, str) and audit_root else fallback_root
    models: dict[str, Any] = {}
    for descriptor in audit["eligible"]:
        model = probe.open_family_model(descriptor, root)
        models[model.id] = model
    return models


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True, help="development suite JSON (Task 2 output)")
    parser.add_argument("--audit", type=Path, required=True, help="resource audit JSON (Task 1 output)")
    parser.add_argument("--out", type=Path, required=True, help="new pilot report path; never overwritten")
    parser.add_argument(
        "--tmp-root",
        type=Path,
        default=Path(os.environ.get("TMPDIR", Path.home() / "tmp")),
        help="development cache directory for generated arrays; model files are located via the audit tmp_root",
    )
    parser.add_argument(
        "--source-commit",
        type=str,
        default=None,
        help="explicit source commit; defaults to git HEAD and must match HEAD unless --allow-dirty-unrelated is given",
    )
    parser.add_argument(
        "--allow-dirty-unrelated",
        action="store_true",
        help="allow an explicit --source-commit that differs from HEAD (unrelated pre-existing worktree files)",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    head = _git_head(repo_root)
    if args.source_commit is None:
        if head is None:
            print("error: --source-commit not supplied and git HEAD could not be read", file=sys.stderr)
            return 2
        source_commit = head
    elif args.source_commit != head and not args.allow_dirty_unrelated:
        print(
            f"error: --source-commit {args.source_commit} does not match git HEAD {head}; "
            "pass --allow-dirty-unrelated only for unrelated pre-existing worktree files",
            file=sys.stderr,
        )
        return 2
    else:
        source_commit = args.source_commit

    if args.out.exists():
        print(f"error: refusing to overwrite existing report: {args.out}", file=sys.stderr)
        return 2

    try:
        suite = json.loads(args.suite.read_text(encoding="utf-8"))
        audit = json.loads(args.audit.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: could not read suite/audit JSON: {exc}", file=sys.stderr)
        return 1
    if not isinstance(suite, Mapping) or not isinstance(audit, Mapping):
        print("error: suite and audit JSON must both be objects", file=sys.stderr)
        return 1

    try:
        models = _open_models(audit, args.tmp_root)
        report = run_pilot(
            audit=audit,
            suite=suite,
            models=models,
            source_commit=source_commit,
            cache_dir=args.tmp_root,
            suite_path=args.suite,
            audit_path=args.audit,
        )
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(json.dumps({
        "out": str(args.out),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "source_commit": source_commit,
        "row_count": report["metrics"]["row_count"],
        "pair_prediction_mae": report["metrics"]["pair_prediction"]["evaluation"]["metrics"]["mae"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
