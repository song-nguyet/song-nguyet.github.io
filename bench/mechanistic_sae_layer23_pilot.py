#!/usr/bin/env python3
"""U7 Qwen layer-23 SAE-baseline pilot (development-only, v11).

Second-layer follow-up to the layer-18 SAE baseline (v9/v10): runs the same Qwen2.5-0.5B top-k
SAE-baseline protocol at boundary 23 (residual before the final transformer layer 24), where
v3/v4 reported full patch +0.5036 / probe +0.4130. Dictionary 896 (1x hidden), top-k 16, 200
Adam epochs on the 384 train token residuals, top-16 selected SAE features patched individually.

Development-only; no feature interpretation, circuit/mechanistic claim, hidden split, or
confirmatory claim, and no CLAIMS.md or Baseline 2026 change.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import mechanistic_sae_pilot as msp
    from .causal_relay_stats import write_strict_json
except ImportError:  # executed as a script
    import mechanistic_sae_pilot as msp  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore

SPLIT_ID = "u7-mechanistic-sae-qwen-l23-v11"
DEFAULT_LAYERS: Tuple[int, ...] = (23,)
DEFAULT_SAE_DICT_SIZE = 896
DEFAULT_SAE_TOP_K = 16
DEFAULT_SAE_EPOCHS = 200
DEFAULT_SAE_LR = 1e-3
DEFAULT_SAE_TOP_FEATURES = 16


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = (7,),
    backend: Any = None,
    layers: Sequence[int] = DEFAULT_LAYERS,
    train_facts: Optional[Sequence[Tuple[str, str]]] = None,
    test_facts: Optional[Sequence[Tuple[str, str]]] = None,
    sae_dict_size: int = DEFAULT_SAE_DICT_SIZE,
    sae_top_k: int = DEFAULT_SAE_TOP_K,
    sae_epochs: int = DEFAULT_SAE_EPOCHS,
    sae_lr: float = DEFAULT_SAE_LR,
    sae_top_features: int = DEFAULT_SAE_TOP_FEATURES,
    artifacts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    return msp.run_pilot(
        source_commit=source_commit,
        model_manifest=model_manifest,
        seeds=seeds,
        backend=backend,
        layers=layers,
        train_facts=train_facts,
        test_facts=test_facts,
        sae_dict_size=sae_dict_size,
        sae_top_k=sae_top_k,
        sae_epochs=sae_epochs,
        sae_lr=sae_lr,
        sae_top_features=sae_top_features,
        artifacts=list(artifacts)
        if artifacts is not None
        else [
            "bench/mechanistic_sae_layer23_pilot.py",
            "bench/results/wave5_u7_mechanistic_sae_qwen_l23_v11.json",
            "bench/MECHANISTIC_PROBE_PILOT_V11.md",
        ],
        split_id=SPLIT_ID,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--sae-dict-size", type=int, default=DEFAULT_SAE_DICT_SIZE)
    parser.add_argument("--sae-top-k", type=int, default=DEFAULT_SAE_TOP_K)
    parser.add_argument("--sae-epochs", type=int, default=DEFAULT_SAE_EPOCHS)
    parser.add_argument("--sae-top-features", type=int, default=DEFAULT_SAE_TOP_FEATURES)
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        seeds=args.seeds,
        sae_dict_size=args.sae_dict_size,
        sae_top_k=args.sae_top_k,
        sae_epochs=args.sae_epochs,
        sae_top_features=args.sae_top_features,
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": report["metrics"]["row_count"],
        "reference": report["metrics"]["reference"],
        "summary_by_layer": report["metrics"]["summary_by_layer"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
