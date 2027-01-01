#!/usr/bin/env python3
"""U7 Pythia-70M clean/corrupt readout feasibility pilot (development-only).

Third-family feasibility check for the U7 country-capital yes/no task: runs the pinned
EleutherAI/pythia-70m (GPT-NeoX, 6 layers, 512-D) pure-numpy engine and records the direct
final-token logit margin `logit(" yes") - logit(" no")` for clean true prompts versus
corrupt false prompts on the same 16 train / 12 held-out split as Qwen v2/SmolLM2 v2.

Development-only; no boundary patching/SAE baseline, no mechanistic/circuit claim, no hidden
split or confirmatory claim.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
try:
    from . import mechanistic_patching_pilot as mpp
    from . import mechanistic_patching_pilot_v2 as mpp2
    from .causal_relay_stats import write_strict_json
    from .memory_os_pilot import environment_snapshot
except ImportError:  # executed as a script
    import mechanistic_patching_pilot as mpp  # type: ignore
    import mechanistic_patching_pilot_v2 as mpp2  # type: ignore
    from causal_relay_stats import write_strict_json  # type: ignore
    from memory_os_pilot import environment_snapshot  # type: ignore

RESULT_ENVELOPE_SCHEMA = "neuralese-big-bet-result-v1"
_HEX40_RE = re.compile(r"^[0-9a-f]{7,40}$")
SPLIT_ID = "u7-pythia70m-readout-feasibility-v7"
SMOL_FACTS_TRAIN = tuple(mpp2.TRAIN_FACTS)
SMOL_FACTS_TEST = tuple(mpp2.TEST_FACTS)
TMP_ROOT = Path(os.environ.get("TMPDIR") or "/data/user/0/ai.antigem/files/usr/tmp")
DEFAULT_PYTHIA_DIR = TMP_ROOT / "pythia_70m"
PYTHIA_REVISION = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
PYTHIA_MODEL_SHA = "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15"
DEFAULT_MODEL_MANIFEST = [
    {
        "id": "EleutherAI/pythia-70m",
        "revision": PYTHIA_REVISION,
        "hidden_dim": 512,
        "layers": 6,
        "runtime": "pure-numpy-gpt-neox-fp32",
        "checkpoint_sha256": PYTHIA_MODEL_SHA,
        "note": "direct yes/no logit margin readout; no patching in this pilot",
    }
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_pythia_engine_class() -> Any:
    candidates = [
        TMP_ROOT / "gpt_neox_streaming.py",
        mpp._sibling_jko_path() / "python" / "gpt_neox_streaming.py",
    ]
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location(
                "gpt_neox_streaming", path
            )
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if hasattr(module, "Pythia70MEngine"):
                return module.Pythia70MEngine
    raise FileNotFoundError(
        "gpt_neox_streaming.py with Pythia70MEngine not found in TMPDIR or sibling repo"
    )


class PythiaReadoutBackend:
    """Pinned Pythia-70M direct logit-margin readout backend."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        self.model_dir = (
            Path(model_dir) if model_dir is not None else DEFAULT_PYTHIA_DIR
        )
        st_path = self.model_dir / "model.safetensors"
        tok_path = self.model_dir / "tokenizer.json"
        cfg_path = self.model_dir / "config.json"
        for path in (st_path, tok_path, cfg_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing Pythia-70M file: {path}")
        actual_sha = _sha256_file(st_path)
        if actual_sha != PYTHIA_MODEL_SHA:
            raise ValueError(
                f"Pythia-70M safetensors SHA mismatch: {actual_sha}"
            )
        jko_py = mpp._sibling_jko_path() / "python"
        if str(jko_py) not in sys.path:
            sys.path.insert(0, str(jko_py))
        from full_30layer_latent_cot_benchmark import ExactBPETokenizer  # type: ignore

        self.tokenizer = ExactBPETokenizer(str(tok_path))
        engine_cls = _load_pythia_engine_class()
        self.engine = engine_cls(self.model_dir)
        self.vocab_size = int(self.engine.vocab_size)
        self.hidden_size = int(self.engine.hidden_size)
        self.num_layers = int(self.engine.num_layers)

    def encode(self, text: str) -> List[int]:
        return list(self.tokenizer.encode(text))

    def forward_margin(
        self, text: str, yes_id: int, no_id: int
    ) -> Tuple[float, int]:
        ids = self.encode(text)
        if not ids:
            raise ValueError("text tokenized to zero tokens")
        _captures, logits = self.engine.forward(ids)
        margin = float(logits[int(yes_id)] - logits[int(no_id)])
        if not np.isfinite(margin):
            raise ValueError("non-finite logit margin")
        return margin, len(ids)


def _validate_backend(backend: Any) -> None:
    for name in ("encode", "forward_margin"):
        if not callable(getattr(backend, name, None)):
            raise ValueError("backend must provide encode and forward_margin")


def _validate_facts(
    train: Sequence[Tuple[str, str]], test: Sequence[Tuple[str, str]]
) -> None:
    if len(train) < 2 or len(test) < 2:
        raise ValueError("train_facts and test_facts must each contain at least 2 facts")
    train_countries = {str(c) for c, _ in train}
    test_countries = {str(c) for c, _ in test}
    if len(train_countries) != len(train) or len(test_countries) != len(test):
        raise ValueError("countries within a split must be unique")
    if train_countries & test_countries:
        raise ValueError("train and test countries must be disjoint")
    capitals = [str(k) for _, k in list(train) + list(test)]
    if len(set(capitals)) != len(capitals):
        raise ValueError("capital strings must be unique across the split")


def _eval_split(
    backend: Any,
    facts: Sequence[Tuple[str, str]],
    *,
    yes_id: int,
    no_id: int,
) -> Dict[str, Any]:
    pairs: List[Dict[str, Any]] = []
    clean_margins: List[float] = []
    corrupt_margins: List[float] = []
    gaps: List[float] = []
    lengths: List[int] = []
    pos = 0
    for i, (country, capital) in enumerate(facts):
        wrong_capital = facts[(i + 1) % len(facts)][1]
        if wrong_capital == capital:
            raise ValueError("corrupt capital equals clean capital")
        clean_margin, clean_len = backend.forward_margin(
            mpp.build_prompt(country, capital), yes_id, no_id
        )
        corrupt_margin, corrupt_len = backend.forward_margin(
            mpp.build_prompt(country, wrong_capital), yes_id, no_id
        )
        gap = float(clean_margin - corrupt_margin)
        clean_margins.append(float(clean_margin))
        corrupt_margins.append(float(corrupt_margin))
        gaps.append(gap)
        lengths.extend([int(clean_len), int(corrupt_len)])
        if gap > 0.0:
            pos += 1
        pairs.append({
            "pair_id": f"{country}->{capital}/vs-{wrong_capital}",
            "clean_margin": float(clean_margin),
            "corrupt_margin": float(corrupt_margin),
            "margin_gap": gap,
            "positive_gap": bool(gap > 0.0),
        })
    return {
        "n_pairs": len(facts),
        "clean_mean_margin": float(np.mean(clean_margins)),
        "corrupt_mean_margin": float(np.mean(corrupt_margins)),
        "mean_margin_gap": float(np.mean(gaps)),
        "positive_margin_pairs": pos,
        "pairs": pairs,
        "prompt_token_length_min": int(min(lengths)),
        "prompt_token_length_max": int(max(lengths)),
    }


def run_pilot(
    *,
    source_commit: str,
    model_manifest: Any = None,
    seeds: Sequence[int] = (7,),
    backend: Any = None,
    model_dir: Path | str | None = None,
    train_facts: Optional[Sequence[Tuple[str, str]]] = None,
    test_facts: Optional[Sequence[Tuple[str, str]]] = None,
    artifacts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if not isinstance(source_commit, str) or not _HEX40_RE.match(source_commit):
        raise ValueError("source_commit must be 7-40 char lowercase hex")
    if not seeds or any(
        isinstance(s, bool) or not isinstance(s, int) for s in seeds
    ):
        raise ValueError("seeds must be a non-empty list of ints")
    if model_manifest is not None and (
        not model_manifest or not isinstance(model_manifest, (dict, list))
    ):
        raise ValueError("model_manifest must be a non-empty object or list")
    train = tuple(SMOL_FACTS_TRAIN if train_facts is None else train_facts)
    test = tuple(SMOL_FACTS_TEST if test_facts is None else test_facts)
    _validate_facts(train, test)
    if backend is None:
        backend = PythiaReadoutBackend(model_dir=model_dir)
    _validate_backend(backend)
    t0 = time.perf_counter()
    yes_ids = list(backend.encode(" yes"))
    no_ids = list(backend.encode(" no"))
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise ValueError("target tokens ' yes' and ' no' must each tokenize to one token")
    yes_id, no_id = int(yes_ids[0]), int(no_ids[0])
    train_eval = _eval_split(backend, train, yes_id=yes_id, no_id=no_id)
    test_eval = _eval_split(backend, test, yes_id=yes_id, no_id=no_id)
    metrics = {
        "reference": {
            "clean_mean_margin": test_eval["clean_mean_margin"],
            "corrupt_mean_margin": test_eval["corrupt_mean_margin"],
            "mean_margin_gap": test_eval["mean_margin_gap"],
            "positive_margin_pairs": test_eval["positive_margin_pairs"],
            "n_pairs": test_eval["n_pairs"],
        },
        "train": train_eval,
        "test": test_eval,
        "target_token_ids": {"yes": yes_id, "no": no_id},
        "prompt_token_length_min": int(
            min(train_eval["prompt_token_length_min"], test_eval["prompt_token_length_min"])
        ),
        "prompt_token_length_max": int(
            max(train_eval["prompt_token_length_max"], test_eval["prompt_token_length_max"])
        ),
        "environment": environment_snapshot(),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    manifest = copy.deepcopy(
        DEFAULT_MODEL_MANIFEST if model_manifest is None else model_manifest
    )
    split_payload = {
        "split_id": SPLIT_ID,
        "prompt_template": mpp.PROMPT_TEMPLATE,
        "train_facts": [{"country": c, "capital": k} for c, k in train],
        "test_facts": [{"country": c, "capital": k} for c, k in test],
        "target_yes": " yes",
        "target_no": " no",
        "readout": "direct final-token logit(' yes') - logit(' no'); no boundary patching",
    }
    return mpp.build_result_envelope(
        metrics,
        source_commit=source_commit,
        model_manifest=manifest,
        seeds=seeds,
        artifacts=list(artifacts)
        if artifacts is not None
        else [
            "bench/mechanistic_pythia_readout_pilot.py",
            "bench/results/wave5_u7_mechanistic_pythia70m_readout_pilot_v7.json",
            "bench/MECHANISTIC_PROBE_PILOT_V7.md",
        ],
        split_payload=split_payload,
        uncertainties={
            "method": (
                "deterministic true/false country-capital prompts on pinned Pythia-70M; "
                "direct final-token logit margin; single seed, descriptive pilot without "
                "confidence intervals"
            ),
            "note": (
                "third model family clean/corrupt readout check only; variable prompt token "
                "lengths; no boundary patching or SAE baseline"
            ),
        },
        deviations=[],
        limits=(
            "Development-only U7 third-family readout feasibility pilot on Pythia-70M "
            "(GPT-NeoX 6 layers, 512-D): direct final-token logit margin on 16 train / 12 "
            "held-out country-capital facts, variable prompt token lengths; no boundary "
            "patching, no centroid probe, no SAE baseline, no mechanistic/circuit claim, no "
            "confidence interval, no hidden split, no confirmatory claim, and no CLAIMS.md or "
            "Baseline 2026 change."
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-result", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--model-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    report = run_pilot(
        source_commit=args.source_commit,
        seeds=args.seeds,
        model_dir=args.model_dir,
    )
    digest = write_strict_json(args.out_result, report)
    print(json.dumps({
        "out_result": str(args.out_result),
        "sha256": digest,
        "rows": 2,
        "reference": report["metrics"]["reference"],
        "train": {
            k: report["metrics"]["train"][k]
            for k in (
                "clean_mean_margin",
                "corrupt_mean_margin",
                "mean_margin_gap",
                "positive_margin_pairs",
            )
        },
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
