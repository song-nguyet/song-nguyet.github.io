#!/usr/bin/env python3
"""Development-only Qwen2.5-0.5B GGUF text_relay/no_sender pilot for DRAFT-BENCH-AGENT v2.

Starts a loopback llama-server for the CLI run and stops it cleanly in finally.
No latent-bus, SmolLM2, downloads, hidden split, or confirmatory claim.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

try:
    from . import agent_harness as ah
    from . import bench_agent_model_backend as mb
    from .big_bets.validate_result import validate_result
except ImportError:  # script mode
    import agent_harness as ah
    import bench_agent_model_backend as mb
    from big_bets.validate_result import validate_result

SPLIT = BENCH_DIR / "agent_dev_split_v2.json"
DEFAULT_OUT = BENCH_DIR / "results" / "bench_agent_model_text_baseline_v1.json"
DEFAULT_MODEL_PATH = Path.home() / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
DEFAULT_MODEL_MANIFEST = {
    "id": "Qwen/Qwen2.5-0.5B",
    "revision": "local-gguf-q4_k_m",
    "runtime": "llama-server",
    "quantization": "Q4_K_M",
    "file": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
}
DEVIATIONS = [
    "quantized_gguf_qwen25_05b_text_relay_no_sender_only",
    "single_family_cached_gguf_model",
]
MODES = ("text_relay", "no_sender")


def build_report(
    *,
    source_commit: str,
    split_path: Path = SPLIT,
    backend: Any = None,
    model_manifest: Mapping[str, Any] = DEFAULT_MODEL_MANIFEST,
    max_tokens: int = 160,
) -> dict:
    if backend is None:
        raise ValueError("backend is required; the CLI constructs the loopback model backend")
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    report = ah.evaluate_split(
        split,
        backend,
        modes=MODES,
        seeds=[0],
        source_commit=source_commit,
        model_manifest=dict(model_manifest),
        payload_budget_bytes=64,
        receiver_calls=1,
    )
    transport_errors = getattr(backend, "transport_errors", None)
    if transport_errors:
        raise RuntimeError(f"model transport failed during pilot: {transport_errors[0]}")
    report["deviations"] = list(DEVIATIONS)
    report["limits"] = (
        "Development-only Qwen2.5-0.5B GGUF Q4_K_M text_relay/no_sender baseline on the harder "
        "v2 dev split with greedy generation, one seed, and one cached family. This is not "
        "latent-bus or SmolLM2 evidence, not a hidden split, and no confirmatory claim; "
        f"max_tokens={int(max_tokens)}."
    )
    report["artifacts"] = [
        "bench/bench_agent_model_pilot.py",
        "bench/bench_agent_model_backend.py",
        "bench/agent_harness_v2.py",
        "bench/agent_dev_split_v2.json",
    ]
    errors = validate_result(report)
    if errors:
        raise ValueError(f"invalid model baseline report: {errors}")
    return report


def model_manifest_for(model_path: Path) -> dict:
    manifest = dict(DEFAULT_MODEL_MANIFEST)
    resolved = Path(model_path).expanduser().resolve()
    manifest["file"] = resolved.name
    manifest["path"] = str(resolved)
    return manifest


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--ctx", type=int, default=2048)
    args = parser.parse_args(argv)
    if not args.model.is_file():
        print(f"model file not found: {args.model}", file=sys.stderr)
        return 2
    port = args.port if args.port > 0 else _free_port()
    manifest = model_manifest_for(args.model)
    try:
        with mb.LlamaServerProcess(args.model, port, ctx=args.ctx, threads=args.threads) as server:
            client = mb.LlamaChatClient(server.base_url, model=args.model.name)
            backend = mb.ModelBackend(client, model_manifest=manifest, max_tokens=args.max_tokens)
            report = build_report(
                source_commit=args.source_commit,
                split_path=args.split,
                backend=backend,
                model_manifest=manifest,
                max_tokens=args.max_tokens,
            )
    except Exception as exc:
        print(f"model pilot failed: {exc}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(json.dumps({
        "out": str(args.out),
        "split_id": report["split"]["split_id"],
        "aggregate": report["metrics"]["aggregate"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
