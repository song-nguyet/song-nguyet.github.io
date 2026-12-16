#!/usr/bin/env python3
"""Measure NTP/2 pack/verify latency against a neuralese-sdk HTTP proxy.

This is the two-phone demo measurement tool. Run it on phone B (or a laptop)
pointing at phone A's LAN address:

    python3 measure_ntp_roundtrip.py --url http://192.168.43.1:17890

The proxy is started on phone A with:

    ./neuralese-cli serve-proxy 0.0.0.0:17890

It uses only the Python standard library, so it runs in Termux without pip.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import urllib.request


def post(url: str, payload: dict, timeout: float = 10.0) -> tuple[float, dict]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return (time.perf_counter() - start) * 1000.0, body


def summarize(values: list[float]) -> dict:
    ordered = sorted(values)
    p95_index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * 0.95) - 1))
    return {
        "n": len(values),
        "p50_ms": round(statistics.median(values), 3),
        "p95_ms": round(ordered[p95_index], 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:17890", help="proxy base URL")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()
    base = args.url.rstrip("/")

    health = json.loads(urllib.request.urlopen(base + "/health", timeout=args.timeout).read())
    thought = [math.cos(i * 0.23) for i in range(64)]

    for _ in range(args.warmup):
        post(base + "/v2/ntp2-pack", {"thought": thought}, args.timeout)

    pack_ms: list[float] = []
    frame_hex = ""
    for _ in range(args.iterations):
        elapsed, body = post(base + "/v2/ntp2-pack", {"thought": thought}, args.timeout)
        pack_ms.append(elapsed)
        frame_hex = body["frame_hex"]

    verify_ms: list[float] = []
    verified = None
    for _ in range(args.iterations):
        elapsed, verified = post(base + "/v2/ntp2-verify-unpack", {"frame_hex": frame_hex}, args.timeout)
        verify_ms.append(elapsed)

    result = {
        "url": base,
        "health": health,
        "wire_bytes": 52,
        "raw_bytes": 256,
        "wire_reduction_x": round(256 / 52, 2),
        "pack": summarize(pack_ms),
        "verify": summarize(verify_ms),
        "verified": {
            key: verified.get(key)
            for key in (
                "ntp2_verified",
                "boundary_dim",
                "bulk_ir_dim",
                "certified_10layer_mask",
                "post_lindblad_chsh",
                "heyting_triples",
            )
        },
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
