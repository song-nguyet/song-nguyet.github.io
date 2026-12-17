#!/usr/bin/env python3
"""Measure NTP pack/verify latency against a neuralese-sdk HTTP proxy.

This is the two-phone demo measurement tool. Run it on phone B (or a laptop)
pointing at phone A's LAN address:

    python3 measure_ntp_roundtrip.py --url http://192.168.43.1:17890

The proxy is started on phone A with:

    ./neuralese-cli serve-proxy 0.0.0.0:17890

Use --version 0.2 or --version 0.3 to measure the 76-byte HMAC or AEAD frames
(for those versions every frame is packed and then verified exactly once, so
the receiver's anti-replay window accepts it). Default is 0.1 (52 bytes).
It uses only the Python standard library, so it runs in Termux without pip.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import urllib.request

VERSIONS = {
    "0.1": {
        "label": "v0.1",
        "wire_bytes": 52,
        "pack_path": "/v2/ntp2-pack",
        "verify_path": "/v2/ntp2-verify-unpack",
        "verified_key": "ntp2_verified",
        "verified_fields": (
            "ntp2_verified",
            "boundary_dim",
            "bulk_ir_dim",
            "certified_10layer_mask",
            "post_lindblad_chsh",
            "heyting_triples",
        ),
    },
    "0.2": {
        "label": "v0.2",
        "wire_bytes": 76,
        "pack_path": "/v2/ntp02-pack",
        "verify_path": "/v2/ntp02-verify-unpack",
        "verified_key": "ntp02_verified",
        "verified_fields": (
            "ntp02_verified",
            "kid",
            "seq_nonce",
            "basis_id",
            "phase_commit",
            "certified_10layer_mask",
            "bulk_ir_state",
        ),
    },
    "0.3": {
        "label": "v0.3",
        "wire_bytes": 76,
        "pack_path": "/v2/ntp03-pack",
        "verify_path": "/v2/ntp03-verify-unpack",
        "verified_key": "ntp03_verified",
        "verified_fields": (
            "ntp03_verified",
            "kid",
            "seq_nonce",
            "basis_id",
            "bulk_ir_state",
        ),
    },
}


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
    parser.add_argument("--version", choices=sorted(VERSIONS), default="0.1", help="NTP frame version")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()
    base = args.url.rstrip("/")
    spec = VERSIONS[args.version]

    health = json.loads(urllib.request.urlopen(base + "/health", timeout=args.timeout).read())
    thought = [math.cos(i * 0.23) for i in range(64)]

    def pack_and_verify() -> tuple[float, float, dict]:
        pack_elapsed, packed = post(base + spec["pack_path"], {"thought": thought}, args.timeout)
        frame_hex = packed["frame_hex"]
        verify_elapsed, verified_body = post(
            base + spec["verify_path"], {"frame_hex": frame_hex}, args.timeout
        )
        return pack_elapsed, verify_elapsed, verified_body

    for _ in range(args.warmup):
        pack_and_verify()

    pack_ms: list[float] = []
    verify_ms: list[float] = []
    verified: dict = {}
    for _ in range(args.iterations):
        pack_elapsed, verify_elapsed, verified = pack_and_verify()
        if not verified.get(spec["verified_key"]):
            raise SystemExit(f"verification failed: {verified}")
        pack_ms.append(pack_elapsed)
        verify_ms.append(verify_elapsed)

    result = {
        "url": base,
        "frame_version": spec["label"],
        "health": health,
        "wire_bytes": spec["wire_bytes"],
        "raw_bytes": 256,
        "wire_reduction_x": round(256 / spec["wire_bytes"], 2),
        "pack": summarize(pack_ms),
        "verify": summarize(verify_ms),
        "verified": {key: verified.get(key) for key in spec["verified_fields"]},
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
