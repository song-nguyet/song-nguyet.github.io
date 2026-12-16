#!/usr/bin/env python3
"""NTP frame v0.1 (`NTP/2`) dual-implementation conformance & live proxy integration runner.

Verifies:
  1. Pure-Python `neuralese_sdk.ntp2` reproduces the 52-byte `NTP.md` §8 test vector byte-for-byte.
  2. Negative test vectors: 1-bit tamper, NaN/Inf payload with valid tag, reserved flag bit,
     missing FLAG_MERA_16X, and reserved witness bit are all rejected.
  3. Live cross-implementation interop against `neuralese-cli serve-proxy 127.0.0.1:<port>`:
     - Rust packs -> Python verifies; Python packs -> Rust HTTP proxy verifies.
     - `/v2/ntp2-relay` (No-Cloud LAN Relay), `/api/embed` (Ollama-compatible SSPJ sanitizer),
       and `/v1/audit-log` (live ring-buffer telemetry).
  4. Saves a measured loopback benchmark record under `demo/results/` if `--record-demo` is set.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

HUB_ROOT = Path(__file__).resolve().parent.parent
SDK_PY = Path("/data/user/0/ai.antigem/files/home/projects/neuralese-sdk/python")
if SDK_PY.exists() and str(SDK_PY) not in sys.path:
    sys.path.insert(0, str(SDK_PY))

from neuralese_sdk.ntp2 import (  # noqa: E402
    DEFAULT_NTP2_KEY,
    Ntp2ProxyClient,
    keyed_mac64,
    ntp2_pack_holographic_frame,
    ntp2_verify_and_unpack,
)

SPEC_V01_HEX = (
    "4e545032021f400004000400b351093fc4205270ff033e37d9020000"
    "8135983fd95dbbbe193cfe3bccccf93a5edc6025d9b2f622"
)


def resign(mut_frame: bytearray, key: int = DEFAULT_NTP2_KEY) -> bytes:
    mut_frame[44:52] = struct.pack("<Q", keyed_mac64(bytes(mut_frame[:44]), key))
    return bytes(mut_frame)


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_unit_conformance() -> dict:
    thought = [math.cos(0.23 * i) for i in range(64)]
    py_frame = ntp2_pack_holographic_frame(thought, DEFAULT_NTP2_KEY)
    assert len(py_frame) == 52, f"Expected 52 bytes, got {len(py_frame)}"
    assert py_frame.hex() == SPEC_V01_HEX, f"Hex mismatch: {py_frame.hex()} != {SPEC_V01_HEX}"

    unp = ntp2_verify_and_unpack(py_frame, DEFAULT_NTP2_KEY)
    assert unp.boundary_dim == 64 and unp.bulk_ir_dim == 4
    assert unp.certified_10layer_mask == 0x03FF
    assert unp.chsh_x10000 == 14142
    assert unp.heyting_triples == 729

    # Negative conformance suite
    neg_cases = {}

    # N1: 1-bit payload tamper
    t1 = bytearray(py_frame)
    t1[31] ^= 0x01
    neg_cases["tamper_1bit"] = t1

    # N2: NaN payload float with valid MAC
    t2 = bytearray(py_frame)
    t2[28:32] = struct.pack("<f", float("nan"))
    neg_cases["nan_payload_signed"] = bytearray(resign(t2))

    # N3: +Inf payload float with valid MAC
    t3 = bytearray(py_frame)
    t3[32:36] = struct.pack("<f", float("inf"))
    neg_cases["inf_payload_signed"] = bytearray(resign(t3))

    # N4: Reserved flag bit 0x80 set with valid MAC
    t4 = bytearray(py_frame)
    t4[5] |= 0x80
    neg_cases["reserved_flag_signed"] = bytearray(resign(t4))

    # N5: Missing FLAG_MERA_16X (0x04) with valid MAC
    t5 = bytearray(py_frame)
    t5[5] &= ~0x04
    neg_cases["missing_mera_flag_signed"] = bytearray(resign(t5))

    # N6: Reserved witness bit (bit 10) set with valid MAC
    t6 = bytearray(py_frame)
    w = struct.unpack("<Q", bytes(t6[20:28]))[0] | (1 << 10)
    t6[20:28] = struct.pack("<Q", w)
    neg_cases["reserved_witness_signed"] = bytearray(resign(t6))

    for name, bad in neg_cases.items():
        try:
            ntp2_verify_and_unpack(bytes(bad), DEFAULT_NTP2_KEY)
            raise AssertionError(f"Python verifier failed to reject {name}")
        except ValueError:
            pass

    return {
        "spec_vector_exact_match": True,
        "spec_hex": SPEC_V01_HEX,
        "negative_vectors_rejected_python": list(neg_cases.keys()),
        "negative_frames_hex": {k: bytes(v).hex() for k, v in neg_cases.items()},
    }


def find_cli_binary() -> str | None:
    candidates = [
        Path.home() / ".local" / "bin" / "neuralese-cli",
        Path("/data/user/0/ai.antigem/files/home/projects/neuralese-sdk/target/release/neuralese-cli"),
    ]
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return str(c)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-demo", action="store_true", help="Write loopback JSON to demo/results/")
    args = parser.parse_args()

    report = run_unit_conformance()
    neg_hex = report.pop("negative_frames_hex")

    cli = find_cli_binary()
    if cli is None:
        report["rust_proxy_interop"] = "skipped (neuralese-cli binary not found)"
        print(json.dumps(report, indent=2))
        return 0

    port = pick_free_port()
    addr = f"127.0.0.1:{port}"
    proc = subprocess.Popen(
        [cli, "serve-proxy", addr],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        client = Ntp2ProxyClient(f"http://{addr}", timeout=5.0)
        for _ in range(30):
            try:
                h = client.health()
                if h.get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.05)
        else:
            raise RuntimeError("Timed out waiting for neuralese-cli serve-proxy")

        # 1. Rust packs -> Python verifies
        thought = [math.cos(0.23 * i) for i in range(64)]
        rust_packed = client.pack(thought)
        assert rust_packed["frame_hex"] == SPEC_V01_HEX
        py_verified = ntp2_verify_and_unpack(bytes.fromhex(rust_packed["frame_hex"]), DEFAULT_NTP2_KEY)
        assert py_verified.heyting_triples == 729

        # 2. Custom Python thought -> Python packs -> Rust verifies
        thought2 = [math.sin(0.19 * i + 0.4) for i in range(64)]
        py_frame2 = ntp2_pack_holographic_frame(thought2, DEFAULT_NTP2_KEY)
        rust_verified2 = client.verify_unpack(py_frame2.hex())
        assert rust_verified2["ntp2_verified"] is True

        # 3. Every negative vector must also be rejected (HTTP 400) by Rust HTTP proxy!
        rust_rejected = []
        for name, bad_hex in neg_hex.items():
            try:
                client.verify_unpack(bad_hex)
                raise AssertionError(f"Rust proxy failed to reject {name}")
            except Exception:
                rust_rejected.append(name)

        # 4. Ollama-compatible `/api/embed` drop-in SSPJ firewall + `/v2/ntp2-relay` + `/v1/audit-log`
        emb_resp = client.ollama_sanitized_embed("Two phones no cloud latent packet relay")
        assert emb_resp["sspj_firewall"]["sanitized"] is True
        fw_unp = ntp2_verify_and_unpack(
            bytes.fromhex(emb_resp["sspj_firewall"]["ntp2_frame_hex"]), DEFAULT_NTP2_KEY
        )
        assert fw_unp.certified_10layer_mask == 0x03FF

        relay_resp = client.relay_no_cloud("Two phones no cloud latent packet relay", py_frame2.hex())
        assert relay_resp["relay_ok"] is True

        audit = client.audit_log()
        assert audit["ntp2_rejected"] == len(neg_hex)
        assert audit["ollama_requests_intercepted"] >= 1

        report["rust_proxy_interop"] = {
            "passed": True,
            "rust_to_python_exact": True,
            "python_to_rust_exact": True,
            "negative_vectors_rejected_rust": rust_rejected,
            "ollama_dropin_sspj_verified": True,
            "audit_log_counters": {
                "total_requests": audit["total_requests"],
                "ntp2_packed": audit["ntp2_packed"],
                "ntp2_verified": audit["ntp2_verified"],
                "ntp2_rejected": audit["ntp2_rejected"],
                "ollama_requests_intercepted": audit["ollama_requests_intercepted"],
                "wire_bytes_saved": audit["wire_bytes_saved"],
            },
        }

        if args.record_demo:
            demo_script = HUB_ROOT / "demo" / "measure_ntp_roundtrip.py"
            out_json = subprocess.check_output(
                [sys.executable, str(demo_script), "--url", f"http://{addr}", "--iterations", "30"],
                text=True,
            )
            results_dir = HUB_ROOT / "demo" / "results"
            results_dir.mkdir(parents=True, exist_ok=True)
            out_file = results_dir / "2026-12-16-android-aarch64-loopback.json"
            out_file.write_text(out_json, encoding="utf-8")
            report["demo_loopback_recorded"] = str(out_file.relative_to(HUB_ROOT))
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
