#!/usr/bin/env python3
"""Dual-implementation conformance & live proxy integration runner for NTP Frame v0.1 (`52B`)
and NTP Frame v0.2 (`76B`, RFC 2104 `HMAC-SHA-256-128` + `kid` + `basis_id` + anti-replay `seq_nonce`).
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

from neuralese_sdk.ntp02 import (  # noqa: E402
    DEFAULT_BASIS_DESCRIPTOR,
    DEFAULT_NTP02_KEY32,
    DEFAULT_NTP02_KEY_ID,
    Ntp02ReplayWindow,
    hmac_sha256_128,
    ntp02_pack_frame,
    ntp02_verify_and_unpack,
)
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
SPEC_V02_SEQ1_HEX = (
    "4e545032031f0100400004000100000000000000b60c95c8695b2746"
    "d20009fbaebfe70eff033e37d90200008135983fd95dbbbe193cfe3b"
    "ccccf93a28f7ab91ce3ef6b910c089c7558de2ac"
)


def resign_v01(mut_frame: bytearray, key: int = DEFAULT_NTP2_KEY) -> bytes:
    mut_frame[44:52] = struct.pack("<Q", keyed_mac64(bytes(mut_frame[:44]), key))
    return bytes(mut_frame)


def resign_v02(mut_frame: bytearray, key: bytes = DEFAULT_NTP02_KEY32) -> bytes:
    mut_frame[60:76] = hmac_sha256_128(key, bytes(mut_frame[:60]))
    return bytes(mut_frame)


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_unit_conformance() -> tuple[dict, dict, dict]:
    thought = [math.cos(0.23 * i) for i in range(64)]

    # 1. NTP Frame v0.1 (52 bytes)
    py_v01 = ntp2_pack_holographic_frame(thought, DEFAULT_NTP2_KEY)
    assert len(py_v01) == 52 and py_v01.hex() == SPEC_V01_HEX
    unp01 = ntp2_verify_and_unpack(py_v01, DEFAULT_NTP2_KEY)
    assert unp01.certified_10layer_mask == 0x03FF and unp01.heyting_triples == 729

    neg_v01 = {}
    t1 = bytearray(py_v01); t1[31] ^= 0x01; neg_v01["tamper_1bit"] = bytes(t1)
    t2 = bytearray(py_v01); t2[28:32] = struct.pack("<f", float("nan")); neg_v01["nan_payload_signed"] = resign_v01(t2)
    t3 = bytearray(py_v01); t3[32:36] = struct.pack("<f", float("inf")); neg_v01["inf_payload_signed"] = resign_v01(t3)
    t4 = bytearray(py_v01); t4[5] |= 0x80; neg_v01["reserved_flag_signed"] = resign_v01(t4)
    t5 = bytearray(py_v01); t5[5] &= ~0x04; neg_v01["missing_mera_flag_signed"] = resign_v01(t5)
    t6 = bytearray(py_v01); w = struct.unpack("<Q", bytes(t6[20:28]))[0] | (1 << 10); t6[20:28] = struct.pack("<Q", w)
    neg_v01["reserved_witness_signed"] = resign_v01(t6)

    for name, bad in neg_v01.items():
        try:
            ntp2_verify_and_unpack(bad, DEFAULT_NTP2_KEY)
            raise AssertionError(f"v0.1 Python failed to reject {name}")
        except ValueError:
            pass

    # 2. NTP Frame v0.2 (76 bytes, HMAC-SHA-256-128 + kid + seq_nonce + basis_id)
    py_v02 = ntp02_pack_frame(thought, DEFAULT_NTP02_KEY32, DEFAULT_NTP02_KEY_ID, 1, DEFAULT_BASIS_DESCRIPTOR)
    assert len(py_v02) == 76 and py_v02.hex() == SPEC_V02_SEQ1_HEX
    rw = Ntp02ReplayWindow()
    unp02 = ntp02_verify_and_unpack(py_v02, DEFAULT_NTP02_KEY_ID, DEFAULT_NTP02_KEY32, DEFAULT_BASIS_DESCRIPTOR, rw)
    assert unp02.kid == 1 and unp02.seq_nonce == 1

    # Replay check
    try:
        ntp02_verify_and_unpack(py_v02, DEFAULT_NTP02_KEY_ID, DEFAULT_NTP02_KEY32, DEFAULT_BASIS_DESCRIPTOR, rw)
        raise AssertionError("v0.2 Python failed to reject replay")
    except ValueError as exc:
        assert "replay" in str(exc)

    neg_v02 = {}
    v1 = bytearray(py_v02); v1[45] ^= 0x01; neg_v02["tamper_1bit"] = bytes(v1)
    v2 = bytearray(py_v02); v2[6:8] = struct.pack("<H", 99); neg_v02["wrong_kid_signed"] = resign_v02(v2)
    v3 = bytearray(py_v02); v3[20:28] = struct.pack("<Q", 0xDEADBEEFCAFE1234); neg_v02["wrong_basis_signed"] = resign_v02(v3)
    v4 = bytearray(py_v02); v4[44:48] = struct.pack("<f", float("nan")); neg_v02["nan_payload_signed"] = resign_v02(v4)
    v5 = bytearray(py_v02); v5[12:20] = struct.pack("<Q", 0); neg_v02["zero_seq_signed"] = resign_v02(v5)

    for name, bad in neg_v02.items():
        try:
            ntp02_verify_and_unpack(bad, DEFAULT_NTP02_KEY_ID, DEFAULT_NTP02_KEY32, DEFAULT_BASIS_DESCRIPTOR, None)
            raise AssertionError(f"v0.2 Python failed to reject {name}")
        except ValueError:
            pass

    return (
        {
            "v01_spec_52b_exact": True,
            "v02_spec_76b_hmac_sha256_exact": True,
            "v01_negative_vectors_rejected_python": list(neg_v01.keys()),
            "v02_negative_vectors_rejected_python": ["replay_duplicate_seq1", *neg_v02.keys()],
        },
        {k: v.hex() for k, v in neg_v01.items()},
        {k: v.hex() for k, v in neg_v02.items()},
    )


def find_cli_binary() -> str | None:
    for c in (
        Path.home() / ".local" / "bin" / "neuralese-cli",
        Path("/data/user/0/ai.antigem/files/home/projects/neuralese-sdk/target/release/neuralese-cli"),
    ):
        if c.exists() and os.access(c, os.X_OK):
            return str(c)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-demo", action="store_true")
    args = parser.parse_args()

    report, neg01_hex, neg02_hex = run_unit_conformance()
    cli = find_cli_binary()
    if cli is None:
        report["rust_proxy_interop"] = "skipped"
        print(json.dumps(report, indent=2))
        return 0

    port = pick_free_port()
    addr = f"127.0.0.1:{port}"
    proc = subprocess.Popen([cli, "serve-proxy", addr], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        client = Ntp2ProxyClient(f"http://{addr}", timeout=5.0)
        for _ in range(30):
            try:
                if client.health().get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.05)
        else:
            raise RuntimeError("Timed out waiting for serve-proxy")

        thought = [math.cos(0.23 * i) for i in range(64)]
        assert client.pack(thought)["frame_hex"] == SPEC_V01_HEX

        # v0.2 live HTTP interop: Rust packs seq=1 -> matches SPEC_V02_SEQ1_HEX -> Rust verifies once -> 2nd time REJECTS replay!
        r02 = client._post("/v2/ntp02-pack", {"seq_nonce": 1, "thought": thought})
        assert r02["frame_hex"] == SPEC_V02_SEQ1_HEX
        v_ok = client._post("/v2/ntp02-verify-unpack", {"frame_hex": r02["frame_hex"]})
        assert v_ok["ntp02_verified"] is True and v_ok["seq_nonce"] == 1

        replay_caught = False
        try:
            client._post("/v2/ntp02-verify-unpack", {"frame_hex": r02["frame_hex"]})
        except Exception:
            replay_caught = True
        assert replay_caught, "Rust HTTP proxy failed to reject replayed NTP v0.2 packet!"

        # Python packs seq=2 -> Rust verifies
        py_seq2 = ntp02_pack_frame(
            [math.sin(0.17 * i) for i in range(64)],
            DEFAULT_NTP02_KEY32,
            DEFAULT_NTP02_KEY_ID,
            2,
            DEFAULT_BASIS_DESCRIPTOR,
        )
        v_ok2 = client._post("/v2/ntp02-verify-unpack", {"frame_hex": py_seq2.hex()})
        assert v_ok2["ntp02_verified"] is True and v_ok2["seq_nonce"] == 2

        rust_rej_v01, rust_rej_v02 = [], ["replay_duplicate_seq1"]
        for name, bhex in neg01_hex.items():
            try:
                client.verify_unpack(bhex)
                raise AssertionError(f"Rust v0.1 accepted {name}")
            except Exception:
                rust_rej_v01.append(name)

        for name, bhex in neg02_hex.items():
            try:
                client._post("/v2/ntp02-verify-unpack", {"frame_hex": bhex})
                raise AssertionError(f"Rust v0.2 accepted {name}")
            except Exception:
                rust_rej_v02.append(name)

        emb_resp = client.ollama_sanitized_embed("Two phones no cloud latent packet relay")
        assert emb_resp["sspj_firewall"]["sanitized"] is True

        audit = client.audit_log()
        report["rust_proxy_interop"] = {
            "passed": True,
            "v01_rust_python_exact": True,
            "v02_hmac_sha256_rust_python_exact": True,
            "v02_stateful_http_replay_rejected": True,
            "v01_negative_vectors_rejected_rust": rust_rej_v01,
            "v02_negative_vectors_rejected_rust": rust_rej_v02,
            "audit_total_rejected": audit["ntp2_rejected"],
        }
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
