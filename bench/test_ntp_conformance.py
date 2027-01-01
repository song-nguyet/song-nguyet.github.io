#!/usr/bin/env python3
"""Dual-implementation conformance & live proxy integration runner for NTP Frame v0.1 (`52B`),
v0.2 (`76B`, RFC 2104 `HMAC-SHA-256-128` + `kid` + `basis_id` + anti-replay `seq_nonce`) and
v0.3 (`76B`, RFC 8439 `ChaCha20-Poly1305` AEAD + RFC 5869 `HKDF-SHA-256` + anti-replay).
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

def _sibling_repo(env_var: str, name: str, url: str) -> Path:
    raw = os.environ.get(env_var)
    repo = Path(raw).expanduser().resolve() if raw else Path(__file__).resolve().parents[2] / name
    if not repo.is_dir():
        raise FileNotFoundError(
            f"Missing sibling repo '{name}' at {repo}. "
            f"Clone {url} or set {env_var}=/path/to/{name}."
        )
    return repo

SDK_REPO = _sibling_repo("NEURALESE_SDK_DIR", "neuralese-sdk", "https://github.com/song-nguyet/neuralese-sdk.git")
SDK_PY = SDK_REPO / "python"
if SDK_PY.exists() and str(SDK_PY) not in sys.path:
    sys.path.insert(0, str(SDK_PY))

from neuralese_sdk.ntp02 import (  # noqa: E402
    DEFAULT_BASIS_DESCRIPTOR,
    DEFAULT_NTP02_KEY32,
    DEFAULT_NTP02_KEY_ID,
    Ntp02ReplayWindow,
    compute_basis_id,
    hmac_sha256_128,
    ntp02_pack_frame,
    ntp02_verify_and_unpack,
)
from neuralese_sdk.ntp03 import (  # noqa: E402
    DEFAULT_NTP03_IKM32,
    DEFAULT_NTP03_KEY_ID,
    chacha20_poly1305_seal,
    derive_ntp03_subkeys,
    make_ntp03_nonce,
    ntp03_pack_frame,
    ntp03_verify_and_unpack,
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
SPEC_V03_SEQ1_HEX = (
    "4e545032041f0100400004000100000000000000b60c95c8695b2746"
    "e08bdbdb8aa15434ff033e37d902000051d34aae74101de7740e2ab8"
    "f62e52356fc3bf54cf1026f694cf410e8ee313a0"
)


def resign_v01(mut_frame: bytearray, key: int = DEFAULT_NTP2_KEY) -> bytes:
    mut_frame[44:52] = struct.pack("<Q", keyed_mac64(bytes(mut_frame[:44]), key))
    return bytes(mut_frame)


def resign_v02(mut_frame: bytearray, key: bytes = DEFAULT_NTP02_KEY32) -> bytes:
    mut_frame[60:76] = hmac_sha256_128(key, bytes(mut_frame[:60]))
    return bytes(mut_frame)


def craft_v03(
    *,
    flags: int = 0x1F,
    kid: int = DEFAULT_NTP03_KEY_ID,
    seq_nonce: int = 1,
    basis_descriptor: bytes = DEFAULT_BASIS_DESCRIPTOR,
    witness: int = 0x03FF | (14142 << 16) | (729 << 32),
    phase_commit: int = 0x3454A18ADBDB8BE0,
    payload: bytes | None = None,
) -> bytes:
    """Build a correctly AEAD-sealed v0.3 frame for semantic negative tests."""
    basis_id = compute_basis_id(basis_descriptor)
    keys = derive_ntp03_subkeys(DEFAULT_NTP03_IKM32, kid, basis_id)
    if payload is None:
        payload = struct.pack("<4f", 1.189133, -0.365950, 0.007759, 0.001906)
    aad = struct.pack(
        "<4sBBHHHQQQQ",
        b"NTP2", 0x04, flags, kid, 64, 4, seq_nonce, basis_id, phase_commit, witness,
    )
    ct, tag = chacha20_poly1305_seal(
        keys.aead_key, make_ntp03_nonce(keys.nonce_iv, seq_nonce), aad, payload
    )
    return aad + ct + tag


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_unit_conformance() -> tuple[dict, dict, dict, dict]:
    thought = [math.cos(0.23 * i) for i in range(64)]

    # 1. NTP Frame v0.1 (52 bytes)
    py_v01 = ntp2_pack_holographic_frame(thought, DEFAULT_NTP2_KEY)
    assert len(py_v01) == 52 and py_v01.hex() == SPEC_V01_HEX
    unp01 = ntp2_verify_and_unpack(py_v01, DEFAULT_NTP2_KEY)
    mask01 = getattr(unp01, "certified_10layer_mask", getattr(unp01, "claimed_10layer_mask", None))
    assert mask01 == 0x03FF and unp01.heyting_triples == 729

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

    # 3. NTP Frame v0.3 (76 bytes, ChaCha20-Poly1305 AEAD + HKDF-SHA-256)
    py_v03 = ntp03_pack_frame(thought, DEFAULT_NTP03_IKM32, DEFAULT_NTP03_KEY_ID, 1, DEFAULT_BASIS_DESCRIPTOR)
    assert len(py_v03) == 76 and py_v03.hex() == SPEC_V03_SEQ1_HEX
    assert py_v03[44:60] != py_v02[44:60], "v0.3 payload must be encrypted on the wire"
    rw3 = Ntp02ReplayWindow()
    unp03 = ntp03_verify_and_unpack(
        py_v03, DEFAULT_NTP03_KEY_ID, DEFAULT_NTP03_IKM32, DEFAULT_BASIS_DESCRIPTOR, rw3
    )
    assert unp03.kid == 1 and unp03.seq_nonce == 1 and len(unp03.bulk_ir_state) == 4
    assert struct.pack("<4f", *unp03.bulk_ir_state) == py_v02[44:60]

    # Replay check
    try:
        ntp03_verify_and_unpack(
            py_v03, DEFAULT_NTP03_KEY_ID, DEFAULT_NTP03_IKM32, DEFAULT_BASIS_DESCRIPTOR, rw3
        )
        raise AssertionError("v0.3 Python failed to reject replay")
    except ValueError as exc:
        assert "replay" in str(exc)

    neg_v03 = {}
    h1 = bytearray(py_v03); h1[30] ^= 0x01; neg_v03["tamper_header_1bit"] = bytes(h1)
    c1 = bytearray(py_v03); c1[45] ^= 0x01; neg_v03["tamper_ciphertext_1bit"] = bytes(c1)
    g1 = bytearray(py_v03); g1[70] ^= 0x01; neg_v03["tamper_tag_1bit"] = bytes(g1)
    neg_v03["wrong_kid_signed"] = ntp03_pack_frame(thought, DEFAULT_NTP03_IKM32, 99, 11, DEFAULT_BASIS_DESCRIPTOR)
    neg_v03["wrong_basis_signed"] = ntp03_pack_frame(
        thought, DEFAULT_NTP03_IKM32, DEFAULT_NTP03_KEY_ID, 12, b"wrong-basis-descriptor"
    )
    neg_v03["zero_seq_signed"] = craft_v03(seq_nonce=0)
    neg_v03["reserved_flag_signed"] = craft_v03(flags=0x1F | 0x80, seq_nonce=13)
    neg_v03["missing_mera_flag_signed"] = craft_v03(flags=0x1F & ~0x04, seq_nonce=14)
    neg_v03["reserved_witness_signed"] = craft_v03(
        witness=0x03FF | (14142 << 16) | (729 << 32) | (1 << 10), seq_nonce=15
    )
    neg_v03["nan_payload_signed"] = craft_v03(
        seq_nonce=16, payload=struct.pack("<4f", float("nan"), 0.0, 0.0, 0.0)
    )
    neg_v03["inf_payload_signed"] = craft_v03(
        seq_nonce=17, payload=struct.pack("<4f", float("inf"), 0.0, 0.0, 0.0)
    )
    neg_v03["chsh_policy_violation_signed"] = craft_v03(
        witness=0x03FF | (20001 << 16) | (729 << 32), seq_nonce=18
    )

    for name, bad in neg_v03.items():
        try:
            ntp03_verify_and_unpack(
                bad, DEFAULT_NTP03_KEY_ID, DEFAULT_NTP03_IKM32, DEFAULT_BASIS_DESCRIPTOR, None
            )
            raise AssertionError(f"v0.3 Python failed to reject {name}")
        except ValueError:
            pass

    return (
        {
            "v01_spec_52b_exact": True,
            "v02_spec_76b_hmac_sha256_exact": True,
            "v03_spec_76b_chacha20_poly1305_hkdf_exact": True,
            "v03_payload_encrypted_on_wire": True,
            "v01_negative_vectors_rejected_python": list(neg_v01.keys()),
            "v02_negative_vectors_rejected_python": ["replay_duplicate_seq1", *neg_v02.keys()],
            "v03_negative_vectors_rejected_python": ["replay_duplicate_seq1", *neg_v03.keys()],
        },
        {k: v.hex() for k, v in neg_v01.items()},
        {k: v.hex() for k, v in neg_v02.items()},
        {k: v.hex() for k, v in neg_v03.items()},
    )


def find_cli_binary() -> str | None:
    for c in (
        Path.home() / ".local" / "bin" / "neuralese-cli",
        SDK_REPO / "target" / "release" / "neuralese-cli",
    ):
        if c.exists() and os.access(c, os.X_OK):
            return str(c)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-demo", action="store_true")
    args = parser.parse_args()

    report, neg01_hex, neg02_hex, neg03_hex = run_unit_conformance()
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

        # v0.3 live HTTP interop: Rust seals seq=1 -> matches SPEC_V03_SEQ1_HEX -> decrypts once -> replay rejected
        r03 = client._post("/v2/ntp03-pack", {"seq_nonce": 1, "thought": thought})
        assert r03["ntp03_wire_bytes"] == 76 and r03["frame_hex"] == SPEC_V03_SEQ1_HEX
        v_ok3 = client._post("/v2/ntp03-verify-unpack", {"frame_hex": r03["frame_hex"]})
        assert v_ok3["ntp03_verified"] is True and v_ok3["kid"] == 1 and v_ok3["seq_nonce"] == 1
        assert len(v_ok3["bulk_ir_state"]) == 4

        replay_caught3 = False
        try:
            client._post("/v2/ntp03-verify-unpack", {"frame_hex": r03["frame_hex"]})
        except Exception:
            replay_caught3 = True
        assert replay_caught3, "Rust HTTP proxy failed to reject replayed NTP v0.3 packet!"

        py_v03_seq2 = ntp03_pack_frame(
            [math.sin(0.17 * i) for i in range(64)],
            DEFAULT_NTP03_IKM32,
            DEFAULT_NTP03_KEY_ID,
            2,
            DEFAULT_BASIS_DESCRIPTOR,
        )
        v_ok3b = client._post("/v2/ntp03-verify-unpack", {"frame_hex": py_v03_seq2.hex()})
        assert v_ok3b["ntp03_verified"] is True and v_ok3b["seq_nonce"] == 2

        rust_rej_v01, rust_rej_v02 = [], ["replay_duplicate_seq1"]
        for name, bhex in neg01_hex.items():
            accepted = False
            try:
                client.verify_unpack(bhex)
                accepted = True
            except Exception:
                pass
            if accepted:
                raise AssertionError(f"Rust v0.1 accepted {name}")
            rust_rej_v01.append(name)

        for name, bhex in neg02_hex.items():
            accepted = False
            try:
                client._post("/v2/ntp02-verify-unpack", {"frame_hex": bhex})
                accepted = True
            except Exception:
                pass
            if accepted:
                raise AssertionError(f"Rust v0.2 accepted {name}")
            rust_rej_v02.append(name)

        rust_rej_v03 = ["replay_duplicate_seq1"]
        for name, bhex in neg03_hex.items():
            accepted = False
            try:
                client._post("/v2/ntp03-verify-unpack", {"frame_hex": bhex})
                accepted = True
            except Exception:
                pass
            if accepted:
                raise AssertionError(f"Rust v0.3 accepted {name}")
            rust_rej_v03.append(name)

        emb_resp = client.ollama_sanitized_embed("Two phones no cloud latent packet relay")
        assert emb_resp["sspj_firewall"]["sanitized"] is True

        audit = client.audit_log()
        report["rust_proxy_interop"] = {
            "passed": True,
            "v01_rust_python_exact": True,
            "v02_hmac_sha256_rust_python_exact": True,
            "v02_stateful_http_replay_rejected": True,
            "v03_aead_hkdf_rust_python_exact": True,
            "v03_stateful_http_replay_rejected": True,
            "v01_negative_vectors_rejected_rust": rust_rej_v01,
            "v02_negative_vectors_rejected_rust": rust_rej_v02,
            "v03_negative_vectors_rejected_rust": rust_rej_v03,
            "audit_total_rejected": audit["ntp2_rejected"],
        }
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
