#!/usr/bin/env python3
"""Frozen NTP v0.1-v0.4 conformance vector corpus generator and checker.

Builds deterministic positive/negative frames from the published NTP specs and
the pure-Python reference implementation in the sibling `neuralese-sdk`, then
checks any corpus against a given SDK python path. Missing/unimportable SDK
paths fail loudly; there is no skip-as-pass path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SDK_PYTHON = REPO_ROOT.parent / "neuralese-sdk" / "python"

SCHEMA = "neuralese.ntp-conformance.v1"
SDK_REF = "9e7152227d3e9853cf91ab1bfdff01fe100ec78a"
REQUIRED_VERSIONS = ("v0.1", "v0.2", "v0.3", "v0.4")
SCHEMA_NOTES = {
    "level": (
        "Frame-level vectors omit `level` and carry a self-contained 52/76-byte "
        "`frame_hex` with `expected` accept/reject. Vectors with `level`: "
        "\"handshake\" carry no `frame_hex`; their handshake/confirm inputs are in "
        "`input` (keyed by `input.type`) and the handshake API must raise ValueError "
        "for the stored input."
    ),
    "stateful": (
        "Vectors with `stateful`: true are checked as sequences: v0.2/v0.3 replay "
        "and v0.4 replay_duplicate frames must first be accepted in a fresh "
        "window/session, then rejected as duplicates; v0.4 old_epoch_after_rotate "
        "is packed in epoch 0, the receiver rotates to epoch 1, then the frame is "
        "rejected."
    ),
}
SPEC_FILES = {
    "v01": "NTP.md",
    "v02": "NTP-v0.2.md",
    "v03": "NTP-v0.3.md",
    "v04": "NTP-v0.4.md",
}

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
SPEC_V04_SEQ1_HEX = (
    "4e545032051fa2c6400004000100000000000000b60c95c8695b2746"
    "0fc779dd4b4c73c0ff033e37d9020000ab36203f9f1cec6c3f3287d5"
    "6a5fc3989710b8b6339263278ffabeef6a58a32c"
)

# RFC 7748 §6.1 Alice/Bob scalars + NTP-v0.4.md §4 handshake inputs.
V04_CLIENT_PRIV = bytes.fromhex(
    "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a"
)
V04_SERVER_PRIV = bytes.fromhex(
    "5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb"
)
V04_CLIENT_NONCE = b"\x11" * 32
V04_SERVER_NONCE = b"\x22" * 32
V04_PSK = b"NTPv0.4-Bench-PSK"
V04_WRONG_PSK = b"NTPv0.4-Wrong-PSK"


def _load_sdk(sdk_python: Path) -> SimpleNamespace:
    sdk_dir = Path(sdk_python)
    if not sdk_dir.is_dir():
        raise FileNotFoundError(f"NTP SDK python path not found: {sdk_dir}")
    sdk_str = str(sdk_dir.resolve())
    if sdk_str not in sys.path:
        sys.path.insert(0, sdk_str)
    import importlib

    return SimpleNamespace(
        ntp2=importlib.import_module("neuralese_sdk.ntp2"),
        ntp02=importlib.import_module("neuralese_sdk.ntp02"),
        ntp03=importlib.import_module("neuralese_sdk.ntp03"),
        ntp04=importlib.import_module("neuralese_sdk.ntp04"),
        x25519=importlib.import_module("neuralese_sdk.x25519"),
    )


def _spec_hashes() -> dict:
    specs = {}
    for key, filename in SPEC_FILES.items():
        digest = hashlib.sha256((REPO_ROOT / filename).read_bytes()).hexdigest()
        specs[key] = {"file": filename, "sha256": digest}
    return specs


def _vector(
    version: str,
    kind: str,
    name: str,
    frame: bytes | None,
    category: str,
    notes: str,
    *,
    stateful: bool = False,
    level: str | None = None,
    input_data: dict | None = None,
) -> dict:
    vec = {
        "id": f"{version}-{kind}-{name}",
        "version": version,
        "kind": kind,
    }
    if frame is not None:
        vec["frame_hex"] = frame.hex()
    vec["expected"] = "accept" if kind == "positive" else "reject"
    vec["category"] = category
    vec["notes"] = notes
    if stateful:
        vec["stateful"] = True
    if level is not None:
        vec["level"] = level
    if input_data is not None:
        vec["input"] = input_data
    return vec


def _resign_v01(sdk: SimpleNamespace, mut_frame: bytearray) -> bytes:
    key = sdk.ntp2.DEFAULT_NTP2_KEY
    mut_frame[44:52] = struct.pack("<Q", sdk.ntp2.keyed_mac64(bytes(mut_frame[:44]), key))
    return bytes(mut_frame)


def _resign_v02(sdk: SimpleNamespace, mut_frame: bytearray) -> bytes:
    key = sdk.ntp02.DEFAULT_NTP02_KEY32
    mut_frame[60:76] = sdk.ntp02.hmac_sha256_128(key, bytes(mut_frame[:60]))
    return bytes(mut_frame)


def _craft_v03(
    sdk: SimpleNamespace,
    *,
    flags: int = 0x1F,
    kid: int = None,
    seq_nonce: int = 1,
    basis_descriptor: bytes = None,
    witness: int = 0x03FF | (14142 << 16) | (729 << 32),
    phase_commit: int = 0x3454A18ADBDB8BE0,
    payload: bytes | None = None,
) -> bytes:
    """Build a correctly AEAD-sealed v0.3 frame for semantic negative tests."""
    if kid is None:
        kid = sdk.ntp03.DEFAULT_NTP03_KEY_ID
    if basis_descriptor is None:
        basis_descriptor = sdk.ntp02.DEFAULT_BASIS_DESCRIPTOR
    basis_id = sdk.ntp02.compute_basis_id(basis_descriptor)
    keys = sdk.ntp03.derive_ntp03_subkeys(sdk.ntp03.DEFAULT_NTP03_IKM32, kid, basis_id)
    if payload is None:
        payload = struct.pack("<4f", 1.189133, -0.365950, 0.007759, 0.001906)
    aad = struct.pack(
        "<4sBBHHHQQQQ",
        b"NTP2", 0x04, flags, kid, 64, 4, seq_nonce, basis_id, phase_commit, witness,
    )
    ct, tag = sdk.ntp03.chacha20_poly1305_seal(
        keys.aead_key, sdk.ntp03.make_ntp03_nonce(keys.nonce_iv, seq_nonce), aad, payload
    )
    return aad + ct + tag


def _v04_sessions(
    sdk: SimpleNamespace,
    *,
    psk: bytes = V04_PSK,
    server_peer_pub: bytes | None = None,
):
    c_pub = sdk.x25519.x25519_public_key(V04_CLIENT_PRIV)
    s_pub = sdk.x25519.x25519_public_key(V04_SERVER_PRIV)
    basis = sdk.ntp02.DEFAULT_BASIS_DESCRIPTOR
    client, tr_c = sdk.ntp04.Ntp04Session.from_handshake(
        "client", V04_CLIENT_PRIV, s_pub, V04_CLIENT_NONCE, V04_SERVER_NONCE, basis, psk
    )
    server, tr_s = sdk.ntp04.Ntp04Session.from_handshake(
        "server",
        V04_SERVER_PRIV,
        c_pub if server_peer_pub is None else server_peer_pub,
        V04_CLIENT_NONCE,
        V04_SERVER_NONCE,
        basis,
        psk,
    )
    return client, server, tr_c, tr_s


def build_vector_corpus(sdk_python: Path = DEFAULT_SDK_PYTHON) -> dict:
    """Freeze the NTP v0.1-v0.4 conformance corpus from spec inputs."""
    sdk = _load_sdk(Path(sdk_python))
    thought = [math.cos(0.23 * i) for i in range(64)]
    vectors: list[dict] = []

    # v0.1 (52 bytes, keyed MAC64)
    py_v01 = sdk.ntp2.ntp2_pack_holographic_frame(thought, sdk.ntp2.DEFAULT_NTP2_KEY)
    if len(py_v01) != 52 or py_v01.hex() != SPEC_V01_HEX:
        raise RuntimeError("v0.1 reference frame does not match SPEC_V01_HEX")
    vectors.append(_vector(
        "v0.1", "positive", "spec_vector", py_v01, "spec_vector",
        "SPEC_V01_HEX: 52-byte v0.1 frame with valid keyed MAC64 and attestation.",
    ))
    t1 = bytearray(py_v01); t1[31] ^= 0x01
    vectors.append(_vector(
        "v0.1", "negative", "tamper_1bit", bytes(t1), "tamper",
        "One-bit payload flip without re-signing must fail MAC64 verification.",
    ))
    t2 = bytearray(py_v01); t2[28:32] = struct.pack("<f", float("nan"))
    vectors.append(_vector(
        "v0.1", "negative", "nan_payload_signed", _resign_v01(sdk, t2), "payload_validation",
        "Correctly signed frame carrying a NaN payload float must be rejected.",
    ))
    t3 = bytearray(py_v01); t3[32:36] = struct.pack("<f", float("inf"))
    vectors.append(_vector(
        "v0.1", "negative", "inf_payload_signed", _resign_v01(sdk, t3), "payload_validation",
        "Correctly signed frame carrying an infinite payload float must be rejected.",
    ))
    t4 = bytearray(py_v01); t4[5] |= 0x80
    vectors.append(_vector(
        "v0.1", "negative", "reserved_flag_signed", _resign_v01(sdk, t4), "flags",
        "Correctly signed frame with a reserved flag bit set must be rejected.",
    ))
    t5 = bytearray(py_v01); t5[5] &= ~0x04
    vectors.append(_vector(
        "v0.1", "negative", "missing_mera_flag_signed", _resign_v01(sdk, t5), "flags",
        "Correctly signed frame missing required FLAG_MERA_16X must be rejected.",
    ))
    t6 = bytearray(py_v01)
    w = struct.unpack("<Q", bytes(t6[20:28]))[0] | (1 << 10)
    t6[20:28] = struct.pack("<Q", w)
    vectors.append(_vector(
        "v0.1", "negative", "reserved_witness_signed", _resign_v01(sdk, t6), "attestation",
        "Correctly signed frame with a reserved witness bit set must be rejected.",
    ))

    # v0.2 (76 bytes, HMAC-SHA-256-128 + kid + basis_id + seq_nonce)
    py_v02 = sdk.ntp02.ntp02_pack_frame(
        thought,
        sdk.ntp02.DEFAULT_NTP02_KEY32,
        sdk.ntp02.DEFAULT_NTP02_KEY_ID,
        1,
        sdk.ntp02.DEFAULT_BASIS_DESCRIPTOR,
    )
    if len(py_v02) != 76 or py_v02.hex() != SPEC_V02_SEQ1_HEX:
        raise RuntimeError("v0.2 reference frame does not match SPEC_V02_SEQ1_HEX")
    vectors.append(_vector(
        "v0.2", "positive", "spec_vector", py_v02, "spec_vector",
        "SPEC_V02_SEQ1_HEX: 76-byte v0.2 frame, kid=1, seq_nonce=1, HMAC-SHA-256-128.",
    ))
    v1 = bytearray(py_v02); v1[45] ^= 0x01
    vectors.append(_vector(
        "v0.2", "negative", "tamper_1bit", bytes(v1), "tamper",
        "One-bit payload flip without re-signing must fail HMAC verification.",
    ))
    v2 = bytearray(py_v02); v2[6:8] = struct.pack("<H", 99)
    vectors.append(_vector(
        "v0.2", "negative", "wrong_kid_signed", _resign_v02(sdk, v2), "key_id",
        "Correctly signed frame with unexpected kid=99 must be rejected.",
    ))
    v3 = bytearray(py_v02); v3[20:28] = struct.pack("<Q", 0xDEADBEEFCAFE1234)
    vectors.append(_vector(
        "v0.2", "negative", "wrong_basis_signed", _resign_v02(sdk, v3), "basis_binding",
        "Correctly signed frame with mismatched basis_id must be rejected.",
    ))
    v4 = bytearray(py_v02); v4[44:48] = struct.pack("<f", float("nan"))
    vectors.append(_vector(
        "v0.2", "negative", "nan_payload_signed", _resign_v02(sdk, v4), "payload_validation",
        "Correctly signed frame carrying a NaN payload float must be rejected.",
    ))
    v5 = bytearray(py_v02); v5[12:20] = struct.pack("<Q", 0)
    vectors.append(_vector(
        "v0.2", "negative", "zero_seq_signed", _resign_v02(sdk, v5), "sequence",
        "Correctly signed frame with reserved seq_nonce=0 must be rejected.",
    ))
    vectors.append(_vector(
        "v0.2", "negative", "replay_duplicate_seq1", py_v02, "anti_replay",
        "Replayed seq_nonce=1 frame after acceptance in a fresh window must be rejected.",
        stateful=True,
    ))

    # v0.3 (76 bytes, ChaCha20-Poly1305 AEAD + HKDF-SHA-256)
    py_v03 = sdk.ntp03.ntp03_pack_frame(
        thought,
        sdk.ntp03.DEFAULT_NTP03_IKM32,
        sdk.ntp03.DEFAULT_NTP03_KEY_ID,
        1,
        sdk.ntp02.DEFAULT_BASIS_DESCRIPTOR,
    )
    if len(py_v03) != 76 or py_v03.hex() != SPEC_V03_SEQ1_HEX:
        raise RuntimeError("v0.3 reference frame does not match SPEC_V03_SEQ1_HEX")
    vectors.append(_vector(
        "v0.3", "positive", "spec_vector", py_v03, "spec_vector",
        "SPEC_V03_SEQ1_HEX: 76-byte v0.3 AEAD frame, kid=1, seq_nonce=1.",
    ))
    h1 = bytearray(py_v03); h1[30] ^= 0x01
    vectors.append(_vector(
        "v0.3", "negative", "tamper_header_1bit", bytes(h1), "tamper",
        "One-bit AAD header flip must fail AEAD tag verification.",
    ))
    c1 = bytearray(py_v03); c1[45] ^= 0x01
    vectors.append(_vector(
        "v0.3", "negative", "tamper_ciphertext_1bit", bytes(c1), "tamper",
        "One-bit ciphertext flip must fail AEAD tag verification.",
    ))
    g1 = bytearray(py_v03); g1[70] ^= 0x01
    vectors.append(_vector(
        "v0.3", "negative", "tamper_tag_1bit", bytes(g1), "tamper",
        "One-bit Poly1305 tag flip must fail AEAD verification.",
    ))
    vectors.append(_vector(
        "v0.3", "negative", "wrong_kid_signed",
        sdk.ntp03.ntp03_pack_frame(
            thought, sdk.ntp03.DEFAULT_NTP03_IKM32, 99, 11, sdk.ntp02.DEFAULT_BASIS_DESCRIPTOR
        ),
        "key_id",
        "Correctly sealed frame with unexpected kid=99 must be rejected.",
    ))
    vectors.append(_vector(
        "v0.3", "negative", "wrong_basis_signed",
        sdk.ntp03.ntp03_pack_frame(
            thought, sdk.ntp03.DEFAULT_NTP03_IKM32, sdk.ntp03.DEFAULT_NTP03_KEY_ID, 12,
            b"wrong-basis-descriptor",
        ),
        "basis_binding",
        "Correctly sealed frame with mismatched basis_id must be rejected.",
    ))
    vectors.append(_vector(
        "v0.3", "negative", "zero_seq_signed", _craft_v03(sdk, seq_nonce=0), "sequence",
        "Correctly sealed frame with reserved seq_nonce=0 must be rejected.",
    ))
    vectors.append(_vector(
        "v0.3", "negative", "reserved_flag_signed",
        _craft_v03(sdk, flags=0x1F | 0x80, seq_nonce=13), "flags",
        "Correctly sealed frame with a reserved flag bit set must be rejected.",
    ))
    vectors.append(_vector(
        "v0.3", "negative", "missing_mera_flag_signed",
        _craft_v03(sdk, flags=0x1F & ~0x04, seq_nonce=14), "flags",
        "Correctly sealed frame missing required FLAG_MERA_16X must be rejected.",
    ))
    vectors.append(_vector(
        "v0.3", "negative", "reserved_witness_signed",
        _craft_v03(sdk, witness=0x03FF | (14142 << 16) | (729 << 32) | (1 << 10), seq_nonce=15),
        "attestation",
        "Correctly sealed frame with a reserved witness bit set must be rejected.",
    ))
    vectors.append(_vector(
        "v0.3", "negative", "nan_payload_signed",
        _craft_v03(sdk, seq_nonce=16, payload=struct.pack("<4f", float("nan"), 0.0, 0.0, 0.0)),
        "payload_validation",
        "Correctly sealed frame carrying a NaN decrypted payload float must be rejected.",
    ))
    vectors.append(_vector(
        "v0.3", "negative", "inf_payload_signed",
        _craft_v03(sdk, seq_nonce=17, payload=struct.pack("<4f", float("inf"), 0.0, 0.0, 0.0)),
        "payload_validation",
        "Correctly sealed frame carrying an infinite decrypted payload float must be rejected.",
    ))
    vectors.append(_vector(
        "v0.3", "negative", "chsh_policy_violation_signed",
        _craft_v03(sdk, witness=0x03FF | (20001 << 16) | (729 << 32), seq_nonce=18),
        "attestation",
        "Correctly sealed frame with CHSH x10000=20001 above policy limit must be rejected.",
    ))
    vectors.append(_vector(
        "v0.3", "negative", "replay_duplicate_seq1", py_v03, "anti_replay",
        "Replayed seq_nonce=1 frame after acceptance in a fresh window must be rejected.",
        stateful=True,
    ))

    # v0.4 (76 bytes, X25519 + directional AEAD + epoch ratchet + PSK)
    client, server, tr_c, tr_s = _v04_sessions(sdk)
    if tr_c.session_id != 50850 or tr_c.session_id != tr_s.session_id:
        raise RuntimeError(f"v0.4 session_id mismatch: {tr_c.session_id}")
    py_v04 = client.pack_frame(thought)
    if len(py_v04) != 76 or py_v04.hex() != SPEC_V04_SEQ1_HEX:
        raise RuntimeError("v0.4 reference frame does not match SPEC_V04_SEQ1_HEX")
    vectors.append(_vector(
        "v0.4", "positive", "spec_vector", py_v04, "spec_vector",
        "NTP-v0.4.md §4 epoch=0, seq=1 C2S frame (session_id=50850, PSK-bound).",
    ))

    refl_client, refl_server, _, _ = _v04_sessions(sdk)
    s2c_frame = refl_server.pack_frame(thought)
    vectors.append(_vector(
        "v0.4", "negative", "reflection_s2c_as_c2s", s2c_frame, "direction_separation",
        "Server-direction (S2C) frame replayed into server verify_and_unpack must be rejected.",
    ))
    vectors.append(_vector(
        "v0.4", "negative", "replay_duplicate", py_v04, "anti_replay",
        "Replayed epoch=0 seq=1 C2S frame after acceptance must be rejected.",
        stateful=True,
    ))
    old_client, old_server, _, _ = _v04_sessions(sdk)
    old_frame = old_client.pack_frame(thought)
    vectors.append(_vector(
        "v0.4", "negative", "old_epoch_after_rotate", old_frame, "epoch_ratchet",
        "Frame packed in epoch 0 verified after receiver rotate() to epoch 1 must be rejected.",
        stateful=True,
    ))
    tampered_v04 = bytearray(py_v04); tampered_v04[45] ^= 0x01
    vectors.append(_vector(
        "v0.4", "negative", "tamper_ciphertext_1bit", bytes(tampered_v04), "tamper",
        "One-bit ciphertext flip must fail directional AEAD tag verification.",
    ))
    basis = sdk.ntp02.DEFAULT_BASIS_DESCRIPTOR
    vectors.append(_vector(
        "v0.4", "negative", "low_order_peer_pubkey", None, "handshake",
        "Handshake-level (no frame_hex): Ntp04Session.from_handshake with low-order "
        "X25519 peer public key 0x00*32 must raise ValueError.",
        level="handshake",
        input_data={
            "type": "x25519_handshake",
            "role": "server",
            "my_priv_hex": V04_SERVER_PRIV.hex(),
            "peer_pub_hex": "00" * 32,
            "c_nonce_hex": V04_CLIENT_NONCE.hex(),
            "s_nonce_hex": V04_SERVER_NONCE.hex(),
            "basis_descriptor_hex": basis.hex(),
            "psk_hex": V04_PSK.hex(),
        },
    ))
    _, _, _, tr_wrong = _v04_sessions(sdk, psk=V04_WRONG_PSK)
    vectors.append(_vector(
        "v0.4", "negative", "wrong_psk_confirm", None, "handshake",
        "Handshake-level (no frame_hex): s_confirm received from a wrong-PSK peer "
        "(derived deterministically from input.wrong_psk_hex) must fail "
        "Ntp04Session.verify_peer_confirm against the correct-PSK server transcript.",
        level="handshake",
        input_data={
            "type": "psk_confirm",
            "client_priv_hex": V04_CLIENT_PRIV.hex(),
            "server_priv_hex": V04_SERVER_PRIV.hex(),
            "c_nonce_hex": V04_CLIENT_NONCE.hex(),
            "s_nonce_hex": V04_SERVER_NONCE.hex(),
            "basis_descriptor_hex": basis.hex(),
            "psk_hex": V04_PSK.hex(),
            "wrong_psk_hex": V04_WRONG_PSK.hex(),
            "received_s_confirm_hex": tr_wrong.s_confirm.hex(),
        },
    ))

    return {
        "schema": SCHEMA,
        "sdk_ref": SDK_REF,
        "schema_notes": SCHEMA_NOTES,
        "specs": _spec_hashes(),
        "vectors": vectors,
    }


def serialize_corpus(corpus: Mapping) -> str:
    return json.dumps(corpus, indent=2) + "\n"


def load_corpus(path: Path) -> dict:
    corpus = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(corpus, dict) or corpus.get("schema") != SCHEMA:
        raise ValueError(f"Not a {SCHEMA} corpus: {path}")
    for key in ("sdk_ref", "specs", "vectors"):
        if key not in corpus:
            raise ValueError(f"Corpus missing required key {key!r}: {path}")
    return corpus


def _v04_fresh_sessions(sdk: SimpleNamespace):
    client, server, tr_c, tr_s = _v04_sessions(sdk)
    return client, server, tr_c, tr_s


def _decode_hex_field(inp: Mapping, key: str, expected_len: int | None = None) -> bytes:
    raw = bytes.fromhex(inp[key])
    if expected_len is not None and len(raw) != expected_len:
        raise ValueError(f"{key} length {len(raw)} != {expected_len}")
    return raw


def check_corpus(corpus: Mapping, sdk_python: Path = DEFAULT_SDK_PYTHON) -> dict:
    """Verify all corpus vectors against the reference SDK at `sdk_python`."""
    sdk = _load_sdk(Path(sdk_python))
    positives = 0
    negatives = 0
    failures: list[str] = []

    vectors = corpus.get("vectors")
    if not isinstance(vectors, list):
        failures.append("corpus: missing vectors list")
        vectors = []

    # I-1: require all four versions present, each with positive and negative coverage.
    coverage = {version: {"positive": 0, "negative": 0} for version in REQUIRED_VERSIONS}
    for vector in vectors:
        if not isinstance(vector, Mapping):
            continue
        version = vector.get("version")
        kind = vector.get("kind")
        if version in coverage and kind in ("positive", "negative"):
            coverage[version][kind] += 1
    for version in REQUIRED_VERSIONS:
        pos = coverage[version]["positive"]
        neg = coverage[version]["negative"]
        if pos + neg == 0:
            failures.append(f"coverage: missing version {version}")
            continue
        if pos == 0:
            failures.append(f"coverage: {version} has no positive vectors")
        if neg == 0:
            failures.append(f"coverage: {version} has no negative vectors")

    for vector in vectors:
        if not isinstance(vector, Mapping):
            failures.append("vector: entry is not an object")
            continue
        vid = vector.get("id", "<missing-id>")
        version = vector.get("version")
        kind = vector.get("kind")

        if version == "v0.4" and vector.get("level") == "handshake":
            if kind != "negative":
                failures.append(f"{vid}: handshake-level vector must be negative")
                continue
            if "frame_hex" in vector:
                failures.append(f"{vid}: handshake-level vector must omit frame_hex")
                continue
            inp = vector.get("input")
            if not isinstance(inp, Mapping):
                failures.append(f"{vid}: handshake-level vector missing input object")
                continue
            itype = inp.get("type")
            if itype == "x25519_handshake":
                required = (
                    "role", "my_priv_hex", "peer_pub_hex", "c_nonce_hex",
                    "s_nonce_hex", "basis_descriptor_hex", "psk_hex",
                )
                missing = [k for k in required if k not in inp]
                if missing:
                    failures.append(f"{vid}: handshake input missing fields {missing}")
                    continue
                try:
                    role = inp["role"]
                    if role not in ("client", "server"):
                        raise ValueError(f"invalid role {role!r}")
                    my_priv = _decode_hex_field(inp, "my_priv_hex", 32)
                    peer_pub = _decode_hex_field(inp, "peer_pub_hex", 32)
                    c_nonce = _decode_hex_field(inp, "c_nonce_hex", 32)
                    s_nonce = _decode_hex_field(inp, "s_nonce_hex", 32)
                    basis = _decode_hex_field(inp, "basis_descriptor_hex")
                    psk = _decode_hex_field(inp, "psk_hex")
                except (KeyError, TypeError, ValueError) as exc:
                    failures.append(f"{vid}: invalid handshake input ({exc})")
                    continue
                try:
                    sdk.ntp04.Ntp04Session.from_handshake(
                        role, my_priv, peer_pub, c_nonce, s_nonce, basis, psk
                    )
                    failures.append(f"{vid}: expected handshake rejection, input accepted")
                except ValueError:
                    negatives += 1
                except Exception as exc:
                    failures.append(f"{vid}: handshake raised non-ValueError ({exc})")
                continue
            if itype == "psk_confirm":
                required = (
                    "client_priv_hex", "server_priv_hex", "c_nonce_hex",
                    "s_nonce_hex", "basis_descriptor_hex", "psk_hex",
                    "wrong_psk_hex", "received_s_confirm_hex",
                )
                missing = [k for k in required if k not in inp]
                if missing:
                    failures.append(f"{vid}: psk confirm input missing fields {missing}")
                    continue
                try:
                    client_priv = _decode_hex_field(inp, "client_priv_hex", 32)
                    server_priv = _decode_hex_field(inp, "server_priv_hex", 32)
                    c_nonce = _decode_hex_field(inp, "c_nonce_hex", 32)
                    s_nonce = _decode_hex_field(inp, "s_nonce_hex", 32)
                    basis = _decode_hex_field(inp, "basis_descriptor_hex")
                    psk = _decode_hex_field(inp, "psk_hex")
                    wrong_psk = _decode_hex_field(inp, "wrong_psk_hex")
                    received = _decode_hex_field(inp, "received_s_confirm_hex", 32)
                except (KeyError, TypeError, ValueError) as exc:
                    failures.append(f"{vid}: invalid psk confirm input ({exc})")
                    continue
                try:
                    c_pub = sdk.x25519.x25519_public_key(client_priv)
                    s_pub = sdk.x25519.x25519_public_key(server_priv)
                    _, tr_s = sdk.ntp04.Ntp04Session.from_handshake(
                        "server", server_priv, c_pub, c_nonce, s_nonce, basis, psk
                    )
                    _, tr_wrong = sdk.ntp04.Ntp04Session.from_handshake(
                        "client", client_priv, s_pub, c_nonce, s_nonce, basis, wrong_psk
                    )
                    if tr_wrong.s_confirm != received:
                        failures.append(
                            f"{vid}: stored received_s_confirm_hex does not match "
                            "wrong-PSK derivation"
                        )
                        continue
                    sdk.ntp04.Ntp04Session.verify_peer_confirm(tr_s.s_confirm, received)
                    failures.append(f"{vid}: expected psk confirm rejection, input accepted")
                except ValueError:
                    negatives += 1
                except Exception as exc:
                    failures.append(f"{vid}: psk confirm raised non-ValueError ({exc})")
                continue
            failures.append(f"{vid}: unknown handshake input type {itype!r}")
            continue

        if "frame_hex" not in vector:
            failures.append(f"{vid}: missing frame_hex for frame-level vector")
            continue
        try:
            frame = bytes.fromhex(vector["frame_hex"])
        except Exception as exc:
            failures.append(f"{vid}: invalid frame_hex ({exc})")
            continue
        if len(frame) != (52 if version == "v0.1" else 76):
            failures.append(f"{vid}: wrong frame length {len(frame)}")
            continue

        if version == "v0.1":
            if kind == "positive":
                try:
                    sdk.ntp2.ntp2_verify_and_unpack(frame, sdk.ntp2.DEFAULT_NTP2_KEY)
                    positives += 1
                except Exception as exc:
                    failures.append(f"{vid}: positive rejected ({exc})")
            elif kind == "negative":
                try:
                    sdk.ntp2.ntp2_verify_and_unpack(frame, sdk.ntp2.DEFAULT_NTP2_KEY)
                    failures.append(f"{vid}: negative accepted")
                except ValueError:
                    negatives += 1
                except Exception as exc:
                    failures.append(f"{vid}: negative raised non-ValueError ({exc})")
            else:
                failures.append(f"{vid}: unknown kind {kind!r}")
            continue

        if version == "v0.2":
            def verify02(rw=None):
                return sdk.ntp02.ntp02_verify_and_unpack(
                    frame,
                    sdk.ntp02.DEFAULT_NTP02_KEY_ID,
                    sdk.ntp02.DEFAULT_NTP02_KEY32,
                    sdk.ntp02.DEFAULT_BASIS_DESCRIPTOR,
                    rw,
                )
        elif version == "v0.3":
            def verify03(rw=None):
                return sdk.ntp03.ntp03_verify_and_unpack(
                    frame,
                    sdk.ntp03.DEFAULT_NTP03_KEY_ID,
                    sdk.ntp03.DEFAULT_NTP03_IKM32,
                    sdk.ntp02.DEFAULT_BASIS_DESCRIPTOR,
                    rw,
                )
        elif version == "v0.4":
            verify04 = None
        else:
            failures.append(f"{vid}: unknown version {version!r}")
            continue

        if version in ("v0.2", "v0.3"):
            verify = verify02 if version == "v0.2" else verify03
            if kind == "positive":
                try:
                    verify(None)
                    positives += 1
                except Exception as exc:
                    failures.append(f"{vid}: positive rejected ({exc})")
            elif kind == "negative":
                if vector.get("stateful"):
                    rw = sdk.ntp02.Ntp02ReplayWindow()
                    try:
                        verify(rw)
                    except Exception as exc:
                        failures.append(f"{vid}: stateful first frame rejected ({exc})")
                        continue
                    try:
                        verify(rw)
                        failures.append(f"{vid}: stateful replay accepted")
                    except ValueError:
                        negatives += 1
                    except Exception as exc:
                        failures.append(f"{vid}: replay raised non-ValueError ({exc})")
                else:
                    try:
                        verify(None)
                        failures.append(f"{vid}: negative accepted")
                    except ValueError:
                        negatives += 1
                    except Exception as exc:
                        failures.append(f"{vid}: negative raised non-ValueError ({exc})")
            else:
                failures.append(f"{vid}: unknown kind {kind!r}")
            continue

        # v0.4
        name = vid.rsplit("-negative-", 1)[-1]
        if kind == "positive":
            _, server, _, _ = _v04_fresh_sessions(sdk)
            try:
                server.verify_and_unpack(frame)
                positives += 1
            except Exception as exc:
                failures.append(f"{vid}: positive rejected ({exc})")
            continue
        if kind != "negative":
            failures.append(f"{vid}: unknown kind {kind!r}")
            continue

        _, server, _, _ = _v04_fresh_sessions(sdk)
        expect_accept_then_reject = name == "replay_duplicate"
        if name == "old_epoch_after_rotate":
            server.rotate()
        try:
            if expect_accept_then_reject:
                server.verify_and_unpack(frame)
                server.verify_and_unpack(frame)
            else:
                server.verify_and_unpack(frame)
            failures.append(f"{vid}: negative accepted")
        except ValueError:
            negatives += 1
        except Exception as exc:
            failures.append(f"{vid}: negative raised non-ValueError ({exc})")

    return {
        "positive_pass": positives,
        "negative_rejected": negatives,
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sdk-python",
        type=Path,
        default=DEFAULT_SDK_PYTHON,
        help="Path to sibling neuralese-sdk/python (default: %(default)s)",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="Generate and write the corpus JSON")
    group.add_argument("--check", type=Path, help="Check an existing corpus JSON")
    args = parser.parse_args(argv)

    try:
        if args.out is not None:
            corpus = build_vector_corpus(args.sdk_python)
            text = serialize_corpus(corpus)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
            by_version: dict[str, int] = {}
            for vector in corpus["vectors"]:
                by_version[vector["version"]] = by_version.get(vector["version"], 0) + 1
            print(json.dumps(
                {
                    "out": str(args.out),
                    "schema": corpus["schema"],
                    "sdk_ref": corpus["sdk_ref"],
                    "vectors": len(corpus["vectors"]),
                    "by_version": by_version,
                },
                indent=2,
            ))
            return 0
        corpus = load_corpus(args.check)
        report = check_corpus(corpus, args.sdk_python)
        print(json.dumps(report, indent=2))
        ok = (
            not report["failures"]
            and report["positive_pass"] > 0
            and report["negative_rejected"] > 0
        )
        return 0 if ok else 1
    except (FileNotFoundError, ImportError) as exc:
        print(f"NTP vector error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
