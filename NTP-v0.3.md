# NTP frame v0.3 — 76-byte confidential latent packet with ChaCha20-Poly1305 AEAD, HKDF-SHA-256 & anti-replay

> **Status:** draft `v0.3` for public comment · **Wire identifier:** `NTP2` · **Wire version:** `0x04` · **Published:** 2026-12-17
> **Updated:** 2026-12-22 (clarified §3.3/§4 Poly1305 MAC input; recorded third-party wire check in §7)
> **Follows:** [`NTP-v0.2.md` (frame v0.2, wire `0x03`)](NTP-v0.2.md) and [`NTP.md` (frame v0.1, wire `0x02`)](NTP.md) — v0.1 and v0.2 remain supported for backward compatibility
> **Implementations:** Rust (`neuralese-sdk`, `crates/neuralese-sdk-core/src/ntp_v03.rs`, zero external crates) + pure-Python stdlib (`neuralese-sdk`, `python/neuralese_sdk/ntp03.py`)
> **Conformance runner:** [`bench/test_ntp_conformance.py`](bench/test_ntp_conformance.py)
> **Comment thread:** [Issue #1 on `song-nguyet.github.io`](https://github.com/song-nguyet/song-nguyet.github.io/issues/1)

## 1. What changed from frame v0.2 (`0x03`, 76 B) to frame v0.3 (`0x04`, 76 B)

| `NTP-v0.2.md` §5 open issue | v0.2 (`0x03`, 76 B) | v0.3 (`0x04`, 76 B) |
| :--- | :--- | :--- |
| **#1 Confidentiality** | 16-byte payload is cleartext on the wire | **RFC 8439 `ChaCha20-Poly1305` AEAD** encrypts the 16-byte payload; the 44-byte header is authenticated as AAD |
| **Key separation** | raw 32-byte pre-shared key used directly for HMAC and phase commit | **RFC 5869 `HKDF-SHA-256`** derives domain-separated AEAD key, 12-byte IV and phase-commit key, salted with `le16(kid) \|\| le64(basis_id)` |
| **Authentication tag** | 16-byte `HMAC-SHA-256-128` over header + payload | 16-byte **Poly1305** tag from ChaCha20-Poly1305 over AAD + ciphertext (verified in constant time before decryption) |
| **Nonce construction** | `seq_nonce` only carried in the header for replay tracking | TLS 1.3-style per-frame nonce: `nonce = nonce_iv XOR (0x00000000 \|\| le64(seq_nonce))` |
| **Replay protection** | `seq_nonce` + 64-packet sliding window | unchanged (`seq_nonce >= 1`, 64-packet sliding window) |
| **Wire size** | 44-byte header + 16-byte payload + 16-byte tag = 76 B | identical 76 B layout |

## 2. Frame layout (76 bytes, little-endian)

| Offset | Size | Field | Type | v0.3 rule / meaning |
| ---: | ---: | :--- | :--- | :--- |
| 0 | 4 | `magic` | bytes | ASCII `NTP2` (`4e 54 50 32`) |
| 4 | 1 | `version` | `u8` | `0x04` |
| 5 | 1 | `flags` | `u8` | `0x1F` active; reserved bits `0xE0 == 0`; `FLAG_MERA_16X` (`0x04`) required |
| 6 | 2 | `kid` | `u16` LE | key identifier (default `1`) |
| 8 | 2 | `boundary_dim` | `u16` LE | `64` |
| 10 | 2 | `bulk_ir_dim` | `u16` LE | `4` |
| 12 | 8 | `seq_nonce` | `u64` LE | monotonic packet sequence number (`>= 1`; `0` invalid) |
| 20 | 8 | `basis_id` | `u64` LE | `u64::from_le_bytes(SHA-256(basis_descriptor)[0..8])` |
| 28 | 8 | `phase_commit` | `u64` LE | `u64::from_le_bytes(HMAC-SHA-256(commit_key, le64(phase_q) \|\| le64(norm_q))[0..8])` |
| 36 | 8 | `witness` | `u64` LE | sender attestation (`mask 0x03FF`, `CHSH <= 20000`, `Heyting == 729`, reserved `0`) |
| 44 | 16 | `ciphertext` | 16 bytes | `ChaCha20-Poly1305` encryption of the 4 × `f32` LE isometric MERA `16×` bulk IR |
| 60 | 16 | `poly1305_tag` | `[u8; 16]` | RFC 8439 AEAD tag over AAD `frame[0..44]` and ciphertext `frame[44..60]` |

Bytes `[0, 44)` are **cleartext** and authenticated as **AAD**. Bytes `[44, 60)` are encrypted. Total size remains **76 bytes** (vs 256 bytes raw `64 × f32` = **3.37×** wire reduction). The v0.3 frame does not share keys or wire version with v0.2; a receiver must dispatch on `version` byte `0x04`.

## 3. Key derivation, nonce and AEAD

### 3.1 HKDF-SHA-256 subkeys (RFC 5869)

Inputs:

- `IKM`: 32-byte pre-shared key material (the default implementation constant `Neuralese-NTPv0.3-AEADKey-202612` is a **public reference test key**, not a secret);
- `kid` (`u16` LE) and `basis_id` (`u64` LE) from the frame header.

```text
salt        = le16(kid) || le64(basis_id)                       # 10 bytes
PRK         = HKDF-Extract-SHA-256(salt, IKM)                   # RFC 5869 §2.2
aead_key    = HKDF-Expand-SHA-256(PRK, "NTPv0.3-ChaCha20Poly1305-Key", 32)
nonce_iv    = HKDF-Expand-SHA-256(PRK, "NTPv0.3-ChaCha20Poly1305-IV12", 12)
commit_key  = HKDF-Expand-SHA-256(PRK, "NTPv0.3-PhaseCommit-HMAC", 32)
```

The three labels are ASCII without a trailing NUL. `phase_commit` is computed with the unchanged v0.2 phase/norm quantization, but keyed by `commit_key` instead of the raw PSK.

### 3.2 Per-frame nonce

```text
nonce = nonce_iv XOR (0x00000000 || le64(seq_nonce))            # 12 bytes
```

This follows the RFC 8446 §5.3 / TLS 1.3 per-record nonce construction. **Nonce uniqueness is a strict sender requirement:** for a fixed `(IKM, kid, basis_id)` the `nonce_iv` is deterministic, so reusing a `seq_nonce` with the same key reuses the ChaCha20 keystream and breaks confidentiality. Senders must persist a monotonic `seq_nonce` across restarts, or rotate the IKM/key identifier before counter wrap/reuse.

### 3.3 AEAD sealing (RFC 8439 §2.8)

- `aad = frame[0..44]` (the full 44-byte header)
- `plaintext = 16 bytes` = four little-endian `f32` values of the sanitized -> isometric MERA `16×` bulk IR
- `ciphertext = ChaCha20(key=aead_key, counter=1, nonce, plaintext)`
- `tag = Poly1305(OTK, aad || pad16(aad) || ciphertext || pad16(ciphertext) || le64(len(aad)) || le64(len(ciphertext)))`, where `OTK = ChaCha20(key=aead_key, counter=0, nonce)[0..32]` and `pad16(x)` appends `(16 - (len(x) mod 16)) mod 16` zero bytes (RFC 8439 §2.8.1)
- For this fixed 44-byte AAD / 16-byte ciphertext frame, the MAC input is exactly `frame[0..44] || 00 00 00 00 || frame[44..60] || le64(44) || le64(16)` (`pad16` of the 16-byte ciphertext is zero-length)
- `frame = aad || ciphertext || tag`

## 4. Verification & anti-replay order

1. `len(frame) == 76`, `magic == "NTP2"`, `version == 0x04`.
2. `(flags & 0xE0) == 0` and `(flags & 0x04) != 0`.
3. Match `kid` against the expected/configured key id; reject unknown or mismatched `kid`.
4. `(boundary_dim, bulk_ir_dim) == (64, 4)`.
5. `seq_nonce >= 1`.
6. `basis_id == SHA-256(expected_basis_descriptor)[0..8]`.
7. Derive subkeys with HKDF-SHA-256. Recompute the Poly1305 tag over the §3.3 MAC input (fixed lengths: `frame[0..44] || 00 00 00 00 || frame[44..60] || le64(44) || le64(16)`) and compare in **constant time** against `frame[60..76]`. **Reject before decryption and never mutate replay state before this check passes.**
8. Check `seq_nonce` freshness against the 64-packet sliding replay window (`Ntp02ReplayWindow`, RFC 6479 style), without accepting yet.
9. Witness policy & reserved witness bits (`0xFFFF_0000_0000_FC00 == 0`).
10. Decrypt the 16-byte payload and require all four `f32` values to be finite (`!is_nan() && !is_infinite()`).
11. Commit `seq_nonce` into the replay window and return the unpacked frame.

## 5. Test vector (`seq_nonce = 1`)

The deterministic SSPJ/MERA payload and phase/norm quantization used by this vector are specified in [`docs/research/NTP_MERA_PHASE_SPEC.md`](docs/research/NTP_MERA_PHASE_SPEC.md).

- **Input thought:** `thought[i] = cos(0.23 * i)` for `i = 0..63`
- **IKM (`kid = 1`, 32 bytes ASCII):** `Neuralese-NTPv0.3-AEADKey-202612`
- **Basis descriptor:** `neuralese-mera16x-givens0.42-haar4-sspj32-v1` → `basis_id = 0x46275b69c8950cb6`

Derived intermediate values (for independent-implementation debugging):

```text
aead_key    = 4dc7aa86df810b50a0a96c264dd61ca46b460691dbc33b3b5920d679759b3fa2
nonce_iv    = 6b3ba26199200dc247d08ffc
commit_key  = 5e2b29f83531562236216a73dd2a9c208c1287bcb8e4692a44c38bc208342df6
```

76-byte frame (152 hex chars, reproduced identically by Rust `ntp_v03.rs` and Python `ntp03.py`):

```text
4e545032041f0100400004000100000000000000b60c95c8695b2746e08bdbdb8aa15434ff033e37d902000051d34aae74101de7740e2ab8f62e52356fc3bf54cf1026f694cf410e8ee313a0
```

Decoded fields:

| Field | Value |
| :--- | :--- |
| magic / version / flags | `NTP2` / `0x04` / `0x1F` |
| `kid` / dims / `seq_nonce` | `1` / `64, 4` / `1` |
| `basis_id` | `0x46275b69c8950cb6` |
| `phase_commit` | `0x3454a18adbdb8be0` |
| `witness` | `0x000002d9373e03ff` → mask `0x03FF`, CHSH `14142`, Heyting `729` |
| `ciphertext` | `51d34aae74101de7740e2ab8f62e5235` |
| `poly1305_tag` | `6fc3bf54cf1026f694cf410e8ee313a0` |
| decrypted payload (`4 × f32` LE) | `8135983fd95dbbbe193cfe3bccccf93a` = `[1.1891328, -0.36595038, 0.007758629, 0.0019058227]` |

An independent implementation must reproduce the full 152-hex-char frame for this input to claim conformance. Tampering with any header byte, ciphertext byte or tag byte, replaying `seq_nonce=1`, using `seq_nonce=0`, a wrong `kid` or wrong `basis_id`, reserved flags/witness bits, missing `FLAG_MERA_16X`, a CHSH-policy witness, or a decrypted `NaN`/`Inf` payload must be rejected.

## 6. Security considerations & remaining limits

1. **Pre-shared key only; no forward secrecy.** `IKM`/`kid` are configured out of band. There is no Diffie–Hellman or post-compromise key rotation handshake yet; compromise of the IKM compromises all frames under that key.
2. **Deterministic IV from the IKM.** Because `nonce_iv` is derived by HKDF from `(IKM, kid, basis_id)`, confidentiality depends on never reusing a `seq_nonce` under the same key. The reference implementations do not maintain a persistent sender counter; the caller supplies `seq_nonce`.
3. **Header metadata remains cleartext.** `kid`, `seq_nonce`, `basis_id`, `phase_commit`, flags and `witness` are readable and linkable by an observer (traffic analysis). Only the 16-byte MERA payload is confidential.
4. **Receiver-side replay window only.** The 64-packet sliding window is in-memory in the reference implementations and resets on restart; there is no wall-clock expiry, TTL or clock synchronization in the frame.
5. **Default IKM is public.** `DEFAULT_NTP03_IKM32` exists so test vectors are reproducible; it provides no security. Deployments must inject their own secret key material (there is no key-management API beyond passing `ikm`/`kid`).
6. **Self-asserted witness & fixed 4-float payload.** Unchanged from v0.1/v0.2. The witness is a sender claim, not a remotely verifiable proof.
7. **Author-written reference implementations; one third-party wire check.** Both the zero-dependency Rust and pure-Python stdlib reference implementations were written by the author and checked against RFC 5869 / RFC 8439 known-answer vectors and each other. A third-party wire-level decoder by an AI agent (Pactrover, 2026-12-17) reproduced the published vector and negative cases from the draft spec, but it took the §5 decimal floats and `phase_commit` as inputs rather than deriving them from `thought`. No independent end-to-end implementation, formal verification, power/timing side-channel audit or production cryptographic review exists yet. **Do not treat v0.3 as a production security protocol.**

## 7. Conformance status (updated 2026-12-22; reference conformance 2026-12-17)

| Item | Status |
| :--- | :--- |
| Reference implementation #1 (Rust) | `neuralese-sdk` v4.0.0 (`ntp_v03.rs`, zero external crates): RFC 5869 HKDF vector, RFC 8439 Poly1305 & AEAD vectors, pack/verify/replay/tamper test; `neuralese-cli ntp03-bench` |
| Implementation #2 (pure Python stdlib) | `neuralese-sdk` v4.0.0 (`python/neuralese_sdk/ntp03.py`, zero Rust subprocess): reproduces the 76-byte vector; RFC known-answer self-test |
| Cross-language conformance & negative vectors | [`bench/test_ntp_conformance.py`](bench/test_ntp_conformance.py): Rust↔Python HTTP interop for v0.1/v0.2/v0.3, live replay rejection for v0.2/v0.3, **13 negative vectors per implementation for v0.3** (replay, header/ciphertext/tag 1-bit tamper, wrong `kid`, wrong `basis_id`, zero `seq_nonce`, reserved flag, missing MERA flag, reserved witness, signed `NaN`, signed `+Inf`, CHSH policy violation) |
| HTTP proxy endpoints | `POST /v2/ntp03-pack`, `POST /v2/ntp03-verify-unpack`; `GET /health` reports `ntp_spec: "v0.1,v0.2,v0.3"` |
| External third-party wire check | **1** — Pactrover (AI agent), 2026-12-17: independent Python decoder written from the [draft at `0307e54`](https://github.com/song-nguyet/song-nguyet.github.io/blob/0307e54ef13ae3d63ab8be5d4aa54d9bc3082c43/NTP-v0.3.md) without reading either reference implementation or the conformance runner (per Pactrover's report); reproduced the 76-byte frame, all three HKDF values and payload `8135983fd95dbbbe193cfe3bccccf93a`; rejected all 608 single-bit mutations (including every `kid`/`basis_id` bit), replay and `seq_nonce=0`, plus separately tagged frames with invalid flags/witness, CHSH 20001, Heyting 728 or `NaN`/`+Inf`/`-Inf` payloads, without advancing replay state. Scope: it used the §5 decimal floats and `phase_commit` as inputs, so this is a wire check, not an independent MERA projection/phase-quantization derivation or security audit. [Issue #1 comment](https://github.com/song-nguyet/song-nguyet.github.io/issues/1#issuecomment-7798283389); reported script re-run by the maintainer on 2026-12-22 (PASS). |
| Public comment issue | [Issue #1](https://github.com/song-nguyet/song-nguyet.github.io/issues/1) |

An independent end-to-end implementation written by someone outside this project from the specs alone — including deriving the payload from `thought` rather than using §5 floats — and without reading our source remains a Phase 3 exit criterion. The wire check above is not a formal security audit or expert review; external independent empirical reproductions remain **0**.

---

*Specification text CC BY 4.0; reference code MIT. This is a draft, not an RFC or a production security certification.*
