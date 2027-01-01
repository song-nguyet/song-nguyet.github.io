# NTP frame v0.1 — a 52-byte latent packet (draft)

> **Status:** draft for public comment · **Wire identifier:** `NTP2` · **Wire version:** `0x02` · **Published:** 2026-12-16
> **Implementations:** Rust (`neuralese-sdk`, `crates/neuralese-sdk-core/src/ntp2_protocol.rs`) + pure-Python stdlib (`neuralese-sdk`, `python/neuralese_sdk/ntp2.py`) — both author-written; no external third-party implementation yet
> **Comment here:** [Issue #1 — NTP v0.1 public comment thread](https://github.com/song-nguyet/song-nguyet.github.io/issues/1) (or open a new issue with the `NTP v0.1:` prefix).

## 1. Scope

This document specifies **one frame**: how a 64-dimensional latent thought, already sanitized by SSPJ and compressed 16× by an isometric MERA, is carried with a 10-layer attestation witness and a 64-bit keyed tag.

It does **not** specify session establishment, key exchange, key identifiers, replay protection, fragmentation, encryption, congestion control, or error transport. Those are open issues in §9. The frame is a packet format, not a complete transport protocol.

## 2. Frame layout (52 bytes, little-endian)

| Offset | Size | Field | Type | v0.1 value / meaning |
| ---: | ---: | :--- | :--- | :--- |
| 0 | 4 | `magic` | bytes | ASCII `NTP2` (`4e 54 50 32`) |
| 4 | 1 | `version` | `u8` | `0x02` |
| 5 | 1 | `flags` | bitmask | see §3 |
| 6 | 2 | `boundary_dim` | `u16` LE | `64` (input thought dimension) |
| 8 | 2 | `bulk_ir_dim` | `u16` LE | `4` (MERA bulk IR dimension) |
| 10 | 2 | `n_floats` | `u16` LE | `4` |
| 12 | 8 | `zk_phase_tag` | `u64` LE | `ntp1-zk://` phase commitment (§5) |
| 20 | 8 | `witness` | `u64` LE | 10-layer attestation (§4) |
| 28 | 16 | `payload` | 4 × `f32` LE | MERA 16× bulk IR |
| 44 | 8 | `mac` | `u64` LE | keyed tag over bytes `[0, 44)` (§6) |

The payload is 16 bytes because 4 × `f32`; the total is 28-byte header + 16-byte payload + 8-byte tag = **52 bytes**, versus 256 bytes for a raw 64 × `f32` thought. The 4.92× reduction is only meaningful together with the reconstruction error, which this frame does **not** carry.

## 3. Flags

| Bit | Mask | Name | Meaning |
| ---: | ---: | :--- | :--- |
| 0 | `0x01` | `FLAG_SSPJ` | payload was SSPJ-sanitized before compression |
| 1 | `0x02` | `FLAG_LINDBLAD` | Lindblad/CHSH firewall stage was applied |
| 2 | `0x04` | `FLAG_MERA_16X` | payload is a 16× isometric MERA IR |
| 3 | `0x08` | `FLAG_TOPOS_SHEAF` | topos/sheaf consistency witness was computed |
| 4 | `0x10` | `FLAG_SPLIT_PRIVACY` | split-privacy redaction was applied |

Bits 5–7 are **reserved and must be zero** in v0.1. The reference packer sets `0x1F` (all five). A conforming v0.1 receiver must reject a frame without `FLAG_MERA_16X`, because the payload interpretation depends on it.

## 4. Attestation witness

The 64-bit `witness` packs three fields:

| Bits | Field | v0.1 rule |
| :--- | :--- | :--- |
| 0–9 | `certified_10layer_mask` | must equal `0x03FF` (all ten layers claimed) |
| 10–15 | reserved | must be zero |
| 16–31 | `chsh_x10000` | `|S_CHSH| × 10000`; must be ≤ `20000` (≤ 2.0) |
| 32–47 | `heyting_triples` | must equal `729` |
| 48–63 | reserved | must be zero |

**These are sender attestations, not proofs.** The frame records that the sender ran its checks; it does not let a receiver verify them without re-running the computation or trusting the sender. The name `zk_phase_tag` is historical: it is a phase commitment, **not** a zero-knowledge proof. A future version should either carry a real proof or rename the field.

## 5. Phase commitment

`zk_phase_tag` is a 64-bit commitment to the radial Casimir and the Fourier low-mode phase of the 64-D sanitized thought, mixed with the session key and the thought norm. It is deterministic for a given `(thought, key)` pair. It is **not** a nonce, a timestamp, or a replay counter.

## 6. Keyed tag

The tag is a custom 64-bit keyed hash over bytes `[0, 44)`. Reference pseudocode:

```text
h = key XOR 0x9E3779B97F4A7C15 XOR (len * 0xBF58476D1CE4E5B9)
for each 8-byte little-endian chunk (zero-padded):
    h = h XOR (word * 0x94D049BB133111EB)
    h = rotl(h, 29) + 0xD6E8FEB86659FD93
    h = h XOR (h >> 31)
return h
```

**This is not HMAC and not an AEAD.** It is a tamper-evident checksum with a key. The 64-bit tag gives at most a 64-bit forgery target; it does not provide the security margin of a 128-bit MAC. v0.2 should move to a standard construction (for example keyed BLAKE3 or HMAC-SHA-256 truncated to 128 bits) behind a version bump. Both reference verifiers compare tags in constant time (`constant_time_eq_u64` in Rust, `hmac.compare_digest` in Python). Do not describe this frame as “cryptographically secure” without the 64-bit custom-hash caveat.

## 7. Verification order (v0.1)

1. `len(frame) == 52`; reject otherwise.
2. `magic == "NTP2"`; reject otherwise.
3. `version == 0x02`; reject otherwise.
4. Reserved flag bits `0xE0` are zero; `FLAG_MERA_16X` is set.
5. Recompute the tag over `[0, 44)` and compare in constant time; reject on mismatch.
6. `boundary_dim == 64`, `bulk_ir_dim == 4`, `n_floats == 4`.
7. Witness policy: mask `0x03FF`, CHSH ≤ `20000`, Heyting `729`, reserved bits (`0xFFFF_0000_0000_FC00`) zero.
8. Reject non-finite payload values (`NaN`, `±Inf`) — enforced in both Rust and Python verifiers and tested by signed negative vectors in `bench/test_ntp_conformance.py`.

## 8. Test vector

The deterministic SSPJ/MERA payload and phase/norm quantization used by this vector are specified in [`docs/research/NTP_MERA_PHASE_SPEC.md`](docs/research/NTP_MERA_PHASE_SPEC.md).

Input: `thought[i] = cos(0.23 × i)` for `i = 0..63`; session key `0x20261216CAFEBEEF`.

Frame (52 bytes, hex):

```text
4e545032021f400004000400b351093fc4205270ff033e37d90200008135983fd95dbbbe193cfe3bccccf93a5edc6025d9b2f622
```

Decoded fields:

| Field | Value |
| :--- | :--- |
| magic / version / flags | `NTP2` / `0x02` / `0x1F` |
| boundary / bulk / n_floats | `64` / `4` / `4` |
| `zk_phase_tag` | `0x705220c43f0951b3` (`8093567507581456819`) |
| `witness` | `0x000002d9373e03ff` → mask `0x03FF`, CHSH `14142`, Heyting `729` |
| payload | `[1.1891328, -0.36595038, 0.007758629, 0.0019058227]` |
| `mac` | `0x22f6b2d92560dc5e` |

Tamper check: flipping bit 0 of byte 31 must produce a tag mismatch. The reference unit test asserts the length, the witness fields and this tamper rejection. An independent implementation must reproduce the full hex string for this input to claim conformance.

## 9. Open issues for v0.1 comments

1. **Key management.** There is no key identifier in the frame; the receiver must know the key out of band.
2. **Replay.** No nonce, counter, timestamp or TTL. The phase tag is a commitment, not a nonce.
3. **Confidentiality.** The frame is not encrypted. SSPJ sanitization is not encryption.
4. **Tag strength.** 64-bit custom keyed hash; move to a standard 128-bit MAC in v0.2.
5. **Constant-time comparison.** Addressed in Rust (`constant_time_eq_u64`) and Python (`hmac.compare_digest`).
6. **Non-finite values.** Addressed: signed `NaN` and `±Inf` payload frames are rejected and covered by negative conformance vectors.
7. **Attestation trust.** The witness is self-asserted; a receiver cannot verify it from the frame alone.
8. **Payload size.** Fixed at four floats; no fragmentation or variable-length mode.
9. **Endianness.** Fixed little-endian; no negotiation.
10. **Naming.** Wire version `0x02` is not “protocol v2.0”. This document calls the specification **NTP frame v0.1** and the wire byte `0x02`.

## 10. Conformance status

| Item | Status |
| :--- | :--- |
| Reference implementation #1 (Rust) | `neuralese-sdk` v4.0.0 (`ntp2_protocol.rs`), `test_ntp2_pack_verify_conformance_and_tamper_rejection` |
| Implementation #2 (pure Python stdlib) | `neuralese-sdk` v4.0.0 (`python/neuralese_sdk/ntp2.py`, zero Rust subprocess) — reproduces all 52 bytes |
| Cross-language conformance & negative vectors | [`bench/test_ntp_conformance.py`](bench/test_ntp_conformance.py) — Rust↔Python socket interop + 6 negative vectors (`tamper_1bit`, `nan`, `inf`, reserved flag, missing MERA flag, reserved witness) |
| External third-party implementation | **none** (both implementations above are author-written) |
| Public comment issue | [Issue #1](https://github.com/song-nguyet/song-nguyet.github.io/issues/1) |

An external implementation written by someone outside this project without reading our source remains a Phase 3 exit criterion.

---

*Specification text CC BY 4.0. Reference code MIT. This is a draft, not an RFC.*
