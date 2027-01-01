# NTP frame v0.2 — 76-byte authenticated latent packet with HMAC-SHA-256-128, `kid`, `basis_id` & anti-replay

> **Status:** draft `v0.2` for public comment · **Wire identifier:** `NTP2` · **Wire version:** `0x03` · **Published:** 2026-12-16
> **Supersedes open issues #1, #2, #4, #5, #6 of:** [`NTP.md` (frame v0.1, wire `0x02`)](NTP.md) — v0.1 remains supported for backward compatibility
> **Follow-up:** [`NTP-v0.3.md` (frame v0.3, wire `0x04`)](NTP-v0.3.md) keeps the same 76-byte layout and adds `ChaCha20-Poly1305` AEAD payload confidentiality + `HKDF-SHA-256` key separation — v0.2 remains supported for backward compatibility
> **Implementations:** Rust (`neuralese-sdk`, `crates/neuralese-sdk-core/src/ntp_v02.rs`, zero external crates) + pure-Python stdlib (`neuralese-sdk`, `python/neuralese_sdk/ntp02.py`, `hashlib`/`hmac`)
> **Comment thread:** [Issue #1 on `song-nguyet.github.io`](https://github.com/song-nguyet/song-nguyet.github.io/issues/1)

## 1. What changed from frame v0.1 (`0x02`, 52 B) to frame v0.2 (`0x03`, 76 B)

| `NTP.md` §9 open issue | v0.1 (`0x02`, 52 B) | v0.2 (`0x03`, 76 B) |
| :--- | :--- | :--- |
| **#1 Key identifier** | none | `kid` (`u16` LE at offset 6); unknown `kid` rejected before MAC |
| **#2 Replay protection** | none | `seq_nonce` (`u64` LE at offset 12, `>= 1`) + 64-packet sliding-window anti-replay bitmap |
| **#4 Tag strength** | 64-bit custom keyed hash | **128-bit standard RFC 2104 `HMAC-SHA-256-128`** (16 bytes at `[60, 76)`) |
| **#5 Constant-time verify** | added in v0.1 patch | 16-byte branchless XOR accumulator (`constant_time_eq_16` / `hmac.compare_digest`) |
| **#6 Non-finite floats** | added in v0.1 patch | signed `NaN` and `±Inf` rejected at pack and unpack |
| **Basis negotiation** | none | `basis_id` (`u64` LE at offset 20) = first 8 bytes LE of `SHA-256(basis_descriptor)` |
| **Honest field naming** | `zk_phase_tag` | renamed to `phase_commit` (`HMAC-SHA-256(key, phase_q || norm_q)[0..8]`) |

## 2. Frame layout (76 bytes, little-endian)

| Offset | Size | Field | Type | v0.2 rule / meaning |
| ---: | ---: | :--- | :--- | :--- |
| 0 | 4 | `magic` | bytes | ASCII `NTP2` (`4e 54 50 32`) |
| 4 | 1 | `version` | `u8` | `0x03` |
| 5 | 1 | `flags` | `u8` | `0x1F` active; reserved bits `0xE0 == 0`; `FLAG_MERA_16X` (`0x04`) required |
| 6 | 2 | `kid` | `u16` LE | key identifier (default `1`) |
| 8 | 2 | `boundary_dim` | `u16` LE | `64` |
| 10 | 2 | `bulk_ir_dim` | `u16` LE | `4` |
| 12 | 8 | `seq_nonce` | `u64` LE | monotonic packet sequence number (`>= 1`; `0` invalid) |
| 20 | 8 | `basis_id` | `u64` LE | `u64::from_le_bytes(SHA-256(basis_descriptor)[0..8])` |
| 28 | 8 | `phase_commit` | `u64` LE | `u64::from_le_bytes(HMAC-SHA-256(key, le64(phase_q) \|\| le64(norm_q))[0..8])` |
| 36 | 8 | `witness` | `u64` LE | sender attestation (`mask 0x03FF`, `CHSH <= 20000`, `Heyting == 729`, reserved `0`) |
| 44 | 16 | `payload` | `4 × f32` LE | isometric MERA `16×` bulk IR (must be finite) |
| 60 | 16 | `hmac_tag` | `[u8; 16]` | `HMAC-SHA-256(key, frame[0..60])[0..16]` (RFC 2104 §5) |

Total size: **44-byte header + 16-byte payload + 16-byte `HMAC-SHA-256-128` tag = 76 bytes** (vs 256 bytes raw `64 × f32` = **3.37×** wire reduction).

## 3. Verification & anti-replay order

1. `len(frame) == 76`, `magic == "NTP2"`, `version == 0x03`.
2. `(flags & 0xE0) == 0` and `(flags & 0x04) != 0`.
3. Look up 256-bit key for `kid`; reject unknown `kid`.
4. Compute `HMAC-SHA-256(key, frame[0..60])[0..16]` and compare in constant time against `frame[60..76]`. **Never mutate replay state before this check passes.**
5. `(boundary_dim, bulk_ir_dim) == (64, 4)`.
6. `seq_nonce >= 1` and fresh against the 64-packet sliding replay window (`Ntp02ReplayWindow`, RFC 6479 style).
7. `basis_id == SHA-256(expected_basis_descriptor)[0..8]`.
8. Witness policy & reserved witness bits (`0xFFFF_0000_0000_FC00 == 0`).
9. All four `f32` payload floats are finite (`!is_nan() && !is_infinite()`).
10. Commit `seq_nonce` into `Ntp02ReplayWindow`.

## 4. Test vector (`seq_nonce = 1`)

The deterministic SSPJ/MERA payload and phase/norm quantization used by this vector are specified in [`docs/research/NTP_MERA_PHASE_SPEC.md`](docs/research/NTP_MERA_PHASE_SPEC.md).

- **Input thought:** `thought[i] = cos(0.23 * i)` for `i = 0..63`
- **Key (`kid = 1`, 32 bytes ASCII):** `Neuralese-NTPv0.2-RefKey-202612!`
- **Basis descriptor:** `neuralese-mera16x-givens0.42-haar4-sspj32-v1` → `basis_id = 0x46275b69c8950cb6`

76-byte frame (152 hex chars, reproduced identically by Rust `ntp_v02.rs` and Python `ntp02.py`):

```text
4e545032031f0100400004000100000000000000b60c95c8695b2746d20009fbaebfe70eff033e37d90200008135983fd95dbbbe193cfe3bccccf93a28f7ab91ce3ef6b910c089c7558de2ac
```

## 5. Remaining limits (v0.3 follow-up)

> **Resolved in [`NTP-v0.3.md`](NTP-v0.3.md) (wire `0x04`, 76 B):** item 1 is addressed with RFC 8439 `ChaCha20-Poly1305` AEAD payload encryption and RFC 5869 `HKDF-SHA-256` key separation. Items 2–4 remain open.

1. **No confidentiality (cleartext payload):** `HMAC-SHA-256-128` authenticates integrity and origin, **not** secrecy. Any passive observer on the LAN can read the 4 MERA floats. Use TLS/WireGuard or upgrade to v0.3's `ChaCha20-Poly1305` AEAD.
2. **Pre-shared key only:** `kid` selects an out-of-band key; no Diffie–Hellman session handshake is defined yet.
3. **Self-asserted witness & fixed 4-float payload:** unchanged from v0.1.
4. **No external third-party implementation yet:** both Rust and Python implementations are author-written.

---

*Specification text CC BY 4.0; reference code MIT.*
