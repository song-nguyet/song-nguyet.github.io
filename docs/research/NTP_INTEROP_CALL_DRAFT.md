# DRAFT — Call for an Independent NTP v0.1–v0.4 Implementer

> **Posted 2026-12-31** as a comment on [issue #53](https://github.com/song-nguyet/song-nguyet.github.io/issues/53#issuecomment-8250501325) with owner approval. This remains a call for conformance/interoperability readiness only; it does not change any evidence counter: external independent implementations = 0, expert review = 0, security audit = 0, Phase 0 incomplete.

## What we are asking for

An implementation of the NTP frame formats **v0.1, v0.2, v0.3, and v0.4** written from the published specifications alone — without reading or copying the reference SDK source — that passes the frozen conformance vector corpus and a deterministic differential fuzz corpus, and interoperates end-to-end with the reference implementation on at least one wire version.

This is a **conformance and interoperability exercise, not a cryptographic security audit.** See “Non-claims” below.

## Independence criterion

- The implementer must not have authored or modified the reference SDK code for the versions being tested (`neuralese-sdk` `crates/neuralese-sdk-core/src/ntp2_protocol.rs`, `ntp_v02.rs`, `ntp_v03.rs`, `ntp_v04.rs`, `x25519.rs`; `python/neuralese_sdk/ntp2.py`, `ntp02.py`, `ntp03.py`, `ntp04.py`, `x25519.py`).
- Work from the spec files below and the frozen vector corpus only. Reading the conformance harness output format is fine; reading the reference code to derive behaviour is not.
- An implementation written by an AI agent is welcome and **must be disclosed as agent-written** (model/tool and how much was authored vs. reviewed), matching `bench/prereg/DRAFT-NTP-INTEROP.md`.

## Frozen inputs (commit + SHA-256)

Specifications (SHA-256 pinned in `bench/ntp_conformance_vectors.json` → `specs{}`):

- `NTP.md` — v0.1, wire `0x02`, 52 bytes
- `NTP-v0.2.md` — v0.2, wire `0x03`, 76 bytes (HMAC-SHA-256-128, kid, basis_id, anti-replay)
- `NTP-v0.3.md` — v0.3, wire `0x04`, 76 bytes (ChaCha20-Poly1305 AEAD + HKDF-SHA-256 + anti-replay)
- `NTP-v0.4.md` — v0.4, wire `0x05`, 76 bytes (X25519 handshake + PSK binding + directional AEAD + epoch ratchet)

Frozen corpus and harness:

- `bench/ntp_conformance_vectors.json` (`schema: neuralese.ntp-conformance.v1`) — 4 positive spec vectors + 31 negative/replay/handshake vectors across v0.1–v0.4. `schema_notes` documents the `level: handshake` vectors (which carry structured `input` instead of `frame_hex`) and `stateful` vectors (two-step sequences).
- `bench/ntp_vectors.py` — reference-SDK checker (`--check`), dispatches by version, rejects corpora missing any of v0.1–v0.4.
- `bench/ntp_fuzz.py` (`schema: neuralese.ntp-fuzz.v1`) — deterministic seeded fuzzer, categories `truncation`, `random_bytes`, `bitflip`, `header_mutation`, `replay`, `reflection` (v0.4 only), default `--seed 20261227 --n 10000`.
- Reference SDK pin for the oracle: `neuralese-sdk` @ `9e7152227d3e9853cf91ab1bfdff01fe100ec78a` (read-only; implementer must not modify it).

## Candidate contract

Provide either:

1. a command that reads JSON lines on stdin `{"version": "v0.4", "frame_hex": "..."}` and writes JSON lines `{"accept": true|false}` on stdout (one line per input), or
2. an importable Python module exposing `verify(version: str, frame: bytes) -> bool`.

For `replay` sequences the harness sends both frames in order and requires the first to be accepted and the second rejected. For `level: handshake` vectors the harness invokes the handshake recipe with the stored `input` fields (e.g. `c_pub_hex`, nonces, `s_confirm_hex`) and requires the documented rejection.

## Success criteria (report per version)

- **H1:** 100% of frozen positive vectors accepted and 100% of frozen negative/tamper/replay/reflection/handshake vectors rejected.
- **H2:** on the frozen deterministic fuzz corpus (≥10,000 cases, seed `20261227`), zero unexplained divergences against the reference SDK oracle; every divergence, if any, is categorized and explained.
- **H3:** at least one end-to-end local loopback interop (handshake/echo, target v0.3 AEAD and/or v0.4 X25519) between the independent implementation and the reference succeeds, with bytes/latency recorded.
- **H4 / null:** any unexplained vector or fuzz mismatch fails interoperability; do not weaken the corpus post hoc.

## What to send (report template)

- implementation repo/commit, language, dependencies, and authorship disclosure (human or agent-written);
- per-version table: positives accepted, negatives rejected, fuzz cases run, unexplained divergences;
- exact commands used and environment (OS, Python/Rust versions, CPU);
- links to raw logs/output JSON (`neuralese.ntp-fuzz.v1` report) and any deviations from this frozen recipe;
- statement that you did not read/modify the reference SDK code for the tested versions.

Reply on [issue #53](https://github.com/song-nguyet/song-nguyet.github.io/issues/53) with the report (or open a dedicated issue referencing this call).

## Non-claims and honest limits

- Passing this corpus is **not** a security audit, formal verification, or production-worthiness statement. Do not label the result “NTP v1.0”.
- v0.4 is author-written zero-dependency cryptography and **unaudited**; it is unauthenticated if `NEURALESE_PSK_HEX` is unset (`auth_mode=0x00`), not post-quantum, and leaves header metadata cleartext (see `NTP-v0.4.md` §6).
- The reference Python/Rust implementations are both author-written; the frozen vectors are derived from the published specs and the existing conformance runner (`bench/test_ntp_conformance.py`), which this pack does not modify.
- If no external implementer is recruited, the status remains “seeking implementer”; readiness artifacts are not independent interoperability.
