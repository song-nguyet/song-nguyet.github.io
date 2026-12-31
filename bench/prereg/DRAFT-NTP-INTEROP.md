# DRAFT-NTP-INTEROP — Independent NTP v0.1–v0.4 Implementation, Conformance, and Differential Fuzzing

**Status:** vector corpus + fuzz harness frozen (readiness); independent implementer call posted 2026-12-31 (issue #53); not frozen as study · 2026-12-31

## A. Identity and scope
- **Study ID:** `DRAFT-NTP-INTEROP` (no `Cxx` until freeze).
- **Repository:** `neuralese-sdk` (spec + vectors + fuzz harness + reference SDK).
- **Scope:** test whether an implementation written independently of the author's SDK interoperates with frozen NTP frame versions v0.1–v0.4 and survives differential fuzzing.
- **Non-claims:** conformance/interoperability is not a cryptographic security audit or production-worthiness; no "NTP v1.0" label until criteria and independent implementation exist.
- **Independence criterion:** implementer/agent must not have authored or modified the reference SDK code for the tested frame versions; AI-agent implementation is disclosed as agent-written, human-written as human-written.

## B. Question and hypotheses
**Question:** can an independent implementation pass the frozen NTP v0.1–v0.4 positive/negative vector corpus and show zero unexplained differential failures against the Rust/Python reference implementations?
- **H1 (primary):** independent implementation passes 100% of frozen positive vectors and rejects 100% of frozen negative/tamper/replay/reflection vectors.
- **H2 (fuzz):** on a frozen deterministic differential fuzz corpus (candidate ≥10,000 cases covering parser, counters, replay windows, headers, lengths, nonce/AAD/tag boundaries), zero unexplained divergences between independent and reference implementations; every divergence categorized and explained.
- **H3 (interop):** an end-to-end local handshake/echo between independent and reference implementations succeeds across at least one wire version (target v0.3 AEAD and v0.4 X25519 if feasible), with measured bytes/latency.
- **Null:** any unexplained vector/fuzz mismatch keeps the result as failed interoperability; do not weaken the frozen corpus post hoc.

## C. Data and split
- Frozen vector corpus per version (`v0.1`, `v0.2`, `v0.3`, `v0.4`): header/field encodings, valid frames, malformed lengths, wrong keys/IDs, tamper, replay, reflection, low-order X25519 keys, epoch rotation, boundary values.
- Fuzz seed corpus and deterministic generator frozen with SHA-256; visible vs held-out fuzz cases if any; no secrets in corpus.
- Record generator script, corpus hashes, and exact command to run both implementations.

## D. Models and systems
- Reference implementations: Rust SDK and pure-Python `neuralese_sdk` as currently released; exact source commit/tag and hashes pinned.
- Independent implementation language/runtime/repo recorded; dependencies minimal and disclosed.
- Environment: CPU, OS, Python/Rust versions, build flags; no network dependence for conformance (local loopback only for interop).

## E. Controls and matched resources
Reference-vs-reference differential run; negative-vector rejection checks; tamper/replay/reflection tests; malformed input battery; fuzz cases with no divergence; overhead comparison in bytes/CPU/latency. Ensure negative vectors are expected to fail (not counted as failures).

## F. Outcomes
- **Primary:** positive-vector pass rate, negative-vector rejection rate, unexplained differential count on frozen fuzz corpus.
- **Secondary:** byte overhead, encode/decode latency, memory, fuzz coverage categories, interop success/replay/tamper behavior.
- No single composite security score; conformance and security status reported as separate labels.

## G. Sample size and analysis
- Exhaustive frozen vectors; fuzz corpus size fixed before run (candidate ≥10k cases; calibrate runtime budget in pilot). Report per-category counts and every divergence; no sampling-based pass claim without full category accounting.
- If fuzz finds defects, fix reference/independent only under a new frozen corpus version and disclose both before/after results.

## H. Reproducibility and artifacts
Freeze conformance runner, vectors, fuzz harness, manifests, commands, raw logs, aggregate JSON, deviations, independent implementation commit/repo (or explicit unavailable status). Publish badge criteria requiring independent implementation provenance.

## I. Freeze gate
Freeze corpus/spec only after owner review of vectors, independent implementer identified (or study labelled "seeking implementer"), runtime budget measured, and provenance criteria recorded. If no independent implementer is found, do not claim independent interoperability.
