# Two phones, no cloud — demo plan

> **Status:** harness ready and measured on one device; the two-phone run **has not happened yet**. This directory contains the tool, not a result. Do not cite it as a demo until the report below is filled in with two real devices.

## The claim being tested

Phone A runs the `neuralese-cli` HTTP firewall gateway on a local port. Phone B sends a 64-dimensional thought, receives a **52-byte** NTP frame, and verifies it. No cloud service, no internet route, no account. The measured quantities are round-trip latency, frame size, and whether the attested fields survive the trip.

This tests the **transport demo**, not latent reasoning. The thought is a fixed 64-D vector (`cos(0.23 i)`), not a model output.

## What is already measured (one device, loopback)

On 2026-12-16, against `neuralese-cli` v4.0.0 on Android aarch64 (Termux, Python 3.14.10):

| Quantity | Result |
| :--- | :--- |
| Health check | `status: ok`, 10 layers, all certified |
| Frame | 52 bytes vs 256 raw = **4.92×** |
| Pack latency | p50 **1.57 ms**, p95 **3.76 ms** (30 iterations) |
| Verify latency | p50 **1.67 ms**, p95 **3.73 ms** (30 iterations) |
| Verify fields | mask `0x03FF`, CHSH `1.4142`, Heyting `729` |
| Second run, 10 iterations | pack p50 **1.00 ms**, verify p50 **1.23 ms** |

Loopback numbers are a lower bound. They will grow with Wi-Fi and JSON overhead; report both.

## Run it

On **phone A** (Termux, from the `neuralese-sdk` release or a local build):

```bash
./neuralese-cli serve-proxy 0.0.0.0:17890
```

Binding `0.0.0.0` exposes an unauthenticated local service. Use a trusted LAN or a hotspot with no other clients, and stop it after the demo. There is no TLS, no auth and no replay protection in NTP frame v0.1 — see [`../NTP.md`](../NTP.md) §9.

Find phone A's address (`ip addr` or the hotspot UI), then on **phone B**:

```bash
python3 measure_ntp_roundtrip.py --url http://192.168.43.1:17890 --iterations 30
```

The script uses only the standard library. Save its JSON output as `demo/results/<date>-<device-a>-<device-b>.json` and add a row to the table below.

## What to report

1. Both device models, OS versions, Termux/Python versions.
2. Network type (hotspot, same router, direct) and whether the phones were on the same subnet.
3. p50/p95 pack and verify latency, iterations, and the exact command.
4. The full JSON output, unedited.
5. Anything that failed — a timeout, a refused connection, a wrong MAC — is part of the result.

## Result log

| Date | Phone A | Phone B | Network | Pack p50 / p95 | Verify p50 / p95 | Output |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-16 | Android aarch64 (loopback) | same device (Python stdlib + `neuralese_sdk.ntp2`) | loopback | 1.27 / 2.23 ms | 1.27 / 1.35 ms | [`results/2026-12-16-android-aarch64-loopback.json`](results/2026-12-16-android-aarch64-loopback.json) |
| — | *second physical phone pending* | — | — | — | — | — |

## What this demo does not prove

- It does not show that a model can think in latent space; the payload is a fixed vector.
- It does not show that NTP is secure; the tag is 64-bit, custom and not constant-time.
- It does not show cross-platform interop; both endpoints run the same binary.
- It is not a substitute for the conformance test vector in [`../NTP.md`](../NTP.md) §8.

A second implementation on phone B — even a 60-line decoder that only checks the frame — would be a stronger result than a second phone running the same binary. That is the Phase 1 target.
