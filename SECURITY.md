# Security Policy

## Supported versions

| Version / surface | Status | Notes |
| :--- | :--- | :--- |
| `song-nguyet.github.io` `main` | Supported | Hub site, reproduction harness, docs |
| Neuralese Baseline `v5.0.0` (all 13 ecosystem repos) | Supported for fixes | 90-day freeze from 2026-12-15; patch releases only |
| Older tags and pre-`v5.0.0` releases | Unsupported | May contain known issues; upgrade before reporting |
| `neuralese-pocket-lab` `v4.0.10` APK | Supported | Current offline Android build with hardened WebView; hash in [CLAIMS.md](CLAIMS.md) C13; report the exact APK SHA-256 |
| `neuralese-pocket-lab` `v4.0.0`–`v4.0.9` APKs | Supported for fixes | Upgrade to `v4.0.10`; report the exact APK SHA-256 |
| `neuralese-pocket-lab` `v3.0.0` and earlier APKs | Unsupported | May contain known issues; upgrade before reporting |
| `neuralese-sdk` `v4.3.0` | Supported for fixes | Wheel/sdist/CLI/PDF on the GitHub release; PyPI publication pending (see `neuralese-sdk/PYPI.md`) |
| `neuralese-sdk` `v4.2.0` and earlier | Unsupported | Upgrade to `v4.3.0` before reporting |

## Reporting a vulnerability

**Do not open a public issue, discussion, or pull request for a security vulnerability.**

Use GitHub's private vulnerability reporting for this repository:

**https://github.com/song-nguyet/song-nguyet.github.io/security/advisories/new**

If that link is unavailable, contact the maintainer privately through GitHub ([@song-nguyet](https://github.com/song-nguyet)) and ask for a private channel. Do not include exploit details in a public message.

Please include:

- affected repository, tag/commit, and component (Rust CLI, Python bridge, MCP server, HTTP proxy, APK, `.safetensors` loader, CI, hub site);
- impact and realistic attack scenario, including whether the attacker is local, on the same network, or has model/file access;
- exact reproduction steps, commands, and a minimal proof of concept if safe to share;
- environment (OS, architecture, Python/Rust/Android versions);
- whether the issue is already public or under embargo elsewhere;
- your preferred disclosure timeline and whether you want attribution.

## What is in scope

- Memory-safety, parsing, or denial-of-service bugs in the Rust/Python code, especially untrusted `.safetensors`, `.npcap`, tokenizer, or JSON inputs.
- Authentication, sandboxing, path traversal, or request-smuggling issues in the local HTTP proxy (`127.0.0.1:17890`), MCP stdio server, or bridge.
- APK issues: exported components, unsafe WebView settings, local file exposure, signature/update problems.
- Supply-chain issues in our workflows or release artifacts.
- Privacy leaks: unexpected network calls, telemetry, or data exfiltration from tools advertised as local/offline.
- Weaknesses in the **defensive** claims of SSPJ/STMS that let a realistic adversary bypass the firewall or recover covert payloads. This is dual-use research; report it privately so we can coordinate a fix and a public write-up.

## What is not a security vulnerability

- A disagreement with a scientific claim or a number that does not reproduce. Use the **Reproduction report** issue template and [CLAIMS.md](CLAIMS.md).
- A benchmark result you consider weak, or a missing feature.
- Theoretical AI-safety concerns with no concrete exploit against this code. Open a normal issue or write to the maintainer.
- Vulnerabilities in third-party dependencies or model weights with no project-specific impact. Report them upstream; tell us if our pinned version is affected.
- Testing against systems, accounts, or devices you do not own or have explicit permission to test.

## Our process

- We aim to acknowledge a private report within **5 business days**.
- We will investigate, agree on a severity and disclosure plan with you, and credit you if you wish.
- We target a fix or mitigation within **90 days** for confirmed high-severity issues, sooner where practical. Complex research-integrity issues may take longer; we will say so.
- We do not currently offer a bug bounty. We can offer public credit and a coordinated write-up.
- Please give us a reasonable chance to fix the issue before publishing. We will not pursue good-faith research conducted within this policy.

## Safe harbour

We consider good-faith security research to be authorised when it:

- stays within accounts, devices, and data you own or have permission to test;
- avoids privacy violations, destruction of data, and disruption of others;
- uses the minimum access needed to demonstrate the issue;
- reports privately and gives us time to respond.

This policy does not authorise testing third-party services, model providers, or other people's devices.

## Operational security notes

- The HTTP proxy and MCP server are designed for **loopback/local use**. Do not expose them to an untrusted network without an authenticated reverse proxy and network controls.
- Treat model weights, tokenizers, and `.safetensors` files from untrusted sources as hostile input.
- The Android app is advertised as offline; verify network behaviour yourself if your threat model requires it.
- Latent steganography and relay tooling are dual-use. Use them only where you have authorisation and comply with applicable law.
