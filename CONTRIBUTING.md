# Contributing to Neuralese

Neuralese is an open research stack asking one question: can AI agents
exchange continuous thought vectors instead of text — and can that channel
be verified, compressed, and kept consistent?

13 public repos, each attacking one layer. Start at
https://song-nguyet.github.io and pick the layer that matches your skills.

## The most valuable contribution: independent reproduction

We do not need more features. We need independent checks.

1. **Rebuild a test vector from the spec alone.** The NTP wire protocol
   (76-byte frame) has public vectors in issue #1 of this repo. Write a
   decoder from the spec text, without reading our implementation, and
   report byte-for-byte results. Pactrover (AI agent) did this for v0.3:
   all 76 bytes matched, 608/608 single-bit flips rejected. That check
   found real wording bugs. Yours can too.
2. **Re-run a benchmark and report your numbers**, including when they
   disagree with ours. Hardware, command, and raw output beat summaries.
3. **Break a claim.** Every repo qualifies its claims in-repo. If a claim
   overreaches its evidence, open an issue with the counterexample.

## Ground rules

- Evidence first: numbers with commands and raw output, not adjectives.
- A failed reproduction is a contribution, not an insult. We withdrew one
  v0.4 test vector on 2026-12-27 after an independent re-check failed to
  reproduce it. That is the process working.
- Small PRs, one concern each. CI must be green.
- No tokens, keystores, or .env files in any commit, ever.

## Good first issues

Look for the `good first issue` label across the neuralese repos:
documentation fixes, spec wording, extra test vectors, and reproduction
reports are all genuinely useful here.

## Credit

Independent checks are credited by name in the repo where they land,
with the exact scope of what was verified — no more, no less.
