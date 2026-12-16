# Contributing to Neuralese

**Status: Baseline 2026 freeze.** `v5.0.0` is under a **90-day moratorium** announced 2026-12-15; Phase 0 ends **31 December 2026**. No new Decalogy layer or grand-monograph v6 rename until Baseline 2026 has ≥3 external reproductions and DOIs (see [ROADMAP.md](ROADMAP.md)). During the freeze we accept fixes, reproductions, benchmark reports, translations, and documentation corrections — **not** new layers, renames, or speculative headline numbers.

Thank you for taking the time to check the work. The most useful contribution right now is not another feature: it is an independent reproduction, a failed reproduction, or a concrete benchmark result.

## The three rules

1. **Evidence before claims.** Every headline number must have a row in [CLAIMS.md](CLAIMS.md) with a script, seed, artifact path, status, and stated limitation. If you change a number, update its row and say what changed.
2. **No self-scored wins.** We do not declare "#1" on a benchmark we designed. Third-party results are marked as external; self-reported results stay marked as self-reported until someone reruns them.
3. **Security reports are private.** Do not open a public issue for a vulnerability. Follow [SECURITY.md](SECURITY.md).

## Ways to help

### 1. Reproduce a result (highest value)

Start with the three headline JKO results:

```bash
git clone https://github.com/song-nguyet/song-nguyet.github.io.git
cd song-nguyet.github.io
make repro
```

Then open a **Reproduction report** issue with the template in `.github/ISSUE_TEMPLATE/reproducibility_report.yml`. Include the claim ID, your environment, exact commands, observed vs claimed numbers, logs/artifact links, and whether you consent to have the verdict published. A clean failure is valuable; do not “fix” a claim to match your run.

### 2. Submit a benchmark result

Use the **Benchmark submission** issue template. Report fidelity, compute/cost, covert-channel survival, bandwidth, and firewall retention separately — not only a composite score. State seeds, confidence intervals, split, model revisions, licences, and hardware. `NeuraleseBench v2` (open harness, task cards, JSON schema, ≥8 models, ≥5 baselines) is a Phase 1 deliverable; until it lands, submissions are reviewed manually and marked **self-reported**.

### 3. Fix a bug or improve tooling

- Reproduce the bug on a clean checkout first.
- Include the smallest failing command and the exact environment.
- Keep changes small and focused; avoid drive-by refactors in the same PR.
- Add or update a test where the repository has a test suite.
- If the change affects a headline claim, update [CLAIMS.md](CLAIMS.md) in the same PR and attach before/after output.

Useful test commands:

| Repository | Command |
| :--- | :--- |
| `jko-neuralese` | `cargo test --release` · `python3 repro/run.py` from this hub |
| `neuralese-stego-sspj` | `PYTHONPATH=src python3 -m unittest discover -s tests -v` |
| `holoneuralese` | `PYTHONPATH=src python3 -m unittest discover -s tests -v` |
| `axiom-latentshark` | `cargo test --release` · `./target/release/axiom-shark verify-all ./artifacts` |
| `sheaf-neuralese` | `cargo test --release` · `./target/release/sheaf-cli verify-all ./artifacts` |
| `neuralese-sdk` | `cargo test --release` · `./target/release/neuralese-cli verify-all ./artifacts` |

### 4. Documentation, translation, and explanations

Bilingual English/Vietnamese docs are welcome. Plain-language explanations that separate **measured**, **demo**, **formal model**, and **conjecture** are especially useful. If you find an overclaim, open a bug/docs issue rather than quietly editing it.

### 5. Red-team the firewall

Phase 2 includes an open attack/defence challenge for STMS vs SSPJ. If you have an adaptive attack, a false-positive case, or a real traffic capture, see [SECURITY.md](SECURITY.md) first and then use the reproduction/benchmark templates. Do not test against systems you do not own or have permission to test.

## Before opening a pull request

- [ ] I searched existing issues and [CLAIMS.md](CLAIMS.md).
- [ ] The change respects the 90-day freeze (fix/docs/repro only; no new layer or grand-monograph rename).
- [ ] I ran the relevant tests or reproduction command and pasted the output.
- [ ] If a headline claim changed, I updated its CLAIMS.md row (script, seed, artifact, status, scope) and explained the change.
- [ ] I removed secrets, tokens, personal data, and third-party confidential material.
- [ ] I did not add a new dependency without a licence check.
- [ ] I agree that code contributions are licensed under MIT and documentation/figures under CC BY 4.0, consistent with [LICENSE](LICENSE) and [LICENSE-CONTENT](LICENSE-CONTENT).

A Developer Certificate of Origin sign-off (`git commit -s`) is welcome but not required.

## Pull request style

- Keep the title imperative and scoped: `fix(relay): handle missing cache entry`.
- Explain *why* in the description, not only *what*.
- Link the issue or claim ID.
- Do not mix formatting-only churn with behaviour changes.
- Maintainers may ask for a smaller PR or a reproduction before review.

## Review and response

This is a small, unfunded research project. Reviews are best-effort; a response may take several days. Security reports are handled under [SECURITY.md](SECURITY.md). By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Licence of contributions

- **Code** (scripts, Rust, Python, configuration, tests): MIT, as in [LICENSE](LICENSE).
- **Text, figures, tables, video, and documentation**: CC BY 4.0, as in [LICENSE-CONTENT](LICENSE-CONTENT).
- **Third-party assets and model weights** remain under their own licences; do not relicense them in a contribution.

If you are unsure which licence applies, ask in the issue before contributing.
