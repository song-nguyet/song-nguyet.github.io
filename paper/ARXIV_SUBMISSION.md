# arXiv #1 submission pack — Flagship Empirical Preprint

**Status:** ready for final human review/upload; not submitted yet.
**Paper:** [`flagship_empirical_v1.tex`](flagship_empirical_v1.tex) · **Abstract:** [`abstract.txt`](abstract.txt) · **Bundle check:** [`check_bundle.py`](check_bundle.py)

## Metadata for the arXiv form

| Field | Suggested value |
| :--- | :--- |
| **Title** | Cross-Family Continuous Latent Relay: Gains, Causal Audits, Contextual Failures, Adaptive Red-Teaming, and Forward-Secret Framing |
| **Authors** | Song Nguyet (`@song-nguyet`) |
| **Primary category** | `cs.LG` |
| **Cross-list** | `cs.CL`, `cs.CR`, `cs.AI` |
| **License** | CC BY 4.0 for paper text/figures; code MIT |
| **Comments** | Preprint draft v3.8; 38 figures; 0 external independent reproductions; reproducible artifacts at https://song-nguyet.github.io/ |
| **MSC/ACM note** | Not required for cs.LG |

## Claims and scope to keep accurate

- The paper covers claims **C01–C56** from [`CLAIMS.md`](../CLAIMS.md).
- Every empirical result is author-run and **external independent reproductions remain 0**.
- Development-only pre-freeze pilots (C48, C51, C53, C54) must stay labeled development-only and never as confirmatory results.
- C50/C52/C55/C56 lack local PyTorch reference parity; disclose that in the paper/rebuttal if asked.
- Formal studios (layers VI–X) are synthetic formal models, not empirical LLM evidence.
- NTP v0.4 is unauthenticated without a PSK and not post-quantum; NTP v0.5 proof scope is stated in the paper.

## Building the archive

```bash
python3 paper/build_arxiv_bundle.py --root . --out Flagship_Empirical_arXiv_v1.tar.gz
```

This writes a self-contained archive with the main `.tex` at the root and figures under `assets/`; graphic references are rewritten from `../assets/...` to `assets/...`. The paper workflow also extracts the archive to a temp directory and compiles it standalone with tectonic before uploading the artifact.

## Pre-upload checks

- [x] Run `python3 paper/check_bundle.py --root .` — PASS.
- [x] Run `python3 bench/test_status_consistency.py -v` — PASS.
- [x] Run the **Flagship Empirical Paper & Bench v2 Schema Check** workflow on the target commit; confirmed green (run `53097104141`).
- [x] Download the workflow artifact `Flagship_Empirical_arXiv_v1.tar.gz` and inspect contents (`flagship_empirical_v1.tex` + 38 `assets/*.png`, 39 entries).
- [x] Spot-check that the abstract still states **0 external reproductions** and that no development-only pilot is described as confirmatory (enforced by `paper/check_bundle.py`).
- [x] Confirm author metadata and license on the arXiv submission form (Song Nguyet; CC BY 4.0 / MIT; checked by `paper/check_bundle.py`).
- [ ] Upload and record the resulting arXiv ID in `README.md`, `STATUS.md`, and the external-reproduction/roadmap notes.

## Latest CI artifact check (2027-01-01)

Downloaded the `flagship-empirical-paper-v1` artifact from paper workflow run [`53097104141`](https://github.com/song-nguyet/song-nguyet.github.io/actions/runs/53097104141):

- `Flagship_Cross_Family_Latent_Relay_v1.pdf` — 4.6 MB, SHA-256 `bf6559d059f29b700f50f8961803a46a99ff9079869169878dbc27e6c29345e4`
- `Flagship_Empirical_arXiv_v1.tar.gz` — 4.1 MB, SHA-256 `1a515bf42450a159bd2c9143ff4824948f429cafed12d7be8c8690a5b0dd319d`
- Archive contents: `flagship_empirical_v1.tex` at root + `assets/*.png`; 39 entries (main tex + 38 figures).

## Current bundle inputs

- Main TeX: `paper/flagship_empirical_v1.tex`
- Abstract: `paper/abstract.txt`
- Figures: 38 PNG assets under `assets/` referenced by `\includegraphics`; `paper/build_arxiv_bundle.py` copies them into the archive root `assets/`.
- Build workflow: `.github/workflows/paper.yml` (tectonic PDF compile + upload artifact)
