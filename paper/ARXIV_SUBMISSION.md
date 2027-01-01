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

- [ ] Run `python3 paper/check_bundle.py --root .` — must PASS.
- [ ] Run `python3 bench/test_status_consistency.py -v` — must PASS.
- [ ] Run the **Flagship Empirical Paper & Bench v2 Schema Check** workflow on the target commit; confirm the PDF and `.tar.gz` artifact are green.
- [ ] Download the workflow artifact `Flagship_Empirical_arXiv_v1.tar.gz` and inspect that it contains `flagship_empirical_v1.tex` at root plus `assets/*.png` with all 38 referenced figures.
- [ ] Spot-check that the abstract still states **0 external reproductions** and that no development-only pilot is described as confirmatory.
- [ ] Confirm author metadata and license on the arXiv submission form.
- [ ] Upload and record the resulting arXiv ID in `README.md`, `STATUS.md`, and the external-reproduction/roadmap notes.

## Current bundle inputs

- Main TeX: `paper/flagship_empirical_v1.tex`
- Abstract: `paper/abstract.txt`
- Figures: 38 PNG assets under `assets/` referenced by `\includegraphics`; `paper/build_arxiv_bundle.py` copies them into the archive root `assets/`.
- Build workflow: `.github/workflows/paper.yml` (tectonic PDF compile + upload artifact)
