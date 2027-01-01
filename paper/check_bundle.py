#!/usr/bin/env python3
"""Verify the flagship arXiv bundle inputs and claim-range consistency.

Checks:
  1. Every \\includegraphics path in the flagship .tex exists.
  2. The arXiv builder script exists and the paper workflow uses it to create
     the upload tar from the figures referenced by the .tex.
  3. The .tex / abstract.txt claim range matches the highest Cxx in CLAIMS.md,
     and every Cxx identifier cited in either file exists in CLAIMS.md.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

TEX_REL = Path("paper/flagship_empirical_v1.tex")
WORKFLOW_REL = Path(".github/workflows/paper.yml")
ABSTRACT_REL = Path("paper/abstract.txt")
CLAIMS_REL = Path("CLAIMS.md")
METADATA_REL = Path("paper/ARXIV_SUBMISSION.md")
INCLUDE_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
CLAIM_HEADING_RE = re.compile(r"^## C(\d+)\b", re.MULTILINE)
TEX_RANGE_RE = re.compile(r"C01--C(\d+)")
ABSTRACT_RANGE_RE = re.compile(r"C01-C(\d+)")
TEX_VERSION_RE = re.compile(r"Preprint Draft v([0-9.]+)")
META_VERSION_RE = re.compile(r"Preprint draft v([0-9.]+)")
META_FIGURES_RE = re.compile(r"(\d+) figures")


def check_bundle(root: Path) -> list[str]:
    errors: list[str] = []
    tex_path = root / TEX_REL
    workflow_path = root / WORKFLOW_REL
    abstract_path = root / ABSTRACT_REL
    claims_path = root / CLAIMS_REL
    metadata_path = root / METADATA_REL
    for path in (tex_path, workflow_path, abstract_path, claims_path, metadata_path):
        if not path.is_file():
            errors.append(f"missing required file: {path.relative_to(root).as_posix()}")
    if errors:
        return errors

    tex = tex_path.read_text(encoding="utf-8")
    workflow = workflow_path.read_text(encoding="utf-8")
    abstract = abstract_path.read_text(encoding="utf-8")
    claims = claims_path.read_text(encoding="utf-8")
    metadata = metadata_path.read_text(encoding="utf-8")

    figures = sorted(set(INCLUDE_RE.findall(tex)))
    if not figures:
        errors.append("no \\includegraphics figures found in flagship tex")
    for raw in figures:
        fig_path = (tex_path.parent / raw).resolve()
        if not fig_path.is_file():
            errors.append(f"missing figure referenced by tex: {raw}")

    builder = root / "paper" / "build_arxiv_bundle.py"
    if not builder.is_file():
        errors.append("missing paper/build_arxiv_bundle.py")
    if "paper/build_arxiv_bundle.py" not in workflow or "Flagship_Empirical_arXiv_v1.tar.gz" not in workflow:
        errors.append("paper workflow does not invoke paper/build_arxiv_bundle.py")

    claim_ids = {int(n) for n in CLAIM_HEADING_RE.findall(claims)}
    if not claim_ids:
        errors.append("no Cxx headings found in CLAIMS.md")
        return errors
    max_claim = max(claim_ids)
    if f"C01--C{max_claim}" not in tex:
        errors.append(f"flagship tex claim range does not mention C01--C{max_claim}")
    if f"C01-C{max_claim}" not in abstract:
        errors.append(f"paper/abstract.txt claim range does not mention C01-C{max_claim}")
    cited = {int(n) for n in re.findall(r"\bC(\d{2})\b", tex + "\n" + abstract)}
    unknown = sorted(cited - claim_ids)
    if unknown:
        errors.append("paper cites claims missing from CLAIMS.md: " + ", ".join(f"C{n:02d}" for n in unknown))

    version_match = TEX_VERSION_RE.search(tex)
    meta_version = META_VERSION_RE.search(metadata)
    if version_match and meta_version and version_match.group(1) != meta_version.group(1):
        errors.append(
            f"ARXIV_SUBMISSION.md draft version v{meta_version.group(1)} != tex v{version_match.group(1)}"
        )
    meta_figures = META_FIGURES_RE.search(metadata)
    if meta_figures and int(meta_figures.group(1)) != len(figures):
        errors.append(
            f"ARXIV_SUBMISSION.md figure count {meta_figures.group(1)} != tex {len(figures)}"
        )
    normalized_abstract = " ".join(abstract.split()).lower()
    if "zero external empirical reproductions" not in normalized_abstract:
        errors.append("abstract.txt must state zero external empirical reproductions")
    if "0 External Reproductions" not in tex:
        errors.append("flagship tex must state 0 External Reproductions")
    if "Song Nguyet" not in metadata or "Song Nguyet" not in tex:
        errors.append("author metadata must contain Song Nguyet in both metadata and tex")
    if "CC BY 4.0" not in metadata:
        errors.append("ARXIV_SUBMISSION.md must record the CC BY 4.0 license")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args(argv)
    errors = check_bundle(args.root.resolve())
    if errors:
        print("PAPER BUNDLE CHECK — FAIL")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("PAPER BUNDLE CHECK — PASS")
    print("  figures, arXiv tar assets, and claim ranges are consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
