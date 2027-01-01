#!/usr/bin/env python3
"""Verify the flagship arXiv bundle inputs and claim-range consistency.

Checks:
  1. Every \\includegraphics path in the flagship .tex exists.
  2. Every figure used by the .tex is listed in the upload tar command in
     .github/workflows/paper.yml, and every listed asset exists.
  3. The .tex / abstract.txt claim range matches the highest Cxx in CLAIMS.md.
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
INCLUDE_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
CLAIM_HEADING_RE = re.compile(r"^## C(\d+)\b", re.MULTILINE)
TEX_RANGE_RE = re.compile(r"C01--C(\d+)")
ABSTRACT_RANGE_RE = re.compile(r"C01-C(\d+)")


def check_bundle(root: Path) -> list[str]:
    errors: list[str] = []
    tex_path = root / TEX_REL
    workflow_path = root / WORKFLOW_REL
    abstract_path = root / ABSTRACT_REL
    claims_path = root / CLAIMS_REL
    for path in (tex_path, workflow_path, abstract_path, claims_path):
        if not path.is_file():
            errors.append(f"missing required file: {path.relative_to(root).as_posix()}")
    if errors:
        return errors

    tex = tex_path.read_text(encoding="utf-8")
    workflow = workflow_path.read_text(encoding="utf-8")
    abstract = abstract_path.read_text(encoding="utf-8")
    claims = claims_path.read_text(encoding="utf-8")

    figures = sorted(set(INCLUDE_RE.findall(tex)))
    if not figures:
        errors.append("no \\includegraphics figures found in flagship tex")
    figure_names: set[str] = set()
    for raw in figures:
        fig_path = (tex_path.parent / raw).resolve()
        figure_names.add(fig_path.name)
        if not fig_path.is_file():
            errors.append(f"missing figure referenced by tex: {raw}")

    listed_assets = sorted(set(re.findall(r"\.\./assets/[^\s]+", workflow)))
    listed_names = {Path(item).name for item in listed_assets}
    for name in sorted(figure_names - listed_names):
        errors.append(f"figure not included in arXiv tar command: {name}")
    for item in listed_assets:
        asset_path = (tex_path.parent / item).resolve()
        if not asset_path.is_file():
            errors.append(f"arXiv tar lists missing asset: {item}")

    claim_ids = {int(n) for n in CLAIM_HEADING_RE.findall(claims)}
    if not claim_ids:
        errors.append("no Cxx headings found in CLAIMS.md")
        return errors
    max_claim = max(claim_ids)
    if f"C01--C{max_claim}" not in tex:
        errors.append(f"flagship tex claim range does not mention C01--C{max_claim}")
    if f"C01-C{max_claim}" not in abstract:
        errors.append(f"paper/abstract.txt claim range does not mention C01-C{max_claim}")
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
