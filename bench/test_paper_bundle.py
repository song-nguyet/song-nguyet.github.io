#!/usr/bin/env python3
"""Tests for paper/check_bundle.py."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from paper import check_bundle as cb


def _fixture(root: Path) -> None:
    (root / "paper").mkdir(parents=True)
    (root / ".github" / "workflows").mkdir(parents=True)
    (root / "paper" / "fig.png").write_bytes(b"png")
    (root / "assets").mkdir()
    (root / "assets" / "fig.png").write_bytes(b"png")
    (root / "paper" / "flagship_empirical_v1.tex").write_text(
        "\\includegraphics{../assets/fig.png}\nC01--C53\n", encoding="utf-8"
    )
    (root / "paper" / "abstract.txt").write_text("C01-C53\n", encoding="utf-8")
    (root / ".github" / "workflows" / "paper.yml").write_text(
        "tar -czf out.tar.gz -C paper tex ../assets/fig.png\n", encoding="utf-8"
    )
    (root / "CLAIMS.md").write_text("## C53 — test\n", encoding="utf-8")


class TestPaperBundle(unittest.TestCase):
    def test_valid_bundle_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _fixture(root)
            self.assertEqual(cb.check_bundle(root), [])

    def test_missing_figure_and_tar_entry_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _fixture(root)
            (root / "assets" / "fig.png").unlink()
            self.assertTrue(any("missing figure" in e for e in cb.check_bundle(root)))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _fixture(root)
            (root / ".github" / "workflows" / "paper.yml").write_text(
                "no assets here\n", encoding="utf-8"
            )
            errors = cb.check_bundle(root)
            self.assertTrue(any("not included in arXiv tar" in e for e in errors))

    def test_claim_range_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _fixture(root)
            (root / "CLAIMS.md").write_text("## C54 — newer\n", encoding="utf-8")
            errors = cb.check_bundle(root)
            self.assertTrue(any("C01--C54" in e for e in errors))
            self.assertTrue(any("C01-C54" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
