#!/usr/bin/env python3
"""Tests for paper/check_bundle.py."""
from __future__ import annotations

import hashlib
import tarfile
import tempfile
import unittest
from pathlib import Path

from paper import build_arxiv_bundle as bab
from paper import check_bundle as cb


def _fixture(root: Path) -> None:
    (root / "paper").mkdir(parents=True)
    (root / ".github" / "workflows").mkdir(parents=True)
    (root / "paper" / "fig.png").write_bytes(b"png")
    (root / "assets").mkdir()
    (root / "assets" / "fig.png").write_bytes(b"png")
    (root / "paper" / "abstract.txt").write_text(
        "C01-C53\nAll results have zero external empirical reproductions.\n", encoding="utf-8"
    )
    (root / "paper" / "flagship_empirical_v1.tex").write_text(
        "\\author{Song Nguyet}\nPreprint Draft v3.8 (0 External Reproductions)\n"
        "\\includegraphics{../assets/fig.png}\nC01--C53\n",
        encoding="utf-8",
    )
    (root / "paper" / "ARXIV_SUBMISSION.md").write_text(
        "Song Nguyet | CC BY 4.0 | Preprint draft v3.8; 1 figures\n", encoding="utf-8"
    )
    (root / "paper" / "build_arxiv_bundle.py").write_text("# builder\n", encoding="utf-8")
    (root / ".github" / "workflows" / "paper.yml").write_text(
        "python3 paper/build_arxiv_bundle.py --out Flagship_Empirical_arXiv_v1.tar.gz\n", encoding="utf-8"
    )
    (root / "CLAIMS.md").write_text("## C01 — test\n\n## C53 — test\n", encoding="utf-8")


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
                "no builder here\n", encoding="utf-8"
            )
            errors = cb.check_bundle(root)
            self.assertTrue(any("does not invoke" in e for e in errors))

    def test_claim_range_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _fixture(root)
            (root / "CLAIMS.md").write_text("## C01 — test\n\n## C54 — newer\n", encoding="utf-8")
            errors = cb.check_bundle(root)
            self.assertTrue(any("C01--C54" in e for e in errors))
            self.assertTrue(any("C01-C54" in e for e in errors))

    def test_cited_claim_missing_from_ledger_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _fixture(root)
            (root / "paper" / "flagship_empirical_v1.tex").write_text(
                "\\author{Song Nguyet}\nPreprint Draft v3.8 (0 External Reproductions)\n"
                "\\includegraphics{../assets/fig.png}\nC01--C53 C99\n",
                encoding="utf-8",
            )
            errors = cb.check_bundle(root)
            self.assertTrue(any("C99" in e for e in errors))

    def test_arxiv_metadata_drift_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _fixture(root)
            (root / "paper" / "ARXIV_SUBMISSION.md").write_text(
                "Preprint draft v3.7; 2 figures\n", encoding="utf-8"
            )
            errors = cb.check_bundle(root)
            self.assertTrue(any("draft version" in e for e in errors))
            self.assertTrue(any("figure count" in e for e in errors))

    def test_builder_is_byte_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _fixture(root)
            first = root / "a.tar.gz"
            second = root / "b.tar.gz"
            bab.build_bundle(root, first)
            bab.build_bundle(root, second)
            self.assertEqual(
                hashlib.sha256(first.read_bytes()).hexdigest(),
                hashlib.sha256(second.read_bytes()).hexdigest(),
            )

    def test_builder_rewrites_paths_and_embeds_assets_at_root(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _fixture(root)
            out = root / "bundle.tar.gz"
            assets = bab.build_bundle(root, out)
            self.assertEqual(assets, ["fig.png"])
            with tarfile.open(out, "r:gz") as tf:
                names = sorted(tf.getnames())
                self.assertEqual(
                    names,
                    ["assets/fig.png", "flagship_empirical_v1.tex"],
                )
                tex = tf.extractfile("flagship_empirical_v1.tex").read().decode("utf-8")
                self.assertIn("\\includegraphics{assets/fig.png}", tex)
                self.assertNotIn("../assets", tex)


if __name__ == "__main__":
    unittest.main()
