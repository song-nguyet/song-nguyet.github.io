#!/usr/bin/env python3
"""Check relative Markdown links in repo documentation resolve to files/dirs."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)")
SKIP_DIRS = {".git", ".repro", "node_modules", ".relay_atlas_dev_cache", ".relay_atlas_dev_cache_reduced"}


def _markdown_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*.md"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        files.append(path)
    return sorted(files)


def _broken_links(root: Path) -> list[tuple[str, str]]:
    broken: list[tuple[str, str]] = []
    for markdown in _markdown_files(root):
        text = markdown.read_text(encoding="utf-8", errors="ignore")
        for raw_target in LINK_RE.findall(text):
            target = raw_target.strip().strip("<>")
            if not target or target.startswith(("#", "http://", "https://", "mailto:", "//")):
                continue
            path_part = target.split("#", 1)[0]
            if not path_part or any(ch in path_part for ch in ("*", "{", "}")):
                continue
            if path_part.startswith("/"):
                candidate = root / path_part.lstrip("/")
            else:
                candidate = markdown.parent / path_part
            if not candidate.exists():
                broken.append((markdown.relative_to(root).as_posix(), target))
    return broken


class TestDocumentationLinks(unittest.TestCase):
    def test_all_repo_markdown_local_links_resolve(self) -> None:
        broken = _broken_links(REPO_ROOT)
        self.assertEqual(broken, [], f"broken Markdown links: {broken}")


if __name__ == "__main__":
    unittest.main()
