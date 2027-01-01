#!/usr/bin/env python3
"""Build a standalone arXiv .tar.gz for the flagship empirical paper.

The local preprint at paper/flagship_empirical_v1.tex references figures as
`../assets/<name>.png` so it can be compiled from paper/ inside the repo.
For an arXiv upload the main .tex and its figures must be self-contained at the
archive root, so this builder rewrites those references to `assets/<name>` and
stores the tex and figures at the archive root.
"""
from __future__ import annotations

import argparse
import gzip
import io
import re
import tarfile
from pathlib import Path

TEX_REL = Path("paper/flagship_empirical_v1.tex")
INCLUDE_RE = re.compile(r"(\\includegraphics(?:\[[^\]]*\])?)\{([^}]+)\}")


def build_bundle(root: Path, out_path: Path) -> list[str]:
    root = root.resolve()
    tex_path = root / TEX_REL
    tex = tex_path.read_text(encoding="utf-8")
    assets: dict[str, Path] = {}
    rewritten = tex
    for match in INCLUDE_RE.finditer(tex):
        raw = match.group(2)
        if not raw.startswith("../assets/"):
            raise ValueError(f"unexpected graphic path outside ../assets/: {raw}")
        asset_rel = raw[len("../assets/"):]
        asset_path = (tex_path.parent / raw).resolve()
        if not asset_path.is_file():
            raise FileNotFoundError(f"missing figure: {raw}")
        assets[asset_rel] = asset_path
    rewritten = INCLUDE_RE.sub(
        lambda m: f"{m.group(1)}{{assets/{m.group(2)[len('../assets/'):]}}}",
        tex,
    )

    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tf:
                def add_bytes(name: str, data: bytes) -> None:
                    info = tarfile.TarInfo(name=name)
                    info.size = len(data)
                    info.mtime = 0
                    info.mode = 0o644
                    tf.addfile(info, io.BytesIO(data))

                add_bytes("flagship_empirical_v1.tex", rewritten.encode("utf-8"))
                for asset_rel in sorted(assets):
                    add_bytes(f"assets/{asset_rel}", assets[asset_rel].read_bytes())
    return sorted(assets)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    assets = build_bundle(args.root, args.out)
    print(f"wrote {args.out} with flagship_empirical_v1.tex + {len(assets)} figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
