#!/usr/bin/env python3
"""Build the pinned Hugging Face input cache for ``make repro``.

This helper is called by ``repro/run.py`` only when a pinned cache file is
missing or fails its SHA-256 check. It deliberately reuses the *pinned*
download helpers from the released ``jko-neuralese`` and
``neuralese-stego-sspj`` sources instead of reimplementing the BPE matching
logic. All Hugging Face URLs point at immutable commit revisions, and every
resulting file is checked against the hashes in ``baseline_v5_metrics.json``.

Usage (normally via run.py):

    TMPDIR=/path/to/.repro/cache \
    python3 repro/bootstrap_cache.py \
        --jko-dir .repro/src/jko-neuralese \
        --stego-dir .repro/src/neuralese-stego-sspj \
        --cache-dir .repro/cache \
        --config repro/baseline_v5_metrics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

CHUNK = 4 * 1024 * 1024
PROGRESS_EVERY = 32 * 1024 * 1024
USER_AGENT = "neuralese-repro/1.0 (baseline v5.0.0)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def human(n: int) -> str:
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{n} B"


def download_file(url: str, dest: Path, expected_sha: str, expected_size: int) -> None:
    """Download one immutable file, atomically, and verify size + SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.stat().st_size == expected_size and sha256_file(dest) == expected_sha:
            print(f"[cache] present  {dest.name} ({human(expected_size)})")
            return
        print(f"[cache] invalid  {dest.name}; removing and re-downloading")
        dest.unlink()

    tmp = dest.with_name(dest.name + ".part")
    if tmp.exists():
        tmp.unlink()

    print(f"[cache] download {url}")
    print(f"[cache]          -> {dest} ({human(expected_size)} expected)")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    t0 = time.time()
    written = 0
    next_report = PROGRESS_EVERY
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as f:
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                f.write(chunk)
                written += len(chunk)
                if written >= next_report:
                    elapsed = max(time.time() - t0, 1e-6)
                    print(
                        f"[cache]          {human(written)} / {human(expected_size)} "
                        f"({written / elapsed / 1024 / 1024:.1f} MiB/s)"
                    )
                    next_report += PROGRESS_EVERY
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise

    size = dest.stat().st_size
    digest = sha256_file(dest)
    if size != expected_size or digest != expected_sha:
        dest.unlink()
        raise SystemExit(
            f"[cache] ERROR: {dest.name} failed pinned verification\n"
            f"  expected size={expected_size} sha256={expected_sha}\n"
            f"  actual   size={size} sha256={digest}\n"
            "The upstream file or cache is corrupt. Re-run after clearing .repro/cache."
        )
    print(f"[cache] verified {dest.name} sha256={digest[:16]}…")


def expected_entry(config: dict, rel_path: str) -> dict:
    for item in config["pinned_inputs"]:
        if item["path"] == rel_path:
            return item
    raise SystemExit(f"baseline config has no pinned input entry for {rel_path}")


def verify_generated(path: Path, entry: dict) -> None:
    if not path.exists():
        raise SystemExit(f"[cache] ERROR: expected {path} was not created")
    size = path.stat().st_size
    digest = sha256_file(path)
    if size != entry["size"] or digest != entry["sha256"]:
        raise SystemExit(
            f"[cache] ERROR: generated {path.name} does not match the pinned baseline\n"
            f"  expected size={entry['size']} sha256={entry['sha256']}\n"
            f"  actual   size={size} sha256={digest}"
        )
    print(f"[cache] verified {path.name} sha256={digest[:16]}…")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jko-dir", required=True, type=Path)
    parser.add_argument("--stego-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    hf = config["hf_revisions"]
    qwen = hf["Qwen/Qwen2.5-0.5B"]
    gpt2 = hf["openai-community/gpt2"]
    smol = hf["HuggingFaceTB/SmolLM2-135M"]

    # The released download helpers use TMPDIR to place their .npy/.json cache.
    # run.py sets this too; set it here so the helper is safe to call directly.
    os.environ["TMPDIR"] = str(args.cache_dir.resolve())
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    # Import the exact pinned helper code. Paths are inserted explicitly so
    # this works from a clean checkout regardless of the caller's cwd.
    sys.path.insert(0, str((args.stego_dir / "src").resolve()))
    sys.path.insert(0, str((args.jko_dir / "python").resolve()))

    import neuralese_stego.cross_family_qwen_smollm as cfq  # type: ignore
    import pentalogy_3llm_empirical as pt  # type: ignore

    # Point every helper at the immutable Hugging Face revisions. Both the
    # stego module and the pentalogy module hold imported copies of these names.
    for module in (cfq, pt):
        module.QWEN25_SAFETENSORS = qwen["model_safetensors"]
        module.QWEN25_TOKENIZER = qwen["tokenizer_json"]
        module.SMOLLM2_SAFETENSORS = smol["model_safetensors"]
        module.SMOLLM2_TOKENIZER = smol["tokenizer_json"]
        if hasattr(module, "GPT2_SAFETENSORS"):
            module.GPT2_SAFETENSORS = gpt2["model_safetensors"]
        if hasattr(module, "GPT2_TOKENIZER"):
            module.GPT2_TOKENIZER = gpt2["tokenizer_json"]

    array_dir = args.cache_dir / "cross_family_safetensors_v2"
    array_dir.mkdir(parents=True, exist_ok=True)
    smol_dir = args.cache_dir / "smollm2_safetensors_cache"

    # 1. Direct, immutable downloads used by the full 30-layer engine.
    for name in ("model.safetensors", "tokenizer.json"):
        entry = expected_entry(config, f"smollm2_safetensors_cache/{name}")
        download_file(entry["url"], smol_dir / name, entry["sha256"], entry["size"])

    # 2. Three-way BPE vocabulary intersection (4,015 shared words at 16,384 rows).
    matched_path = array_dir / "matched3_16384.json"
    matched_entry = expected_entry(config, "cross_family_safetensors_v2/matched3_16384.json")
    if matched_path.exists() and sha256_file(matched_path) == matched_entry["sha256"]:
        print(f"[cache] present  {matched_path.name} ({matched_entry['size']} bytes)")
    else:
        if matched_path.exists():
            matched_path.unlink()
        print("[cache] building 3-way BPE vocabulary intersection (16,384 rows) …")
        triples = pt.load_3way_matched_bpe_words(16384)
        print(f"[cache] matched {len(triples)} shared BPE words")
    verify_generated(matched_path, matched_entry)

    # 3. First 16,384 pretrained embedding rows from each model, in the exact
    #    dtype handling used by the released scripts.
    qwen_path = array_dir / "qwen25_05b_emb_16384.npy"
    qwen_entry = expected_entry(config, "cross_family_safetensors_v2/qwen25_05b_emb_16384.npy")
    if qwen_path.exists() and sha256_file(qwen_path) == qwen_entry["sha256"]:
        print(f"[cache] present  {qwen_path.name}")
    else:
        if qwen_path.exists():
            qwen_path.unlink()
        print("[cache] fetching Qwen2.5-0.5B BF16 embedding rows 0..16383 …")
        cfq.fetch_safetensors_rows_bf16(
            qwen["model_safetensors"], "model.embed_tokens.weight", 16384, "qwen25_05b_emb"
        )
    verify_generated(qwen_path, qwen_entry)

    gpt2_path = array_dir / "gpt2_768d_f32_16384.npy"
    gpt2_entry = expected_entry(config, "cross_family_safetensors_v2/gpt2_768d_f32_16384.npy")
    if gpt2_path.exists() and sha256_file(gpt2_path) == gpt2_entry["sha256"]:
        print(f"[cache] present  {gpt2_path.name}")
    else:
        if gpt2_path.exists():
            gpt2_path.unlink()
        print("[cache] fetching GPT-2 F32 wte rows 0..16383 …")
        pt.fetch_gpt2_rows_f32(16384)
    verify_generated(gpt2_path, gpt2_entry)

    smol_emb_path = array_dir / "smollm2_135m_emb_16384.npy"
    smol_emb_entry = expected_entry(config, "cross_family_safetensors_v2/smollm2_135m_emb_16384.npy")
    if smol_emb_path.exists() and sha256_file(smol_emb_path) == smol_emb_entry["sha256"]:
        print(f"[cache] present  {smol_emb_path.name}")
    else:
        if smol_emb_path.exists():
            smol_emb_path.unlink()
        print("[cache] fetching SmolLM2-135M BF16 embedding rows 0..16383 …")
        cfq.fetch_safetensors_rows_bf16(
            smol["model_safetensors"], "model.embed_tokens.weight", 16384, "smollm2_135m_emb"
        )
    verify_generated(smol_emb_path, smol_emb_entry)

    print("[cache] all pinned inputs present and verified")


if __name__ == "__main__":
    main()
