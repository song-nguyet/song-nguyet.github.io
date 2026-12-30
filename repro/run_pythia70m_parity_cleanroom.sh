#!/usr/bin/env bash
# Clean-room PyTorch / Transformers reference parity verifier for the pure-NumPy
# `Pythia70MEngine` (`jko-neuralese/python/gpt_neox_streaming.py`) against the pinned
# `EleutherAI/pythia-70m` checkpoint (`bench/dev/pythia70m_checkpoint_manifest.json`).
#
# IMPORTANT HONESTY BOUNDARY:
#   - Running this engineering parity check on an author or CI PyTorch host verifies
#     numerical forward/greedy parity (`atol=5e-4, rtol=5e-4`) between `Pythia70MEngine`
#     and Hugging Face `GPTNeoXForCausalLM`; it does NOT constitute an external
#     independent empirical reproduction of any C01-C56 claim.
#   - Do NOTrun this on Android Termux without PyTorch/Transformers installed.
set -euo pipefail

HUB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${HUB_ROOT}/bench/dev/pythia70m_checkpoint_manifest.json"
JKO_DIR="${NEURALESE_JKO_DIR:-${HUB_ROOT}/../jko-neuralese}"
PARITY_SCRIPT="${JKO_DIR}/python/check_pythia70m_parity.py"
WORK_BASE="${TMPDIR:-/tmp}"
MODEL_DIR="${PYTHIA70M_MODEL_DIR:-${WORK_BASE}/pythia_70m_cleanroom}"
OUT_JSON="${1:-${WORK_BASE}/pythia70m_parity_report.json}"

if [[ ! -f "${MANIFEST}" ]]; then
  echo "ERROR: Missing pinned manifest at ${MANIFEST}" >&2
  exit 1
fi
if [[ ! -f "${PARITY_SCRIPT}" ]]; then
  echo "ERROR: Missing ${PARITY_SCRIPT}; clone https://github.com/song-nguyet/jko-neuralese.git next to this repo or set NEURALESE_JKO_DIR." >&2
  exit 1
fi

mkdir -p "${MODEL_DIR}"

python3 - "${MANIFEST}" "${MODEL_DIR}" <<'PY'
import hashlib, json, sys, urllib.request
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
model_dir = Path(sys.argv[2])
rev = manifest["revision"]
repo = manifest["repo_id"]

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()

for fn, meta in manifest["files"].items():
    exp = meta["sha256"]
    dst = model_dir / fn
    if dst.is_file() and sha256_file(dst) == exp:
        print(f"[parity-prep] Cached & verified {fn} ({exp[:16]}...)")
        continue
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{fn}"
    print(f"[parity-prep] Downloading {url} ...")
    part = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, part)
    got = sha256_file(part)
    if got != exp:
        part.unlink(missing_ok=True)
        raise SystemExit(f"SHA-256 mismatch for {fn}: expected {exp}, got {got}")
    part.replace(dst)
    print(f"[parity-prep] Verified {fn} ({got[:16]}...)")
PY

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 "${PARITY_SCRIPT}" \
    --model-dir "${MODEL_DIR}" \
    --manifest "${MANIFEST}" \
    --atol 5e-4 \
    --rtol 5e-4 \
    --threads 1 \
  | tee "${OUT_JSON}"

echo "[parity-done] Wrote reference parity JSON -> ${OUT_JSON}"
