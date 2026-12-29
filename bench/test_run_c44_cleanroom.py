#!/usr/bin/env python3
"""Mocked-execution tests for the isolated C44 clean-room runner.

A fake ``command_runner`` records argv and fabricates tiny ``.npz`` caches
and a fixture report JSON.  No real extractor ever runs, no network is
used (pre-staged HF files are tiny fixture bytes whose SHA-256/size are
in the fixture manifest), and the only real subprocesses are ``git``
operations against tiny fixture repositories built in a temp dir.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(REPO_ROOT / "repro") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "repro"))

from run_c44_cleanroom import (  # noqa: E402
    _BlockedError,
    _ensure_pinned_clone,
    _isolated_env,
    main,
    run_cleanroom,
)

QWEN_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
SMOLLM2_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
STEGO_REF_PLACEHOLDER = None  # filled from fixture stego repo

SPLIT_FILES = [
    "relay_contextual_audit_v2.json",
    "relay_oot_paraphrase_v1.json",
    "relay_neutral_align_v1.json",
]
AGGREGATE_KEYS = {
    "H1": "H1_ctx_anc_S18_Q12_minus_Q20_dsym",
    "H2": "H2_neg_pol_S18_Q12_minus_Q20_dsym",
    "H3": "H3_v2_S12_orth_Q12_dsym",
    "H4": "H4_v2_S18_Q12_minus_nosnd_logp",
}
EXPECTED = {
    "H1": {"mean": 2.684169, "ci95_low": 2.537794, "ci95_high": 2.830544,
           "positive_seeds": 5, "supported": True},
    "H2": {"mean": 0.344603, "ci95_low": 0.177162, "ci95_high": 0.512044,
           "positive_seeds": 5, "supported": True},
    "H3": {"mean": 1.464513, "ci95_low": 1.248774, "ci95_high": 1.680251,
           "positive_seeds": 5, "supported": True},
    "H4": {"mean": 6.868652, "ci95_low": 6.561944, "ci95_high": 7.17536,
           "positive_seeds": 5, "supported": True},
}
TOLERANCES = {"H1": 0.3, "H2": 0.2, "H3": 0.3, "H4": 0.4}
PRODUCER_IDS = [
    "prestage_qwen25_05b",
    "prestage_smollm2_135m",
    "bootstrap_bridge_cache",
    "extract_qwen_neutral_l24",
    "extract_qwen_recv_bounds",
    "extract_relay15_neutral_maps",
    "extract_relay21_sq_l12_maps",
    "runner_check_grads",
    "runner_causal_relay21",
]
HF_CACHE_DIRS = {
    "Qwen/Qwen2.5-0.5B": "qwen25_05b_safetensors_cache",
    "HuggingFaceTB/SmolLM2-135M": "smollm2_safetensors_cache",
}
HF_FIXTURE_BYTES = {
    ("Qwen/Qwen2.5-0.5B", "config.json"): b'{"fixture":"qwen-config"}\n',
    ("Qwen/Qwen2.5-0.5B", "tokenizer.json"): b"fixture-qwen-tokenizer-bytes",
    ("Qwen/Qwen2.5-0.5B", "model.safetensors"): b"fixture-qwen-model-bytes",
    ("HuggingFaceTB/SmolLM2-135M", "model.safetensors"): b"fixture-smol-model-bytes",
    ("HuggingFaceTB/SmolLM2-135M", "tokenizer.json"): b"fixture-smol-tokenizer-bytes",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_sha256(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True, text=True, check=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    return proc.stdout


def _make_repo(path: Path, files: dict[str, bytes]) -> str:
    path.mkdir(parents=True, exist_ok=True)
    for rel, data in files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    _git(path, "init", "-q")
    _git(path, "add", "-A")
    _git(path, "-c", "user.email=fixture@example.invalid",
         "-c", "user.name=fixture", "commit", "-q", "-m", "fixture")
    return _git(path, "rev-parse", "HEAD").strip()


def _file_entry(data: bytes, rel_path: str) -> dict:
    return {"path": rel_path, "sha256": _sha256(data), "size": len(data)}


class Fixture:
    """Tiny hub + sibling repos mirroring the real pack layout."""

    def __init__(self, root: Path, *, corrupt_pack_file: bool = False):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.jko_ref = _make_repo(
            root / "jko-neuralese",
            {"python/full_30layer_latent_cot_benchmark.py": b"# fixture jko\n"},
        )
        self.stego_ref = _make_repo(
            root / "neuralese-stego-sspj",
            {"src/neuralese_stego/cross_family_qwen_smollm.py": b"# fixture stego\n"},
        )
        self.hub = root / "hub"

        hub_files: dict[str, bytes] = {
            "bench/run_causal_relay21_sq_depth_restoration.py": b"# fixture runner21\n",
            "bench/run_causal_relay06_residual_stitch.py": b"# fixture run06\n",
            "bench/run_causal_relay08_reverse_w2s.py": b"# fixture run08\n",
            "bench/extract_causal_relay15_neutral_maps.py": b"# fixture extract15\n",
            "bench/extract_causal_relay21_sq_l12_maps.py": b"# fixture extract21\n",
            "repro/bootstrap_cache.py": b"# fixture bootstrap\n",
        }
        splits: dict[str, str] = {}
        sums_lines = []
        for name in SPLIT_FILES:
            obj = {"fixture_split": name, "items": [{"id": "a"}]}
            canonical = _canonical_sha256(obj)
            splits[name] = canonical
            sums_lines.append(f"{canonical}  {name}")
            hub_files[f"bench/splits/{name}"] = json.dumps(obj).encode("utf-8")
        hub_files["bench/splits/SHA256SUMS"] = ("\n".join(sums_lines) + "\n").encode()

        baseline = {
            "hf_revisions": {
                "Qwen/Qwen2.5-0.5B": {"revision": QWEN_REVISION},
                "HuggingFaceTB/SmolLM2-135M": {"revision": SMOLLM2_REVISION},
            },
            "repositories": {
                "jko-neuralese": {
                    "url": "https://example.invalid/jko-neuralese.git",
                    "commit": self.jko_ref,
                },
                "neuralese-stego-sspj": {
                    "url": "https://example.invalid/neuralese-stego-sspj.git",
                    "commit": self.stego_ref,
                },
            },
        }
        hub_files["repro/baseline_v5_metrics.json"] = json.dumps(baseline).encode()

        self.hub_ref = _make_repo(self.hub, hub_files)

        file_entries = [_file_entry(data, rel) for rel, data in sorted(hub_files.items())]
        if corrupt_pack_file:
            for entry in file_entries:
                if entry["path"] == "bench/run_causal_relay21_sq_depth_restoration.py":
                    entry["sha256"] = "0" * 64

        hf: dict[str, object] = {}
        for (model, filename), data in HF_FIXTURE_BYTES.items():
            model_key = model.replace("/", "/")
            hf.setdefault(model_key, {
                "revision": QWEN_REVISION if "Qwen" in model else SMOLLM2_REVISION,
                "files": {},
            })
            hf[model]["files"][filename] = {
                "url": f"https://example.invalid/{model}/resolve/fixture/{filename}",
                "sha256": _sha256(data),
                "size": len(data),
            }
        hf["cross_family_safetensors_v2"] = {
            "produced_by": "repro/bootstrap_cache.py",
            "requires_sibling_refs": {"neuralese-stego-sspj": self.stego_ref},
            "files": {
                "matched3_16384.json": {"sha256": _sha256(b"bridge-json"), "size": 11},
                "qwen25_05b_emb_16384.npy": {"sha256": _sha256(b"bridge-qwen"), "size": 11},
                "smollm2_135m_emb_16384.npy": {"sha256": _sha256(b"bridge-smol"), "size": 11},
                "gpt2_768d_f32_16384.npy": {"sha256": _sha256(b"bridge-gpt2"), "size": 11},
            },
        }

        def qwen_url(name: str) -> str:
            return hf["Qwen/Qwen2.5-0.5B"]["files"][name]["url"]

        def smol_url(name: str) -> str:
            return hf["HuggingFaceTB/SmolLM2-135M"]["files"][name]["url"]

        producers = [
            {"id": "prestage_qwen25_05b",
             "command": (f"download {qwen_url('model.safetensors')} and "
                         f"{qwen_url('tokenizer.json')} and inferred "
                         f"{qwen_url('config.json')} into "
                         "$TMPDIR/qwen25_05b_safetensors_cache/ and verify sha256/size"),
             "outputs": ["qwen25_05b_safetensors_cache/config.json",
                         "qwen25_05b_safetensors_cache/tokenizer.json",
                         "qwen25_05b_safetensors_cache/model.safetensors"]},
            {"id": "prestage_smollm2_135m",
             "command": (f"download {smol_url('model.safetensors')} and "
                         f"{smol_url('tokenizer.json')} into "
                         "$TMPDIR/smollm2_safetensors_cache/ and verify sha256/size"),
             "outputs": ["smollm2_safetensors_cache/model.safetensors",
                         "smollm2_safetensors_cache/tokenizer.json"]},
            {"id": "bootstrap_bridge_cache",
             "command": ("python3 repro/bootstrap_cache.py --jko-dir <jko> "
                         "--stego-dir <stego> --cache-dir <tmp_root> "
                         "--config repro/baseline_v5_metrics.json"),
             "outputs": ["cross_family_safetensors_v2/matched3_16384.json",
                         "cross_family_safetensors_v2/qwen25_05b_emb_16384.npy",
                         "cross_family_safetensors_v2/smollm2_135m_emb_16384.npy"]},
            {"id": "extract_qwen_neutral_l24",
             "command": "python3 bench/run_causal_relay06_residual_stitch.py --extract-qwen-only",
             "outputs": ["causal_relay_06_cache/qwen_neutral_L24.npz"]},
            {"id": "extract_qwen_recv_bounds",
             "command": "python3 bench/run_causal_relay08_reverse_w2s.py --extract",
             "outputs": ["causal_relay_08_cache/qwen_recv_bounds.npz"]},
            {"id": "extract_relay15_neutral_maps",
             "command": "python3 bench/extract_causal_relay15_neutral_maps.py",
             "outputs": ["causal_relay_15_cache/w_ctx_rev_mid_maps.npz"]},
            {"id": "extract_relay21_sq_l12_maps",
             "command": "python3 bench/extract_causal_relay21_sq_l12_maps.py",
             "outputs": ["causal_relay_21_cache/sq_l12_prefix_and_maps.npz"]},
            {"id": "runner_check_grads",
             "command": "python3 bench/run_causal_relay21_sq_depth_restoration.py --check-grads",
             "outputs": []},
            {"id": "runner_causal_relay21",
             "command": "python3 bench/run_causal_relay21_sq_depth_restoration.py",
             "outputs": ["bench/causal_relay_21_report.json",
                         "assets/causal_relay_21_sq_depth_restoration.png"]},
        ]

        self.manifest = {
            "schema": "neuralese.c44-cleanroom-manifest.v1",
            "claim": "C44",
            "study_id": "CAUSAL-RELAY-21",
            "run_signature": "fixture-signature-21",
            "hub_ref": self.hub_ref,
            "jko_ref": self.jko_ref,
            "files": file_entries,
            "splits": splits,
            "hf": hf,
            "expected": {
                "seeds": [24101, 24102, 24103, 24104, 24105],
                "thresholds": {"H1": 1.0, "H2": 0.3, "H3": 0.5, "H4": 1.0},
                "hypotheses": {
                    h: {"aggregate_key": AGGREGATE_KEYS[h], **EXPECTED[h]}
                    for h in ("H1", "H2", "H3", "H4")
                },
            },
            "tolerances": {"abs_mean_tol": dict(TOLERANCES)},
            "producers": producers,
        }
        # Manifest lives in the live hub only (uncommitted): the archived
        # temp checkout at hub_ref deliberately does not contain it.
        manifest_path = self.hub / "repro" / "c44" / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(self.manifest, indent=2) + "\n",
                                 encoding="utf-8")
        self.manifest_path = manifest_path

    def url_to_bytes(self) -> dict[str, bytes]:
        return {
            file_entry["url"]: HF_FIXTURE_BYTES[(model, filename)]
            for model, entry in self.manifest["hf"].items()
            if isinstance(entry, dict) and isinstance(entry.get("files"), dict)
            for filename, file_entry in entry["files"].items()
            if isinstance(file_entry, dict) and "url" in file_entry
        }

    def preseed_prestage(self, tmp_root: Path, *, skip: set[tuple[str, str]] | None = None,
                         corrupt: set[tuple[str, str]] | None = None) -> None:
        skip = skip or set()
        corrupt = corrupt or set()
        for (model, filename), data in HF_FIXTURE_BYTES.items():
            if (model, filename) in skip:
                continue
            dest = tmp_root / HF_CACHE_DIRS[model] / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"CORRUPT" if (model, filename) in corrupt else data)


def make_report(manifest: dict, *, mean_offsets: dict[str, float] | None = None,
                supported_overrides: dict[str, bool] | None = None,
                ci_shifts: dict[str, float] | None = None) -> dict:
    mean_offsets = mean_offsets or {}
    supported_overrides = supported_overrides or {}
    ci_shifts = ci_shifts or {}
    aggregates = {}
    hypotheses = {}
    for h in ("H1", "H2", "H3", "H4"):
        exp = manifest["expected"]["hypotheses"][h]
        offset = mean_offsets.get(h, 0.0)
        ci_shift = ci_shifts.get(h, 0.0)
        aggregates[exp["aggregate_key"]] = {
            "seed_t_ci95": {
                "mean": exp["mean"] + offset,
                "low": exp["ci95_low"] + offset + ci_shift,
                "high": exp["ci95_high"] + offset + ci_shift,
            },
            "positive_seeds": exp["positive_seeds"],
        }
        hypotheses[h] = {
            "supported": supported_overrides.get(h, exp["supported"]),
            "positive_seeds": exp["positive_seeds"],
        }
    return {
        "schema": "causal-relay-audit/21.0",
        "study_id": manifest["study_id"],
        "run_signature": manifest["run_signature"],
        "evidence_class": "internal_self_reported",
        "design": {
            "seeds": manifest["expected"]["seeds"],
            "thresholds_nats": dict(manifest["expected"]["thresholds"]),
        },
        "aggregates": aggregates,
        "hypotheses": hypotheses,
    }


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


class FakeRunner:
    """Records argv/cwd/env/timeout and fabricates producer outputs."""

    def __init__(self, report: dict, *, fail_on: str | None = None):
        self.report = report
        self.fail_on = fail_on
        self.calls: list[dict] = []

    def __call__(self, argv, *, cwd, env, timeout):
        argv = [str(part) for part in argv]
        self.calls.append({"argv": argv, "cwd": Path(cwd), "env": dict(env),
                           "timeout": timeout})
        joined = " ".join(argv)
        tmp_root = Path(env["TMPDIR"])
        cwd_path = Path(cwd)
        if self.fail_on and self.fail_on in joined:
            return subprocess.CompletedProcess(
                argv, 3,
                stdout="some progress\nFAILURE_MARKER last stdout line\n",
                stderr="fake producer exploded\n")
        if "bootstrap_cache.py" in joined:
            bridge = tmp_root / "cross_family_safetensors_v2"
            bridge.mkdir(parents=True, exist_ok=True)
            (bridge / "matched3_16384.json").write_text("{}\n", encoding="utf-8")
            arr = np.arange(6, dtype=np.float32).reshape(2, 3)
            np.save(bridge / "qwen25_05b_emb_16384.npy", arr)
            np.save(bridge / "smollm2_135m_emb_16384.npy", arr)
        elif "run_causal_relay06_residual_stitch.py" in joined:
            _save_npz(tmp_root / "causal_relay_06_cache/qwen_neutral_L24.npz",
                      {"Q_fit": np.zeros((2, 3), dtype=np.float32)})
        elif "run_causal_relay08_reverse_w2s.py" in joined:
            _save_npz(tmp_root / "causal_relay_08_cache/qwen_recv_bounds.npz",
                      {"bounds": np.ones((4,), dtype=np.float64)})
        elif "extract_causal_relay15_neutral_maps.py" in joined:
            _save_npz(tmp_root / "causal_relay_15_cache/w_ctx_rev_mid_maps.npz",
                      {"W": np.eye(2, dtype=np.float32)})
        elif "extract_causal_relay21_sq_l12_maps.py" in joined:
            _save_npz(tmp_root / "causal_relay_21_cache/sq_l12_prefix_and_maps.npz",
                      {"maps": np.arange(4, dtype=np.int64)})
        elif "run_causal_relay21_sq_depth_restoration.py" in joined \
                and "--check-grads" not in argv:
            report_path = cwd_path / "bench" / "causal_relay_21_report.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(self.report), encoding="utf-8")
            figure = cwd_path / "assets" / "causal_relay_21_sq_depth_restoration.png"
            figure.parent.mkdir(parents=True, exist_ok=True)
            figure.write_bytes(b"fixture-png-bytes")
        return subprocess.CompletedProcess(argv, 0, stdout="ok\n", stderr="")


class FakeDownloader:
    def __init__(self, url_bytes: dict[str, bytes]):
        self.url_bytes = url_bytes
        self.calls: list[dict] = []

    def __call__(self, url, dest, expected_sha256, expected_size):
        self.calls.append({"url": str(url), "dest": Path(dest),
                           "sha256": expected_sha256, "size": expected_size})
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.url_bytes[str(url)])


class ConftestPaths:
    """Per-test isolated run paths under a fresh temp dir."""

    def __init__(self, test: unittest.TestCase):
        self._tmpdir = tempfile.TemporaryDirectory()
        test.addCleanup(self._tmpdir.cleanup)
        base = Path(self._tmpdir.name)
        self.work_root = base / "work"
        self.tmp_root = base / "tmp"
        self.jko_dir = base / "jko-neuralese"
        self.stego_dir = base / "neuralese-stego-sspj"
        self.json_out = base / "result.json"


class TestRunC44Cleanroom(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._fixture_tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._fixture_tmp.cleanup)
        cls.fixture = Fixture(Path(cls._fixture_tmp.name) / "src")

    def _run(self, paths: ConftestPaths, runner: FakeRunner, *,
             downloader=None, keep=False, dry_run=False, hub_root=None,
             json_out=True):
        kwargs = {}
        if hub_root is not None:
            kwargs["hub_root"] = hub_root
        return run_cleanroom(
            manifest_path=self.fixture.manifest_path,
            work_root=paths.work_root,
            tmp_root=paths.tmp_root,
            jko_dir=paths.jko_dir,
            stego_dir=paths.stego_dir,
            keep_workdir=keep,
            dry_run=dry_run,
            command_runner=runner,
            download_file=downloader,
            json_out=paths.json_out if json_out else None,
            **kwargs,
        )

    # (a) dry-run ------------------------------------------------------------
    def test_dry_run_prints_exact_ordered_producers_and_executes_nothing(self):
        paths = ConftestPaths(self)
        runner = FakeRunner(make_report(self.fixture.manifest))
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            result = self._run(paths, runner, dry_run=True)

        self.assertEqual(runner.calls, [])
        self.assertEqual([c["id"] for c in result["commands"]], PRODUCER_IDS)
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["evidence_class"], "internal_self_reported")
        printed = captured.getvalue()
        positions = [printed.index(pid) for pid in PRODUCER_IDS]
        self.assertEqual(positions, sorted(positions))
        # Exact manifest commands for replayable producers, placeholders resolved.
        self.assertIn("python3 bench/run_causal_relay06_residual_stitch.py --extract-qwen-only",
                      printed)
        self.assertIn("python3 bench/run_causal_relay08_reverse_w2s.py --extract", printed)
        self.assertIn("python3 bench/extract_causal_relay15_neutral_maps.py", printed)
        self.assertIn("python3 bench/extract_causal_relay21_sq_l12_maps.py", printed)
        self.assertIn("--check-grads", printed)
        bootstrap_line = next(l for l in printed.splitlines()
                              if "bootstrap_bridge_cache" in l)
        self.assertIn(str(paths.jko_dir.resolve()), bootstrap_line)
        self.assertIn(str(paths.stego_dir.resolve()), bootstrap_line)
        self.assertIn(str(paths.tmp_root.resolve()), bootstrap_line)
        self.assertNotIn("<jko>", printed)
        self.assertNotIn("<stego>", printed)
        self.assertNotIn("<tmp_root>", printed)
        # Manifest URLs appear in the pre-stage prose, resolved to tmp_root.
        self.assertIn("https://example.invalid/Qwen/Qwen2.5-0.5B/resolve/fixture/model.safetensors",
                      printed)
        self.assertIn(str(paths.tmp_root.resolve()), printed)
        # Nothing was materialized or executed.
        self.assertFalse(paths.work_root.exists())
        self.assertFalse(paths.tmp_root.exists())

    # (b) refusals -----------------------------------------------------------
    def test_refusal_work_root_inside_hub_checkout(self):
        paths = ConftestPaths(self)
        paths.work_root = self.fixture.hub / "inside-work"
        runner = FakeRunner(make_report(self.fixture.manifest))
        result = self._run(paths, runner)
        self.assertEqual(result["verdict"], "blocked")
        self.assertEqual(result["commands"], [])
        self.assertEqual(result["evidence_class"], "internal_self_reported")
        self.assertEqual(runner.calls, [])
        self.assertFalse(paths.work_root.exists())

    def test_refusal_tmp_root_overlaps_existing_author_caches(self):
        for label, make_tmp in (
            ("parent_of_cache", lambda author: author),
            ("equal_to_cache", lambda author: author / "causal_relay_06_cache"),
            ("inside_cache", lambda author: author / "causal_relay_08_cache" / "nested"),
            ("equal_to_author_ckpt", lambda author: author / "causal_relay_21_ckpt"),
            ("inside_author_ckpt", lambda author: author / "causal_relay_21_ckpt" / "nested"),
        ):
            with self.subTest(label=label):
                paths = ConftestPaths(self)
                author_tmp = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, author_tmp, True)
                (author_tmp / "causal_relay_06_cache").mkdir(parents=True)
                (author_tmp / "causal_relay_08_cache").mkdir(parents=True)
                (author_tmp / "causal_relay_21_ckpt").mkdir(parents=True)
                paths.tmp_root = make_tmp(author_tmp)
                runner = FakeRunner(make_report(self.fixture.manifest))
                with mock.patch.dict(os.environ, {"TMPDIR": str(author_tmp)}):
                    result = self._run(paths, runner)
                self.assertEqual(result["verdict"], "blocked")
                self.assertEqual(result["commands"], [])
                self.assertEqual(runner.calls, [])
                self.assertFalse(paths.work_root.exists())

    def test_refusal_nonempty_work_root_without_keep(self):
        paths = ConftestPaths(self)
        paths.work_root.mkdir(parents=True)
        sentinel = paths.work_root / "keep-me.txt"
        sentinel.write_text("do not delete\n", encoding="utf-8")
        runner = FakeRunner(make_report(self.fixture.manifest))
        result = self._run(paths, runner, keep=False)
        self.assertEqual(result["verdict"], "blocked")
        self.assertEqual(result["commands"], [])
        self.assertEqual(runner.calls, [])
        # Refusal must not destroy a pre-existing user directory.
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "do not delete\n")

    # (c)+(d)+(e) happy path ---------------------------------------------------
    def test_happy_path_order_env_cwd_and_confirmed(self):
        paths = ConftestPaths(self)
        self.fixture.preseed_prestage(paths.tmp_root)
        downloader = FakeDownloader(self.fixture.url_to_bytes())
        runner = FakeRunner(make_report(self.fixture.manifest))
        result = self._run(paths, runner, downloader=downloader)

        self.assertEqual(result["verdict"], "confirmed")
        self.assertEqual(result["evidence_class"], "internal_self_reported")
        # Pre-staged files verified in place: no downloads needed.
        self.assertEqual(downloader.calls, [])
        prestage = [c for c in result["commands"] if c["kind"] == "prestage"]
        self.assertEqual([c["id"] for c in prestage],
                         ["prestage_qwen25_05b", "prestage_smollm2_135m"])
        for entry in prestage:
            self.assertTrue(entry["files"])
            self.assertTrue(all(f["verified"] for f in entry["files"]))

        joined_calls = [" ".join(c["argv"]) for c in runner.calls]
        self.assertEqual(len(runner.calls), 7)
        expected_order = [
            "bootstrap_cache.py",
            "run_causal_relay06_residual_stitch.py --extract-qwen-only",
            "run_causal_relay08_reverse_w2s.py --extract",
            "extract_causal_relay15_neutral_maps.py",
            "extract_causal_relay21_sq_l12_maps.py",
            "run_causal_relay21_sq_depth_restoration.py --check-grads",
            "run_causal_relay21_sq_depth_restoration.py",
        ]
        for call_text, needle in zip(joined_calls, expected_order):
            if needle.endswith("--check-grads"):
                self.assertIn(needle, call_text)
            elif needle == "run_causal_relay21_sq_depth_restoration.py":
                self.assertIn(needle, call_text)
                self.assertNotIn("--check-grads", call_text)
            elif needle == "bootstrap_cache.py":
                self.assertIn("repro/bootstrap_cache.py", call_text)
                self.assertIn("--jko-dir", call_text)
                self.assertIn("--stego-dir", call_text)
                self.assertIn("--cache-dir", call_text)
            else:
                self.assertIn(needle, call_text)
        bootstrap_argv = runner.calls[0]["argv"]
        self.assertEqual(bootstrap_argv[bootstrap_argv.index("--jko-dir") + 1],
                         str(paths.jko_dir.resolve()))
        self.assertEqual(bootstrap_argv[bootstrap_argv.index("--stego-dir") + 1],
                         str(paths.stego_dir.resolve()))
        self.assertEqual(bootstrap_argv[bootstrap_argv.index("--cache-dir") + 1],
                         str(paths.tmp_root.resolve()))
        for call in runner.calls:
            self.assertEqual(call["cwd"], paths.work_root.resolve())
            self.assertEqual(call["env"]["TMPDIR"], str(paths.tmp_root.resolve()))
            self.assertEqual(call["env"]["NEURALESE_JKO_DIR"],
                             str(paths.jko_dir.resolve()))
            self.assertIsInstance(call["timeout"], int)
            self.assertGreater(call["timeout"], 0)

        # Sibling clones were checked out at the pinned refs.
        self.assertEqual(_git(paths.jko_dir, "rev-parse", "HEAD").strip(),
                         self.fixture.jko_ref)
        self.assertEqual(_git(paths.stego_dir, "rev-parse", "HEAD").strip(),
                         self.fixture.stego_ref)

        # Comparisons + array digests recorded; result JSON written outside
        # the (deleted) work checkout.
        for h in ("H1", "H2", "H3", "H4"):
            self.assertTrue(result["comparisons"][h]["within_tolerance"], h)
            self.assertTrue(result["comparisons"][h]["supported_match"], h)
        digests = result["array_digests"]
        for rel in ("causal_relay_06_cache/qwen_neutral_L24.npz",
                    "causal_relay_08_cache/qwen_recv_bounds.npz",
                    "causal_relay_15_cache/w_ctx_rev_mid_maps.npz",
                    "causal_relay_21_cache/sq_l12_prefix_and_maps.npz"):
            self.assertIn(rel, digests)
            digest = digests[rel]["digest"]
            self.assertIsInstance(digest, str)
            self.assertEqual(len(digest), 64)
        self.assertTrue(Path(result["report_path"]).is_file())
        self.assertEqual(Path(result["report_path"]), paths.json_out.resolve())
        written = json.loads(paths.json_out.read_text(encoding="utf-8"))
        self.assertEqual(written["verdict"], "confirmed")
        # work_root deleted (keep=False), tmp caches retained for digests.
        self.assertFalse(paths.work_root.exists())
        self.assertTrue(
            (paths.tmp_root / "causal_relay_21_cache"
             / "sq_l12_prefix_and_maps.npz").is_file())

    def test_happy_path_keep_workdir_retains_checkout(self):
        paths = ConftestPaths(self)
        self.fixture.preseed_prestage(paths.tmp_root)
        runner = FakeRunner(make_report(self.fixture.manifest))
        result = self._run(paths, runner, keep=True,
                           downloader=FakeDownloader(self.fixture.url_to_bytes()))
        self.assertEqual(result["verdict"], "confirmed")
        self.assertTrue(
            (paths.work_root / "bench" / "causal_relay_21_report.json").is_file())

    def test_verdict_partial_when_one_mean_out_of_tolerance(self):
        paths = ConftestPaths(self)
        self.fixture.preseed_prestage(paths.tmp_root)
        report = make_report(self.fixture.manifest,
                             mean_offsets={"H2": TOLERANCES["H2"] + 0.1})
        runner = FakeRunner(report)
        result = self._run(paths, runner,
                           downloader=FakeDownloader(self.fixture.url_to_bytes()))
        self.assertEqual(result["verdict"], "partial")
        self.assertEqual(result["evidence_class"], "internal_self_reported")
        self.assertFalse(result["comparisons"]["H2"]["within_tolerance"])
        self.assertTrue(result["comparisons"]["H2"]["supported_match"])
        self.assertTrue(result["comparisons"]["H1"]["within_tolerance"])

    def test_verdict_did_not_reproduce_when_supported_differs(self):
        paths = ConftestPaths(self)
        self.fixture.preseed_prestage(paths.tmp_root)
        report = make_report(self.fixture.manifest,
                             supported_overrides={"H3": False})
        runner = FakeRunner(report)
        result = self._run(paths, runner,
                           downloader=FakeDownloader(self.fixture.url_to_bytes()))
        self.assertEqual(result["verdict"], "did_not_reproduce")
        self.assertEqual(result["evidence_class"], "internal_self_reported")
        self.assertTrue(result["comparisons"]["H3"]["within_tolerance"])
        self.assertFalse(result["comparisons"]["H3"]["supported_match"])

    # failure handling ---------------------------------------------------------
    def test_producer_failure_aborts_with_log_tail(self):
        paths = ConftestPaths(self)
        self.fixture.preseed_prestage(paths.tmp_root)
        runner = FakeRunner(make_report(self.fixture.manifest),
                            fail_on="run_causal_relay08_reverse_w2s.py")
        result = self._run(paths, runner,
                           downloader=FakeDownloader(self.fixture.url_to_bytes()))
        self.assertEqual(result["verdict"], "blocked")
        self.assertEqual(result["evidence_class"], "internal_self_reported")
        # bootstrap + extract06 ran, extract08 failed, nothing after it.
        self.assertEqual(len(runner.calls), 3)
        failed = result["commands"][-1]
        self.assertEqual(failed["id"], "extract_qwen_recv_bounds")
        self.assertEqual(failed["returncode"], 3)
        self.assertIn("FAILURE_MARKER", failed["stdout_tail"])
        self.assertIn("extract_qwen_recv_bounds", result["error"])
        self.assertFalse(paths.work_root.exists())

    def test_prestage_downloads_only_manifest_urls_when_missing(self):
        paths = ConftestPaths(self)
        missing = ("HuggingFaceTB/SmolLM2-135M", "model.safetensors")
        self.fixture.preseed_prestage(paths.tmp_root, skip={missing})
        downloader = FakeDownloader(self.fixture.url_to_bytes())
        runner = FakeRunner(make_report(self.fixture.manifest))
        result = self._run(paths, runner, downloader=downloader)
        self.assertEqual(result["verdict"], "confirmed")
        self.assertEqual(len(downloader.calls), 1)
        expected_url = self.fixture.manifest["hf"]["HuggingFaceTB/SmolLM2-135M"]["files"]["model.safetensors"]["url"]
        self.assertEqual(downloader.calls[0]["url"], expected_url)
        manifest_urls = set(self.fixture.url_to_bytes())
        self.assertTrue({c["url"] for c in downloader.calls} <= manifest_urls)
        smol_entry = next(c for c in result["commands"]
                          if c["id"] == "prestage_smollm2_135m")
        downloaded = [f for f in smol_entry["files"] if f.get("downloaded")]
        self.assertEqual([f["name"] for f in downloaded], ["model.safetensors"])

    def test_prestage_sha_mismatch_fails_closed(self):
        paths = ConftestPaths(self)
        self.fixture.preseed_prestage(
            paths.tmp_root, corrupt={("Qwen/Qwen2.5-0.5B", "config.json")})
        downloader = FakeDownloader(self.fixture.url_to_bytes())
        runner = FakeRunner(make_report(self.fixture.manifest))
        result = self._run(paths, runner, downloader=downloader)
        self.assertEqual(result["verdict"], "blocked")
        self.assertEqual(result["evidence_class"], "internal_self_reported")
        self.assertEqual(runner.calls, [])
        self.assertEqual(downloader.calls, [])
        self.assertIn("sha256", result["error"])

    def test_pack_validation_failure_is_blocked_before_producers(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        fixture = Fixture(Path(tmpdir.name) / "src", corrupt_pack_file=True)
        paths = ConftestPaths(self)
        fixture.preseed_prestage(paths.tmp_root)
        runner = FakeRunner(make_report(fixture.manifest))
        result = run_cleanroom(
            manifest_path=fixture.manifest_path,
            work_root=paths.work_root,
            tmp_root=paths.tmp_root,
            jko_dir=paths.jko_dir,
            stego_dir=paths.stego_dir,
            command_runner=runner,
            download_file=FakeDownloader(fixture.url_to_bytes()),
            json_out=paths.json_out,
        )
        self.assertEqual(result["verdict"], "blocked")
        self.assertEqual(runner.calls, [])
        self.assertIn("pack validation", result["error"])

    # Fix round 1: I2 verdict gating -------------------------------------------
    def test_ci_nonoverlap_is_partial_not_confirmed(self):
        paths = ConftestPaths(self)
        self.fixture.preseed_prestage(paths.tmp_root)
        # Means and supported flags all match expectations, but the H1 CI is
        # shifted far away so it no longer overlaps the expected CI: Task 2
        # verify_pack(report) must fail and the verdict must not be confirmed.
        report = make_report(self.fixture.manifest, ci_shifts={"H1": 10.0})
        runner = FakeRunner(report)
        result = self._run(paths, runner,
                           downloader=FakeDownloader(self.fixture.url_to_bytes()))
        self.assertEqual(result["verdict"], "partial")
        self.assertEqual(result["evidence_class"], "internal_self_reported")
        self.assertTrue(result["comparisons"]["H1"]["within_tolerance"])
        self.assertTrue(result["comparisons"]["H1"]["supported_match"])
        self.assertFalse(result["comparisons"]["H1"]["ci_overlap"])
        self.assertEqual(result["verify_pack_report"]["verdict"], "fail")

    # Fix round 1: I3 overlapping destinations --------------------------------
    def test_refusal_overlapping_destinations(self):
        cases = {
            "jko_inside_hub": lambda p: setattr(p, "jko_dir", self.fixture.hub / "jko"),
            "stego_inside_hub": lambda p: setattr(p, "stego_dir", self.fixture.hub / "stego"),
            "tmp_inside_hub": lambda p: setattr(p, "tmp_root", self.fixture.hub / "tmp-root"),
            "json_out_inside_hub": lambda p: setattr(p, "json_out", self.fixture.hub / "result.json"),
            "jko_equals_tmp": lambda p: setattr(p, "jko_dir", p.tmp_root),
            "stego_inside_work": lambda p: setattr(p, "stego_dir", p.work_root / "stego"),
            "work_inside_tmp": lambda p: setattr(p, "work_root", p.tmp_root / "work"),
            "json_out_inside_jko": lambda p: setattr(p, "json_out", p.jko_dir / "result.json"),
        }
        for label, mutate in cases.items():
            with self.subTest(label=label):
                paths = ConftestPaths(self)
                mutate(paths)
                sentinel = self.fixture.hub / "sentinel.txt"
                sentinel.write_text("hub must stay untouched\n", encoding="utf-8")
                runner = FakeRunner(make_report(self.fixture.manifest))
                result = self._run(paths, runner)
                self.assertEqual(result["verdict"], "blocked", result.get("error"))
                self.assertEqual(result["commands"], [])
                self.assertEqual(runner.calls, [])
                self.assertEqual(sentinel.read_text(encoding="utf-8"),
                                 "hub must stay untouched\n")
                for path in (paths.jko_dir, paths.stego_dir, paths.tmp_root):
                    self.assertFalse(path.exists(), f"{path} was created")
                if label in ("json_out_inside_hub", "json_out_inside_jko"):
                    # A refused json_out destination is never written to.
                    self.assertFalse(paths.json_out.exists())

    def test_clone_destination_inside_hub_refused_directly(self):
        env = _isolated_env(Path("/tmp/iso-tmp"), Path("/tmp/iso-jko"))
        with self.assertRaises(_BlockedError):
            _ensure_pinned_clone(
                self.fixture.hub / "clone-inside-hub",
                self.fixture.jko_ref,
                [str(self.fixture.root / "jko-neuralese")],
                "jko-neuralese", env=env, forbidden_root=self.fixture.hub)
        self.assertFalse((self.fixture.hub / "clone-inside-hub").exists())

    def test_isolated_env_strips_parent_neuralese_overrides(self):
        with mock.patch.dict(os.environ, {
            "TMPDIR": "/author-tmp",
            "NEURALESE_JKO_DIR": "/evil-jko",
            "NEURALESE_STEGO_DIR": "/evil-stego",
            "NEURALESE_ANYTHING": "evil",
        }):
            env = _isolated_env(Path("/iso/tmp"), Path("/iso/jko"))
        self.assertEqual(env["TMPDIR"], "/iso/tmp")
        self.assertEqual(env["NEURALESE_JKO_DIR"], "/iso/jko")
        self.assertNotIn("NEURALESE_STEGO_DIR", env)
        self.assertNotIn("NEURALESE_ANYTHING", env)
        self.assertEqual(env["GIT_TERMINAL_PROMPT"], "0")

    # Fix round 1: I4 stale reused roots ---------------------------------------
    def test_stale_causal_cache_in_tmp_blocked_before_producers(self):
        paths = ConftestPaths(self)
        self.fixture.preseed_prestage(paths.tmp_root)
        stale_dir = paths.tmp_root / "causal_relay_08_cache"
        stale_dir.mkdir(parents=True, exist_ok=True)
        (stale_dir / "qwen_recv_bounds.npz").write_bytes(b"stale-from-prior-run")
        runner = FakeRunner(make_report(self.fixture.manifest))
        result = self._run(paths, runner,
                           downloader=FakeDownloader(self.fixture.url_to_bytes()))
        self.assertEqual(result["verdict"], "blocked")
        self.assertEqual(result["evidence_class"], "internal_self_reported")
        self.assertEqual(result["commands"], [])
        self.assertEqual(runner.calls, [])
        self.assertIn("causal_relay_08_cache", result["error"])
        pre_run = result["tmp_cache_dirs_pre_run"]
        self.assertTrue(pre_run["causal_relay_08_cache"]["present"])
        self.assertGreaterEqual(pre_run["causal_relay_08_cache"]["entries"], 1)
        self.assertFalse(pre_run["causal_relay_21_cache"]["present"])

    def test_keep_reuse_refuses_prior_report(self):
        paths = ConftestPaths(self)
        prior = paths.work_root / "bench" / "causal_relay_21_report.json"
        prior.parent.mkdir(parents=True)
        prior.write_text('{"stale": true}\n', encoding="utf-8")
        runner = FakeRunner(make_report(self.fixture.manifest))
        result = self._run(paths, runner, keep=True)
        self.assertEqual(result["verdict"], "blocked")
        self.assertEqual(result["commands"], [])
        self.assertEqual(runner.calls, [])
        self.assertIn("prior C44 report", result["error"])
        self.assertEqual(prior.read_text(encoding="utf-8"), '{"stale": true}\n')

    # CLI ----------------------------------------------------------------------
    def test_cli_dry_run_exit_zero_and_refusal_exit_two(self):
        paths = ConftestPaths(self)
        captured = io.StringIO()
        argv = [
            "--manifest", str(self.fixture.manifest_path),
            "--work-root", str(paths.work_root),
            "--tmp-root", str(paths.tmp_root),
            "--jko-dir", str(paths.jko_dir),
            "--stego-dir", str(paths.stego_dir),
            "--json-out", str(paths.json_out),
            "--dry-run",
        ]
        with contextlib.redirect_stdout(captured):
            rc = main(argv)
        self.assertEqual(rc, 0)
        self.assertIn("extract_qwen_neutral_l24", captured.getvalue())
        plan = json.loads(paths.json_out.read_text(encoding="utf-8"))
        self.assertTrue(plan["dry_run"])
        self.assertEqual([c["id"] for c in plan["commands"]], PRODUCER_IDS)
        self.assertFalse(paths.work_root.exists())

        paths2 = ConftestPaths(self)
        inside = self.fixture.hub / "cli-inside-work"
        argv2 = [
            "--manifest", str(self.fixture.manifest_path),
            "--work-root", str(inside),
            "--tmp-root", str(paths2.tmp_root),
            "--jko-dir", str(paths2.jko_dir),
            "--stego-dir", str(paths2.stego_dir),
            "--json-out", str(paths2.json_out),
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            rc2 = main(argv2)
        self.assertEqual(rc2, 2)
        blocked = json.loads(paths2.json_out.read_text(encoding="utf-8"))
        self.assertEqual(blocked["verdict"], "blocked")
        self.assertEqual(blocked["commands"], [])
        self.assertFalse(inside.exists())


if __name__ == "__main__":
    unittest.main()
