#!/usr/bin/env python3
"""Deterministic differential fuzz harness for NTP v0.1-v0.4 frames.

Generation uses `random.Random(seed)` only (no wall-clock or OS entropy) and
starts from the frozen Task 5 positive frames. Verification uses the sibling
`neuralese-sdk` pure-Python reference as oracle. With no candidate the run is
`readiness_only` (oracle alone); with a candidate it is `differential`.
Missing SDK paths fail loudly with FileNotFoundError.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Sequence

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import ntp_vectors  # noqa: E402

REPO_ROOT = BENCH_DIR.parent
DEFAULT_SDK_PYTHON = REPO_ROOT.parent / "neuralese-sdk" / "python"
DEFAULT_VECTORS = BENCH_DIR / "ntp_conformance_vectors.json"

SCHEMA = "neuralese.ntp-fuzz.v1"
SEED = 20261227
N_DEFAULT = 10000
VERSIONS = ("v0.1", "v0.2", "v0.3", "v0.4")
CATEGORIES = (
    "truncation", "random_bytes", "bitflip",
    "header_mutation", "replay", "reflection",
)
FRAME_LEN = {"v0.1": 52}


def frame_len(version: str) -> int:
    return FRAME_LEN.get(version, 76)


def load_fuzz_vectors(path: Path = DEFAULT_VECTORS) -> dict:
    corpus = ntp_vectors.load_corpus(Path(path))
    positives: dict[str, list[bytes]] = {}
    for vec in corpus["vectors"]:
        if (
            vec.get("kind") == "positive"
            and "frame_hex" in vec
            and "level" not in vec
        ):
            positives.setdefault(
                vec["version"], []
            ).append(bytes.fromhex(vec["frame_hex"]))
    for version in VERSIONS:
        if not positives.get(version):
            raise ValueError(f"no positive frame-level vector for {version}")
    return positives


def _reflection_frames(n: int, seed: int) -> list[bytes]:
    """Deterministic v0.4 S2C frames from seeded fresh sessions."""
    sdk = ntp_vectors._load_sdk(Path(DEFAULT_SDK_PYTHON))
    rng = random.Random(seed ^ 0x5EED)
    out: list[bytes] = []
    while len(out) < n:
        thought = [rng.uniform(-1.0, 1.0) for _ in range(64)]
        _, server, _, _ = ntp_vectors._v04_sessions(sdk)
        for _ in range(64):
            out.append(server.pack_frame(thought))
            if len(out) >= n:
                break
    return out


def generate_cases(*, seed: int = SEED, n: int = N_DEFAULT,
                   vectors_path: Path = DEFAULT_VECTORS) -> list[dict]:
    """Generate `n` deterministic fuzz cases (seed -> stable list)."""
    if n < 0:
        raise ValueError("n must be >= 0")
    positives = load_fuzz_vectors(vectors_path)
    rng = random.Random(seed)
    n_reflection = sum(1 for i in range(n) if CATEGORIES[i % len(CATEGORIES)] == "reflection")
    reflection_pool = _reflection_frames(n_reflection, seed) if n_reflection else []
    cases: list[dict] = []
    for i in range(n):
        category = CATEGORIES[i % len(CATEGORIES)]
        version = rng.choice(VERSIONS)
        if category == "reflection":
            version = "v0.4"
            frame = reflection_pool.pop()
            cases.append({
                "id": f"fuzz-{seed}-{i:05d}-{category}-{version}",
                "version": version,
                "category": category,
                "frame_hex": frame.hex(),
                "expected": "reject",
            })
            continue
        base = rng.choice(positives[version])
        size = len(base)
        frames: list[bytes] | None = None
        if category == "truncation":
            frame = base[: rng.randrange(0, size)]
        elif category == "random_bytes":
            frame = bytes(rng.getrandbits(8) for _ in range(size))
        elif category == "bitflip":
            buf = bytearray(base)
            for _ in range(rng.randint(1, 4)):
                buf[rng.randrange(size)] ^= 1 << rng.randrange(8)
            frame = bytes(buf)
        elif category == "header_mutation":
            buf = bytearray(base)
            field = rng.randrange(6)
            if field == 0:
                buf[4] = rng.choice([0x00, 0x01, 0x06, 0xFF])
            elif field == 1:
                buf[5] = rng.choice(
                    [0x00, 0x1F, 0x80, 0xFF, buf[5] ^ (1 << rng.randrange(8))]
                )
            elif field == 2:
                lo = 6 if version in ("v0.2", "v0.3") else 4
                buf[lo + rng.randrange(4)] = rng.getrandbits(8)
            elif field == 3:
                if version in ("v0.2", "v0.3"):
                    buf[12:20] = b"\x00" * 8
                else:
                    buf[8 + rng.randrange(4)] = rng.getrandbits(8)
            elif field == 4:
                w_off = 20 if version == "v0.1" else 36
                w = int.from_bytes(buf[w_off:w_off + 8], "little") | (1 << 10)
                buf[w_off:w_off + 8] = w.to_bytes(8, "little")
            else:
                buf[rng.randrange(size)] = rng.getrandbits(8)
            frame = bytes(buf)
        elif category == "replay":
            frame = base
            frames = [base, base]
        else:
            raise ValueError(category)
        case = {
            "id": f"fuzz-{seed}-{i:05d}-{category}-{version}",
            "version": version,
            "category": category,
            "frame_hex": frame.hex(),
            "expected": "reject",
        }
        if frames is not None:
            case["expected"] = "accept_then_reject"
            case["frames_hex"] = [f.hex() for f in frames]
        cases.append(case)
    return cases


def category_counts(cases) -> dict:
    counts = {c: 0 for c in CATEGORIES}
    for case in cases:
        counts[case["category"]] = counts.get(case["category"], 0) + 1
    return counts


def load_oracle(sdk_python: Path = DEFAULT_SDK_PYTHON):
    """Return `oracle(version, replay_group, frame_hex) -> bool`.

    A `replay_group` of None means stateless verification; a non-None string
    selects a fresh replay window / v0.4 session shared across calls with the
    same group (a two-step replay sequence sees accept then reject). `verify_b`
    must use its own fresh state when it shares the group string.
    """
    sdk = ntp_vectors._load_sdk(Path(sdk_python))
    basis = sdk.ntp02.DEFAULT_BASIS_DESCRIPTOR
    state = {"rw02": {}, "rw03": {}, "srv04": {}}

    def oracle(version: str, replay_group: str | None, frame_hex: str) -> bool:
        session_key = replay_group
        if not isinstance(frame_hex, str):
            raise TypeError(f"frame_hex must be str, got {type(frame_hex)!r}")
        frame = bytes.fromhex(frame_hex)
        try:
            if version == "v0.1":
                sdk.ntp2.ntp2_verify_and_unpack(frame, sdk.ntp2.DEFAULT_NTP2_KEY)
                return True
            if version == "v0.2":
                rw = None
                if session_key is not None:
                    rw = state["rw02"].setdefault(
                        session_key, sdk.ntp02.Ntp02ReplayWindow()
                    )
                sdk.ntp02.ntp02_verify_and_unpack(
                    frame, sdk.ntp02.DEFAULT_NTP02_KEY_ID,
                    sdk.ntp02.DEFAULT_NTP02_KEY32, basis, rw,
                )
                return True
            if version == "v0.3":
                rw = None
                if session_key is not None:
                    rw = state["rw03"].setdefault(
                        session_key, sdk.ntp02.Ntp02ReplayWindow()
                    )  # v0.3 accepts the v0.2 replay-window interface
                sdk.ntp03.ntp03_verify_and_unpack(
                    frame, sdk.ntp03.DEFAULT_NTP03_KEY_ID,
                    sdk.ntp03.DEFAULT_NTP03_IKM32, basis, rw,
                )
                return True
            if version == "v0.4":
                srv = state["srv04"].get(session_key)
                if srv is None:
                    _, srv, _, _ = ntp_vectors._v04_sessions(sdk)
                    if session_key is not None:
                        state["srv04"][session_key] = srv
                srv.verify_and_unpack(frame)
                return True
            return False
        except ValueError:
            return False
        except Exception:
            return False

    oracle._sdk = sdk  # type: ignore[attr-defined]
    return oracle


def _call(fn, version: str, replay_group: str | None, frame_hex: str) -> bool:
    """Call a verifier with one of the supported shapes.

    1. Plain function / callable / bound method taking (version, replay_group, frame_hex).
    2. Bound 2-argument method (self, version, frame) whose raw signature names its
       parameters (version, frame): frame is passed as bytes.
    3. Truly unbound 4-parameter method (self, version, replay_group, frame_hex).
    4. A 3-parameter function stored on a class and accessed through an instance
       (Python binds the instance as first parameter even though the raw function
       declares the 3 verification parameters): the underlying function is called
       directly so the instance is not passed as `version`. The oracle's own
       `oracle(version, replay_group, frame_hex)` is exactly this shape.
    """
    import inspect
    try:
        if inspect.ismethod(fn) and getattr(fn, "__self__", None) is not None:
            raw_sig = inspect.signature(fn.__func__)
            rparams = list(raw_sig.parameters.values())
            rpos = [p for p in rparams if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
            bound_sig = inspect.signature(fn)
            bpos = [p for p in bound_sig.parameters.values()
                    if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
            if len(rpos) >= 4:
                return bool(fn.__func__(fn.__self__, version, replay_group, frame_hex))
            # Bound method whose raw params are (self, version, frame) - a 2-arg
            # verifier contract where the second argument is decoded frame bytes.
            if len(rpos) == 3 and len(bpos) == 2 and rpos[1].name == "version" and rpos[2].name in ("frame", "frame_bytes"):
                return bool(fn.__func__(fn.__self__, version, bytes.fromhex(frame_hex) if isinstance(frame_hex, str) else frame_hex))
            if len(rpos) == 3:
                return bool(fn.__func__(version, replay_group, frame_hex))
            if len(rpos) == 2:
                return bool(fn.__func__(version, bytes.fromhex(frame_hex) if isinstance(frame_hex, str) else frame_hex))
        return bool(fn(version, replay_group, frame_hex))
    except TypeError as exc:
        raise TypeError(
            f"verifier {fn!r} must accept (version, replay_group, frame_hex): {exc}"
        ) from exc


def load_candidate_from_module(module_path: Path):
    """Load `verify(version: str, frame: bytes) -> bool` from a candidate module.

    The 2-arg candidate contract is wrapped into the harness 3-arg callable;
    replay state is tracked by the candidate itself if it exposes `verify`;
    each call passes the decoded frame bytes.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location("ntp_candidate", str(module_path))
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"cannot load candidate module {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    verify = getattr(mod, "verify", None)
    if verify is None:
        raise AttributeError(f"candidate module {module_path} has no verify(version, frame)")
    def wrapped(version: str, replay_group: str | None, frame_hex: str) -> bool:
        return bool(verify(version, bytes.fromhex(frame_hex)))
    return wrapped


def load_candidate_from_cli(argv: Sequence[str]):
    """Candidate command: JSON lines {"version","frame_hex"} on stdin -> {"accept": bool} lines."""
    import subprocess
    def wrapped(version: str, replay_group: str | None, frame_hex: str) -> bool:
        payload = json.dumps({"version": version, "frame_hex": frame_hex, "replay_group": replay_group}) + "\n"
        proc = subprocess.run(list(argv), input=payload, text=True, capture_output=True, timeout=10)
        if proc.returncode != 0:
            return False
        for line in proc.stdout.splitlines():
            line=line.strip()
            if not line:
                continue
            try:
                obj=json.loads(line)
            except json.JSONDecodeError:
                continue
            if "accept" in obj:
                return bool(obj["accept"])
        return False
    return wrapped


def run_differential(cases, *, verify_a, verify_b) -> dict:
    """Compare oracle (`verify_a`) vs candidate (`verify_b`) over `cases`."""
    per_cat = {c: 0 for c in CATEGORIES}
    divergences: list[dict] = []
    accepted = 0
    for i, case in enumerate(cases):
        cat = case["category"]
        per_cat[cat] = per_cat.get(cat, 0) + 1
        version = case["version"]
        frames = case.get("frames_hex") or [case["frame_hex"]]
        is_replay = cat == "replay"
        oracle_rg = case["id"] + "|oracle" if is_replay else None
        cand_rg = case["id"] + "|candidate" if is_replay else None
        oracle_seq = [_call(verify_a, version, oracle_rg, hx) for hx in frames]
        cand_seq = [_call(verify_b, version, cand_rg, hx) for hx in frames]
        oracle_accept = oracle_seq == [True, False] if is_replay else oracle_seq[0]
        cand_accept = all(cand_seq)
        if oracle_accept:
            accepted += 1
        # v0.1 has no replay window (stateless MAC64): both frames stay valid.
        # For stateful versions replay must be [accept, reject]; anything else
        # is an unexplained divergence even if both verifiers agree.
        if is_replay and version != "v0.1":
            bad_replay = oracle_seq != [True, False]
        else:
            bad_replay = False
        if oracle_seq != cand_seq or bad_replay:
            divergences.append({
                "case_id": case["id"],
                "category": cat,
                "oracle": oracle_accept,
                "candidate": cand_accept,
                "verdict": "unexplained",
                "sequence": {"oracle": oracle_seq, "candidate": cand_seq},
            })
    unexplained = len(divergences)
    return {
        "schema": SCHEMA,
        "n": len(cases),
        "per_category": per_cat,
        "oracle_accepted": accepted,
        "divergences": divergences,
        "unexplained": unexplained,
        "verdict": "pass" if unexplained == 0 else "fail",
        "mode": "differential",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n", type=int, default=N_DEFAULT)
    parser.add_argument("--vectors", type=Path, default=DEFAULT_VECTORS)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--sdk-python", type=Path, default=DEFAULT_SDK_PYTHON)
    parser.add_argument("--candidate-module", type=Path, default=None,
                        help="optional Python module with verify(version, frame)->bool")
    parser.add_argument("--candidate-cmd", nargs="+", default=None,
                        help="optional command: JSON lines stdin -> {accept: bool} stdout")
    args = parser.parse_args(argv)
    try:
        cases = generate_cases(seed=args.seed, n=args.n, vectors_path=args.vectors)
        oracle = load_oracle(args.sdk_python)
        if args.candidate_module is not None:
            cand = load_candidate_from_module(args.candidate_module)
        elif args.candidate_cmd:
            cand = load_candidate_from_cli(args.candidate_cmd)
        else:
            cand = oracle
        report = run_differential(cases, verify_a=oracle, verify_b=cand)
        report.update({
            "seed": args.seed,
            "n": args.n,
            "mode": "readiness_only" if cand is oracle else "differential",
            "vectors": str(args.vectors),
        })
        if report["unexplained"] == 0:
            report.pop("divergences", None)
    except (FileNotFoundError, ImportError):
        raise
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0 if report["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
