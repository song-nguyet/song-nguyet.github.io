#!/usr/bin/env python3
"""Offline signature-map documentation drift check for C39-C47.

Recomputes each runner's `compute_run_signature()` from the committed runner
source at the current checkout using a stdlib-only AST evaluator. The runners
themselves import numpy/PIL/sibling-repo helpers and are never executed here.

Checks:
  * C39-C47 report `run_signature` fields match the pinned executed/report pins.
  * C39-C47 runner SHA-256 and current `compute_run_signature()` match the pins.
  * `REPRO.md` C39-C47 bullets pin executed/report signature, current runner
    signature and runner SHA-256 (C39-C42 also pin audit HEAD `d8d6253`), with
    no bare "matches `HEAD`" / "shifted `HEAD`" wording.
  * `ROADMAP.md` and `RESEARCH_PROGRAM_2027.md` pin C42 to audit HEAD `d8d6253`
    + runner SHA-256 instead of bare `HEAD` wording.

Internal static consistency only. External independent reproductions: 0;
external expert review: 0; external security audit: 0. C39-C47 remain
internal_self_reported; Phase 0 is not complete. No network, model, GPU,
training, experiment rerun, cache write or repository mutation is performed.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import operator
import re
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

sys.dont_write_bytecode = True

AUDIT_HEAD = "d8d6253"
SIGNATURE_FORMULA = (
    "hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8'))"
    ".hexdigest()[:16]"
)
BARE_HEAD_RE = re.compile(r"(?<!audit )\bHEAD\b")

CLAIM_SPECS: tuple[dict[str, Any], ...] = (
    {
        "claim": "C39",
        "study": "CAUSAL-RELAY-16",
        "runner": "bench/run_causal_relay16_qs_midlayers.py",
        "report": "bench/causal_relay_16_report.json",
        "executed_signature": "b6056ffc7733aad0",
        "current_signature": "c32011e295d85ff0",
        "runner_sha256": "b67d7165cbc8a7b7c403b3082c51772eca4d70f80c22d3f3da4da62742b98878",
        "audit_head": AUDIT_HEAD,
    },
    {
        "claim": "C40",
        "study": "CAUSAL-RELAY-17",
        "runner": "bench/run_causal_relay17_oot_and_copyhead.py",
        "report": "bench/causal_relay_17_report.json",
        "executed_signature": "1119174095fcec31",
        "current_signature": "73793c738c6967f0",
        "runner_sha256": "b5635471d5d1c482ce780793ca17b07d8152845544c2fc180fbba6f48ebbc6dc",
        "audit_head": AUDIT_HEAD,
    },
    {
        "claim": "C41",
        "study": "CAUSAL-RELAY-18",
        "runner": "bench/run_causal_relay18_2hop_and_samefamily.py",
        "report": "bench/causal_relay_18_report.json",
        "executed_signature": "a2818780d083c461",
        "current_signature": "34d873552b09cae9",
        "runner_sha256": "e96c5e82bb87693c6e38140c4259a276e125e503000c2fad78c114dd310557ae",
        "audit_head": AUDIT_HEAD,
        "historical_tokens": ("9ff778cf9862a82d",),
    },
    {
        "claim": "C42",
        "study": "CAUSAL-RELAY-19",
        "runner": "bench/run_causal_relay19_depth_restoration.py",
        "report": "bench/causal_relay_19_report.json",
        "executed_signature": "63fd306b036de603",
        "current_signature": "2ccbea9e308abb7c",
        "runner_sha256": "2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb",
        "audit_head": AUDIT_HEAD,
        "check_roadmap_research": True,
    },
    {
        "claim": "C43",
        "study": "CAUSAL-RELAY-20",
        "runner": "bench/run_causal_relay20_reg_l12.py",
        "report": "bench/causal_relay_20_report.json",
        "executed_signature": "2dc69e0a3e552eb8",
        "current_signature": "25376c458a924d32",
        "runner_sha256": "52801c45ca90649a07c37ea6a1281610ed12c131c06cd87323fb300af001cca3",
        "historical_tokens": ("f6ae738958d3accd",),
    },
    {
        "claim": "C44",
        "study": "CAUSAL-RELAY-21",
        "runner": "bench/run_causal_relay21_sq_depth_restoration.py",
        "report": "bench/causal_relay_21_report.json",
        "executed_signature": "d2004253ad8908f2",
        "current_signature": "d2004253ad8908f2",
        "runner_sha256": "d1ae8dbf22601e19f4b2332bffd19b9ccddf8d6134361d521c4f33b5c96c2081",
    },
    {
        "claim": "C45",
        "study": "CAUSAL-RELAY-22",
        "runner": "bench/run_causal_relay22_sq_sweetspot.py",
        "report": "bench/causal_relay_22_report.json",
        "executed_signature": "7439b2d7fa05614b",
        "current_signature": "7439b2d7fa05614b",
        "runner_sha256": "23bd8ac262510ee4c07ecba4960f7b5eaa816a4c87318dae3c3f3b31b4ee634f",
    },
    {
        "claim": "C46",
        "study": "CAUSAL-RELAY-23",
        "runner": "bench/run_causal_relay23_qs_depth_ladder.py",
        "report": "bench/causal_relay_23_report.json",
        "executed_signature": "5601ce574a3060e4",
        "current_signature": "5601ce574a3060e4",
        "runner_sha256": "bb27911dfb90931e576e859a64b2cd101f5d4b59763b3e5874e91f1d55dfde7b",
    },
    {
        "claim": "C47",
        "study": "CAUSAL-RELAY-24",
        "runner": "bench/run_causal_relay24_sq_fine_and_ridge.py",
        "report": "bench/causal_relay_24_report.json",
        "executed_signature": "1d259d7901d69053",
        "current_signature": "1d259d7901d69053",
        "runner_sha256": "d2ba254b6c544db3dc8f28578e840c6293fad99ecb4fa3cbcb54d1ccb58a1aa4",
    },
)


class SignatureDocError(RuntimeError):
    """Static signature recomputation or documentation check failed."""


class _Unresolved:
    def __repr__(self) -> str:
        return "<unresolved>"


UNRESOLVED = _Unresolved()

_CALLABLE_BUILTINS: dict[str, Callable[..., Any]] = {
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "set": set,
    "len": len,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "sorted": sorted,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
}
_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Not: operator.not_,
    ast.Invert: operator.invert,
}


def _contains_unresolved(value: Any, seen: set[int] | None = None) -> bool:
    if value is UNRESOLVED:
        return True
    if isinstance(value, (str, bytes, int, float, bool, type(None))):
        return False
    if seen is None:
        seen = set()
    ident = id(value)
    if ident in seen:
        return False
    seen.add(ident)
    if isinstance(value, dict):
        return any(
            _contains_unresolved(k, seen) or _contains_unresolved(v, seen)
            for k, v in value.items()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_contains_unresolved(item, seen) for item in value)
    return False


def _target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for elt in target.elts:
            names.extend(_target_names(elt))
        return names
    return []


class ModuleEnv:
    """Sequential top-level constant environment for one local module.

    Only literal-ish expressions and local `from bench_module import NAME`
    constants are evaluated. Anything else resolves to UNRESOLVED. If a needed
    payload field is unresolved, signature recomputation fails loudly instead
    of guessing.
    """

    def __init__(
        self,
        path: Path,
        bench_dir: Path,
        *,
        file_sha256: str | None = None,
        stack: tuple[Path, ...] = (),
    ) -> None:
        self.path = path
        self.bench_dir = bench_dir
        self.file_sha256 = file_sha256
        self._stack = stack
        self.tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        self.imports: dict[str, tuple[str, str]] = {}
        self.values: dict[str, Any] = {}
        self._imported_envs: dict[str, ModuleEnv | None] = {}
        for node in self.tree.body:
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                module_path = self.bench_dir / f"{node.module}.py"
                if module_path.is_file():
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        local_name = alias.asname or alias.name
                        self.imports[local_name] = (node.module, alias.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    self._assign(target, node.value)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                self._assign(node.target, node.value)

    def _assign(self, target: ast.AST, value_node: ast.AST) -> None:
        if isinstance(target, ast.Name):
            self.values[target.id] = self.eval_expr(value_node)
            return
        names = _target_names(target)
        if not names:
            return
        value = self.eval_expr(value_node)
        if (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (list, tuple))
            and len(value) == len(target.elts)
        ):
            for elt, item in zip(target.elts, value):
                if isinstance(elt, ast.Name):
                    self.values[elt.id] = item
                else:
                    for name in _target_names(elt):
                        self.values[name] = UNRESOLVED
        else:
            for name in names:
                self.values[name] = UNRESOLVED

    def _imported_env(self, module_name: str) -> ModuleEnv | None:
        if module_name in self._imported_envs:
            return self._imported_envs[module_name]
        module_path = self.bench_dir / f"{module_name}.py"
        if module_path in self._stack or module_path == self.path or not module_path.is_file():
            self._imported_envs[module_name] = None
            return None
        env = ModuleEnv(
            module_path,
            self.bench_dir,
            file_sha256=None,
            stack=self._stack + (self.path,),
        )
        self._imported_envs[module_name] = env
        return env

    def resolve_name(self, name: str) -> Any:
        if name in self.values:
            return self.values[name]
        if name in self.imports:
            module_name, original_name = self.imports[name]
            env = self._imported_env(module_name)
            value = UNRESOLVED if env is None else env.resolve_name(original_name)
            self.values[name] = value
            return value
        return UNRESOLVED

    def _eval_sequence(self, elts: Sequence[ast.expr], kind: Callable[[list[Any]], Any]) -> Any:
        items: list[Any] = []
        for elt in elts:
            if isinstance(elt, ast.Starred):
                value = self.eval_expr(elt.value)
                if not isinstance(value, (list, tuple, set, frozenset)):
                    return UNRESOLVED
                items.extend(value)
                continue
            value = self.eval_expr(elt)
            if value is UNRESOLVED:
                return UNRESOLVED
            items.append(value)
        try:
            return kind(items)
        except Exception:
            return UNRESOLVED

    def _eval_slice(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Slice):
            lower = None if node.lower is None else self.eval_expr(node.lower)
            upper = None if node.upper is None else self.eval_expr(node.upper)
            step = None if node.step is None else self.eval_expr(node.step)
            if UNRESOLVED in (lower, upper, step):
                return UNRESOLVED
            return slice(lower, upper, step)
        return self.eval_expr(node)

    def _is_runner_file_sha_call(self, node: ast.Call) -> bool:
        if self.file_sha256 is None:
            return False
        if not (
            isinstance(node.func, ast.Name)
            and node.func.id == "file_sha256"
            and len(node.args) == 1
            and not node.keywords
        ):
            return False
        arg = node.args[0]
        return (
            isinstance(arg, ast.Call)
            and isinstance(arg.func, ast.Name)
            and arg.func.id == "Path"
            and len(arg.args) == 1
            and not arg.keywords
            and isinstance(arg.args[0], ast.Name)
            and arg.args[0].id == "__file__"
        )

    def eval_expr(self, node: ast.AST) -> Any:
        try:
            return self._eval_expr(node)
        except Exception:
            return UNRESOLVED

    def _eval_expr(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self.resolve_name(node.id)
        if isinstance(node, ast.List):
            return self._eval_sequence(node.elts, list)
        if isinstance(node, ast.Tuple):
            return self._eval_sequence(node.elts, tuple)
        if isinstance(node, ast.Set):
            return self._eval_sequence(node.elts, set)
        if isinstance(node, ast.Dict):
            result: dict[Any, Any] = {}
            for key_node, value_node in zip(node.keys, node.values):
                if key_node is None:
                    unpacked = self.eval_expr(value_node)
                    if not isinstance(unpacked, dict) or _contains_unresolved(unpacked):
                        return UNRESOLVED
                    result.update(unpacked)
                    continue
                key = self.eval_expr(key_node)
                if key is UNRESOLVED:
                    return UNRESOLVED
                hash(key)
                result[key] = self.eval_expr(value_node)
            return result
        if isinstance(node, ast.UnaryOp):
            operand = self.eval_expr(node.operand)
            handler = _UNARY_OPS.get(type(node.op))
            if operand is UNRESOLVED or handler is None:
                return UNRESOLVED
            return handler(operand)
        if isinstance(node, ast.BinOp):
            left = self.eval_expr(node.left)
            right = self.eval_expr(node.right)
            handler = _BINARY_OPS.get(type(node.op))
            if left is UNRESOLVED or right is UNRESOLVED or handler is None:
                return UNRESOLVED
            return handler(left, right)
        if isinstance(node, ast.BoolOp):
            values = [self.eval_expr(value) for value in node.values]
            if any(value is UNRESOLVED for value in values):
                return UNRESOLVED
            if isinstance(node.op, ast.And):
                return all(values)
            if isinstance(node.op, ast.Or):
                return any(values)
            return UNRESOLVED
        if isinstance(node, ast.Compare):
            left = self.eval_expr(node.left)
            if left is UNRESOLVED:
                return UNRESOLVED
            for op, comparator in zip(node.ops, node.comparators):
                right = self.eval_expr(comparator)
                if right is UNRESOLVED:
                    return UNRESOLVED
                if isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                elif isinstance(op, ast.Lt):
                    ok = left < right
                elif isinstance(op, ast.LtE):
                    ok = left <= right
                elif isinstance(op, ast.Gt):
                    ok = left > right
                elif isinstance(op, ast.GtE):
                    ok = left >= right
                elif isinstance(op, ast.In):
                    ok = left in right
                elif isinstance(op, ast.NotIn):
                    ok = left not in right
                else:
                    return UNRESOLVED
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            condition = self.eval_expr(node.test)
            if condition is UNRESOLVED:
                return UNRESOLVED
            return self.eval_expr(node.body if condition else node.orelse)
        if isinstance(node, ast.Subscript):
            value = self.eval_expr(node.value)
            index = self._eval_slice(node.slice)
            if value is UNRESOLVED or index is UNRESOLVED:
                return UNRESOLVED
            return value[index]
        if isinstance(node, ast.Call):
            if self._is_runner_file_sha_call(node):
                return self.file_sha256
            if isinstance(node.func, ast.Name):
                name = node.func.id
                if name in _CALLABLE_BUILTINS and name not in self.imports and name not in self.values:
                    args: list[Any] = []
                    for arg in node.args:
                        if isinstance(arg, ast.Starred):
                            return UNRESOLVED
                        value = self.eval_expr(arg)
                        if value is UNRESOLVED:
                            return UNRESOLVED
                        args.append(value)
                    kwargs: dict[str, Any] = {}
                    for keyword in node.keywords:
                        if keyword.arg is None:
                            return UNRESOLVED
                        value = self.eval_expr(keyword.value)
                        if value is UNRESOLVED:
                            return UNRESOLVED
                        kwargs[keyword.arg] = value
                    return _CALLABLE_BUILTINS[name](*args, **kwargs)
            return UNRESOLVED
        return UNRESOLVED


def compute_runner_signature(runner_path: Path) -> tuple[str, str, dict[str, Any]]:
    """Statically recompute (current signature, runner SHA-256, payload)."""
    runner_path = Path(runner_path)
    file_sha = hashlib.sha256(runner_path.read_bytes()).hexdigest()
    env = ModuleEnv(runner_path, runner_path.parent, file_sha256=file_sha)
    functions = [
        node
        for node in env.tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "compute_run_signature"
    ]
    if len(functions) != 1:
        raise SignatureDocError(
            f"{runner_path.name}: expected exactly one compute_run_signature(), found {len(functions)}"
        )
    fn = functions[0]
    returns = [stmt for stmt in fn.body if isinstance(stmt, ast.Return)]
    if len(returns) != 1 or returns[0].value is None:
        raise SignatureDocError(f"{runner_path.name}: compute_run_signature() must have one return")
    actual_formula = ast.unparse(returns[0].value)
    if actual_formula != SIGNATURE_FORMULA:
        raise SignatureDocError(
            f"{runner_path.name}: unsupported compute_run_signature() formula "
            f"{actual_formula!r}; expected {SIGNATURE_FORMULA!r}"
        )
    payload_node: ast.AST | None = None
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "payload" for target in stmt.targets
        ):
            payload_node = stmt.value
    if payload_node is None:
        payload_node = next(
            (
                stmt.value
                for stmt in fn.body
                if isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == "payload"
                and stmt.value is not None
            ),
            None,
        )
    if payload_node is None:
        raise SignatureDocError(f"{runner_path.name}: compute_run_signature() has no payload literal")
    payload = env.eval_expr(payload_node)
    if not isinstance(payload, dict) or not payload:
        raise SignatureDocError(f"{runner_path.name}: payload did not evaluate to a non-empty dict")
    if _contains_unresolved(payload):
        keys = sorted(
            str(key)
            for key, value in payload.items()
            if _contains_unresolved(key) or _contains_unresolved(value)
        )
        raise SignatureDocError(
            f"{runner_path.name}: unresolved payload field(s) {keys}; "
            "static evaluator does not cover this runner source"
        )
    if payload.get("script_sha256") != file_sha:
        raise SignatureDocError(
            f"{runner_path.name}: payload script_sha256 does not equal runner file SHA-256"
        )
    try:
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise SignatureDocError(f"{runner_path.name}: payload is not JSON-serializable: {exc}") from exc
    signature = hashlib.sha256(encoded).hexdigest()[:16]
    return signature, file_sha, payload


def _find_doc_line(
    lines: list[str],
    predicate: Callable[[str], bool],
    label: str,
    errors: list[str],
) -> tuple[int, str] | None:
    matches = [(lineno, line) for lineno, line in enumerate(lines, 1) if predicate(line)]
    if len(matches) != 1:
        errors.append(f"[doc] {label}: expected exactly 1 matching line, found {len(matches)}")
        return None
    return matches[0]


def _check_line_tokens(
    lineno: int,
    line: str,
    required: Sequence[str],
    label: str,
    errors: list[str],
    *,
    allow_audit_head: bool = True,
) -> None:
    for token in required:
        if token not in line:
            errors.append(f"[doc] {label}:{lineno}: missing required pin token {token!r}")
    if not allow_audit_head and "audit HEAD" in line:
        errors.append(f"[doc] {label}:{lineno}: unexpected audit HEAD pin")
    match = BARE_HEAD_RE.search(line)
    if match:
        start = max(0, match.start() - 30)
        end = min(len(line), match.end() + 30)
        snippet = line[start:end]
        errors.append(
            f"[doc] {label}:{lineno}: stale bare HEAD wording near {snippet!r}; "
            "pin audit HEAD/commit + runner SHA-256 + signature instead"
        )


def check_repo(
    root: Path,
    specs: Sequence[dict[str, Any]] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Return (errors, per-claim results). Does not modify the repository."""
    root = Path(root)
    claim_specs = list(CLAIM_SPECS if specs is None else specs)
    errors: list[str] = []
    results: list[dict[str, Any]] = []

    repro_text = _read_doc(root, "REPRO.md", errors)
    repro_lines = repro_text.splitlines() if repro_text is not None else []

    for spec in claim_specs:
        claim = str(spec["claim"])
        study = str(spec["study"])
        result: dict[str, Any] = {"claim": claim, "study": study}
        results.append(result)

        report_rel = str(spec["report"])
        report_path = root / report_rel
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            errors.append(f"[report:{claim}] missing report {report_rel}")
        except (OSError, ValueError) as exc:
            errors.append(f"[report:{claim}] cannot parse {report_rel}: {exc}")
        else:
            if not isinstance(report, dict):
                errors.append(f"[report:{claim}] {report_rel} is not a JSON object")
            else:
                if report.get("study_id") != study:
                    errors.append(
                        f"[report:{claim}] {report_rel}: study_id={report.get('study_id')!r}, "
                        f"expected {study!r}"
                    )
                if report.get("run_signature") != spec["executed_signature"]:
                    errors.append(
                        f"[report:{claim}] {report_rel}: run_signature={report.get('run_signature')!r}, "
                        f"pinned executed/report signature is {spec['executed_signature']!r}"
                    )

        runner_rel = str(spec["runner"])
        runner_path = root / runner_rel
        try:
            computed_sig, computed_sha, _payload = compute_runner_signature(runner_path)
        except FileNotFoundError:
            errors.append(f"[runner:{claim}] missing runner {runner_rel}")
            computed_sig, computed_sha = None, None
        except (OSError, SyntaxError, SignatureDocError) as exc:
            errors.append(f"[runner:{claim}] cannot recompute signature from {runner_rel}: {exc}")
            computed_sig, computed_sha = None, None
        else:
            result["computed_runner_sha256"] = computed_sha
            result["computed_signature"] = computed_sig
            if computed_sha != spec["runner_sha256"]:
                errors.append(
                    f"[drift:{claim}] {runner_rel}: runner SHA-256 is {computed_sha}, "
                    f"pinned {spec['runner_sha256']}; runner changed -- update docs and CLAIM_SPECS pins"
                )
            if computed_sig != spec["current_signature"]:
                errors.append(
                    f"[drift:{claim}] {runner_rel}: compute_run_signature() is {computed_sig}, "
                    f"pinned {spec['current_signature']}; runner changed -- update docs and CLAIM_SPECS pins"
                )

        if repro_text is not None:
            anchor_claim = f"`{claim}`"
            anchor_study = f"`{study}`"
            found = _find_doc_line(
                repro_lines,
                lambda line: line.startswith("> - **")
                and anchor_claim in line
                and anchor_study in line,
                f"REPRO.md {claim} bullet",
                errors,
            )
            if found is not None:
                lineno, line = found
                required = [spec["executed_signature"], spec["current_signature"], spec["runner_sha256"]]
                if spec.get("audit_head"):
                    required.append(f"audit HEAD `{spec['audit_head']}`")
                required.extend(spec.get("historical_tokens", ()))
                _check_line_tokens(
                    lineno,
                    line,
                    required,
                    f"REPRO.md {claim}",
                    errors,
                    allow_audit_head=bool(spec.get("audit_head")),
                )

        if spec.get("check_roadmap_research"):
            for rel in ("ROADMAP.md", "RESEARCH_PROGRAM_2027.md"):
                text = _read_doc(root, rel, errors)
                if text is None:
                    continue
                lines = text.splitlines()
                found = _find_doc_line(
                    lines,
                    lambda line, c=claim, s=study, e=spec["executed_signature"]: (
                        f"`{c}`" in line
                        and f"`{s}`" in line
                        and e in line
                    ),
                    f"{rel} {claim} pin line",
                    errors,
                )
                if found is None:
                    continue
                lineno, line = found
                required = [spec["executed_signature"], spec["current_signature"], spec["runner_sha256"]]
                if spec.get("audit_head"):
                    required.append(f"audit HEAD `{spec['audit_head']}`")
                _check_line_tokens(
                    lineno,
                    line,
                    required,
                    f"{rel} {claim}",
                    errors,
                    allow_audit_head=bool(spec.get("audit_head")),
                )

    return errors, results


def _read_doc(root: Path, rel: str, errors: list[str]) -> str | None:
    path = root / rel
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        errors.append(f"[doc] missing required doc {rel}")
    except OSError as exc:
        errors.append(f"[doc] cannot read {rel}: {exc}")
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Offline signature-map documentation drift check for C39-C47. "
            "Internal static consistency only; external independent reproductions remain 0."
        )
    )
    parser.add_argument("--root", default=".", help="repository root (default: .)")
    args = parser.parse_args(argv)
    root = Path(args.root)
    if not root.is_dir():
        print(f"ERROR: --root is not a directory: {root}", file=sys.stderr)
        return 1

    print("SIGNATURE DOC DRIFT CHECK — INTERNAL STATIC CONSISTENCY ONLY (C39-C47)")
    print(
        "Not an independent reproduction. External independent reproductions: 0; "
        "expert review: 0; security audit: 0. C39-C47 remain internal_self_reported; "
        "Phase 0 is not complete."
    )
    print(f"root: {root.resolve()}")

    errors, results = check_repo(root)
    for result in results:
        claim = result["claim"]
        study = result["study"]
        if "computed_signature" in result:
            print(
                f"OK {claim} {study}: current={result['computed_signature']} "
                f"runner_sha256={result['computed_runner_sha256']}"
            )
        else:
            print(f"FAIL {claim} {study}: runner signature not recomputed")
    for error in errors:
        print(f"ERROR {error}")
    if errors:
        print(f"RESULT: FAIL ({len(errors)} errors, {len(results)} claims checked)")
        print("Internal static doc check failed. External independent reproductions remain 0.")
        return 1
    print(
        f"RESULT: PASS ({len(results)} runner signatures recomputed, "
        f"{len(results)} report pins and doc pins checked, 0 errors) — "
        "internal static consistency only; external independent reproductions remain 0; "
        "Phase 0 not complete."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
