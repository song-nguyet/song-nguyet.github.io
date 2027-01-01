#!/usr/bin/env python3
"""Loopback llama-server model backend for DRAFT-BENCH-AGENT development baselines.

Supports only text_relay and no_sender modes. No latent-bus implementation, no downloads.
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

SYSTEM_PROMPT = "Return only a valid JSON object. No markdown, no explanation."


def _extract_json_or_raw(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        parsed = json.loads(stripped)
    except Exception:
        return stripped
    if isinstance(parsed, (dict, list)):
        return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return stripped


class LlamaChatClient:
    """Minimal stdlib OpenAI-compatible chat client for loopback llama-server."""

    def __init__(self, base_url: str, model: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = float(timeout)

    def complete(self, prompt: str, *, max_tokens: int) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": int(max_tokens),
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.load(response)
            return str(payload["choices"][0]["message"]["content"]).strip()
        except (urllib.error.HTTPError, urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            raise RuntimeError(f"llama-server request failed on {self.base_url}: {exc}") from exc


class LlamaServerProcess:
    """Start a loopback llama-server for the duration of a context manager."""

    def __init__(
        self,
        model_path: Path | str,
        port: int,
        *,
        ctx: int = 2048,
        threads: int = 4,
        log_path: Optional[Path | str] = None,
        health_timeout: float = 60.0,
    ) -> None:
        self.model_path = Path(model_path)
        self.port = int(port)
        self.ctx = int(ctx)
        self.threads = int(threads)
        self.log_path = Path(log_path) if log_path is not None else None
        self.health_timeout = float(health_timeout)
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: Optional[subprocess.Popen] = None
        self._log_stream: Optional[Any] = None

    def _health_ok(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as response:
                payload = json.load(response)
            return isinstance(payload, dict) and payload.get("status") == "ok"
        except Exception:
            return False

    def _wait_for_health(self) -> None:
        deadline = time.monotonic() + self.health_timeout
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {self._proc.returncode}")
            if self._health_ok():
                return
            time.sleep(0.25)
        raise RuntimeError(f"llama-server did not become healthy on {self.base_url}")

    def __enter__(self) -> "LlamaServerProcess":
        cmd = [
            "llama-server",
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.ctx),
            "-t", str(self.threads),
            "-tb", str(self.threads),
        ]
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_stream = self.log_path.open("w", encoding="utf-8")
            stdout = self._log_stream
        else:
            stdout = subprocess.DEVNULL
        try:
            self._proc = subprocess.Popen(cmd, stdout=stdout, stderr=subprocess.STDOUT)
            self._wait_for_health()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        self._proc = None
        if self._log_stream is not None:
            self._log_stream.close()
            self._log_stream = None


class ModelBackend:
    """Bench-Agent backend adapter over a chat client; text_relay and no_sender only."""

    SUPPORTED_MODES = ("text_relay", "no_sender")

    def __init__(
        self,
        client: LlamaChatClient,
        *,
        model_manifest: Mapping[str, Any],
        max_tokens: int = 160,
    ) -> None:
        self.client = client
        self.model_manifest = dict(model_manifest)
        self.max_tokens = int(max_tokens)
        self.transport_errors: list[str] = []

    def solve(
        self,
        prompt: str,
        *,
        mode: str,
        budget: Mapping[str, int],
        seed: int,
    ) -> Dict[str, Any]:
        if mode not in self.SUPPORTED_MODES:
            raise ValueError(f"unsupported model backend mode {mode!r}; supported: {self.SUPPORTED_MODES}")
        if self.transport_errors:
            raise RuntimeError(self.transport_errors[0])
        try:
            raw = self.client.complete(prompt, max_tokens=self.max_tokens)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self.transport_errors.append(message)
            raise RuntimeError(message) from exc
        answer = _extract_json_or_raw(raw)
        receiver_calls = min(1, int(budget.get("receiver_calls", 0)))
        if mode == "text_relay":
            sender_calls = min(1, int(budget.get("sender_calls", 0)))
            payload_bytes = len(answer.encode("utf-8"))
        else:
            sender_calls = 0
            payload_bytes = 0
        return {
            "answer": answer,
            "payload_bytes": payload_bytes,
            "receiver_calls": receiver_calls,
            "sender_calls": sender_calls,
            "slots": 0,
        }
