"""Stub-server tests for the Bench-Agent model backend (no real llama-server/model)."""
from __future__ import annotations

import json
import subprocess
import threading
import unittest
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from bench import agent_harness as ah
from bench import bench_agent_model_backend as mb
from bench import bench_agent_model_pilot as pilot
from bench import agent_harness_v2 as ah2
from bench.big_bets import validate_result


class _StubHandler(BaseHTTPRequestHandler):
    requests = []
    contents = []
    fail_posts = False

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).requests.append((self.path, payload))
        if type(self).fail_posts:
            self.send_response(500)
            self.end_headers()
            return
        content = type(self).contents.pop(0) if type(self).contents else '{"ok": true}'
        body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class _StubServer:
    def __enter__(self):
        _StubHandler.requests = []
        _StubHandler.contents = []
        _StubHandler.fail_posts = False
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class TestModelBackend(unittest.TestCase):
    def test_chat_client_posts_greedy_json_request(self):
        with _StubServer() as stub:
            _StubHandler.contents = ['{"tool":"message_send","receiver":"auditor"}']
            client = mb.LlamaChatClient(f"http://127.0.0.1:{stub.port}", model="stub-model", timeout=5)
            text = client.complete("solve this", max_tokens=77)
            self.assertEqual(text, '{"tool":"message_send","receiver":"auditor"}')
        self.assertEqual(len(_StubHandler.requests), 1)
        path, payload = _StubHandler.requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(payload["model"], "stub-model")
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["max_tokens"], 77)
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertIn("JSON", payload["messages"][0]["content"])
        self.assertEqual(payload["messages"][1]["content"], "solve this")

    def test_solve_usage_for_text_relay_and_no_sender(self):
        with _StubServer() as stub:
            _StubHandler.contents = [
                '```json\n{"tool":"message_send","receiver":"auditor"}\n```',
                '```json\n{"tool":"message_send","receiver":"auditor"}\n```',
            ]
            client = mb.LlamaChatClient(f"http://127.0.0.1:{stub.port}", model="stub-model", timeout=5)
            backend = mb.ModelBackend(client, model_manifest={"id": "stub"}, max_tokens=40)
            text_rec = backend.solve(
                "prompt", mode="text_relay",
                budget=ah.mode_budget("text_relay", payload_bytes=64), seed=0,
            )
            no_sender_rec = backend.solve(
                "prompt", mode="no_sender",
                budget=ah.mode_budget("no_sender", payload_bytes=64), seed=0,
            )
        self.assertEqual(json.loads(text_rec["answer"]), {"tool": "message_send", "receiver": "auditor"})
        self.assertEqual(text_rec["payload_bytes"], len(text_rec["answer"].encode("utf-8")))
        self.assertEqual(text_rec["sender_calls"], 1)
        self.assertEqual(text_rec["receiver_calls"], 1)
        self.assertEqual(text_rec["slots"], 0)
        self.assertEqual(json.loads(no_sender_rec["answer"]), {"tool": "message_send", "receiver": "auditor"})
        self.assertEqual(no_sender_rec["payload_bytes"], 0)
        self.assertEqual(no_sender_rec["sender_calls"], 0)
        self.assertEqual(no_sender_rec["receiver_calls"], 1)
        self.assertEqual(no_sender_rec["slots"], 0)

    def test_solve_rejects_unsupported_modes_without_http(self):
        with _StubServer() as stub:
            client = mb.LlamaChatClient(f"http://127.0.0.1:{stub.port}", model="stub-model", timeout=5)
            backend = mb.ModelBackend(client, model_manifest={"id": "stub"})
            for mode in ("oracle", "latent_k1", "latent_bus_k3"):
                with self.subTest(mode=mode):
                    with self.assertRaises(ValueError):
                        backend.solve("prompt", mode=mode, budget=ah.mode_budget(mode), seed=0)
        self.assertEqual(_StubHandler.requests, [])

    def test_invalid_json_preserves_raw_stripped_text(self):
        with _StubServer() as stub:
            _StubHandler.contents = ["  not json at all  "]
            client = mb.LlamaChatClient(f"http://127.0.0.1:{stub.port}", model="stub-model", timeout=5)
            backend = mb.ModelBackend(client, model_manifest={"id": "stub"})
            rec = backend.solve(
                "prompt", mode="text_relay",
                budget=ah.mode_budget("text_relay", payload_bytes=64), seed=0,
            )
        self.assertEqual(rec["answer"], "not json at all")

    def test_server_process_starts_loopback_and_stops_on_exit(self):
        fake_proc = mock.Mock()
        fake_proc.poll.return_value = None
        with mock.patch.object(mb.subprocess, "Popen", return_value=fake_proc) as popen:
            with mock.patch.object(mb.LlamaServerProcess, "_wait_for_health", return_value=None):
                with mb.LlamaServerProcess("model.gguf", 18095, ctx=2048, threads=2) as server:
                    self.assertEqual(server.base_url, "http://127.0.0.1:18095")
                    cmd = popen.call_args.args[0]
                    self.assertEqual(cmd[0], "llama-server")
                    self.assertIn("--host", cmd)
                    self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
                    self.assertEqual(cmd[cmd.index("--port") + 1], "18095")
        fake_proc.terminate.assert_called_once()
        fake_proc.wait.assert_called_once()


    def test_server_process_cleans_up_on_keyboard_interrupt(self):
        fake_proc = mock.Mock()
        fake_proc.poll.return_value = None
        with mock.patch.object(mb.subprocess, "Popen", return_value=fake_proc):
            with mock.patch.object(mb.LlamaServerProcess, "_wait_for_health", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    with mb.LlamaServerProcess("model.gguf", 18096, ctx=2048, threads=2):
                        pass
        fake_proc.terminate.assert_called_once()
        fake_proc.wait.assert_called_once()


class _ReportBackend:
    def solve(self, prompt, *, mode, budget, seed):
        return {
            "answer": '{"ok":true}',
            "payload_bytes": 11 if mode == "text_relay" else 0,
            "receiver_calls": 1,
            "sender_calls": 1 if mode == "text_relay" else 0,
            "slots": 0,
        }


class TestModelPilotReport(unittest.TestCase):
    def test_build_report_uses_v2_two_modes_and_validates(self):
        report = pilot.build_report(source_commit="abcdef1", backend=_ReportBackend())
        self.assertEqual(validate_result.validate_result(report), [])
        self.assertEqual(report["split"]["split_id"], "bench-agent-dev-v2-seed20270101")
        self.assertEqual(report["split"]["split_sha256"], ah2.split_hash(ah2.generate_dev_split(seed=20270101, items_per_family=8)))
        self.assertEqual(report["seeds"], [0])
        self.assertEqual(set(report["metrics"]["aggregate"]), {"text_relay", "no_sender"})
        self.assertIn("quantized_gguf_qwen25_05b_text_relay_no_sender_only", report["deviations"])
        self.assertIn("single_family_cached_gguf_model", report["deviations"])
        self.assertIn("not latent-bus", report["limits"])
        self.assertTrue(report["development_only"])
        self.assertFalse(report["confirmatory_claim"])

    def test_model_manifest_records_resolved_path(self):
        manifest = pilot.model_manifest_for(Path("bench/agent_dev_split_v2.json"))
        self.assertEqual(manifest["file"], "agent_dev_split_v2.json")
        self.assertEqual(manifest["path"], str(Path("bench/agent_dev_split_v2.json").resolve()))

    def test_default_model_manifest_and_path_are_explicit(self):
        self.assertEqual(pilot.DEFAULT_MODEL_PATH, Path.home() / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf")
        self.assertEqual(pilot.DEFAULT_MODEL_MANIFEST["id"], "Qwen/Qwen2.5-0.5B")
        self.assertEqual(pilot.DEFAULT_MODEL_MANIFEST["runtime"], "llama-server")
        self.assertEqual(pilot.DEFAULT_MODEL_MANIFEST["quantization"], "Q4_K_M")


    def test_cli_transport_failure_exits_nonzero_without_artifact(self):
        import tempfile
        class FakeServer:
            def __init__(self, *args, **kwargs):
                self.base_url = f"http://127.0.0.1:{stub_port}"
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return None
        with _StubServer() as stub:
            _StubHandler.fail_posts = True
            globals()["stub_port"] = stub.port
            with tempfile.TemporaryDirectory() as td:
                model = Path(td) / "model.gguf"
                model.write_bytes(b"stub")
                out = Path(td) / "out.json"
                with mock.patch.object(pilot.mb, "LlamaServerProcess", FakeServer):
                    rc = pilot.main([
                        "--source-commit", "abcdef1",
                        "--model", str(model),
                        "--out", str(out),
                        "--split", str(pilot.SPLIT),
                    ])
                self.assertEqual(rc, 1)
                self.assertFalse(out.exists())
        globals().pop("stub_port", None)


if __name__ == "__main__":
    unittest.main()
