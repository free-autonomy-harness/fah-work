#!/usr/bin/env python3
"""Adversarial-input regressions for the subagent monitor/protocol/once scripts.

Hostile values must fail closed with a clear error: no tracebacks, no key
leaks, no crashes on NaN/Infinity/huge numbers or broken queue JSON.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
WORK_ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from scripts import preflight_once, subagent_monitor, subagent_once  # noqa: E402
from scripts.subagent_monitor import (  # noqa: E402
    SubagentMonitor,
    load_chain_models,
    load_chain_routes,
    load_chain_specs,
)
from scripts.subagent_protocol import (  # noqa: E402
    SubagentRequest,
    invalid_requests,
    pending_requests,
    validate_request,
)


class ChainLoaderAdversarialTest(unittest.TestCase):
    def _chain(self, body: str) -> Path:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        tmp.write(body)
        tmp.close()
        self.addCleanup(Path(tmp.name).unlink)
        return Path(tmp.name)

    def test_non_object_routes_fail_closed(self) -> None:
        for body in ("[null]", '["m"]', "[1]", '[true]'):
            chain = self._chain(body)
            for loader in (load_chain_models, load_chain_routes, load_chain_specs):
                with self.subTest(body=body, loader=loader.__name__):
                    with self.assertRaises(ValueError) as cm:
                        loader(chain)
                    self.assertIn("must be an object", str(cm.exception))

    def test_deeply_nested_chain_is_a_clean_cli_error(self) -> None:
        chain = self._chain("[" * 100_000 + "]" * 100_000)
        with tempfile.TemporaryDirectory() as tmp, \
                contextlib.redirect_stderr(io.StringIO()) as err:
            code = subagent_monitor.main(
                ["--workspace", tmp, "--api-key", "k", "--chain", str(chain)]
            )
        self.assertEqual(code, 1)
        self.assertIn("cannot load subagent chain", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

    def test_non_object_route_is_a_clean_cli_error(self) -> None:
        chain = self._chain("[null]")
        with tempfile.TemporaryDirectory() as tmp, \
                contextlib.redirect_stderr(io.StringIO()) as err:
            code = subagent_monitor.main(
                ["--workspace", tmp, "--api-key", "k", "--chain", str(chain)]
            )
        self.assertEqual(code, 1)
        self.assertIn("cannot load subagent chain", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())


class MonitorEnvParallelTest(unittest.TestCase):
    def test_garbage_max_parallel_env_is_a_usage_error(self) -> None:
        for value in ("abc", "", "4.5", "True"):
            with self.subTest(value=value), \
                    tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.dict(os.environ, {"HARNESS_SUBAGENT_MAX_PARALLEL": value}), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as cm:
                    subagent_monitor.main(["--workspace", tmp, "--api-key", "k"])
                self.assertEqual(cm.exception.code, 2)
                self.assertIn("invalid int value", err.getvalue())

    def test_max_parallel_extremes_are_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for value, expected in ((0, 1), (-5, 1), (True, 1), ("7", 7), (10 ** 9, 10 ** 9)):
                with self.subTest(value=value):
                    monitor = SubagentMonitor(
                        workspace=Path(tmp), api_key="k", models=["m"], max_parallel=value
                    )
                    self.assertEqual(monitor.max_parallel, expected)
            with self.assertRaises(ValueError):
                SubagentMonitor(workspace=[], api_key="k")


class DeadlineAdversarialTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.monitor = SubagentMonitor(
            workspace=Path(self.tmp.name), api_key="k", models=["m"],
            default_timeout=10 ** 400,
        )

    def test_hostile_deadline_values_do_not_raise(self) -> None:
        for kwargs in (
            {"deadline_epoch": float("nan")},
            {"deadline_epoch": float("inf")},
            {"deadline_epoch": 10 ** 400},
            {"timeout_seconds": float("nan")},
            {"timeout_seconds": float("inf")},
            {"timeout_seconds": 10 ** 400},
        ):
            with self.subTest(kwargs=kwargs):
                request = SubagentRequest(id="req-aaa", type="general", task="t", **kwargs)
                deadline = self.monitor._deadline(request)
                self.assertEqual(deadline, float("inf"))

    def test_nan_deadline_request_still_completes(self) -> None:
        request = SubagentRequest(
            id="req-aaa", type="general", task="t", deadline_epoch=float("nan")
        )
        with mock.patch.object(self.monitor, "_call_nvidia", return_value="ok"):
            response = self.monitor._execute_subagent(request)
        self.assertEqual(response.status, "completed")


class ProtocolValidationAdversarialTest(unittest.TestCase):
    def _valid(self, **kwargs) -> dict:
        request = SubagentRequest.create("general", "task")
        data = json.loads(request.to_json())
        data.update(kwargs)
        return data

    def test_non_finite_or_oversized_deadline_is_invalid(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf"), 10 ** 400):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_request(self._valid(deadline_epoch=value))

    def test_oversized_timeout_is_invalid(self) -> None:
        with self.assertRaises(ValueError):
            validate_request(self._valid(timeout_seconds=10 ** 400))

    def test_finite_deadline_and_timeout_stay_valid(self) -> None:
        validate_request(self._valid(deadline_epoch=1.5, timeout_seconds=60))


class QueueStateAdversarialTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workspace = Path(self.tmp.name)
        self.monitor = SubagentMonitor(workspace=self.workspace, api_key="k", models=["m"])

    def _request_dir(self, name: str = "req-aaa") -> Path:
        folder = self.workspace / ".harness-subagents" / name
        folder.mkdir(parents=True)
        return folder

    def test_id_mismatch_is_rejected_once_not_reprocessed(self) -> None:
        folder = self._request_dir()
        (folder / "request.json").write_text(
            json.dumps({"id": "req-bbb", "type": "general", "task": "t"})
        )
        self.assertEqual(len(invalid_requests(self.workspace)), 1)
        calls: list[str] = []
        with mock.patch.object(
            self.monitor, "_call_nvidia", side_effect=lambda *a, **k: calls.append("x") or "ok"
        ):
            self.monitor.run_once()
            self.monitor.run_once()
        self.assertEqual(calls, [])
        self.assertFalse((folder / "request.json").exists())
        response = json.loads((folder / "response.json").read_text())
        self.assertEqual(response["status"], "failed")
        self.assertIn("does not match directory", response["error"])

    def test_deeply_nested_queue_json_does_not_crash(self) -> None:
        folder = self._request_dir("req-deep")
        (folder / "request.json").write_text("[" * 100_000 + "]" * 100_000)
        self.assertEqual(pending_requests(self.workspace), [])
        self.monitor.run_once()  # must not raise
        response = json.loads((folder / "response.json").read_text())
        self.assertEqual(response["status"], "failed")

    def test_directory_name_not_a_valid_id_is_quarantined(self) -> None:
        folder = self._request_dir("req-bad name")
        (folder / "request.json").write_text("{not json")
        self.monitor.run_once()  # must not raise
        self.assertFalse((folder / "request.json").exists())
        self.assertTrue((folder / "request.json.invalid").exists())


class UsageAdversarialTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.monitor = SubagentMonitor(
            workspace=Path(self.tmp.name), api_key="k", models=["m"],
            usage_dir=Path(self.tmp.name),
        )

    def test_hostile_usage_values_do_not_crash(self) -> None:
        for usage in (
            {"prompt_tokens": "abc"},
            {"prompt_tokens": float("inf")},
            {"completion_tokens": float("nan")},
            {"prompt_tokens": {"x": 1}},
            {"prompt_tokens": -5},
        ):
            with self.subTest(usage=usage):
                self.monitor._record_usage("m", usage)
        row = self.monitor.usage["m"]
        self.assertEqual(row["api_calls"], 5)
        self.assertFalse(row["tokens_known"])
        self.assertEqual(row["input_tokens"], 0)
        self.assertEqual(row["output_tokens"], 0)

    def test_valid_usage_still_counted(self) -> None:
        self.monitor._record_usage("m", {"prompt_tokens": 5, "completion_tokens": "7"})
        self.assertEqual(self.monitor.usage["m"]["input_tokens"], 5)
        self.assertEqual(self.monitor.usage["m"]["output_tokens"], 7)


class HugeLogBoundedTest(unittest.TestCase):
    def test_error_from_huge_child_output_is_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            monitor = SubagentMonitor(workspace=Path(tmp), api_key="k", models=["m"])
            fake = subprocess.CompletedProcess(
                [], 1, stdout="X" * 5_000_000, stderr="Y" * 5_000_000
            )
            with mock.patch.object(subagent_monitor.subprocess, "run", return_value=fake):
                response = monitor._execute_subagent(
                    SubagentRequest(id="req-aaa", type="general", task="t")
                )
            self.assertEqual(response.status, "failed")
            self.assertLess(len(response.error or ""), 2_000)


class KeyLeakTest(unittest.TestCase):
    """Ключ уходит в HTTP-заголовок: ошибка не должна цитировать его значение."""

    def _run(self, script: str, env: dict[str, str], stdin: str) -> str:
        full_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp"}
        full_env.update(env)
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS / script)],
            input=stdin, text=True, capture_output=True, env=full_env, timeout=60,
        )
        return (proc.stdout or "") + (proc.stderr or "")

    def test_newline_key_is_not_echoed(self) -> None:
        secret = "sk-LEAKME123456\nInjected: yes"
        payload = json.dumps({"model": "m", "messages": []})
        for script, env in (
            ("subagent_once.py", {"HERMES_BASE_URL": "http://127.0.0.1:1/v1", "FREELLMAPI_KEY": secret}),
            ("preflight_once.py", {"HERMES_BASE_URL": "http://127.0.0.1:1/v1", "FREELLMAPI_KEY": secret}),
        ):
            with self.subTest(script=script):
                output = self._run(script, env, payload)
                self.assertNotIn("LEAKME123456", output)
                self.assertIn("control characters", output)

    def test_unrelated_env_secret_is_not_echoed(self) -> None:
        payload = json.dumps({"model": "m", "messages": []})
        output = self._run(
            "preflight_once.py",
            {"HERMES_BASE_URL": "http://127.0.0.1:1/v1", "FREELLMAPI_KEY": "k" * 12,
             "SUPER_SECRET_TOKEN": "ghp_SHOULDNOTAPPEAR"},
            payload,
        )
        self.assertNotIn("SHOULDNOTAPPEAR", output)


class RedactionBranchTest(unittest.TestCase):
    """Defence in depth: даже если исключение или HTTP-тело уже содержат ключ,
    наружу он не попадает (redaction в _error_text и в HTTPError-body)."""

    PAYLOADS = {
        "subagent_once": json.dumps({"model": "m", "messages": []}),
        "preflight_once": json.dumps({"model": "m"}),
    }

    def _modules(self) -> dict[str, object]:
        return {"subagent_once": subagent_once, "preflight_once": preflight_once}

    def _run_main(self, module, payload: str, secret: str, urlopen) -> tuple[int, str]:
        env = {"HERMES_BASE_URL": "http://127.0.0.1:1/v1", "FREELLMAPI_KEY": secret}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(module.urllib.request, "urlopen", urlopen), \
                mock.patch.object(sys, "stdin", io.StringIO(payload)), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = module.main()
        return code, out.getvalue()

    def _assert_redacted(self, output: str, secret: str) -> None:
        # Полный ключ и его хвост: частичная замена префикса не должна проходить.
        self.assertNotIn(secret, output)
        self.assertNotIn(secret.removeprefix("sk-"), output)
        self.assertIn("***", output)

    def test_generic_error_text_is_redacted(self) -> None:
        secret = "sk-REDACTME-123456"

        def failing(*args, **kwargs):
            raise RuntimeError(f"request failed for Bearer {secret}")

        for name, module in self._modules().items():
            with self.subTest(script=name):
                code, output = self._run_main(module, self.PAYLOADS[name], secret, failing)
                self.assertEqual(code, 1)
                self.assertIn("RuntimeError", output)
                self._assert_redacted(output, secret)

    def test_http_error_body_is_redacted(self) -> None:
        secret = "sk-REDACTME-654321"
        body = json.dumps({"error": f"invalid key {secret}"}).encode()

        for name, module in self._modules().items():
            error = urllib.error.HTTPError(
                "http://127.0.0.1:1/v1/chat/completions", 401, "Unauthorized",
                {}, io.BytesIO(body),
            )
            self.addCleanup(error.close)

            def failing(*args, **kwargs):
                raise error

            with self.subTest(script=name):
                code, output = self._run_main(module, self.PAYLOADS[name], secret, failing)
                self.assertEqual(code, 1)
                self.assertIn("invalid key", output)
                self._assert_redacted(output, secret)


if __name__ == "__main__":
    unittest.main()
